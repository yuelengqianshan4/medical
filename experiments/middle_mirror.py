"""Measure serial and independent CUDA mirror streams with the official middle pilot final."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import monotonic


STARTED = monotonic()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from experiments.baseline_summary import write_summary
from experiments.dispatch_loop import fold_dir
from experiments.queue_middle import SHARED
from experiments.queue_middle_mirror import RESULT, supervise


def eligible_streams(runs):
    from mirror_streams import verdict

    eligible = verdict(runs)
    for run in runs:
        if run["status"] == "complete":
            run["all_native_labels_equal"] = all(
                timing["versus_serial_start"]["hard_label_changes"] == 0 for timing in run["timings"]
            )
    serial_labels_match = all(r.get("all_native_labels_equal") for r in runs if r["streams"] == 1)
    for run in runs:
        if run["streams"] in eligible and (not run["all_native_labels_equal"] or not serial_labels_match):
            run["passes_patch_gate"] = False
    return [r["streams"] for r in runs if r.get("passes_patch_gate")]


def measure_middle(root):
    import blosc2
    import torch
    from safetensors import safe_open
    from torch._inductor import config
    from mirror_batch import REPEATS, SIZE, WARMUP, compiled_predictor, load_patches, measure, memory_forecast
    from mirror_streams import streamed

    deadline = float(os.environ["PRIMUS_MIRROR_DEADLINE"])
    fold = fold_dir(root, SHARED)
    checkpoint = fold / "checkpoint_final.safetensors"
    with safe_open(checkpoint, framework="numpy", device="cpu") as weights:
        meta = {k: json.loads(v) for k, v in weights.metadata().items()}
    debug = json.loads((fold / "debug.json").read_bytes())
    if (meta["trainer_name"] != SHARED or meta["fold"] != 0 or meta["current_epoch"] != 15
            or meta["configuration"] != "3d_fullres" or meta["inference_allowed_mirroring_axes"] != [0, 1, 2]
            or [int(debug[k]) for k in ("training_seed", "fold", "num_epochs")] != [17, 0, 15]):
        raise ValueError(f"Expected the official seed-17 shared middle 15-epoch fold-0 final: {checkpoint}")
    prep = HERE / "fold0-data"
    os.environ.update(nnUNet_extTrainer=str(HERE.parent / "trainers"), nnUNet_preprocessed=str(prep),
                      nnUNet_results=str(root), nnUNet_raw=str(root.parent / "nnUNet_raw"))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    blosc2.set_nthreads(1)
    patches = load_patches(root.parent, preprocessed=prep)
    info = json.loads(RESULT.read_bytes())
    info.update(status="running", running_stage="load_model", checkpoint=str(checkpoint), checkpoint_metadata=meta,
                seed=17, preprocessed=str(prep), patch_starts={k: start for k, (start, _) in patches.items()},
                patch_size=[SIZE] * 3, forward_batch=1, mirror_views=8, repeats_per_patch=REPEATS,
                warmup_windows_per_stage=WARMUP, autocast="float16", compiled=True, torch_version=torch.__version__,
                timing_scope="Nine synchronized eight-view forwards including flips and native-order reduction. "
                             "Disk I/O, CPU exactness checks, warmup and full-volume export are outside timed forwards.")
    write_summary(info, RESULT)
    predictor, uuid, name = compiled_predictor(fold.parent)
    if name != checkpoint.name or predictor.trainer_name != SHARED or config.triton.cudagraphs:
        raise ValueError("Expected the shared middle final with independent non-CUDA-graph workspaces")
    patches = {case: x.to(predictor.device) for case, (_, x) in patches.items()}
    info.update(gpu=torch.cuda.get_device_name(), region_overwrite_order=list(predictor.label_manager.regions_class_order))
    references, previous = None, None
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for stage, lanes in (("serial_start", 1), ("streams_4", 4), ("streams_8", 8), ("serial_end", 1)):
            info["running_stage"] = stage
            write_summary(info, RESULT)
            measured_start = monotonic()
            if lanes == 8 and previous["streams"] != 4:
                info["runs"].append(dict(stage=stage, streams=lanes, status="skipped_after_4_streams"))
                continue
            if lanes == 8 and deadline - measured_start < 2.5 * previous["stage_wall_s"] + 3:
                info["runs"].append(dict(stage=stage, streams=lanes, status="skipped_time"))
                continue
            torch.cuda.empty_cache()
            forecast = None
            if lanes > 1:
                forecast = memory_forecast(lanes, {"batch": previous["streams"], "peak_reserved_mib": previous["peak_reserved_mib"]},
                                           torch.cuda.mem_get_info()[0] / 2**20, torch.cuda.memory_reserved() / 2**20)
                forecast["based_on_streams"] = forecast.pop("based_on_batch")
                if not forecast["fits"]:
                    info["runs"].append(dict(stage=stage, streams=lanes, status="skipped_memory", forecast=forecast))
                    continue
            try:
                streams = [torch.cuda.Stream() for _ in range(lanes)] if lanes > 1 else []
                forward = (lambda x: streamed(predictor, x, streams)) if streams else predictor._internal_maybe_mirror_and_predict
                outputs, run = measure(predictor, patches, 1, uuid, forward=forward, audit_repeats=True, references=references)
            except torch.OutOfMemoryError:
                info["runs"].append(dict(stage=stage, streams=lanes, status="out_of_memory", forecast=forecast,
                                         peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                                         peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20))
                if stage == "serial_start":
                    break
                continue
            if stage == "serial_start":
                references = outputs
            run["stage_first_vs_last"] = run.pop("serial_first_vs_last")
            run.update(stage=stage, streams=lanes, status="complete", forecast=forecast,
                       all_case_wall_s=sum(t["wall_s"] for t in run["timings"]), measured_windows=len(run["timings"]),
                       stage_wall_s=monotonic() - measured_start)
            info["runs"].append(run)
            previous = run
            print(stage, run["windows_per_s"], run["peak_reserved_mib"], flush=True)
    info["eligible_stream_counts_on_fixed_patches"] = eligible_streams(info["runs"])
    completed = {r["stage"] for r in info["runs"] if r["status"] == "complete"}
    info.update(status="complete" if {"serial_start", "streams_4", "serial_end"} <= completed else "incomplete",
                running_stage=None)
    write_summary(info, RESULT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")).resolve() / "loop"
    if args.measure:
        measure_middle(root)
    else:
        supervise(root, STARTED)
