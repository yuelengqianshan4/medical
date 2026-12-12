"""Benchmark concurrent batch-one CUDA mirror forwards with the native-order reduction."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
from itertools import combinations
import json
import os
from pathlib import Path
import signal

import torch

from mirror_batch import (DATASET, HERE, MAX_SECONDS, MEMORY_MARGIN_MIB, REPEATS, SIZE, WARMUP,
                          compiled_predictor, load_patches, measure, memory_forecast, setup_historical)


def streamed(predictor, x, streams):
    dims = [i + 2 for i in predictor.allowed_mirroring_axes]
    views = [axes for n in range(len(dims) + 1) for axes in combinations(dims, n)]
    parent = torch.cuda.current_stream(x.device) if x.is_cuda else None
    total = None
    for offset in range(0, len(views), len(streams)):
        values = []
        for stream, axes in zip(streams, views[offset:offset + len(streams)]):
            if parent is not None:
                stream.wait_stream(parent)
            with torch.cuda.stream(stream) if parent is not None else nullcontext():
                y = predictor.network(x.flip(axes) if axes else x)
                values.append(y.flip(axes) if axes else y)
        for stream, value in zip(streams, values):
            if parent is not None:
                parent.wait_stream(stream)
                value.record_stream(parent)
            if total is None:
                total = value.clone()
            else:
                total.add_(value)
        del values, value, y
    return total.div_(len(views))


def check_cpu(labels):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    calls = []
    def spatial_model(x):
        if x.shape[0] != 1:
            raise ValueError("Each mirror call must have batch one")
        calls.append(x.clone())
        return torch.cat([x - .75 * x.roll(i + 1, d) for i, d in enumerate((2, 3, 4))], dim=1)

    pred = nnUNetPredictor(device=torch.device("cpu"), perform_everything_on_device=False)
    pred.network, pred.allowed_mirroring_axes = spatial_model, (0, 1, 2)
    x = torch.randn((1, 1, 7, 9, 11), generator=torch.Generator().manual_seed(17)).half()
    expected = pred._internal_maybe_mirror_and_predict(x)
    order = calls.copy()
    for n in (2, 4, 8):
        for _ in range(REPEATS):
            calls.clear()
            actual = streamed(pred, x, [None] * n)
            if (len(calls) != 8 or not torch.equal(torch.stack(calls), torch.stack(order)) or
                    not torch.equal(actual, expected) or not torch.equal(labels.convert_logits_to_segmentation(actual[0]),
                                                                        labels.convert_logits_to_segmentation(expected[0]))):
                raise ValueError(f"Mirror order, logits or labels differ for {n} lanes on CPU")
    return {"device": "cpu", "toy_network": "asymmetric spatial shifts, FP16", "lanes": [2, 4, 8],
            "repeats": REPEATS, "identical_ordered_views_and_logits_and_labels": True}


def verdict(runs):
    rates = {r["stage"]: r["windows_per_s"] for r in runs if r["status"] == "complete"}
    def matches(r):
        return (r["status"] == "complete" and
                all(t["logits_equal_to_serial_start"] and t["logits_equal_to_stage_first"] for t in r["timings"]))
    brackets = {r["stage"]: matches(r) for r in runs if r["stage"].startswith("serial_")}
    for r in runs:
        if r["status"] != "complete":
            r["passes_patch_gate"] = False
            continue
        r["exact_all_repeats_and_cases"] = matches(r)
        if "serial_start" in rates and "serial_end" in rates:
            r["speedup_vs_serial_start"] = r["windows_per_s"] / rates["serial_start"]
            r["speedup_vs_serial_end"] = r["windows_per_s"] / rates["serial_end"]
        if r["streams"] > 1:
            r["passes_patch_gate"] = bool(matches(r) and brackets.get("serial_start") and brackets.get("serial_end")
                                          and r["speedup_vs_serial_start"] >= 1.05 and r["speedup_vs_serial_end"] >= 1.05)
    return [r["streams"] for r in runs if r.get("passes_patch_gate")]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "gpu"))
    args = parser.parse_args()
    data = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline"))
    directory = setup_historical(data)
    out = HERE / "mirror-streams"
    out.mkdir(exist_ok=True)
    if args.mode == "gpu":
        signal.alarm(MAX_SECONDS)
    patches = load_patches(data)
    info = {"historical_model": str(directory), "input_directory": str(data / "nnUNet_preprocessed" / DATASET),
            "nnunet_paths": {key: os.environ[key] for key in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results")},
            "patch_starts": {case: start for case, (start, _) in patches.items()}, "patch_size": [SIZE] * 3,
            "forward_batch": 1, "mirror_views": 8, "repeats_per_patch": REPEATS,
            "gate": "All three measured repeats on three patches exactly equal serial start logits, serial end stable, "
                    "at least 1.05x both serial rates. Timing includes inverse flips and GPU accumulation in native order."}
    if args.mode == "check":
        from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
        labels = PlansManager(str(directory / "plans.json")).get_label_manager(json.loads((directory / "dataset.json").read_text()))
        info["cpu_check"] = check_cpu(labels)
        (out / "cpu.json").write_text(json.dumps(info, indent=2) + "\n")
        print(json.dumps(info))
        return
    predictor, uuid, checkpoint = compiled_predictor(directory)
    from torch._inductor import config
    if config.triton.cudagraphs:
        raise ValueError("Compiled forwards must have separate workspaces across streams; CUDA graph replay is enabled")
    patches = {key: x.to(predictor.device) for key, (_, x) in patches.items()}
    path = out / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    info.update(checkpoint=str(directory / "fold_0" / checkpoint), torch_version=torch.__version__,
                uuid=uuid, gpu=torch.cuda.get_device_name(), compiled=True, autocast="float16", warmup_windows=WARMUP,
                memory_margin_mib=MEMORY_MARGIN_MIB, region_overwrite_order=list(predictor.label_manager.regions_class_order),
                runs=[])
    references, previous, failed = None, None, False
    with torch.autocast("cuda", dtype=torch.float16):
        for stage, n in (("serial_start", 1), ("streams_2", 2), ("streams_4", 4), ("streams_8", 8), ("serial_end", 1)):
            info["running_stage"] = stage
            path.write_text(json.dumps(info, indent=2) + "\n")
            torch.cuda.empty_cache()
            forecast = None
            if n > 1:
                forecast = memory_forecast(n, {"batch": previous["streams"], "peak_reserved_mib": previous["peak_reserved_mib"]},
                                           torch.cuda.mem_get_info()[0] / 2**20, torch.cuda.memory_reserved() / 2**20)
                forecast["based_on_streams"] = forecast.pop("based_on_batch")
                if not forecast["fits"] or failed:
                    info["runs"].append({"stage": stage, "streams": n, "status": "skipped_memory", "forecast": forecast})
                    continue
            free_before = torch.cuda.mem_get_info()[0] / 2**20
            reserved_before = torch.cuda.memory_reserved() / 2**20
            try:
                lanes = [torch.cuda.Stream() for _ in range(n)] if n > 1 else []
                forward = (lambda x: streamed(predictor, x, lanes)) if lanes else predictor._internal_maybe_mirror_and_predict
                outputs, r = measure(predictor, patches, 1, uuid, forward=forward, audit_repeats=True, references=references)
            except torch.OutOfMemoryError:
                info["runs"].append({"stage": stage, "streams": n, "status": "out_of_memory", "forecast": forecast,
                                     "available_before_mib": free_before, "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20,
                                     "peak_reserved_mib": torch.cuda.max_memory_reserved()/2**20})
                failed = True
                if n == 1 and stage == "serial_start":
                    break
                continue
            if stage == "serial_start":
                references = outputs
            r["stage_first_vs_last"] = r.pop("serial_first_vs_last")
            r.update(stage=stage, streams=n, status="complete", available_before_mib=free_before, forecast=forecast,
                     available_after_mib=torch.cuda.mem_get_info()[0] / 2**20,
                     estimated_free_at_peak_reservation_mib=free_before + reserved_before - r["peak_reserved_mib"])
            info["runs"].append(r)
            previous = r
            print(stage, r["windows_per_s"], r["peak_reserved_mib"], flush=True)
    info["eligible_stream_counts_on_fixed_patches"] = verdict(info["runs"])
    info["running_stage"] = None
    path.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
