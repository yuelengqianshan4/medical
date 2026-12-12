"""Benchmark grouping the eight nnU-Net mirror views of one fixed validation patch."""
import argparse
from datetime import datetime, timezone
from itertools import combinations
import json
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
from time import perf_counter

import blosc2
import torch

from normalization_patches import CASES, CONFIG, DATASET, HERE, MODEL, SIZE


BATCHES = (1, 2, 4, 8)
WARMUP = 2
REPEATS = 3
MAX_SECONDS = 480
MEMORY_MARGIN_MIB = 2048


def grouped(predictor, x, batch):
    mirror_dims = [a + 2 for a in predictor.allowed_mirroring_axes]
    views = [axes for n in range(len(mirror_dims) + 1) for axes in combinations(mirror_dims, n)]
    prediction = None
    for start in range(0, len(views), batch):
        chunk = views[start:start + batch]
        inputs = [x.flip(dims) if dims else x for dims in chunk]
        outputs = predictor.network(torch.cat(inputs) if len(inputs) > 1 else inputs[0])
        for i, dims in enumerate(chunk):
            output = outputs[i:i + 1]
            if dims:
                output = output.flip(dims)
            if prediction is None:
                prediction = output.clone()
            else:
                prediction += output
        del inputs, outputs, output
    return prediction.div_(len(views))


def load_patches(data, *, preprocessed=None):
    directory = (preprocessed if preprocessed is not None else data / "nnUNet_preprocessed") / DATASET / CONFIG
    result = {}
    for case in CASES:
        info = json.loads((HERE / "normalization-patches" / f"{case}.json").read_text())
        image = blosc2.open(str(directory / f"{case}.b2nd"), mode="r")
        start = info["patch_start"]
        crop = (slice(None), *(slice(i, i + SIZE) for i in start))
        x = torch.from_numpy(image[crop]).unsqueeze(0).contiguous()
        if (list(image.shape[1:]) != info["volume_shape"] or x.shape != (1, 1, SIZE, SIZE, SIZE)
                or x.dtype != torch.float32 or not torch.isfinite(x).all()):
            raise ValueError(f"Invalid validation crop for {case}")
        result[case] = (start, x)
    return result


def cpu_check(labels):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    calls = []

    def model(x):
        calls.extend(row.clone() for row in x)
        return torch.cat([x - 0.75 * x.roll(i + 1, d) for i, d in enumerate((2, 3, 4))], dim=1)

    predictor = nnUNetPredictor(device=torch.device("cpu"), perform_everything_on_device=False)
    predictor.network = model
    predictor.allowed_mirroring_axes = (0, 1, 2)
    x = torch.randn((1, 1, 7, 9, 11), generator=torch.Generator().manual_seed(17))
    reference = predictor._internal_maybe_mirror_and_predict(x)
    expected_inputs = calls.copy()
    if len(expected_inputs) != 8:
        raise ValueError("Expected eight upstream mirror views")
    for batch in BATCHES:
        calls.clear()
        result = grouped(predictor, x, batch)
        torch.testing.assert_close(torch.stack(calls), torch.stack(expected_inputs), rtol=0, atol=0)
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
        torch.testing.assert_close(labels.convert_logits_to_segmentation(result[0]),
                                   labels.convert_logits_to_segmentation(reference[0]), rtol=0, atol=0)
    return {"model": "asymmetric spatial shifts", "shape": list(x.shape), "verified_batches": BATCHES,
            "ordered_views_equal": True, "max_abs_logit_delta": 0, "changed_label_voxels": 0}


def differences(reference, result, labels):
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite mirror-averaged logits")
    delta = (result.float() - reference.float()).abs().flatten(1)
    before = labels.convert_logits_to_segmentation(reference)
    after = labels.convert_logits_to_segmentation(result)
    return {"mean_abs_by_region": delta.mean(1).tolist(), "max_abs_by_region": delta.amax(1).tolist(),
            "hard_label_changes": int((before != after).sum()), "voxel_count": before.numel()}


def clocks(uuid):
    query = ("clocks.current.sm", "clocks.current.memory", "utilization.gpu", "memory.used")
    cmd = ["nvidia-smi", "-i", uuid, "--query-gpu=" + ",".join(query), "--format=csv,noheader,nounits"]
    values = subprocess.check_output(cmd, text=True, timeout=5).strip().split(",")
    return dict(zip(("sm_mhz", "memory_mhz", "gpu_util_percent", "device_used_mib"), map(int, values), strict=True))


def memory_forecast(batch, previous, free_mib, reserved_mib):
    projected = previous["peak_reserved_mib"] * batch / previous["batch"]
    additional = max(0, projected - reserved_mib)
    remaining = free_mib - additional
    return {"based_on_batch": previous["batch"], "projected_peak_reserved_mib": projected,
            "free_mib": free_mib, "currently_reserved_mib": reserved_mib,
            "projected_free_mib": remaining, "required_free_mib": MEMORY_MARGIN_MIB,
            "fits": remaining >= MEMORY_MARGIN_MIB}


def measure(predictor, patches, batch, uuid, forward=None, audit_repeats=False, references=None):
    if forward is None:
        forward = predictor._internal_maybe_mirror_and_predict if batch == 1 else lambda x: grouped(predictor, x, batch)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for _ in range(WARMUP):
        forward(next(iter(patches.values())))
    torch.cuda.synchronize()
    warm_seconds = perf_counter() - start
    records, samples, outputs, last_serial = [], [], {}, {}
    for repeat in range(REPEATS):
        for case, x in patches.items():
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            start = perf_counter()
            begin.record()
            result = forward(x)
            end.record()
            torch.cuda.synchronize()
            seconds = perf_counter() - start
            records.append({"case": case, "repeat": repeat + 1, "wall_s": seconds, "gpu_ms": begin.elapsed_time(end)})
            if audit_repeats or repeat == 0 or (batch == 1 and repeat == REPEATS - 1):
                cpu = result[0].cpu()
                if repeat == 0:
                    outputs[case] = cpu
                elif batch == 1 and repeat == REPEATS - 1:
                    last_serial[case] = cpu
                if audit_repeats:
                    ref = (references if references is not None else outputs)[case]
                    records[-1].update(
                        logits_equal_to_serial_start=torch.equal(ref, cpu),
                        logits_equal_to_stage_first=torch.equal(outputs[case], cpu),
                        versus_serial_start=differences(ref, cpu, predictor.label_manager),
                    )
            del result
        samples.append(clocks(uuid))
    times = [r["wall_s"] for r in records]
    repeat_deltas = {case: differences(outputs[case], value, predictor.label_manager)
                     for case, value in last_serial.items()}
    return outputs, {"batch": batch, "warmup_wall_s": warm_seconds, "timings": records, "after_repeat": samples,
                     "serial_first_vs_last": repeat_deltas,
                     "median_window_wall_s": median(times), "windows_per_s": len(times) / sum(times),
                     "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                     "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}


def setup_historical(data):
    os.environ.update(nnUNet_extTrainer=str(HERE.parent / "trainers"), nnUNet_raw=str(data / "nnUNet_raw"),
                      nnUNet_preprocessed=str(data / "nnUNet_preprocessed"), nnUNet_results=str(data / "nnUNet_results"))

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    blosc2.set_nthreads(1)
    return data / "nnUNet_results" / DATASET / MODEL


def compiled_predictor(model_dir):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.utilities.helpers import is_optimized_module

    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not uuid.startswith("GPU-") or "," in uuid:
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to the UUID of one available GPU")
    active_pids = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-compute-apps=pid",
                                           "--format=csv,noheader,nounits"], text=True, timeout=5).strip()
    if active_pids:
        raise SystemExit(f"Selected GPU has active compute processes: {active_pids}")
    if torch.cuda.device_count() != 1:
        raise SystemExit(f"CUDA cannot see exactly one GPU for {uuid}")
    os.environ["nnUNet_compile"] = "1"  # formal trainer validation uses its already compiled network
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    predictor = nnUNetPredictor(device=torch.device("cuda", 0), use_mirroring=True, allow_tqdm=False)
    checkpoint = "checkpoint_final.safetensors"
    predictor.initialize_from_trained_model_folder(str(model_dir), (0,), checkpoint)
    predictor.network.to(predictor.device).eval()
    if not is_optimized_module(predictor.network) or tuple(predictor.allowed_mirroring_axes) != (0, 1, 2):
        raise ValueError("Expected the compiled fold-0 model with all three mirror axes")
    return predictor, uuid, checkpoint


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "gpu"))
    args = parser.parse_args()
    data = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline"))
    output = HERE / "mirror-batch"
    output.mkdir(exist_ok=True)
    model_dir = setup_historical(data)
    if args.mode == "gpu":
        signal.alarm(MAX_SECONDS)
    patches = load_patches(data)
    info = {"patch_starts": {case: start for case, (start, _) in patches.items()}, "patch_size": [SIZE] * 3}
    if args.mode == "check":
        from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

        plans = PlansManager(str(model_dir / "plans.json"))
        labels = plans.get_label_manager(json.loads((model_dir / "dataset.json").read_text()))
        info.update(cpu_check(labels), region_overwrite_order=list(labels.regions_class_order))
        previous = {"batch": 2, "peak_reserved_mib": 4096}
        if (memory_forecast(4, previous, 8191, 2048)["fits"] or
                not memory_forecast(4, previous, 8192, 2048)["fits"]):
            raise ValueError("Unexpected result at the 2 GiB free-memory boundary")
        (output / "cpu.json").write_text(json.dumps(info, indent=2) + "\n")
        print(json.dumps(info))
        return

    predictor, uuid, checkpoint = compiled_predictor(model_dir)
    patches = {case: x.to(predictor.device) for case, (_, x) in patches.items()}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = output / f"{stamp}.json"
    info.update(gpu=torch.cuda.get_device_name(), uuid=uuid, torch_version=torch.__version__,
                checkpoint=str(model_dir / "fold_0" / checkpoint), autocast="float16", compiled=True,
                region_overwrite_order=list(predictor.label_manager.regions_class_order), warmup_windows=WARMUP,
                repeats_per_patch=REPEATS, wall_limit_seconds=MAX_SECONDS, runs=[],
                vram_scope="Model, resident input patches, mirror batching, warmup and measured forwards. "
                           "Full-volume sliding-window accumulators and export buffers are excluded.")
    previous = None
    failed_batch = None
    with torch.autocast("cuda", dtype=torch.float16):
        for stage, batch in (("serial_start", 1), ("batch_2", 2), ("batch_4", 4), ("batch_8", 8), ("serial_end", 1)):
            info["running_stage"] = stage
            path.write_text(json.dumps(info, indent=2) + "\n")
            torch.cuda.empty_cache()
            forecast = None
            if batch > 1:
                free_mib = torch.cuda.mem_get_info()[0] / 2**20
                forecast = memory_forecast(batch, previous, free_mib, torch.cuda.memory_reserved() / 2**20)
                if not forecast["fits"] or failed_batch:
                    info["runs"].append({"stage": stage, "batch": batch, "status": "skipped_memory",
                                         "forecast": forecast, "prior_oom_batch": failed_batch})
                    continue
            try:
                outputs, record = measure(predictor, patches, batch, uuid)
            except torch.OutOfMemoryError:
                info["runs"].append({"stage": stage, "batch": batch, "status": "out_of_memory", "forecast": forecast})
                failed_batch = batch
                if stage == "serial_start":
                    break
                continue
            record.update(stage=stage, forecast=forecast)
            if stage == "serial_start":
                references = outputs
                serial_rate = record["windows_per_s"]
            record["versus_serial"] = {case: differences(references[case], value, predictor.label_manager)
                                       for case, value in outputs.items()}
            record["speedup_vs_serial_start"] = record["windows_per_s"] / serial_rate
            info["runs"].append(record)
            previous = record
            if stage == "serial_end":
                end_rate = record["windows_per_s"]
                info["serial_throughput_drift_percent"] = 100 * (end_rate / serial_rate - 1)
                for run in info["runs"]:
                    if "windows_per_s" in run:
                        run["speedup_vs_serial_end"] = run["windows_per_s"] / end_rate
            print(batch, record["windows_per_s"], record["peak_allocated_mib"], flush=True)
    info["running_stage"] = None
    path.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
