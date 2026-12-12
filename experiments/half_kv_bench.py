"""Time full 16-call Half Primus forwards with fresh queries and native or first-pass K/V."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

from experiments.baseline_summary import write_summary
from experiments.queue_half_kv import HERE, RESULT, SECONDS, SELECTION


CASE = "case_00000"
NATIVE, REUSE = "recompute", "first_pass_kv"
WARMUP = 4
WINDOWS = 24
ORDER = (NATIVE, REUSE, REUSE, NATIVE) * 2


def measured_block(network, x, torch):
    cuda = torch.cuda
    cuda.synchronize()
    cuda.empty_cache()
    baseline_allocated = cuda.memory_allocated()
    baseline_reserved = cuda.memory_reserved()
    network(x)
    cuda.synchronize()
    cuda.reset_peak_memory_stats()
    begin, end = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
    start = perf_counter()
    begin.record()
    for _ in range(WINDOWS - 1):
        network(x)
    logits = network(x)
    end.record()
    cuda.synchronize()
    wall = perf_counter() - start
    return logits[0].cpu(), {"windows": WINDOWS, "wall_s": wall, "windows_per_s": WINDOWS / wall,
                              "cuda_ms": begin.elapsed_time(end), "peak_allocated_mib": cuda.max_memory_allocated()/2**20,
                              "peak_reserved_mib": cuda.max_memory_reserved()/2**20,
                              "base_allocated_mib": baseline_allocated/2**20, "base_reserved_mib": baseline_reserved/2**20}


def compare(native, reused, labels):
    import torch
    if not torch.isfinite(native).all() or not torch.isfinite(reused).all():
        raise ValueError("Nonfinite compiled segmentation logits")
    ref = native.float()
    delta = reused.float() - ref
    a, b = (labels.convert_logits_to_segmentation(x) for x in (native, reused))
    return {"dtype": str(native.dtype), "shape": list(native.shape), "logits_relative_l2": float(delta.norm()/ref.norm()),
            "max_abs_by_region": delta.abs().flatten(1).amax(1).tolist(),
            "mean_abs_by_region": delta.abs().flatten(1).mean(1).tolist(),
            "logits_equal": torch.equal(native, reused), "changed_label_voxels": int((a != b).sum()),
            "total_voxels": a.numel(), "regions_class_order": list(labels.regions_class_order)}


def benchmark(info):
    import blosc2
    import torch
    from nnunetv2.utilities.helpers import set_default_inductor_cache_dir
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from experiments import half_kv_attention
    sys.path.insert(0, str(HERE / "pass-depth"))
    from half_kv import DATA, SHAPE, WIDTH, load_model, projection_counts, read_crop
    from half_trainer import COLIPRIHalfTrainer

    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-") or torch.cuda.device_count() != 1:
        raise ValueError("Half KV timing requires one reserved physical GPU")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    blosc2.set_nthreads(1)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    selection = json.loads(SELECTION.read_bytes())
    plans = PlansManager(str(DATA / "COLIPRIPlans.json"))
    weights = plans.plans["pretrain_info"]["checkpoint_path"]
    sources = list(COLIPRIHalfTrainer.middle_sources())
    if (selection["selected_middle_sources"] != sources or selection["weights"] != weights
            or Path(selection["plans"]) != DATA / "COLIPRIPlans.json"):
        raise ValueError("Half sources or pretrained weights differ from the training-crop selection")
    patch_book = json.loads((HERE / "pass-depth/cases.json").read_bytes())
    split = json.loads((DATA / "splits_final.json").read_bytes())[0]
    if CASE not in split["train"] or CASE in split["val"]:
        raise ValueError(f"Expected fold-0 training case: {CASE}")
    image = blosc2.open(str(DATA / "COLIPRIPlans_3d_fullres" / f"{CASE}.b2nd"), mode="r")
    x = read_crop(image, patch_book[CASE]["start"]).cuda()
    if x.shape != (1, 1, WIDTH, WIDTH, WIDTH) or x.dtype != torch.float32:
        raise ValueError("Unexpected training crop")
    model = load_model(COLIPRIHalfTrainer, plans).cuda()
    # The two module trees keep independent forward methods, sharing every weight and buffer allocation.
    tensors = (*model.parameters(), *model.buffers())
    copied = deepcopy(model, {id(t): t for t in tensors})
    if any(a is not b for a, b in zip(tensors, (*copied.parameters(), *copied.buffers()), strict=True)):
        raise ValueError("Timing variants must share the same resident weights and buffers")
    models = {NATIVE: model, REUSE: copied}
    labels = plans.get_label_manager(json.loads((DATA / "dataset.json").read_bytes()))
    info.update(checkpoint=str(weights), source_selection=str(SELECTION), middle_sources=sources,
                seed=17, model_parameters=sum(p.numel() for p in model.parameters()), model_weights="pretrained encoder; seed-17 untrained decoder",
                case=CASE, fold=0, subset="train", start=patch_book[CASE]["start"], input_shape=list(x.shape),
                gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                dtype="torch.autocast(cuda, float16), FP32 model and input", compile_backend="inductor, fullgraph=True, dynamic=False",
                warmups_per_mode=WARMUP, order=ORDER, windows_per_block=WINDOWS, stage="projection_counts",
                scope="One window, batch one, one unmirrored view, inference only. Resident input and shared weights. "
                      "Synchronized wall time includes the encoder and decoder; compilation, CPU comparisons and volume I/O excluded.")
    write_summary(info, RESULT)
    pairs = []
    current_kv = half_kv_attention.current_kv
    def capture_pair(attention, normalized, rope):
        pair = current_kv(attention, normalized, rope)
        pairs.append([{"shape": list(t.shape), "dtype": str(t.dtype), "bytes": t.numel()*t.element_size()} for t in pair])
        return pair

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16), half_kv_attention.first_pass_kv(copied):
        counts = {}
        for mode, net in models.items():
            with projection_counts(net) as calls, patch.object(half_kv_attention, "current_kv", capture_pair):
                net(x)
            counts[mode] = calls
        if (counts[NATIVE] != dict(q_proj=16, k_proj=16, v_proj=16) or counts[REUSE] != dict(q_proj=16, k_proj=7, v_proj=7)
                or len(pairs) != 3 or any(t["shape"] != list(SHAPE) or t["dtype"] != "torch.float16" for pair in pairs for t in pair)):
            raise ValueError(f"Unexpected GPU projection trace: {counts}, {pairs}")
        info.update(eager_cuda_projection_calls_per_window=counts, cached_first_pass_pairs=pairs,
                    theoretical_three_pair_resident_bytes=sum(t["bytes"] for pair in pairs for t in pair))
        set_default_inductor_cache_dir()
        chosen, outputs = {}, {}
        for mode, net in models.items():
            info["stage"] = f"compile_and_warmup_{mode}"
            write_summary(info, RESULT)
            start = perf_counter()
            chosen[mode] = torch.compile(net, backend="inductor", fullgraph=True, dynamic=False)
            for _ in range(WARMUP - 1):
                chosen[mode](x)
            outputs[mode] = chosen[mode](x)[0].cpu()
            torch.cuda.synchronize()
            info.setdefault("compile_and_warmup_s", {})[mode] = perf_counter() - start
        info["compiled_output_comparison"] = compare(outputs[NATIVE], outputs[REUSE], labels)
        for iteration, mode in enumerate(ORDER):
            info["stage"] = f"timing_{iteration+1}_{mode}"
            write_summary(info, RESULT)
            result, row = measured_block(chosen[mode], x, torch)
            row.update(mode=mode, block=iteration+1, repeats_warmup_logits=torch.equal(result, outputs[mode]))
            info["runs"].append(row)
    rates = {}
    for mode in models:
        rows = [r for r in info["runs"] if r["mode"] == mode]
        wall = sum(r["wall_s"] for r in rows)
        windows = sum(r["windows"] for r in rows)
        rates[mode] = {"windows": windows, "wall_s": wall, "windows_per_s": windows/wall,
                       "peak_allocated_mib": max(r["peak_allocated_mib"] for r in rows),
                       "peak_reserved_mib": max(r["peak_reserved_mib"] for r in rows)}
    info.update(summary=rates, speedup=rates[REUSE]["windows_per_s"]/rates[NATIVE]["windows_per_s"],
                status="complete", stage=None)


if __name__ == "__main__":
    start = perf_counter()
    info = {"status": "running", "stage": "loading", "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "max_wall_seconds": SECONDS, "runs": []}
    write_summary(info, RESULT)
    try:
        benchmark(info)
    except Exception as exc:
        info.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        info["process_wall_s"] = perf_counter() - start
        write_summary(info, RESULT)
