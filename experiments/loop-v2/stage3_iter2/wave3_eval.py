"""Frozen historical and Wave-3 endpoints on the same 98 native-grid KiTS23 cases."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from iter2_runtime import DATA, ROOT, atomic_json, bootstrap, file_sha, io_slot, utc

VARIANTS = ("Frozen_S0_150ep", "Frozen_H1_150ep", "E2_V2_75ep", "E2_V2_150ep", "S2a_0.1A_150ep")


def load_model(name):
    import torch
    import pilot_runner as pilot
    from e1_models import Dense, official
    from models_iter2 import ElasticLoopV2
    from nnunetv2.utilities.checkpoints import load_network_weights, read_checkpoint_metadata
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    if name.startswith("Frozen_"):
        if name == "Frozen_S0_150ep":
            from colipri_trainer import COLIPRIPrimusTrainer as trainer
            path = pilot.CKPT
            if file_sha(path) != pilot.FROZEN_SHA:
                raise ValueError("Frozen S0 seed-17 digest disagrees with its provenance")
        else:
            from loop_trainer import COLIPRILoopTrainer as trainer
            path = (DATA / "loop/baseline-s17/nnUNet_results/Dataset220_KiTS2023" /
                    "COLIPRILoopTrainer__COLIPRIPlans__3d_fullres/fold_0/checkpoint_final.safetensors")
        meta = read_checkpoint_metadata(str(path))
        if (meta["trainer_name"], meta["current_epoch"], meta["fold"]) != (trainer.__name__, 150, 0):
            raise ValueError(f"Frozen 150ep checkpoint metadata mismatch: {name}")
        manager = PlansManager(str(path.parents[1] / "plans.json"))
        net = trainer.build_network_architecture(manager, manager.get_configuration("3d_fullres"), 1, 3)
        net.load_state_dict(load_network_weights(str(path), "cpu"), strict=True)
        source = {"seed": 17, "trainer": meta["trainer_name"], "current_epoch": meta["current_epoch"],
                  "fold": meta["fold"], "mirror_axes_in_checkpoint": meta["inference_allowed_mirroring_axes"]}
    else:
        path = ROOT / "Wave3" / f"{name}.pt"
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        steps = 9375 if name == "E2_V2_75ep" else 18750
        if state["steps"] != steps or state["seed"] != 17:
            raise ValueError(f"Unexpected training checkpoint at {path}")
        net = Dense(official(), "S2a") if name.startswith("S2a") else ElasticLoopV2(official())
        net.load_state_dict(state["model"], strict=True)
        source = {"seed": state["seed"], "steps": steps, "train_patches": steps * 4,
                  "arm": state["arm"], "depth": 8 if name.startswith("S2a") else 16}
    return net.eval().requires_grad_(False), {"path": str(path), "sha256": file_sha(path), **source}


def evaluate(name):
    import torch
    from bench_clean import Policy, forward_volume
    from data_stage import resolve_data_dir
    from e1_eval import aggregate_background, background_counts, seconds
    import evaluate as stage1
    import fast_val as fv
    import pilot_runner as pilot
    if torch.cuda.device_count() != 1:
        raise RuntimeError("A single scheduler-assigned GPU is required")
    device = torch.device("cuda:0")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    with io_slot():
        net, source = load_model(name)
    net = net.to(device)
    # Mark only the batch axis dynamic, including partial final window groups.
    compiled = torch.compile(net, dynamic=True, fullgraph=True, options={"triton.cudagraphs": False})

    def predict(image):
        for dim in range(1, image.ndim):
            torch._dynamo.mark_static(image, dim)
        return stage1.logits(compiled(image))

    depth = 8 if name.startswith("S2a") else 16
    policy = Policy(name, predict, depth=depth)
    data, val = fv.check_data(SimpleNamespace(data_dir=resolve_data_dir(), mode="fast_1view",
                                               calibration_cases=False, cases=None, limit=None))
    order = fv.workload_order(val, data)
    if len(order) != 98 or len(set(order)) != 98:
        raise ValueError("Incomplete KiTS fold-0 evaluation cohort")
    geometry = stage1.plans(fv)
    gauss = fv.gaussian(device)
    transfer = torch.cuda.Stream(device=device)
    pilot._surface_impl()
    pilot._diameters()
    directory = ROOT / "Wave3"
    path = directory / f"{name}_eval.json"
    report = {"status": "evaluating", "checkpoint": source, "started_utc": utc(),
              "arm": name, "protocol": "fast_1view", "overlap": .5, "batch": 8, "depth": depth,
              "grid": "native", "precision": "BF16, Flash SDPA, FP16 Gaussian",
              "physical_device": str(torch.cuda.get_device_properties(device).uuid),
              "cases": {}, "case_order": order}
    atomic_json(path, report)

    def score(case, props, bundle):
        host, _, end = bundle["native"]
        end.synchronize()
        pred = host.numpy()
        with io_slot():
            clinical = pilot.native_case_metrics(case, pred, props)
        return {"metrics": clinical, "background": background_counts(pred.shape, clinical)}

    pending = deque()

    def collect():
        case, windows, times, work = pending.popleft()
        report["cases"][case] = {**work.result(), "spatial_windows": windows, "gpu_model_seconds": seconds(times)}
        if len(report["cases"]) % 10 == 0:
            atomic_json(path, report)
            print(f"{name}: {len(report['cases'])}/98", flush=True)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16), fv.sdpa_scope("flash"), \
            ThreadPoolExecutor(max_workers=2) as pool:
        for case in order:
            with io_slot():
                _, props, image, _, _ = fv.read_case(data, case, True)
            logits, coords, _, times = forward_volume(policy, image, fv, device, gauss)
            bundle = fv.copy_for_export(logits, props, geometry, device, transfer, "gpu")
            pending.append((case, len(coords), times, pool.submit(score, case, props, bundle)))
            del image, logits, bundle
            if len(pending) >= 3:
                collect()
        while pending:
            collect()
    rows = report["cases"]
    windows = sum(row["spatial_windows"] for row in rows.values())
    if set(rows) != set(val) or windows != 9949:
        raise RuntimeError("Mismatched validation window manifest")
    clinical = pilot.aggregate_case_metrics({case: row["metrics"] for case, row in rows.items()})
    report.update(status="complete", finished_utc=utc(), complete_cases=len(rows), spatial_windows=windows,
                  clinical=clinical, mean_fg_dice=clinical["mean_fg_dice"], tumor_dice=clinical["regions"]["tumor"]["dice"],
                  small_tumor=clinical["small_tumor"], cyst_positive=clinical["cyst_positive"],
                  case_00417=clinical["case_00417"], background=aggregate_background(rows))
    atomic_json(path, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=VARIANTS)
    args = parser.parse_args()
    bootstrap()
    evaluate(args.model)
