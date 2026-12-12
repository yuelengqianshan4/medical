"""Measure paired changes on tumor-centered validation patches with the historical final weights."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import blosc2
import numpy as np
import torch
from dynamic_network_architectures.architectures.primus import Primus
from nnunetv2.utilities.checkpoints import load_network_weights
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from scipy.ndimage import find_objects, label


HERE = Path(__file__).resolve().parent
DATASET = "Dataset220_KiTS2023"
MODEL = "COLIPRIPrimusTrainer__COLIPRIPlans__3d_fullres"
CONFIG = "COLIPRIPlans_3d_fullres"
CASES = ("case_00009", "case_00180", "case_00484")
SIZE = 160


def tumor_patch(seg):
    foreground = seg[0] == 2
    box = find_objects(foreground, max_label=1)[0]
    components, _ = label(foreground[box])
    largest = np.bincount(components.ravel())[1:].argmax() + 1
    extent = find_objects(components)[largest - 1]
    center = [int(b.start + (e.start + e.stop - 1) // 2) for b, e in zip(box, extent)]
    start = [max(0, min(p - SIZE // 2, n - SIZE)) for p, n in zip(center, foreground.shape)]
    return start, int(foreground.sum())


def tumor_metrics(seg, ref):
    tumor = seg == 2
    tp = int(np.count_nonzero(tumor & ref))
    n = int(np.count_nonzero(tumor))
    n_ref = int(np.count_nonzero(ref))
    return {"predicted": n, "TP": tp, "FP": n - tp, "FN": n_ref - tp, "dice": 2 * tp / (n + n_ref)}


@torch.inference_mode()
def paired_case(case, datasets, model, labels):
    segs = [blosc2.open(str(root / CONFIG / f"{case}_seg.b2nd"), mode="r") for root in datasets]
    start, total = tumor_patch(segs[0])
    crop = (slice(None), *(slice(i, i + SIZE) for i in start))
    ref, other_ref = [volume[crop][0] for volume in segs]
    if segs[0].shape != segs[1].shape or not np.array_equal(ref, other_ref):
        raise ValueError(f"Reference geometry or mask changed for {case}")
    truth = ref == 2
    inputs, outputs, masks, seconds = [], [], [], []
    for root in datasets:
        image = blosc2.open(str(root / CONFIG / f"{case}.b2nd"), mode="r")
        x = torch.from_numpy(image[crop]).unsqueeze(0)
        if image.shape != segs[0].shape or x.shape != (1, 1, SIZE, SIZE, SIZE) or x.dtype != torch.float32:
            raise ValueError(f"Unexpected CT patch in {root} for {case}")
        t = perf_counter()
        logits = model(x)[0]
        seconds.append(perf_counter() - t)
        if logits.dtype != torch.float32 or not torch.isfinite(logits).all():
            raise ValueError(f"Unexpected logits for {case}")
        inputs.append(x)
        outputs.append(logits)
        masks.append(labels.convert_logits_to_segmentation(logits).numpy())
    x_delta = (inputs[1] - inputs[0]).abs()
    d = (outputs[1] - outputs[0]).abs().flatten(1)
    first, second = masks
    transitions = np.bincount((first * 4 + second).ravel(), minlength=16).reshape(4, 4)
    gained = (first != 2) & (second == 2)
    lost = (first == 2) & (second != 2)
    return {
        "case": case, "volume_shape": list(segs[0].shape[1:]), "patch_start": start,
        "reference_tumor_in_patch": int(truth.sum()), "reference_tumor_in_volume": total,
        "input_abs_diff_mean": x_delta.mean().item(), "input_abs_diff_max": x_delta.max().item(),
        "logit_abs_diff_mean_by_region": d.mean(1).tolist(), "logit_abs_diff_max_by_region": d.amax(1).tolist(),
        "label_transitions_rows_historical_columns_train_only": transitions.tolist(),
        "changed_label_voxels": int(np.count_nonzero(first != second)),
        "gained_tumor_within_gt": int(np.count_nonzero(gained & truth)),
        "lost_tumor_within_gt": int(np.count_nonzero(lost & truth)),
        "gained_tumor_outside_gt": int(np.count_nonzero(gained & ~truth)),
        "lost_tumor_outside_gt": int(np.count_nonzero(lost & ~truth)),
        "historical_tumor": tumor_metrics(first, truth), "train_only_tumor": tumor_metrics(second, truth),
        "forward_seconds": seconds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--new-root", type=Path, default=HERE / "fold0-data")
    args = parser.parse_args()
    data = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline"))
    datasets = [data / "nnUNet_preprocessed" / DATASET, args.new_root / DATASET]
    model_dir = data / "nnUNet_results" / DATASET / MODEL
    checkpoint = model_dir / "fold_0" / "checkpoint_final.safetensors"
    plans = PlansManager(str(model_dir / "plans.json"))
    labels = plans.get_label_manager(json.loads((model_dir / "dataset.json").read_text()))
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    blosc2.set_nthreads(1)
    model = Primus(input_channels=1, num_classes=labels.num_segmentation_heads,
                   **plans.get_configuration("3d_fullres").network_arch_init_kwargs)
    model.load_state_dict(load_network_weights(str(checkpoint)), strict=True)
    model.eval()
    output = HERE / "normalization-patches"
    output.mkdir(exist_ok=True)
    for case in args.cases:
        item = paired_case(case, datasets, model, labels)
        item.update(checkpoint=str(checkpoint), device="cpu", dtype="float32", threads=4,
                    patch_size=[SIZE] * 3, region_order=["kidney_and_masses", "masses", "tumor"],
                    pytorch=torch.__version__)
        (output / f"{case}.json").write_text(json.dumps(item, indent=2, allow_nan=False) + "\n")
        print(case, item["forward_seconds"], item["historical_tumor"], item["train_only_tumor"], flush=True)


if __name__ == "__main__":
    main()
