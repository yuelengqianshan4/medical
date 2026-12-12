"""Choose a two-block middle initialization on four previously fixed COLIPRI training crops."""
import argparse
import json
import sys
from pathlib import Path
from statistics import mean

import blosc2
import torch

from experiments.baseline_summary import write_summary


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "relaxed-init"))
from screen import DATA, load_model


MIDDLE = {"stepwise": (6, 9), "later": (8, 9), "earlier": (6, 7)}
HALF = {"spanning": (2, 7, 13), "earlier": (2, 6, 10), "later": (5, 9, 13)}


@torch.inference_mode()
def main(half=False, device_name="cuda"):
    device = torch.device(device_name)
    if device.type == "cpu":
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        blosc2.set_nthreads(1)
    model, weights = load_model()
    model.to(device)
    original = list(model.eva.blocks)
    choices = HALF if half else MIDDLE
    start, end, repeats = (2, 14, 4) if half else (6, 10, 2)
    orders = {"teacher": tuple(range(16)), **{
        name: (*range(start), *(sources * repeats), *range(end, 16)) for name, sources in choices.items()}}
    if not half:
        orders["archived_tail"] = (*range(12), 12, 15, 12, 15)
    crops = json.loads((HERE / "pass-depth/cases.json").read_text())
    train = json.loads((DATA / "splits_final.json").read_text())[0]["train"]
    if len(crops) != 4 or not set(crops).issubset(train):
        raise ValueError("Expected four fixed fold-0 training crops")
    results = {}
    outputs = []
    handle = model.eva.norm.register_forward_hook(lambda _, __, out: outputs.append(out.detach()))
    try:
        for case, crop in crops.items():
            src = blosc2.open(str(DATA / "COLIPRIPlans_3d_fullres" / f"{case}.b2nd"), mode="r")
            bounds = tuple(slice(i, i + 160) for i in crop["start"])
            x = torch.from_numpy(src[(slice(None), *bounds)]).unsqueeze(0).contiguous().to(device)
            if tuple(x.shape) != (1, 1, 160, 160, 160):
                raise ValueError(f"Unexpected crop at {case}")
            errors = {}
            for name, order in orders.items():
                model.eva.blocks = torch.nn.ModuleList([original[i] for i in order])
                model(x)
                features, = outputs
                outputs.clear()
                if name == "teacher":
                    reference = features
                relative = ((features - reference).norm() / reference.norm()).item()
                if not torch.isfinite(torch.tensor(relative)):
                    raise ValueError(f"Nonfinite {name} error for {case}")
                errors[name] = relative
            results[case] = errors
            print(case, errors, flush=True)
    finally:
        handle.remove()
    averages = {name: mean(row[name] for row in results.values()) for name in orders}
    winner = min(choices, key=averages.get)
    report = {"metric": "final normalized pretrained features relative L2, equal weight per training crop",
              "plans": str(DATA / "COLIPRIPlans.json"), "weights": weights,
              "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
              "dtype": str(next(model.parameters()).dtype), "torch": torch.__version__,
              "crop_file": str(HERE / "pass-depth/cases.json"), "source_orders": orders, "cases": results,
              "means": averages, "selected": winner, "selected_middle_sources": choices[winner]}
    output = "half-init.json" if half else "middle-init.json"
    write_summary(report, HERE / "loop-audit" / output)
    print(winner, choices[winner], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--half", action="store_true", help="Screen the registered seven-block layouts")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    main(args.half, args.device)
