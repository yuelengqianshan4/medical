"""Wave 2 clinical VLM retention and matched lung segmentation entry points."""
import argparse
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    jobs = parser.add_subparsers(dest="job", required=True)
    jobs.add_parser("vlm")
    lung = jobs.add_parser("lung")
    lung.add_argument("--arm", choices=("S0", "S2a", "E2"), required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    for directory in (here.parent / "stage2", here.parent / "stage1", here.parent / "infra", here.parent):
        sys.path.append(str(directory))
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("0", "1"):
        raise RuntimeError("A Wave 2 worker requires one physical GPU assigned by the queue")
    import torch
    from train_clean import mixed_order_off
    torch.set_num_threads(2)
    torch.manual_seed(17)
    with mixed_order_off():
        if args.job == "lung":
            from transfer_lung import run
            run(args.arm)
        else:
            from transfer_vlm import run
            run()


if __name__ == "__main__":
    main()
