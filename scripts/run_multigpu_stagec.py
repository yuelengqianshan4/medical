#!/usr/bin/env python3
"""Portable multi-GPU / multi-machine Stage-C & multi-seed dispatcher.

Supports launching matched native-paper 150ep runs (S0, H_6x2, H_4x3) across any subset
of GPUs on A6000s (2x96G) or 4090s (4x48G) without modifying hardcoded single-host scripts.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def query_gpus():
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.free,memory.total,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).strip()
    rows = []
    for line in out.splitlines():
        idx, uuid, free_mib, total_mib, util, temp = [x.strip() for x in line.split(",")]
        rows.append(
            {
                "index": int(idx),
                "uuid": uuid,
                "free_mib": int(free_mib),
                "total_mib": int(total_mib),
                "util": int(util),
                "temp_c": int(temp),
            }
        )
    return rows


def build_env(root: Path, out_dir: Path, py_bin: Path, gpu_uuid: str, seed: int):
    env = os.environ.copy()
    tmp = out_dir / "tmp"
    for d in (
        tmp,
        out_dir / "inductor",
        out_dir / "triton",
        out_dir / "hf",
        out_dir / "cache/torch",
        out_dir / "cache/cuda",
        out_dir / "cache/mpl",
        out_dir / "cache/numba",
        out_dir / "logs",
    ):
        d.mkdir(parents=True, exist_ok=True)
    env.update(
        {
            "ROOT": str(root),
            "OUT": str(out_dir),
            "PY": str(py_bin),
            "PRIMUS_DATA_ROOT": str(out_dir),
            "PRIMUS_SEED": str(seed),
            "PYTHONHASHSEED": str(seed),
            "PRIMUS_NUM_GPUS": "1",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": gpu_uuid,
            "NVIDIA_VISIBLE_DEVICES": gpu_uuid,
            "TMPDIR": str(tmp),
            "TMP": str(tmp),
            "TEMP": str(tmp),
            "TORCHINDUCTOR_CACHE_DIR": str(out_dir / "inductor"),
            "TRITON_CACHE_DIR": str(out_dir / "triton"),
            "HF_HOME": str(out_dir / "hf"),
            "XDG_CACHE_HOME": str(out_dir / "cache"),
            "TORCH_HOME": str(out_dir / "cache/torch"),
            "CUDA_CACHE_PATH": str(out_dir / "cache/cuda"),
            "MPLCONFIGDIR": str(out_dir / "cache/mpl"),
            "NUMBA_CACHE_DIR": str(out_dir / "cache/numba"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "MKL_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "TORCHINDUCTOR_COMPILE_THREADS": "8",
            "nnUNet_raw": str(out_dir / "nnUNet_raw"),
            "nnUNet_preprocessed": str(out_dir / "nnUNet_preprocessed"),
            "nnUNet_results": str(out_dir / "nnUNet_results"),
            "nnUNet_extTrainer": str(root / "trainers"),
            "nnUNet_n_proc_DA": "8",
            "nnUNet_def_n_proc": "2",
            "nnUNet_compile": "true",
            "PYTHONPATH": ":".join(
                [
                    str(root / "experiments/loop-v2/com_loop_stagec"),
                    str(root),
                    str(root / "experiments/loop-v2/com_loop"),
                    str(root / "trainers"),
                ]
            ),
            "PATH": f"{py_bin.parent}:{env.get('PATH', '')}",
        }
    )
    return env


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--out", type=Path, required=True, help="Data/output root (e.g. /data2/... or /data/ddw/...)")
    ap.add_argument("--python", type=Path, default=Path(sys.executable))
    ap.add_argument("--gpus", default="auto", help="'auto' or comma-separated physical GPU indices (e.g. '0,1,2,3')")
    ap.add_argument("--min-free-mib", type=int, default=24000, help="Minimum free VRAM (MiB) required per slot")
    ap.add_argument("--mem-fraction", type=float, default=0.45, help="Per-process CUDA memory fraction")
    ap.add_argument(
        "--jobs",
        nargs="+",
        required=True,
        help="Job specs in DATASET:ARM[:SEED] format, e.g. Hepatic:S0:17 Hepatic:H_6x2:17 KiTS23:H_6x2:17",
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    gpus = query_gpus()
    if args.gpus == "auto":
        eligible = [g for g in gpus if g["free_mib"] >= args.min_free_mib and g["temp_c"] < 87]
    else:
        wanted = {int(x) for x in args.gpus.split(",") if x.strip()}
        eligible = [g for g in gpus if g["index"] in wanted and g["free_mib"] >= args.min_free_mib]

    if not eligible:
        raise SystemExit(f"No eligible GPUs with >= {args.min_free_mib} MiB free. Current GPUs: {gpus}")

    plan = []
    for i, spec in enumerate(args.jobs):
        parts = spec.split(":")
        dataset, arm = parts[0], parts[1]
        seed = int(parts[2]) if len(parts) > 2 else 17
        gpu_info = eligible[i % len(eligible)]
        plan.append({"dataset": dataset, "arm": arm, "seed": seed, "gpu": gpu_info})

    print(json.dumps({"eligible_gpus": eligible, "dispatch_plan": plan}, indent=2))
    if args.dry_run:
        return

    procs = []
    code_snippet = (
        "import os, torch, torch._inductor.config as cfg; "
        "[setattr(cfg.triton, k, False) for k in ('mix_order_reduction','mix_order_reductions') if hasattr(cfg.triton, k)]; "
        f"torch.cuda.set_per_process_memory_fraction({args.mem_fraction}, 0); "
        "import native_train, sys; native_train.run(sys.argv[1], sys.argv[2])"
    )
    for item in plan:
        ds, arm, seed, g = item["dataset"], item["arm"], item["seed"], item["gpu"]
        job_out = args.out if seed == 17 else (args.out / f"seed_{seed}")
        env = build_env(args.root.resolve(), job_out.resolve(), args.python.resolve(), g["uuid"], seed)
        log_path = job_out / "logs" / f"{ds}_{arm}_s{seed}_gpu{g['index']}.log"
        f = log_path.open("ab")
        p = subprocess.Popen(
            [str(args.python), "-B", "-u", "-c", code_snippet, ds, arm],
            cwd=str(args.root / "experiments/loop-v2/com_loop_stagec"),
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        procs.append((item, p, log_path))
        print(f"Started {ds}:{arm}:s{seed} on GPU {g['index']} ({g['uuid']}) -> PID {p.pid} ({log_path})", flush=True)
        time.sleep(2)

    failed = []
    for item, p, log_path in procs:
        rc = p.wait()
        if rc != 0:
            failed.append((item, rc, str(log_path)))
    if failed:
        raise SystemExit(f"Some jobs failed: {failed}")


if __name__ == "__main__":
    main()
