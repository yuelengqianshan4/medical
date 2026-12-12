#!/usr/bin/env python3
"""Portable multi-GPU paired Stage-C 150ep runner (e.g. S0 on GPU 0 || H_6x2 on GPU 1).

Reuses the exact StageC_S0 / StageC_H_6x2 / StageC_H_4x3 trainers and native_eval.benchmark()
from com_loop_stagec while allowing any host/path and dedicated per-arm GPUs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
STAGEC = HERE.parent / "com_loop_stagec"
COMLOOP = HERE.parent / "com_loop"
INFRA = HERE.parent / "infra"


NO_MEM = "H_6x2_NoMem"
LUNG_CONTROLS = ("H_4x3", NO_MEM)
CONTROL_FILE = "LUNG_150EP_MEMORY_AND_COMPRESSION.json"


def install_no_memory(nt):
    """Load the complete H_6x2 endpoint before replacing only its signed readout."""
    import torch
    from torch import nn

    class IdentityReadout(nn.Module):
        def __init__(self):
            super().__init__()
            # Empty groups preserve UpdateTracker's interface for the SVD factors.
            self.D = nn.Identity()
            self.U = nn.Identity()

        def forward(self, h, previous, k):
            return h, torch.zeros_like(h, dtype=torch.float32)

    class StageC_H_6x2_NoMem(nt.StageC_H_6x2):
        arm = NO_MEM

        @staticmethod
        def load_pretrained_weights(network, pretrained_weights_path, **kwargs):
            network, mismatch = nt.StageC_H_6x2.load_pretrained_weights(
                network, pretrained_weights_path, **kwargs)
            network.encoder.memory = IdentityReadout()
            return network, mismatch

    nt.KINDS[NO_MEM] = nt.KINDS["H_6x2"]
    nt.TRAINERS[NO_MEM] = StageC_H_6x2_NoMem


def score_lung_controls(out, ne):
    """Keep cross-host contrasts separate from the primary Lung benchmark."""
    prep, cases = ne._fold(out, "Lung")
    pilot = ne._pilot(out)
    arms = {}
    for arm in LUNG_CONTROLS:
        meta = read_json(out / f"validation_Lung_{arm}.json")
        assert (meta["dataset"], meta["arm"]) == ("Lung", arm)
        rows = ne._score_official("Lung", Path(meta["folder"]), prep, cases, pilot)
        arms[arm] = dict(**ne._summarize(rows), cases=rows)
    report = dict(dataset="Lung", seed=17, fold=0, epochs=150, case_ids=cases, arms=arms,
                  grid="native", protocol="official_8view", nsd_mm=ne.MSD_TOL, memory_off="delta=0",
                  bootstrap_draws=ne.BOOTSTRAPS, paired_delta_pp={})
    ref = read_json(out / "reference" / ne.FILES["Lung"])
    if ref:
        assert ref["status"] == "complete" and ref["case_ids"] == cases and ref["seed"] == 17
        baseline = ref["views"][ne.PRIMARY]["arms"]
        for arm in arms:
            for reference in ("S0", "H_6x2"):
                key = f"{arm}_minus_{reference}"
                report["paired_delta_pp"][key] = ne._paired(baseline[reference]["cases"], arms[arm]["cases"])
    report["status"] = "complete"
    save_json(out / CONTROL_FILE, report)


def setup_sys_path(repo: Path):
    for p in (
        repo / "experiments/loop-v2/com_loop_stagec",
        repo / "experiments/loop-v2/com_loop",
        repo / "experiments/loop-v2/infra",
        repo / "experiments/loop-v2/stage3_clean",
        repo / "experiments/loop-v2/stage2",
        repo / "experiments/loop-v2/stage1",
        repo / "trainers",
        repo,
    ):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def ensure_provenance(repo: Path):
    src = HERE / "provenance"
    dst = repo / "experiments/train-stats/provenance"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("surface-distance.json", "surface-distance-upstream.tar.gz"):
        if not (dst / name).is_file():
            shutil.copy2(src / name, dst / name)


def read_json(path: Path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def query_gpus():
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,pci.bus_id,uuid,memory.total,memory.free,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=8,
    ).strip()
    gpus = []
    for line in out.splitlines():
        idx, bus, uuid, total, free, util, temp = [x.strip() for x in line.split(",")]
        gpus.append(
            dict(
                index=int(idx),
                bus=bus,
                uuid=uuid,
                total_mib=int(total),
                free_mib=int(free),
                util=int(util),
                temp_c=int(temp),
            )
        )
    return gpus


def configure_compiler():
    import torch._inductor.config as cfg

    flags = {}
    for k in ("mix_order_reduction", "mix_order_reductions"):
        if hasattr(cfg.triton, k):
            setattr(cfg.triton, k, False)
            flags[k] = getattr(cfg.triton, k)
    assert flags and not any(flags.values())
    return flags


def patch_portable_paths(repo: Path, out: Path):
    ensure_provenance(repo)
    import pilot_runner
    import native_eval

    pilot_runner.ROOT = repo
    pilot_runner.DROOT = out.parents[1]
    pilot_runner.LOOP = out.parent
    pilot_runner.CACHE = out / "cache"
    native_eval.LOOP = repo / "experiments/loop-v2"


def run_worker(dataset: str, arm: str, s0_weights: Path, mem_fraction: float):
    repo = Path(os.environ["ROOT"]).resolve()
    out = Path(os.environ["OUT"]).resolve()
    setup_sys_path(repo)

    import torch

    flags = configure_compiler()
    assert torch.cuda.device_count() == 1, f"Expected 1 visible GPU, got {torch.cuda.device_count()}"
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(mem_fraction, 0)

    patch_portable_paths(repo, out)
    import native_train as nt
    import native_eval as ne

    for name in ("nnUNet_preprocessed", "nnUNet_results", "nnUNet_raw"):
        Path(os.environ[name]).mkdir(parents=True, exist_ok=True)
        if Path(os.environ[name]).resolve() != out / name:
            raise ValueError(f"{name} outside Stage C out dir")
    if os.environ.get("PRIMUS_SEED") != "17" or os.environ.get("PRIMUS_DEFER_VALIDATION") == "1":
        raise ValueError("Stage C requires seed 17 and final validation")

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    folder = out / "nnUNet_preprocessed" / nt.DATASETS[dataset]
    plans = json.loads((folder / "COLIPRIPlans.json").read_bytes())
    cfg = plans["configurations"]["3d_fullres"]
    if (plans["dataset_name"], cfg["patch_size"], cfg["spacing"], cfg["batch_size"]) != (
        nt.DATASETS[dataset],
        [160, 160, 160],
        [1, 1, 1],
        2,
    ):
        raise ValueError("Unexpected Stage C plan")
    plans["continue_training"] = False
    source_arm = "H_6x2" if arm == NO_MEM else arm
    if arm == NO_MEM:
        install_no_memory(nt)
    if source_arm in nt.KINDS:
        plans["pretrain_info"]["checkpoint_path"] = str(out.parent / "com_loop" / f"{source_arm}.pt")
    else:
        plans["pretrain_info"]["checkpoint_path"] = str(s0_weights.resolve())

    progress = out / f"{dataset}_{arm}_150ep.json"
    if progress.exists():
        raise FileExistsError(progress)

    print(dataset, arm, os.getpid(), flags, "mem_fraction=", mem_fraction, flush=True)
    trainer = nt.TRAINERS[arm](
        plans,
        "3d_fullres",
        0,
        json.loads((folder / "dataset.json").read_bytes()),
        device=torch.device("cuda", 0),
    )
    trainer.dataset, trainer.progress_path, trainer.steps = dataset, progress, 0
    trainer.report = dict(
        dataset=dataset,
        arm=arm,
        started_at=time.time(),
        history=[],
        epoch=0,
        val_pseudo_dice=None,
        memory_disabled=arm == NO_MEM,
        host=os.uname().nodename,
        gpu_name=torch.cuda.get_device_name(0),
        gpu_uuid=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    )
    try:
        if any(Path(trainer.output_folder).glob("checkpoint_*")):
            raise FileExistsError("Refusing to overwrite an existing checkpoint")
        source = plans["pretrain_info"]["checkpoint_path"]
        trainer.publish("initializing", checkpoint_path=source, source_sha256=nt.checked_sha(source, source_arm))
        with ThreadPoolExecutor(max_workers=1) as trainer.digest_pool:
            trainer.run_training()
        if trainer.current_epoch != 150 or trainer.steps != 37500:
            raise RuntimeError("Incomplete native training")
        trainer.publish("validating")
        ne.validate(trainer, dataset, arm)
        trainer.publish("done")
    except BaseException as exc:
        trainer.publish("failed", error=f"{type(exc).__name__}: {exc}")
        trainer._shutdown_dataloaders()
        raise


def run_benchmark_only(dataset: str):
    repo = Path(os.environ["ROOT"]).resolve()
    out = Path(os.environ["OUT"]).resolve()
    setup_sys_path(repo)
    patch_portable_paths(repo, out)
    import native_eval as ne

    if dataset == "Lung" and tuple(read_json(out / "campaign_Lung.json")["arms"]) == LUNG_CONTROLS:
        score_lung_controls(out, ne)
    else:
        ne.benchmark(dataset)


def check_pair(rows, stage):
    left, right = rows
    for field in ("steps", "stream_sha256", "val_stream_sha256", "decoder_sha256"):
        assert left.get(field) and left[field] == right[field], (stage, field, left.get(field), right.get(field))
    for r in rows:
        assert math.isfinite(r["train_loss"]), (stage, "nonfinite loss")
        if r.get("arm") == NO_MEM:
            assert r["memory_gate_delta_p10_p50_p90"] == [0.0, 0.0, 0.0]
        if stage == "step20":
            assert r["steps"] == 21 and r["updates"] > 0 and 0 < r["concurrent_steps_per_second"] < math.inf
            assert 0 < r["peak_allocated_mib"] <= r["peak_reserved_mib"]
        if stage in ("epoch15", "done"):
            assert math.isfinite(r["val_pseudo_dice"]), (stage, "nonfinite pseudo Dice")
            assert r["epoch"] == (15 if stage == "epoch15" else 150) and r["steps"] == r["epoch"] * 250
    if stage == "epoch15" and all(r["val_pseudo_dice"] == 0 for r in rows):
        raise RuntimeError("both arms have zero validation pseudo Dice at epoch 15")


def build_base_env(repo: Path, out: Path):
    env = os.environ.copy()
    for d in (
        out / "tmp",
        out / "inductor",
        out / "triton",
        out / "hf",
        out / "cache/torch",
        out / "cache/cuda",
        out / "cache/mpl",
        out / "cache/numba",
        out / "logs",
        out / "nnUNet_raw",
        out / "nnUNet_preprocessed",
        out / "nnUNet_results",
    ):
        d.mkdir(parents=True, exist_ok=True)
    env.update(
        {
            "ROOT": str(repo),
            "OUT": str(out),
            "PRIMUS_DATA_ROOT": str(out),
            "PRIMUS_SEED": "17",
            "PYTHONHASHSEED": "17",
            "PRIMUS_NUM_GPUS": "1",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "TMPDIR": str(out / "tmp"),
            "TMP": str(out / "tmp"),
            "TEMP": str(out / "tmp"),
            "TORCHINDUCTOR_CACHE_DIR": str(out / "inductor"),
            "TRITON_CACHE_DIR": str(out / "triton"),
            "HF_HOME": str(out / "hf"),
            "XDG_CACHE_HOME": str(out / "cache"),
            "TORCH_HOME": str(out / "cache/torch"),
            "CUDA_CACHE_PATH": str(out / "cache/cuda"),
            "MPLCONFIGDIR": str(out / "cache/mpl"),
            "NUMBA_CACHE_DIR": str(out / "cache/numba"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "MKL_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "TORCHINDUCTOR_COMPILE_THREADS": "8",
            "nnUNet_raw": str(out / "nnUNet_raw"),
            "nnUNet_preprocessed": str(out / "nnUNet_preprocessed"),
            "nnUNet_results": str(out / "nnUNet_results"),
            "nnUNet_extTrainer": str(repo / "trainers"),
            "nnUNet_n_proc_DA": "12",
            "nnUNet_def_n_proc": "2",
            "nnUNet_compile": "true",
            "PYTHONPATH": ":".join(
                [
                    str(HERE),
                    str(repo / "experiments/loop-v2/com_loop_stagec"),
                    str(repo),
                    str(repo / "experiments/loop-v2/com_loop"),
                    str(repo / "trainers"),
                ]
            ),
        }
    )
    env.pop("PRIMUS_DEFER_VALIDATION", None)
    return env


def stop_jobs(jobs):
    for proc in jobs.values():
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for proc in jobs.values():
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()


def coordinator(args):
    repo = args.root.resolve()
    out = args.out.resolve()
    s0_weights = args.s0_weights.resolve()
    ensure_provenance(repo)
    base_env = build_base_env(repo, out)

    lock_file = out / f"portable_{args.dataset}.lock"
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    lh = lock_file.open("w")
    fcntl.flock(lh, fcntl.LOCK_EX | fcntl.LOCK_NB)

    gpus = query_gpus()
    by_idx = {g["index"]: g for g in gpus}
    gpu_indices = [int(x) for x in args.gpus.split(",")]
    assert len(gpu_indices) in (1, 2)
    if len(gpu_indices) == 1:
        gpu_indices = [gpu_indices[0], gpu_indices[0]]
    chosen = [by_idx[idx] for idx in gpu_indices]
    for g in chosen:
        if g["free_mib"] < args.min_free_mib:
            raise RuntimeError(f"GPU {g['index']} has only {g['free_mib']} MiB free (< {args.min_free_mib})")

    arms = tuple(args.arms)
    assert len(arms) == 2
    files_map = {
        "Lung": "LUNG_150EP_NATIVE_BENCHMARK.json",
        "Hepatic": "HEPATIC_150EP_NATIVE_BENCHMARK.json",
        "KiTS23": "KITS23_150EP_COM_LOOP_BENCHMARK.json",
    }
    if arms == LUNG_CONTROLS:
        assert args.dataset == "Lung"
        assert len(set(gpu_indices)) == 1 and chosen[0]["util"] < 10
        assert chosen[0]["free_mib"] >= 38000 and 0 < args.mem_fraction <= 0.45
        assert chosen[0]["uuid"] == os.environ["CUDA_VISIBLE_DEVICES"]
        files_map["Lung"] = CONTROL_FILE
    else:
        assert arms == (("H_6x2", "H_4x3") if args.dataset == "KiTS23" else ("S0", "H_6x2"))
    started = time.time()
    deadline = started + args.budget
    receipt = out / f"campaign_{args.dataset}.json"
    assert not receipt.exists(), f"{receipt} already exists"

    jobs = {}
    campaign = dict(
        host=os.uname().nodename,
        dataset=args.dataset,
        arms=arms,
        gpu_assignment={arm: g for arm, g in zip(arms, chosen)},
        started=started,
        deadline=deadline,
        budget_s=args.budget,
        mem_fraction=args.mem_fraction,
        pid=os.getpid(),
    )

    def record(status, **kw):
        campaign.update(
            kw,
            status=status,
            updated=time.time(),
            remaining_s=round(deadline - time.time(), 2),
            gpus=query_gpus(),
            workers={k: v.pid for k, v in jobs.items()},
        )
        save_json(receipt, campaign)

    def abort(sig, _frame):
        raise TimeoutError(f"campaign interrupted by signal {sig}")

    signal.signal(signal.SIGALRM, abort)
    signal.signal(signal.SIGTERM, abort)
    signal.alarm(args.budget - 4)

    try:
        paths = [out / f"{args.dataset}_{arm}_150ep.json" for arm in arms]
        barriers = ["step1", "step20", "epoch15"]
        assert not any(p.exists() for p in paths)
        assert not any((out / f"{args.dataset}_{s}.release").exists() for s in barriers)

        record("running", phase="spawn")
        for arm, g in zip(arms, chosen):
            w_env = dict(base_env, CUDA_VISIBLE_DEVICES=g["uuid"], NVIDIA_VISIBLE_DEVICES=g["uuid"])
            log_path = out / "logs" / f"{args.dataset}_{arm}.log"
            with log_path.open("ab") as log_f:
                jobs[arm] = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        "-u",
                        str(Path(__file__).resolve()),
                        "worker",
                        "--dataset",
                        args.dataset,
                        "--arm",
                        arm,
                        "--s0-weights",
                        str(s0_weights),
                        "--mem-fraction",
                        str(args.mem_fraction),
                    ],
                    cwd=str(HERE),
                    env=w_env,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        record("running", phase="compile")
        next_sample = 0.0
        while True:
            if time.time() >= next_sample:
                for g in query_gpus():
                    if g["index"] in gpu_indices and g["temp_c"] >= 89:
                        raise RuntimeError(f"GPU thermal stop: {g}")
                next_sample = time.time() + 15.0
                record("running")
            rows = [read_json(p) for p in paths]
            for arm, row in zip(arms, rows):
                rc = jobs[arm].poll()
                if rc not in (None, 0) or row.get("status") == "failed":
                    raise RuntimeError(f"{args.dataset} {arm} failed rc={rc}; see logs/{args.dataset}_{arm}.log")
                if rc == 0 and row.get("status") != "done":
                    raise RuntimeError(f"{args.dataset} {arm} exited 0 without status=done")
            if barriers and all(r.get("status") == "waiting_" + barriers[0] for r in rows):
                stage = barriers.pop(0)
                check_pair(rows, stage)
                event = dict(
                    dataset=args.dataset,
                    stage=stage,
                    timestamp=time.time(),
                    gpus=query_gpus(),
                    arms={arm: {k: v for k, v in row.items() if k != "history"} for arm, row in zip(arms, rows)},
                )
                save_json(out / f"{args.dataset}_{stage}.json", event)
                (out / f"{args.dataset}_{stage}.release").touch(exist_ok=False)
                record("running", phase="preflight" if stage == "step1" else "train")
                print(args.dataset, stage, "released", time.time(), flush=True)
            if all(p.poll() == 0 for p in jobs.values()):
                assert not barriers
                check_pair([read_json(p) for p in paths], "done")
                break
            time.sleep(0.5 if "step20" in barriers else 2.0)

        jobs.clear()
        b_env = dict(base_env, CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void")
        with (out / "logs" / f"{args.dataset}_benchmark.log").open("ab") as log_f:
            jobs["benchmark"] = subprocess.Popen(
                [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "benchmark", "--dataset", args.dataset],
                cwd=str(HERE),
                env=b_env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        record("running", phase="benchmark")
        while jobs["benchmark"].poll() is None:
            time.sleep(5)
            record("running")
        bench_file = out / files_map[args.dataset]
        assert jobs["benchmark"].returncode == 0 and read_json(bench_file), "benchmark missing or failed"
        jobs.clear()
        record("complete", phase="complete", benchmark_file=str(bench_file), total_seconds=round(time.time() - started, 2))
    except BaseException as err:
        signal.alarm(0)
        stop_jobs(jobs)
        record("timed_out" if time.time() >= deadline - 6 else "paused", error=str(err), trace=traceback.format_exc())
        raise
    finally:
        signal.alarm(0)


def main():
    sub = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("coordinator", "worker", "benchmark") else "coordinator"
    argv = sys.argv[2:] if len(sys.argv) > 1 and sys.argv[1] in ("coordinator", "worker", "benchmark") else sys.argv[1:]
    ap = argparse.ArgumentParser(description=__doc__)
    if sub == "coordinator":
        ap.add_argument("--root", type=Path, default=REPO)
        ap.add_argument("--out", type=Path, required=True)
        ap.add_argument("--s0-weights", type=Path, required=True)
        ap.add_argument("--dataset", default="Hepatic", choices=["Lung", "Hepatic", "KiTS23"])
        ap.add_argument("--arms", nargs=2, default=["S0", "H_6x2"])
        ap.add_argument("--gpus", default="0,1", help="Comma-separated GPU index(es), e.g. '0,1' or '0'")
        ap.add_argument("--min-free-mib", type=int, default=18000)
        ap.add_argument("--mem-fraction", type=float, default=0.88)
        ap.add_argument("--budget", type=int, default=54000)
        coordinator(ap.parse_args(argv))
    elif sub == "worker":
        ap.add_argument("--dataset", required=True)
        ap.add_argument("--arm", required=True)
        ap.add_argument("--s0-weights", type=Path, required=True)
        ap.add_argument("--mem-fraction", type=float, default=0.88)
        a = ap.parse_args(argv)
        run_worker(a.dataset, a.arm, a.s0_weights, a.mem_fraction)
    else:
        ap.add_argument("--dataset", required=True)
        a = ap.parse_args(argv)
        run_benchmark_only(a.dataset)


if __name__ == "__main__":
    main()
