"""Launch native clean segmentation. The time budget applies separately to each wave."""
from admission import permitted
import argparse
import fcntl
import hashlib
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
sys.path.insert(0, str(HERE.parent / "com_loop_portable"))
import run_portable_pair as portable
from run_portable_pair import read_json, save_json
from clean_seg_native import H4, H6, NO_MEM, WAVES, filename, worker, benchmark

# Step 1 is the warmup. The timed 20 paired iterations are steps 2 through 21.
STREAMS = {
    "Lung": ("f6e08da11bb4e67827f592fa61cf89844928d602a034d35273354a4ffaf70000",
             "b8ea83da74853016ad5fa6dbbeba53fd2c98d167236ca61ac3d600cb62ee0325"),
    "Hepatic": ("31897708ac98a05a9faddef7a8c7711fbedd0d7438edbb08f5121057b8af2e16",
                "0a5dcc02005609da039a8bffbe130402e48c32f9fb5154a08eeb7a905259af0a"),
    "KiTS23": ("94e78ae47008eb99c71345b462f5a68acd0ec125efcb56aed74104a3de5cca18",
               "d337ff5a66281224576c3421c92f9fafcf6f15fb7ce521e469dc7ab6f52ef708"),
}
DECODER_2 = "d6b8e504be21a2e0975a0606ae5d5dc3f1b5b66857cda06133717e2ed85dca00"
DECODER_3 = "1bfd807b0cfc086134f5de362e608f50c6cba80cfa05000ad7d01a0797507324"
S0_HASH = "97d66586507d1f48577b5149777d02e12d25787435a2a295cac5563df9291c14"
DEVICES = {
    "paired": (1, "GPU-6ef3e516-41be-9607-5a42-2f987784592a", 72000, .36),
    "hepatic": (1, "GPU-8b1e5f43-d000-451b-e5f2-261565830cf8", 18000, .88),
    "lung4": (3, "GPU-d0550b2a-2978-fa35-2377-0286cd174eec", 38000, .88),
}


def sources():
    paths = [HERE / "admission.py", HERE / "clean_seg.py", HERE / "clean_seg_native.py", Path(portable.__file__),
             HERE.parent / "com_loop/com_model.py", HERE.parents[2] / "trainers/colipri_trainer.py"]
    paths += [HERE.parent / "com_loop_stagec" / name for name in ("native_train.py", "native_eval.py")]
    paths += [HERE.parent / name for name in ("infra/pilot_runner.py", "infra/fast_val.py",
                                               "stage3_clean/bench_clean.py")]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def checkpoints(args):
    folder = args.out.parent / "com_loop_clean"
    manifest = read_json(folder / "clean_weights.json")
    assert manifest["status"] == "complete"
    specs = {}
    for arms in WAVES[args.mode].values():
        for arm in arms:
            name = H6 if arm == NO_MEM else arm
            row = manifest["arms"][name]
            digest = args.sha4 if name == H4 else args.sha6
            assert digest and len(digest) == 64 and row["sha256"] == digest
            assert row["kind"] in (("4x3",) if name == H4 else ("6x2-IndepOddEven", "6x2-SharedLarge"))
            path = folder / f"{name}.pt"
            assert Path(row["path"]).name == path.name and path.is_file()
            specs[arm] = dict(path=str(path), sha256=digest, kind=row["kind"])
    return specs


def reference_row(ref, dataset, stage):
    if dataset == "KiTS23" and stage in ("epoch15", "done"):
        return None  # The old run stopped after epoch 13. Only the two new candidates have full hashes.
    arm = "H_6x2" if dataset == "KiTS23" else "S0"
    if stage == "done":
        row = read_json(ref / f"{dataset}_S0_150ep.json")
        assert row["status"] == "done"
    else:
        event = read_json(ref / f"{dataset}_{stage}.json")
        assert event["stage"] == stage and event["dataset"] == dataset
        row = event["arms"][arm]
    assert row["arm"] == arm and row["dataset"] == dataset and row["seed"] == 17
    if arm == "S0":
        assert row["source_sha256"] == S0_HASH
    if stage in ("step1", "step20"):
        assert row["stream_sha256"] == STREAMS[dataset][stage == "step20"]
    return row


def check_stage(args, dataset, stage, rows, specs):
    ref = reference_row(args.reference, dataset, stage)
    expected = {"step1": 1, "step20": 21, "epoch15": 3750, "done": 37500}[stage]
    for arm, row in rows.items():
        assert row["steps"] == expected and row["dataset"] == dataset and row["arm"] == arm
        assert row["source_sha256"] == specs[arm]["sha256"] and row["gpu_uuid"] == args.uuid
        assert row["seed"] == 17 and row["batch_size"] == 2 and row["oversample_foreground_percent"] == .33
        assert row["decoder_sha256"] == (DECODER_2 if dataset == "Lung" else DECODER_3)
        assert math.isfinite(row["train_loss"])
        if arm == NO_MEM:
            assert row["memory_gate_delta_p10_p50_p90"] == [0., 0., 0.]
        if stage == "step20":
            assert row["concurrent_iterations"] == [2, 21] and math.isfinite(row["grad_norm"])
        if ref:
            portable.check_pair([ref, row], stage)
    if len(rows) == 2:
        portable.check_pair(list(rows.values()), stage)
    return None if ref is None else {k: ref[k] for k in ("arm", "steps", "decoder_sha256",
                                                         "stream_sha256", "val_stream_sha256")}


def gpu(args, jobs):
    def query(kind, fields):
        return subprocess.check_output(["nvidia-smi", "-i", str(args.gpu), f"--query-{kind}={fields}",
                                        "--format=csv,noheader,nounits"], text=True, timeout=8).strip()

    row = query("gpu", "index,pci.bus_id,uuid,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu")
    index, bus, uuid, total, used, free, util, temp = map(str.strip, row.split(","))
    assert int(index) == args.gpu and uuid == args.uuid, row
    if args.mode == "paired":
        assert bus == "00000000:B8:00.0"
    owned = {p.pid for p in jobs.values()}
    pids = set(map(int, query("compute-apps", "pid").split()))
    info = dict(physical_index=args.gpu, bus=bus, used_mib=int(used), uuid=uuid, total_mib=int(total), free_mib=int(free),
                util=int(util), temp_c=int(temp), our_compute_pids=sorted(pids & owned),
                other_compute_pids=sorted(pids - owned))
    if int(temp) >= 89 or int(free) < 2048:
        raise RuntimeError(f"Thermal or capacity stop: {info}")
    if shutil.disk_usage(args.out).free < (60 if args.mode == "paired" else 10) * 2**30:
        raise OSError("Insufficient storage")
    return info


def environment(args):
    env = portable.build_base_env(args.root, args.out)
    home = args.out / "home"
    home.mkdir(exist_ok=True)
    env.update(HOME=str(home), HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void",
               PATH=str(Path(sys.executable).parent) + os.pathsep + env["PATH"])
    target = args.out / "cache/experiments/train-stats/provenance"
    target.parent.mkdir(exist_ok=True, parents=True)
    src = HERE.parent / "com_loop_portable/provenance"
    if not target.exists():
        target.symlink_to(src, target_is_directory=True)
    assert target.resolve(strict=True) == src.resolve()
    return env


def launch(args, dataset, arm, env):
    name = arm or "benchmark"
    cmd = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), *sys.argv[1:], "--dataset", dataset]
    if arm:
        env = dict(env, CUDA_VISIBLE_DEVICES=args.uuid, NVIDIA_VISIBLE_DEVICES=args.uuid)
        cmd.extend(["--worker", arm])
    with (args.out / "logs" / f"{dataset}_{name}.log").open("ab") as log:
        return subprocess.Popen(cmd, env=env, cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)


def train_wave(args, dataset, arms, env, specs, jobs, record):
    paths = {a: args.out / f"{dataset}_{a}_150ep.json" for a in arms}
    barriers = ["step1", "step20", "epoch15"]
    for stage in barriers:
        reference_row(args.reference, dataset, stage)
        for suffix in ("release", "json"):
            assert not (args.out / f"{dataset}_{stage}.{suffix}").exists()
    assert not any(p.exists() for p in paths.values())
    assert not (args.out / filename(args.mode, dataset)).exists()
    info = gpu(args, jobs)
    if args.mode == "paired":
        allowed = permitted(info["free_mib"],info["used_mib"],info["temp_c"])
    else:
        allowed = info["util"] < 10 and not info["other_compute_pids"]
    if info["free_mib"] < args.min_free or not allowed:
        raise RuntimeError(f"GPU unavailable for admission: {info}")
    record("running", phase="spawn", admission=info, gpu=info)
    for arm in arms:
        jobs[arm] = launch(args, dataset, arm, env)
    record("running", phase="compile")
    next_sample = 0
    while True:
        if time.time() >= next_sample:
            record("running", gpu=gpu(args, jobs))
            next_sample = time.time() + 10
        rows = {arm: read_json(p) for arm, p in paths.items()}
        for arm, row in rows.items():
            rc = jobs[arm].poll()
            if rc not in (None, 0) or row.get("status") == "failed":
                raise RuntimeError(f"Worker {arm} failed rc={rc}, see logs/{dataset}_{arm}.log")
        if barriers and all(r.get("status") == "waiting_" + barriers[0] for r in rows.values()):
            stage = barriers.pop(0)
            reference = check_stage(args, dataset, stage, rows, specs)
            observed = gpu(args, jobs)
            assert len(observed["our_compute_pids"]) == len(arms), observed
            event = dict(dataset=dataset, stage=stage, timestamp=time.time(), gpu=observed,
                         reference=reference, arms={a: {k: v for k, v in r.items() if k != "history"}
                                                   for a, r in rows.items()})
            if stage == "step20":
                event["aggregate_patches_per_s"] = 2 * sum(r["concurrent_steps_per_second"] for r in rows.values())
            save_json(args.out / f"{dataset}_{stage}.json", event)
            (args.out / f"{dataset}_{stage}.release").touch(exist_ok=False)
            record("running", phase="preflight" if stage == "step1" else "train", gpu=observed)
            print(dataset, stage, "released", time.time(), flush=True)
        if all(p.poll() == 0 for p in jobs.values()):
            assert not barriers
            break
        time.sleep(.25 if "step20" in barriers else 2)
    jobs.clear()
    if dataset == "Hepatic":
        record("running", phase="waiting_for_S0")
        while True:
            s0 = read_json(args.reference / "Hepatic_S0_150ep.json")
            if s0["status"] == "done":
                break
            if s0["status"] == "failed":
                raise RuntimeError("Preserved S0 failed")
            time.sleep(10)
    rows = {a: read_json(p) for a, p in paths.items()}
    assert all(r["status"] == "done" for r in rows.values())
    reference = check_stage(args, dataset, "done", rows, specs)
    jobs["benchmark"] = launch(args, dataset, None, env)
    record("running", phase="benchmark", final_reference=reference)
    while jobs["benchmark"].poll() is None:
        time.sleep(5)
        record("running")
    result = read_json(args.out / filename(args.mode, dataset))
    assert jobs["benchmark"].returncode == 0 and result.get("status") == "complete", "Benchmark failed"
    jobs.clear()


def coordinator(args, specs):
    out = args.out
    env = environment(args)
    lock_path = out.parent / "locks/global_gpu1.lock" if args.mode == "paired" else out / "clean_seg.lock"
    lock = lock_path.open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = out / "campaign_clean.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    jobs = {}
    campaign = dict(pid=os.getpid(), started=time.time(), waves=WAVES[args.mode], completed=[],
                    mode=args.mode, budget_s=args.budget, exclusive_timing=False, budget_unit="per wave", mem_fraction=args.mem_fraction,
                    admission_free_mib=args.min_free, code=sources(), weights=specs, reference=str(args.reference))

    def record(status, **fields):
        if "admission" in fields:
            campaign.setdefault("admissions", {})[campaign["dataset"]] = fields["admission"]
        if "gpu" in fields:
            campaign["other_compute_pids"] = sorted(set(campaign.get("other_compute_pids", [])) |
                                                    set(fields["gpu"]["other_compute_pids"]))
        campaign.update(fields, status=status, updated=time.time(), workers={a: p.pid for a, p in jobs.items()},
                        remaining_s=round(campaign["deadline"] - time.time(), 2))
        save_json(receipt, campaign)

    def abort(sig, frame):
        raise TimeoutError(f"campaign interrupted by signal {sig}")

    signal.signal(signal.SIGTERM, abort)
    signal.signal(signal.SIGALRM, abort)
    try:
        for dataset, arms in WAVES[args.mode].items():
            started = time.time()
            campaign.update(dataset=dataset, arms=arms, wave_start=started, deadline=started + args.budget,
                            phase="admission", final_reference=None)
            signal.alarm(args.budget - 4)
            assert sources() == campaign["code"] and checkpoints(args) == specs
            train_wave(args, dataset, arms, env, specs, jobs, record)
            signal.alarm(0)
            campaign["completed"].append(dict(dataset=dataset, path=filename(args.mode, dataset),
                                               seconds=time.time() - started))
            record("running", phase="wave_complete")
        record("complete", phase="complete")
    except BaseException as exc:
        signal.alarm(0)
        portable.stop_jobs(jobs)
        record("timed_out" if time.time() >= campaign["deadline"] - 6 else "paused",
               error=str(exc), trace=traceback.format_exc())
        raise
    finally:
        signal.alarm(0)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--mode", choices=WAVES, required=True)
    p.add_argument("--sha6")
    p.add_argument("--sha4")
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--uuid", required=True)
    p.add_argument("--min-free", type=int, required=True)
    p.add_argument("--budget", type=int, required=True)
    p.add_argument("--mem-fraction", type=float, required=True)
    p.add_argument("--dataset", help=argparse.SUPPRESS)
    p.add_argument("--worker", help=argparse.SUPPRESS)
    args = p.parse_args()
    for key in ("root", "out", "reference"):
        path = getattr(args, key)
        assert path.is_absolute()
        setattr(args, key, path.resolve())
    assert args.root == HERE.parents[2] and args.out.name == "nnunet_stagec_clean"
    assert args.reference.is_dir() and args.out != args.reference
    gpu_index, uuid, minimum, fraction = DEVICES[args.mode]
    assert args.uuid == uuid and args.gpu == gpu_index and args.min_free >= minimum
    assert 0 < args.mem_fraction <= fraction and 4 < args.budget <= (54000 if args.mode == "hepatic" else 36000)
    return args


def main():
    if not __debug__:
        raise RuntimeError("Python assertions must be enabled")
    os.umask(0o077)
    args = arguments()
    specs = checkpoints(args)
    if not args.dataset:
        coordinator(args, specs)
        return
    campaign = read_json(args.out / "campaign_clean.json")
    assert campaign["code"] == sources() and campaign["weights"] == specs
    assert campaign["dataset"] == args.dataset and campaign["pid"] == os.getppid()
    if args.worker:
        assert args.worker in WAVES[args.mode][args.dataset]
        worker(args, args.dataset, args.worker, specs[args.worker])
    else:
        assert not os.environ["CUDA_VISIBLE_DEVICES"]
        benchmark(args, args.dataset)


if __name__ == "__main__":
    main()
