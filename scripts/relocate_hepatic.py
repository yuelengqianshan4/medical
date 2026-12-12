#!/usr/bin/env python3
"""One-shot 3090 storage handoff after a specific native Hepatic campaign exits."""
import argparse
import ctypes
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

SOURCE = Path("/mnt/data4T/ddw/medical_data")
BASE = Path("/mnt/data4T-2/ddw")
ALIAS = Path("/home/sse3090/ddw/medical_data")
RUN = Path("loop-v2/nnunet_stagec")
BENCH = "HEPATIC_150EP_NATIVE_BENCHMARK.json"
ARMS = ["S0", "H_6x2"]


def require(condition, msg):
    if not condition:
        raise RuntimeError(msg)


def completed(root, pid):
    out = root / RUN
    campaign = json.loads((out / "campaign_Hepatic.json").read_bytes())
    require((campaign["pid"], campaign["dataset"], campaign["arms"]) ==
            (pid, "Hepatic", ARMS), "Hepatic campaign changed")
    if campaign["status"] == "running":
        require(time.time() < campaign["deadline"] + 120, "Hepatic exceeded deadline")
        return False
    require(campaign["status"] == "complete", "Hepatic stopped before completion")
    if Path(f"/proc/{pid}").exists():
        return False
    result = json.loads((out / BENCH).read_bytes())
    require((result["status"], result["dataset"], result["seed"], result["n_cases"]) ==
            ("complete", "Hepatic", 17, 61), "incomplete benchmark")
    for arm in ARMS:
        r = json.loads((out / f"Hepatic_{arm}_150ep.json").read_bytes())
        require((r["status"], r["steps"], r["epoch"]) == ("done", 37500, 150),
                f"incomplete {arm}")
        require(len(result["views"]["official_8view"]["arms"][arm]["cases"]) == 61,
                f"incomplete {arm} validation")
    return True


def quiet(path):
    # The JSON mirror may briefly read the tree. Never interrupt its processes.
    for _ in range(20):
        p = subprocess.run(["lsof", "-nP", "-w", "-t", "+D", str(path)],
                           capture_output=True, text=True, timeout=120)
        require(p.returncode in (0, 1) and not p.stderr, f"cannot check open files: {p.stderr}")
        if not (set(p.stdout.split()) - {str(os.getpid())}):
            return
        time.sleep(5)
    raise RuntimeError(f"still in use: {path}")


def rename(src, dst, flags):
    # Linux renameat2. Both operands are on one filesystem in each call.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(-100, os.fsencode(src), -100, os.fsencode(dst), flags):
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))


def verify(src, dst):
    diff = subprocess.check_output(["rsync", "-aHAXxcni", f"{src}/", f"{dst}/"])
    require(not diff, f"copy mismatch: {diff[:300]!r}")


def transfer(src, base, alias):
    dst = base / "medical_data"
    require(not os.path.lexists(dst), "destination already in use")
    require(not src.is_symlink() and alias.resolve(strict=True) == src, "unexpected source")
    mountpoints = [line.split()[4] for line in Path("/proc/self/mountinfo").read_text().splitlines()]
    require(not any(m.startswith(f"{src}/") for m in mountpoints), "nested mount in source")
    before = src.stat()
    quiet(src)
    stage = Path(tempfile.mkdtemp(prefix=".medical_data.copy-", dir=base))
    print("copy", src, stage, flush=True)
    subprocess.run(["rsync", "-aHAXx", f"{src}/", f"{stage}/"], check=True)
    verify(src, stage)
    rename(stage, dst, 1)  # RENAME_NOREPLACE
    subprocess.run(["sync", "-f", str(dst)], check=True)
    quiet(src)
    require(os.path.samestat(src.stat(), before), "source replaced")
    backup = src.with_name(f".medical_data.old-{os.getpid()}")
    backup.symlink_to(dst, target_is_directory=True)
    rename(src, backup, 2)  # RENAME_EXCHANGE: no missing path between operations
    parent = os.open(src.parent, os.O_DIRECTORY)
    try:
        os.fsync(parent)
    finally:
        os.close(parent)
    print("linked", alias, "->", dst, "original retained at", backup, flush=True)
    require(alias.is_symlink() and alias.resolve(strict=True) == dst, "link verification failed")
    require(not backup.is_symlink() and os.path.samestat(backup.stat(), before), "wrong backup")
    verify(backup, dst)
    quiet(backup)
    require(alias.samefile(dst) and (alias / RUN / BENCH).samefile(dst / RUN / BENCH),
            "benchmark inaccessible through link")
    require(os.path.samestat(backup.stat(), before) and not backup.is_symlink(), "backup changed")
    shutil.rmtree(backup)  # Only the original tree whose copy has passed both checksum scans.


def self_test():
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        src, base = work / "source", work / "new"
        base.mkdir()
        (src / RUN).mkdir(parents=True)
        alias = work / "via"
        alias.symlink_to(work, target_is_directory=True)
        path = src / RUN / BENCH
        campaign = src / RUN / "campaign_Hepatic.json"
        campaign.write_text(json.dumps(dict(pid=os.getpid(), dataset="Hepatic", arms=ARMS,
                                            status="running", deadline=time.time() + 60)))
        require(not completed(src, os.getpid()), "attempted live migration")
        path.write_text("sample")
        os.link(path, src / "hard")
        (src / "link").symlink_to(RUN / BENCH)
        transfer(src, base, alias / "source")
        require((src / "link").read_text() == "sample" and path.samefile(src / "hard"), "bad copy")
        try:
            transfer(src, base, src)
        except RuntimeError as e:
            require("destination" in str(e), "wrong refusal")
        else:
            raise RuntimeError("allowed overwrite")
        print("self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--after-pid", type=int)
    action.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    os.umask(0o077)
    require(BASE.resolve(strict=True) == BASE and BASE.parent.is_mount() and
            BASE.stat().st_uid == os.getuid() and BASE.stat().st_dev != SOURCE.stat().st_dev,
            "check data mounts")
    with (BASE / "hepatic-move.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("waiting", args.after_pid, time.ctime(), flush=True)
        while not completed(SOURCE, args.after_pid):
            time.sleep(45)
        with (SOURCE / RUN / "portable_Hepatic.lock").open("r") as campaign:
            fcntl.flock(campaign, fcntl.LOCK_EX | fcntl.LOCK_NB)
            require(completed(SOURCE, args.after_pid), "campaign no longer complete")
            size = int(subprocess.check_output(["du", "-sxB1", "--apparent-size", str(SOURCE)]).split()[0])
            require(shutil.disk_usage(BASE).free > size + 2**30, "insufficient space")
            transfer(SOURCE, BASE, ALIAS)
        print("complete", time.ctime(), "bytes", size, "link", ALIAS.resolve(), flush=True)


if __name__ == "__main__":
    main()
