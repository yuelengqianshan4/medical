#!/usr/bin/env python3
"""Move the original 3090 Hepatic tree after S0 and the clean comparison finish."""
import argparse
import ctypes
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import stat
import subprocess
import tempfile
import time

SOURCE = Path("/mnt/data4T/ddw/medical_data")
BASE = Path("/mnt/data4T-2/ddw")
ALIAS = Path("/home/sse3090/ddw/medical_data")
RUN = Path("loop-v2/nnunet_stagec")
CLEAN = Path("loop-v2/nnunet_stagec_clean")
SPLIT = Path("nnUNet_preprocessed/Dataset008_HepaticVessel/splits_final.json")
BENCH = "HEPATIC_150EP_CLEAN_NATIVE_BENCHMARK.json"
ARM = "H_6x2_clean"
S0_SHA = "97d66586507d1f48577b5149777d02e12d25787435a2a295cac5563df9291c14"


def require(condition, msg):
    if not condition:
        raise RuntimeError(msg)


def read(path):
    return json.loads(path.read_bytes())


def completed(src, dest, pid, s0_pid):
    # The original coordinator was retired after its final barrier. Its last
    # status is deliberately ignored. The original S0 worker runs independently.
    old, clean = src / RUN, dest / CLEAN
    campaign = read(clean / "campaign_clean.json")
    parent = read(old / "campaign_Hepatic.json")
    require(campaign["pid"] == pid and parent["workers"]["S0"] == s0_pid, "campaign changed")
    if Path(f"/proc/{pid}").exists() or Path(f"/proc/{s0_pid}").exists():
        return False
    require(campaign["status"] == "complete", "clean campaign did not finish")
    ids = sorted(read(old / SPLIT)[0]["val"])
    require(len(ids) == len(set(ids)) == 61 and (old / SPLIT).samefile(clean / SPLIT),
            "unexpected validation split or dataset link")
    result = read(clean / BENCH)
    require(result["status"] == "complete" and result["dataset"] == "Hepatic", "invalid benchmark")
    official = result["views"]["official_8view"]
    require(official["paired_vs_S0"][ARM], "paired comparison missing")
    weights = read(dest / "loop-v2/com_loop_clean/clean_weights.json")
    require(weights["status"] == "complete", "clean weights incomplete")
    streams = []
    for out, arm, digest in ((old, "S0", S0_SHA), (clean, ARM, weights["arms"][ARM]["sha256"])):
        row = read(out / f"Hepatic_{arm}_150ep.json")
        require((row["status"], row["steps"], row["epoch"], row["seed"], row["source_sha256"]) ==
                ("done", 37500, 150, 17, digest), f"incomplete or unexpected {arm}")
        streams.append(tuple(row[k] for k in ("decoder_sha256", "stream_sha256", "val_stream_sha256")))
        meta = read(out / f"validation_Hepatic_{arm}.json")
        require((meta["arm"], meta["dataset"]) == (arm, "Hepatic"), f"wrong {arm} validation")
        folder = Path(meta["folder"])
        require(folder.resolve(strict=True).is_relative_to((out / "nnUNet_results").resolve(strict=True)),
                f"unexpected {arm} masks directory")
        actual = read(folder / "summary.json")["metric_per_case"]
        predictions = sorted(Path(x["prediction_file"]).name for x in actual)
        require(predictions == [case + ".nii.gz" for case in ids] and
                all((folder / name).is_file() for name in predictions) and
                sorted(official["arms"][arm]["cases"]) == ids, f"incomplete {arm} validation")
    require(all(streams[0]) and streams[0] == streams[1], "mismatched streams")
    return True


def quiet(path):
    # Let any in-flight JSON mirror finish. Never interrupt another process.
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


def verify(src, dst, merged=False):
    diff = subprocess.check_output(["rsync", "-aHAXxcni", f"{src}/", f"{dst}/"])
    # These two parent directories already exist on the clean disk. Preserve
    # their permissions and timestamps rather than replacing either directory.
    if merged:
        diff = b"\n".join(line for line in diff.splitlines()
                          if not (line.startswith(b".d") and line[12:] in (b"./", b"loop-v2/")))
    require(not diff, f"copy mismatch: {diff[:300]!r}")


def fingerprint(path):
    s = path.lstat()
    return (s.st_dev, s.st_ino, s.st_mode, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def snapshot(root):
    return {entry.relative_to(root): fingerprint(entry) for entry in root.rglob("*")}


def transfer(src, base, alias, ready):
    dst = base / "medical_data"
    require(src.resolve(strict=True) == src and alias.resolve(strict=True) == src, "unexpected source")
    require((dst / "loop-v2").resolve(strict=True) == dst / "loop-v2" and
            (dst / "loop-v2").stat().st_dev == base.stat().st_dev, "check existing destination")
    mountpoints = [line.split()[4] for line in Path("/proc/self/mountinfo").read_text().splitlines()]
    require(not any(m.startswith(f"{src}/") for m in mountpoints), "nested mount in source")
    before = src.stat()
    quiet(src)
    quiet(dst / CLEAN)
    require(ready(), "training or scoring still active")
    files = snapshot(src)
    # Only these two parent directories are shared with the clean experiment.
    parts = [name for name in files if (len(name.parts) == 1 and name.name != "loop-v2") or
             name.parent == Path("loop-v2")]
    require(RUN in parts and Path("weights") in parts and
            all(not os.path.lexists(dst / name) for name in parts), "destination collision")
    stage = Path(tempfile.mkdtemp(prefix=".medical_data.copy-", dir=base))
    print("copy", src, stage, flush=True)
    subprocess.run(["rsync", "-aHAXx", f"{src}/", f"{stage}/"], check=True)
    verify(src, stage)
    quiet(src)
    require(snapshot(src) == files and ready(), "source changed during copy")
    for name in parts:
        rename(stage / name, dst / name, 1)  # RENAME_NOREPLACE, including dangling links
    (stage / "loop-v2").rmdir()
    stage.rmdir()
    subprocess.run(["sync", "-f", str(dst)], check=True)
    quiet(src)
    require(os.path.samestat(src.stat(), before) and snapshot(src) == files, "source changed")
    backup = src.with_name(f".medical_data.old-{os.getpid()}")
    backup.symlink_to(dst, target_is_directory=True)
    rename(src, backup, 2)  # RENAME_EXCHANGE keeps existing absolute paths valid.
    parent = os.open(src.parent, os.O_DIRECTORY)
    try:
        os.fsync(parent)
    finally:
        os.close(parent)
    print("linked", alias, "->", dst, "original retained at", backup, flush=True)
    require(alias.is_symlink() and alias.samefile(dst), "link verification failed")
    require(not backup.is_symlink() and os.path.samestat(backup.stat(), before), "wrong backup")
    verify(backup, dst, merged=True)
    quiet(backup)
    require(ready() and alias.samefile(dst) and snapshot(backup) == files, "handoff changed")
    # Only remove the validated duplicates. Untracked additions are never
    # removed, and an unexpected replacement stops cleanup immediately.
    unlinked = set()
    for name in sorted(files, key=lambda p: len(p.parts), reverse=True):
        original = backup / name
        if stat.S_ISDIR(files[name][2]):
            require(fingerprint(original)[:3] == files[name][:3], f"directory replaced: {name}")
            original.rmdir()
        else:
            # Removing a preceding hard link updates the inode's ctime.
            inode = files[name][:2]
            n = 5 if inode in unlinked else 6
            require(fingerprint(original)[:n] == files[name][:n], f"file changed: {name}")
            original.unlink()
            unlinked.add(inode)
    backup.rmdir()


def self_test():
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        src, base = work / "source", work / "new"
        dst = base / "medical_data"
        (src / RUN).mkdir(parents=True)
        (src / "weights").mkdir()
        (dst / CLEAN).mkdir(parents=True)
        (dst / CLEAN / "clean").write_text("keep")
        alias = work / "via"
        alias.symlink_to(work, target_is_directory=True)
        path = src / RUN / "original"
        path.write_text("sample")
        os.link(path, src / "weights/hard")
        (src / "weights/link").symlink_to(Path("..") / RUN / "original")
        (dst / CLEAN / "ref").symlink_to(path)
        with socket.socket(socket.AF_UNIX) as sock:
            sock.bind(str(src / "stale_socket"))
        for active in (True, False):
            if not active:
                (dst / "weights").mkdir()
            try:
                transfer(src, base, alias / "source", lambda: not active)
            except RuntimeError as exc:
                require(("still active" if active else "collision") in str(exc), str(exc))
            else:
                raise RuntimeError("allowed unsafe transfer")
        (dst / "weights").rmdir()
        transfer(src, base, alias / "source", lambda: True)
        require((src / "weights/link").read_text() == "sample" and path.samefile(dst / CLEAN / "ref")
                and path.samefile(dst / "weights/hard")
                and (dst / CLEAN / "clean").read_text() == "keep", "bad copy or clean tree changed")
        print("self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--after-pid", type=int, help="Clean coordinator PID")
    action.add_argument("--self-test", action="store_true")
    parser.add_argument("--s0-pid", type=int, help="Original S0 worker PID")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    require(args.s0_pid and args.s0_pid > 1 and args.after_pid > 1, "two valid PIDs required")
    os.umask(0o077)
    require(BASE.resolve(strict=True) == BASE and BASE.parent.is_mount() and
            BASE.stat().st_uid == os.getuid() and BASE.stat().st_dev != SOURCE.stat().st_dev,
            "check data mounts")
    dest = BASE / "medical_data"

    owner = SOURCE.stat()
    original = set(SOURCE.iterdir())
    loop = set((SOURCE / "loop-v2").iterdir())
    require(loop == {SOURCE / RUN, SOURCE / "loop-v2/com_loop"} and
            all(p.name in ("loop-v2", "weights") or p.match("cluster-main-*.bundle") for p in original),
            "unexpected source entries")

    def ready():
        if not SOURCE.is_symlink():
            require(os.path.samestat(owner, SOURCE.stat()) and set(SOURCE.iterdir()) == original and
                    set((SOURCE / "loop-v2").iterdir()) == loop, "source changed while waiting")
        return completed(SOURCE, dest, args.after_pid, args.s0_pid)

    with (BASE / "hepatic-move.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("waiting", args.after_pid, args.s0_pid, time.ctime(), flush=True)
        while not ready():
            time.sleep(45)
        with (SOURCE / RUN / "portable_Hepatic.lock").open("r") as campaign:
            fcntl.flock(campaign, fcntl.LOCK_EX | fcntl.LOCK_NB)
            require(ready(), "campaign no longer complete")
            size = int(subprocess.check_output(["du", "-sxB1", "--apparent-size", str(SOURCE)]).split()[0])
            require(shutil.disk_usage(BASE).free > size + 2**30, "insufficient space")
            transfer(SOURCE, BASE, ALIAS, ready)
        print("complete", time.ctime(), "bytes", size, "link", ALIAS.resolve(), flush=True)


if __name__ == "__main__":
    main()
