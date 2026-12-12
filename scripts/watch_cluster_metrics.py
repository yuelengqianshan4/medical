#!/usr/bin/env python3
"""Mirror only cluster JSON receipts, keeping the original Lung and control files separate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

DEST = Path(__file__).resolve().parents[1] / "outputs/engineer"
STAGEC = DEST / "com-loop-stagec"
STAGED = DEST / "com-loop-staged"
CONTROLS = STAGEC / "lung-controls"
A6 = os.getenv("A6000S_HOST", "A6000s")
H3 = os.getenv("S3090_HOST", "sse3090@192.168.164.199")
H4 = os.getenv("S4090_HOST", "4090s")
C4 = H4 + ":/data/ddw/medical_data/loop-v2/"
SOURCES = {
    "a6000s": (A6 + ":/data2/primus-baseline/loop-v2/nnunet_stagec/", STAGEC,
               ["campaign*.json", "prepare_*.json", "unit_tests_stagec.json",
                "Lung_*.json", "LUNG_*.json", "KiTS23_*.json", "KITS23_*.json",
                "validation_Lung_*.json", "validation_KiTS23_*.json"]),
    "3090": (H3 + ":/home/sse3090/ddw/medical_data/loop-v2/nnunet_stagec/", STAGEC,
             ["campaign_Hepatic.json", "Hepatic_*.json", "HEPATIC_*.json", "validation_Hepatic_*.json"]),
    "4090-stage-d": (C4 + "staged/", STAGED, ["STAGE_D_*.json"]),
    "4090-lung": (C4 + "nnunet_stagec/", CONTROLS,
                  ["campaign_Lung.json", "Lung_*.json", "LUNG_*.json", "validation_Lung_*.json"]),
}
SSH = "ssh -o BatchMode=yes -o ConnectTimeout=12 -o StrictHostKeyChecking=yes"


def pull(job):
    name, (source, target, patterns) = job
    target.mkdir(parents=True, exist_ok=True)
    cmd = ["rsync", "-acz", "--timeout=35", "-e", SSH] + ["--include=" + p for p in patterns]
    try:
        run = subprocess.run(cmd + ["--exclude=*", source, str(target) + "/"],
                             timeout=50, text=True, capture_output=True)
        if run.returncode:
            return name, run.stderr.strip()[-260:]
        return name, "ok"
    except (subprocess.TimeoutExpired, OSError) as e:
        return name, str(e)


def state(path):
    return json.loads(path.read_bytes()).get("status") if path.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true")
    args = ap.parse_args()
    STAGEC.mkdir(parents=True, exist_ok=True)
    if args.watch:
        lock = (STAGEC / "cluster_sync.lock").open("a+")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.truncate(0)
        lock.write(str(os.getpid()))
        lock.flush()
    end = time.monotonic() + 18 * 3600
    required = [STAGEC / name for name in ("LUNG_150EP_NATIVE_BENCHMARK.json",
                "HEPATIC_150EP_NATIVE_BENCHMARK.json", "KITS23_150EP_COM_LOOP_BENCHMARK.json")]
    required += [CONTROLS / "LUNG_150EP_MEMORY_AND_COMPRESSION.json",
                 STAGED / "STAGE_D_NODULE_MULTISEED_AND_MEMORY_ABLATION.json",
                 STAGED / "STAGE_D_SECOND_BACKBONE_SPECTRUM_AND_FOLDING.json"]
    with ThreadPoolExecutor(max_workers=len(SOURCES)) as pool:
        while time.monotonic() < end:
            summary = dict(pool.map(pull, SOURCES.items()))
            completed = [p.name for p in required if state(p) == "complete"]
            print(time.strftime("%Y-%m-%dT%H:%M:%S%z"), summary, completed, flush=True)
            if not args.watch or len(completed) == len(required):
                return
            time.sleep(25)


if __name__ == "__main__":
    main()
