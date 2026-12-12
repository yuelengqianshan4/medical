"""Continuously mirror experiment JSON and source and finish the ARIS handoff on terminal evidence."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REMOTE = "A6000s"
DATA = "/data2/primus-baseline/loop-v2/stage3-reaudit/"
CODE = "/home/root123/ddw/primus-baseline/experiments/loop-v2/stage3_reaudit/"


def copy_tree(source, target, pattern, exclude=(), newer=False, checksum=False):
    cmd = ["rsync", "-rt", "--prune-empty-dirs", "--timeout=35", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=7"]
    cmd.extend(["--rsync-path", "flock -s /data2/primus-baseline/loop-v2/stage3-reaudit/locks/background_io.lock rsync"])
    if newer:
        cmd.append("--update")
    if checksum:
        cmd.append("--checksum")
    for name in exclude:
        cmd.extend(["--exclude", name])
    cmd.extend(["--include=*/", "--include="+pattern, "--exclude=*", REMOTE+":"+source, str(target)+"/"])
    subprocess.run(cmd, check=True, timeout=120)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("workspace", type=Path)
    args = p.parse_args()
    base = args.workspace/"outputs/engineer/stage3-reaudit"
    with (base/".sync.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                copy_tree(DATA, base, "*.json")
                copy_tree(CODE, base/"code", "*.py", ("__pycache__/",), newer=True)
                statefile = base/"queue_status.json"
                state = json.loads(statefile.read_text()) if statefile.exists() else {}
                render = base/"code/render_reaudit.py"
                if render.is_file() and state.get("status"):
                    cmd = [sys.executable, str(render), str(args.workspace)]
                    if state.get("terminal"):
                        cmd.append("--final")
                    subprocess.run(cmd, check=True, timeout=90)
                    if state.get("terminal"):
                        return
            except (OSError, ValueError, subprocess.SubprocessError) as err:
                print(datetime.now(timezone.utc).isoformat(), repr(err), flush=True)
            time.sleep(30)


if __name__ == "__main__":
    main()
