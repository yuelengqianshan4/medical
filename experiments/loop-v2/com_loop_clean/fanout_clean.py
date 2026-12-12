"""Relay signed-off clean endpoints without routing model bytes through the workstation."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[2] / "outputs/engineer/com-loop-clean"
SSH = ["ssh", "-a", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=12"]
H3 = "sse3090@192.168.164.199"
H4 = "4090s"
H6 = "3abdda50419cfd3e3ed06748ae05c793b59c710ec44d60cdf3858cf88e6f233e"
EARLY = "d94bc3d0c7c577f3c7842f203e29b652ac27e7dd985af6a4112a4db8dbabafc4"
RECEIPT = LOCAL / "fanout.json"
ARMS = ["H_6x2", "F_6x2", "H_4x3"]


def load(name):
    path = LOCAL / (name + ".json")
    return json.loads(path.read_bytes()) if path.exists() else {}


def digest(name):
    return hashlib.sha256((LOCAL / (name+".json")).read_bytes()).hexdigest()


def ready():
    weights = load("clean_weights")
    if not weights:
        return None
    b = load("stage_b_clean_telemetry")
    if b.get("status") != "complete":
        return None
    early = load("stage_b_hepatic_release")
    audit = load("split_disjointness_audit")
    integrity = load("stage_b_native_file_audit")
    assert weights["status"] == "complete" and digest("stage_b_hepatic_release") == EARLY
    assert audit["b1_materialized"] and audit["cache_sha256"] == weights["b1_sha256"]
    assert digest("split_disjointness_audit") == weights["audit_sha256"]
    assert integrity["status"] == "complete" and integrity["verified"] == integrity["files"] == 3590
    for k in ("patients_sha256", "audit_sha256", "b1_sha256"):
        assert weights[k] == early[k]
    assert b["completed"] == ARMS and len(weights["arms"]) == 3
    out = {"clean_weights.json": digest("clean_weights")}
    for k in ARMS:
        row = weights["arms"][k+"_clean"]
        t = b["arms"][k]
        assert row["step"] == t["endpoint_step"] == 500 and t["status"] == "complete"
        assert row["sha256"] == t["endpoint_sha256"] and re.fullmatch("[0-9a-f]{64}", row["sha256"])
        assert row["path"] == k+"_clean.pt"
        if k != "F_6x2":
            out[row["path"]] = row["sha256"]
    assert weights["arms"]["H_6x2_clean"] == early["arms"]["H_6x2_clean"]
    assert out["H_6x2_clean.pt"] == H6
    return out


def send3090(hashes):
    script = r"""
set -euo pipefail
umask 077
export TMPDIR=/mnt/data4T-2/ddw/tmp
cd /mnt/data4T-2/ddw/medical_data/loop-v2/com_loop_clean
test "$PWD" = "$(pwd -P)"
source_dir=root123@192.168.166.133:/data2/primus-baseline/loop-v2/com_loop_clean
transport='ssh -a -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8'
for name in clean_weights.json H_6x2_clean.pt clean_weights_full.json H_4x3_clean.pt; do
    test ! -L "$name"
done
printf '%s  %s\n' "$1" clean_weights.json "$2" H_6x2_clean.pt | sha256sum -c -
rsync -t --ignore-existing -e "$transport" "$source_dir/clean_weights.json" ./clean_weights_full.json
printf '%s  %s\n' "$3" clean_weights_full.json | sha256sum -c -
rsync -t --ignore-existing -e "$transport" "$source_dir/H_4x3_clean.pt" ./H_4x3_clean.pt
printf '%s  %s\n' "$4" H_4x3_clean.pt | sha256sum -c -
"""
    return subprocess.check_output(SSH+[H3, "bash", "-s", "--", EARLY, H6,
                                   hashes["clean_weights.json"], hashes["H_4x3_clean.pt"]],
                                   input=script, text=True, timeout=240)


def send4090(hashes):
    receipt = subprocess.check_output([sys.executable, "-B", str(HERE/"clean_transfer.py")],
                                      timeout=220, text=True)
    assert json.loads(receipt) == hashes
    return hashes


def finish(hashes):
    cmd = "cd /data/ddw/medical && bash experiments/loop-v2/com_loop_clean/finish_4090.sh "
    p = subprocess.run(SSH+[H4, cmd+shlex.quote(hashes["clean_weights.json"])],
                       timeout=100, text=True, capture_output=True)
    if p.returncode == 75:
        return None
    if p.returncode:
        raise RuntimeError((p.returncode, p.stdout[-400:], p.stderr[-400:]))
    return p.stdout.strip()[-400:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dispatch", action="store_true")
    args = parser.parse_args()
    if not args.dispatch:
        print("ready", ready())
        return
    os.umask(0o077)
    with (LOCAL/"fanout.lock").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = load("fanout") or {"started":time.time(), "attempts":{}}
        state.update(pid=os.getpid())

        def save(status, **fields):
            state.update(status=status, updated=time.time(), **fields)
            tmp = RECEIPT.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=2))
            tmp.replace(RECEIPT)

        save("waiting_for_endpoints")
        while time.time() < state["started"]+18*3600:
            hashes = ready()
            if hashes:
                if "hashes" in state:
                    assert state["hashes"] == hashes
                save("verifying_transfers", hashes=hashes)
                for key, op in (("4090s",send4090), ("3090",send3090), ("finish",finish)):
                    if key in state or (key=="finish" and "4090s" not in state):
                        continue
                    try:
                        result = op(hashes)
                        if result is not None:
                            state[key] = result
                            save("delivered_"+key)
                        else:
                            save("waiting_for_4090s")
                    except (subprocess.SubprocessError, RuntimeError, OSError) as exc:
                        state["attempts"][key] = state["attempts"].get(key,0)+1
                        save("retry_pending", last_error=str(exc)[-500:])
                        if state["attempts"][key] >= 5:
                            raise
                if all(k in state for k in ("4090s","3090","finish")):
                    save("complete")
                    return
            time.sleep(15)
        save("deadline_elapsed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
