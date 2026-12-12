import fcntl, json, os, sys, time
from pathlib import Path
from sync_reaudit import copy_tree, CODE, DATA
base=Path(__file__).resolve().parents[1]
deadline=1797057404+3300
with (base/".sync_round2.lock").open("a+") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while time.time()<deadline+120:
        try:
            copy_tree(DATA,base,"*.json")
            copy_tree(CODE,base/"code","*.py",("__pycache__/",),newer=True)
            status=base/"round2/status.json"
            state=json.loads(status.read_text()) if status.exists() else {}
            print(time.time(),state.get("phase"),state.get("terminal"),flush=True)
            if state.get("terminal"):
                copy_tree(CODE,base/"code","*.json",("__pycache__/",),checksum=True)
                break
        except Exception as exc:
            print(time.time(),repr(exc),flush=True)
        time.sleep(22)
