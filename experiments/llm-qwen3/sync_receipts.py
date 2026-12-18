"""Pull only paired summaries and run status. The GPU pipeline has no local dependency."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REMOTE="/data2/primus-baseline/llm_concertina"
LOCAL=Path(__file__).resolve().parents[2]/"outputs/engineer/llm-qwen3"
STATUS=LOCAL/"STUDY_STATUS.json"
SSH="ssh -T -o BatchMode=yes -o UpdateHostKeys=no -o ConnectTimeout=12 -o StrictHostKeyChecking=yes"
DONE={"stage0_complete_h1_not_met","stage1a_complete","stopped"}


def pull(status=STATUS):
    subprocess.run(["rsync","-rt","--exclude=*.tmp.json","--include=*.json","--exclude=*","-e",SSH,
        "--rsync-path=env CUDA_VISIBLE_DEVICES= HOME="+REMOTE+"/home TMPDIR="+REMOTE+"/tmp /usr/bin/rsync",
        "A6000s:"+REMOTE+"/outputs/receipts/",str(LOCAL)+"/"],check=True,timeout=80)
    return json.loads(status.read_text())


if __name__=="__main__":
    LOCAL.mkdir(parents=True,exist_ok=True)
    if len(sys.argv)==1:
        print(pull())
    else:
        assert sys.argv[1:] in (["--follow"],["--overnight"])
        overnight=sys.argv[1]=="--overnight"
        status=LOCAL/"OVERNIGHT_STATUS.json" if overnight else STATUS
        with Path(__file__).open() as source:
            fcntl.flock(source,fcntl.LOCK_EX|fcntl.LOCK_NB)
            while True:
                try:
                    state=pull(status)
                    if (state["action"] in {"complete","stopped"} if overnight else state["phase"] in DONE):
                        break
                except (subprocess.SubprocessError,FileNotFoundError,json.JSONDecodeError):
                    pass
                time.sleep(120)
