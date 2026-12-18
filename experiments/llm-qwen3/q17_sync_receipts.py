"""Pull EXP-Q17 receipts from A6000s until Q17_STATUS.json completes or stops."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

REMOTE = "/data2/primus-baseline/llm_concertina"
LOCAL = Path(__file__).resolve().parents[2] / "outputs/engineer/llm-qwen3"
STATUS = LOCAL / "Q17_STATUS.json"
SSH = "ssh -T -o BatchMode=yes -o UpdateHostKeys=no -o ConnectTimeout=12 -o StrictHostKeyChecking=yes"


def pull():
    subprocess.run(
        [
            "rsync", "-rt", "--exclude=*.tmp.json", "--include=*.json", "--exclude=*",
            "-e", SSH,
            "--rsync-path=env CUDA_VISIBLE_DEVICES= HOME=" + REMOTE + "/home TMPDIR=" + REMOTE + "/tmp /usr/bin/rsync",
            "A6000s:" + REMOTE + "/outputs/receipts/",
            str(LOCAL) + "/",
        ],
        check=True,
        timeout=80,
    )
    return json.loads(STATUS.read_text()) if STATUS.is_file() else {}


if __name__ == "__main__":
    LOCAL.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) == 1:
        print(pull())
    else:
        assert sys.argv[1:] == ["--follow"]
        with Path(__file__).open() as source:
            fcntl.flock(source, fcntl.LOCK_EX | fcntl.LOCK_NB)
            while True:
                try:
                    state = pull()
                    if state.get("action") in {"complete", "stopped"}:
                        break
                except (subprocess.SubprocessError, FileNotFoundError, json.JSONDecodeError):
                    pass
                time.sleep(120)
