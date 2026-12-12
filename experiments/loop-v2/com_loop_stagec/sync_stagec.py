"""Run on the local workstation. Pull top-level metrics only, never model files."""
from pathlib import Path
import json
import os
import subprocess
import time
import fcntl

LOCAL = Path(__file__).resolve().parent.parent
REMOTE = 'A6000s:/data2/primus-baseline/loop-v2/nnunet_stagec/'


def main():
    assert LOCAL.name == 'com-loop-stagec'
    lock = (LOCAL / 'sync.pid').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.truncate(0)
    lock.write(str(os.getpid()))
    lock.flush()
    until = time.time() + 37000
    while time.time() < until:
        try:
            subprocess.run(['rsync', '-acz', '--include=*.json', '--exclude=*',
                            '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=yes',
                            REMOTE, str(LOCAL) + '/'], timeout=45, check=True)
            path = LOCAL / 'campaign.json'
            if path.exists():
                job = json.loads(path.read_bytes())
                stage = job['status']
                print(time.time(), stage, job['dataset'], job['phase'], flush=True)
                if stage in ('complete', 'paused', 'timed_out'):
                    return
                until = job['deadline'] + 600
        except (subprocess.SubprocessError, OSError, ValueError) as e:
            print(time.time(), 'sync error', str(e), flush=True)
        time.sleep(20)


if __name__ == '__main__':
    main()
