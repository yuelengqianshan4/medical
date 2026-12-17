"""Mirror root-level JSON only. Publish the final two-competitor table to the parent directory."""
import fcntl
import json
from pathlib import Path
import subprocess
import time
import os

OUT = Path(__file__).resolve().parent
REMOTE = 'A6000s:/data2/primus-baseline/loop-v2/com_loop_p01b/'
FINAL = 'KITS23_P01_PHASEB_BENCHMARK.json'
SSH = 'ssh -a -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=12'


def run():
    os.umask(0o077)
    lock = (OUT / 'mirror.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print('pid', os.getpid(), flush=True)
    interval = 20
    while True:
        try:
            subprocess.run(['rsync', '-rtz', '--timeout=55', '-e', SSH,
                            '--include=/*.json', '--exclude=*', REMOTE, str(OUT) + '/'],
                           timeout=85, check=True)
            queue = json.loads((OUT / 'queue.json').read_bytes())
            print(time.time(), queue['status'], queue['arm'], queue.get('steps'), flush=True)
            interval = 20 if queue.get('steps', 0) < 22 or queue['status'] != 'running' else 75
            if queue['status'] == 'complete':
                payload = (OUT / FINAL).read_bytes()
                obj = json.loads(payload)
                arms = obj['views']['official_8view']['arms']
                assert obj['status'] == 'complete' and obj['fold'] == 0 and obj['n_cases'] == 98
                assert set(arms) == {'S0', 'H_6x2_clean', 'SharedLarge_6x2_clean', 'RRT_SVD_6x2_clean'}
                tmp = OUT / (FINAL + '.partial')
                tmp.write_bytes(payload)
                tmp.replace(OUT.parent / FINAL)
                return
            if queue['status'] == 'stopped':
                return
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            print(time.time(), exc, flush=True)
        time.sleep(interval)


if __name__ == '__main__':
    run()
