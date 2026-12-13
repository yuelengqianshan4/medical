"""Local JSON-only synchronization of the three follow-on queues."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl
import os
import json
import subprocess
import time

ROOT=Path(__file__).resolve().parents[3]/'outputs/engineer/com-loop-clean'
JOBS={
    '3090':('sse3090@192.168.164.199:/mnt/data4T-2/ddw/medical_data/loop-v2',1),
    'A6000s':('A6000s:/data2/primus-baseline/loop-v2',2),
    '4090s':('4090s:/data/ddw/medical_data/loop-v2',3)}
SSH='ssh -a -o BatchMode=yes -o ConnectTimeout=12 -o StrictHostKeyChecking=yes'

def mirror(host):
    remote,i=JOBS[host]
    dest=ROOT/(host+'-ext')
    dest.mkdir(exist_ok=True)
    cmd=['rsync','-acz','--timeout=35','-e',SSH,'--include=/s29/','--include=/s43/',
         '--include=/s29/*.json','--include=/s43/*.json','--include=/*.json','--exclude=*',
         remote+'/com_loop_next/',str(dest)+'/']
    try:
        r=subprocess.run(cmd,timeout=55,capture_output=True,text=True)
        if r.returncode:
            return r.stderr[-250:]
        path=dest/f'queue{i}.json'
        return json.loads(path.read_bytes())['status'] if path.is_file() else 'staging'
    except Exception as exc:
        return str(exc)

def main():
    lock=(ROOT/'next_sync.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock.truncate(0)
    print(os.getpid(),file=lock,flush=True)
    pending=set(JOBS)
    with ThreadPoolExecutor(3) as pool:
        while pending:
            hosts=sorted(pending)
            state=dict(zip(hosts,pool.map(mirror,hosts)))
            print(time.strftime('%FT%T%z'),state,flush=True)
            pending-={k for k,v in state.items() if v=='complete'}
            if pending:
                time.sleep(18 if '3090' in pending and not (ROOT/'3090-ext/after_step20.json').is_file() else 45)

if __name__=='__main__':
    main()
