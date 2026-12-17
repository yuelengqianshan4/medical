"""Close this one authorized watch only after the independent offline audit passes."""
import os, sys, time, subprocess, json, fcntl, hashlib
from pathlib import Path
from sync_d6 import pulse
from verify_d6 import final,r,h
ROOT=Path.cwd()
TASK='com-loop-kv-stage2b-d6r20-engineer'
P=Path(__file__).resolve().parent
D=P.parent
assert D==ROOT/'outputs/engineer/com-loop-kv/r3'
assert __debug__ and (ROOT/'.aris/workbench/launch.json').exists()
confirm=ROOT/'.aris/workbench/reports'/TASK
lock=(P/'closure.lock').open('w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def read(name):
    f=D/name
    return r(f) if f.is_file() else {}
def sent():
    return any(r(f).get('outcome')=='completed' for f in confirm.glob('*.json'))
while not sent():
    w=read('stage2b_wait.json')
    if w.get('status')=='stopped':
        print('Stopped before completion. Report withheld.')
        sys.exit(2)
    if w.get('status')=='complete':
        if read('stage2b_exclusive.json').get('lock_released') and (D/'STAGE2B_D6R20_BENCHMARK.json').exists():
            final()
            result=read('STAGE2B_D6R20_BENCHMARK.json')
            assert result['task']==TASK and not sent()
            contrasts=result['comparison']
            fields=[]
            for k,comp in contrasts.items():
                fields.append(k+' / '+comp['nodule_reference']+' declines '+str(comp['decreases'])+' deltas (pp) '+str({m:round(v,4) for m,v in comp['primary_delta_pp'].items()}))
            msg='D6_r20 Stage-2B verified from clean Stage-A, 500 steps, 1564 CT-RATE scans and three Nodule B2 seeds vs locked references. Nodule controls from 4090s. Shared GPU 1 for accuracy only, timing_not_claimed=true. Lock released, D12 and Queue 2 not launched. outputs/engineer/com-loop-kv/r3/STAGE2B_D6R20_BENCHMARK.json. '+' | '.join(fields)
            p=subprocess.run([sys.executable,'-B','-m','superaris','report','.', '--id',TASK,'--outcome','completed','--message',msg],text=True,stdout=subprocess.PIPE,check=True)
            print(p.stdout,flush=True)
            assert sent()
            break
    f=D/'stage2b_wait.json'
    if not f.is_file() or time.time()-f.stat().st_mtime>100:
        # During an admitted job wait.json can stay unchanged. Test the changing guard too.
        g=D/'stage2b_exclusive.json'
        if not g.is_file() or time.time()-g.stat().st_mtime>100:
            try:pulse()
            except (OSError,ValueError,subprocess.SubprocessError) as e:print(str(e),flush=True)
    time.sleep(12)

