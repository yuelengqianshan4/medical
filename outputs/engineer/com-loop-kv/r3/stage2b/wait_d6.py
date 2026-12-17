"""Only for D6. Never reserve the GPU lock while waiting on an external process."""
from base2b import *
import subprocess,fcntl
assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not BENCH.exists() and clear()['allowed']
fd=open(HERE/'waiting.lock','w')
fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
path=DEST/'stage2b_wait.json'
start=time.time()
attempts=[]
def available_lock():
    try:
        with LOCK.open('r') as test:
            fcntl.flock(test,fcntl.LOCK_EX|fcntl.LOCK_NB)
            return True
    except BlockingIOError:return False
def record(status):
    write(path,dict(task=TASK,timing_not_claimed=True,device_uuid=UUID,pid=os.getpid(),status=status,since=start,updated=time.time(),attempts=attempts,gpu=g,other_compute_pids=g['other_compute_pids']))
g=snap(1)
while True:
    assert clear()['allowed']
    g=snap(1)
    if not available(g) or not available_lock():
        record('waiting')
        time.sleep(6)
        continue
    if TRAIN.exists() and load(TRAIN)['status']!='complete':
        assert not ENDPOINT.exists() and load(HISTORY)['lock_released'] and not Path('/proc/'+str(load(TRAIN)['pid'])).exists()
        old=load(TRAIN)
        old.update(status='interrupted',last_recorded=len(old['steps']),eligible_for_reporting=False)
        tag=str(old['pid'])
        TRAIN.rename(HERE/('previous_training_raw_'+tag+'.json'))
        write(HERE/('previous_training_'+tag+'.json'),old)
    args=['--eval-only'] if ENDPOINT.exists() else []
    attempts.append(dict(start=time.time(),args=args))
    record('admitting')
    rc=subprocess.call([sys.executable,'-B','-u',str(HERE/'exclusive_d6.py')]+args)
    h=load(HISTORY)
    attempts[-1].update(rc=rc,end=time.time(),guard=h['pid'])
    g=snap(1)
    if rc==0 and h['status']=='complete' and h['lock_released']:
        record('complete')
        break
    if not (h.get('yielded') or (not h['phases'] and 'AssertionError' in h.get('error','') and 'free_mib' in h['error'])):
        record('stopped')
        raise RuntimeError(h.get('error'))
    record('waiting')
    time.sleep(6)
