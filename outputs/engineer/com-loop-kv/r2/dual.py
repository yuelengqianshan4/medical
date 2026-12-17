"""One worker at a time. GPU 1 requires a successfully completed KiTS23 Queue 2."""
import fcntl,signal,traceback,shutil
from binding import *
from contextlib import ExitStack

lock=open(X/'watch.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PILOT.exists()
code=shared.code_id()
for prior in [load('cpu_preflight.json'),load('synthetic.json')]:
    assert prior['status']=='passed' and all(code[k]==v for k,v in prior['source'].items())
t0=time.monotonic()
p=None
task='gate1a' if R1.exists() else 'r1'
cards={}
qp=queue_check()
def record(status,index=None,**extra):
    selected=cards.get(index,{})
    data=dict(pid=os.getpid(),child=p.pid if p else None,task=task,status=status,epoch_utc=time.time(),
        wall_s=time.monotonic()-t0,device_uuid=selected.get('device_uuid'),gpu=selected,
        other_compute_pids=selected.get('other_compute_pids',[]),cards=cards,queue2=qp,
        saved_cells=sorted(k.stem for k in (X/'parts').glob('*.json')),**extra)
    write('pilot_watch.json',data)
    if task=='r1':write('watch.json',data)
def stop(*args):raise InterruptedError('Supervisor stopped')
signal.signal(signal.SIGTERM,stop)
def release():
    if p and p.poll() is None:
        p.terminate()
        try:p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
def choose():
    global cards,qp
    qp=queue_check()
    cards={i:snap(i) for i in (0,1)}
    return [i for i in (0,1) if available(cards[i]) and (i==0 or qp['allowed'])]
def archive(path):
    dest=X/'interrupted'/str(time.time_ns())
    dest.mkdir(parents=True)
    path.rename(dest/path.name)
def ready():
    if not (X/'gate_ready.json').exists():return False
    cert=load('gate_ready.json')
    return cert['status']=='passed' and cert['code']==branch_id() and cert['r1_code']==code
def run(index):
    global p,qp
    uuid=CARDS[index][0]
    candidate=X/('candidate.tmp' if task=='r1' else 'gate_candidate.tmp')
    if candidate.exists():archive(candidate)
    if task=='r1':
        for path in (X/'parts').glob('*.json'):
            if load(path)['device_uuid']!=uuid:archive(path)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,NVIDIA_VISIBLE_DEVICES=uuid,KV_INDEX=str(index))
    p=subprocess.Popen([sys.executable,'-B','-u','r2/binding.py',task],env=env,start_new_session=True)
    hist=[]
    print(time.ctime(),task,index,p.pid,flush=True)
    while True:
        g=cards[index]=snap(index,[p.pid])
        hist.append(g)
        if index==1:qp=queue_check()
        record('running',index)
        if g['other_compute_pids'] or g['free_mib']<2048 or g['temp_c']>=89 or (index and not qp['allowed']):
            release()
            print('yield',g,flush=True)
            if task=='r1':
                for path in (X/'parts').glob('*.json'):
                    if load(path)['last']['utc_epoch']>=hist[max(0,len(hist)-2)]['utc_epoch']:archive(path)
            if candidate.exists():archive(candidate)
            p=None
            return False
        if p.poll() is not None:break
        time.sleep(1)
    if p.returncode:raise RuntimeError(f'{task} exited {p.returncode}')
    doc=load(candidate)
    assert doc['status']=='complete' and doc['device_uuid']==uuid and not doc['other_compute_pids']
    assert doc['pid']==p.pid
    if task=='r1':
        assert doc['code']==code and len(list((X/'parts').glob('*.json')))==19
    else:
        assert doc['r1_sha256']==sha(R1) and doc['code']==branch_id()
    doc.update(gpu_history=hist,watch_wall_s=time.monotonic()-t0,final_snapshot=g,queue2_clearance=qp,
               allocation_code={s:sha(HERE/s) for s in ('binding.py','dual.py')})
    write(R1 if task=='r1' else PILOT,doc)
    record('complete',index)
    return True
try:
    while True:
        possible=choose()
        if task=='gate1a' and not ready():
            record('waiting_cpu_checks')
            time.sleep(6)
            continue
        record('waiting_exclusive')
        if not possible:
            time.sleep(12)
            continue
        time.sleep(3)
        second=choose()
        both=[i for i in possible if i in second]
        if not both:continue
        assert shared.code_id()==code
        with ExitStack() as stack:
            ix=both[0]
            if ix==1:
                f=stack.enter_context((D/'locks/global_gpu1.lock').open('r'))
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    time.sleep(5)
                    continue
                qp=queue_check()
                if not qp['allowed']:continue
            if not available(snap(ix)):continue
            if not run(ix):continue
            if task=='gate1a':break
            p=None
            task='gate1a'
except BaseException:
    release()
    record('stopped',error=traceback.format_exc())
    raise
