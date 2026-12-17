"""One-off exclusive A6000s GPU1 allocation for com-loop-kv-pilot1-gpu-engineer."""
import fcntl,signal,traceback,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'r2'))
from binding import *
NAME='com-loop-kv-pilot1-gpu-engineer'
AUTH=('a9de5c776b906dcd408bf578f051d21455f0ec09657a2ff881aa4172fc4ad6ca','87c667bc99b1587a53a20fb23e164ca2074c63d43b1e3714a030443fd679f164')
UUID=CARDS[1][0]
def clearance():
    qp=queue_check()
    ok=(qp.get('pid'),qp.get('child'),qp.get('queue'),qp.get('phase'),qp.get('exited'))==(3951307,3994662,'stopped','seg',True)
    qp.update(allowed=ok and (sha(QDIR/'queue2.json'),sha(QDIR/'KiTS23_H_6x2_clean_NoMem_150ep.json'))==AUTH,
              authorized_gap=NAME,source_sha256=AUTH)
    return qp
def worker(task):
    assert task in ('r1','gate1a') and os.environ['CUDA_VISIBLE_DEVICES']==UUID
    assert os.getppid()==int(os.environ['KV_SUPERVISOR']) and clearance()['allowed']
    assert available(snap(1))
    shared.GPU,shared.BDF=CARDS[1]
    shared.now=lambda owned=():snap(1,owned)
    runpy.run_path(str(X/'code/runner.py' if task=='r1' else HERE/'gate.py'),run_name='__main__')
if len(sys.argv)==2:
    worker(sys.argv[1])
    sys.exit(0)
assert Path.cwd()==X and not os.environ.get('CUDA_VISIBLE_DEVICES') and not PILOT.exists()
start=time.monotonic()
seal=load('gate_ready.json')
assert seal['armed'] and seal['status']=='passed' and seal['code']==branch_id() and seal['r1_code']==shared.code_id()
assert clearance()['allowed']
global_lock=open(D/'locks/global_gpu1.lock','r')
fcntl.flock(global_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert available(snap(1))
prior=load('pilot_watch.json')
if prior['pid']==4090399 and Path('/proc/4090399').exists():
    assert prior['status']=='waiting_exclusive' and prior['child'] is None and prior['task']=='r1'
    assert Path('/proc/4090399/cwd').resolve()==X and Path('/proc/4090399/cmdline').read_bytes().endswith(b'code/../r2/dual.py\0')
    assert not Path('/proc/4090399/task/4090399/children').read_text().strip()
    write('logs/dual_before_authorized_gap.json',prior)
    os.kill(4090399,signal.SIGTERM)
    for _ in range(100):
        if not Path('/proc/4090399').exists():break
        time.sleep(.04)
    assert not Path('/proc/4090399').exists()
watch_lock=open('watch.lock','a')
fcntl.flock(watch_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
p=None
stage='gate1a' if R1.exists() else 'r1'
source=sha(__file__)
gpu=snap(1)
def state(status,**extras):
    d=dict(task=stage,status=status,allocation=NAME,pid=os.getpid(),child=p.pid if p else None,epoch_utc=time.time(),
           wall_s=time.monotonic()-start,queue2=clearance(),gpu=gpu,cards={'1':gpu},device_uuid=UUID,other_compute_pids=gpu['other_compute_pids'],
           saved_cells=sorted(t.stem for t in (X/'parts').glob('*.json')),**extras)
    write('pilot_watch.json',d)
    if stage=='r1':write('watch.json',d)
def stop(*args):raise InterruptedError('allocation interrupted')
signal.signal(signal.SIGTERM,stop)
def archive(path):
    d=X/'interrupted'/str(time.time_ns())
    d.mkdir(parents=True)
    path.rename(d/path.name)
try:
    for stage in (['gate1a'] if R1.exists() else ['r1','gate1a']):
        p=None
        state('checking_gpu1')
        candidate=X/('candidate.tmp' if stage=='r1' else 'gate_candidate.tmp')
        if candidate.exists():archive(candidate)
        if stage=='r1':
            for path in (X/'parts').glob('*.json'):
                if load(path)['device_uuid']!=UUID:archive(path)
        else:
            assert load(R1)['device_uuid']==UUID and load(R1)['status']=='complete'
        assert sha(__file__)==source and seal['code']==branch_id() and seal['r1_code']==shared.code_id()
        # Recheck while still holding the global lock, including after child exit.
        admissions=[]
        for n in range(18):
            gpu=snap(1)
            assert not gpu['other_compute_pids'] and clearance()['allowed']
            if available(gpu):admissions.append(gpu)
            else:admissions=[]
            if len(admissions)>=2 and admissions[-1]['utc_epoch']-admissions[0]['utc_epoch']>=3:break
            time.sleep(1)
        else:raise RuntimeError('GPU 1 not fully idle')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,NVIDIA_VISIBLE_DEVICES=UUID,KV_INDEX='1',KV_SUPERVISOR=str(os.getpid()))
        p=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),stage],env=env,start_new_session=True)
        hist=[]
        print('exclusive',stage,os.getpid(),p.pid,admissions[-1],flush=True)
        while True:
            gpu=snap(1,[p.pid])
            hist.append(gpu)
            if gpu['other_compute_pids'] or gpu['free_mib']<2048 or gpu['temp_c']>=89 or not clearance()['allowed']:
                raise RuntimeError(('exclusive GPU1 stop',gpu))
            if len(hist)%2==1:state('running')
            if p.poll() is not None:break
            time.sleep(.42)
        if p.returncode:raise RuntimeError(f'{stage} exited {p.returncode}')
        doc=load(candidate)
        assert doc['status']=='complete' and doc['device_uuid']==UUID and not doc['other_compute_pids'] and doc['pid']==p.pid
        assert any(r['ours']==[p.pid] for r in hist)
        if stage=='r1':
            assert doc['code']==shared.code_id() and len(list((X/'parts').glob('*.json')))==19
        else:assert doc['r1_sha256']==sha(R1) and doc['code']==branch_id()
        gpu=snap(1)
        assert not gpu['other_compute_pids'] and clearance()['allowed']
        doc.update(gpu_history=hist,watch_wall_s=time.monotonic()-start,final_snapshot=gpu,queue2_clearance=clearance(),
           allocation_code={'binding.py':sha(HERE/'binding.py'),'../slot1.py':source},locked_admission=admissions,global_gpu1_lock_held=True)
        write(R1 if stage=='r1' else PILOT,doc)
        state('complete')
        print('published',stage,flush=True)
except BaseException:
    if p and p.poll() is None:
        p.terminate()
        try:p.wait(timeout=6)
        except subprocess.TimeoutExpired:p.kill();p.wait()
    if gpu['other_compute_pids'] and stage=='r1' and len(hist)>=2:
        for path in (X/'parts').glob('*.json'):
            if load(path)['last']['utc_epoch']>=hist[-2]['utc_epoch']:archive(path)
    state('stopped',error=traceback.format_exc())
    raise
finally:
    global_lock.close()
    print('GPU1 lock released',flush=True)
