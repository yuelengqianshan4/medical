"""One-off exclusive A6000s GPU1 allocation for com-loop-kv-pilot2-gpu-engineer."""
import fcntl,signal,traceback,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'r2'))
from binding import *
NAME='com-loop-kv-pilot2-gpu-engineer'
AUTH=('a9de5c776b906dcd408bf578f051d21455f0ec09657a2ff881aa4172fc4ad6ca','87c667bc99b1587a53a20fb23e164ca2074c63d43b1e3714a030443fd679f164')
UUID=CARDS[1][0]
def clearance():
    qp=queue_check()
    ok=(qp.get('pid'),qp.get('child'),qp.get('queue'),qp.get('phase'),qp.get('exited'))==(3951307,3994662,'stopped','seg',True)
    qp.update(allowed=ok and (sha(QDIR/'queue2.json'),sha(QDIR/'KiTS23_H_6x2_clean_NoMem_150ep.json'))==AUTH,
              authorized_gap=NAME,source_sha256=AUTH)
    return qp
FOLDER=X/'r3'
OUT=FOLDER/'pilot2_gate2a.json'
EAGER=FOLDER/'pilot2_eager.json'
ST=FOLDER/'quick_status.json'
sources=lambda: {p.name:sha(p) for p in FOLDER.glob('*.py')}
def sealed():
    seal=load(X/'gate_ready.json')
    assert seal['code']==branch_id() and seal['r1_code']==shared.code_id()
    for k,t in [('pilot2_core','pilot2_core_cpu'),('pilot2_ops','pilot2_cpu'),('layout_select','layout_cpu')]:
        cert=load(FOLDER/(t+'.json'))
        assert cert['status']=='passed' and cert['source']==sha(FOLDER/(k+'.py'))
    assert sha(PILOT).startswith('0242d2b3') and sha(R1).startswith('ba91828d')
if __name__=='__main__':
    assert Path.cwd()==X and not os.environ.get('CUDA_VISIBLE_DEVICES')
    sealed()
    assert not OUT.exists() and not EAGER.exists() and not (FOLDER/'eager.tmp').exists() and not (FOLDER/'paired.tmp').exists()
    code=sources()
    lock=open(D/'locks/global_gpu1.lock','r')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert clearance()['allowed']
    admissions=[snap(1)]
    assert available(admissions[0])
    time.sleep(3)
    admissions.append(snap(1))
    assert available(admissions[-1]) and clearance()['allowed']
    start=time.monotonic()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,NVIDIA_VISIBLE_DEVICES=UUID,KV_INDEX='1',KV_SUPERVISOR=str(os.getpid()),
       KV_START=str(start),TORCHINDUCTOR_COMPILE_THREADS='6',TORCH_DEVICE_BACKEND_AUTOLOAD='0',TORCHINDUCTOR_FX_GRAPH_CACHE='1',
       OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    p=subprocess.Popen([sys.executable,'-B','-u',str(FOLDER/'quick.py')],env=env,start_new_session=True)
    hist=[]
    print('begin',os.getpid(),p.pid,admissions,flush=True)
    def note(s,**kw):
        write(ST,dict(status=s,epoch=time.time(),device_uuid=UUID,wall_s=time.monotonic()-start,pid=os.getpid(),child=p.pid,
            gpu=hist[-1] if hist else admissions[-1],other_compute_pids=hist[-1]['other_compute_pids'] if hist else [],**kw))
    def stop(*a):raise InterruptedError('interrupted')
    signal.signal(signal.SIGTERM,stop)
    def retire():
        if p.poll() is not None:return
        os.killpg(p.pid,signal.SIGTERM)
        try:p.wait(timeout=1)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL)
            p.wait(timeout=1)
    def publish(path,raw,partial=False):
        d=load(raw)
        assert d['pid']==p.pid and d['device_uuid']==UUID and d['code']==code==sources()
        assert d['status']=='complete' and not d['other_compute_pids']
        if path==OUT:assert d['eager_sha256']==sha(FOLDER/'eager.tmp')
        d.update(gpu_history=hist,allocation=NAME,admission=admissions,queue2_clearance=clearance(),
            lock_held=True,watch_wall_s=time.monotonic()-start,partial_compile=partial)
        write(path,d)
    try:
        while True:
            g=snap(1,[p.pid])
            hist.append(g)
            if g['other_compute_pids'] or g['free_mib']<2048 or g['temp_c']>=89 or not clearance()['allowed']:
                raise RuntimeError(('yield',g))
            if len(hist)%2:note('running')
            if (FOLDER/'eager.tmp').exists() and not EAGER.exists():
                publish(EAGER,FOLDER/'eager.tmp')
                print('EAGER PUBLISHED',time.monotonic()-start,flush=True)
            if p.poll() is not None:break
            if time.monotonic()-start>296:
                retire()
                break
            time.sleep(.42)
        assert EAGER.exists() and not snap(1)['other_compute_pids'] and clearance()['allowed']
        candidate=FOLDER/'paired.tmp'
        if candidate.exists():
            assert load(candidate)['pairs']
            publish(OUT,candidate,p.returncode!=0)
            note('complete',child_exit=p.returncode)
            print('GATE PUBLISHED',time.monotonic()-start,flush=True)
        else:raise RuntimeError(('no paired data',p.returncode))
    except BaseException:
        retire()
        note('stopped',error=traceback.format_exc())
        raise
    finally:
        lock.close()
        print('GPU 1 lock released',time.monotonic()-start,flush=True)
