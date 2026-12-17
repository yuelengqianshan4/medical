"""Manual only. Even GPU telemetry is behind a fully completed and released Queue 2."""
from pathlib import Path
import os,sys,time,signal,fcntl,subprocess,argparse
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'r2'))
from binding import queue_permission,QDIR,snap,CARDS,D,X,load,write,sha
UUID=CARDS[1][0]
LIMIT={'r4-0':180,'r4-1':120,'r4-2':1380,'replay':180}
def source():return {p.name:sha(p) for p in sorted(R.glob('*.py'))}
def eligible(q,w,bench,alive):
    return (q.get('lock_released') is True and queue_permission(q,w,alive)['allowed']
        and bench.get('additional_arm')=='H_6x2_clean_NoMem' and len(set(bench['case_ids']))==98)
def finished():
    q=load(QDIR/'queue2.json')
    if q.get('status')!='complete' or q.get('phase')!='done' or not q.get('lock_released'):return False
    p=QDIR/'KITS23_NOMEM_150EP_CLEAN_BENCHMARK.json'
    w=load(QDIR/'KiTS23_H_6x2_clean_NoMem_150ep.json')
    if not p.is_file() or sha(p)!=q['result_sha256']:return False
    b=load(p)
    return (eligible(q,w,b,lambda pid:Path(f'/proc/{pid}').exists()) and
        b['training_sha256']==sha(QDIR/'KiTS23_H_6x2_clean_NoMem_150ep.json') and
        b['status']=='complete' and b['gpu_uuid']==UUID and b['primary']=='official_8view' and
        b['mirror_axes_primary']==[0,1,2] and len(b['case_ids'])==98 and
        set(b['views']['official_8view']['arms'][b['additional_arm']]['cases'])==set(b['case_ids']))
def idle(g):
    return g['index']==1 and g['device_uuid']==UUID and g['temp_c']<85 and not g['other_compute_pids'] and g['used_mib']<500 and g['util']==0
def child(a):
    assert os.getppid()==int(os.environ['KV_SUPERVISOR']) and os.environ['CUDA_VISIBLE_DEVICES']==UUID
    assert finished() and idle(snap(1))
    import model4 as m
    m.pin.pinned()
    m.lib.protocol()
    m.lib.setup()
    with m.sdpa_kernel(m.SDPBackend.FLASH_ATTENTION):
        if a.stage=='r4-1':
            import fold4
            passed=fold4.run()
        elif a.stage=='r4-0':
            import eval4
            passed=eval4.parity(a.model)
        elif a.stage=='replay':
            import eval4
            passed=eval4.replay(a.model,a.seed)
        else:
            import train4,eval4,gc
            out=train4.train(a.arm,a.d0)
            gc.collect()
            m.torch.cuda.empty_cache()
            passed=eval4.evaluate(*out,a.d0)
    return 0 if passed else 3
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=LIMIT)
    ap.add_argument('--arm',choices=['focal','wf','control'],default='focal')
    ap.add_argument('--model',choices=['h6','h4','both'],default='both')
    ap.add_argument('--seed',type=int,choices=[17,29,43])
    ap.add_argument('--d0',action='store_true')
    ap.add_argument('--execute',action='store_true')
    ap.add_argument('--worker',action='store_true')
    ap.add_argument('--wait-complete',action='store_true',help='After explicit execution authorization only. Poll Queue 2 JSON, no GPU queries while unfinished.')
    a=ap.parse_args()
    assert __debug__ and R==X/'r4' and Path.cwd()==X
    if not a.execute:
        print('PREP ONLY. No GPU checks. Explicit authorization required.')
        return 0
    if a.stage=='replay':assert a.seed and a.model!='both'
    if a.worker:return child(a)
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not os.environ.get('KV_SUPERVISOR')
    if a.stage in ('r4-0','r4-1'):assert not a.d0 and a.arm=='focal' and a.seed is None
    cert=load(R/'selfcheck.json')
    assert cert['status']=='passed' and cert['code']==source()
    if a.wait_complete:
        while not finished():
            q=load(QDIR/'queue2.json')
            if q.get('status') in ('stopped','failed','timed_out'):
                raise SystemExit('Queue 2 stopped. Not a release.')
            time.sleep(2)
    assert finished(),'Queue 2 incomplete. No GPU query or lock acquisition.'
    lock=open(D/'locks/global_gpu1.lock','r')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    out=R/('guard_'+a.stage+'_'+str(time.time_ns())+'.json')
    report=dict(args=vars(a),pid=os.getpid(),samples=[],status='admission',code=source(),limit=LIMIT[a.stage],timing_not_claimed=True)
    p=None
    def abort(*args):raise InterruptedError('supervisor interrupted')
    signal.signal(signal.SIGTERM,abort)
    try:
        for i in range(2):
            if i:time.sleep(2)
            assert finished()
            g=snap(1)
            report['samples'].append(g)
            assert idle(g),g
        start=time.monotonic()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,NVIDIA_VISIBLE_DEVICES=UUID,KV_SUPERVISOR=str(os.getpid()),
            OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1')
        p=subprocess.Popen([sys.executable,'-B','-u',str(R/'launch4.py'),*sys.argv[1:],'--worker'],env=env,start_new_session=True)
        report.update(child=p.pid,status='running')
        write(out,report)
        while p.poll() is None:
            dt=time.monotonic()-start
            if dt>=LIMIT[a.stage]:raise TimeoutError('budget exhausted, partial results retained')
            if dt<1 or dt-report.get('last_sample',-10)>=3:
                g=snap(1,[p.pid])
                report['samples'].append(g)
                assert not g['other_compute_pids'] and g['temp_c']<85 and g['free_mib']>12000,g
                report.update(last_sample=dt)
                write(out,report)
            try:p.wait(timeout=max(.01,min(1,LIMIT[a.stage]-(time.monotonic()-start))))
            except subprocess.TimeoutExpired:pass
        report.update(status={0:'passed',3:'gate_failed_or_incomplete'}.get(p.returncode,'failed'),exit=p.returncode,wall_s=time.monotonic()-start)
        return p.returncode
    except BaseException as e:
        report.update(status='stopped',reason=repr(e))
        raise
    finally:
        if p is not None and p.poll() is None:
            p.terminate()
            try:p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        fcntl.flock(lock,fcntl.LOCK_UN)
        report['released']=True
        write(out,report)
if __name__=='__main__':sys.exit(main())

