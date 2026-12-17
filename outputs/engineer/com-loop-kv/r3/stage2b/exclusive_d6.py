"""One supervisor, one GPU UUID, one lock for the authorized train and evaluate stages."""
from base2b import *
import signal,fcntl,subprocess,traceback,shutil
def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not BENCH.exists()
    assert sys.argv[1:] in ([],['--eval-only'])
    resume=len(sys.argv)>1
    if not resume:assert not ENDPOINT.exists() and not TRAIN.exists()
    else:assert load(TRAIN)['status']=='complete' and load(TRAIN)['endpoint_sha256']==sha(ENDPOINT)
    pinned()
    cert=load(DEST/'stage2b_cpu.json')
    assert cert['status']=='passed' and all(sha(HERE/f)==h for f,h in cert['code'].items())
    t0=time.monotonic()
    data=dict(task=TASK,device_uuid=UUID,other_compute_pids=[],pid=os.getpid(),status='checking',phases=[],samples=[],code=signature(),admission=[],queue=clear(),lock=str(LOCK),memory_fraction=.72,timing_not_claimed=True,shared_admission=True,admission_rule='GPU 1, global_gpu1.lock, free_mib >= 40000 and temp_c < 87')
    path=HISTORY
    if path.exists():
        assert load(path)['status']!='complete'
        path.rename(HERE/('previous_guard_'+str(time.time_ns())+'.json'))
    def emit(**kw):
        data.update(**kw,wall_s=time.monotonic()-t0)
        write(path,data)
    lock=open(LOCK,'r')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def stop(*args):raise InterruptedError('requested stop')
    signal.signal(signal.SIGTERM,stop)
    p=None
    def retire():
        if p is not None and p.poll() is None:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=4)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGKILL)
                p.wait(timeout=3)
    try:
        assert clear()['allowed']
        for _ in range(2):
            if data['admission']:time.sleep(3)
            g=snap(1)
            assert available(g) and clear()['allowed'],g
            data['admission'].append(g)
            data['other_compute_pids']=sorted(set(data['other_compute_pids'])|set(g['other_compute_pids']))
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,NVIDIA_VISIBLE_DEVICES=UUID,KV_SUPERVISOR=str(os.getpid()),
                 PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',KV_INDEX='1',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1')
        for stage in (['evaluate'] if resume else ['train','evaluate']):
            job=HERE/('train_d6.py' if stage=='train' else 'evaluate_d6.py')
            if stage=='evaluate':
                assert load(TRAIN)['status']=='complete' and load(TRAIN)['endpoint_step']==500 and sha(ENDPOINT)==load(TRAIN)['endpoint_sha256']
                assert sha(job)==load(HERE/'evaluation_ready.json')['sha256']
            assert signature()==data['code']
            assert shutil.disk_usage(DEST).free>=10*2**30 and clear()['allowed']
            for j in range(10):
                g=snap(1)
                if available(g):break
                assert g['index']==1,g
                time.sleep(1)
            assert available(g)
            p=subprocess.Popen([sys.executable,'-B','-u',str(job)],env=env,start_new_session=True)
            phase=dict(stage=stage,sha256=sha(job),pid=p.pid,start=time.time())
            data['phases'].append(phase)
            emit(status='running',current=stage,child=p.pid)
            print('START',stage,p.pid,g,flush=True)
            while True:
                g=snap(1,[p.pid])
                data['samples'].append(g)
                data['other_compute_pids']=sorted(set(data['other_compute_pids'])|set(g['other_compute_pids']))
                if not available(g) or not clear()['allowed']:
                    data['yielded']=True
                    raise RuntimeError(('free memory or thermal guard',g))
                if len(data['samples'])%5==1:emit()
                if p.poll() is not None:break
                time.sleep(.78)
            phase.update(exit=p.returncode,wall_s=time.time()-phase['start'])
            if p.returncode:raise RuntimeError((stage,p.returncode))
            assert sha(job)==phase['sha256'] and data['code']==signature()
            print('EXIT',stage,phase['wall_s'],flush=True)
        assert load(BENCH)['status']=='complete'
        data.update(status='complete',result_sha256=sha(BENCH))
    except BaseException:
        retire()
        data.update(status='stopped',error=traceback.format_exc())
        raise
    finally:
        lock.close()
        print('GPU 1 lock released',time.monotonic()-t0,flush=True)
        emit(lock_released=True)
if __name__=='__main__':main()
