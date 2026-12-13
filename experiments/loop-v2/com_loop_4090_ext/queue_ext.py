"""Detached, fail-closed E1 -> E2 coordinator. Never switch devices."""
from common import *
import fcntl
import signal
import traceback

LOG=X/'queue.json'
def main():
    import lung
    lock=(X/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=read(X/'cpu_checks.json')
    assert manifest['status']=='passed'
    assert all(sha(HERE/name)==manifest['files'][name] for name in ('controls.py','folddata.py','common.py'))
    tests=read(X/'lung_checks.json')
    assert tests['status']=='passed' and tests['sha']==sha(HERE/'lung.py') and tests['original_code']==lung.cs.sources()
    doc=dict(pid=os.getpid(),uuid=U,created=time.time(),code={p.name:sha(p) for p in HERE.glob('*.py')},
             git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             completed=[],history=[],gpu_budget_seconds=2100)
    def record(status,**kwargs):
        doc.update(status=status,updated=time.time(),**kwargs)
        save(LOG,doc)
    def interrupted(*_):
        raise InterruptedError('coordinator interrupted')
    signal.signal(signal.SIGTERM,interrupted)
    start=None
    try:
        if not RESULT.exists():
            for name in [F,'convert',N,'merge']:
                if name=='convert' and (X/'conversion.json').exists():
                    artifact=read(X/'conversion.json')
                    assert artifact['status']=='complete' and sha(X/(N+'.pt'))==artifact['endpoint_sha256']
                    doc['completed'].append(name)
                    continue
                env=dict(os.environ)
                if name!='merge':
                    while True:
                        g=gpu()
                        record('waiting_for_exclusive',phase=name,gpu=g)
                        if idle(g):
                            break
                        if start and time.time()-start>=2100:
                            raise TimeoutError('E1 time budget expired during re-admission')
                        time.sleep(8)
                    doc['history'].append(dict(stage=name,admission=g))
                    env.update(CUDA_VISIBLE_DEVICES=U,NVIDIA_VISIBLE_DEVICES=U)
                if start is None:
                    start=time.time()
                    doc['e1_start']=start
                with (X/'logs'/(name+'.log')).open('ab') as log:
                    p=subprocess.Popen([sys.executable,'-B','-u',str(HERE/'controls.py'),name],
                        env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:
                    while p.poll() is None:
                        g=gpu([p.pid])
                        record('running',phase=name,gpu=g,child=p.pid,elapsed=time.time()-start)
                        if g['other_compute_pids'] or g['temp_c']>=89:
                            raise RuntimeError(f'Exclusivity or temperature stop {g}')
                        if time.time()-start>=2100:
                            raise TimeoutError('E1 hard wall 35 min')
                        try:
                            p.wait(timeout=4)
                        except subprocess.TimeoutExpired:
                            pass
                    if p.returncode:
                        raise RuntimeError(f'{name} exited {p.returncode}, inspect logs/{name}.log')
                finally:
                    if p.poll() is None:
                        p.terminate()
                        try:
                            p.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            p.kill()
                            p.wait()
                doc['completed'].append(name)
            doc['e1_seconds']=time.time()-start
        assert read(RESULT)['status']=='complete'
        record('running',phase='E2',e1_sha256=sha(RESULT),child=None)
        lung.launch()
        record('complete')
    except BaseException:
        record('stopped',error=traceback.format_exc())
        raise

if __name__=='__main__':
    main()
