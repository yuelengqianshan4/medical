"""Accuracy-only R4 allocation. No previous queue files are mutated during the three phases."""
import sys,os,time,subprocess,fcntl,signal,traceback,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
R=HERE.parent
sys.path[:0]=[str(R),str(R.parent/'r2')]
from binding import X,D,snap,CARDS,load,write,sha,QDIR
UUID=CARDS[1][0]
TASK='com-loop-kv-r4-gpu-engineer'
LOCK=D/'locks/global_gpu1.lock'
Q=QDIR/'queue2.json'
TR=QDIR/'KiTS23_H_6x2_clean_NoMem_150ep.json'
FILES=[R/'r4_0_both.json',R/'r4_1.json',R/'focal_native/r4_2.json']
LIMITS=[600,420,3000]
RUN=R/'r4_status.json'
assert __debug__ and R==X/'r4' and Path.cwd()==X
def released():
    q=load(Q)
    return (q.get('status')=='stopped' and q['pid']==551526 and q['child']==551578 and q['lock_released']
        and all(not Path('/proc',str(pid)).exists() for pid in [551526,551578])
        and sha(Q)=='fb3aac59ea08d34e11b69f879fe8f6259897fbd402d7542a8d198e7075a0e7ac'
        and sha(TR)=='228123e15eee8a54aa0612b2c2241d22ce29c3450bc49774f9534c2a5dc5a6e5')
def ok(g):
    return g['index']==1 and g['device_uuid']==UUID and g['free_mib']>=40000 and g['temp_c']<92
def source():return {p.name:sha(p) for p in sorted(R.glob('*.py'))}
def verify():
    t=load(R/'selfcheck.json')
    assert t['status']=='passed' and source()==t['code']
    assert released()
def ct_only():
    from model4 import H4,H6,sha,write,WEIGHTS,native,versions
    from eval4 import context,weight_key,fingerprint,build,scan,score,bm,ThreadPoolExecutor
    ct0,n0,rows,ctx,meta=context()
    base,head=native.build_primus_official(WEIGHTS)
    results={}
    jobs={}
    with bm.threadpool_limits(1),ThreadPoolExecutor(max_workers=1) as ex:
        for a in ('h6','h4'):
            ident,path,kind=weight_key(a)
            key=fingerprint(sha(path),ident)
            folder=R/('parity_'+a)
            folder.mkdir(exist_ok=True)
            if (folder/'ct.json').exists():
                assert load(folder/'ct.json')['key']==key
            else:
                print('CT',a,time.time(),flush=True)
                z=scan(folder,build(base,path,kind),head,rows,key)
                jobs[a]=ex.submit(score,folder,ct0,ctx,meta,'D0_'+ident,z,[ident],key)
        for j in jobs.values():j.result()
    for a,id0 in (('h6',H6),('h4',H4)):
        z=load(R/('parity_'+a)/'ct.json')
        assert z['status']=='complete' and z['volumes']==1564
        results[a]=dict(ct=z['comparisons'][id0],points=z['model_row']['points'],reference=ct0['model_rows'][id0]['points'],sha256=sha(R/('parity_'+a)/'ct.json'))
    return dict(status='complete',task=TASK,scope='D0 CT-RATE only. Nodule B2 belongs to R4-2.',volumes_per_arm=1564,arms=results,
        strict_zero_error=all(x['ct']['identical'] for x in results.values()),strict_nonnegative=all(x['ct']['strict_nonnegative'] for x in results.values()),
        writer_band=all(x['ct']['writer_band'] for x in results.values()),source=versions())
def worker(i):
    verify()
    assert os.getppid()==int(os.environ['KV_SUPERVISOR']) and os.environ['CUDA_VISIBLE_DEVICES']==UUID and ok(snap(1))
    import model4 as m,core
    m.shared.available=core.available=ok
    assert core.GPU==UUID
    m.pin.pinned()
    m.lib.protocol()
    m.lib.setup()
    if i==2:
        m.torch.cuda.set_per_process_memory_fraction(.56,0)
    print('GPU1 INITIALIZED',i,flush=True)
    # Text self-attention needs its native masked SDPA dispatcher. CT image_features and B2 select Flash internally.
    if i==0:write(FILES[0],ct_only())
    with m.sdpa_kernel(m.SDPBackend.FLASH_ATTENTION):
        if i==1:
            import fold4
            fold4.run()
        if i==2:
            import train4,eval4,gc
            from torch.utils.checkpoint import checkpoint
            from types import MethodType
            build_orig=train4.build
            def low_memory_build(*args,**kwargs):
                net=build_orig(*args,**kwargs)
                ordinary=net.phase
                def phase(self,x,r,k):
                    if k!=0 or not m.torch.is_grad_enabled():return ordinary(x,r,k)
                    assert not self.training and not self.d0 and self.width==6
                    for b in self.eva.blocks[2:8]:
                        x=checkpoint(b,x,rope=r,use_reentrant=False,preserve_rng_state=True)
                    return x
                net.phase=MethodType(phase,net)
                return net
            train4.build=low_memory_build
            print("Memory only: recompute first visit blocks 2..7, non-reentrant RNG preserved; resume from saved optimizer/stream cursor",flush=True)
            f=train4.train('focal',False)
            gc.collect()
            m.torch.cuda.empty_cache()
    if i==2:eval4.evaluate(*f,False)
    assert load(FILES[i])['status']=='complete'
def enter():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    verify()
    lock=open(LOCK,'r')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    verify()
    uid=str(time.time_ns())
    st=dict(status='starting',task=TASK,pid=os.getpid(),attempt=uid,uuid=UUID,lock=str(LOCK),released=False,admission='free_mib >= 40000, temp_c < 92',timing_not_claimed=True,other_compute_pids=[],limits=LIMITS,phases=[],source=source(),launcher=sha(__file__),previous=['control/stopped_861274.json','control/stopped_868465.json'],activation_checkpoint='native blocks 2..7, Stage-B gradient steps 101..500, non-reentrant, RNG preserved',allocator='expandable_segments:True',fraction=.56)
    def emit(**kw):
        st.update(updated=time.time(),**kw)
        write(RUN,st)
    def interrupt(*a):raise InterruptedError('supervisor termination')
    signal.signal(signal.SIGTERM,interrupt)
    p=None
    def observe():
        g=snap(1,[p.pid] if p else [])
        st['other_compute_pids']=sorted(set(st['other_compute_pids']+g['other_compute_pids']))
        st['gpu']=g
        return g
    try:
        for i,dst in enumerate(FILES):
            label='r4-'+str(i)
            if dst.exists() and load(dst)['status']=='complete' and load(dst).get('sealed_by_controller'):
                assert load(dst)['task']==TASK
                st['phases'].append(dict(label=label,prior=sha(dst),status='complete'))
                continue
            emit(status='admission',phase=label)
            while not ok(observe()):
                emit()
                time.sleep(4)
            verify()
            started=time.monotonic()-[10,0,242][i]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,NVIDIA_VISIBLE_DEVICES=UUID,KV_SUPERVISOR=str(os.getpid()),KV_INDEX='1',
                PYTORCH_ALLOC_CONF='expandable_segments:True',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1',TORCH_DEVICE_BACKEND_AUTOLOAD='0')
            stdout=HERE/(label+'_'+uid+'.log')
            row=dict(label=label,start_epoch=time.time(),log=stdout.name,status='running',admission=st['gpu'],samples=[])
            st['phases'].append(row)
            with stdout.open('a') as f:
                p=subprocess.Popen([sys.executable,'-B','-u',__file__,'worker',str(i)],env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            emit(status='running',child=p.pid)
            print(label,p.pid,stdout,flush=True)
            while p.poll() is None:
                g=observe()
                row['samples'].append(g)
                assert ok(g),g
                elapsed=time.monotonic()-started
                if elapsed>=LIMITS[i]:raise TimeoutError(label+' cap')
                row.update(elapsed_s=elapsed)
                emit()
                try:p.wait(timeout=min(4,LIMITS[i]-elapsed))
                except subprocess.TimeoutExpired:pass
            row.update(exit=p.returncode,elapsed_s=time.monotonic()-started)
            assert p.returncode==0,(label,stdout,p.returncode)
            p=None
            doc=load(dst)
            assert doc['status']=='complete'
            doc.update(task=TASK,device_uuid=UUID,timing_not_claimed=True,sealed_by_controller=True,
                other_compute_pids=sorted({pid for g in row['samples']+[row['admission']] for pid in g['other_compute_pids']}))
            write(dst,doc)
            row.update(status='complete',result=sha(dst))
            write(HERE/(label+'_guard.json'),row)
            emit(child=None)
        emit(status='complete',phase='handoff')
    except BaseException:
        emit(status='stopped',error=traceback.format_exc())
        raise
    finally:
        if p and p.poll() is None:
            p.terminate()
            try:p.wait(timeout=4)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        lock.close()
        emit(released=True)
    os.execv('/bin/bash',['bash',str(HERE/'handoff.sh')])
if __name__=='__main__':
    if sys.argv[1:2]==['worker']:worker(int(sys.argv[2]))
    else:enter()

