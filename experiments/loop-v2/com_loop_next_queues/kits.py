"""GPU 1 continuation. Hold the campaign lock only after both predecessor receipts."""
from isolate import *
import traceback

PREVIOUS=CLEAN/'KITS23_150EP_CLEAN_COM_LOOP_BENCHMARK.json'
NAME='H_6x2_NoMem_StageB_clean'
SHA='de91dcfa97158d8a874b96a30a2647320a0f581e6bb6a21f142e0e41b4eaac72'
CT=X/'CTRATE_NOMEM_STAGEB_BENCHMARK.json'
RESULT=X/'KITS23_NOMEM_150EP_CLEAN_BENCHMARK.json'
OLD_CT=PARENT/'CTRATE_COM_LOOP_CLEAN_BENCHMARK.json'
MODEL=X/(NAME+'.pt')
K='KiTS23'

def ct_inputs():
    import com_model as cm
    import benchmark as bm
    import run_staged_moats as d1
    import torch
    assert sha(MODEL)==SHA and sha(bm.ct.WEIGHTS)==cs.S0_HASH
    assert bm.ct.ROOT==D/'stage3-reaudit'
    bm._verify(bm.ct.ROOT/'ctrate_manifest.json',bm.MANIFEST)
    bm._verify(bm.ct.FEATURES/'Official_CRM.npz',bm.ARCHIVE)
    ref=load(OLD_CT)['model_rows'][H6]
    assert sha(PARENT/ref['archive'])==ref['archive_sha256']=='2030827d203cf63a8f4dc2fc45afc01e54eb6fa9aaf2c2b5c18c953b01317c0e'
    base,head=d1.build_primus_official(bm.ct.WEIGHTS)
    net=cm.Loop(base,SPECS[H6]['kind'])
    net.memory=d1.ZeroMemory()
    state=torch.load(MODEL,map_location='cpu',weights_only=True)
    assert not any(k.startswith('memory.') for k in state)
    net.load_state_dict(state,strict=True)
    return bm,net.eval().requires_grad_(False),head.eval().requires_grad_(False)

def ct_preempted(g):
    # Only contention is retryable. Capacity and thermal stops remain fatal.
    return bool(g['other_compute_pids']) and g['temp']<89 and g['free_mib']>=750

def scan_ct(bm,net,head,rows,guard,report,progress):
    # Keep the original B=4 boundaries, row order, evaluator and normalized FP32 output.
    key=sha256((SHA+bm.MANIFEST+report['evaluator_sha256']+sha(__file__)).encode()).hexdigest()
    folder=X/'cache'/'ct_resume'/key
    folder.mkdir(parents=True,exist_ok=True)
    def encode(x):
        guard()
        return {16:net(x)}
    blocks=[]
    report['reused_volumes']=0
    for i in range(0,len(rows),100):
        guard()
        part=rows[i:i+100]
        path=folder/f'{i}.npz'
        if path.exists():
            with bm.np.load(path,allow_pickle=False) as f:
                z=f['fixed16']
            report['reused_volumes']+=len(part)
        else:
            z=bm.ct.image_features(bm.CRM,part,bm.DEVICE,batch=4,
                    model_pair=(encode,lambda x:(head(x),None)))[16]
        if z.shape!=(len(part),768) or z.dtype!=bm.np.float32 or not bm.np.isfinite(z).all():
            raise FloatingPointError(f'Invalid CT features at {i}')
        if not path.exists():
            tmp=path.with_suffix('.partial.npz')
            bm.np.savez(tmp,fixed16=z)
            tmp.replace(path)
        blocks.append(z)
        progress(NAME,i+len(part))
    return bm.np.concatenate(blocks)

def ct_stage():
    verify_worker(A6)
    import torch
    torch.cuda.set_per_process_memory_fraction(.72,0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(17)
    flags=cs.portable.configure_compiler()
    bm,net,head=ct_inputs()
    def guard():
        if time.monotonic()-guard.last>6:
            g=device(A6,[os.getpid()])
            if ct_preempted(g):
                print('CT yielding GPU 1',g,flush=True)
                raise SystemExit(os.EX_TEMPFAIL)
            exclusive(g)
            guard.last=time.monotonic()
    guard.last=0
    start=time.monotonic()
    with bm.threadpool_limits(1),bm.ThreadPoolExecutor(max_workers=1) as cpu:
        rows,baseline,ctx,report=bm._cohort(guard)
        old=load(OLD_CT)['model_rows'][H6]
        with bm.np.load(PARENT/old['archive'],allow_pickle=False) as z:
            h=z['fixed16'].copy()
        assert baseline.shape==h.shape==(1564,768)
        report.update(status='running',registered_arms=[bm.CRM,H6,NAME],model_rows={},paired_delta={},
                      volumes=len(rows),endpoint_sha256=SHA,device_uuid=A6,inductor=flags,
                      memory_present=False,h6_archive_sha256=old['archive_sha256'])
        def progress(name,n):
            report['progress']=dict(arm=name,volumes=n)
            save(CT,report)
        progress(NAME,0)
        tasks={key:cpu.submit(bm._score,X/f'ctrate_{key}.npz',features,ctx)
               for key,features in [(bm.CRM,baseline),(H6,h)]}
        new=scan_ct(bm,net.cuda(),head.cuda(),rows,guard,report,progress)
        tasks[NAME]=cpu.submit(bm._score,X/f'ctrate_{NAME}.npz',new,ctx)
        draws={}
        for key,task in tasks.items():
            row,draws[key]=task.result()
            assert all(k in row['points'] for k in ('ZS16','ZS18','LP16','LP18','ct_to_report_R@10','report_to_ct_R@10'))
            report['model_rows'][key]=row
        for key in (bm.CRM,H6):
            r=report['model_rows']
            report['paired_delta'][NAME+'_minus_'+key]={
                m:bm.ct.ci(draws[NAME][m]-draws[key][m],v-r[key]['points'][m])
                for m,v in r[NAME]['points'].items()}
        report.update(status='complete',wall_s=time.monotonic()-start)
        save(CT,report)

def pairs(stage,row):
    cs.check_stage(options(X,A6),K,stage,{OFF:row},SPECS)
    ref=load(CLEAN/f'{K}_{H6}_150ep.json') if stage=='done' else load(CLEAN/f'{K}_{stage}.json')['arms'][H6]
    cs.portable.check_pair([ref,row],stage)
    return {k:ref[k] for k in ('steps','train_worker_seeds','val_worker_seeds','decoder_sha256','stream_sha256','val_stream_sha256')}

def score():
    ne=ns.configure_paths(options(X,A6))
    prep,cases=ne._fold(X,K)
    pilot=ne._pilot(X)
    meta=load(X/f'validation_{K}_{OFF}.json')
    primary=ne._score_official(K,Path(meta['folder']),prep,cases,pilot)
    ref=load(PREVIOUS)
    assert ref['case_ids']==cases and len(cases)==98
    for view,rows in [(ne.PRIMARY,primary),(ne.SECONDARY,meta[ne.SECONDARY]['cases'])]:
        group=ref['views'][view]
        group['arms'][OFF]=dict(**ne._summarize(rows),cases=rows)
        group['paired_vs_S0'][OFF]=ne._paired(group['arms'][S]['cases'],rows)
        group['paired_vs_NoMem']={H6:ne._paired(rows,group['arms'][H6]['cases'])}
    ref.update(prior_sha256=sha(PREVIOUS),additional_arm=OFF,additional_validation=meta['folder'])
    ref['clean_weights'][OFF]=H6_SHA
    ref['sources'][OFF]={ne.PRIMARY:str(Path(meta['folder'])/'summary.json'),ne.SECONDARY:str(X/f'validation_{K}_{OFF}.json')}
    save(RESULT,ref)

def main():
    lock=locked()
    doc=provenance()
    jobs={}
    def record(status,**kw):
        doc.update(status=status,updated=time.time(),**kw)
        save(X/'queue2.json',doc)
    try:
        a=options(X,A6,17,.72)
        env=prepare(a,K)
        os.environ.update(env)
        assert sha(SPECS[OFF]['path'])==H6_SHA
        # Keep import-time CPU state, test weights and CT metadata outside the resident watcher.
        subprocess.run([sys.executable,'-B',__file__,'cpu'],env=env,check=True)
        record('checked',uuid=A6,ct_sha256=SHA,readout_sha256=H6_SHA,
               order=[CT.name,RESULT.name],required=[PREVIOUS.name,'campaign_clean.json'])
        if '--test' in sys.argv:
            return
        while True:
            campaign=load(CLEAN/'campaign_clean.json')
            bench=load(PREVIOUS)
            ok=campaign.get('status')=='complete' and bench.get('status')=='complete'
            record('waiting_predecessor',previous_status=campaign.get('status'),benchmark=bench.get('status'),
                   previous_pid=campaign.get('pid'),gpu=device(A6))
            if ok:
                assert bench['n_cases']==98 and bench['seed']==17 and H6 in bench['views'][bench['primary']]['arms']
                break
            time.sleep(5)
        global_lock=(D/'locks/global_gpu1.lock').open('r')
        fcntl.flock(global_lock,fcntl.LOCK_EX)
        while True:
            phase='seg' if load(CT).get('status')=='complete' else 'ct'
            if phase=='seg':
                assert load(CT)['endpoint_sha256']==SHA
            while True:
                g=device(A6)
                if idle(g):
                    break
                record('waiting_exclusive',phase=phase,gpu=g)
                time.sleep(5)
            if phase=='seg':
                assert not (X/f'{K}_{OFF}_150ep.json').exists()
            p=child(__file__,[phase],env,A6,X/'logs'/f'{phase}.log')
            jobs[phase]=p
            record('running',phase=phase,child=p.pid,admission=g,gpu=g)
            barriers=['step1','step20','epoch15']
            next_check=0
            yielded=False
            while p.poll() is None:
                if time.time()>=next_check:
                    g=device(A6,[p.pid])
                    if phase=='ct' and ct_preempted(g):
                        p.terminate()
                        yielded=p.wait(timeout=30)==-signal.SIGTERM
                        break
                    exclusive(g)
                    record('running',gpu=g)
                    next_check=time.time()+7
                if phase=='seg' and barriers:
                    r=load(X/f'{K}_{OFF}_150ep.json')
                    if r.get('status')=='waiting_'+barriers[0]:
                        stage=barriers.pop(0)
                        ref=pairs(stage,r)
                        g=device(A6,[p.pid])
                        exclusive(g)
                        assert g['ours']==[p.pid]
                        save(X/f'{K}_{stage}.json',dict(dataset=K,stage=stage,arms={OFF:r},reference=ref,gpu=g))
                        (X/f'{K}_{stage}.release').touch(exist_ok=False)
                time.sleep(.5 if phase=='seg' and barriers else 2)
            if phase=='ct' and (yielded or p.returncode==os.EX_TEMPFAIL):
                record('waiting_exclusive',last_ct_yield=time.time(),gpu=device(A6))
                continue
            if p.returncode:
                raise RuntimeError(f'{phase} exited {p.returncode}')
            if phase=='ct':
                assert load(CT)['status']=='complete'
            else:
                r=load(X/f'{K}_{OFF}_150ep.json')
                assert not barriers and r['status']=='done'
                pairs('done',r)
                score()
                break
        record('complete',phase='done')
    except BaseException:
        record('stopped',error=traceback.format_exc())
        raise
    finally:
        cs.portable.stop_jobs(jobs)

if __name__=='__main__':
    action=sys.argv[1] if len(sys.argv)>1 else ''
    if action=='cpu':
        assert not os.environ.get('CUDA_VISIBLE_DEVICES')
        bm,net,head=ct_inputs()
        assert len(load(bm.ct.ROOT/'ctrate_manifest.json')['rows'])==1564
        import torch
        with torch.no_grad():
            assert head(net(torch.zeros(1,1,32,32,32))).shape==(1,768)
        save(X/'ct_cpu_checks.json',dict(status='passed',sha256=SHA,volumes=1564,memory_parameters=0,
              reference=sha(OLD_CT),gallery=bm.GALLERY))
    elif action=='ct':
        ct_stage()
    elif action=='seg':
        observe_worker(options(X,A6,17,.72),K,OFF)
    else:
        main()
