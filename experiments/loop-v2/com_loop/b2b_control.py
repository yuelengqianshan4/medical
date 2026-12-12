"""R2 B2b. Re-run the optional full capacity control on the locked B1 stream. Append its scores to the already-complete three-arm comparison."""
from guard import *
from fold import load_fold,model_path,testset,measure
import aligncom,benchmark,viewcache,gc
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits

def previous_draws(row,c):
    """Reconstruct the exact paired draws from fixed predictions; no probe refit."""
    ct=benchmark.ct
    p=OUT/row['archive']
    assert sha(p)==row['archive_sha256']
    draws={}
    with np.load(p,allow_pickle=False) as fp:
        assert np.array_equal(fp['indices'],c['idx']) and np.array_equal(fp['outer'],c['outer'])
        for name,kind in [('short','ZS'),('oof','LP')]:
            boot=ct.weighted_metric_draws(c['y'],fp[name],c['weights'],c['classes'])
            for size in ('16','18'):draws[kind+size]=boot[size][:,0]
            for i,label in enumerate(c['classes']):draws[kind+'/'+label]=boot['per_abnormality'][:,i,0]
        for name,w in [('ct_to_report',c['weights']),('report_to_ct',c['report_weights'])]:
            draws[name+'_R@10']=(w@(fp[name]<=10).astype(float))/w.sum(axis=1)
    assert set(draws)==set(row['points'])
    for k,x in draws.items():
        np.testing.assert_allclose(ct.ci(x,row['points'][k])['ci95'],row['ci95'][k]['ci95'],atol=1e-9,rtol=0.)
    return draws

def run():
    seed=17
    source=OUT/'stage_b_train_telemetry.json'
    docs=['CTRATE_COM_LOOP_BENCHMARK.json','NODULE_COM_LOOP_BENCHMARK.json']
    ct,nm=[json.loads((OUT/p).read_text()) for p in docs]
    assert ct['status']==nm['status']=='complete' and len(ct['model_rows'])==len(nm['models'])==4
    doc=json.loads(source.read_text())
    assert doc.get('primary_b3_complete') and doc['completed']==['H_6x2','F_6x2','H_4x3']
    assert doc['status']=='complete'
    for p in docs+[source.name,'campaign_B3.json']:
        backup=OUT/(Path(p).stem+'_primary.json')
        if not backup.exists():shutil.copy2(OUT/p,backup)
        assert sha(OUT/p)==sha(backup)
    prot=json.loads((OUT/'stage_b_protocol.json').read_text())
    fold=json.loads((OUT/'stage_a_folding_audit.json').read_text())
    kind=fold['selected_6x2']
    assert prot['arm_to_kind']['G16']==kind
    assert sha(model_path(kind))==fold['candidates'][kind]['checkpoint_sha256']
    by,held,cal=split()
    assert held==fold['holdout']
    base=official()
    head=Head().cuda()
    teacher=copy.deepcopy(base).cuda()
    cts,gold=testset(by,held,192,teacher,head,check)
    del teacher
    def health(net):
        return float((measure(net,head,cts,check)*gold).sum(1).mean())
    def factory(arm):
        assert arm=='G16'
        net=g16_init(base,load_fold(base,kind))
        assert net.audit()['encoder']==prot['arms']['G16']['encoder']
        return net.cuda()
    def student():
        net=Loop(base,kind,g16=True)
        net.load_state_dict(torch.load(OUT/'G16.pt',map_location='cpu',weights_only=True),strict=True)
        return net.eval().cuda()
    def emit():write(source.name,doc)
    stream=viewcache.ViewStream(OUT)
    assert stream.sha256==prot['target_sha']=='a723a558814e2fb7e176c5a9dccda79d6b0e80e7767b67afe944645b66d84a34'
    stream.bank=F.normalize(stream.bank.detach(),dim=-1)
    doc.update(current_arm='G16',current_step=0,status='running',deferred=[],g16_restart='complete restart from locked step 0',g16_remaining_at_start_s=remaining())
    emit()
    # Keep a restart point if the shared card slows down near the common cutoff.
    original_optimizer=aligncom._optimizer
    def tracked_optimizer(net):
        ad,core,opt=original_optimizer(net)
        def retain(o,args,kwargs):
            step=doc['current_step']
            if step in (100,200,300,400,450,475):
                state=aligncom._fork(net,opt,stream.bank.device)
                state.update(next_step=step+1,cache_sha=stream.sha256,arm='G16')
                aligncom._save(state,OUT/'G16_recovery.pt')
                doc['g16_recovery_step']=step
        opt.register_step_post_hook(retain)
        return ad,core,opt
    aligncom._optimizer=tracked_optimizer
    try:
        aligncom._run_arm('G16',OUT,factory,head,health,check,stream,doc,emit,{})
        assert doc['arms']['G16']['endpoint_sha256']==sha(OUT/'G16.pt')
        doc['completed'].append('G16')
        doc.update(status='complete',active_arms_seconds=sum(x['duration_s'] for x in doc['arms'].values()))
        emit()
    except BaseException as e:
        doc.update(status='stopped',error=str(e))
        if 'G16' in doc['arms']:doc['arms']['G16']['status']='stopped'
        emit()
        raise
    aligncom._optimizer=original_optimizer
    del stream,cts,gold
    gc.collect()
    torch.cuda.empty_cache()
    torch.backends.cuda.matmul.allow_tf32=False
    def progress(stage,value):
        check()
        print('G16',stage,value,remaining(),flush=True)
        write('g16_evaluation.json',dict(stage=stage,value=value,remaining=remaining()))
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION,SDPBackend.MATH,SDPBackend.CUDNN_ATTENTION]),threadpool_limits(1),ThreadPoolExecutor(1) as pool:
        rows,baseline,c,pr=benchmark._cohort(check)
        assert pr['nested_cv']==ct['nested_cv'] and pr['official_sha256']==ct['official_sha256']
        def restore():return {k:previous_draws(r,c) for k,r in ct['model_rows'].items()}
        prev=pool.submit(restore)
        features=benchmark._scan('G16',student(),head,rows,check,lambda _,i:progress('CT',i))
        restored=prev.result()
        future=pool.submit(benchmark._score,OUT/'ctrate_G16.npz',features,c)
        def tick():
            check()
            if 'G16' not in ct['model_rows'] and future.done():
                row,draws=future.result()
                for name,old in ct['model_rows'].items():
                    ct['paired_delta']['G16_minus_'+name]={k:benchmark.ct.ci(draws[k]-restored[name][k],v-old['points'][k]) for k,v in row['points'].items()}
                ct['model_rows']['G16']=row
                ct['registered_arms'].append('G16')
                ct.update(g16_other_compute_pids=sorted({p for item in samples for p in item['other_compute_pids']}),wall_s_scope='three-arm primary CT')
                write(docs[0],ct)
        res=benchmark._train_b2('G16',student,benchmark._b2_data(),tick,lambda name,i,tr,h:progress('Nodule',i))
        res['delta_AUROC_vs_rerun_S0']=res['test']['auroc']-nm['models']['Official_S0']['test']['auroc']
        nm['models']['G16']=res
        nm['registered_arms'].append('G16')
        nm.update(g16_other_compute_pids=sorted({p for item in samples for p in item['other_compute_pids']}))
        write(docs[1],nm)
        while not future.done():
            check()
            time.sleep(.25)
        tick()
        progress('complete',500)
if __name__=='__main__':launch('B2b',run)
