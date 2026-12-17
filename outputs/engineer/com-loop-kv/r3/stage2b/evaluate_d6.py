"""Frozen Step 500 only. Paired, gallery-fixed clinical evaluation. Outputs isolated under KV/r3."""
from base2b import *
if __name__=='__main__' and sys.argv[1:]!=['--cpu-only']:check_child()
from d6 import *
import benchmark as bm
import hashlib,traceback,copy
from torch.nn.attention import SDPBackend,sdpa_kernel
from concurrent.futures import ThreadPoolExecutor
import json
CRM,H6=shared.CRM,shared.H6
S0='Official_S0'
SEEDS=[17,29,43]
REF_CT=C/'CTRATE_COM_LOOP_CLEAN_BENCHMARK.json'
REF_D1=HERE/'STAGE_D1_CLEAN_NODULE_BENCHMARK.json'
NODULE=D/'datasets/nodulemnist3d.npz'
PROGRESS=DEST/'stage2b_evaluation.json'
CTOUT=DEST/'stage2b_ctrate.json'
NOUT=DEST/'stage2b_nodule.json'
KEYS=['ZS18','ZS16','ZS/Lung nodule','LP18','ct_to_report_R@10','report_to_ct_R@10']
PROFILE=DEST/'stage2b_hardware.json'
def checked():
    assert sha(REF_CT)=='c040ecb6d6ef5612e8242af516e1535f85c5345d17d0fab3c32629b4c2f97755'
    assert sha(REF_D1)=='5ffbac98d335823facfdf5b080405a320d5888d2a0c0509c600bf825f652744d'
    ct0,n0=load(REF_CT),load(REF_D1)
    assert ct0['status']==n0['status']=='complete'
    assert n0['manifest_sha256']==sha(C/'clean_weights.json')
    assert n0['official_sha256']==sha(WEIGHTS)==shared.SHA[CRM]
    assert n0['checkpoints'][H6]['sha256']==sha(C/(H6+'.pt'))==shared.SHA[H6]
    assert sha(bm.__file__)=='6f9028e6e38a1cd5e0db0ec1c9d9a77cd5bf3c3f31a809193682b4e6e5d36e14'
    assert ct0['evaluator_sha256']==sha(bm.ct.__file__)
    assert bm.ct.ROOT==D/'stage3-reaudit'
    assert n0['protocol_sha256']==sha(native.__file__) and n0['seeds']==SEEDS
    assert n0['dataset_sha256']==sha(NODULE)==bm.NODULE
    assert n0['encoder_start_step']==61 and n0['steps']==300 and n0['batch']==32
    bm._verify(bm.ct.ROOT/'ctrate_manifest.json',bm.MANIFEST)
    bm._verify(bm.ct.FEATURES/'Official_CRM.npz',bm.ARCHIVE)
    for k in [CRM,H6]:
        row=ct0['model_rows'][k]
        assert sha(C/row['archive'])==row['archive_sha256']
        with np.load(C/row['archive'],allow_pickle=False) as a:
            assert a['fixed16'].shape==(1564,768) and np.isfinite(a['fixed16']).all()
            assert a['short'].shape==a['oof'].shape==(1564,18)
            assert a['ct_to_report'].shape==(1564,) and a['report_to_ct'].shape==(1505,)
    nd=native.load_nodules(NODULE)
    y=nd['test'][1].numpy()
    assert np.array_equal(y,n0['test_labels']) and len(y)==310
    for seed in SEEDS:
        k=str(seed)
        row=n0['per_seed'][k]
        assert native.b2_plan(len(nd['train'][0]),seed)[-1]==row['stream_sha256']
        for tag in [S0,H6]:
            z=row['models'][tag]
            v=native.b2_metrics(y,np.array(z['test_logits']))
            assert max(abs(v[key]-z['test'][key]) for key in v)<1e-10
    return ct0,n0

def anchor_draws(ct0,k,ctx):
    # Use original OOF predictions and retrieval ranks from the locked campaigns.
    # Identical cluster weights, fixed group assignments, identical report gallery.
    ct=bm.ct
    row=ct0['model_rows'][k]
    p=row['points']
    draws={}
    with np.load(C/row['archive'],allow_pickle=False) as f:
        assert np.array_equal(f['indices'],ctx['idx']) and np.array_equal(f['outer'],ctx['outer'])
        for kind,col in [('ZS','short'),('LP','oof')]:
            pred=f[col]
            met=ct.metrics(ctx['y'],pred,ctx['classes'])
            boot=ct.weighted_metric_draws(ctx['y'],pred,ctx['weights'],ctx['classes'])
            for size in ('16','18'):
                key=kind+size
                assert abs(met[size]['macro_auroc']-p[key])<1e-10
                draws[key]=boot[size][:,0]
            for i,label in enumerate(ctx['classes']):
                key=kind+'/'+label
                assert abs(met['per_abnormality'][label]['auroc']-p[key])<1e-10
                draws[key]=boot['per_abnormality'][:,i,0]
        for key,w in [('ct_to_report',ctx['weights']),('report_to_ct',ctx['report_weights'])]:
            hit=(f[key]<=10).astype(float)
            m=key+'_R@10'
            assert abs(hit.mean()-p[m])<1e-10
            draws[m]=(w@hit)/w.sum(axis=1)
    assert set(draws)==set(p)
    for name,vec in draws.items():
        assert len(vec)==1000
        got=ct.ci(vec,p[name])
        np.testing.assert_allclose(got['ci95'],row['ci95'][name]['ci95'],rtol=0.,atol=1.e-10)
    return draws

def pairing_cpu(ct0):
    ct=bm.ct
    m=ct.read(ct.ROOT/'ctrate_manifest.json')
    rows=m['rows']
    vid={r['volume']:i for i,r in enumerate(rows)}
    idx=np.array([vid[v] for v in m['chest_filtered']['ct_to_report']])
    labels=np.asarray([rows[i]['labels'] for i in idx])
    groups=np.asarray([rows[i]['patient_id'] for i in idx])
    plan=ct.retrieval_plan(rows,idx)
    assert plan[4]==ct0['gallery'] and len(np.unique(groups))==1304
    return dict(classes=m['classes'],idx=idx,y=labels,outer=ct.stratified_folds(labels,groups,5,17),
        weights=ct.cluster_weights(groups),report_weights=ct.report_patient_weights(groups,plan[3]))

def cpu():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(2)
    with bm.threadpool_limits(1):
        ct0,n0=checked()
        context=pairing_cpu(ct0)
        draws={k:anchor_draws(ct0,k,context) for k in (CRM,H6)}
        for key in draws[H6]:
            z=ct0['paired_delta'][H6+'_minus_'+CRM][key]
            np.testing.assert_allclose(bm.ct.ci(draws[H6][key]-draws[CRM][key],z['point'])['ci95'],z['ci95'],atol=1e-10,rtol=0.)
        assert not torch.cuda.is_initialized()
    print('CPU metrics and 1000-draw paired baseline intervals verified',len(draws[H6]),'CT endpoints and 3x2 Nodule streams',flush=True)
    write(HERE/'evaluation_ready.json',dict(timing_not_claimed=True,sha256=sha(__file__),references=[sha(REF_CT),sha(REF_D1)],status='passed',gpu_bytes=0,device_uuid=None,other_compute_pids=None))

def check():
    assert os.getppid()==int(os.environ['KV_SUPERVISOR'])

def scan(net,head,rows,runid,progress):
    # Preserve official B4 boundaries and cohort ordering even on a resumed extraction.
    blocks=[]
    for i in range(0,1564,100):
        check()
        chunk=rows[i:i+100]
        path=HERE/('ct_'+runid+'_'+str(i)+'.npz')
        if path.exists():
            with np.load(path,allow_pickle=False) as a:obs=a['fixed16']
        else:
            with torch.no_grad():
                obs=bm.ct.image_features(CRM,chunk,bm.DEVICE,batch=4,model_pair=(lambda x:{16:net(x)},lambda z:(head(z),None)))[16]
            bm.ct.save_archive(path,dict(fixed16=obs))
        assert obs.shape==(len(chunk),768) and np.isfinite(obs).all()
        blocks.append(obs)
        progress('ct_extract',i+len(chunk))
    return np.concatenate(blocks)

def score_ct(new,ctx,report,ct0,refs,fp,t0):
    row,draws=bm._score(DEST/('ctrate_'+TAG+'.npz'),new,ctx)
    models={key:ct0['model_rows'][key] for key in (CRM,H6)}
    models[TAG]=row
    pd={}
    for key in (CRM,H6):
        control=refs[key].result()
        pd[TAG+'_minus_'+key]={name:bm.ct.ci(draws[name]-control[name],point-models[key]['points'][name]) for name,point in row['points'].items()}
    report.update(status='complete',registered_arms=list(models),model_rows=models,paired_delta=pd,
                  device_uuid=UUID,timing_not_claimed=True,other_compute_pids=occupants(),volumes=1564,endpoint_sha256=fp,wall_s=time.monotonic()-t0,
                  reference_json_sha256=sha(REF_CT),reference_mode='Verified locked OOF, short-prompt outputs and retrieval ranks. Same ordered rows, folds and patient draws. Reproduced both reference point estimates and bootstrap intervals.',
                  evaluation_source=sha(__file__),memory_present=True)
    write(CTOUT,report)
    print('CT COMPLETE', {k:row['points'][k] for k in KEYS},flush=True)
    return report

def nodule(base,n0,fp,runid,progress,ctjob):
    device=torch.device('cuda',0)
    nd=native.load_nodules(NODULE)
    raw,labels=(v.to(device) for v in nd['train'])
    held={s:([native.prepare_nodule(x,device) for x in nd[s][0].split(32)],nd[s][1].numpy()) for s in ('val','test')}
    y=held['test'][1]
    rates=[float(getattr(b.drop_path1,'drop_prob',0.)) for b in base.eva.blocks]
    np.testing.assert_allclose(rates,n0['drop_path'],rtol=1e-6)
    assert np.array_equal(y,n0['test_labels'])
    rep=dict(status='running',reference_sha256=sha(REF_D1),dataset_sha256=sha(NODULE),endpoint_sha256=fp,
        reference_device=n0['device_uuid'],reference_gpu=n0['gpu'],reference_mode='Archived clean Official_S0 and H_6x2_clean seed-matched logits on the identical 310 test rows, different GPU architecture. No adjustment.',
        protocol_sha256=sha(native.__file__),evaluation_source=sha(__file__),device_uuid=UUID,timing_not_claimed=True,other_compute_pids=occupants(),gpu=torch.cuda.get_device_name(device),
        arms=[S0,H6,TAG],per_seed={},test_labels=n0['test_labels'],drop_path=rates,seeds=SEEDS,batch=32,steps=300,encoder_start_step=61,
        selection='First strictly maximal validation AUROC at steps 60,120,180,240,300, no tuning on test.',
        interval='10000 paired draws conditional on fixed seeds. Fixed examples resampled identically across arms and seeds. Units pp.',
        optimizer='Unmodified train_b2_single, all encoder parameters including mu in encoder group, WD .01. Stage-B optimizer only applies to alignment.')
    for seed in SEEDS:
        if ctjob is not None and ctjob.done():ctjob.result()
        check()
        k=str(seed)
        old=n0['per_seed'][k]
        ids,aug,maps,stream=native.b2_plan(len(raw),seed)
        assert stream==old['stream_sha256']==hashlib.sha256(ids.numpy().tobytes()+aug.numpy().tobytes()).hexdigest()
        def factory():
            assert torch.equal(torch.get_rng_state(),torch.Generator().manual_seed(seed).get_state())
            assert torch.equal(torch.cuda.get_rng_state(device),torch.Generator(device=device).manual_seed(seed).get_state())
            return D6(base,ENDPOINT)
        path=HERE/('nodule_'+runid+'_'+k+'.json')
        if path.exists():
            shard=load(path)
            assert shard['stream']==stream and shard['endpoint']==fp and shard['seed']==seed
            r=shard['result']
        else:
            progress('nodule',seed)
            assert sha(ENDPOINT)==fp
            torch.cuda.reset_peak_memory_stats()
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                r=native.train_b2_single(TAG,factory,raw,labels,ids.to(device),aug.to(device),maps.to(device),held,seed,device)
            r.update(peak_mib=torch.cuda.max_memory_allocated()/2**20)
            write(path,dict(seed=seed,stream=stream,endpoint=fp,result=r,device_uuid=UUID,timing_not_claimed=True,other_compute_pids=occupants()))
        assert r['parameters']==96670152 and len(r['test_logits'])==310
        assert [a['step'] for a in r['val_trace']]==list(range(60,301,60))
        assert r['best_step']==max(r['val_trace'],key=lambda a:a['metrics']['auroc'])['step']
        assert r['train_trace'][-1]['step']==300 and all(z['enc_grad']>0 for z in r['train_trace'] if z['step']>60)
        row={s:old['models'][s] for s in [S0,H6]}
        row[TAG]=r
        rep['per_seed'][k]=dict(stream_sha256=stream,models=row)
        rep['other_compute_pids']=occupants()
        write(NOUT,rep)
        print('NODULE',seed,r['best_step'],r['test'],flush=True)
    summary={}
    def logits(arm):
        return [np.array(rep['per_seed'][str(s)]['models'][arm]['test_logits']) for s in SEEDS]
    for arm in rep['arms']:
        records=[rep['per_seed'][str(s)]['models'][arm] for s in SEEDS]
        tab=dict(parameters=records[0]['parameters'])
        for key in ['auroc','auprc','acc','balanced_acc']:
            vals=[100.*a['test'][key] for a in records]
            tab[key]=dict(mean_pct=float(np.mean(vals)),std_pct=float(np.std(vals,ddof=1)),per_seed_pct=vals)
            if arm!=TAG:
                assert abs(tab[key]['mean_pct']-n0['summary_3seed'][arm][key]['mean_pct'])<1e-10
        summary[arm]=tab
    paired={TAG+'_minus_'+k:native.paired_multiseed_ci(y,logits(k),logits(TAG),draws=10000) for k in [S0,H6]}
    rep.update(status='complete',summary_3seed=summary,paired_contrasts_3seed=paired)
    write(NOUT,rep)
    return rep

def summarize(ct,nd):
    verdict={}
    for ctkey,nkey in [(H6,H6),(CRM,S0)]:
        c=ct['paired_delta'][TAG+'_minus_'+ctkey]
        n=nd['paired_contrasts_3seed'][TAG+'_minus_'+nkey]
        primary={k:c[k]['point']*100. for k in KEYS}
        primary['Nodule_AUROC']=n['auroc']['mean_delta_pp']
        auxiliary={'LP16':100.*c['LP16']['point'],**{'Nodule_'+k:v['mean_delta_pp'] for k,v in n.items() if k!='auroc'}}
        verdict[ctkey]=dict(ct_reference=ctkey,nodule_reference=nkey,primary_delta_pp=primary,secondary_delta_pp=auxiliary,
            point_non_decrease=all(v>=0. for v in primary.values()),decreases=[k for k,v in primary.items() if v<0.],
            nodule_per_seed_auroc_non_decrease=all(v>=0 for v in n['auroc']['per_seed_delta_pp']),
            nodule_all_metrics_non_decrease=all(v['mean_delta_pp']>=0 for v in n.values()),
            all_primary_lower_bounds_nonnegative=all(c[k]['ci95'][0]>=0 for k in KEYS) and n['auroc']['ci95_pp'][0]>=0)
    return verdict

def main():
    start=time.monotonic()
    flags=setup()
    tr=load(TRAIN)
    assert tr['status']=='complete' and tr['endpoint_step']==500 and tr['initial_sha256']==INIT_SHA
    assert tr['cache']['cache_sha256']==B1_SHA and tr['source']==signature() and tr['protocol']==protocol()
    assert tr['adapter_updates']==500 and tr['core_updates']==400 and len(tr['monitor'])==21
    fp=sha(ENDPOINT)
    assert tr['endpoint_sha256']==fp
    runid=hashlib.sha256((fp+sha(__file__)+sha(HERE/'d6.py')).encode()).hexdigest()
    status=dict(status='running',device_uuid=UUID,timing_not_claimed=True,other_compute_pids=occupants(),pid=os.getpid(),runid=runid)
    def progress(stage,where):
        check()
        status.update(current=stage,progress=where,other_compute_pids=occupants(),wall_s=time.monotonic()-start)
        write(PROGRESS,status)
        print('EVAL',stage,where,round(status['wall_s'],2),flush=True)
    try:
        progress('reference_checks',0)
        ct0,n0=checked()
        base,head=native.build_primus_official(WEIGHTS)
        with bm.threadpool_limits(1),ThreadPoolExecutor(max_workers=2) as cpu:
            job=None
            ctrep=load(CTOUT) if CTOUT.exists() else None
            if ctrep is None:
                t0=time.monotonic()
                progress('ct_gallery',0)
                rows,baseline,ctx,report=bm._cohort(check)
                assert len(rows)==len(baseline)==1564
                for key in ['manifest_sha256','official_sha256','gallery','patients','classes','prompt_pairs','nested_cv','bootstrap','evaluator_sha256']:
                    assert report[key]==ct0[key],key
                refs={k:cpu.submit(anchor_draws,ct0,k,ctx) for k in [CRM,H6]}
                net=D6(base,ENDPOINT).eval().requires_grad_(False).cuda()
                assert net.mu.detach().tolist()==tr['monitor'][-1]['mu']
                new=scan(net,head.cuda(),rows,runid,progress)
                del net
                head.cpu()
                gc.collect()
                torch.cuda.empty_cache()
                job=cpu.submit(score_ct,new,ctx,report,ct0,refs,fp,t0)
            else:
                assert ctrep['endpoint_sha256']==fp and ctrep['status']=='complete'
            prof=dict(timing_not_claimed=True,status='not_measured',reason='Shared GPU 1, accuracy only. Independent Pilot-2 profile is the only hardware evidence.',pilot2_sha256=sha(PILOT2))
            write(PROFILE,prof)
            gc.collect()
            torch.cuda.empty_cache()
            if job is not None and job.done():ctrep=job.result()
            nd=nodule(base,n0,fp,runid,progress,job)
            if job is not None:ctrep=job.result()
        progress('audit',500)
        assert ctrep['status']==nd['status']=='complete' and sha(ENDPOINT)==fp
        decision=summarize(ctrep,nd)
        run=load(HISTORY)
        assert run['status']=='running' and run['child']==os.getpid() and run['timing_not_claimed'] and run['shared_admission']
        progress('finished',500)
        result=dict(task=TASK,status='complete',device_uuid=UUID,timing_not_claimed=True,other_compute_pids=occupants(),pid=os.getpid(),inductor=flags,training=tr,
            ctrate=ctrep,nodule=nd,hardware=prof,comparison=decision,run_id=runid,endpoint_sha256=fp,source=sha(__file__),
            provenance=dict(admission=run['admission'],admission_rule=run['admission_rule'],shared_gpu=True,guard=HISTORY.name,guard_pid=run['pid'],pids=run['phases'],lock=str(LOCK),stageb_seconds=tr['wall_s'],evaluation_s=time.monotonic()-start,
                references=[sha(REF_CT),sha(REF_D1)],cpu=load(DEST/'stage2b_cpu.json'),evaluation_cpu=load(HERE/'evaluation_ready.json')),
            interpretation='No speed claims from this shared session. All named CT endpoints plus three-seed mean Nodule AUROC evaluated without rounding. Secondary endpoints and per-seed changes separate. Negative point estimates are declines. Confidence intervals crossing zero do not establish noninferiority. No additional endpoint selection or tuning.')
        write(BENCH,result)
        status.update(status='complete',benchmark_sha256=sha(BENCH))
        write(PROGRESS,status)
        print('BENCHMARK COMPLETE',decision,flush=True)
    except BaseException:
        status.update(status='stopped',error=traceback.format_exc())
        write(PROGRESS,status)
        raise

if __name__=='__main__':
    if sys.argv[1:]==['--cpu-only']:cpu()
    else:main()

