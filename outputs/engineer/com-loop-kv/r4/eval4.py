"""R4-0 and R4-2. Reuse locked evaluators, keep the old campaigns read-only."""
from model4 import *
from concurrent.futures import ThreadPoolExecutor
import evaluate_d6 as prior
import time,gc,hashlib
bm=prior.bm
KEYS=prior.KEYS+['LP16']
S0=prior.S0

def contrasts(ref,new):
    return {k:100.*(new[k]-ref[k]) for k in KEYS}

def verdict(delta,points,nodule_gain):
    passed=all(v>=0 for v in delta.values()) and nodule_gain>=0
    req={'ct_to_report_R@10':(50.55,.80),'report_to_ct_R@10':(53.,.70),'ZS/Lung nodule':(66.90,.60)}
    return dict(nonnegative=passed,upgrade=passed and all(100*points[k]>p and delta[k]>=g for k,(p,g) in req.items()),
        delta_pp=delta,mean_nodule_delta_pp=nodule_gain,scope='Point gates only. No claim of population or segmentation equivalence.')

def context():
    ct0,n0=prior.checked()
    rows,baseline,ctx,meta=bm._cohort(check)
    assert len(rows)==len(baseline)==1564
    for k in ('manifest_sha256','official_sha256','gallery','patients','classes','prompt_pairs','nested_cv','bootstrap','evaluator_sha256'):
        assert ct0[k]==meta[k],k
    return ct0,n0,rows,ctx,meta

def scan(folder,net,head,rows,key):
    blocks=[]
    net.eval().requires_grad_(False).cuda()
    head.eval().requires_grad_(False).cuda()
    for i in range(0,1564,100):
        check()
        chunk=rows[i:i+100]
        path=folder/('ct_'+key+'_'+str(i)+'.npz')
        if path.exists():
            with np.load(path,allow_pickle=False) as f:z=f['fixed16']
        else:
            with torch.no_grad():
                z=bm.ct.image_features(CRM,chunk,bm.DEVICE,batch=4,model_pair=(lambda x:{16:net(x)},lambda t:(head(t),None)))[16]
            bm.ct.save_archive(path,dict(fixed16=z))
        assert z.shape==(len(chunk),768) and np.isfinite(z).all()
        blocks.append(z)
        write(folder/'ct_progress.json',dict(key=key,done=i+len(chunk),total=1564,status='partial'))
    head.cpu()
    net.cpu()
    return np.concatenate(blocks)

def score(folder,ct0,ctx,meta,tag,features,refs,key):
    name=folder/'ct.json'
    row,draws=bm._score(folder/('ctrate_'+tag+'.npz'),features,ctx)
    info=dict(status='complete',model=tag,key=key,reference_sha256=sha(prior.REF_CT),source=versions(),method=meta,
        volumes=1564,report_gallery=1505,model_row=row,comparisons={})
    for baseline in refs:
        ref=ct0['model_rows'][baseline]
        assert sha(C/ref['archive'])==ref['archive_sha256']
        old=prior.anchor_draws(ct0,baseline,ctx)
        diff=contrasts(ref['points'],row['points'])
        pair={k:bm.ct.ci(draws[k]-old[k],row['points'][k]-v) for k,v in ref['points'].items()}
        with np.load(C/ref['archive'],allow_pickle=False) as a,np.load(folder/row['archive'],allow_pickle=False) as b:
            assert np.array_equal(a['indices'],b['indices']) and np.array_equal(a['outer'],b['outer'])
            check0={k:dict(bit_equal=np.array_equal(a[k],b[k]),max_abs=float(np.abs(a[k].astype(float)-b[k]).max())) for k in ('fixed16','short','oof','ct_to_report','report_to_ct')}
            for k in ('ct_to_report','report_to_ct'):
                check0[k].update(won=int(((a[k]>10)&(b[k]<=10)).sum()),lost=int(((a[k]<=10)&(b[k]>10)).sum()))
        info['comparisons'][baseline]=dict(delta_pp=diff,paired_fraction_ci=pair,arrays=check0,
              writer_band=all(abs(diff[k])<=.02 for k in prior.KEYS),strict_nonnegative=min(diff.values())>=0,
              identical=all(x['bit_equal'] for x in check0.values()))
    write(name,info)
    write(folder/'ct_progress.json',dict(key=key,done=1564,total=1564,status='complete'))
    return info

def fingerprint(fp,kind):
    return hashlib.sha256((fp+kind+str(versions())+sha(prior.REF_CT)).encode()).hexdigest()

def weight_key(arm):
    ident=H6 if arm=='h6' else H4
    p=C/(ident+'.pt')
    assert arm in ('h6','h4') and sha(p)==shared.SHA[ident]
    return ident,p,pin.KIND if arm=='h6' else '4x3'

@torch.no_grad()
def frozen310(net):
    # This is NOT a fine-tuned Nodule classifier.
    device=torch.device('cuda:0')
    test=native.load_nodules(prior.NODULE)['test'][0]
    assert len(test)==310
    net.cuda().eval()
    chunks=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for x in test.split(32):
            check()
            ct=native.prepare_nodule(x,device)
            net.d0=False
            z=net(ct).mean(1).float()
            net.d0=True
            a=net(ct).mean(1).float()
            chunks.append(torch.stack([F.cosine_similarity(z,a), (z-a).abs().amax(1)],1).cpu())
    net.cpu()
    arr=torch.cat(chunks)
    assert torch.isfinite(arr).all()
    return dict(samples=310,frozen_feature_only=True,mean_cos=arr[:,0].mean().item(),max_abs=arr[:,1].max().item(),per_test=arr.tolist())

def same_logits(net,clf,held):
    net.d0=False
    m,x=native.eval_b2(net,clf,held)
    net.d0=True
    d,y=native.eval_b2(net,clf,held)
    assert len(x)==len(y)==310
    return dict(logits_equal=np.array_equal(x,y),max_abs=float(np.abs(x-y).max()),native=m,d0=d,
          native_logits=x.tolist(),d0_logits=y.tolist(),auroc_delta_pp=100.*(d['auroc']-m['auroc']))

def parity(arm='both'):
    ct0,n0,rows,ctx,meta=context()
    base,head=native.build_primus_official(WEIGHTS)
    results={}
    with bm.threadpool_limits(1),ThreadPoolExecutor(max_workers=1) as ex:
        jobs={}
        for a in (('h6','h4') if arm=='both' else (arm,)):
            ident,path,kind=weight_key(a)
            key=fingerprint(sha(path),ident)
            folder=R/('parity_'+a)
            folder.mkdir(exist_ok=True)
            net=build(base,path,kind)
            check()
            if (folder/'ct.json').exists():
                assert load(folder/'ct.json')['key']==key
            else:
                z=scan(folder,net,head,rows,key)
                jobs[a]=ex.submit(score,folder,ct0,ctx,meta,'D0_'+ident,z,[ident],key)
            status=folder/'nodule.json'
            item=dict(ref=ident,key=key,feature_control=frozen310(net),tested={},missing=[])
            del net
            for seed in SEEDS:
                p=folder/f'b2_{seed}.pt'
                if not p.exists():
                    item['missing'].append(seed)
                    continue
                snap0=torch.load(p,map_location='cpu',weights_only=True)
                assert snap0['key']==key and snap0['seed']==seed and snap0['origin_sha256']==sha(path)
                assert snap0['stream']==n0['per_seed'][str(seed)]['stream_sha256']
                net=Loop4(base,kind)
                net.load_state_dict(snap0['encoder'],strict=True)
                clf=torch.nn.Linear(864,1)
                clf.load_state_dict(snap0['head'],strict=True)
                x,y=native.load_nodules(prior.NODULE)['test']
                held=([native.prepare_nodule(v,'cuda:0') for v in x.split(32)],y.numpy())
                paired=same_logits(net.cuda(),clf.cuda(),held)
                old=n0['per_seed'][str(seed)]['models'][ident]['test_logits']
                paired.update(archive_reproduced=np.array_equal(old,paired['native_logits']),weight_sha256=sha(p))
                item['tested'][str(seed)]=paired
                del net,clf
            item['status']='missing_b2_snapshot' if item['missing'] else 'complete'
            write(status,item)
            results[a]=dict(nodule_status=item['status'],paired_logits_equal=not item['missing'] and all(x['logits_equal'] for x in item['tested'].values()),
                original_logits_reproduced=not item['missing'] and all(x['archive_reproduced'] for x in item['tested'].values()))
        for j in jobs.values():j.result()
    for a,res in results.items():
        ident=weight_key(a)[0]
        res.update(ct=load(R/('parity_'+a)/'ct.json')['comparisons'][ident])
    full=len(results)==2 and all(x['nodule_status']=='complete' for x in results.values())
    strict=full and all(x['ct']['identical'] and x['paired_logits_equal'] and x['original_logits_reproduced'] for x in results.values())
    write(R/('r4_0_'+arm+'.json'),dict(status='complete' if full else 'partial',strict_zero_error=strict,arms=results))
    return strict

def b2(folder,base,factory,tag,n0,seed,key,snapshot=False):
    device=torch.device('cuda:0')
    old=n0['per_seed'][str(seed)]
    shard=folder/f'b2_{key}_{seed}.json'
    if shard.exists():
        row=load(shard)
        assert row['key']==key and row['stream']==old['stream_sha256'] and row['seed']==seed
        return row['result']
    check()
    nd=native.load_nodules(prior.NODULE)
    raw,labels=(v.to(device) for v in nd['train'])
    held={s:([native.prepare_nodule(x,device) for x in nd[s][0].split(32)],nd[s][1].numpy()) for s in ('val','test')}
    assert np.array_equal(held['test'][1],n0['test_labels'])
    np.testing.assert_allclose([float(getattr(b.drop_path1,'drop_prob',0.)) for b in base.eva.blocks],n0['drop_path'],rtol=1e-6)
    ids,aug,maps,stream=native.b2_plan(len(raw),seed)
    assert stream==old['stream_sha256']
    original=native.eval_b2
    def capture(net,clf,batches):
        if batches is held['test']:
            lib.align._save(dict(key=key,seed=seed,stream=stream,origin_sha256=shared.SHA[tag],encoder=net.state_dict(),
                head=clf.state_dict()),folder/f'b2_{seed}.pt')
        return original(net,clf,batches)
    try:
        if snapshot:native.eval_b2=capture
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            row=native.train_b2_single(tag,factory,raw,labels,ids.to(device),aug.to(device),maps.to(device),held,seed,device)
    finally:native.eval_b2=original
    assert row['train_trace'][-1]['step']==300 and len(row['test_logits'])==310
    assert row['best_step']==max(row['val_trace'],key=lambda a:a['metrics']['auroc'])['step']
    write(shard,dict(result=row,stream=stream,seed=seed,key=key))
    return row

def replay(arm,seed):
    # A separate approved training task only. Never executed in R4-0.
    assert seed in SEEDS
    _,n0=prior.checked()
    ident,path,kind=weight_key(arm)
    folder=R/('parity_'+arm)
    folder.mkdir(exist_ok=True)
    key=fingerprint(sha(path),ident)
    base,_=native.build_primus_official(WEIGHTS)
    b2(folder,base,lambda:build(base,path,kind,d0=False),ident,n0,seed,key,True)
    return (folder/f'b2_{seed}.pt').is_file()

def evaluate(folder,endpoint,ranks,d0):
    ct0,n0,rows,ctx,meta=context()
    tag=folder.name
    key=fingerprint(sha(endpoint),tag)
    base,head=native.build_primus_official(WEIGHTS)
    def factory():return build(base,endpoint,ranks=ranks,d0=d0)
    seeds={}
    with bm.threadpool_limits(1),ThreadPoolExecutor(max_workers=1) as ex:
        check()
        if (folder/'ct.json').exists():
            ct=load(folder/'ct.json')
            assert ct['key']==key
            job=None
        else:
            features=scan(folder,factory(),head,rows,key)
            job=ex.submit(score,folder,ct0,ctx,meta,tag,features,[CRM,H6],key)
        gc.collect()
        torch.cuda.empty_cache()
        for seed in SEEDS:
            if job is not None and job.done():job.result()
            seeds[str(seed)]=b2(folder,base,factory,tag,n0,seed,key)
        if job is not None:ct=job.result()
    y=np.array(n0['test_labels'])
    obs=[np.array(seeds[str(s)]['test_logits']) for s in SEEDS]
    mean=float(np.mean([seeds[str(s)]['test']['auroc'] for s in SEEDS]))*100
    pair={}
    for arm in (S0,H6):
        ref=[np.array(n0['per_seed'][str(s)]['models'][arm]['test_logits']) for s in SEEDS]
        pair[arm]=native.paired_multiseed_ci(y,ref,obs,draws=10000)
    decision=verdict(ct['comparisons'][H6]['delta_pp'],ct['model_row']['points'],mean-n0['summary_3seed'][H6]['auroc']['mean_pct'])
    write(folder/'r4_2.json',dict(status='complete',training_sha=sha(folder/'train.json'),ct_sha=sha(folder/'ct.json'),endpoint_sha=sha(endpoint),
         device=UUID,three_seed_auroc_pct=mean,seeds=seeds,paired=pair,gate=decision,timing_not_claimed=True,
         note='Stage-B uses no reports. CT text and Nodule labels only enter their existing downstream protocols. Historical B2 reference used a different GPU.'))
    return decision['upgrade']

