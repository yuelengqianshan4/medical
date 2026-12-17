"""Local aggregation. Recompute major endpoints and rank optimization from raw, unrounded receipts."""
from pathlib import Path
import hashlib,math,statistics,json,sys,os,time
H=Path(__file__).resolve().parent
R=H.parent
L=R.parents[1]/'com-loop-clean'
sys.path.insert(0,str(R))
import wfsolve as wf
TASK='com-loop-kv-r4-gpu-engineer'
UUID='GPU-6ef3e516-41be-9607-5a42-2f987784592a'
H6='H_6x2_clean'
H4='H_4x3_clean'
CRM='Official_CRM'
FIELDS=['ZS18','ZS16','ZS/Lung nodule','LP18','LP16','ct_to_report_R@10','report_to_ct_R@10']
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    return json.loads(path.read_bytes(),parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))
def close(x,y,tol=1e-9):assert math.isfinite(x) and math.isfinite(y) and abs(x-y)<tol,(x,y)
def auc(y,p):
    assert len(p)==len(y)==310 and set(y)=={0,1} and all(map(math.isfinite,p))
    a=[t for v,t in zip(y,p) if v]
    b=[t for v,t in zip(y,p) if not v]
    return 100*sum((v>w)+.5*(v==w) for v in a for w in b)/(len(a)*len(b))
def phase(i):
    p=R/['r4_0_both.json','r4_1.json','focal_native/r4_2.json'][i]
    doc=read(p)
    assert doc['task']==TASK and doc['device_uuid']==UUID and doc['timing_not_claimed'] and doc['sealed_by_controller']
    guard=read(H/f'r4-{i}_guard.json')
    assert doc['status']==guard['status']=='complete' and guard['exit']==0
    assert guard['result']==digest(p) and guard['elapsed_s']<=[600,420,3000][i]
    g=[guard['admission']]+guard['samples']
    assert all(r['index']==1 and r['device_uuid']==UUID and r['temp_c']<92 and r['free_mib']>=40000 for r in g)
    assert sorted({pid for r in g for pid in r['other_compute_pids']})==doc['other_compute_pids']
    return doc,dict(result=str(p.relative_to(R)),sha256=digest(p),guard_sha256=digest(H/f'r4-{i}_guard.json'),
                 admission=guard['admission'],min_free_mib=min(r['free_mib'] for r in g),max_temp_c=max(r['temp_c'] for r in g),
                 other_compute_pids=doc['other_compute_pids'],samples=len(g),budget_wall_seconds=guard['elapsed_s'])
def check_ct(path,controls):
    older=L/'CTRATE_COM_LOOP_CLEAN_BENCHMARK.json'
    ref=read(older)
    c=read(path)
    assert c['status']=='complete' and c['reference_sha256']==digest(older)
    assert c['volumes']==1564 and c['report_gallery']==1505
    assert all(c['method'][k]==ref[k] for k in ('manifest_sha256','official_sha256','gallery','patients','classes','prompt_pairs','nested_cv','bootstrap','evaluator_sha256'))
    new=c['model_row']['points']
    out=dict(points_pct={k:100*new[k] for k in FIELDS},paired={},archive_sha256=c['model_row']['archive_sha256'],
        raw=str(path.relative_to(R)),sha256=digest(path))
    for k in controls:
        comp=c['comparisons'][k]
        old=ref['model_rows'][k]['points']
        report={}
        for metric in FIELDS:
            d=(new[metric]-old[metric])*100
            ci=comp['paired_fraction_ci'][metric]
            close(d,comp['delta_pp'][metric])
            close(d,100*ci['point'])
            assert ci['valid_resamples']==1000
            report[metric]={'delta_pp':d,'ci95_pp':[100*x for x in ci['ci95']]}
        for name,n in [('ct_to_report',1564),('report_to_ct',1505)]:
            m=name+'_R@10'
            hit=round(new[m]*n)
            prev=round(old[m]*n)
            arr=comp['arrays'][name]
            assert arr['won']-arr['lost']==hit-prev
            close(hit/n,new[m])
            close(prev/n,old[m])
            report[m].update(hits=hit,n=n,control_hits=prev,won=arr['won'],lost=arr['lost'])
        out['paired'][k]=report
    return out
def phase0():
    a,g=phase(0)
    assert a['volumes_per_arm']==1564
    result={}
    for key,base in [('h6',H6),('h4',H4)]:
        ct=check_ct(R/('parity_'+key)/'ct.json',[base])
        info=a['arms'][key]
        assert ct['sha256']==info['sha256']
        ar=info['ct']['arrays']
        assert all(v['bit_equal'] for v in ar.values())==info['ct']['identical']
        assert info['ct']['strict_nonnegative']==all(x['delta_pp']>=0 for x in ct['paired'][base].values())
        result[base]=dict(ct,arrays=ar,writer_band=info['ct']['writer_band'],identical=info['ct']['identical'],nonnegative=info['ct']['strict_nonnegative'])
    return dict(provenance=g,scope=a['scope'],strict_zero_error=a['strict_zero_error'],strict_nonnegative=a['strict_nonnegative'],
        writer_band=a['writer_band'],models=result)

def phase1():
    a,g=phase(1)
    spec=read(R/'spectra.json')
    mom=read(R/'moments48.json')
    anchor=read(L/'stage_a_clean_folding_audit.json')
    assert a['spectra_sha256']==digest(R/'spectra.json') and a['moments_sha256']==mom['sha256']
    assert len(mom['dimensions'])==48 and spec['max_relative_replay_error']<1.e-4
    assert anchor['calibration']==a['calibration']==mom['calibration']==spec['calibration']
    assert len(set(a['calibration']))==96 and len(set(a['holdout']))==24 and not set(a['calibration'])&set(a['holdout'])
    assert len(spec['squared_spectra'])==42
    opt=wf.allocate(spec['squared_spectra'])
    assert a['rank']==spec['rank']==opt and sum(r*c for r,c in zip(opt,wf.COST*6))==a['adapter']<=wf.BUDGET
    close(a['fixed'],sum(sum(s[2*r:]) for s,r in zip(spec['squared_spectra'],wf.BASE*6)))
    close(a['wf'],sum(sum(s[2*r:]) for s,r in zip(spec['squared_spectra'],opt)))
    close(a['wf'],sum(t['obj'] for t in a['cells']),tol=1.e-5)
    assert a['encoder']==96670080+a['adapter']-wf.BUDGET
    assert a['seg']==a['encoder']+1205595
    tab={}
    for tag,row in a['comparisons'].items():
        for size in ['160','192']:
            sc=row[size]['per_case']
            assert set(sc)==set(a['holdout'])
            close(row[size]['mean'],statistics.mean(sc.values()),tol=2.e-7)
            close(row[size]['medians']['lung'],statistics.median(sc[k] for k in a['holdout'][16:]),tol=2.e-7)
        close(row['mean_both'],.5*(row['160']['mean']+row['192']['mean']))
        tab[tag]=dict(mean_both=row['mean_both'],by_size={k:{met:v for met,v in row[k].items() if met!='per_case'} for k in ('160','192')})
    assert a['passed']==all(a['gate'].values())
    # Independent proof using sorted gains only. For every feasible MLP rank count
    # take the highest scoring concentration of all allowed attention additions.
    seq=[[],[]]
    for j,values in enumerate(spec['squared_spectra']):
        assert len(values)==864 and all(x>=y>=0 for x,y in zip(values,values[1:]))
        seq[int(j%7>=4)].extend(sum(values[z:z+2]) for z in range(8,864,2))
    from itertools import accumulate
    pre=[list(accumulate(sorted(x,reverse=True),initial=0.)) for x in seq]
    available=(wf.BUDGET-4*sum(wf.COST*6))//576
    best=max(pre[1][i]+pre[0][(available-11*i)//6] for i in range(available//11+1))
    close(a['wf'],sum(sum(v[8:]) for v in spec['squared_spectra'])-best,1.e-7)
    by_proj={}
    for p in dict.fromkeys(z['projection'] for z in a['cells']):
        these=[z for z in a['cells'] if z['projection']==p]
        by_proj[p]=dict(base_ranks=sum(z['old_r'] for z in these),new_ranks=sum(z['r'] for z in these),
             residual_change=sum(z['tail']-z['old_tail'] for z in these))
    paired={}
    for impl in ('','_d0'):
        for size in ('160','192'):
            orig=a['comparisons']['fixed'+impl][size]['per_case']
            wfobs=a['comparisons']['wf'+impl][size]['per_case']
            dif=[wfobs[k]-x for k,x in orig.items()]
            paired[size+(impl or '_native')]=dict(mean=statistics.mean(dif),win=sum(v>0 for v in dif),
                tie=dif.count(0),loss=sum(v<0 for v in dif),min_delta=min(dif),max_delta=max(dif))
    return dict(provenance=g,gate=a['gate'],passed=a['passed'],calibration=96,holdout=24,second_moments=48,orders=['Q','K','V','proj','fc1_g','fc1_x','fc2'],
        max_replay_relative=spec['max_relative_replay_error'],fixed=a['fixed'],wf=a['wf'],reduction_pct=100*(1-a['wf']/a['fixed']),
        rank_matrix=[opt[i:i+7] for i in range(0,42,7)],rank_floor_hits=a['rank_floor_hits'],encoder=a['encoder'],seg=a['seg'],adapter=a['adapter'],
        comparisons=tab,by_projection=by_proj,wf_minus_original=paired,moments_sha256=a['moments_sha256'],spectra_sha256=a['spectra_sha256'],initial_sha256=a['initial_sha256'])
def check_training(full=True):
    folder=R/'focal_native'
    a=read(folder/'train.json')
    old=read(L/'stage_b_clean_telemetry.json')['arms']['H_6x2']
    assert a['initial_sha256']==read(L/'stage_a_clean_folding_audit.json')['candidates']['6x2-IndepOddEven']['checkpoint_sha256']
    assert a['initial_sha256'].startswith('89ef9091') and a['initial_sha256']!=old['endpoint_sha256']
    assert a['arm']=='focal' and a['implementation']=='native' and a['topology']['ranks']==list(wf.BASE)
    assert a['topology']['encoder']==96670080 and a['seed']==17 and a['batch']==4
    assert a['ct_reports_used_in_training']==a['labels_used_in_training']==0
    assert a['cache']['cache_sha256']==read(L/'stage_b_protocol.json')['target_sha'] and a['cache']['cache_sha256'].startswith('c6f5aebc')
    assert a['cache']['training_patients']==658 and a['cache']['n_views']==2000 and a['cache']['held']==24 and a['cache']['keys']==657
    assert a['source_case_order']==read(L/'stage_a_clean_folding_audit.json')['holdout']
    assert a['source']==read(R/'selfcheck.json')['code']
    assert all(digest(R/f)==h for f,h in a['source'].items())
    steps=a['steps']
    for i,u in enumerate(steps,1):
        assert u['step']==i and u['valid_keys']==657
        close(u['combined'],u['total']+.20*u['pool_kl']+.10*u['relation_kl'],1.e-6)
        close(u['total'],u['fd_global']+.50*u['kl_682']+.10*u['fd_local'],1.e-6)
        assert min(u['pool_kl'],u['relation_kl'])>=-1.e-6 and u['grad_norm_adapter']>0
        assert (u['grad_norm_core']==0)==(i<=100) and (u['lr_core']==0)==(i<=100)
        if i%25==0:
            ref=old['intervals'][i//25-1]
            close(u['lr_core'],ref['lr_core'],1.e-10)
            close(u['lr_adapter'],ref['lr_adapter'],1.e-10)
        assert bool(u['scale_probe_qk13'])==(i in (1,25,101,250,500))
    for q in a['monitor']:
        close(q['mean'],statistics.mean(q['by_case'].values()))
        assert len(q['by_case'])==24 and 'hepaticvessel_242' in q['by_case']
    if full:
        assert a['status']=='complete' and len(steps)==500 and a['core_updates']==400 and a['adapter_updates']==500
        assert [q['step'] for q in a['monitor']]==list(range(0,501,25))
    return dict(steps=len(steps),stage_a=a['initial_sha256'],cache=a['cache'],train_receipt_sha256=digest(folder/'train.json'),
        topology='6x2-IndepOddEven, native factorized, memory ON, default fixed ranks',loss='base + 0.20 pool KL + 0.10 Block-13 top32 QK KL',
        training_reports=0,training_labels=0,clip_counts=[sum(u[k]>1 for u in steps) for k in ['grad_norm_adapter','grad_norm_core']],
        teacher_ms_median=statistics.median(u['teacher_ms'] for u in steps),peak_mib=max(u['peak_mib'] for u in steps),
        qk13_weighted_gradient_checks=[dict(step=u['step'],**u['scale_probe_qk13']) for u in steps if u['scale_probe_qk13']],
        held_cosine=[dict(step=q['step'],mean=q['mean'],lung_median=q['lung_median'],hepaticvessel_242=q['by_case']['hepaticvessel_242']) for q in a['monitor']],
        historical_h6_final_held=old['intervals'][-1]['holdout_cos'],endpoint_sha256=a.get('endpoint_sha256'))

def phase2():
    a,g=phase(2)
    tr=check_training()
    assert a['endpoint_sha']==tr['endpoint_sha256'] and a['training_sha']==tr['train_receipt_sha256']
    ct=check_ct(R/'focal_native/ct.json',[CRM,H6])
    assert a['ct_sha']==ct['sha256']
    n=read(L/'STAGE_D1_CLEAN_NODULE_BENCHMARK.json')
    assert list(n['seeds'])==[17,29,43] and sorted(a['seeds'])==['17','29','43']
    scores={'focal_native':[],'Official_S0':[],H6:[]}
    for seed in ('17','29','43'):
        records=n['per_seed'][seed]
        r=a['seeds'][seed]
        shards=list((R/'focal_native').glob('b2_*_'+seed+'.json'))
        exact=[read(p) for p in shards if read(p)['result']==r]
        assert len(exact)==1 and exact[0]['stream']==records['stream_sha256']
        assert [v['step'] for v in r['val_trace']]==[60,120,180,240,300] and r['train_trace'][-1]['step']==300
        assert r['parameters']==96670080 and r['best_step']==max(r['val_trace'],key=lambda x:x['metrics']['auroc'])['step']
        for key in scores:
            model=r if key=='focal_native' else records['models'][key]
            u=auc(n['test_labels'],model['test_logits'])
            close(u,100*model['test']['auroc'],1e-8)
            scores[key].append(u)
    means={k:statistics.mean(v) for k,v in scores.items()}
    close(means['focal_native'],a['three_seed_auroc_pct'])
    for name in (H6,'Official_S0'):
        close(means['focal_native']-means[name],a['paired'][name]['auroc']['mean_delta_pp'])
    delta=ct['paired'][H6]
    strict=all(d['delta_pp']>=0 for d in delta.values()) and a['gate']['mean_nodule_delta_pp']>=0
    close(a['gate']['mean_nodule_delta_pp'],means['focal_native']-means[H6])
    assert a['gate']['nonnegative']==strict
    upgrade=strict and delta['ct_to_report_R@10']['hits']>=791 and delta['report_to_ct_R@10']['hits']>=798 and delta['ZS/Lung nodule']['delta_pp']>=.60
    assert a['gate']['upgrade']==upgrade
    return dict(provenance=g,training=tr,ctrate=ct,nodule=dict(test_cases=310,seeds=[17,29,43],steps=300,seed_auroc_pct=scores,mean_auroc_pct=means,
        paired=a['paired'],baseline_device=n['device_uuid'],note='Historical Nodule controls use another GPU architecture. Paired example bootstrap conditional on the three seeds.'),
        gate=a['gate'],negative_endpoints=[k for k,v in delta.items() if v['delta_pp']<0]+(['Nodule'] if a['gate']['mean_nodule_delta_pp']<0 else []))

def attempts():
    records=[]
    for pid,reason in [('860830','Masked text SDPA failed before the first CT. Restored native text dispatch.'),
                       ('861274','GPU 1 free dropped below 40000 MiB during thaw. Resumed from the Step 100 checkpoint.'),
                       ('868465','Allocator 0.56 limit reached on thaw. Kept that limit, added activation checkpointing for Visit 1 during training only.')]:
        source=H/'history'/('controller_'+pid+'.py')
        f=H/('stopped_'+pid+'.json')
        v=read(f)
        assert v['status']=='stopped' and v['released'] and v['launcher']==digest(source)
        phase=v['phases'][-1]
        samples=phase['samples']
        records.append(dict(pid=int(pid),phase=v['phase'],sha256=digest(f),controller_sha256=digest(source),
           error_log='control/'+phase['log'],reason=reason,last_temp_c=v['gpu']['temp_c'],min_free_mib=min(g['free_mib'] for g in samples),
           other_compute_pids=v['other_compute_pids'],elapsed_with_prior_charges=phase['elapsed_s']))
    return records

def main():
    v=[phase0(),phase1(),phase2()]
    st=read(R/'r4_status.json')
    assert st['status']=='complete' and st['released'] and st['task']==TASK
    assert st['launcher']==digest(H/'campaign4.py')
    assert digest(H/'continue10.py')==read(R/'queue2_preflight.json')['source']
    q=read(R/'handoff.json')
    assert q['status'] in ('running','scoring','complete') and q['uuid']==UUID and q['child'] and q['timing_not_claimed']
    assert q['resumed_from_epoch']==10 and q['checkpoint']==read(R/'queue2_preflight.json')['checkpoint_sha256']
    assert q['controller']==digest(H/'continue10.py')
    assert q['steps']>=2500 and q['epoch']>=10 and q['worker_status'] in ('replaying_streams','training','waiting_epoch15','done','validating')
    d=dict(task=TASK,status='complete',timing_not_claimed=True,device_uuid=UUID,authorization='A6000s GPU 1 only. free_mib >= 40000, temp_c < 92. No external process modification.',
        other_compute_pids=sorted({p for a in v for p in a['provenance']['other_compute_pids']}),source=st['source'],controller=st['launcher'],attempts=attempts(),memory_control=st['activation_checkpoint'],allocator=st['allocator'],fraction=st['fraction'],
        budget_accounting='Stopped attempts included with ceilings of 10 seconds for R4-0 and 242 seconds for R4-2. Original weights and input cursor restored at Step 100. Per-phase min_free_mib describes successful segment.',
        execution='Serial. GPU1 lock released after all phases. CT-RATE text tower uses the reference masked attention dispatcher. Fixed Flash SDPA for images.',
        r4_0=v[0],r4_1=v[1],r4_2=v[2],queue2_at_verification=q,
        outcome=dict(d0_strict_no_drop=v[0]['strict_nonnegative'],d0_identical=v[0]['strict_zero_error'],wf_step0_pass=v[1]['passed'],
                     focal_strict_no_drop=v[2]['gate']['nonnegative'],focal_upgrade=v[2]['gate']['upgrade']),
        limitations=['No D0 Nodule replay in R4-0. Both D0 rows are full CT-RATE.', 'Point differences are separate from statistical uncertainty.',
                     'No report or label in Stage-B. Downstream endpoints reuse evaluation data. No segmentation transfer claim.',
                     'The thermal re-admission of KiTS23 is distinct from its eventual 150-epoch acceptance.'],
        validation='Verified original source fingerprints, feature order and gallery metadata, rank optimization, budget, learning rates, all 500 losses, checkpoints, 3 x 310 raw test logits, and handoff.',
        verified_epoch=time.time())
    out=R/'R4_ZERO_DROP_BENCHMARK.json'
    tmp=out.with_suffix('.partial')
    tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(out)
    print(out,digest(out),d['outcome'])
    print('Focal',v[2]['ctrate']['points_pct'],v[2]['gate'],v[2]['nodule']['mean_auroc_pct'])
if __name__=='__main__':
    if sys.argv[1:]==['--progress']:
        print(phase0()['strict_nonnegative'],phase1()['reduction_pct'],check_training(False)['steps'],len(attempts()))
    else:main()

