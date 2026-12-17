"""Independent, JSON only. Run from local workspace with the original SuperARIS Python."""
from pathlib import Path
import os,sys,time,json,math,statistics as st,hashlib
P=Path(__file__).resolve().parent
W=P.parents[2]
O=W/'outputs/engineer/com-loop-clean'
REPORT=W/'.aris/workbench/outputs/engineer/P0_1_EQUAL_BUDGET_RESULTS.md'
H='H_6x2_clean'
S0='Official_S0'
CRM='Official_CRM'
NAMES=['RRT_SVD_6x2_clean','Iso_CoM_6x2_clean','SharedLarge_6x2_clean','NonLoop_Pruned11_clean']
def read(p):
    return json.loads(p.read_bytes(),parse_constant=lambda s:(_ for _ in ()).throw(ValueError(s)))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b,tol=1e-8): assert abs(a-b)<tol,(a,b)
def metrics(y,p,cut):
    n=len(y);pos=sum(y);neg=n-pos
    assert len(p)==n and pos>0 and neg>0 and set(y)=={0,1} and all(math.isfinite(x) for x in p)
    bins={}
    for i,x in zip(y,p):
        a=bins.setdefault(x,[0,0]);a[i]+=1
    tp=fp=auprc=auroc=s80=s85=0
    for level,(nn,pp) in sorted(bins.items(),reverse=True):
        tp+=pp;fp+=nn
        auroc+=pp*(neg-fp+.5*nn)/(pos*neg)
        auprc+=(pp/pos)*tp/(tp+fp)
        if 100*fp<=20*neg:s80=tp/pos
        if 100*fp<=15*neg:s85=tp/pos
    d=dict(auroc=auroc,auprc=auprc,sensitivity_at_80_specificity=s80,sensitivity_at_85_specificity=s85)
    for label,t in [('legacy',0.),('youden',cut)]:
        if t is None:continue
        tp=sum(a==1 and b>=t for a,b in zip(y,p));tn=sum(a==0 and b<t for a,b in zip(y,p))
        for k,v in zip(('acc','sensitivity','specificity','balanced_acc'),((tp+tn)/n,tp/pos,tn/neg,(tp/pos+tn/neg)/2)):d[label+'_'+k]=v
    return d
def unit():
    u=read(P/'unit_tests.json')
    assert u['status']=='passed' and not u['cuda_initialized'] and u['cache']['cache_sha256']=='c6f5aebc9845db4fe5a13eef7fe3636d62e94d4bf00bcf78fbecf50a17f8f456'
    for n,v in u['source'].items():assert sha(P/'code'/n)==v,n
    for i,k in enumerate(NAMES):
        m=u['models'][k]
        assert m['encoder']==[96670080,96670080,96663168,99197856][i] and m['unique_storages']==[501,501,459,257][i]
    assert len(u['solver']['pairs'])==42 and u['solver']['rrt_max_abs']<1e-5
    assert u['calibration_overlap']==0 and not any(x for v in u['held_out_datasets'].values() for x in v.values())
    return u
def verify():
    u=unit()
    p=P/'P0_1_EQUAL_BUDGET_BENCHMARK.json'
    q=read(P/'queue.json')
    assert q['status']=='complete' and q['lock_released'] and q['result_sha256']==sha(p)
    out=read(p)
    assert out['status']=='complete' and not out['phase_b_launched'] and out['source']==u['source']
    d1=O/'STAGE_D1_CLEAN_NODULE_BENCHMARK.json'
    e1=O/'4090s-ext/STAGE_E1_CLEAN_ATTRIBUTION_CONTROLS.json'
    for path in [d1,e1,O/'CTRATE_COM_LOOP_CLEAN_BENCHMARK.json',O/'A6000s-ext/CTRATE_NOMEM_STAGEB_BENCHMARK.json',P/'unit_tests.json',P/'stage_a_p01_audit.json',P/'stage_b_p01_telemetry.json']:
        assert sha(path)==out['source_receipts'][path.name],path
    a=read(P/'stage_a_p01_audit.json');b=read(P/'stage_b_p01_telemetry.json')
    assert u['calibration']==a['calibration'] and u['holdout']==a['holdout']
    pr=a['pruned_candidates'];sel=a['pruned_selection']
    assert max(['uniform11','importance11'],key=lambda x:pr[x]['calibration']['mean_both'])==sel['winner']
    assert len(sel['selected'])==11 and pr['uniform10']['audit']['physical_blocks']==10
    for k in NAMES:
        arm=b['arms'][k]
        assert arm['endpoint_step']==len(arm['steps'])==500 and arm['adapter_updates']==500 and arm['core_updates']==400
        assert [x['step'] for x in arm['intervals']]==list(range(25,501,25))
        for i,r in enumerate(arm['steps'],1):
            assert r['step']==i and r['valid_keys']==657
            close(r['total'],r['fd_global']+.5*r['kl_682']+.1*r['fd_local'],1e-5)
            rate=min(i/40,1)*(.55+.45*math.cos(math.pi*max(i-40,0)/460))
            close(r['lr_adapter'],rate*2.5e-5,1e-11)
            close(r['lr_core'],rate*3.75e-6*min(1,max(0,(i-100)/40)),1e-11)
        for phase in ['before','after']:
            xx=a['arms'][k][phase]
            for size in ['160','192']:
                assert set(xx[size]['per_case'])==set(u['holdout'])
                close(st.mean(xx[size]['per_case'].values()),xx[size]['mean'],1.e-6)
    c=out['ct_rate'];n=out['nodulemnist3d']
    assert c['bootstrap']['B']==n['bootstrap']['draws']==10000
    assert (len(c['model_rows']),len(c['paired_delta']),len(n['arms']))==(8,8,9)
    for k,row in c['model_rows'].items():
        for metric,fit in row['lp'].items():
            all_fits=[it for v in fit['folds'] for it in v['fits']]
            assert len(all_fits)==105 and sum(v['converged'] for v in all_fits)==c['convergence'][k][metric]
        for direct,ntot in [('ct_to_report',1564),('report_to_ct',1505)]:close(row['points'][direct+'_R@10']*ntot,row['retrieval'][direct]['hits'])
    for arm in NAMES:
        for left,right in ((arm,CRM),(H,arm)):
            for metric,x in c['paired_delta'][left+' - '+right].items():
                close(x['delta_pp'],(c['model_rows'][left]['points'][metric]-c['model_rows'][right]['points'][metric])*100)
                assert 0<x['valid_resamples']<=10000
    d1=read(d1);e1=read(e1);y=d1['test_labels']
    assert len(y)==310 and sum(y)==64
    for key,r in n['arms'].items():
        vals=[]
        for seed in ('17','29','43'):
            s=r['per_seed'][seed]
            if key in NAMES:
                shard=out['nodule_shards'][key][seed]
                assert shard==read(P/'state'/(key+'_seed'+seed+'.json'))
                assert shard['stream']==d1['per_seed'][seed]['stream_sha256'] and shard['test_labels']==y
                raw=shard['result']
                v=shard['val_labels'];z=shard['val_logits']
                close(metrics(v,z,None)['auroc'],raw['best_val_auroc'])
                def j(t):
                    return sum(t0>=t and lab==1 for lab,t0 in zip(v,z))/sum(v)-sum(t0>=t and lab==0 for lab,t0 in zip(v,z))/(len(v)-sum(v))
                close(j(s['val_youden_logit']),max([0.]+[j(t) for t in set(z)]))
            else:
                raw=(d1 if key in d1['arms'] else e1)['per_seed'][seed]['models'][key]
                assert s['val_youden_logit'] is None
            vals.append(metrics(y,raw['test_logits'],s['val_youden_logit']))
        for m in vals[0]:close(st.mean(v[m] for v in vals)*100,r['summary_3seed'][m]['mean_pct'])
    for pair in n['paired_deltas'].values():
        for k,x in pair['metrics'].items():
            if x is not None:close(x['mean_delta_pp'],n['arms'][pair['left']]['summary_3seed'][k]['mean_pct']-n['arms'][pair['right']]['summary_3seed'][k]['mean_pct'])
    return p,q,out,a
if __name__=='__main__':
    if '--check-input' in sys.argv:print(unit()['cache']['cache_sha256'])
    else:
        p,q,d,a=verify()
        print('ALL RECEIPTS VALID',sha(p),d['ct_rate']['convergence'])
