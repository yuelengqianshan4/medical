"""Offline auditor for the original JSON artifacts only, standard library, no weights."""
import math,json,hashlib,sys,statistics,random
from pathlib import Path
P=Path(__file__).resolve().parent
D=P.parent
K=D.parent.parent/'com-loop-clean'
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def r(f):
    def reject(a):raise ValueError('nonfinite '+a)
    return json.loads(f.read_bytes(),parse_constant=reject)
def close(a,b,t=1e-10):
    assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<t,(a,b,t)
def auc(y,z):
    pos=[v for u,v in zip(y,z) if u]
    neg=[v for u,v in zip(y,z) if not u]
    return sum((p>n)+.5*(p==n) for p in pos for n in neg)/(len(pos)*len(neg))
def check_training(t,final=True):
    a=r(K/'stage_a_clean_folding_audit.json')
    protocol=r(K/'stage_b_protocol.json')
    b1=r(K/'stage_b1_teacher_cache.json')
    assert t['initial_sha256']==a['candidates'][a['selected_6x2']]['checkpoint_sha256']!=r(K/'clean_weights.json')['arms']['H_6x2_clean']['sha256']
    assert t['from_step']==0 and t['labels_used']==t['dataset_reports_used']==0
    assert len(t['meta']['cases'])==24 and t['meta']['cases']==a['holdout']==protocol['holdout']
    assert t['cache']['cache_sha256']==b1['cache_sha256']==protocol['target_sha']
    assert not set(t['meta']['cases'])&{s['case'] for s in b1['train_windows']}
    assert t['cache']['student_hash_list_sha256']==b1['student_hash_list_sha256']
    assert len(b1['train_windows'])==2000 and len(b1['per_step_clean_student_sha256'])==500
    assert not any(t['wd']) and t['adapter_numel']==6567264+72 and t['physical_encoder']==96670080+72
    assert t['seed']==17 and t['batch']==4
    if final:
        assert t['status']=='complete' and len(t['steps'])==t['endpoint_step']==t['adapter_updates']==500 and t['core_updates']==400
        assert all(h(P/k)==v for k,v in t['source'].items())
    for i,u in enumerate(t['steps'],1):
        assert i==u['step'] and u['valid_keys']==657 and u['mu_grad_norm']>0 and u['grad_norm_adapter']>0
        assert u['peak_mib']>u['increment_mib']>0 and u['step_s']>0
        f=min(1.,i/40.)*(.1+.45*(1+math.cos(math.pi*max(i-40,0)/460.)))
        close(u['lr_adapter'],2.5e-5*f,1e-13)
        close(u['lr_core'],3.75e-6*f*min(1.,max(i-100,0)/40.),1e-13)
        assert (u['grad_norm_core']>0)==(i>100)
    if final:assert len(t['monitor'])==21 and len(t['intervals'])==20
    for i,m in enumerate(t['monitor']):
        assert m['step']==i*25 and len(m['by_case'])==24 and set(m['by_case'])==set(a['holdout'])
        close(statistics.mean(m['by_case'].values()),m['mean'],3e-7)
        close(m['by_case']['hepaticvessel_242'],m['hepaticvessel_242'])
        close(statistics.median(v for k,v in m['by_case'].items() if k.startswith('lung_')),m['lung_median'],1e-7)
        assert len(m['mu'])==6 and all(len(row)==12 for row in m['mu'])
        if i==0:assert all(abs(v-math.log(8))<1e-6 for row in m['mu'] for v in row)
    print('training',len(t['steps']),t['initial'],t['monitor'][-1]['mean'],t['monitor'][-1]['hepaticvessel_242'],t['monitor'][-1]['lung_median'])
    if final:
        close(sum(z['step_s'] for z in t['steps']),t['active_s'],1.e-6)
        print('mean step s',t['active_s']/500,'peak MiB',t['peak_mib'],'wall',t['wall_s'],'mu changed',t['mu_values_changed'])
def final():
    fn=D/'STAGE2B_D6R20_BENCHMARK.json'
    doc=r(fn)
    guard=r(D/'stage2b_exclusive.json')
    tag='D6_r20_stageb_clean'
    assert doc['task']=='com-loop-kv-stage2b-d6r20-engineer'
    assert guard['status']==doc['status']=='complete' and guard['result_sha256']==h(fn) and guard['lock_released']
    assert r(D/'stage2b_wait.json')['status']=='complete'
    assert doc['device_uuid']==guard['device_uuid']=='GPU-6ef3e516-41be-9607-5a42-2f987784592a'
    assert doc['timing_not_claimed'] and guard['timing_not_claimed'] and guard['shared_admission']
    assert set(doc['other_compute_pids'])<=set(guard['other_compute_pids'])
    assert sorted(set().union(*(s['other_compute_pids'] for s in guard['admission']+guard['samples'])))==guard['other_compute_pids']
    assert all(v['index']==1 and v['free_mib']>=40000 and v['temp_c']<87 for v in guard['admission'])
    assert all(s['index']==1 and s['free_mib']>=40000 and s['temp_c']<87 and s['device_uuid']==doc['device_uuid'] for s in guard['samples'])
    assert doc['source']==h(P/'evaluate_d6.py') and doc['provenance']['evaluation_cpu']['sha256']==doc['source']
    print('guard',guard['wall_s'],len(guard['samples']),max(s['temp_c'] for s in guard['samples']),guard['lock_released'])
    t=doc['training']
    assert t==r(D/'stage2b_training.json')
    check_training(t)
    c,n,hw=doc['ctrate'],doc['nodule'],doc['hardware']
    assert c==r(D/'stage2b_ctrate.json') and n==r(D/'stage2b_nodule.json') and hw==r(D/'stage2b_hardware.json')
    assert all(row['endpoint_sha256']==doc['endpoint_sha256']==t['endpoint_sha256'] and row['status']=='complete' and row['timing_not_claimed'] for row in (c,n))
    assert t['timing_not_claimed'] and hw['status']=='not_measured' and hw['timing_not_claimed']
    assert (c['patients'],c['volumes'],c['gallery']['n_unique_findings'])==(1304,1564,1505)
    assert c['nested_cv']['outer']==c['nested_cv']['inner']==5 and c['bootstrap']['B']==1000
    orig=r(K/'CTRATE_COM_LOOP_CLEAN_BENCHMARK.json')
    assert c['nested_cv']==orig['nested_cv'] and c['gallery']==orig['gallery'] and c['prompt_pairs']==orig['prompt_pairs']
    for key in ['Official_CRM','H_6x2_clean']:
        assert orig['model_rows'][key]==c['model_rows'][key]
        pd=c['paired_delta'][tag+'_minus_'+key]
        assert len(pd)==42
        for k,v in pd.items():
            close(v['point'],c['model_rows'][tag]['points'][k]-orig['model_rows'][key]['points'][k])
            assert 0<v['valid_resamples']<=1000
    for k in ['ZS18','ZS16','ZS/Lung nodule','LP18','LP16','ct_to_report_R@10','report_to_ct_R@10']:
        print(k,[round(100*c['model_rows'][a]['points'][k],5) for a in ['Official_CRM','H_6x2_clean',tag]],[[round(100*x,4) for x in c['paired_delta'][tag+'_minus_'+a][k]['ci95']] for a in ['Official_CRM','H_6x2_clean']])
    old=r(K/'STAGE_D1_CLEAN_NODULE_BENCHMARK.json')
    assert n['test_labels']==old['test_labels'] and n['seeds']==[17,29,43]
    for seed in ('17','29','43'):
        a,b=n['per_seed'][seed],old['per_seed'][seed]
        assert a['stream_sha256']==b['stream_sha256']
        for key in ('Official_S0','H_6x2_clean'):assert a['models'][key]==b['models'][key]
        for k,row in a['models'].items():
            assert len(row['test_logits'])==310 and row['train_trace'][-1]['step']==300
            close(auc(n['test_labels'],row['test_logits']),row['test']['auroc'])
    for key in ['Official_S0','H_6x2_clean',tag]:
        print(key,'Nodule',n['summary_3seed'][key]['auroc'],n['summary_3seed'][key]['auprc']['mean_pct'])
    for name,row in n['paired_contrasts_3seed'].items():
        key=name.split('_minus_')[-1]
        for m,v in row.items():close(v['mean_delta_pp'],n['summary_3seed'][tag][m]['mean_pct']-n['summary_3seed'][key][m]['mean_pct'])
        print(name,row['auroc'])
    print('decreases',{k:q['decreases'] for k,q in doc['comparison'].items()})
    print('verified',h(fn))
if __name__=='__main__':
    if sys.argv[1:]==['--progress']:check_training(r(D/'stage2b_training.json'),False)
    else:final()

