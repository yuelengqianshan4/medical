"""Offline audit of historical receipts. Pure stdlib. No connection, training or data files."""
import json,statistics as stat,math,hashlib
from pathlib import Path
R=Path(__file__).parent
L=R.parent.parent/'com-loop-clean'
K=R.parent/'r3'
src={}
def read(p):
    data=p.read_bytes()
    src[p.name]=hashlib.sha256(data).hexdigest()
    return json.loads(data)
wf=read(R/'wf_two_cut_cpu.json')
test=read(R/'selfcheck.json')
for k,h in test['code'].items():
    assert hashlib.sha256((R/k).read_bytes()).hexdigest()==h
assert test['status']=='passed'
a=read(L/'stage_a_clean_folding_audit.json')
assert wf['source_sha256']==src['stage_a_clean_folding_audit.json']
cell=wf['cells']
s,t=cell[3],cell[36]
bound=wf['measured_fixed']+8*(s['secant']-t['remaining_avg'])
assert bound<wf['measured_fixed']
cert=wf['upper_bound']
rr=sum(cert['ranks'],[])
assert all(r>=z['l'] for r,z in zip(rr,cell))
assert sum(r*z['cost'] for r,z in zip(rr,cell))==6248448
upper=sum(z['tail']+(z['r']-r)*(z['secant'] if r<=z['r'] else z['remaining_avg']) for r,z in zip(rr,cell))
assert abs(upper-cert['residual'])<1e-9
p=read(K/'pilot2_gate2a.json')
d0={case:{model:{k:stat.median(row[model][k] for row in batch) for k in ['wall_ms','peak_mib','increment_mib']} for model in ('D0','H6','CRM')} for case,batch in p['batches'].items() if batch and 'D0' in batch[0]}
fidelity={key:stat.mean(v for row in p['batches']['192_b4'] for v in row['D0']['scores'][key]) for key in ('pool_cos','dense','p01')}
assert fidelity['pool_cos']<1 and fidelity['dense']<1
a=read(L/'stage_b_clean_telemetry.json')['arms']['H_6x2']
clip={s:sum(round(r[s+'_clip_rate']*25) for r in a['intervals']) for s in ('adapter','core')}
ct=read(L/'CTRATE_COM_LOOP_CLEAN_BENCHMARK.json')['model_rows']
n=read(L/'STAGE_D1_CLEAN_NODULE_BENCHMARK.json')
d6=read(K/'STAGE2B_D6R20_BENCHMARK.json')
e=read(K/'stage2b_evaluation.json')
def auc(y,z):
    assert len(y)==len(z)==310 and set(y)=={0,1}
    yes=[v for k,v in zip(y,z) if k]
    no=[v for k,v in zip(y,z) if not k]
    return sum((p>q)+.5*(p==q) for p in yes for q in no)/(len(yes)*len(no))
scores={}
for tag in ['H_6x2_clean','H_4x3_clean','Official_S0']:
    values=[]
    for seed in ('17','29','43'):
        m=n['per_seed'][seed]['models'][tag]
        v=auc(n['test_labels'],m['test_logits'])
        assert abs(v-m['test']['auroc'])<1e-9
        values.append(v*100)
    assert abs(stat.mean(values)-n['summary_3seed'][tag]['auroc']['mean_pct'])<1e-9
    scores[tag]=values
cp=ct['H_6x2_clean']['points']
endpoint={k:100*cp[k] for k in ('ZS18','ZS16','LP18','LP16','ZS/Lung nodule','ct_to_report_R@10','report_to_ct_R@10')}
tag='H_6x2_clean'
target={}
for key,threshold,count in [('ct_to_report_R@10',.5055,1564),('report_to_ct_R@10',.53,1505)]:
    old=round(cp[key]*count)
    need=math.floor(threshold*count)+1
    target[key]=dict(old=old,target=need,delta=need-old,actual_pp=100*(need-old)/count)
out=dict(source=src,historical_only=True,real_wf_residual=None,certificate_verified=upper,one_swap_bound=bound,
    d0_batch_medians=d0,d0_single=p['single_model_b2'],d0_quality=fidelity,h6_clip=clip,
    old_logit_auc_percent=scores,old_h6_points_pct=endpoint,retrieval=target,
    historical_seconds=dict(h6=a['duration_s'],d6=d6['training']['wall_s'],d6_eval=e['wall_s'],
        d6_ct=d6['ctrate']['wall_s'],d6_b2=[q['models']['D6_r20_stageb_clean']['wall_s'] for q in d6['nodule']['per_seed'].values()],
        d0_compute_extrapolation=d0['192_b4']['D0']['wall_ms']*391/1000,h6_ct_cpu=ct[tag]['cpu_scoring_wall_s']))
(R/'offline_audit.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
print(upper,bound,clip,target,out['historical_seconds'])

