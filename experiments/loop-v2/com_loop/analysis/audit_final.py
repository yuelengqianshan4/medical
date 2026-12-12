"""CPU audit used for the R2 archive. Run from com_loop with runtime.sh sourced."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from folddata import *
from sklearn.metrics import roc_auc_score,balanced_accuracy_score,average_precision_score
import itertools
ct=json.loads((OUT/'CTRATE_COM_LOOP_BENCHMARK.json').read_bytes())
nm=json.loads((OUT/'NODULE_COM_LOOP_BENCHMARK.json').read_bytes())
tel=json.loads((OUT/'stage_b_train_telemetry.json').read_bytes())
assert ct['status']==nm['status']==tel['status']=='complete'
assert ct['registered_arms']==['Official_CRM']+tel['completed'] and nm['registered_arms']==['Official_S0']+[k for k in tel['completed'] if k!='G16']
assert ct['patients']==1304 and ct['nested_cv']['outer']==ct['nested_cv']['inner']==5 and ct['bootstrap']['B']==1000
result=dict(status='verified_with_optional_G16_nodule_missing',train=False,ct={},nodule={},paired_nodule_auroc={},method='Additional paired stratified resampling of 310 Nodule test cases, 1000 replicates with seed 17. Conditional on fixed test logits. No patient clusters inferred.')
labels=np.array(nm['test_labels'])
assert len(labels)==310
pos=np.flatnonzero(labels==1); neg=np.flatnonzero(labels==0)
rng=np.random.default_rng(17)
pw=rng.multinomial(len(pos),np.full(len(pos),1./len(pos)),size=1000)
nw=rng.multinomial(len(neg),np.full(len(neg),1./len(neg)),size=1000)
draws={}
for arm,row in nm['models'].items():
 z=np.asarray(row['test_logits'])
 assert len(z)==len(labels) and np.isfinite(z).all() and row['test_indices']==list(range(len(labels)))
 assert row['best_step']==max(row['validation'],key=lambda v:v['metrics']['auroc'])['step']
 assert row['train'][-1]['step']==300
 vals=dict(auroc=float(roc_auc_score(labels,z)),auprc=float(average_precision_score(labels,z)),balanced_acc=float(balanced_accuracy_score(labels,z>=0)))
 assert max(abs(vals[k]-row['test'][k]) for k in vals)<1e-9
 delta=z[pos,None]-z[None,neg]
 pair=(delta>0).astype(float)+.5*(delta==0)
 draws[arm]=((pw@pair)*nw).sum(1)/len(pos)/len(neg)
 result['nodule'][arm]=dict(checkpoint=row['best_step'],**vals,ci95=np.percentile(draws[arm],[2.5,97.5]).tolist())
for base,other in itertools.combinations(nm['registered_arms'],2):
 result['paired_nodule_auroc'][other+'_minus_'+base]=dict(point=result['nodule'][other]['auroc']-result['nodule'][base]['auroc'],ci95=np.percentile(draws[other]-draws[base],[2.5,97.5]).tolist())
for arm,r in ct['model_rows'].items():
 file=OUT/r['archive']
 assert sha(file)==r['archive_sha256']
 with np.load(file,allow_pickle=False) as ar:
  assert ar['fixed16'].shape==(1564,768) and ar['oof'].shape==ar['short'].shape==(1564,18)
  assert np.isfinite(ar['fixed16']).all() and np.isfinite(ar['oof']).all()
  assert set(ar['outer'].tolist())==set(range(5))
  for key,n in [('ct_to_report',1564),('report_to_ct',1505)]:
   assert ar[key].size==n and abs(float((ar[key]<=10).mean())-r['points'][key+'_R@10'])<1.e-12
 result['ct'][arm]=dict(sha256=r['archive_sha256'],converged=sum(x['converged_fits'] for x in r['folds']),fits=sum(x['total_fits'] for x in r['folds']))
assert not torch.cuda.is_initialized()
write('r2_final_audit.json',result)
print(result['ct'])
print('primary Nodule 310 x4 verified')
