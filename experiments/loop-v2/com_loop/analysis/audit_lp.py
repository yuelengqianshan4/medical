"""CPU audit used for the R2 archive. Run from com_loop with runtime.sh sourced."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from com_model import *
from folddata import *
import benchmark as b
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
ct=b.ct
assert os.environ['CUDA_VISIBLE_DEVICES']==''
manifest=ct.read(ct.ROOT/'ctrate_manifest.json')
report=ct.read(OUT/'CTRATE_COM_LOOP_BENCHMARK.json')
assert report['status']=='complete'
rows=manifest['rows']
result=dict(protocol='Independent CPU confirmation of locked selected-C outer refits and inner grid, no parameter reselection',per_arm={})
for name,r in report['model_rows'].items():
 if name=='G16':continue
 path=OUT/r['archive']
 assert sha(path)==r['archive_sha256']
 with np.load(path,allow_pickle=False) as f:
  ids=f['indices']; folds=f['outer']; expect=f['oof']
  x=ct.normalize(f['fixed16'])[ids].astype('float64')
 y=np.array([rows[i]['labels'] for i in ids])
 g=np.array([rows[i]['patient_id'] for i in ids])
 def fold(i):
  tr=np.flatnonzero(folds!=i); te=np.flatnonzero(folds==i)
  inn=ct.stratified_folds(y[tr],g[tr],5,17000+i)
  chosen=r['folds'][i]['selected_C']
  sel=[]
  hits={str(c):0 for c in ct.CANDIDATES}
  for j in range(5):
   ii=tr[inn!=j]; it=tr[inn==j]
   scale=StandardScaler().fit(x[ii]); a=scale.transform(x[ii]); b=scale.transform(x[it])
   warm=None
   for c in ct.CANDIDATES:
    pred,warm,ok=ct.fit_scores(a,y[ii],b,c,warm)
    hits[str(c)]+=int(ok)
    if c==chosen: sel.append(bool(ok))
  scale=StandardScaler().fit(x[tr])
  pred,_,ok=ct.fit_scores(scale.transform(x[tr]),y[tr],scale.transform(x[te]),chosen)
  assert not set(g[tr])&set(g[te])
  return dict(outer=i,selected_C=chosen,selected_inner_converged=sum(sel),by_C=hits,outer_converged=bool(ok),max_abs_oof=float(abs(pred-expect[te]).max()))
 with threadpool_limits(1),ThreadPoolExecutor(max_workers=5) as pool:
  audit=list(pool.map(fold,range(5)))
 stats=dict(selected_inner=sum(q['selected_inner_converged'] for q in audit),selected_outer=sum(int(q['outer_converged']) for q in audit),max_abs_oof=max(q['max_abs_oof'] for q in audit),L18=roc_auc_score(y,expect,average='macro'))
 print(name,stats,flush=True)
 result['per_arm'][name]=dict(**stats,folds=audit)
write('r2_lp_convergence_audit.json',result)
