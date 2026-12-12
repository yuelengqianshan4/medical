"""CPU audit used for the R2 archive. Run from com_loop with runtime.sh sourced."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from b2b_control import *
import time
ct=benchmark.ct
assert os.environ['CUDA_VISIBLE_DEVICES']==''
m=ct.read(ct.ROOT/'ctrate_manifest.json')
rows=m['rows']
by={r['volume']:i for i,r in enumerate(rows)}
ii=np.array([by[v] for v in m['chest_filtered']['ct_to_report']])
plan=ct.retrieval_plan(rows,ii)
y=np.array([rows[i]['labels'] for i in ii])
g=np.array([rows[i]['patient_id'] for i in ii])
folds=ct.stratified_folds(y,g,5,17)
inner={f:ct.stratified_folds(y[folds!=f],g[folds!=f],5,17000+f) for f in range(5)}
c=dict(idx=ii,outer=folds,inner=inner,y=y,groups=g,weights=ct.cluster_weights(g),report_weights=ct.report_patient_weights(g,plan[3]),classes=m['classes'])
def recover(path,c):
    """CPU only, run concurrently with extraction of the next model."""
    start = time.monotonic()
    idx, y, labels = c["idx"], c["y"], c["classes"]
    with np.load(path,allow_pickle=False) as ar:
        z=ct.normalize(ar["fixed16"])
        zs=ar['short']
        ranks={k:ar[k] for k in ['ct_to_report','report_to_ct']}
        lp=ar['oof']
        assert np.array_equal(ar['outer'],c['outer']) and np.array_equal(ar['indices'],idx)
    retrieval={k:dict(n=len(v),gallery_n=1505 if k=='ct_to_report' else 1564,**ct.rank_metrics(v)) for k,v in ranks.items()}
    pred,folds=benchmark._nested(z[idx],c)
    np.testing.assert_allclose(lp,pred,rtol=1e-11,atol=1e-11)
    points, draws = {}, {}
    result = dict(retrieval=retrieval, folds=folds)
    for kind, pred in (("ZS", zs), ("LP", lp)):
        metrics = ct.metrics(y, pred, labels)
        boot = ct.weighted_metric_draws(y, pred, c["weights"], labels)
        result[kind] = metrics
        for size in ("16", "18"):
            key = kind + size
            points[key] = metrics[size]["macro_auroc"]
            draws[key] = boot[size][:, 0]
        for i, label in enumerate(labels):
            key = f"{kind}/{label}"
            points[key] = metrics["per_abnormality"][label]["auroc"]
            draws[key] = boot["per_abnormality"][:, i, 0]
    for key, weights in (("ct_to_report", c["weights"]), ("report_to_ct", c["report_weights"])):
        metric = key + "_R@10"
        points[metric] = retrieval[key]["R@10"]
        draws[metric] = (weights @ (ranks[key] <= 10).astype(float)) / weights.sum(axis=1)
    result.update(points=points, ci95={k: ct.ci(draws[k], v) for k, v in points.items()},
                  archive_sha256=ct.sha_file(path), archive=path.name,
                  cpu_scoring_wall_s=time.monotonic()-start)
    return result, draws



with threadpool_limits(1):
 name='CTRATE_COM_LOOP_BENCHMARK.json'
 rep=ct.read(OUT/name)
 assert 'G16' not in rep['model_rows']
 archive=OUT/'ctrate_G16.npz'
 if archive.exists():
    row,draws=recover(archive,c)
    method='CPU-only statistics from the archived predictions and ranks. Inner folds independently replayed, identical OOF.'
 else:
    features=np.load(OUT/'G16_final_vectors.npy',allow_pickle=False)
    assert features.shape==(1564,768) and np.isfinite(features).all()
    assert np.allclose(np.linalg.norm(features,axis=1),1,atol=1e-5)
    benchmark.DEVICE='cpu'
    with threadpool_limits(10,user_api='openmp'):
        rows,baseline,c,pr=benchmark._cohort(lambda:None)
    assert pr['nested_cv']==rep['nested_cv']
    row,draws=benchmark._score(archive,features,c)
    method='Complete 1564 GPU endpoint image features. CPU-only scoring and frozen FP32 text encoding. CPU Official_CRM reproduces all 42 primary estimates.'

 for k,v in rep['model_rows'].items():
    old=previous_draws(v,c)
    rep['paired_delta']['G16_minus_'+k]={key:ct.ci(draws[key]-old[key],val-v['points'][key]) for key,val in row['points'].items()}
 rep['registered_arms'].append('G16')
 rep['model_rows']['G16']=row
 rep.update(g16_other_compute_pids=ct.read(OUT/'gpu_history_B2b.json')['other_compute_pids'],wall_s_scope='three-arm primary CT',G16_recovered=method)
 write(name,rep)
 print('Appended CT G16',[(k,v) for k,v in row['points'].items() if '/' not in k])
