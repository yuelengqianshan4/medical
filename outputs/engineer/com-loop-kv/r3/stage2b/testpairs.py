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
    write(HERE/'cpu_pairs.json',dict(sha256=sha(__file__),references=[sha(REF_CT),sha(REF_D1)],status='passed',gpu_bytes=0,device_uuid=None,other_compute_pids=None))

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
                  device_uuid=UUID,other_compute_pids=[],volumes=1564,endpoint_sha256=fp,wall_s=time.monotonic()-t0,
                  reference_json_sha256=sha(REF_CT),reference_mode='Verified locked OOF, short-prompt outputs and retrieval ranks. Same ordered rows, folds and patient draws. Reproduced both reference point estimates and bootstrap intervals.',
                  evaluation_source=sha(__file__),memory_present=True)
    write(CTOUT,report)
    print('CT COMPLETE', {k:row['points'][k] for k in KEYS},flush=True)
    return report

if __name__=='__main__':cpu()
