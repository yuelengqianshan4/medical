"""Only finish missing G16 evaluation for the locked 500-step checkpoint."""
from guard import *
from b2b_control import previous_draws
import benchmark
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
def run():
    data=json.loads((OUT/'stage_b_train_telemetry.json').read_text())
    assert data['status']=='complete' and data['arms']['G16']['endpoint_step']==500
    assert data['arms']['G16']['endpoint_sha256']==sha(OUT/'G16.pt')
    prior=json.loads((OUT/'stage_b_protocol.json').read_text())
    kind=prior['arm_to_kind']['G16']
    ctfile='CTRATE_COM_LOOP_BENCHMARK.json'
    nmfile='NODULE_COM_LOOP_BENCHMARK.json'
    ct,nm=[json.loads((OUT/f).read_bytes()) for f in (ctfile,nmfile)]
    assert set(data['completed'][:3]) <= set(ct['model_rows']) & set(nm['models'])
    base=official()
    def make():
        net=Loop(base,kind,g16=True)
        net.load_state_dict(torch.load(OUT/'G16.pt',weights_only=True,map_location='cpu'),strict=True)
        return net.eval().cuda()
    def progress(name,n):
        print(name,n,remaining(),flush=True)
        write('g16_evaluation.json',dict(stage=name,value=n,remaining=remaining()))
    torch.backends.cuda.matmul.allow_tf32=False
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION,SDPBackend.MATH,SDPBackend.CUDNN_ATTENTION]),threadpool_limits(1),ThreadPoolExecutor(1) as pool:
        pending=None
        if 'G16' not in ct['model_rows']:
            rows,_,ctx,pr=benchmark._cohort(check)
            archive=OUT/'ctrate_G16.npz'
            if archive.exists():
                with np.load(archive,allow_pickle=False) as f:feats=f['fixed16'].copy()
                assert feats.shape==(1564,768)
            else:
                feats=benchmark._scan('G16',make(),Head().cuda(),rows,check,lambda _,n:progress('CT',n))
                np.save(OUT/'G16_final_vectors.npy',feats)
            def score():
                row,draws=benchmark._score(archive,feats,ctx)
                for name,old in ct['model_rows'].items():
                    ref=previous_draws(old,ctx)
                    ct['paired_delta']['G16_minus_'+name]={k:benchmark.ct.ci(draws[k]-ref[k],v-old['points'][k]) for k,v in row['points'].items()}
                ct['registered_arms'].append('G16')
                ct['model_rows']['G16']=row
                ct.update(g16_other_compute_pids=sorted({p for x in samples for p in x['other_compute_pids']}),wall_s_scope='three-arm primary CT')
                write(ctfile,ct)
            pending=pool.submit(score)
        if 'G16' not in nm['models']:
            r=benchmark._train_b2('G16',make,benchmark._b2_data(),check,lambda _,n,tr,h:progress('Nodule',n))
            r['delta_AUROC_vs_rerun_S0']=r['test']['auroc']-nm['models']['Official_S0']['test']['auroc']
            nm['models']['G16']=r
            nm['registered_arms'].append('G16')
            nm.update(g16_other_compute_pids=sorted({p for x in samples for p in x['other_compute_pids']}))
            write(nmfile,nm)
        if pending:pending.result()
        progress('complete',500)
if __name__=='__main__':launch('B2b',run)
