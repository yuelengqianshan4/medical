"""Frozen-weight Gate-1A, no optimizer. No test-set access or automatic escalation."""
from binding import *
from evidence import *
from criteria import head_stats,summarize
import gc
def scores(y,z,ref,official,toph):
    sim=F.cosine_similarity(y.float(),ref[0].float(),dim=-1)
    return {k:v.tolist() for k,v in {
        'pool_cos':F.cosine_similarity(z.float(),ref[1].float(),dim=-1),
        'pool_teacher':F.cosine_similarity(z.float(),official.float(),dim=-1),
        'dense':sim.mean(1),'p01':torch.quantile(sim,.01,dim=1),
        'edge10':sim.gather(1,toph).mean(1)}.items()}

def edge_index(x):
    # Top 10% by mean squared local voxel gradient, no segmentation labels.
    sq=sum(t.square() for t in torch.gradient(x.float(),dim=(2,3,4)))
    e=F.avg_pool3d(sq,8,8).flatten(1)
    return e.topk(e.shape[1]//10,dim=1).indices

def main():
    init_gpu()
    start=time.monotonic()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.random.default_generator.manual_seed(17)
    gpu=now([os.getpid()])
    assert not gpu['other_compute_pids']
    r1=load(R1)
    ready=load('gate_ready.json')
    assert ready['code']==branch_id() and ready['status']=='passed'
    assert r1['status']=='complete' and not r1['other_compute_pids'] and r1['weights']==SHA
    assert all(not g['other_compute_pids'] for g in r1['gpu_history'])
    g=head_stats(r1)
    vol,meta=data()
    assert meta==r1['cohort'] and meta['tasks']==['kits']*8+['hepatic']*8+['lung']*8
    del r1
    net,head=models()
    del net[H4]
    crm,base=net[CRM],net[H6]
    packed=Packed(base)
    base.cuda()
    skip=calibrate(base,g)
    base.cpu()
    folded=Packed(base,skip) if skip else None
    if folded is not None:folded.cuda()
    for mod in [base,crm,packed,head]:mod.cuda()
    arms={k:packed for k in ['P0','P0diag','P0off','P0ax','P0qkv','P1c','P1a','P1b','P2plain','P2pad','P2','P2mix']}
    arms.update(CRM=crm,H6=base)
    candidates=['P1a','P1b','P2','P2mix']
    if skip:
        for cand in ('P3','P3mix'):
            arms[cand]=folded
            candidates.append(cand)
    doc=dict(status='running',device_uuid=GPU,other_compute_pids=[],pid=os.getpid(),first_gpu=gpu,
             r1_sha256=sha(R1),code=branch_id(),cohort=meta,weights={k:SHA[k] for k in (CRM,H6)},
             p3=g,p3_enabled=bool(skip),candidates=candidates,batches={},torch=str(torch.__version__),cuda=torch.version.cuda,
             protocol='Fixed eager BF16 Flash; P0 packs QKV and gate/up, skinny B. P0diag block-diag B. P0ax and P0qkv only rematerialize training activations. P1c center, P1a Haar, P1b exact, lambda=1. P2plain 72 no count, P2pad 80 no count, P2 80 ln8, P2mix adds V1=.1. P3mix blends K,V .10. All except P0off keep readout. No updates. VJP from frozen head, identical seed per pair, resident data and weights. Timing excludes scores, I/O and zero_grad. Peak increments above pre-call. Speed ratios use mean walls, paired batch bootstrap. Edge10 uses image gradients, not labels.')
    def ensure():
        if time.monotonic()-start>299:raise TimeoutError('Gate 1A five-minute budget')
    def invoke(name,x,train=False):
        model=arms[name]
        def compute():
            with amp(x):
                if name in ('H6','CRM'):y=model(x)
                else:
                    mode='P0' if name in ('P0diag','P0ax','P0qkv') else name
                    name_b='diag' if name=='P0diag' else 'skinny'
                    method={'P0ax':'ax','P0qkv':'qkv'}.get(name,'')
                    y=model(x,mode,name_b,method)
                z=head(y)
                if train:loss=(z.float()*torch.linspace(-1,1,z.shape[1],device=z.device)).mean()
            if train:loss.backward()
            return y,z
        if train:model.zero_grad(set_to_none=True)
        base.deltas.clear()
        torch.cuda.synchronize()
        allocated=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        y,z=compute()
        torch.cuda.synchronize()
        wall=(time.perf_counter()-t)*1000.
        peak=torch.cuda.max_memory_allocated()
        obs=dict(wall_ms=wall,peak_mib=peak/2**20,increment_mib=(peak-allocated)/2**20,
                 reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        assert torch.isfinite(z).all()
        if train:
            grad=next(model.parameters()).grad
            assert grad is not None and torch.isfinite(grad).all()
            obs['grad_norm_first']=float(grad.norm())
            model.zero_grad(set_to_none=True)
        return obs,y,z
    rng=np.random.default_rng(1751)
    for size,b,train,label in [(192,1,False,'192_b1'),(192,4,False,'192_b4'),(160,1,False,'160_b1'),(160,2,True,'160_b2_train')]:
        ensure()
        names=['CRM','H6','P0','P0diag','P1c']+candidates
        if train:names+=['P0ax','P0qkv']
        if not train and b==1:names+=['P2plain','P2pad','P0off']
        for mod in set(arms.values()):
            mod.train(train).requires_grad_(train)
        images=vol[size].cuda()
        runs=[]
        print(label,'start',round(time.monotonic()-start,2),flush=True)
        with (torch.enable_grad() if train else torch.inference_mode()),flash(images):
            for name in names:
                ensure()
                invoke(name,images[:b],train)
            for i,x in enumerate(images.split(b)):
                ensure()
                if not train:
                    with amp(x):
                        ref=base(x)
                        p0=head(ref)
                        pteach=head(crm(x))
                    top=edge_index(x)
                record={}
                for key in rng.permutation(names):
                    ensure()
                    name=str(key)
                    if train:torch.cuda.manual_seed(17+i)
                    row,y,z=invoke(name,x,train)
                    if not train:row['scores']=scores(y,z,(ref,p0),pteach,top)
                    record[name]=row
                    del y,z
                runs.append(record)
                if not train:del ref,p0,pteach,top
        doc['batches'][label]=runs
        write('gate_partial.tmp',dict(doc,wall_s=time.monotonic()-start,partial=True))
        del images,x
        torch.cuda.empty_cache()
    doc['evaluation']=summarize(doc)
    packed.eval().requires_grad_(False)
    doc['micro']={}
    doc['defects']={}
    for size in (192,160):
        ensure()
        images=vol[size].cuda()
        doc['micro'][str(size)]=kernel_probe(packed,images)
        ensure()
        doc['defects'][str(size)]=Diagnostics().collect(packed,images)
        del images
    torch.cuda.synchronize()
    ensure()
    doc.update(status='complete',wall_s=time.monotonic()-start)
    write('gate_candidate.tmp',doc)
    print('Gate 1A finished',doc['wall_s'],doc['evaluation']['eligible_for_review'],flush=True)

if __name__=='__main__':main()
