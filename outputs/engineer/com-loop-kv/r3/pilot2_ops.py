"""Projection-only synthetic saved-storage and gradient checks. No CUDA init or patient data.
Usage from com_loop_kv: bash code/env.sh ../r3/pilot2_ops.py --cpu-only
"""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

def compose(c,a,b):
    # Keep the addition in master precision. Costs a real transient, measure it.
    with torch.autocast(device_type=c.device.type,enabled=False):
        return torch.addmm(c,b,a)

def linear_eff(x,c,a,b,bias):
    w=compose(c,a,b).to(x.dtype)
    return F.linear(x,w,None if bias is None else bias.to(x.dtype))

def remat(x,c,a,b,bias):
    # Only when training. The consumer must be inside the checkpoint.
    return checkpoint(linear_eff,x,c,a,b,bias,use_reentrant=False,preserve_rng_state=False)

class Regen(torch.autograd.Function):
    """First-order diagnostic. X is cast once in caller, AMP off for this function."""
    @staticmethod
    def forward(ctx,x,c,a,b,bias):
        ctx.save_for_backward(x,c,a,b)
        ctx.bias_dtype=None if bias is None else bias.dtype
        return linear_eff(x,c,a,b,bias)
    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,dy):
        x,c,a,b=ctx.saved_tensors
        needs=ctx.needs_input_grad
        with torch.autocast(device_type=c.device.type,enabled=False):
            xx=x.reshape(-1,x.shape[-1])
            gy=dy.reshape(-1,dy.shape[-1])
            dx=dc=da=db=None
            if needs[0]:
                dx=torch.mm(gy,compose(c,a,b).to(x.dtype)).reshape_as(x)
            if any(needs[1:4]):
                gw=torch.mm(gy.T,xx).to(c.dtype)
                if needs[1]:dc=gw
                if needs[2]:da=b.T@ gw
                if needs[3]:db=gw@a.T
            dbias=gy.sum(0).to(ctx.bias_dtype) if needs[4] else None
        return dx,dc,da,db,dbias

def panel(xs,cs,parts,method,cast):
    out=[]
    for x,terms in zip(xs,parts):
        z=x.to(cast) if method not in ('factor','autocast_eff') else x
        for c,(a,b,h) in zip(cs,terms):
            if method=='factor':
                r=F.linear(x,c,h)+F.linear(F.linear(x,a),b)
            elif method=='autocast_eff':
                r=F.linear(x,compose(c,a,b),h)
            elif method=='eff':
                r=linear_eff(z,c,a,b,h)
            elif method=='cp_w':
                w=checkpoint(compose,c,a,b,use_reentrant=False,preserve_rng_state=False)
                r=F.linear(z,w.to(z.dtype),None if h is None else h.to(z.dtype))
            elif method=='cp_linear':r=remat(z,c,a,b,h)
            elif method=='regen':
                with torch.autocast(z.device.type,enabled=False):
                    r=Regen.apply(z,c,a,b,h)
            else:raise ValueError(method)
            out.append(r)
    return torch.stack(out)

def exercise(master,cast,freeze):
    torch.random.default_generator.manual_seed(17)
    # Two visits share the same Q/K/V core. Input is nonleaf, as after norm1.
    def m(*sz):
        return (torch.randn(*sz,dtype=master)*.02).requires_grad_()
    d=864
    xs=[m(2,64,d) for _ in range(2)]
    cs=[m(d,d).requires_grad_(not freeze) for i in range(3)]
    parts=[[(m(r,d),m(d,r),m(d) if j!=1 else None) for j,r in enumerate((16,16,32))] for _ in xs]
    p=xs+cs+[z for row in parts for item in row for z in item if z is not None]
    dy=m(6,2,64,d).detach().to(cast)
    params={t.untyped_storage().data_ptr() for t in p}
    rows={}
    for kind in ('factor','autocast_eff','eff','cp_w','cp_linear','regen'):
        store={}
        def pack(t):
            s=t.untyped_storage()
            if s.nbytes() and s.data_ptr() not in params:
                store[s.data_ptr()]=(s.nbytes(),str(t.dtype),t.numel())
            return t.detach()
        for t in p:t.grad=None
        u=[t+0. for t in xs]
        with torch.autograd.graph.saved_tensors_hooks(pack,lambda obj:obj),torch.autocast('cpu',dtype=cast,enabled=cast==torch.bfloat16):
            out=panel(u,cs,parts,kind,cast)
        saved=list(store.values())
        out.backward(dy)
        assert all(t.grad is None for t in cs) if freeze else all(t.grad is not None for t in cs)
        gg=[t.grad.detach() for t in p if t.requires_grad]
        assert all(torch.isfinite(t).all() for t in gg)
        flat=torch.cat([v.flatten() for v in gg])
        def err(a,b):
            return float((a-b).norm()/b.norm().clamp_min(1.e-20))
        out=out.detach()
        if kind=='factor':ref=out;orig=flat
        if kind=='eff':cons=out;cg=flat
        row=dict(out_rel_vs_branch=err(out,ref),grad_rel_vs_branch=err(flat,orig),
                 saved_nonleaf_bytes=sum(a[0] for a in saved),saved_square=sum(a[2]==d*d for a in saved),
                 saved_bf16_x=sum(a[2]==128*d and a[1]=='torch.bfloat16' for a in saved))
        if master==torch.double:
            assert max(row['out_rel_vs_branch'],row['grad_rel_vs_branch'])<1.e-11
        if kind in ('cp_linear','regen','cp_w'):
            row.update(out_rel_vs_eff=err(out,cons),grad_rel_vs_eff=err(flat,cg))
            assert row['grad_rel_vs_eff']<1e-5 and row['out_rel_vs_eff']<1e-6
        rows[kind]=row
    assert rows['cp_linear']['saved_square']==rows['regen']['saved_square']==0
    assert rows['eff']['saved_square']==rows['cp_w']['saved_square']==6
    return rows

if __name__=='__main__':
    import sys,time,json,os,hashlib
    from pathlib import Path
    assert sys.argv[1:]==['--cpu-only'] and os.getenv('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    t0=time.monotonic()
    doc=dict(torch=str(torch.__version__),device='cpu',device_uuid=None,other_compute_pids=None,synthetic=True,
        gpu_bytes=0,shape=[2,64,864],shared_slots=1,visits=2,seed=17,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for label,m,c in [('double',torch.double,torch.double),('bf16',torch.float32,torch.bfloat16)]:
        for freeze in [False,True]:
            doc[label+('_frozen' if freeze else '_ft')]=exercise(m,c,freeze)
    assert not torch.cuda.is_initialized()
    doc.update(status='passed',wall_s=time.monotonic()-t0)
    fp=Path(__file__).parent/'pilot2_cpu.json'
    tmp=fp.with_suffix('.tmp')
    tmp.write_text(json.dumps(doc,indent=2,allow_nan=False))
    tmp.replace(fp)
    print('cpu validated',doc['wall_s'],doc['bf16_ft'])
