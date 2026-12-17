"""Pilot 2 architecture draft. The CLI is deliberately restricted to synthetic CPU checks.
No arm scheduler, no optimizer and no card acquisition here. Keep one original H6 state_dict.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'r2'))
from pilot import grid,octants,plan,shorten,as_heads,restore,attend80,rope_one
from pilot2_ops import linear_eff,remat,Regen
import torch
import torch.nn.functional as F

def project(layer,x,method):
    c,a,b=layer.pieces()
    assert layer.original is None and layer.sign==1
    if method=='shared_x':
        return layer(x)
    if method=='eff':
        return linear_eff(x,c,a,b,layer.bias)
    if method=='cp_linear':
        return remat(x,c,a,b,layer.bias)
    if method=='regen':
        with torch.autocast(x.device.type,enabled=False):
            return Regen.apply(x,c,a,b,layer.bias)
    raise ValueError(method)

def tables(model,t):
    dev=model.scale.device
    return grid(model.eva.rope,t,dev,True),octants(t,dev)

def encode(model,ct,table,depth=6,rho=.20,method='eff',dtype=torch.bfloat16):
    """depth counts shortened blocks, not the length of the encoder. Keep full Q."""
    assert model.kind=='6x2-IndepOddEven' and depth in (0,6,10,12) and rho in (.10,.15,.20)
    center,idx=table
    x,r=model.prefix(ct)
    h0=x
    layout=None
    for i in range(12):
        b=model.eva.blocks[i+2]
        att=b.attn
        if i==12-depth and depth>6:
            # D12 has no earlier visit. Equal inputs make the score spatial std alone.
            layout=plan(h0,x,idx,center,r,rho)
        if i==6 and depth:
            layout=plan(h0,x,idx,center,r,rho)
        z=b.norm1(x)
        q_in=z.to(dtype)
        kv_in=shorten(z,layout).to(dtype) if layout is not None else q_in
        q=att.q_norm(as_heads(project(att.q_proj,q_in,method)))
        k=att.k_norm(as_heads(project(att.k_proj,kv_in,method)))
        v=as_heads(project(att.v_proj,kv_in,method))
        q=rope_one(q,r,att.rotate_half,v.dtype)
        k=rope_one(k,r if layout is None else layout[2],att.rotate_half,v.dtype)
        if layout is None:
            y=F.scaled_dot_product_attention(q,k,v)
        else:y=attend80(q,k,v,layout[0].shape[1],True)
        y=project(att.proj,att.norm(restore(y)).to(dtype),method)
        x=x+b.drop_path1(b.gamma_1*att.proj_drop(y))
        m=b.mlp
        inp=b.norm2(x).to(dtype)
        g=project(m.fc1_g,inp,method)
        u=project(m.fc1_x,inp,method)
        v=m.norm(m.drop1(m.act(g)*u)).to(dtype)
        x=x+b.drop_path2(b.gamma_2*m.drop2(project(m.fc2,v,method)))
        if i==5:
            x=model.repair(x,0)
            first=x
        if i==11:
            x=model.repair(x,1)
            x,delta=model.memory(x,first,1)
    return model.suffix(x,r),delta

def run_cpu():
    from core import native,WEIGHTS,cm,C,H6,sha,SHA,write
    import time,os
    from pilot import Packed
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.random.default_generator.manual_seed(17)
    t0=time.monotonic()
    assert sha(WEIGHTS)==SHA['Official_CRM'] and sha(C/(H6+'.pt'))==SHA[H6]
    teacher,head=native.build_primus_official(WEIGHTS)
    model=cm.Loop(teacher,'6x2-IndepOddEven')
    model.load_state_dict(torch.load(C/(H6+'.pt'),map_location='cpu',weights_only=True))
    model.eval().requires_grad_(False)
    table=tables(model,4)
    x=torch.randn(2,1,32,32,32)
    pack=Packed(model).eval().requires_grad_(False)
    n=model.audit()['encoder']
    out=dict(input_shape=list(x.shape),torch=str(torch.__version__),synthetic=True,device_uuid=None,
             gpu_bytes=0,other_compute_pids=None,model_sha=SHA[H6],physical_encoder=n,branches={})
    def err(a,b):
        return float((a-b).float().norm()/b.float().norm().clamp_min(1.e-15))
    with torch.inference_mode():
        for dtype in (torch.float32,torch.bfloat16):
            with torch.autocast('cpu',dtype=torch.bfloat16,enabled=dtype==torch.bfloat16):
                full=model(x)
                p2=pack(x,'P2')
                for d in (0,6,10,12):
                    for frac in ((.20,) if not d else (.10,.15,.20)):
                        key=f'{dtype}_{d}_{frac:.2f}'
                        a,delta=encode(model,x,table,d,frac,'eff',dtype)
                        assert torch.isfinite(a).all() and a.shape==full.shape
                        row=dict(finite=True)
                        if d==0 or (d==6 and frac==.20):
                            target=full if d==0 else p2
                            row['relative_to_previous']=err(a,target)
                            assert row['relative_to_previous']<(.05 if dtype==torch.bfloat16 else .0001),row
                            row['shared_x_rel']=err(encode(model,x,table,d,frac,'shared_x',dtype)[0],target)
                        out['branches'][key]=row
    del pack
    model.requires_grad_(True)
    dy=torch.randn(1,64,864)
    def vjp(mode):
        model.zero_grad(set_to_none=True)
        xx=x[:1].clone().requires_grad_()
        a,_=encode(model,xx,table,10,.15,mode,torch.float32)
        (a*dy).mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        return [xx.grad]+[p.grad for p in model.parameters()]
    ref=vjp('eff')
    out['vjp_d10']={}
    for mode in ('cp_linear','regen'):
        obs=vjp(mode)
        assert all(torch.allclose(g,h,atol=2.e-6,rtol=.001) for g,h in zip(ref,obs))
        out['vjp_d10'][mode]=dict(max_abs=max(float((g-h).abs().max()) for g,h in zip(ref,obs)),arrays=len(obs))
        del obs
    assert not torch.cuda.is_initialized() and n==model.audit()['encoder']==96670080
    out.update(status='passed',wall_s=time.monotonic()-t0,source=sha(__file__),ops_sha=sha(Path(__file__).parent/'pilot2_ops.py'))
    write(Path(__file__).parent/'pilot2_core_cpu.json',out)
    print(out['vjp_d10'],out['wall_s'],{k:v for k,v in out['branches'].items() if len(v)>1})

if __name__=='__main__':
    assert sys.argv[1:]==['--cpu-only']
    run_cpu()
