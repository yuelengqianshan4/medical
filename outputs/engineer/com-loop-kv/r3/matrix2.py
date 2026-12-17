"""Pilot-2 mixed-KV encoder. Unmodified CPU reference in pilot2_core.py."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'r2'))
from pilot import grid,octants,plan,shorten,as_heads,restore,attend80,rope_one
from layout_select import compact, rows
from pilot2_ops import linear_eff,remat,Regen
import torch
import torch.nn.functional as F

def project(layer,x,method):
    c,a,b=layer.pieces()
    assert layer.original is None and layer.sign==1
    if method=='shared_x':
        return layer(x)
    if method in ('eff','mlp'):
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

def encode(model,ct,table,depth=6,rho=.20,method='eff',dtype=torch.bfloat16,indices=True):
    """depth counts shortened blocks, not the length of the encoder. Keep full Q."""
    assert model.kind=='6x2-IndepOddEven' and depth in (0,6,10,12) and rho in (.10,.15,.20)
    center,idx=table
    x,r=model.prefix(ct)
    h0=x
    layout=None
    for i in range(12):
        b=model.eva.blocks[i+2]
        att=b.attn
        if (i==12-depth and depth>6) or (i==6 and depth):
            # D12 has no earlier visit. Equal inputs make the score spatial std alone.
            layout=plan(h0,x,idx,center,r,rho)
            if indices:
                ci=rows(layout[0],idx.shape[0])
                fi=rows(layout[1],idx.shape[0]*8)
        z=b.norm1(x)
        q_in=z.to(dtype)
        kv_in=(compact(z,ci,fi) if indices else shorten(z,layout)).to(dtype) if layout is not None else q_in
        qt='shared_x' if method=='mlp' else method
        q=att.q_norm(as_heads(project(att.q_proj,q_in,qt)))
        k=att.k_norm(as_heads(project(att.k_proj,kv_in,qt)))
        v=as_heads(project(att.v_proj,kv_in,qt))
        q=rope_one(q,r,att.rotate_half,v.dtype)
        k=rope_one(k,r if layout is None else layout[2],att.rotate_half,v.dtype)
        if layout is None:
            y=F.scaled_dot_product_attention(q,k,v)
        else:y=attend80(q,k,v,layout[0].shape[1],True)
        y=project(att.proj,att.norm(restore(y)).to(dtype),qt)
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

