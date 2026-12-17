"""Pilot-1A only. Never modifies the reference model, its files, or a trainer."""
from binding import HERE
from core import *
from timm.layers.pos_embed_sincos import build_rotary_pos_embed
from torch.utils.checkpoint import checkpoint
import copy
nn=torch.nn
D0=864
def grid(rope,n,device,center=False):
    assert rope.dim==48 and not rope.in_pixels and rope.grid_indexing=='ij'
    assert tuple(rope.ref_feat_shape)==(20,20,20)
    # timm multiplies (i+offset) by reference_size/current_size per axis.
    side=n//2 if center else n
    offset=(rope.grid_offset+.5)/2 if center else rope.grid_offset
    s,c=build_rotary_pos_embed([side]*3,dim=rope.dim,temperature=rope.temperature,in_pixels=False,
            grid_offset=offset,ref_feat_shape=rope.ref_feat_shape,grid_indexing='ij',device=device,dtype=torch.float32)
    return torch.cat((s,c),-1)

def octants(t,device):
    r=t//2
    return torch.arange(t**3,device=device).reshape(r,2,r,2,r,2).permute(0,2,4,1,3,5).reshape(-1,8)

def mean8(x):
    b,n,d=x.shape
    t=round(n**(1/3))
    assert t**3==n and not t%2
    r=t//2
    return x.reshape(b,r,2,r,2,r,2,d).mean((2,4,6)).reshape(b,-1,d)

def haar(y):
    b,h,n,d=y.shape
    r=round(n**(1/3))//2
    z=y.reshape(b,h,r,2,r,2,r,2,d)
    return (z-z.mean((3,5,7),keepdim=True)).reshape_as(y)

def gather(x,indices):
    return x.gather(1,indices[...,None].expand(-1,-1,x.size(-1)))

def select(h0,h1,ids,rho=.2):
    # No labels, no straight-through training of indices. Reuse one partition per CT.
    with torch.no_grad():
        h1=h1.float()
        change=torch.linalg.vector_norm(h1-h0.float(),dim=-1)/math.sqrt(h1.shape[-1])
        delta=change[:,ids].amax(2)
        var=(h1.square().mean(-1)[:,ids].mean(2)-mean8(h1).square().mean(-1)).clamp_min(0.)
        score=delta+var.sqrt()
        num=round(score.shape[1]*rho)
        assert 0<num<score.shape[1]
        order=torch.argsort(score,descending=True,stable=True)
        fine=ids[order[:,:num]].flatten(1)
        return order[:,num:],fine

def plan(h0,h1,ids,center,rope,rho=.2):
    coarse,fine=select(h0,h1,ids,rho)
    rot=torch.cat((center[coarse],rope[fine]),dim=1).unsqueeze(1)
    return coarse,fine,rot

def shorten(x,layout):
    if layout is None:return mean8(x)
    coarse,fine,_=layout
    return torch.cat((gather(mean8(x),coarse),gather(x,fine)),1)

def pad80(q,k,v,ncoarse,mass):
    # Keep q and k intact. Use explicit 1/sqrt(72) on the 80-wide kernel.
    q80=F.pad(q,(0,8))
    k80=F.pad(k,(0,8))
    q80[...,72]=math.sqrt(72.)*math.log(8.) if mass else 0.
    k80[:,:,:ncoarse,72]=1.
    return q80,k80,F.pad(v,(0,8))

def attend80(q,k,v,ncoarse,mass):
    return F.scaled_dot_product_attention(*pad80(q,k,v,ncoarse,mass),scale=72**-.5)[...,:72]

def project(x,c,a,bs,bias,how,remat):
    dims=[b.shape[0] for b in bs]
    def branch(t):
        u=F.linear(t,a)
        if how=='diag' and len(bs)>1:
            return F.linear(u,torch.block_diag(*bs)).split(dims,-1)
        return tuple(F.linear(w,b) for b,w in zip(bs,u.split([b.shape[1] for b in bs],-1)))
    if how=='serial':
        return tuple(torch.add(F.linear(x,cc,bb),F.linear(F.linear(x,aa),mat))
                     for cc,aa,mat,bb in zip(c.split(dims),a.split([b.shape[1] for b in bs]),bs,bias))
    if len(bias)==1:
        off=bias[0]
    elif all(e is None for e in bias):
        off=None
    else:
        off=torch.cat([x.new_zeros(d) if bi is None else bi for bi,d in zip(bias,dims)])
    main=F.linear(x,c,off).split(dims,-1)
    extra=checkpoint(branch,x,use_reentrant=False,preserve_rng_state=False) if remat else branch(x)
    return tuple(torch.add(t,u) for t,u in zip(main,extra))

def as_heads(x):
    return x.reshape(*x.shape[:2],-1,72).transpose(1,2)

def restore(y):
    return y.transpose(1,2).reshape(y.size(0),y.size(2),-1)

def permute_heads(net,skip):
    """Physical row/column permutation on a private copy; never gather heads at run time."""
    with torch.no_grad():
        for j in range(6):
            retire=skip[j]
            heads=[i for i in range(12) if i not in retire]+list(retire)
            assert sorted(heads)==list(range(12))
            idx=torch.tensor([h*72+k for h in heads for k in range(72)],device=net.scale.device)
            for m in range(3):
                c=net.core[f'p{j}_{m}']
                c.copy_(c.index_select(0,idx))
            co=net.core[f'p{j}_3']
            co.copy_(co.index_select(1,idx))
            for i in (j,j+6):
                att=net.eva.blocks[2+i].attn
                for m in range(3):
                    b=net.b[f'p{i}_{m}']
                    b.copy_(b.index_select(0,idx))
                ao=net.a[f'p{i}_3']
                ao.copy_(ao.index_select(1,idx))
                for u in [att.q_proj.bias,att.v_proj.bias,att.norm.weight,att.norm.bias]:
                    u.copy_(u.index_select(0,idx))

class Packed(nn.Module):
    def __init__(self,original,skip=None):
        super().__init__()
        n=self.model=copy.deepcopy(original)
        assert n.width==6 and n.kind=='6x2-IndepOddEven'
        if skip is not None:permute_heads(n,skip)
        self.skip=skip
        self.active=12 if skip is None else 12-len(skip[0])
        # Only one copy of each shared C. A remains visit-specific and B stays factorized.
        for d,num in ((n.core,6),(n.a,12)):
            for i in range(num):
                for name,indices in [('qkv',(0,1,2)),('gx',(4,5))]:
                    old=[d.pop(f'p{i}_{k}') for k in indices]
                    d[f'p{i}_{name}']=nn.Parameter(torch.cat([w.detach() for w in old]),requires_grad=old[0].requires_grad)
        assert sum(t.numel() for t in n.parameters())==96670080
        for blk in n.eva.blocks:
            assert isinstance(blk.attn.k_norm,nn.Identity) and isinstance(blk.attn.q_norm,nn.Identity)
            assert isinstance(blk.attn.norm,nn.LayerNorm) and blk.attn.num_prefix_tokens==0
        self.tables={}

    def const(self,t,x):
        key=(t,str(x.device))
        if key not in self.tables:
            with torch.inference_mode(False),torch.no_grad():
                self.tables[key]=(grid(self.model.eva.rope,t,x.device,True),octants(t,x.device))
        return self.tables[key]

    def linears(self,i,x,part,how='skinny',remat=False,active=12):
        n=self.model
        att=n.eva.blocks[i+2].attn
        mlp=n.eva.blocks[i+2].mlp
        label='gx' if part=='gx' else 'qkv'
        u=n.core[f'p{i%6}_{label}']
        a=n.a[f'p{i}_{label}']
        if label=='gx':
            bias=[mlp.fc1_g.bias,mlp.fc1_x.bias]
            ks=[4,5]
        else:
            bias=[att.q_proj.bias,None,att.v_proj.bias]
            ks=[0,1,2]
            if part=='q':
                u,a,bias,ks=u[:864],a[:16],bias[:1],ks[:1]
            if part=='kv':
                u,a,bias,ks=u[864:],a[16:],bias[1:],ks[1:]
        bs=[n.b[f'p{i}_{m}'] for m in ks]
        if active!=12:
            assert part=='qkv'
            d=active*72
            u=torch.cat([t[:d] for t in u.split(864)])
            bs=[t[:d] for t in bs]
            bias=[v[:d] if v is not None else None for v in bias]
        return project(x,u,a,bs,bias,how,remat)

    def forward(self,ct,mode='P0',how='skinny',remat='',debug=None):
        n=self.model
        x,r=n.prefix(ct)
        h0=x
        t=ct.shape[-1]//8
        center,ids=self.const(t,x)
        saved={}
        split=None
        f=None
        a_only=remat=='ax' and self.training
        get=lambda i,z,part,h=12:self.linears(i,z,part,how,a_only,h)
        for i in range(12):
            j=i%6
            second=i>=6
            p1=mode.startswith('P1')
            p2=mode.startswith('P2')
            p3=mode.startswith('P3')
            short=second and (p1 or p2)
            blk=n.eva.blocks[i+2]
            att=blk.attn
            inp=blk.norm1(x)
            half=att.rotate_half
            if short:
                q,=get(i,inp,'q')
                k,v=get(i,shorten(inp,split),'kv')
            else:
                active=self.active if p3 and second else 12
                if remat=='qkv' and self.training:
                    q,k,v=checkpoint(lambda z,idx=i,h=active:get(idx,z,'qkv',h),inp,use_reentrant=False,preserve_rng_state=False)
                else:q,k,v=get(i,inp,'qkv',active)
            q0,k0,v=att.q_norm(as_heads(q)),att.k_norm(as_heads(k)),as_heads(v)
            if p2 and mode=='P2mix':
                if not second:
                    saved[j]=v
                else:
                    a,b,_=split
                    prev=gather(restore(saved.pop(j)),b)
                    v=torch.cat((v[:,:,:a.size(1)],torch.lerp(v[:,:,a.size(1):],as_heads(prev),.10)),2)
            if p3 and mode=='P3mix' and second:
                k0=torch.lerp(k0,saved[j][1],.10)
                v=torch.lerp(v,saved[j][2],.10)
            q=rope_one(q0,r,half,v.dtype)
            k=rope_one(k0,split[2] if short and p2 else center if short else r,half,v.dtype)
            if p2 and second and mode!='P2plain':
                y=attend80(q,k,v,split[0].shape[1],mode!='P2pad')
            else:y=F.scaled_dot_product_attention(q,k,v)
            if not second:
                if mode=='P1a':saved[j]=haar(y)
                if mode=='P1b' or debug is not None:
                    ck,cv=get(i,mean8(inp),'kv')
                    ck=rope_one(att.k_norm(as_heads(ck)),center,half,cv.dtype)
                    defect=y-F.scaled_dot_product_attention(q,ck,as_heads(cv))
                    if mode=='P1b':saved[j]=defect
                    if debug is not None:debug.first(j,y,defect,inp,k0,v)
                if p3:
                    skip_y=y[:,self.active:].contiguous()
                    saved[j]=(skip_y,k0[:,:self.active].contiguous(),v[:,:self.active].contiguous()) if mode=='P3mix' else (skip_y,)
            else:
                if mode in ('P1a','P1b'):y=y+saved.pop(j)
                if p3:y=torch.cat((y,saved.pop(j)[0]),dim=1)
                if debug is not None:
                    assert not short and not p3
                    ck,cv=get(i,mean8(inp),'kv')
                    ck=rope_one(att.k_norm(as_heads(ck)),center,half,cv.dtype)
                    defect=y-F.scaled_dot_product_attention(q,ck,as_heads(cv))
                    debug.second(j,defect,inp,k0,v,lambda z:get(i,z,'kv'))
            out=att.proj_drop(att.proj(att.norm(restore(y))))
            x=x+blk.drop_path1(blk.gamma_1*out)
            m=blk.mlp
            g,u=get(i,blk.norm2(x),'gx')
            y=m.drop2(m.fc2(m.norm(m.drop1(m.act(g)*u))))
            x=x+blk.drop_path2(blk.gamma_2*y)
            if j==5:
                x=n.repair(x,int(second))
                if not second:
                    f=x
                    if p2:split=plan(h0,x,ids,center,r)
                elif mode=='P0off':f=x
                else:f=n.memory(x,f,1)[0]
        assert not saved
        return n.suffix(f,r)
