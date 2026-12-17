"""Standalone torch operators. No data, system calls, startup or CUDA init on import."""
import torch
from torch.nn import functional as F

def resize_tables(net,ranks,paths):
    assert len(ranks)==net.width*7 and not net.shared
    for i,b in enumerate(net.eva.blocks[2:14]):
        for j,path in enumerate(paths):
            t=b.get_submodule(path)
            r=ranks[(i%net.width)*7+j]
            assert 4<=r<=432 and t.akey==t.bkey==f'p{i}_{j}'
            if r!=t.r:
                t.r=r
                net.a[t.akey]=torch.nn.Parameter(t.bias.new_zeros(r,t.in_features) if t.bias is not None else net.a[t.akey].new_zeros(r,t.in_features))
                net.b[t.bkey]=torch.nn.Parameter(net.b[t.bkey].new_zeros(t.out_features,r))
            c,a,bm=t.pieces()
            assert a.shape==(r,t.in_features) and bm.shape==(t.out_features,r)
    net.slot_ranks=tuple(ranks)

def logits(q,k):
    with torch.autocast(q.device.type,enabled=False):
        return ((q.float()@k.float().transpose(-1,-2))*q.shape[-1]**-.5).log_softmax(-1)

def pool_logp(head,tokens):
    z=F.linear(tokens,head.proj_w,head.proj_b)
    h=head.pool
    w=h.in_proj_weight.chunk(3)
    b=h.in_proj_bias.chunk(3)
    def split(t):return t.view(t.size(0),t.size(1),h.num_heads,-1).transpose(1,2)
    q=split(F.linear(z.mean(1,keepdim=True),w[0],b[0]))
    k=split(F.linear(z,w[1],b[1]))
    return logits(q,k).squeeze(-2)

def indices(logp,n=32):
    return logp.detach().amax(1).argsort(dim=-1,descending=True,stable=True)[:,:n]

def relation(q,k,idx):
    rows=idx[:,None,:,None].expand(-1,q.shape[1],-1,q.shape[-1])
    return logits(q.gather(2,rows),k)

def kl(logt,logs):
    assert logt.shape==logs.shape and logs.dtype==torch.float32
    a=logt.detach()
    # For normalized rows, adding sum(Q-P)=0 yields a stable generalized KL.
    # expm1(d)-d prevents cancellation near P=Q. Keep the ordinary KL derivative
    # w.r.t. student log probabilities, with no extra gradient graph for the value.
    with torch.no_grad():
        d=logs-a
        p=a.exp()
        local=p*(torch.expm1(d.clamp(max=.25))-d)
        value=torch.where(d<=.25,local,logs.exp()-p-p*d).sum(-1).mean()
    return value-(p*(logs-logs.detach())).sum(-1).mean()

def odd_even(ws,h0,h1,chol,u):
    w0,w1=(w.double() for w in ws)
    d=w1-w0
    even,odd=u[:,1::2],u[:,::2]
    pairs=[(even.T@d,-even),(odd.T@d,odd)]
    rhs=sum((w-b@a)@h for w,(a,b),h in zip((w0,w1),pairs,(h0,h1)))
    return torch.cholesky_solve(rhs.T,chol).T.contiguous(),pairs

def scale_audit(terms,params):
    # Probe only the chosen adapter tensors. No .grad accumulation and no clipping.
    v=[]
    for loss in terms:
        g=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
        v.append(torch.cat([(t if t is not None else torch.zeros_like(p)).detach().float().reshape(-1) for t,p in zip(g,params)]))
    assert all(torch.isfinite(t).all() for t in v)
    return dict(norms=[float(x.norm()) for x in v],
        cosine_to_base=[float(F.cosine_similarity(v[0],x,dim=0)) for x in v[1:]],
        relative=float((v[1]+v[2]).norm()/v[0].norm().clamp_min(1e-20)))

