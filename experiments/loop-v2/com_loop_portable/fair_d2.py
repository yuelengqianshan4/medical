"""CPU-only Stage D2-v2. One registered pair operator, called from both visits."""
import copy
import hashlib
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from run_staged_moats import (EXPECTED_SHA, build_primus_official, load_nodules,
                              save_json, top_left, verify_sha)

ROOT = Path(os.environ['DATA'])
D = Path(os.environ['D'])
NAMES = ['Naive_Uniform_Mean', 'Shared_Factor_Ceiling',
         'LLM_AttentionHeavy_OddEven', 'CoM_Fold_MLP_Tilted_OddEven']
RANKS = {
    '3d': [(0,)*7, (21,21,43,43,50,50,76), (56,56,47,47,18,18,16), (16,16,32,32,32,32,48)],
    '2d': [(0,)*6, (21,21,43,43,80,80), (64,64,54,54,24,16), (16,16,32,32,48,48)]
}


def parallel_factors(hs):
    h0,h1=[g.double() for g in hs]
    chol=torch.linalg.cholesky(h0+h1)
    f0=h1@torch.cholesky_solve(torch.linalg.cholesky(h0),chol)
    f1=h0@torch.cholesky_solve(torch.linalg.cholesky(h1),chol)
    lp=torch.linalg.cholesky(f0@f0.T+f1@f1.T)
    return h0,h1,chol,lp


def param(t):
    return nn.Parameter(t.float().contiguous().clone(), requires_grad=False)


class Pair(nn.Module):
    def __init__(self, c, aa, bb):
        super().__init__()
        self.C = param(c)
        self.A = nn.ParameterList([param(x) for x in aa])
        self.B = nn.ParameterList([param(x) for x in bb])
        self.calls = [0, 0]

    def forward(self, x, k, bias):
        self.calls[k] += 1
        y = F.linear(x, self.C, bias)
        if self.A:
            y = y + F.linear(F.linear(x, self.A[k % len(self.A)]), self.B[k % len(self.B)])
        return y


class Visit(nn.Module):
    def __init__(self, owner, k, bias):
        super().__init__()
        # Parent owns the only registered copy. This wrapper owns only its bias.
        object.__setattr__(self, 'op', owner)
        self.k, self.bias = k, bias

    def forward(self, x):
        return self.op(x, self.k, self.bias)


def count(model):
    params = list(model.parameters())
    n = sum(p.numel() for p in params)
    storage = {p.untyped_storage().data_ptr(): p.untyped_storage().nbytes() for p in params}
    assert len(storage) == len(params) and sum(storage.values()) == 4*n
    assert n == sum(p.numel() for _, p in model.named_parameters(remove_duplicate=False))
    return n


def solve(w0, w1, factors, ranks):
    h0,h1,chol,lp = factors
    w0,w1 = w0.double(), w1.double()
    def center(x,y):
        return torch.cholesky_solve((x@h0+y@h1).T, chol).T
    delta = w1 - w0
    u,sq = top_left(delta @ lp, max(128, 2*max(ranks)))
    energy = {str(k):float(sq[:k].sum()/sq.sum()) for k in (16,32,48,64,96,128)}
    result = [Pair((w0+w1)/2, [], [])]
    for i,r in enumerate(ranks[1:],1):
        if i == 1:
            v = u[:,:r]
            if w0.size(0) >= w0.size(1):
                c = center(w0,w1)
                aa,bb = [v.T@(w-c) for w in (w0,w1)], [v]
            else:
                aa,bb = [v.T@delta], [-.5*v,.5*v]
                c = center(w0-bb[0]@aa[0],w1-bb[1]@aa[0])
        else:
            even,odd = u[:,1:2*r:2],u[:,:2*r:2]
            aa,bb = [even.T@delta,odd.T@delta],[-even,odd]
            c = center(w0-bb[0]@aa[0],w1-bb[1]@aa[1])
        result.append(Pair(c,aa,bb))
    # Audit the actual factorized FP32 path on independent synthetic inputs.
    test = torch.randn(4,w0.size(1))
    errors = []
    for op in result:
        for k in range(2):
            ref = op.C if not op.A else op.C + op.B[k%len(op.B)]@op.A[k%len(op.A)]
            target = F.linear(test,ref)
            errors.append(float((op(test,k,None)-target).norm()/target.norm()))
        op.calls = [0,0]
    assert max(errors)<1.e-5
    return result,energy,max(errors)


class Three(nn.Module):
    width, dim, batch, nrepair = 6,864,4,16
    paths = ('attn.q_proj','attn.k_proj','attn.v_proj','attn.proj','mlp.fc1_g','mlp.fc1_x','mlp.fc2')
    slots = (0,0,0,1,2,2,3)

    def __init__(self):
        super().__init__()
        w = ROOT.parent/'weights/model.safetensors'
        verify_sha(w,EXPECTED_SHA['Official_S0'])
        self.enc,self.head = build_primus_official(w)

    def block(self,j):
        return self.enc.eva.blocks[j+2]

    def prefix(self,x):
        return self.enc.prefix(x)

    def loop(self,x,rope,k):
        for j in range(self.width):
            x = self.block(j+k*self.width)(x,rope=rope)
        return x

    def finish(self,x,rope):
        t = self.enc.suffix(x,rope)
        return F.normalize(t,dim=-1), F.normalize(self.head(t),dim=-1)


def prepare3():
    p = ROOT/'datasets/nodulemnist3d.npz'
    verify_sha(p,EXPECTED_SHA['nodule'])
    raw = load_nodules(p)
    def make(part,n):
        x = raw[part][0][:n,None].float()/127.5-1
        return F.interpolate(x,size=(96,)*3,mode='trilinear',align_corners=False)
    model = Three().eval()
    return model,make('train',48),make('val',32),None,dict(
        model='3D COLIPRI CRM PrimusV1-M 2+6x2+2 incl VLM head',input='NoduleMNIST3D 96^3',
        checkpoint_sha256=EXPECTED_SHA['Official_S0'],data_sha256=EXPECTED_SHA['nodule'],
        selection='first 48 train for moments, first 16 train for REPAIR, first 32 validation for fidelity',
        vlm_head_parameters=count(model.head))


def moments(model,xs):
    sums,hooks = {},[]
    for j in range(2*model.width):
        for slot in range(4):
            path = model.paths[model.slots.index(slot)]
            def collect(m,inp,key=(j,slot)):
                z = inp[0].reshape(-1,inp[0].shape[-1]).float()
                if key not in sums:
                    sums[key] = z.T @ z
                else:
                    sums[key].addmm_(z.T,z)
            hooks.append(model.block(j).get_submodule(path).register_forward_pre_hook(collect))
    for x,rope in xs:
        model.loop(model.loop(x,rope,0),rope,1)
    for h in hooks:
        h.remove()
    n = sum(x.numel()//x.size(-1) for x,_ in xs)
    for g in sums.values():
        g.div_(n)
        g.diagonal().add_(.001*g.diagonal().mean())
    return sums


def prefixes(model,images):
    return [model.prefix(x) for x in images.split(model.batch)]


def fit(model,train):
    outputs = []
    for k in range(2):
        train = [(model.loop(x,r,k),r) for x,r in train]
        z = torch.cat([x for x,_ in train]).flatten(0,1)
        outputs.append(torch.std_mean(z,dim=0))
    return outputs


def repair(model,train,ref):
    model.scales = nn.ParameterList()
    model.offsets = nn.ParameterList()
    for k in range(2):
        train = [(model.loop(x,r,k),r) for x,r in train]
        std,mean = torch.std_mean(torch.cat([x for x,_ in train]).flatten(0,1),dim=0)
        scale = ref[k][0].clamp_min(1e-6)/std.clamp_min(1e-6)
        off = ref[k][1]-mean*scale
        model.scales.append(param(scale))
        model.offsets.append(param(off))
        if k == 0:
            train = [(x*scale+off,r) for x,r in train]


def evaluate(model,batches,reference=None,endpoint=None):
    tokens,embeds = [],[]
    for x,rope in batches:
        for k in range(2):
            x = model.loop(x,rope,k)
            if hasattr(model,'scales'):
                x = x*model.scales[k]+model.offsets[k]
        tok,emb = model.finish(x,rope)
        tokens.append(tok)
        embeds.append(emb)
    t,z = torch.cat(tokens),torch.cat(embeds)
    assert torch.isfinite(t).all() and torch.isfinite(z).all()
    ref_t,ref_z = (t,z) if reference is None else reference
    out = dict(unique_physical_parameters=count(model),
               dense_cos=float((t*ref_t).sum(-1).mean()),pooled_cos=float((z*ref_z).sum(-1).mean()))
    if endpoint:
        out.update(endpoint(z,ref_z))
    return out,(t,z)


@torch.no_grad()
def run(dim):
    start = time.time()
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.manual_seed(17)
    if dim=='3d':
        teacher,train,test,endpoint,info = prepare3()
    else:
        from native_clip_d2 import prepare2
        teacher,train,test,endpoint,info = prepare2()
    print('start',dim,train.shape,test.shape,flush=True)
    ranks = RANKS[dim]
    width = teacher.width
    cal = prefixes(teacher,train)
    val = prefixes(teacher,test)
    subset = cal[:teacher.nrepair//teacher.batch]
    moments_by_input = moments(teacher,cal)
    reference_stats = fit(teacher,subset)
    base,ref = evaluate(teacher,val,endpoint=endpoint)
    print('teacher',base,round(time.time()-start),flush=True)
    ops = [dict() for _ in ranks]
    spectrum = {}
    max_err,removed = 0.,0
    for j in range(width):
        saved = {}
        for m,path in enumerate(teacher.paths):
            slot = teacher.slots[m]
            if slot not in saved:
                saved[slot] = parallel_factors([moments_by_input.pop((j+k*width,slot)) for k in (0,1)])
            ws = [teacher.block(j+k*width).get_submodule(path).weight for k in (0,1)]
            pairs,energy,err = solve(*ws,saved[slot],[row[m] for row in ranks])
            max_err = max(max_err,err)
            removed += ws[0].numel()
            spectrum.setdefault(path,[]).append(energy)
            for table,op in zip(ops,pairs):
                table[j,path] = op
        print('solved',j,round(time.time()-start),flush=True)
    info.update(teacher=base,train_moments=len(train),repair_samples=teacher.nrepair,eval_count=len(test),
                projection_order=teacher.paths,full_spectrum_retention={p:{k:sum(r[k] for r in rows)/width
                    for k in rows[0]} for p,rows in spectrum.items()}, max_factorized_rel_error=max_err,variants={})
    for idx,(name,table) in enumerate(zip(NAMES,ops)):
        net = copy.deepcopy(teacher)
        net.cores = nn.ModuleList(table.values())
        for (j,path),core in table.items():
            for k in range(2):
                block = net.block(j+width*k)
                leaf = block.get_submodule(path)
                parent,attr = path.rsplit('.',1)
                setattr(block.get_submodule(parent),attr,Visit(core,k,leaf.bias))
        net.eval()
        pre,_ = evaluate(net,val,ref,endpoint)
        assert all(p.calls==[len(val)]*2 for p in net.cores)
        repair(net,subset,reference_stats)
        post,_ = evaluate(net,val,ref,endpoint)
        assert all(p.calls==[2*len(val)+len(subset)]*2 for p in net.cores)
        n = pre['unique_physical_parameters']
        extra = n - count(teacher) + removed
        assert extra==(0 if idx==0 else {'3d':6248448,'2d':5160960}[dim]),extra
        assert post['unique_physical_parameters']==n+4*teacher.dim
        info['variants'][name]=dict(ranks=ranks[idx],unique_adapter_parameters=extra,
            unique_C_matrices=len(net.cores),unique_C_parameters=removed,
            unique_A_matrices=sum(len(p.A) for p in net.cores),unique_B_matrices=sum(len(p.B) for p in net.cores),
            calls_per_C_per_visit=net.cores[0].calls,pre_repair=pre,post_repair=post)
        print(name,n,pre['pooled_cos'],post['pooled_cos'],round(time.time()-start),flush=True)
        del net
    info.update(status='complete',elapsed_s=time.time()-start,
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save_json(D/(dim+'.json'),info)


if __name__=='__main__':
    run(sys.argv[1])
