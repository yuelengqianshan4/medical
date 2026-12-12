"""Stage A. Compute uncentered statistics on training CTs, solve weighted normal equations, audit on fixed unseen patients."""
from com_model import *
from folddata import *
import time, gc
from concurrent.futures import ThreadPoolExecutor

def top_left(y,k):
    if y.size(0)<=y.size(1):
        ev,v=torch.linalg.eigh(y@y.T)
        u=v[:,-k:]
    else:
        ev,v=torch.linalg.eigh(y.T@y)
        u=(y@v[:,-k:])/ev[-k:].clamp_min(1e-24).sqrt()
    return u.flip(1).contiguous(),ev.flip(0).clamp_min(0)

def solve_4x3(weights,hs,ls,r):
    factor=torch.linalg.cholesky(sum(hs))
    def center(ws):
        return torch.cholesky_solve(sum(w@h for w,h in zip(ws,hs)).T,factor).T.contiguous()
    c=center(weights)
    energy=[]
    for i in range(4):
        diff=[w-c for w in weights]
        ds=[d@l for d,l in zip(diff,ls)]
        pairs=[]
        for d,y in zip(diff,ds):
            u,ev=top_left(y,r)
            pairs.append((u.T@d,u))
        resid=[w-b@a for w,(a,b) in zip(weights,pairs)]
        energy.append(sum(float(((w-c)@l).square().sum()) for w,l in zip(resid,ls)))
        if i!=3: c=center(resid)
    assert math.isfinite(energy[-1]) and energy[-1]<=energy[0]*1.001
    return c,pairs,dict(als_squared_residual=energy)


def parallel_factors(hs):
    h0,h1=[g.double() for g in hs]
    chol=torch.linalg.cholesky(h0+h1)
    f0=h1@torch.cholesky_solve(torch.linalg.cholesky(h0),chol)
    f1=h0@torch.cholesky_solve(torch.linalg.cholesky(h1),chol)
    lp=torch.linalg.cholesky(f0@f0.T+f1@f1.T)
    return h0,h1,chol,lp

def solve_6x2(ws,factors,r,shared,m):
    h0,h1,chol,lp=factors
    w0,w1=[w.double() for w in ws]
    def center(a,b):
        return torch.cholesky_solve((a@h0+b@h1).T,chol).T.contiguous()
    delta=w1-w0
    k=r if shared else 2*r
    u,sq=top_left(delta@lp,k)
    fc2_err=0.
    if shared:
        c=center(w0,w1)
        left=[(u.T@(w-c),u) for w in [w0,w1]]
        if m==6:
            a=u.T@delta
            pairs=[(a,-.5*u),(a,.5*u)]
            new=center(w0-pairs[0][1]@a,w1-pairs[1][1]@a)
            fc2_err=max(float((new+b@a-c-u@old[0]).norm()/(c+u@old[0]).norm()) for (_,b),old in zip(pairs,left))
            assert fc2_err<1e-7,fc2_err
            c=new
        else:
            pairs=left
    else:
        # One-based components 2,4,... for loop 1 and 1,3,... for loop 2.
        even,odd=u[:,1::2],u[:,::2]
        pairs=[(even.T@delta,-even),(odd.T@delta,odd)]
        c=center(w0-pairs[0][1]@pairs[0][0],w1-pairs[1][1]@pairs[1][0])
    obj=sum(float(((w-c-b@a)@torch.linalg.cholesky(h)).square().sum())
            for w,h,(a,b) in zip([w0,w1],[h0,h1],pairs))
    tail=float(sq[k:].sum())
    gap=abs(obj-tail)/max(float(sq.sum()),1.e-20)
    assert math.isfinite(gap) and gap<1.e-7,(gap,obj,tail)
    return c,pairs,dict(effective_rank=k,weighted_residual=obj,spectral_tail=tail,relative_gap=gap,fc2_left_equiv_rel=fc2_err)

def balance(pairs,shared):
    # RMS over the two independent sides for SharedLarge. Independent pairs use their own norms.
    out=[]
    for group in ([pairs] if shared else [[p] for p in pairs]):
        aa=torch.stack([a.double().square().sum(1) for a,b in group]).mean(0).sqrt()
        bb=torch.stack([b.double().square().sum(0) for a,b in group]).mean(0).sqrt()
        assert min(aa.min(),bb.min())>1.e-12
        s=(bb/aa).sqrt()
        out.extend([((a.double()*s[:,None]).float(),(b.double()/s).float()) for a,b in group])
    rel=max(float((b@a-bo.float()@ao.float()).norm()/(bo.float()@ao.float()).norm()) for (a,b),(ao,bo) in zip(out,pairs))
    def mismatch(group):
        aa=torch.stack([a.double().square().sum(1) for a,b in group]).mean(0).sqrt()
        bb=torch.stack([b.double().square().sum(0) for a,b in group]).mean(0).sqrt()
        return float((aa/bb-1).abs().max())
    err=mismatch(out) if shared else max(mismatch([p]) for p in out)
    assert rel<1e-6 and err<1e-6,(rel,err)
    return out,rel,err

@torch.no_grad()
def init_tables(teacher,net,h,l,check):
    audits=[]
    rng=torch.Generator().manual_seed(17)
    for j in range(net.width):
        ids=list(range(j,12,net.width))
        cached={}
        for m,path in enumerate(MATS):
            check()
            ws=[teacher.eva.blocks[i+2].get_submodule(path).weight for i in ids]
            keys=[(i,MOM[m]) for i in ids]
            hs=[h[k] for k in keys]
            if len(ids)==2:
                if MOM[m] not in cached:cached[MOM[m]]=parallel_factors(hs)
                c,old,diag=solve_6x2(ws,cached[MOM[m]],net.ranks[m],net.shared,m)
            else:
                c,old,diag=solve_4x3(ws,hs,[l[k] for k in keys],net.ranks[m])
            center=c.float()
            pairs,product_error,rank_error=balance(old,net.shared)
            if net.shared:
                side=0 if m==6 else 1
                assert torch.equal(pairs[0][side],pairs[1][side])
            test=torch.randn((17,center.size(1)),generator=rng)
            rel=[]
            for i,(a,b),(ao,bo) in zip(ids,pairs,old):
                mod=net.eva.blocks[i+2].get_submodule(path)
                for p,src in zip(mod.pieces(),(center,a,b)):p.copy_(src)
                ref=F.linear(test,(c+bo@ao).float(),mod.bias)
                err=(mod(test)-ref).norm()/ref.norm()
                assert err<1.e-5,(m,j,err)
                rel.append(float(err))
            audits.append(dict(slot=j,projection=path,max_relative_error=max(rel),balance_product_rel=product_error,rank_l2_rel=rank_error,**diag))
        print('fold',net.kind,j+1,'/',net.width,flush=True)
    return audits

def amp():
    return torch.autocast('cuda',dtype=torch.bfloat16)
def stats(xs):
    count=sum(x.size(0)*x.size(1) for x in xs)
    s,q=0.,0.
    for x in xs:
        v=x.float()
        s=s+v.sum((0,1))
        q=q+v.square().sum((0,1))
    mu=s/count
    return mu,(q/count-mu.square()).clamp_min(1.e-12).sqrt()

def moments(t,by,cal,check):
    acc={}
    hooks=[]
    for i,block in enumerate(t.eva.blocks[2:14]):
        for m in [0,3,4,6]:
            def hook(mod,ins,key=(i,MOM[m])):
                with torch.autocast('cuda',enabled=False):
                    x=ins[0].flatten(0,1).float()
                    if key in acc:acc[key].addmm_(x.T,x)
                    else:acc[key]=x.T@x
            hooks.append(block.get_submodule(MATS[m]).register_forward_pre_hook(hook))
    prefixes=[]
    taps={i:[] for i in (5,7,9,13)}
    try:
        with ThreadPoolExecutor(4) as ex, amp():
            jobs=[ex.submit(batch,by,cal[j:j+4],192) for j in range(0,len(cal),4)]
            for i,job in enumerate(jobs):
                check()
                x,r=t.prefix(job.result().cuda())
                assert x.shape==(4,24**3,864)
                prefixes.append((x,r))
                for j in range(2,14):
                    x=t.eva.blocks[j](x,rope=r)
                    if j in taps:taps[j].append(x)
                if i%4==3: print('moments',4*(i+1),flush=True)
    finally:
        for hook in hooks:hook.remove()
    assert len(acc)==48
    h,l={},{}
    for key,v in acc.items():
        v=v/(96*24**3)
        v.diagonal().add_(.001*v.diagonal().mean())
        h[key]=v.cpu()
        l[key]=torch.linalg.cholesky(h[key])
    return h,l,prefixes,{k:stats(v) for k,v in taps.items()}

def repair(net,prefixes,targets,check):
    traces=[]
    xs=prefixes
    for k in range(net.loops):
        check()
        j=1+(k+1)*net.width
        with amp():xs=[(net.phase(x,r,k),r) for x,r in xs]
        mu,std=stats([x for x,r in xs])
        m,s=targets[j]
        scale=s/std.clamp_min(1e-6)
        net.scale[k].copy_(scale)
        net.offset[k].copy_(m-scale*mu)
        xs=[(net.repair(x,k),r) for x,r in xs]
        new=stats([x for x,r in xs])[1]
        err=float((new/s-1).abs().max())
        assert err<.01 and torch.isfinite(net.offset[k]).all(),(k,err)
        traces.append(dict(block=j,max_channel_std_relative_error=err,scale_min=float(scale.min()),scale_max=float(scale.max())))
    return traces

@torch.no_grad()
def measure(net,head,cts,check):
    result=[]
    with amp():
        for x in cts:
            check()
            tokens=net(x)
            result.append(F.normalize(head(tokens).float(),dim=1))
    res=torch.cat(result)
    assert torch.isfinite(res).all()
    return res

def summarize(by,hold,scores):
    values=np.asarray(scores)
    return dict(pool_mean=float(values.mean()),pool_median=float(np.median(values)),p10=float(np.quantile(values,.10)),
                organ_median={org:float(np.median([s for c,s in zip(hold,scores) if by[c]['task']==org])) for org in ORG},
                per_patient=dict(zip(hold,scores)))

def model_path(kind):return OUT/'checkpoints'/(kind+'.pt')
def load_fold(base,kind):
    net=Loop(base,kind)
    net.load_state_dict(torch.load(model_path(kind),map_location='cpu',weights_only=True),strict=True)
    return net
def testset(by,hold,sz,t,head,check):
    cts=[batch(by,hold[i:i+4],sz).cuda() for i in range(0,24,4)]
    return cts,measure(t,head,cts,check)

@torch.no_grad()
def fold(base,t,head,by,hold,cal,check):
    start=time.monotonic()
    ranking='max mean of paired 160 and 192 cosine, then higher minimum p10, budget compliant only'
    info=dict(status='running',selector=ranking,calibration=cal,holdout=hold,excluded_previous=sorted(PREVIOUS),
              phase='R2',dtype='BF16 amp, FP32 moments, FP64 parallel sum, FP32 4x3 ALS',ridge=.001,als_updates={'4x3':3,'6x2':0},teacher_sha=sha(e1_models.foundation.WEIGHTS),
              cpu_test=sha(OUT/'unit_tests.json'),candidates={},sharedLarge='left B shared except fc2 right A shared, sign +1',
              independent='disjoint even negative and odd positive, harmonic covariance rank 2r',
              balance='per-rank L2, RMS over 2 unshared factors',organ_equal=True,seg_cap_6x2=97900000)
    h,l,prefixes,targets=moments(t,by,cal,check)
    tests={sz:testset(by,hold,sz,t,head,check) for sz in (160,192)}
    for kind in ('6x2-SharedLarge','6x2-IndepOddEven','4x3'):
        check()
        net=Loop(base,kind)
        audit=net.audit()
        audit['solver']=init_tables(base,net,h,l,check)
        net.cuda()
        audit['repair']=repair(net,prefixes,targets,check)
        for sz,(cts,gold) in tests.items():
            v=(measure(net,head,cts,check)*gold).sum(1)
            audit[str(sz)]=summarize(by,hold,v.tolist())
        audit['mean_both']=.5*(audit['160']['pool_mean']+audit['192']['pool_mean'])
        if audit['seg']<=97900000:
            p=model_path(kind)
            tmp=p.with_suffix('.tmp')
            torch.save(net.cpu().state_dict(),tmp)
            tmp.replace(p)
            audit['checkpoint_sha256']=sha(p)
        info['candidates'][kind]=audit
        print('SCORES',kind,audit['160']['pool_mean'],audit['192']['pool_mean'],flush=True)
        write('stage_a_progress.json',info)
        del net
        gc.collect()
    pool={k:v for k,v in info['candidates'].items() if k.startswith('6x2-') and v['seg']<=97900000}
    assert len(pool)==2
    winner=max(pool,key=lambda k:(pool[k]['mean_both'],min(pool[k][str(sz)]['p10'] for sz in [160,192])))
    info.update(selected_6x2=winner,status='complete',duration_s=time.monotonic()-start,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    write('stage_a_folding_audit.json',info)
    print('STAGE A SELECTED',winner,info['duration_s'],flush=True)
    return info
