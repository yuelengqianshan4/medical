import os, sys
assert os.environ['CUDA_VISIBLE_DEVICES']==''
from fold import *
import viewcache, aligncom, benchmark
from safetensors import safe_open
def tests():
    assert not torch.cuda.is_available()
    torch.manual_seed(17)
    by,hold,cal=split()
    status=dict(seed=17,cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],torch=str(torch.__version__),
                holdout=hold,cal=cal,patients=len(by),factorization={})
    t=official()
    head=Head()
    with safe_open(str(e1_models.foundation.WEIGHTS),framework='pt',device='cpu') as f:
        for i,b in enumerate(t.eva.blocks):
            for k,p in b.state_dict().items():
                assert torch.equal(p,f.get_tensor(f'image_encoder.backbone.eva.blocks.{i}.{k}'))
    x=batch(by,cal[:1],32)
    x=torch.randn_like(x)
    with torch.no_grad(): y=t(x)
    assert y.shape==(1,64,864) and head(y).shape==(1,768)
    for kind in RANKS:
        net=Loop(t,kind)
        facts=net.audit()
        if kind=='4x3':assert facts['seg']==86209083
        elif kind=='6x2-SharedLarge':assert facts['seg']==97868763
        else:assert facts['seg']==97875675
        with torch.no_grad():
            errs=[]
            for i in range(12):
                for m,p in enumerate(MATS):
                    mod=net.eva.blocks[i+2].get_submodule(p)
                    c,a,b=mod.pieces()
                    c.copy_(t.eva.blocks[i+2].get_submodule(p).weight)
                    a.normal_(std=.02)
                    b.normal_(std=.02)
                    u=torch.randn(5,c.size(1))
                    ref=F.linear(u,c+mod.sign*(b@a),mod.bias)
                    errs.append(float((ref-mod(u)).norm()/ref.norm()))
            assert len(errs)==84 and max(errs)<1.e-5
        if kind.startswith('6x2-'):
            g=g16_init(t,net)
            torch.testing.assert_close(g(x),y,rtol=1.e-4,atol=1.e-4)
            assert [sum(p.numel() for p in group) for group in g.groups()]==[sum(p.numel() for p in group) for group in net.groups()]
            del g
        out=head(net(x))
        out.square().mean().backward()
        ad,core=net.groups()
        assert all(p.grad is None for p in core)
        missing=[k for k,p in net.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing,missing
        assert all(p.grad.isfinite().all() for p in ad)
        assert net.memory.U.weight.grad.norm()>0 and all(d.count_nonzero()==0 for d in net.deltas)
        status['factorization'][kind]=dict(seg=facts['seg'],unique_storage_bytes=facts['storage_bytes'],max_rel=max(errs),n=84,gate_grad=float(net.memory.U.weight.grad.norm()))
        print('factorized',kind,status['factorization'][kind],flush=True)
        del net,out,ad,core
    for shared,n in [(True,2),(False,2),(False,3)]:
        for o,d in [(42,19),(19,42)]:
            w=[torch.randn(o,d) for i in range(n)]
            h=[torch.randn(d,2*d) for i in range(n)]
            h=[a@a.T+.01*torch.eye(d) for a in h]
            assert (h[0]@h[1]-h[1]@h[0]).norm()>1.
            l=list(map(torch.linalg.cholesky,h))
            if n==2:
                f=parallel_factors(h)
                c,old,diag=solve_6x2(w,f,7,shared,6 if d>o else 4)
                k=7 if shared else 14
                assert diag['effective_rank']==k
                spectra=torch.linalg.svdvals((w[1].double()-w[0].double())@f[-1])
                assert abs(float(spectra[k:].square().sum())-diag['weighted_residual'])<1.e-5
            else:
                c,old,diag=solve_4x3(w,h,l,7)
            pairs,rel,err=balance(old,shared)
            for (a,b),(ao,bo) in zip(pairs,old):
                assert float((b@a-bo.float()@ao.float()).norm()/(bo.float()@ao.float()).norm())<1e-6
    locked=viewcache._receipt(OUT)
    assert locked["cache_sha256"]=="a723a558814e2fb7e176c5a9dccda79d6b0e80e7767b67afe944645b66d84a34"
    assert locked['inputs']['holdout']==sorted(hold)
    status.update(phase='R2',parallel_noncommuting=True,svd_tail=True,rank_balance=True,b1_sha=locked['cache_sha256'],als=True,teacher_equal_16=True,g16_identity=True,viewcache=viewcache.cpu_test(list(by.values()),hold),
                  alignment=aligncom.cpu_test(),benchmark=benchmark.cpu_test(),status='passed',
                  code={p.name:sha(p) for p in sorted(HERE.iterdir()) if p.suffix in ['.py','.sh']})
    assert not torch.cuda.is_initialized()
    write('unit_tests.json',status)
    print('CPU PASS',status['code'],flush=True)
if __name__=='__main__':tests()
