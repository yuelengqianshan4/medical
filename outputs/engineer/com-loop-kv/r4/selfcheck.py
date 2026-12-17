"""Synthetic CPU only. Does not read weights, training data, GPU status or locks."""
import os,sys,math,types,copy,time,subprocess
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and __debug__
# Never let even a dependency execute a device query or instantiate a CUDA context.
def reject(event,args):
    if event=='subprocess.Popen' and 'nvidia-smi' in str(args):raise AssertionError('device query forbidden')
sys.addaudithook(reject)
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.random.default_generator.manual_seed(17)
assert not torch.cuda.is_initialized()
def reject_cuda(*args,**kwargs):raise AssertionError('CUDA forbidden')
torch.cuda._lazy_init=reject_cuda
from model4 import *
from ops4 import odd_even
import wfsolve,launch4,train4,eval4,fold4
from torch import nn
doc=dict(code=versions(),gpu_access=False,model_weights=False,training_data=False,threads=torch.get_num_threads(),
         cpu_affinity=sorted(os.sched_getaffinity(0)),scheduler=os.sched_getscheduler(0),torch=str(torch.__version__))
assert doc['threads']==1 and len(doc['cpu_affinity'])==1 and doc['scheduler']==os.SCHED_IDLE
assert lib.protocol()
wfsolve.check()
fold=fold_functions()
doc['solver_brute_cases']=150
assert sha(C/'stage_a_clean_folding_audit.json')==load(R/'wf_two_cut_cpu.json')['source_sha256']
import core
assert core.GPU==UUID and core.available is shared.available
doc['clean_receipt_match']=True
# Training labels and the CT-RATE text gallery are not loaded by these checks.
fake_spectra=[[2./(1+j+i*.1) for j in range(864)] for i in range(42)]
proposed=wfsolve.allocate(fake_spectra)
assert sum(k*v for k,v in zip(proposed,COST*6))<=BUDGET and min(proposed)>=4
assert sum(sum(s[2*r:]) for s,r in zip(fake_spectra,proposed))<=sum(sum(s[2*r:]) for s,r in zip(fake_spectra,BASE*6))
doc['synthetic_42_spectra']=True
doc['fp64_solver']=[]
for d,o in [(19,13),(13,19),(24,24)]:
    wi=[torch.randn(o,d) for _ in range(2)]
    def stat():
        z=torch.randn(d*3,d,dtype=torch.double)
        return z.T@z/(3*d)+.001*torch.eye(d)
    h=[stat(),stat()]
    f=fold.parallel_factors(h)
    c,pairs,diag=fold.solve_6x2(wi,f,4,False,0)
    u,_=fold.top_left((wi[1].double()-wi[0].double())@f[-1],min(d,o))
    cw,ps=odd_even(wi,*f[:3],u[:,:8])
    diff=max((x-y).abs().max().item() for x,y in zip([c]+[x for p in pairs for x in p],[cw]+[x for p in ps for x in p]))
    assert diff<1e-9
    _,prod,norm=fold.balance(ps,False)
    doc['fp64_solver'].append(dict(d=d,o=o,diff=diff,gap=diag['relative_gap'],prod=prod,balance=norm))

def toy():
    blocks=nn.ModuleList([nn.Module() for _ in range(16)])
    for block in blocks:
        block.attn=nn.Module()
        block.mlp=nn.Module()
        for k in cm.MATS:
            mod,n=k.split('.')
            setattr(getattr(block,mod),n,nn.Linear(36,36,bias=n!='k_proj'))
    eva=nn.Module()
    eva.blocks=blocks
    return types.SimpleNamespace(down=nn.Identity(),eva=eva)
r=[4+(j*13+5)%27 for j in range(42)]
net=cm.Loop(toy(),pin.KIND)
resize_tables(net,r,cm.MATS)
audit=net.audit()
assert audit['table_parameters']['a']+audit['table_parameters']['b']==sum(r)*2*72
assert all(len(v)==a for v,a in [(net.core,42),(net.a,84),(net.b,84)])
with torch.no_grad():
    for p in net.parameters():p.normal_(std=.05)
a=net.eva.blocks[13].attn
x=torch.randn(2,64,36,requires_grad=True)
mod=a.q_proj
c,aa,b=mod.pieces()
c.requires_grad_(True)
g=torch.randn_like(x)
def vjp(z):
    return torch.autograd.grad((z*g).sum(),(x,c,aa,b,mod.bias))
f0=mod(x)
f1=project(mod,x,'eff')
d=max(float((j-k).abs().max()) for j,k in zip(vjp(f0),vjp(f1)))
assert torch.allclose(f0,f1,atol=2e-6) and d<1e-4
with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):
    err=float((mod(x)-project(mod,x.bfloat16(),'eff')).abs().max())
    assert err>0.
doc['projection']=dict(gmax=d,fp32_max=float((f0-f1).detach().abs().max()),bf16_max=err,counts=[42,84,84])
clone=cm.Loop(toy(),pin.KIND)
resize_tables(clone,r,cm.MATS)
clone.load_state_dict(net.state_dict(),strict=True)
assert all(torch.equal(p,q) for p,q in zip(net.parameters(),clone.parameters()))
from pilot import project as packed
for modules in [(a.q_proj,a.k_proj,a.v_proj),(net.eva.blocks[13].mlp.fc1_g,net.eva.blocks[13].mlp.fc1_x)]:
    out=packed(x,torch.cat([m.pieces()[0] for m in modules]),torch.cat([m.pieces()[1] for m in modules]),
        [m.pieces()[2] for m in modules],[m.bias for m in modules],'skinny',False)
    assert all(torch.allclose(m(x),v,atol=1.e-6) for m,v in zip(modules,out))
doc['heterogeneous_full_pack_and_state_reload']=True

# A 4^3 token grid (32^3 voxels), 12 heads x 72. Test a tapped EVA-style
# final phase before and after D0, including nontrivial 3-D RoPE.
from pilot import grid
rp=grid(types.SimpleNamespace(dim=48,in_pixels=False,grid_indexing='ij',ref_feat_shape=(20,)*3,
        grid_offset=0.,temperature=10000.),4,'cpu')
class Att(nn.Module):
    def forward(self,z,rope=None):
        q=self.q_norm(as_heads(self.q_proj(z)))
        k=self.k_norm(as_heads(self.k_proj(z)))
        v=as_heads(self.v_proj(z))
        t=F.scaled_dot_product_attention(rope_one(q,rope,True,v.dtype),rope_one(k,rope,True,v.dtype),v)
        return self.proj(self.norm(restore(t)))
class E(nn.Module):
    def forward(self,x,rope=None):
        y=x+self.attn(x,rope=rope)
        return y+self.mlp.fc2(self.mlp.act(self.mlp.fc1_g(y))*self.mlp.fc1_x(y))
class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.width=1
        self.g16=self.shared=False
        self.a,self.b,self.core=nn.ParameterDict(),nn.ParameterDict(),nn.ParameterDict()
        self.ranks=(7,9,13,11,7,16,12)
        self.eva=nn.Module()
        h=E()
        self.eva.blocks=nn.ModuleList([nn.Identity() for _ in range(13)]+[h])
        h.attn=Att()
        h.mlp=nn.Module()
        for m,path in enumerate(cm.MATS):
            mod,name=path.split('.')
            dims=[(36,864)]*3+[(864,36),(36,48),(36,48),(48,36)]
            p=cm.Projection(nn.Linear(*dims[m],bias=m!=1),self,11,m)
            for w in p.pieces():nn.init.normal_(w,std=.05)
            setattr(getattr(h,mod),name,p)
        a=h.attn
        a.rotate_half=True
        a.attn_drop=nn.Dropout(0)
        a.q_norm,a.k_norm,a.norm,a.proj_drop=[nn.Identity() for _ in range(4)]
        h.norm1,h.norm2,h.drop_path1,h.drop_path2,h.mlp.drop1,h.mlp.drop2,h.mlp.norm=[nn.Identity() for _ in range(7)]
        h.mlp.act=nn.SiLU()
        h.gamma_1=h.gamma_2=1.
        self.capture=None
        self.d0=False
    def forward(self,ct):
        if self.d0:return Loop4.phase(self,ct,rp,11)
        return self.eva.blocks[13](ct,rope=rp)
t=Tiny().eval()
class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj_w=nn.Parameter(.1*torch.randn(768,36))
        self.proj_b=nn.Parameter(torch.zeros(768))
        self.pool=nn.MultiheadAttention(768,12,batch_first=True)
head=Head().eval().requires_grad_(False)
# tapped checks ct.size(-1)//8. Use a wrapper to model patching with a fixed input tensor.
raw=torch.randn(2,1,32,32,32)
orig=t.forward
t.forward=lambda ct:orig(x)
with torch.no_grad():
    z,(q,k)=tapped(t,raw)
    lp=pool_logp(head,z)
    u=F.linear(z,head.proj_w,head.proj_b)
    _,probs=head.pool(u.mean(1,keepdim=True),u,u,need_weights=True,average_attn_weights=False)
    pe=(probs.squeeze(2)-lp.exp()).abs().max().item()
    assert pe<1e-6 and indices(lp).shape==(2,32)
    ix=indices(lp)
    assert torch.equal(indices(torch.zeros_like(lp))[0],torch.arange(32))
    lq=relation(q,k,ix)
    assert float(kl(lq,lq))==0
    dense=(q@k.transpose(-1,-2)/math.sqrt(72)).log_softmax(-1)
    assert torch.allclose(lq,dense.gather(2,ix[:,None,:,None].expand(-1,12,-1,64)),atol=2e-6)
    t.d0=True
    zd,(qd,kd)=tapped(t,raw)
    diff=max(float((v-w).abs().max()) for v,w in [(z,zd),(q,qd),(k,kd)])
    assert diff<1e-5
    t.a['p11_0'].add_(.03*torch.randn_like(t.a['p11_0']))
    t.a['p11_1'].add_(.03*torch.randn_like(t.a['p11_1']))
y,(q1,k1)=tapped(t,raw)
s=pool_logp(head,y)
l=relation(q1,k1,ix)
assert l.shape==lq.shape and torch.equal(ix,indices(lp))
# Test stable value and gradient against independent FP64 and analytical formulas.
logit=torch.randn(2,12,32,64,requires_grad=True)
target=torch.randn_like(logit).log_softmax(-1)
ke=kl(target,logit.log_softmax(-1))
expected=(target.double().exp()*(target.double()-logit.double().log_softmax(-1))).sum(-1).mean()
g0=torch.autograd.grad(ke,logit)[0]
assert abs(ke.item()-expected.item())<1.e-6
assert torch.allclose(g0,(logit.softmax(-1)-target.exp())/(2*12*32),atol=1.e-8)
assert float(kl(target,target))==0.
doc['kl_fp64_difference']=abs(ke.item()-expected.item())
terms=[(y-z).square().mean(),.2*kl(lp,s),.1*kl(lq,l)]
probe=scale_audit(terms,[t.a['p11_0'],t.b['p11_0'],t.a['p11_1'],t.b['p11_1']])
assert all(v>0 for v in probe['norms']) and all(v.item()>=0 for v in terms)
sum(terms).backward()
assert all(p.grad is None for p in head.parameters()) and torch.isfinite(x.grad).all()
assert abs(kl(lq,l).item()-kl(lq.repeat(2,1,1,1),l.repeat(2,1,1,1)).item())<1.e-6
doc['toy_attention']=dict(rel_grad=probe,pool_pmax=pe,tap_max=diff,kl_weighted=[v.item() for v in terms],shape=list(l.shape))
qrow=dict(lock_released=True,pid=33,child=34,status='complete',phase='done',uuid=UUID)
wr=dict(gpu_uuid=UUID,epoch=150,steps=37500,dataset='KiTS23',arm='H_6x2_clean_NoMem',status='done')
br=dict(additional_arm=wr['arm'],case_ids=list(range(98)))
assert launch4.eligible(qrow,wr,br,lambda _:False)
assert not launch4.eligible(qrow,wr,br,lambda p:p==34)
for alt in [dict(status='stopped'),dict(status='running'),dict(lock_released=False),dict(phase='seg')]:
    assert not launch4.eligible(dict(qrow,**alt),wr,br,lambda _:False)
assert not launch4.eligible(qrow,wr,dict(br,case_ids=[1]*98),lambda _:False)
g=dict(device_uuid=UUID,index=1,used_mib=14,temp_c=42,util=0,other_compute_pids=[])
assert launch4.idle(g)
for alt in [dict(temp_c=85),dict(used_mib=500),dict(other_compute_pids=[1]),dict(util=1),dict(index=0)]:
    assert not launch4.idle(dict(g,**alt))
delta={k:.95 for k in eval4.KEYS}
assert eval4.verdict(delta,dict.fromkeys(eval4.KEYS,.9),1.)['upgrade']
for k in delta:
    assert not eval4.verdict({**delta,k:-.000001},dict.fromkeys(delta,.9),0.)['nonnegative']
assert not torch.cuda.is_initialized()
# A stopped queue must block before either the GPU query or the lock.
assert not launch4.eligible(dict(qrow,status='stopped',lock_released=True),wr,br,lambda _:False)
doc.update(status='passed',guard=True,strict_point_checks=True)
write(R/'selfcheck.json',doc)
print(doc,flush=True)

