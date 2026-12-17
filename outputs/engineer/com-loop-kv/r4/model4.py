"""Clean encoder. No KV approximation or extra trainables. D0 uses Pilot-2 operators."""
import sys,os,ast,types
from pathlib import Path
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'r3/stage2b'))
import base2b as pin
import binding
from binding import sha,write,load,shared,X,D,snap,CARDS
C=shared.C
UUID=CARDS[1][0]
assert R==X/'r4' and __debug__
shared.GPU,shared.BDF=CARDS[1]
shared.now=lambda ours=():snap(1,ours)
shared.available=lambda g: g['index']==1 and not g['other_compute_pids'] and g['temp_c']<85 and g['util']==0 and g['used_mib']<500
import d6 as lib
from core import cm,native,torch,np,WEIGHTS,F,amp,data
from matrix2 import project,as_heads,restore,rope_one
from ops4 import resize_tables,pool_logp,indices,relation,kl,scale_audit
from wfsolve import BASE,COST,BUDGET
from torch.nn.attention import sdpa_kernel,SDPBackend
H6,H4,CRM=shared.H6,shared.H4,shared.CRM
SEEDS=(17,29,43)
I=pin.INITIAL

def versions():
    return {p.name:sha(p) for p in sorted(R.glob('*.py'))}
def check():
    assert os.getppid()==int(os.environ['KV_SUPERVISOR']) and os.environ['CUDA_VISIBLE_DEVICES']==UUID
def fold_functions():
    from concurrent.futures import ThreadPoolExecutor
    ns=dict(np=np,torch=torch,cm=cm,MATS=cm.MATS,MOM=cm.MOM,ThreadPoolExecutor=ThreadPoolExecutor,math=__import__('math'),F=F)
    root=shared.SRC
    for file,fp,names in [
        (root/'com_loop_clean/conversion/folddata.py','de7b6dbf66204a07cfaf0202b09181a7890ad4df315c99cd025b4ca864d7190f',['batch']),
        (root/'com_loop/fold.py','ad1fd1cd06ce801833e9696135145a81fee999f1be8b0ad10b573026303fd624',
        'moments top_left balance parallel_factors solve_6x2 amp repair stats measure'.split())]:
        assert sha(file)==fp
        tree=ast.parse(file.read_text())
        tree.body=[e for e in tree.body if isinstance(e,ast.FunctionDef) and e.name in names]
        assert len(tree.body)==len(names)
        exec(compile(tree,str(file),'exec'),ns)
    return types.SimpleNamespace(**{k:v for k,v in ns.items() if not k.startswith('_')})

class Loop4(cm.Loop):
    def __init__(self,base,kind=pin.KIND,ranks=None,d0=True):
        super().__init__(base,kind)
        self.d0=d0
        self.capture=None
        if ranks is not None:
            assert kind==pin.KIND and sum(c*r for c,r in zip(COST*6,ranks))<=BUDGET
            resize_tables(self,ranks,cm.MATS)
    def audit(self):
        out=super().audit()
        if hasattr(self,'slot_ranks'):
            out['ranks']=[list(self.slot_ranks[i:i+7]) for i in range(0,42,7)]
            assert out['encoder']==96670080-BUDGET+sum(c*r for c,r in zip(COST*6,self.slot_ranks))
        return out
    def phase(self,x,r,k):
        if not self.d0:return super().phase(x,r,k)
        dt=torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        def p(layer,z):return project(layer,z,'eff')
        for i in range(2+self.width*k,2+self.width*(k+1)):
            b=self.eva.blocks[i]
            a=b.attn
            z=b.norm1(x).to(dt)
            v=as_heads(p(a.v_proj,z))
            q=rope_one(a.q_norm(as_heads(p(a.q_proj,z))),r,a.rotate_half,v.dtype)
            key=rope_one(a.k_norm(as_heads(p(a.k_proj,z))),r,a.rotate_half,v.dtype)
            if i==13 and self.capture is not None:self.capture.update(pair=(q,key))
            assert a.attn_drop.p==0
            y=F.scaled_dot_product_attention(q,key,v)
            y=p(a.proj,a.norm(restore(y)).to(dt))
            x=x+b.drop_path1(b.gamma_1*a.proj_drop(y))
            m=b.mlp
            z=b.norm2(x).to(dt)
            v=m.norm(m.drop1(m.act(p(m.fc1_g,z))*p(m.fc1_x,z))).to(dt)
            x=x+b.drop_path2(b.gamma_2*m.drop2(p(m.fc2,v)))
        return x

def build(base,path,kind=pin.KIND,ranks=None,d0=True):
    net=Loop4(base,kind,ranks,d0)
    net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'),strict=True)
    net.audit()
    return net

def tapped(net,ct):
    if getattr(net,'d0',False):
        net.capture={}
        try:
            out=net(ct)
            return out,net.capture['pair']
        finally:net.capture=None
    # Original unfused-QKV EVA path. Reuse exactly the Q/K norm outputs seen by this attention.
    a=net.eva.blocks[13].attn
    grab={}
    def hook(name):
        def save(m,args,y):grab[name]=y
        return save
    def before(m,args,kw):grab['r']=kw['rope'] if 'rope' in kw else args[1]
    hs=[a.register_forward_pre_hook(before,with_kwargs=True),
        a.q_norm.register_forward_hook(hook('q')),a.k_norm.register_forward_hook(hook('k')),
        a.v_proj.register_forward_hook(hook('v'))]
    try:out=net(ct)
    finally:
        for h in hs:h.remove()
    qk=tuple(rope_one(grab[t],grab['r'],a.rotate_half,grab['v'].dtype) for t in ('q','k'))
    assert qk[0].shape==qk[1].shape==(ct.shape[0],12,(ct.size(-1)//8)**3,72)
    return out,qk

@torch.no_grad()
def teach(teacher,head,ct):
    assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
    with amp(ct):
        tok,(q,k)=tapped(teacher,ct)
        lp=pool_logp(head,tok)
        idx=indices(lp)
        return lp,idx,relation(q,k,idx)

def objective(net,head,batch,bank,goal):
    # Retain the locked aligncom._forward crop checks, base loss, gradients and cached targets.
    if goal is None:
        base,met=lib.align._forward(net,head,batch,bank)
        return base,met,base.new_zeros(()),base.new_zeros(())
    ct,t,tloc,tsub,region,valid=batch
    assert ct.shape==(4,1,192,192,192) and region.shape==(4,1728) and valid.shape==(4,682)
    assert all(y.shape==(4,768) for y in (t,tloc,tsub)) and valid.dtype==torch.bool
    teacher_pool,idx,teacher_rel=goal
    with amp(ct):
        tok,(q,k)=tapped(net,ct)
        z=head(tok)
        zloc=head(tok.gather(1,region.unsqueeze(-1).expand(-1,-1,864)))
        lp=pool_logp(head,tok)
        lr=relation(q,k,idx)
    base,met=lib.align._objective(z,zloc,t,tloc,tsub,bank,valid)
    return base,met,kl(teacher_pool,lp),kl(teacher_rel,lr)

