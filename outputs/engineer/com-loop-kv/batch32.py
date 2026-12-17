"""Small independent post-seal safety checks. No CT data, no CUDA, no training updates."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'r2'))
from binding import branch_id
from pilot import *
assert os.environ['CUDA_VISIBLE_DEVICES']==''
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.random.default_generator.manual_seed(17)
start=time.monotonic()
orig=load('gate_ready.json')
assert orig['code']==branch_id()
teacher,head=native.build_primus_official(WEIGHTS)
m=cm.Loop(teacher,'6x2-IndepOddEven')
assert sha(C/(H6+'.pt'))==SHA[H6]
m.load_state_dict(torch.load(C/(H6+'.pt'),map_location='cpu',weights_only=True))
pack=Packed(m)
x=torch.randn(4,1,32,32,32)
table={}
with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
    for k in ('P0','P2','P2mix'):
        y=pack(x,k)
        assert y.shape==(4,64,864) and torch.isfinite(y).all()
        assert torch.isfinite(head(y)).all()
        table[k]=dict(b4_dense_shape=list(y.shape),dtype=str(y.dtype))
pack.train().requires_grad_(True)
for tag,mode,r in [('P0qkv','P0','qkv'),('P1b','P1b',''),('P2mix','P2mix','')]:
    pack.zero_grad(set_to_none=True)
    v=x[:2].clone().requires_grad_()
    with torch.autocast('cpu',dtype=torch.bfloat16):
        z=head(pack(v,mode,'skinny',r))
        loss=(z.float()*torch.linspace(-1,1,z.shape[1])).mean()
    loss.backward()
    assert torch.isfinite(v.grad).all() and v.grad.norm()>0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in pack.parameters())
    table.setdefault(tag,{})['b2_input_grad_norm']=float(v.grad.norm())
# D = full attention minus attention with repeated keys/values merged by cell.
# Same queries, first octant internally heterogeneous, second octant all zero.
def counter(a,b):
    q,k,v=[torch.tensor(z,dtype=torch.float64).view(1,1,16,1) for z in (a,b,b)]
    y=F.scaled_dot_product_attention(q,k,v)
    c=F.scaled_dot_product_attention(q,k.view(1,1,2,8).mean(-1,keepdim=True),v.view(1,1,2,8).mean(-1,keepdim=True))
    h=y-y.view(1,1,2,8).mean(-1,keepdim=True).expand(-1,-1,-1,8).reshape_as(y)
    return dict(H=float(h.norm()),D=float((y-c).norm()))
a=counter([1]*16,[1,-1]*4+[0]*8)
b=counter([1,-1]*8,[1]*8+[-1]*8)
assert a['H']<1e-12 and a['D']>1 and b['D']<1e-12 and b['H']>1
assert not torch.cuda.is_initialized()
st=load('pilot_watch.json')
doc=dict(status='passed',device_uuid=None,other_compute_pids={s:t['other_compute_pids'] for s,t in st['cards'].items()},
         gpu_bytes=0,input_size=32,synthetic=True,wall_s=time.monotonic()-start,branches=table,
         analytical_toy=[a,b],source=sha(__file__),seal=sha('gate_ready.json'))
write('batch32.json',doc)
print(doc)
