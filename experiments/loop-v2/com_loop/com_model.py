"""Physical weight tying. Only the one-dimensional tensors remain per logical block."""
from pathlib import Path
import copy, math, sys
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(HERE.parent/d) for d in ('stage3_reaudit','stage3_iter2','stage3_clean','stage2','stage1','infra','.')] + [str(REPO/'trainers'),str(REPO)]
import e1_models
from clean_models import positioned

MATS = ('attn.q_proj','attn.k_proj','attn.v_proj','attn.proj','mlp.fc1_g','mlp.fc1_x','mlp.fc2')
MOM = (0,0,0,1,2,2,3)
RANKS = {'4x3':(32,32,64,64,72,72,80),
         '6x2-SharedLarge':(24,24,44,48,52,52,64),
         '6x2-IndepOddEven':(16,16,32,32,32,32,48)}
BASE = 145291131
DEC = 1205595
def official():
    native=e1_models.official()
    assert sum(p.numel() for p in native.parameters())==BASE
    return Encoder(native.down_projection,native.eva).eval().requires_grad_(False)

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.projector,self.pool=copy.deepcopy(e1_models.foundation._semantic_head('cpu'))
        self.eval().requires_grad_(False)

    def forward(self,tokens):
        q=F.linear(tokens,self.projector.weight[:,:,0,0,0],self.projector.bias)
        return self.pool(q.mean(1,keepdim=True),q,q,need_weights=False)[0][:,0]

class Encoder(nn.Module):
    def __init__(self,down,eva):
        super().__init__()
        self.down,self.eva=down,eva

    def prefix(self,x):
        x,r,_=positioned(self.eva,self.down(x))
        for b in self.eva.blocks[:2]:
            x=b(x,rope=r)
        return x,r

    def suffix(self,x,r):
        for b in self.eva.blocks[14:]:
            x=b(x,rope=r)
        return self.eva.norm(x)

    def forward(self,x):
        x,r=self.prefix(x)
        for b in self.eva.blocks[2:14]:
            x=b(x,rope=r)
        return self.suffix(x,r)

class Memory(nn.Module):
    def __init__(self,loops):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            self.D=nn.Linear(1728,32,bias=False)
            self.U=nn.Linear(32,864,bias=False)
            nn.init.zeros_(self.U.weight)
            self.e=nn.Parameter(.01*torch.randn(loops-1,864))

    def forward(self,h,f,k):
        hf=h.float()
        dif=hf-f.float()
        inp=F.layer_norm(torch.cat((dif,hf+self.e[k-1]),-1),(1728,),eps=1e-5)
        z=self.U(F.silu(self.D(inp))).float().clamp(-12,12)
        delta=.35*torch.expm1(z)/(z.exp()+.35)
        return (hf+delta*dif).to(h.dtype),delta.detach()

class Projection(nn.Module):
    """Reference the sole registered tables without re-registering a tied tensor."""
    def __init__(self,linear,owner,layer,m):
        super().__init__()
        self.bias=linear.bias
        if self.bias is not None:
            self.bias.requires_grad_(True)
        self.out_features,self.in_features=linear.weight.shape
        self.cname=f'p{layer%owner.width}_{m}'
        self.id=f'p{layer}_{m}'
        self.r=owner.ranks[m]
        self.akey=self.cname if owner.shared and m==6 else self.id
        self.bkey=self.cname if owner.shared and m!=6 else self.id
        self.sign=1
        for n in ('core','a','b'):
            object.__setattr__(self,n,getattr(owner,n))
        if self.cname not in self.core:
            self.core[self.cname]=nn.Parameter(torch.zeros_like(linear.weight),requires_grad=False)
        if self.akey not in self.a:
            self.a[self.akey]=nn.Parameter(linear.weight.new_zeros(self.r,self.in_features))
        if self.bkey not in self.b:
            self.b[self.bkey]=nn.Parameter(linear.weight.new_zeros(self.out_features,self.r))
        self.original=linear.weight if owner.g16 else None

    def pieces(self):
        return self.core[self.cname],self.a[self.akey],self.b[self.bkey]

    def forward(self,x):
        c,a,b=self.pieces()
        base=F.linear(x,c,self.bias)
        if self.original is not None:
            base=base+F.linear(x,self.original)
        return torch.add(base,F.linear(F.linear(x,a),b),alpha=self.sign)

class Loop(Encoder):
    def __init__(self,teacher,kind,g16=False):
        super().__init__(copy.deepcopy(teacher.down),copy.deepcopy(teacher.eva))
        self.requires_grad_(False)
        self.width=int(kind[0])
        self.loops=12//self.width
        self.shared=kind=='6x2-SharedLarge'
        self.kind,self.ranks,self.g16=kind,RANKS[kind],g16
        self.core,self.a,self.b=nn.ParameterDict(),nn.ParameterDict(),nn.ParameterDict()
        for i,block in enumerate(self.eva.blocks[2:14]):
            for p in block.parameters():
                if p.ndim==1:
                    p.requires_grad_(True)
            for m,path in enumerate(MATS):
                parent,name=path.split('.')
                old=block.get_submodule(path)
                setattr(getattr(block,parent),name,Projection(old,self,i,m))
        self.memory=Memory(self.loops)
        self.register_buffer('scale',torch.ones(self.loops,864))
        self.register_buffer('offset',torch.zeros(self.loops,864))
        self.deltas=[]
        self.eval()

    def groups(self):
        core=list(self.core.parameters())
        ids={id(p) for p in core}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in ids],core

    def phase(self,x,r,k):
        start=2+self.width*k
        for b in self.eva.blocks[start:start+self.width]:
            x=b(x,rope=r)
        return x

    def repair(self,x,k):
        return (x.float()*self.scale[k]+self.offset[k]).to(x.dtype)

    def forward(self,x):
        x,r=self.prefix(x)
        self.deltas=[]
        for k in range(self.loops):
            x=self.repair(self.phase(x,r,k),k)
            if k==0:
                f=x
            else:
                f,d=self.memory(x,f,k)
                self.deltas.append(d)
        return self.suffix(f,r)

    def audit(self):
        named=list(self.named_parameters())
        ptr={p.untyped_storage().data_ptr():p.untyped_storage().nbytes() for _,p in named}
        n=sum(p.numel() for _,p in named)
        assert len(ptr)==len(named) and sum(ptr.values())==n*4
        assert len(self.core)==7*self.width
        assert (len(self.a),len(self.b))==((78,48) if self.shared else (84,84))
        for j in range(self.width):
            for m,path in enumerate(MATS):
                modules=[self.eva.blocks[q+2].get_submodule(path) for q in range(j,12,self.width)]
                assert all(v.sign==1 for v in modules)
                ids=[len({id(mod.pieces()[n]) for mod in modules}) for n in range(3)]
                expected=[1, 1 if self.shared and m==6 else self.loops, 1 if self.shared and m!=6 else self.loops]
                assert ids==expected,(path,ids,expected)
        assert all(isinstance(b.get_submodule(m),Projection) for b in self.eva.blocks[2:14] for m in MATS)
        counts={k:sum(p.numel() for p in getattr(self,k).parameters()) for k in ('core','a','b','memory')}
        return dict(kind=self.kind,ranks=self.ranks,g16=self.g16,physical_blocks=16 if self.g16 else self.width+4,
                    encoder=n,seg=n+DEC,seg_saving=1-(n+DEC)/BASE,vlm=n+3026688,
                    storage_bytes=sum(ptr.values()),named_parameters=len(named),unique_storages=len(ptr),
                    table_parameters=counts,repair_buffer_elements=2*self.loops*864,
                    shapes={k:list(p.shape) for k,p in named})

def g16_init(teacher,template):
    model=Loop(teacher,template.kind,g16=True)
    model.a.load_state_dict(template.a.state_dict())
    # B and delta-C are zero. All original weights remain separate.
    return model
