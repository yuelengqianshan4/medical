"""Pilot-2 D6/rho .20. Exactly one additional 6x12 trainable log-mass array."""
from base2b import *
import random,math,gc
import matrix2
from matrix2 import plan,rows,compact,as_heads,project,rope_one,restore,tables
from pilot import pad80
from core import torch,cm,native,np,WEIGHTS,F,amp,flash,init_gpu,data
import aligncom as align, viewcache as vc

def setup():
    import torch._inductor.config as cfg
    flags={}
    for opt in ['mix_order_reduction','mix_order_reductions']:
        if hasattr(cfg.triton,opt):
            setattr(cfg.triton,opt,False)
            flags[opt]=getattr(cfg.triton,opt)
    assert flags and not any(flags.values())
    init_gpu()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    random.seed(17)
    np.random.seed(17)
    return flags

def mass_attention(q,k,v,ncoarse,mu):
    # Same width, scale and FLOPs. Lane 72 reproduces Pilot-2. Lane 73
    # carries the correction so sub-ULP updates survive the BF16 cast.
    q80,k80,v80=pad80(q,k,v,ncoarse,True)
    q80[...,73]=((mu-math.log(8.))*math.sqrt(72.)).to(q.dtype)[None,:,None]
    k80[:,:,:ncoarse,73]=1.
    return F.scaled_dot_product_attention(q80,k80,v80,scale=72**-.5)[...,:72]

def encode(model,ct,table,depth=6,rho=.20,method='eff',dtype=torch.bfloat16,indices=True):
    """depth counts shortened blocks, not the length of the encoder. Keep full Q."""
    assert model.kind=='6x2-IndepOddEven' and depth==6 and rho==.20 and method=='eff' and indices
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
        else:y=mass_attention(q,k,v,layout[0].shape[1],model.mu[i-6])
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


class D6(cm.Loop):
    def __init__(self,base,weight=INITIAL):
        super().__init__(base,KIND)
        state=torch.load(weight,map_location='cpu',weights_only=True)
        if weight==INITIAL:
            assert 'mu' not in state
            self.load_state_dict(state,strict=True)
        self.mu=torch.nn.Parameter(torch.full((6,12),math.log(8.),dtype=torch.float32))
        if weight!=INITIAL:
            assert weight==ENDPOINT and 'mu' in state
            self.load_state_dict(state,strict=True)
        self.lookup={}
        self.eval()
        assert self.audit()['encoder']==96670080+72 and isinstance(self.memory,cm.Memory)
    def forward(self,x):
        s=x.size(-1)//8
        key=(s,x.device)
        if key not in self.lookup:
            with torch.inference_mode(False), torch.no_grad(), torch.autocast(x.device.type,enabled=False):
                self.lookup[key]=tables(self,s)
        dtype=torch.bfloat16 if torch.is_autocast_enabled(x.device.type) else x.dtype
        out,d=encode(self,x,self.lookup[key],dtype=dtype)
        self.deltas=[d]
        return out

def protocol():
    import com_model
    modules=[align,vc,com_model,native]
    pins=[ '6bae319e26ec0880dd7db4de16bb3e3fa5d5b16cbf95aa67297ad27b7b5dac05',
        'd185bbbd505a6a00a9845226b2875108b8f54739ede9f128bbb3f067e72421a2',
        'ae4d6a4815003ea6e4774d506d22a86e82957c26e611fd0b33c5be64cf917455',
        'c79e211aff0f8ed17622dcd353c3253c78bb9b4aa85cb3f3de2a395babb8ae63']
    assert [sha(m.__file__) for m in modules]==pins
    return {m.__name__:h for m,h in zip(modules,pins)}

def optimizer(net):
    adapters,core,opt=align._optimizer(net)
    assert sum(p.numel() for p in adapters)==6567264+72
    assert any(p is net.mu for p in opt.param_groups[0]['params'])
    assert all(g['weight_decay']==0 for g in opt.param_groups)
    assert all(any(q is p for p in adapters) for q in net.memory.parameters())
    assert not net.training and not any(p.requires_grad for p in core)
    return adapters,core,opt

def cachecheck():
    rec=vc._receipt(C)
    assert rec['cache_sha256']==B1_SHA and len(rec['train_windows'])==2000
    assert len(rec['per_step_clean_student_sha256'])==500
    held=set(rec['inputs']['holdout'])
    ids=rec['bank_case_order']
    assert len(set(ids))==682 and len(held)==24 and held==set(load(PILOT2)['cohort']['cases'])
    assert set(row['case'] for row in rec['train_windows'])==set(ids)-held
    with np.load(C/vc.TARGETS,allow_pickle=False) as a:
        mask=a['mask']
        assert mask.shape==(2000,682) and (mask.sum(1)==657).all()
        assert not mask[:,[ids.index(k) for k in held]].any()
        assert all(j==r['slot'] and not mask[j,r['bank_row']] and ids[r['bank_row']]==r['case'] for j,r in enumerate(rec['train_windows']))
    return dict(cache_sha256=B1_SHA,aligned_views_sha256=rec['aligned_views_sha256'],target_sha256=rec['targets_sha256'],
        student_hash_list_sha256=rec['student_hash_list_sha256'],training_patients=658,n_views=2000,held=24,keys=657)

def preflight():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(3)
    torch.random.default_generator.manual_seed(17)
    p=pinned()
    doc=dict(status='checking',device_uuid=None,other_compute_pids=None,gpu_bytes=0,code={f:sha(HERE/f) for f in ['base2b.py','d6.py']},protocol=protocol(),
             init=INIT_SHA,cache=cachecheck(),monitor=p['cohort']['cases'])
    assert sha(WEIGHTS)==shared.SHA[shared.CRM]
    base,head=native.build_primus_official(WEIGHTS)
    m=D6(base)
    ad,co,opt=optimizer(m)
    del base,head
    assert torch.all(m.mu==math.log(8.))
    x=torch.randn(2,1,32,32,32)
    doc['init_parity']={}
    with torch.no_grad():
        for dt in [torch.float32,torch.bfloat16]:
            tab=tables(m,4)
            with torch.autocast('cpu',dtype=torch.bfloat16,enabled=dt==torch.bfloat16):
                ref=matrix2.encode(m,x,tab,depth=6,rho=.20,method='eff',dtype=dt,indices=True)[0]
                obs=m(x)
                err=(ref.float()-obs.float()).abs().max().item()
                doc['init_parity'][str(dt)]=err
                assert err==0.,err
    m.zero_grad(set_to_none=True)
    y=m(x)
    (torch.randn_like(y)*y).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in ad)
    assert all(p.grad is None for p in co)
    g=m.mu.grad
    assert (g!=0).all()
    doc.update(nonzero_mu_gradient=int(g.count_nonzero()),mu_grad_norm=float(g.norm()),adapters=sum(p.numel() for p in ad),
               encoder=m.audit()['encoder'],mass_encoding='sqrt72 times ln8 and sqrt72 times (mu-ln8) in lanes 72 and 73, k=1 for coarse only')
    assert not torch.cuda.is_initialized()
    doc.update(status='passed')
    write(DEST/'stage2b_cpu.json',doc)
    print('CPU',doc['status'],doc['init_parity'],doc['nonzero_mu_gradient'],doc['adapters'],flush=True)

if __name__=='__main__':
    assert sys.argv[1:]==['--cpu-only']
    preflight()

