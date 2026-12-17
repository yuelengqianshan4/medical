from pilot import *
from binding import shared
from geometry import maps,map_compare

def cosine(a,b):
    return F.cosine_similarity(a.flatten(2).float(),b.flatten(2).float(),dim=-1)

def drift(v1,v2,v21):
    # v21 = W2*x1 + b2. Fractions sum to 1, allowing destructive interference.
    s=v2.float()-v21.float()
    w=v21.float()-v1.float()
    div=(s+w).square().sum((2,3)).clamp_min(1.e-20)
    return [t.sum((2,3))/div for t in (s*s,w*w,2*s*w)]

class Diagnostics:
    names=['cos_H_D1','cos_H_D2','cos_D1_D2','cell_mean_D1_energy_fraction',
           'K_input','K_operator','K_cross','V_input','V_operator','V_cross',
           'cos_postrot_K_to_cell_mean','cos_V_to_cell_mean']
    def __init__(self):
        self.stash={}
        self.results=[]
        self.rank=[]
    def first(self,j,y,d,inp,k,v):
        self.stash[j]=(haar(y),d,inp,k,v)
    def second(self,j,d2,inp,k,v,project):
        high,d1,old,a,b=self.stash.pop(j)
        km,vm=project(old)
        mean_energy=8*pool8(d1.float()).square().sum((2,3))/d1.float().square().sum((2,3)).clamp_min(1.e-20)
        def intra(vec):
            b,h,n,d=vec.shape
            r=round(n**(1/3))//2
            q=vec.float().reshape(b,h,r,2,r,2,r,2,d)
            w=q.mean((3,5,7),keepdim=True)
            return F.cosine_similarity(q,w,dim=-1).flatten(2).mean(-1)
        post=rope_one(k,self.rope,False,k.dtype)
        row=[cosine(high,d1),cosine(high,d2),cosine(d1,d2),mean_energy,
             *drift(a,k,as_heads(km)),*drift(b,v,as_heads(vm)),intra(post),intra(v)]
        self.results.append(torch.stack(row,dim=-1))
    def collect(self,packed,vol):
        t=vol.shape[-1]//8
        self.rope=grid(packed.model.eva.rope,t,vol.device)
        with torch.inference_mode(),flash(vol),amp(vol):
            for x in vol.split(1):
                packed(x,debug=self)
        z=torch.cat(self.results).reshape(len(vol),6,12,-1).cpu().numpy()
        assert np.isfinite(z).all()
        return dict(columns=self.names,cases=z.tolist(),mean=dict(zip(self.names,z.mean((0,1,2)).tolist())),
            notes='Native teacher-unforced H6 state. D=Y-C with pre-projection mean and native center RoPE. H=Haar(Y1). Squared input and operator contributions plus cross term normalized by total squared drift. Operator includes bias and BF16 rounding.')
@torch.inference_mode()
def calibrate(net,gate):
    # Identity choice is train-only. Never rank heads with the 24 monitor cases.
    if gate['fold']==0:return None
    pat=load(C/'clean_patients.json')
    active={v['case'] for v in load(C/'stage_b1_teacher_cache.json')['train_windows']}
    by=pat['by']
    cases=[]
    for tag in ('kits','hepatic','lung'):
        cases.extend([c for c in pat['calibration'] if by[c]['task']==tag and c in active][:4])
    assert len(set(cases))==12 and not set(cases)&set(pat['holdout'])
    f=SRC/'com_loop_clean/conversion/folddata.py'
    assert sha(f)==load(C/'clean_weights.json')['code']['folddata.py']
    tree=ast.parse(f.read_text())
    tree.body=[k for k in tree.body if isinstance(k,ast.FunctionDef) and k.name=='batch']
    env={'np':np,'torch':torch}
    exec(compile(tree,str(f),'exec'),env)
    scores=[]
    for size in (160,192):
        x=env['batch'](by,cases,size).cuda()
        with Visit(net) as vis,amp(x),flash(x):
            for z in x.split(1):
                vis.run(z,'trace')
                scores.append(torch.cat([cosine(vis.taps[2+j]['Y'],vis.taps[8+j]['Y']) for j in range(6)]))
                vis.taps={}
    score=torch.stack(scores).reshape(2,len(cases),6,12).mean(1).amin(0)
    idx=torch.argsort(score,descending=True,stable=True)[:,:gate['fold']].tolist()
    gate.update(calibration=cases,score=score.tolist(),proposed_heads=idx)
    # Cross-grid gate requests the candidate only if calibration itself independently supports it.
    if min(float(score[j,h]) for j,heads in enumerate(idx) for h in heads)<.88:
        gate['veto']='calibration below .88'
        return None
    return dict(enumerate(idx))

@torch.inference_mode()
def kernel_probe(packed,vol):
    t=vol.shape[-1]//8
    x=vol[:1]
    with flash(x),amp(x):
        n=packed.model
        h,r=n.prefix(x)
        center,ids=packed.const(t,h)
        # Use the true repaired first visit as the selector input.
        y=h
        for i in range(6):
            blk=n.eva.blocks[2+i]
            inp=blk.norm1(y)
            q,k,v=packed.linears(i,inp,'qkv')
            s=F.scaled_dot_product_attention(rope_one(as_heads(q),r,False,v.dtype),rope_one(as_heads(k),r,False,v.dtype),as_heads(v))
            y=y+blk.gamma_1*blk.attn.proj(blk.attn.norm(restore(s)))
            g,u=packed.linears(i,blk.norm2(y),'gx')
            y=y+blk.gamma_2*blk.mlp.fc2(blk.mlp.norm(blk.mlp.act(g)*u))
        y=n.repair(y,0)
        plan_key=lambda:plan(h,y,ids,center,r)
        sel=plan_key()
        z=n.eva.blocks[8].norm1(y)
        q,k,v=packed.linears(6,z,'qkv')
        q=rope_one(as_heads(q),r,False,v.dtype)
        f=rope_one(as_heads(k),r,False,v.dtype)
        val=as_heads(v)
        k,v=packed.linears(6,shorten(z,sel),'kv')
        k=rope_one(as_heads(k),sel[2],False,v.dtype)
        v=as_heads(v)
        mc,mf=sel[0].size(1),sel[1].size(1)
        q80,k80,v80=pad80(q,k,v,mc,True)
        sd=F.scaled_dot_product_attention
        def bench(fn):
            for _ in range(2):fn()
            torch.cuda.synchronize()
            base=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start=time.perf_counter()
            a.record()
            for _ in range(10):fn()
            b.record()
            torch.cuda.synchronize()
            return dict(cuda_ms=a.elapsed_time(b)/10,wall_ms=(time.perf_counter()-start)*100,
                        peak_increment_mib=(torch.cuda.max_memory_allocated()-base)/2**20)
        kernels={'sdpa12':lambda:sd(q,f,val),'sdpa6':lambda:sd(q[:,:6],f[:,:6],val[:,:6]),'relay256':lambda:sd(q,f[:,:,:256],val[:,:,:256]),
              'select_and_rope_pack':plan_key,'feature_pool_and_gather':lambda:shorten(z,sel),'pad80':lambda:pad80(q,k,v,mc,True),
              'kv72':lambda:sd(q,k,v),'kv80':lambda:sd(q80,k80,v80,scale=72**-.5),'kv80_inc_pad':lambda:attend80(q,k,v,mc,True),
              'qkv_skinny':lambda:packed.linears(6,z,'qkv','skinny'),'qkv_diag':lambda:packed.linears(6,z,'qkv','diag')}
        times={k_:bench(fn) for k_,fn in kernels.items()}
        mask=torch.zeros((1,1,1,mc+mf),device=x.device,dtype=q.dtype)
        mask[...,:mc]=math.log(8.)
        try:times['forced_flash_bias']=bench(lambda:sd(q,k,v,attn_mask=mask))
        except RuntimeError as exc:times['forced_flash_bias']=dict(unsupported=True,reason=str(exc)[:300])
        return dict(coarse=mc,fine=mf,kv=mc+mf,q=q.shape[2],repeat=10,times=times)
