from pilot import *
from evidence import Diagnostics
from criteria import head_stats,summarize
from gate import scores,edge_index
from binding import snap,branch_id,queue_check
from shared import code_id
from timm.layers.pos_embed_sincos import freq_bands
assert not os.environ['CUDA_VISIBLE_DEVICES']
torch.set_num_threads(2)
t0=time.perf_counter()
torch.random.default_generator.manual_seed(17)
base,head=native.build_primus_official(WEIGHTS)
assert sha(C/(H6+'.pt'))==SHA[H6] and sha(WEIGHTS)==SHA[CRM]
m=cm.Loop(base,'6x2-IndepOddEven')
m.load_state_dict(torch.load(C/(H6+'.pt'),map_location='cpu',weights_only=True))
m.eval()
a=m.eva.blocks[2].attn
rope=m.eva.rope
info=dict(rope_dim=rope.dim,ref=list(rope.ref_feat_shape),grid_offset=rope.grid_offset,indexing=rope.grid_indexing,
          half=a.rotate_half,temperature=rope.temperature,norm1=str(m.eva.blocks[2].norm1),q_norm=str(a.q_norm),
          k_norm=str(a.k_norm),inner=str(a.norm))
print(info)
assert not a.rotate_half
for n in (4,20,24):
    # Tables only; all network calls use 32 cubed.
    native_table=rope._get_pos_embed_values([n]*3,device='cpu',dtype=torch.float32)
    assert torch.equal(grid(rope,n,'cpu'),native_table)
    c=grid(rope,n,'cpu',True)
    axis=(torch.arange(n//2).float()*2+.5+rope.grid_offset)/n*20
    xyz=torch.stack(torch.meshgrid(axis,axis,axis,indexing='ij'),-1).reshape(-1,3)
    phase=(xyz[:,:,None]*freq_bands(12,temperature=rope.temperature,step=1)).reshape(-1,36).repeat_interleave(2,-1)
    expected=torch.cat((phase.sin(),phase.cos()),1)
    assert torch.allclose(c,expected,atol=3.e-6)
    info[str(n)]=dict(exact_native_full=True,center_abs_max=float((c-expected).abs().max()),
                      coord_first=float(axis[0]),coord_last=float(axis[-1]),cells=len(c))
print('coordinates',info,flush=True)

def check_projection():
    q,k,v=(torch.randn(2,12,i,72,dtype=torch.float64,requires_grad=True) for i in (9,11,11))
    z=attend80(q,k,v,3,True)
    r=F.scaled_dot_product_attention(q,k,v,attn_mask=torch.tensor([math.log(8.)]*3+[0.]*8,dtype=torch.float64).view(1,1,1,11))
    err=float((z-r).detach().abs().max())
    dz=torch.randn_like(z)
    grads=torch.autograd.grad(z,(q,k,v),dz)
    expected=torch.autograd.grad(r,(q,k,v),dz)
    ge=max(float((u-w).abs().max()) for u,w in zip(grads,expected))
    assert max(err,ge)<1e-11
    q2,k2,v2=pad80(q.detach().bfloat16(),k.detach().bfloat16(),v.detach().bfloat16(),3,True)
    bf=float((q2.float()@k2.float().transpose(-1,-2)/math.sqrt(72.)-
             (q2[...,:72].float()@k2[...,:72].float().transpose(-1,-2)/math.sqrt(72.)+
              torch.tensor([math.log(8.)]*3+[0.]*8))).abs().max())
    return dict(fp64=err,grad_max=ge,bf16_logit_abs_max=bf)
bias=check_projection()
x=torch.randn(1,1,32,32,32)
dy=torch.randn(1,64,864)
t=Packed(m)
def step(model,*params):
    model.zero_grad(set_to_none=True)
    model.requires_grad_(True)
    v=x.clone().requires_grad_(True)
    y=model(v,*params)
    (y*dy).mean().backward()
    assert torch.isfinite(y).all() and torch.isfinite(v.grad).all() and v.grad.abs().max()>0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()) or 'P0off' in params
    return y.detach(),v.grad
ref,grad=step(m)
tests={}
def report(tag,model,mode,how='skinny',remat='',parity=False):
    y,g=step(model,mode,how,remat)
    cos=float(F.cosine_similarity(ref,y,dim=-1).mean())
    diff=float((y-ref).abs().max())
    rel=float(torch.linalg.vector_norm(g-grad)/torch.linalg.vector_norm(grad))
    gc=float(F.cosine_similarity(g.flatten(),grad.flatten(),dim=0))
    assert y.shape==ref.shape
    if parity: assert cos>.99999 and rel<1e-4 and gc>.99999,(tag,cos,rel,gc)
    tests[tag]=dict(forward_bitwise=torch.equal(y,ref),input_grad_bitwise=torch.equal(g,grad),
                    dense_cos=cos,max_abs=diff,input_grad_rel=rel,input_grad_cos=gc)
    if tag=='serial':assert torch.equal(y,ref)
    print(tag,tests[tag],flush=True)

def grad_parity():
    # Match packed gradients to unfused, including the two uses of every shared C.
    diff=0.
    other=dict(m.named_parameters())
    for name,p in t.model.named_parameters():
        if name.endswith(('_qkv','_gx')):
            prefix=name.rsplit('_',1)[0]
            ids=(0,1,2) if name.endswith('_qkv') else (4,5)
            g=torch.cat([other[f'{prefix}_{i}'].grad for i in ids])
        else:g=other[name].grad
        diff=max(diff,float((p.grad-g).abs().max()))
        assert torch.allclose(p.grad,g,rtol=.003,atol=2e-6),name
    return diff
report('serial',t,'P0','serial',parity=True)
tests['serial']['param_grad_absmax']=grad_parity()
report('P0',t,'P0',parity=True)
tests['P0']['param_grad_absmax']=grad_parity()
report('P0diag',t,'P0','diag',parity=True)
tests['P0diag']['param_grad_absmax']=grad_parity()
for remat in ('ax','qkv'):
    t.train()
    for b in t.model.eva.blocks:b.drop_path1.eval();b.drop_path2.eval()
    report('P0_'+remat,t,'P0',remat=remat,parity=True)
    tests['P0_'+remat]['param_grad_absmax']=grad_parity()
    t.eval()
m.zero_grad(set_to_none=True)
for tag in ('P0off','P1c','P1a','P1b','P2plain','P2pad','P2','P2mix'):report(tag,t,tag)
t.zero_grad(set_to_none=True)
dbg=Diagnostics().collect(t,x)
assert np.max(np.abs(np.array(dbg['cases'])[...,4:7].sum(-1)-1.))<3e-5
assert np.max(np.abs(np.array(dbg['cases'])[...,7:10].sum(-1)-1.))<3e-5
with torch.inference_mode():
    edge=edge_index(x)
    assert edge.shape==(1,6)
    checks=scores(ref,head(ref),(ref,head(ref)),head(ref),edge)
    assert min(checks['pool_cos'])>.9999
    assert torch.equal(t(x,'P2plain'),t(x,'P2pad')) or torch.allclose(t(x,'P2plain'),t(x,'P2pad'),atol=1e-5)
    for tag in ['P0','P1b','P2mix']:
        with torch.autocast('cpu',dtype=torch.bfloat16):
            y=t(x,tag)
        assert torch.isfinite(y).all()
# In-memory fixture for both pass and fail-closed gating; no fixture written to disk.
def fixture(ok):
    shape=(24,13,2)
    a=np.zeros(shape)
    a[:,:,0]=np.linspace(.965 if ok else .31,.83 if ok else .12,13)
    a[:,:,1]=.03
    geo=dict(metrics=['Y_cos','JS'],pairs={f'{j+2}-{j+8}':dict(cases=a) for j in range(6)})
    return dict(runs={H6:{s:dict(observation=dict(result=dict(geometry=geo))) for s in ('192','160')}})
assert head_stats(fixture(True))['fold']==6 and head_stats(fixture(False))['fold']==0
def test_gate():
    batches={}
    for name,batch in [('192_b1',1),('192_b4',4),('160_b1',1),('160_b2_train',2)]:
        row={}
        for cand in ('CRM','P0','H6','P1a','P1b','P2'):
            row[cand]=dict(wall_ms=1 if cand in ('P1a','P1b') else 2,peak_mib=1,increment_mib=1,reserved_mib=1)
            if name!='160_b2_train':
                row[cand]['scores']={k:[1.]*batch for k in ('pool_cos','pool_teacher','dense','p01','edge10')}
        batches[name]=[row]*(24//batch)
    assert summarize(dict(batches=batches,candidates=['P1a','P1b','P2']))['eligible_for_review']==['P1a']
test_gate()
del t
retired={j:[0,2,5,7,9,11] for j in range(6)}
p=Packed(m,retired)
report('permutation_only',p,'P0',parity=True)
for tag in ('P3','P3mix'):report(tag,p,tag)
z=torch.randn(2,64,864)
idx=octants(4,'cpu')
coarse,fine=select(z,z+torch.randn_like(z),idx)
assert torch.equal(torch.sort(torch.cat((idx[coarse].flatten(1),fine),dim=1),dim=1).values,torch.arange(64).expand(2,-1))
assert torch.allclose(mean8(z),z[:,idx].mean(2),atol=2e-6)
assert pool8(haar(as_heads(z))).abs().max()<1.e-6
cards=[snap(i) for i in range(2)]
out=dict(status='passed',device='cpu',input_size=32,device_uuid=None,other_compute_pids={str(i):g['other_compute_pids'] for i,g in enumerate(cards)},
         gpu_bytes=0,wall_s=time.perf_counter()-t0,hash=SHA[H6],rope=info,bias=bias,results=tests,partition=True,
         code=branch_id(),r1_code=code_id(),queue2=queue_check())
out.update(synthetic_p3_gate=True,criteria_test=True,drift_decomposition=True,finite_bf16_cpu=True,
           synthetic_only=True,physical_params=96670080)
write('gate_cpu.json',out)
print('CPU CHECKS PASS',out['wall_s'],bias,flush=True)
