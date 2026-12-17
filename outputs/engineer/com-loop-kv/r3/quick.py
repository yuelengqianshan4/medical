"""Pilot-2 screened on the same clean 24. No optimizer, no tuning on evaluation labels."""
from exclusive2 import *
assert os.environ.get('CUDA_VISIBLE_DEVICES')==UUID and os.getppid()==int(os.environ['KV_SUPERVISOR'])
assert clearance()['allowed'] and available(snap(1))
shared.GPU,shared.BDF=CARDS[1]
shared.now=lambda owned=():snap(1,owned)
from core import *
from matrix2 import encode,tables
from gate import scores,edge_index
import torch._inductor.config as cfg
from collections import Counter
import gc
flags={}
for opt in ['mix_order_reduction','mix_order_reductions']:
    if hasattr(cfg.triton,opt):
        setattr(cfg.triton,opt,False)
        flags[opt]=getattr(cfg.triton,opt)
assert flags and not any(flags.values())
init_gpu()
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.manual_seed(17)
t0=float(os.environ['KV_START'])
def elapsed():return time.monotonic()-t0
def log(*a):print(round(elapsed(),2),*a,flush=True)
U=2**20
rng=np.random.default_rng(1751)
grid={f'D{d}_r{a}':(d,a/100) for d in (6,10,12) for a in (10,15,20)}
configs={'192_b1':(192,1,False),'192_b4':(192,4,False),'160_b1':(160,1,False),'160_b2_train':(160,2,True)}
vol,meta=data()
assert meta==load(PILOT)['cohort'] and meta['tasks']==['kits']*8+['hepatic']*8+['lung']*8
nets,head=models()
del nets[H4]
base,crm=nets[H6].cuda(),nets[CRM].cuda()
head=head.eval().requires_grad_(False).cuda()
assert base.audit()['encoder']==96670080
tab={s:tables(base,s//8) for s in vol}
controls={'shared':(0,.2,'shared_x',True),'mlp':(0,.2,'mlp',True),'cp':(0,.2,'cp_linear',True),'regen':(0,.2,'regen',True),
          'D0':(0,.2,'eff',True),'gather6':(6,.2,'eff',False),'shared6':(6,.2,'shared_x',True)}
def build(key,size):
    if key=='CRM':return crm
    if key=='H6':return base
    d,r,m,ix=controls[key] if key in controls else (*grid[key],'eff',True)
    table=tab[size]
    def fn(x):return encode(base,x,table,d,r,m,indices=ix)[0]
    return fn

def setmode(train):
    for model in (crm,base):model.zero_grad(set_to_none=True);model.train(train).requires_grad_(train)
    base.deltas.clear()
def call(key,fn,x,train,seed=17,keep=False):
    model=crm if key=='CRM' else base
    base.deltas.clear()
    if train:
        torch.cuda.manual_seed(seed)
        model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    pre=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    with amp(x):
        y=fn(x)
        z=head(y)
        if train:loss=(z.float()*torch.linspace(-1.,1.,z.shape[1],device=z.device)).mean()
    if train:loss.backward()
    torch.cuda.synchronize()
    dt=1000*(time.perf_counter()-start)
    peak=torch.cuda.max_memory_allocated()
    row=dict(wall_ms=dt,base_mib=pre/U,increment_mib=(peak-pre)/U,peak_mib=peak/U,reserved_mib=torch.cuda.max_memory_reserved()/U)
    assert torch.isfinite(z).all()
    if train:
        grad=next(model.parameters()).grad
        assert grad is not None and torch.isfinite(grad).all()
        row['grad_norm_first']=float(grad.norm())
        row['vjp']=float(loss.detach())
        if not keep:model.zero_grad(set_to_none=True)
    return row,y.detach(),z.detach()

def memory(key,x):
    model=crm if key=='CRM' else base
    ptr={p.untyped_storage().data_ptr() for n in [model,head] for p in n.parameters()}
    saved={}
    def pack(z):
        s=z.untyped_storage()
        i=s.data_ptr()
        if i not in saved:
            shape=tuple(z.shape)
            kind='param' if i in ptr else 'index' if not z.is_floating_point() else 'weight' if z.ndim==2 and sorted(shape) in ([864,864],[864,2304]) else 'tokens864' if z.numel()==16000*864 else 'tokens2304' if z.numel()==16000*2304 else 'ax_or_slim' if z.ndim>=2 and z.numel() in [16000*r for r in (16,32,48)] else 'other'
            saved[i]=(kind,str(z.dtype),shape,s.nbytes())
        return z.detach()
    model.zero_grad(set_to_none=True)
    torch.cuda.manual_seed(17)
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda z:z),amp(x):
        y=build(key,160)(x)
        z=head(y)
    s=Counter();shapes=Counter()
    for k,d,shape,n in saved.values():
        s[k]+=n
        shapes[(k,d,shape,n)]+=1
    return dict(storage_count=len(saved),saved_unique_mib={k:n/U for k,n in s.items()},non_parameter_mib=sum(n for k,n in s.items() if k!='param')/U,
        storage_groups=[[k,d,list(shape),n,c] for (k,d,shape,n),c in shapes.items()])
common=dict(device_uuid=GPU,pid=os.getpid(),other_compute_pids=[],torch=str(torch.__version__),cuda=torch.version.cuda,code=sources(),
    inductor=flags,weights={k:SHA[k] for k in (CRM,H6)},cohort=meta,pilot1_sha256=sha(PILOT),seed=17,zero_updates=True,
    protocol='24 paired CTs. Fixed BF16 Flash, TF32 off. Same frozen attention readout. B2 seeded train-mode VJP; no optimizer. ms/batch synchronized; H6 is quality reference; session peak includes both encoders, increment above pre-call. Mixed KV index_select after norm1, full queries, center RoPE, pad80 ln8. D10 first plan after block 3, D12 variance of Prelude; both refresh after first repair. FP32 addmm then BF16. No cross-visit K/V reuse.')
doc=dict(**common,status='running',candidates=list(grid),grid=grid,batches={},D0_attribution={},configs=configs)
log('loaded',GPU)
def warm(fns,x,train):
    for key,fn in fns.items():call(key,fn,x,train)
def attribution():
    for label,b,train in [('192_b1',1,False),('160_b2_train',2,True)]:
        size=160 if train else 192
        x=vol[size][:2].cuda()
        arms=['CRM','H6','shared','mlp','D0','gather6','D6_r20','shared6']+(['cp','regen'] if train else [])
        setmode(train)
        fns={k:build(k,size) for k in arms}
        with (torch.enable_grad() if train else torch.inference_mode()),flash(x):
            warm(fns,x[:b],train)
            wall=[]
            for j in (0,8,16):
                bx=vol[size][j:j+b].cuda()
                row={}
                for k in rng.permutation(arms).tolist():
                    row[k]=call(k,fns[k],bx,train,17+j)[0]
                wall.append(row)
            del bx
            hooks={k:memory(k,x) for k in arms} if train else {}
        doc['D0_attribution'][label]=dict(arms=arms,patient_offsets=[0,8,16],batches=wall,saved_tensors=hooks,
            notes='Separate, untimed forward hooks. Storage address dedup. Shape buckets are descriptive. shared=single X cast per input; mlp=merged MLP; D0=all merged; cp=whole linear checkpoint; regen=manual backward. gather6 vs D6_r20 isolates indexing. shared6 isolates composition.')
        log('D0',label)
        del x
        torch.cuda.empty_cache()

def ratio(gen,baseline,cand):
    a=np.asarray([r[baseline]['wall_ms'] for r in gen])
    b=np.asarray([r[cand]['wall_ms'] for r in gen])
    idx=np.random.default_rng(17).integers(len(a),size=(2000,len(a)))
    return dict(ratio=float(a.mean()/b.mean()),interval95=np.quantile(a[idx].mean(1)/b[idx].mean(1),[.025,.975]).tolist())
def summarize(doc):
    result={}
    for name,seq in doc['batches'].items():
        assert all(sorted(z)==sorted(seq[0]) for z in seq)
        result[name]={}
        for arm in seq[0]:
            rows=[r[arm] for r in seq]
            fields=['wall_ms','peak_mib','increment_mib','reserved_mib']
            item={k:float(np.mean([r[k] for r in rows])) if k=='wall_ms' else max(r[k] for r in rows) for k in fields}
            item['vs']={s:ratio(seq,s,arm) for s in ('CRM','H6','D0')}
            if 'scores' in rows[0]:
                metrics={k:np.array([v for r in rows for v in r['scores'][k]]) for k in rows[0]['scores']}
                assert all(len(v)==24 and np.isfinite(v).all() for v in metrics.values())
                item['quality']={k:dict(mean=float(v.mean()),minimum=float(v.min()),
                    medians={o:float(np.median(v[i:i+8])) for o,i in [('kits',0),('hepatic',8),('lung',16)]}) for k,v in metrics.items()}
            result[name][arm]=item
    return result

def sweep():
    for label,(size,b,train) in configs.items():
        setmode(train)
        names=['CRM','H6','D0']+list(grid)
        fns={key:build(key,size) for key in names}
        ims=vol[size].cuda()
        rows=[]
        with (torch.enable_grad() if train else torch.inference_mode()),flash(ims):
            warm(fns,ims[:b],train)
            for i,x in enumerate(ims.split(b)):
                if not train:
                    with amp(x):
                        ref=base(x)
                        rh=head(ref)
                        official=head(crm(x))
                    edges=edge_index(x)
                items={}
                for key in rng.permutation(names).tolist():
                    row,y,z=call(key,fns[key],x,train,17+i)
                    if not train:row['scores']=scores(y,z,(ref,rh),official,edges)
                    items[key]=row
                    del y,z
                rows.append(items)
                if not train:del ref,rh,official,edges
        del ims,x
        doc['batches'][label]=rows
        write(FOLDER/'grid_progress.tmp',dict(doc,elapsed=elapsed()))
        log('grid',label,len(rows),[round(float(np.mean([r[k]['wall_ms'] for r in rows])),1) for k in names])
        torch.cuda.empty_cache()
def decide(a):
    parity=all(a[k]['D0']['quality'][m]['mean']>=.9999 for k in list(configs)[:3] for m in ('pool_cos','dense'))
    tests={}
    def q(k,l='192_b1'):return a[l][k]['quality']
    def speed(k):return [a[l][k]['vs']['CRM']['ratio'] for l in configs]
    def mem(k):return a['160_b2_train'][k]['increment_mib']
    pool0=q('D6_r20')['pool_teacher']['mean']
    for k in grid:
        u,v=q(k),q(k,'160_b1')
        ss=speed(k)
        gates=dict(d0=parity,mem=mem(k)<mem('CRM'),pool=u['pool_teacher']['mean']>=.948,
            teacher_band=u['pool_teacher']['mean']>=pool0-.008,dense=u['dense']['mean']>=.985,
            edge=u['edge10']['mean']>=.985,lung=u['p01']['medians']['lung']>=.935)
        writer={**gates,**{z:r>=bar for z,r,bar in zip(configs,ss,[1.15,1.18,1.1,1.12])}}
        eng=dict(d0=parity,mem=gates['mem'],speed=min(ss)>=1.18,
            quality=all(z['pool_teacher']['mean']>=bar and z['dense']['mean']>=.985 and z['p01']['mean']>=.94
              and z['p01']['medians']['lung']>=.93 and z['pool_teacher']['minimum']>=old-.01
              for z,bar,old in [(u,.960,.8590873),(v,.950,.8433862)]))
        tests[k]=dict(writer=writer,engineer=eng,writer_pass=all(writer.values()),engineer_pass=all(eng.values()),quality_band=all(v for n,v in gates.items() if n!='mem'),ratios=ss)
    w=[k for k in tests if tests[k]['writer_pass']]
    h=[k for k in tests if tests[k]['engineer_pass']]
    qq=[k for k in tests if tests[k]['quality_band']]
    eligible=[k for k in w if k in h] or w or h
    pool=eligible or qq or list(grid)
    choice=max(pool,key=lambda k:(speed(k)[0],min(speed(k)))) if eligible or qq else max(pool,key=lambda k:q(k)['pool_teacher']['mean'])
    return dict(D0_parity=parity,D0_systems=abs(1/speed('D0')[0]-1)<=.02 and mem('D0')<=mem('CRM')+250,
                by_arm=tests,writer_pass=w,engineer_pass=h,selected_for_pair=choice,diagnostic_only=not bool(eligible),
                selection='Intersection first, writer then engineer. If no gate winner: fastest 192 B1 within preregistered representation band, otherwise highest teacher. Never escalates automatically.')

def single(k):
    # Absolute peak with the other encoder and all other volumes off the device.
    other=base if k=='CRM' else crm
    base.deltas.clear()
    other.cpu()
    setmode(True)
    gc.collect();torch.cuda.empty_cache()
    x=vol[160][:2].cuda()
    fn=build(k,160)
    with flash(x):
        call(k,fn,x,True)
        row=call(k,fn,x,True)[0]
    del x
    other.cuda()
    return row

def paired(choice,label,full=True):
    size,b,train=configs[label]
    setmode(train)
    ims=vol[size].cuda()
    keys=['CRM',choice]
    methods={k:build(k,size) for k in keys}
    both={};warmup={};drift={}
    counts=lambda:dict(unique=int(torch._dynamo.utils.counters['stats']['unique_graphs']),
                   breaks=int(sum(torch._dynamo.utils.counters['graph_break'].values())))
    with (torch.enable_grad() if train else torch.inference_mode()),flash(ims):
        for k in keys:
            log('compile',label,k,full)
            fn=methods[k]
            both[k+'_eager']=(k,fn)
            t=time.monotonic()
            comp=torch.compile(fn,dynamic=False,fullgraph=full,backend='inductor',options={'triton.cudagraphs':False,'fallback_random':True})
            both[k+'_inductor']=(k,comp)
            _,y0,z0=call(k,fn,ims[:b],train)
            times=[]
            for _ in range(3):
                rec,y,z=call(k,comp,ims[:b],train)
                times.append(rec['wall_ms'])
            drift[k]=dict(dense=float(F.cosine_similarity(y.float(),y0.float(),dim=-1).mean()),
                          pool=float(F.cosine_similarity(z.float(),z0.float()).mean()))
            del y0,z0,y,z
            warmup[k]=dict(compiled_calls_ms=times,cold_wall_s=time.monotonic()-t)
            log('warm',k,warmup[k],drift[k])
        cnt=counts()
        rows=[]
        # Balanced body regions. Same batch and seed, randomized order.
        indices=[0,8,16,4,12,20] if b in (4,2) else [0,8,16,1,9,17,4,12,20,6,14,22]
        for i in indices:
            r={}
            for key in rng.permutation(list(both)).tolist():
                k,fn=both[key]
                r[key]=call(k,fn,ims[i:i+b],train,17+i)[0]
            rows.append(r)
        end=counts()
    a={}
    for key in both:
        a[key]=dict(mean_ms=float(np.mean([j[key]['wall_ms'] for j in rows])),
            median_ms=float(np.median([j[key]['wall_ms'] for j in rows])),
            increment_mib=max(j[key]['increment_mib'] for j in rows),peak_mib=max(j[key]['peak_mib'] for j in rows))
    log('measured',label,a)
    return dict(rows=rows,patient_offsets=indices,summary=a,fullgraph=full,backend='inductor',warmups=warmup,
                agreement=drift,steady=cnt==end,counters_before=cnt,counters_after=end,vs_CRM={tag:ratio(rows,'CRM_'+tag,choice+'_'+tag) for tag in ('eager','inductor')})

def main():
    attribution()
    sweep()
    results=summarize(doc)
    dec=decide(results)
    chosen=dec['selected_for_pair']
    log('chosen',chosen,dec['writer_pass'],dec['engineer_pass'],dec['D0_parity'])
    doc['evaluation']=dict(rows=results,decisions=dec)
    doc['single_model_b2']={k:single(k) for k in ['CRM','H6','D0',chosen]}
    setmode(False)
    gc.collect();torch.cuda.empty_cache()
    doc.update(status='complete',wall_s=elapsed())
    write(FOLDER/'eager.tmp',doc)
    log('eager done')
    out=dict(**common,evaluation=doc['evaluation'],D0_attribution=doc['D0_attribution'],single_model_b2=doc['single_model_b2'],
        batches=doc['batches'],grid=grid,configs=configs,candidates=list(grid),eager_file='pilot2_eager.json',
        eager_sha256=sha(FOLDER/'eager.tmp'),chosen=chosen,pairs={},attempts=[],
        pairing='Static encoder torch.compile with readout outside both. Training VJP. 3 compiled warmups per model, no cold cost in means. Fixed cohort offsets per batch and synchronized wall. No optimizer.')
    for label in ['192_b1','160_b2_train','192_b4','160_b1']:
        if elapsed()> (265 if out['pairs'] else 290):break
        for full in [True,False]:
            try:
                if elapsed()>287:break
                section=paired(chosen,label,full)
                out['pairs'][label]=section
                out.update(status='complete',wall_s=elapsed())
                write(FOLDER/'paired.tmp',out)
                break
            except Exception as exc:
                msg=traceback.format_exc()
                log('compile issue',msg[-2400:])
                out['attempts'].append(dict(label=label,fullgraph=full,error=msg[-5000:]))
                if out['pairs']:write(FOLDER/'paired.tmp',out)
                if not full or 'OutOfMemory' in msg:break
            finally:
                gc.collect();torch.cuda.empty_cache()
    log('done',list(out['pairs']))
    assert out['pairs']
main()
