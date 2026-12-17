"""R4-2. One intervention per run with clean pre-Stage-B initialization."""
from model4 import *
import time,gc
align=lib.align

def config(arm,d0):
    assert arm in ('focal','wf','control')
    initial,ranks=I,None
    if arm=='wf':
        w=load(R/'r4_1.json')
        initial=R/'wf_init.pt'
        assert w['status']=='complete' and w['passed'] and sha(initial)==w['initial_sha256'] and w['source']==versions()
        ranks=w['rank']
    else:assert sha(initial)==pin.INIT_SHA
    return initial,ranks,arm+('_d0' if d0 else '_native')

def train(arm,d0):
    start=time.monotonic()
    initial,ranks,tag=config(arm,d0)
    folder=R/tag
    folder.mkdir(exist_ok=True)
    dst=folder/'train.json'
    endpoint=folder/'stageb500.pt'
    if dst.exists():
        previous=load(dst)
        assert previous['source']==versions() and previous['initial_sha256']==sha(initial)
        assert previous.get('status')!='tripped','Stopped by guard, review before any further run'
    if endpoint.exists():
        doc=load(dst)
        assert doc['status']=='complete' and doc['source']==versions()
        assert doc['initial_sha256']==sha(initial) and doc['endpoint_sha256']==sha(endpoint)
        assert len(doc['steps'])==500 and doc['cache']['cache_sha256']==pin.B1_SHA and doc['protocol']==lib.protocol()
        return folder,endpoint,ranks
    cache=lib.cachecheck()
    stream=lib.vc.ViewStream(C)
    assert stream.sha256==pin.B1_SHA and (stream.bank.norm(dim=-1)-1).abs().max()<1e-4
    stream.bank=F.normalize(stream.bank.detach(),dim=-1)
    vols,meta=data()
    cts=[v.cuda() for v in vols[192].split(4)]
    del vols
    base,head=native.build_primus_official(WEIGHTS)
    net=build(base,initial,ranks=ranks,d0=d0).cuda()
    teacher=base.requires_grad_(False).eval().cuda()
    head=head.requires_grad_(False).eval().cuda()
    ad,co,opt=align._optimizer(net)
    assert all(g['weight_decay']==0 for g in opt.param_groups) and not opt.state
    doc=dict(status='running',source=versions(),initial_sha256=sha(initial),cache=cache,steps=[],monitor=[],intervals=[],
        source_case_order=meta['cases'],seed=17,batch=4,teacher_source_sha=shared.SHA[CRM],protocol=lib.protocol(),
        arm=arm,implementation='D0' if d0 else 'native',ct_reports_used_in_training=0,labels_used_in_training=0,
        topology=net.audit(),stageB_controls='aligncom optimizer, schedule, clipping and bank unchanged',
        attribution='Requires matching D0-only control' if d0 and arm!='control' else 'Matched native training or standalone control',
        data_origin='Locked 2000 crops and 657 valid bank keys per row. Frozen online teacher sees identical ct for focal only.')
    def emit():
        doc.update(elapsed=time.monotonic()-start)
        write(dst,doc)
    @torch.no_grad()
    def measure(m):
        with amp(cts[0]):
            return torch.cat([F.normalize(head(m(x)).float(),dim=1) for x in cts])
    gold=measure(teacher)
    if arm!='focal':teacher.cpu()
    def monitor(step):
        scores=(measure(net)*gold).sum(1).cpu().tolist()
        net.deltas.clear()
        assert np.isfinite(scores).all()
        row=dict(step=step,mean=float(np.mean(scores)),min=min(scores),by_case=dict(zip(meta['cases'],scores)),
                 lung_median=float(np.median([v for k,v in zip(meta['tasks'],scores) if k=='lung'])))
        doc['monitor'].append(row)
        return row['mean']
    initial_cos=best=monitor(0)
    gates=[]
    first=1
    restart=folder/'state.pt'
    if restart.exists():
        ck=torch.load(restart,map_location='cpu',weights_only=True)
        old=ck['doc']
        assert all(old[k]==doc[k] for k in ('source','arm','implementation','cache','initial_sha256'))
        assert abs(old['monitor'][0]['mean']-initial_cos)<1e-5
        doc=old
        best=max(s['mean'] for s in doc['monitor'])
        first=len(doc['steps'])+1
        assert first%25==1
        net.load_state_dict(ck['model'],strict=True)
        opt.load_state_dict(ck['optimizer'])
        if first>101:
            for p in co:p.requires_grad_(True)
        torch.set_rng_state(ck['cpu'])
        torch.cuda.set_rng_state(ck['device'])
        del ck
    emit()
    for j in range(first,501):
        check()
        torch.cuda.synchronize()
        t0=time.perf_counter()
        lr,clr=align._schedule(j,True,co,opt)
        opt.zero_grad(set_to_none=True)
        net.deltas.clear()
        torch.cuda.reset_peak_memory_stats()
        batch=stream.batch(j)
        before=torch.cuda.memory_allocated()
        t_ms=t_peak=0.
        goal=None
        if arm=='focal':
            torch.cuda.synchronize()
            t1=time.perf_counter()
            goal=teach(teacher,head,batch[0])
            torch.cuda.synchronize()
            t_ms=(time.perf_counter()-t1)*1000
            t_peak=(torch.cuda.max_memory_allocated()-before)/2**20
        base_loss,metrics,lp,lq=objective(net,head,batch,stream.bank,goal)
        loss=base_loss+.20*lp+.10*lq
        audit=None
        if goal is not None and j in (1,25,101,250,500):
            probes=[net.a['p11_0'],net.b['p11_0'],net.a['p11_1'],net.b['p11_1']]
            audit=scale_audit([base_loss,.20*lp,.10*lq],probes)
        gates.append(align._gate_samples(net))
        loss.backward()
        ga=torch.nn.utils.clip_grad_norm_(ad,1.)
        gn=torch.nn.utils.clip_grad_norm_(co,1.) if clr else ga.new_zeros(())
        values=torch.cat([metrics[:5],ga[None],gn[None],metrics[5:]])
        assert torch.isfinite(torch.cat([values,gates[-1].flatten(),loss.detach()[None]])).all()
        assert all(p.grad is not None for p in ad) and not any((p.grad is None)==bool(clr) for p in co)
        assert not any(p.grad is not None for p in teacher.parameters()) and float(values[7])==657.
        if doc['intervals']:assert float(loss.detach())<=max(1.,8*doc['intervals'][0]['combined'])
        opt.step()
        torch.cuda.synchronize()
        row=dict(zip(align.NAMES,values.tolist()))
        row.update(step=j,combined=loss.item(),pool_kl=lp.item(),relation_kl=lq.item(),lr_adapter=lr,lr_core=clr,
             scale_probe_qk13=audit,teacher_ms=t_ms,teacher_increment_mib=t_peak,
             peak_mib=torch.cuda.max_memory_allocated()/2**20,seconds=time.perf_counter()-t0)
        doc['steps'].append(row)
        del batch,goal,loss,base_loss,metrics,lp,lq
        if j%25==0:
            score=monitor(j)
            group=doc['steps'][-25:]
            mean={k:float(np.mean([x[k] for x in group])) for k in ['combined','grad_norm_adapter','grad_norm_core','pool_kl','relation_kl','seconds','teacher_ms']}
            mean.update(step=j,gate_delta=align._quantiles(gates),holdout=score,clip_rate=sum(x['grad_norm_adapter']>1 for x in group)/25)
            doc['intervals'].append(mean)
            gates.clear()
            emit()
            try:
                align._assert_holdout(initial_cos,best,score)
                assert mean['combined']<=2.*doc['intervals'][0]['combined']
            except Exception as exc:
                doc.update(status='tripped',error=repr(exc))
                emit()
                raise
            best=max(best,score)
            print(tag,j,mean['combined'],score,flush=True)
            if j in (25,100,200,300,400,475,500):
                align._save(dict(model=net.state_dict(),optimizer=opt.state_dict(),doc=doc,
                    cpu=torch.get_rng_state(),device=torch.cuda.get_rng_state()),restart)
        elif j==1 or j%5==0:emit()
    assert all(opt.state[p]['step'].item()==n for params,n in [(ad,500),(co,400)] for p in params)
    assert all(torch.isfinite(v).all() for v in net.state_dict().values())
    align._save(net.state_dict(),endpoint)
    doc.update(status='complete',endpoint_sha256=sha(endpoint),adapter_updates=500,core_updates=400)
    emit()
    return folder,endpoint,ranks

