"""R4-1. Regenerate the 48 clean moments on release, never with running Queue 2."""
from model4 import *
from wfsolve import allocate
from ops4 import odd_even
import time

@torch.no_grad()
def run():
    t0=time.monotonic()
    a=load(C/'stage_a_clean_folding_audit.json')
    receipt=load(R/'wf_two_cut_cpu.json')
    assert receipt['source_sha256']==sha(C/'stage_a_clean_folding_audit.json')
    archive=a['candidates'][pin.KIND]
    cal=a['calibration']
    vols,meta=data()
    assert meta['cases']==a['holdout'] and not set(cal)&set(meta['cases'])
    by=load(C/'clean_patients.json')['by']
    assert len(set(cal))==96 and all(sum(by[i]['task']==task for i in cal)==32 for task in ['kits','lung','hepatic'])
    assert all(Path(by[i]['path']).resolve().is_relative_to(D) for i in cal)
    for i in cal:
        assert sha(by[i]['path'])==by[i]['sha_npy']
    fold=fold_functions()
    base,head=native.build_primus_official(WEIGHTS)
    # Stage A used CPU weights for the solver and GPU BF16 for uncentered moments.
    head=head.eval().cuda()
    h,_,prefixes,targets=fold.moments(base.cuda(),by,cal,check)
    assert len(h)==48
    align=lib.align
    align._save(h,R/'moments48.pt')
    write(R/'moments48.json',dict(sha256=sha(R/'moments48.pt'),audit_sha256=receipt['source_sha256'],
         calibration=cal,patients=meta['patients_sha256'],inputs=meta['implementation'],
         ridge=.001,dimensions={str(k):list(v.shape) for k,v in h.items()}))
    teacher={}
    for size,vol in vols.items():
        batches=[v.cuda() for v in vol.split(4)]
        teacher[size]=batches,fold.measure(base,head,batches,check)
    base.cpu()
    gs=[]
    # Compute each spectrum once. Reuse the left vectors to avoid a second SVD.
    # fp64 CPU LAPACK, same routine as fold.py; CPU thread count set after KiTS23 exits.
    vectors=[]
    for j in range(6):
        group={}
        for m,path in enumerate(cm.MATS):
            check()
            group_id=cm.MOM[m]
            if group_id not in group:group[group_id]=fold.parallel_factors([h[i,group_id] for i in (j,j+6)])
            w=[base.eva.blocks[i+2].get_submodule(path).weight.double() for i in (j,j+6)]
            u,sq=fold.top_left((w[1]-w[0])@group[group_id][-1],864)
            gs.append(sq.tolist())
            vectors.append((u,group[group_id][:3]))
    ranks=allocate(gs)
    measured=sum(sum(s[2*r:]) for s,r in zip(gs,BASE*6))
    gaps=[]
    for cell,sq in zip(receipt['cells'],gs):
        for r,tail in [(cell['l'],cell['early_tail']),(cell['r'],cell['tail'])]:
            gaps.append(abs(sum(sq[2*r:])-tail)/max(tail,1.e-12))
    write(R/'spectra.json',dict(source=receipt['source_sha256'],calibration=cal,rank=ranks,
        fixed_residual=measured,max_relative_replay_error=max(gaps),squared_spectra=gs))
    # Fail closed if any of 84 anchors differs materially from archived Stage A.
    assert max(gaps)<1e-4 and abs(measured-receipt['measured_fixed'])<.01,(max(gaps),measured)
    model=Loop4(base,ranks=ranks,d0=False)
    spec=model.audit()
    assert spec['encoder']<=96670080 and spec['seg']<=97875675
    stats=[]
    for n,((u,factors),r,sq) in enumerate(zip(vectors,ranks,gs)):
        j,m=divmod(n,7)
        w=[base.eva.blocks[i+2].get_submodule(cm.MATS[m]).weight.double() for i in (j,j+6)]
        c,pairs=odd_even(w,*factors,u[:,:2*r])
        err=sum(float(((a-c-b@z)@torch.linalg.cholesky(H)).square().sum()) for a,H,(z,b) in zip(w,factors[:2],pairs))
        tail=sum(sq[2*r:])
        assert abs(err-tail)<1e-7*sum(sq)
        balanced,prod,ratio=fold.balance(pairs,False)
        for i,(aa,bb) in zip((j,j+6),balanced):
            p=model.eva.blocks[i+2].get_submodule(cm.MATS[m])
            for dst,src in zip(p.pieces(),(c,aa,bb)):dst.copy_(src)
        stats.append(dict(slot=j,projection=cm.MATS[m],r=r,old_r=BASE[m],tail=tail,
            old_tail=sum(sq[2*BASE[m]:]),obj=err,prod=prod,norm_gap=ratio))
    del vectors,h
    residual=sum(s['tail'] for s in stats)
    assert residual<=measured+1e-7
    model.cuda()
    repair=fold.repair(model,prefixes,targets,check)
    del prefixes,targets
    path=R/'wf_init.pt'
    align._save(model.cpu().state_dict(),path)
    result=dict(status='testing',source=versions(),rank=ranks,rank_floor_hits=ranks.count(4),rank_min=min(ranks),
        adapter=sum(a*b for a,b in zip(ranks,COST*6)),encoder=spec['encoder'],seg=spec['seg'],fixed=measured,
        wf=residual,cells=stats,repair=repair,moments_sha256=sha(R/'moments48.pt'),spectra_sha256=sha(R/'spectra.json'),
        initial_sha256=sha(path),calibration=cal,holdout=meta['cases'],comparisons={})
    del model
    for name,init,rank in [('fixed',I,None),('wf',path,ranks)]:
        m=build(base,init,ranks=rank).cuda().eval()
        for d0 in (False,True):
            m.d0=d0
            row={}
            for size,(batches,gold) in teacher.items():
                sims=(fold.measure(m,head,batches,check)*gold).sum(-1).cpu().numpy()
                row[str(size)]=dict(mean=float(sims.mean()),p10=float(np.quantile(sims,.10)),min=float(sims.min()),
                    per_case=dict(zip(meta['cases'],map(float,sims))),
                    medians={org:float(np.median([v for v,t in zip(sims,meta['tasks']) if t==org])) for org in ('kits','lung','hepatic')})
            row['mean_both']=.5*(row['160']['mean']+row['192']['mean'])
            result['comparisons'][name+('_d0' if d0 else '')]=row
        del m
    comp=result['comparisons']
    assert abs(comp['fixed']['mean_both']-archive['mean_both'])<.0001
    gate=dict(reduced=residual<min(measured,receipt['measured_fixed']),
        paired_mean=comp['wf']['mean_both']>max(comp['fixed']['mean_both'],archive['mean_both']),
        lung=comp['wf']['192']['medians']['lung']>=max(.963,archive['192']['organ_median']['lung'],comp['fixed']['192']['medians']['lung']),
        d0_mean=comp['wf_d0']['mean_both']>comp['fixed_d0']['mean_both'],
        d0_lung=comp['wf_d0']['192']['medians']['lung']>=max(.963,comp['fixed_d0']['192']['medians']['lung']))
    result.update(status='complete',gate=gate,passed=all(gate.values()),wall_s=time.monotonic()-t0)
    write(R/'r4_1.json',result)
    return result['passed']

