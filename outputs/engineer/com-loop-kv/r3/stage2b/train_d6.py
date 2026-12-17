"""Frozen protocol, fixed 500 steps, no labels or reports. Health data never enter an update."""
from base2b import *
check_child()
from d6 import *
U=2**20
def main():
    start=time.monotonic()
    doc=dict(status='initializing',task=TASK,device_uuid=UUID,timing_not_claimed=True,other_compute_pids=occupants(),pid=os.getpid(),seed=17,
             inductor=setup(),torch=str(torch.__version__),source=signature(),protocol=protocol(),cache=cachecheck(),
             initial_checkpoint=INITIAL.name,initial_sha256=INIT_SHA,from_step=0,dataset_reports_used=0,labels_used=0,
             topology='D6_r20, Visit2 logical blocks 8..13, full Q, index_select, eff FP32 addmm, centered coarse RoPE, Repair and Memory, 6 x 12 log mass',
             mass_init=math.log(8.),batch=4,mode='eval with gradients, eager BF16 Flash, TF32 off',
             optimizer='AdamW(.9,.98,eps=1e-8) WD0, separate clip1, mu in adapter group, original aligncom._schedule',
             steps=[],monitor=[],intervals=[],time_definition='synchronized per step incl ViewStream I/O and digest, loss, backward, clip, AdamW. Monitoring and checkpoint I/O outside.',
             memory_definition='MiB torch.cuda allocated with resident monitoring inputs. Increment from after zero_grad, before stream read. No other encoder on GPU.')
    assert not ENDPOINT.exists() and not TRAIN.exists()
    def emit():
        doc.update(other_compute_pids=occupants(),wall_s=time.monotonic()-start)
        write(TRAIN,doc)
    emit()
    try:
        p=pinned()
        vol,meta=data()
        assert meta==p['cohort']
        stream=vc.ViewStream(C)
        assert stream.sha256==B1_SHA and (stream.bank.norm(dim=-1)-1).abs().max()<1e-4
        stream.bank=F.normalize(stream.bank.detach(),dim=-1)
        base,head=native.build_primus_official(WEIGHTS)
        head=head.eval().requires_grad_(False).cuda()
        xs=vol[192].split(4)
        cts=[v.cuda() for v in xs]
        del vol,xs
        @torch.no_grad()
        def measure(model):
            with amp(cts[0]):
                return torch.cat([F.normalize(head(model(x)).float(),dim=1) for x in cts])
        target=measure(base.eval().requires_grad_(False).cuda())
        base.cpu()
        net=D6(base).cuda()
        del base
        ad,co,opt=optimizer(net)
        assert not opt.state
        doc.update(adapter_numel=sum(p.numel() for p in ad),core_numel=sum(p.numel() for p in co),
            meta=meta,mu_group=0,wd=[g['weight_decay'] for g in opt.param_groups],physical_encoder=net.audit()['encoder'])
        def monitor(j):
            with torch.no_grad():
                scores=(measure(net.eval())*target).sum(1).cpu().numpy()
                net.deltas.clear()
            assert np.isfinite(scores).all()
            by=dict(zip(meta['cases'],map(float,scores)))
            row=dict(step=j,mean=float(scores.mean()),minimum=float(scores.min()),hepaticvessel_242=by['hepaticvessel_242'],
                lung_median=float(np.median(scores[16:])),organ_medians={k:float(np.median(scores[i:i+8])) for i,k in [(0,'kits'),(8,'hepatic'),(16,'lung')]},
                by_case=by,mu=net.mu.detach().tolist(),mu_abs_delta_max=float((net.mu.detach()-math.log(8.)).abs().max()))
            doc['monitor'].append(row)
            return row['mean']
        initial=best=monitor(0)
        doc.update(initial=initial,best=best,best_step=0,status='running')
        emit()
        print('STEP0',initial,doc['monitor'][0]['hepaticvessel_242'],doc['monitor'][0]['lung_median'],flush=True)
        gates=[]
        gc.collect()
        torch.cuda.empty_cache()
        checkpoint=DEST/'D6_stage2b_restart.pt'
        first=1
        if checkpoint.exists():
            # This is the same experiment, same immutable source, same B1 row cursor.
            ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
            history=ck['history']
            assert history['source']==signature() and history['cache']==doc['cache']
            assert history['initial_sha256']==INIT_SHA and abs(history['initial']-initial)<1e-5
            first=ck['next']
            assert first==len(history['steps'])+1 and first in (26,51,101,201,301,401,476)
            assert ck['anchor']==B1_SHA
            net.load_state_dict(ck['model'],strict=True)
            opt.load_state_dict(ck['opt'])
            if first>101:
                for q in co:q.requires_grad_(True)
            for group,n in [(ad,first-1),(co,max(0,first-101))]:
                assert all((opt.state[q]['step'].item()==n if n else q not in opt.state) for q in group)
            torch.set_rng_state(ck['cpu_rng'])
            torch.cuda.set_rng_state(ck['gpu_rng'])
            random.setstate(ck['py_rng'])
            rs=ck['np_rng']
            np.random.set_state((rs[0],np.asarray(rs[1],dtype=np.uint32),*rs[2:]))
            assert (net.mu.detach().cpu()==torch.tensor(history['monitor'][-1]['mu'])).all()
            doc.update(history)
            doc.setdefault('resumptions',[]).append(dict(step=first,checkpoint_sha256=sha(checkpoint),previous_pid=doc['pid'],pid=os.getpid(),spent_s=doc['wall_s']))
            doc.update(status='running',pid=os.getpid())
            initial=doc['initial']
            best=doc['best']
            start-=doc['wall_s']
            del ck,history
            print('RESUME',first,flush=True)
            emit()
        for j in range(first,501):
            assert os.getppid()==int(os.environ['KV_SUPERVISOR'])
            torch.cuda.synchronize()
            t0=time.perf_counter()
            lr,clr=align._schedule(j,True,co,opt)
            opt.zero_grad(set_to_none=True)
            net.deltas.clear()
            torch.cuda.reset_peak_memory_stats()
            pre=torch.cuda.memory_allocated()
            batch=stream.batch(j)
            loss,metrics=align._forward(net,head,batch,stream.bank)
            gates.append(align._gate_samples(net))
            loss.backward()
            mu_norm=net.mu.grad.detach().norm()
            ga=torch.nn.utils.clip_grad_norm_(ad,1.)
            gc_norm=torch.nn.utils.clip_grad_norm_(co,1.) if clr else ga.new_zeros(())
            values=torch.cat((metrics[:5],ga[None],gc_norm[None],metrics[5:]))
            assert torch.isfinite(torch.cat((values,gates[-1].flatten(),mu_norm[None]))).all()
            assert not any(p.grad is None for p in ad) and not any((p.grad is None)==bool(clr) for p in co)
            assert mu_norm>0 and float(values[7])==657.
            if doc['intervals']:
                assert float(values[0])<=max(1.,8.*doc['intervals'][0]['total'])
            opt.step()
            torch.cuda.synchronize()
            dt=time.perf_counter()-t0
            peak=torch.cuda.max_memory_allocated()
            r=dict(zip(align.NAMES,values.tolist()))
            r.update(step=j,lr_adapter=lr,lr_core=clr,mu_grad_norm=float(mu_norm),step_s=dt,baseline_mib=pre/U,
                peak_mib=peak/U,increment_mib=(peak-pre)/U,reserved_mib=torch.cuda.max_memory_reserved()/U)
            doc['steps'].append(r)
            del batch,loss,metrics
            if j==1:
                assert opt.state[net.mu]['step'].item()==1 and not any(t in opt.state for t in co)
                print('STEP1',r,flush=True)
            if j%25:
                if j==1 or j%5==0:emit()
                continue
            interval=doc['steps'][-25:]
            agg={k:float(np.mean([m[k] for m in interval])) for k in (*align.NAMES,'step_s','mu_grad_norm')}
            agg.update(step=j,lr_adapter=lr,lr_core=clr,peak_mib=max(a['peak_mib'] for a in interval),
                adapter_clip_rate=sum(a['grad_norm_adapter']>1 for a in interval)/25,core_clip_rate=sum(a['grad_norm_core']>1 for a in interval)/25,
                gate_delta=align._quantiles(gates),holdout_cos=monitor(j))
            gates.clear()
            doc['intervals'].append(agg)
            sc=agg['holdout_cos']
            agg['guard_floor']=align._assert_holdout(initial,best,sc)
            assert agg['total']<=2.*doc['intervals'][0]['total']
            if sc>best:
                best=sc
                doc.update(best=best,best_step=j)
            emit()
            print('STEP',j,'loss',agg['total'],'holdout',sc,'sentinel',doc['monitor'][-1]['hepaticvessel_242'],'Lung',doc['monitor'][-1]['lung_median'],'sec',agg['step_s'],'MiB',agg['peak_mib'],flush=True)
            if j in (25,50,100,200,300,400,475):
                rs=np.random.get_state()
                align._save(dict(model=net.state_dict(),opt=opt.state_dict(),next=j+1,history=doc,anchor=B1_SHA,
                    cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(),py_rng=random.getstate(),
                    np_rng=(rs[0],rs[1].tolist(),*rs[2:])),checkpoint)
        assert all(opt.state[p]['step'].item()==n for group,n in [(ad,500),(co,400)] for p in group)
        assert all(torch.isfinite(t).all() for t in net.state_dict().values())
        assert not ENDPOINT.exists()
        align._save(net.state_dict(),ENDPOINT)
        doc.update(status='complete',endpoint=ENDPOINT.name,endpoint_sha256=sha(ENDPOINT),endpoint_step=500,
                   peak_mib=max(a['peak_mib'] for a in doc['steps']),active_s=sum(a['step_s'] for a in doc['steps']),
                   mu_values_changed=int((net.mu.detach()!=math.log(8.)).sum()),adapter_updates=500,core_updates=400)
        emit()
        print('TRAIN COMPLETE',doc['endpoint_sha256'],doc['wall_s'],flush=True)
    except BaseException as ex:
        doc.update(status='stopped',error=repr(ex))
        emit()
        raise
if __name__=='__main__':
    from torch.nn.attention import sdpa_kernel, SDPBackend
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        main()
