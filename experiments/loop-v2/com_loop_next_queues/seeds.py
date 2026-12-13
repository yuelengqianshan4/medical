"""Stage E3. Match each S0/H6 pair by seed. Only one GPU 3 worker at a time."""
from isolate import *
from concurrent.futures import ThreadPoolExecutor
import math
import traceback
import numpy as np

EXT=D/'com_loop_4090_ext'
STAGES=('step1','step20','epoch15','done')
STEPS=(1,21,3750,37500)
SEEDS=(29,43)
REPORT=X/'LUNG_MULTISEED_S29_S43_CLEAN_BENCHMARK.json'
S17=REPO/'outputs/engineer/com-loop-clean/A6000s/LUNG_150EP_CLEAN_NATIVE_BENCHMARK.json'
OLD_H4='LUNG_4090_SAMEHOST_S0_VS_H4X3_BENCHMARK.json'
OLD_F='LUNG_4090_SAMEHOST_F6X2_BENCHMARK.json'

def arguments(seed):
    assert seed in SEEDS
    return options(X/f's{seed}',G3,seed,.88)

def trainer_type(nt,arm,seed):
    base=nt.TRAINERS[S] if arm==S else ns.trainer_type(nt,arm,SPECS[arm]['kind'])
    class Seeded(base):
        # StageC_S0 hard-codes 17. Preserve all checks and instrumentation for the actual seed.
        def on_train_start(self):
            self.save_every=5
            nt.COLIPRIPrimusTrainer.on_train_start(self)
            assert (self.training_seed,self.num_epochs,self.num_iterations_per_epoch,
                    self.num_val_iterations_per_epoch,self.warmup_duration_whole_net,self.initial_lr,
                    self.weight_decay,self.enable_deep_supervision,self.oversample_foreground_percent,
                    self.probabilistic_oversampling,self.batch_size)==(seed,150,250,50,15,1e-4,.05,False,.33,False,2)
            assert not self.is_ddp and self._do_i_compile() and self.grad_scaler.is_enabled()
            for loader,count in ((self.dataloader_train,12),(self.dataloader_val,6)):
                assert isinstance(loader,nt.MultiThreadedAugmenter) and loader.num_processes==count
            self.model=self.network._orig_mod
            eva=self.model.eva if self.arm==S else self.model.encoder.eva
            for name in ('drop_path1','drop_path2'):
                rates=[getattr(getattr(block,name),'drop_prob',0.) for block in eva.blocks]
                assert np.allclose(rates,np.linspace(0,.2,16))
            assert all(p.requires_grad for p in self.model.parameters())
            scaler=nt.ObservedScaler('cuda')
            scaler.load_state_dict(self.grad_scaler.state_dict())
            self.grad_scaler=scaler
            self.tracker=nt.UpdateTracker(self.model,self.optimizer)
            self.train_stream,self.val_stream=sha256(),sha256()
            self.publish('training',decoder_sha256=nt.decoder_sha(self.model),
                parameters=sum(p.numel() for p in self.model.parameters()),
                proximal_parameters=sum(p.numel() for p in self.tracker.params),
                train_worker_seeds=self.dataloader_train.seeds,val_worker_seeds=self.dataloader_val.seeds,
                loss=type(self.loss._orig_mod).__name__,drop_path=rates,gate_stride=nt.GATE_STRIDE,
                patch_size=self.configuration_manager.patch_size,batch_size=self.batch_size,
                oversample_foreground_percent=self.oversample_foreground_percent,
                output_folder=str(self.output_folder),seed=self.training_seed)

        def barrier(self,name,**metrics):
            # A serial pair never waits on a sibling. Verify the second against the first here.
            self.publish('training',**metrics)
            check(self.report,self.progress_path.parent,seed,self.arm,name)

    Seeded.__name__=base.__name__
    return Seeded

def check(row,out,seed,arm,stage):
    assert row['seed']==seed and row['source_sha256']==SPECS[arm]['sha256'] and row['gpu_uuid']==G3
    assert row['steps']==STEPS[STAGES.index(stage)] and math.isfinite(row['train_loss'])
    if stage!='step1':
        assert row['updates']>0 and math.isfinite(row['grad_norm'])
    for key,num,seq in [('train_worker_seeds',12,1),('val_worker_seeds',6,2)]:
        assert row[key]==np.random.SeedSequence([seed,0,0,seq]).generate_state(num).tolist()
    event=out/f'Lung_{stage}.json'
    reference=load(event)
    if arm==S:
        assert not reference
        reference=dict(dataset='Lung',stage=stage,seed=seed,arms={})
    else:
        assert reference['seed']==seed and set(reference['arms'])=={S}
        cs.portable.check_pair([reference['arms'][S],row],stage)
        reference['paired']=True
    reference['arms'][arm]={k:v for k,v in row.items() if k!='history'}
    save(event,reference)

def worker(seed,arm):
    a=arguments(seed)
    assert arm in (S,H6) and int(os.environ['PRIMUS_SEED'])==seed
    verify_worker(G3)
    import torch
    flags=cs.portable.configure_compiler()
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(a.mem_fraction,0)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:
        torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic=False
    torch.backends.cudnn.benchmark=True
    ne=ns.configure_paths(a)
    import native_train as nt
    spec=SPECS[arm]
    plans,data,digest=ns.get_plan(a,'Lung',arm,spec)
    cls=trainer_type(nt,arm,seed)
    tr=cls(plans,'3d_fullres',0,data,device=torch.device('cuda',0))
    path=a.out/f'Lung_{arm}_150ep.json'
    assert not path.exists() and not any(Path(tr.output_folder).glob('checkpoint_*'))
    tr.dataset,tr.progress_path,tr.steps='Lung',path,0
    tr.report=dict(dataset='Lung',arm=arm,kind=spec['kind'],seed=seed,started_at=time.time(),history=[],
        epoch=0,val_pseudo_dice=None,memory_disabled=False,host=os.uname().nodename,
        gpu_name=torch.cuda.get_device_name(0),gpu_uuid=G3,compiler_flags=flags)
    try:
        tr.publish('initializing',checkpoint_path=spec['path'],source_sha256=digest)
        with ThreadPoolExecutor(max_workers=1) as tr.digest_pool:
            tr.run_training()
        assert tr.current_epoch==150 and tr.steps==37500 and tr.training_seed==seed
        check(tr.report,a.out,seed,arm,'done')
        assert int(tr.fold)==0 and tuple(tr.configuration_manager.patch_size)==(160,)*3
        assert tuple(tr.inference_allowed_mirroring_axes or ())==(0,1,2)
        folder=Path(tr.output_folder)/'validation'
        assert not (folder/'summary.json').exists()
        tr.publish('validating')
        tr.perform_actual_validation(save_probabilities=False)
        prep,cases=ne._fold(a.out,'Lung')
        values=ne._score_official('Lung',folder,prep,cases,ne._pilot(a.out))
        save(a.out/f'validation_{arm}.json',dict(seed=seed,arm=arm,folder=str(folder),
            **ne._summarize(values),cases=values))
        tr.publish('done')
    except BaseException as exc:
        tr.publish('failed',error=repr(exc))
        tr._shutdown_dataloaders()
        raise

def aggregate(pairs,keys):
    ids=sorted(pairs[keys[0]]['arms'][S]['cases'])
    assert len(ids)==13
    idx=np.random.default_rng(17).integers(len(ids),size=(10000,len(ids)))
    result={}
    for metric in ('dice','nsd'):
        def values(k,a):
            rows=pairs[k]['arms'][a]['cases']
            assert sorted(rows)==ids
            return [rows[case]['regions']['tumor'][metric] for case in ids]
        scores={a:np.array([values(k,a) for k in keys],dtype=float) for a in (S,H6)}
        assert all(np.isfinite(x).all() for x in scores.values())
        delta=100*(scores[H6]-scores[S])
        result[metric]=dict(mean_pct={a:100*float(x.mean()) for a,x in scores.items()},
            mean_delta_pp=float(delta.mean()),by_seed_delta_pp=delta.mean(axis=1).tolist(),
            ci95_pp=np.percentile(delta.mean(axis=0)[idx].mean(axis=1),[2.5,97.5]).tolist())
    return result

def summarize(done):
    base=load(S17)
    pairs={'17':dict(host='A6000s',arms={a:base['views']['official_8view']['arms'][a] for a in (S,H6)})}
    import native_eval as ne
    for seed in SEEDS:
        if [seed,H6] not in done:
            continue
        out=arguments(seed).out
        rows={arm:load(out/f'validation_{arm}.json') for arm in (S,H6)}
        assert all(load(out/f'Lung_{stage}.json')['paired'] for stage in STAGES)
        pairs[str(seed)]=dict(host='4090s',arms=rows,paired_vs_S0=ne._paired(rows[S]['cases'],rows[H6]['cases']))
    if len(pairs)==3:
        save(REPORT,dict(status='complete',dataset='Lung',seed17_source_sha256=sha(S17),gpu_uuid=G3,
            seeds=[17,29,43],new_seeds=[29,43],fold=0,epochs=150,n_cases=13,grid='native',
            primary='official_8view',nsd_mm=2,per_seed=pairs,
            same_host_4090s=aggregate(pairs,['29','43']),three_seed=aggregate(pairs,['17','29','43']),
            bootstrap=dict(draws=10000,seed=17,unit='paired patients, same resample across fixed seeds',
                 contrast='H6 minus S0. Both arms paired by host within each seed. Seed 17 uses archived A6000s.')))

def preflight():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert sha(S17)=='9934f56457c8777a98035cb31ecd39ebfd3950b04f4567f24b3446a08224071d'
    assert load(S17)['status']=='complete'
    for seed in SEEDS:
        a=arguments(seed)
        os.environ.update(prepare(a,'Lung'))
        ne=ns.configure_paths(a)
        _,ids=ne._fold(a.out,'Lung')
        assert ids==load(S17)['case_ids']
        import native_train as nt
        for arm in (S,H6):
            ns.get_plan(a,'Lung',arm,SPECS[arm])
            assert trainer_type(nt,arm,seed).arm==arm
    p=load(S17)['views']['official_8view']
    agg=aggregate({'17':p},['17'])
    assert abs(agg['dice']['mean_delta_pp']-p['paired_vs_S0'][H6]['mean_fg_dice']['delta_pp'])<1e-8
    save(X/'seeds_cpu_checks.json',dict(status='passed',cases=ids,seed17=agg,
        weights={k:SPECS[k]['sha256'] for k in (H6,S)},seeds=SEEDS))

def main():
    lock=locked()
    doc=provenance()
    done=[]
    jobs={}
    def emit(status,**kw):
        doc.update(status=status,updated=time.time(),completed=done,**kw)
        save(X/'queue3.json',doc)
    try:
        subprocess.run([sys.executable,'-B',__file__,'cpu'],check=True)
        emit('checked',uuid=G3,seeds=SEEDS,order=[[s,a] for s in SEEDS for a in (S,H6)],mode='one worker at a time')
        if '--test' in sys.argv:
            return
        while True:
            prev=load(EXT/'e2.json')
            emit('waiting_predecessor',previous_status=prev.get('status'),previous_pid=load(EXT/'queue.json').get('pid'),
                previous_workers=prev.get('workers'),gpu=device(G3))
            if prev.get('status')=='complete' and all(load(EXT/k).get('status')=='complete' for k in (OLD_H4,OLD_F)):
                break
            time.sleep(5)
        for seed in SEEDS:
            a=arguments(seed)
            env=prepare(a,'Lung')
            for arm in (S,H6):
                key=f'{seed}_{arm}'
                while True:
                    g=device(G3)
                    if idle(g):
                        break
                    emit('waiting_exclusive',phase=key,gpu=g)
                    time.sleep(5)
                assert not (a.out/f'Lung_{arm}_150ep.json').exists()
                p=child(__file__,['worker',seed,arm],env,G3,X/'logs'/f'{key}.log')
                jobs[key]=p
                emit('running',phase=key,worker=p.pid,admission=g,gpu=g)
                while p.poll() is None:
                    g=device(G3,[p.pid])
                    exclusive(g)
                    emit('running',gpu=g)
                    try:
                        p.wait(timeout=7)
                    except subprocess.TimeoutExpired:
                        pass
                assert p.returncode==0 and load(a.out/f'Lung_{arm}_150ep.json')['status']=='done'
                done.append([seed,arm])
        os.environ.update(env)
        ns.configure_paths(a)
        summarize(done)
        assert load(REPORT)['status']=='complete'
        emit('complete',result=REPORT.name)
    except BaseException:
        emit('stopped',error=traceback.format_exc())
        raise
    finally:
        cs.portable.stop_jobs(jobs)

if __name__=='__main__':
    if sys.argv[1:2]==['cpu']:
        preflight()
    elif sys.argv[1:2]==['worker']:
        worker(int(sys.argv[2]),sys.argv[3])
    else:
        main()
