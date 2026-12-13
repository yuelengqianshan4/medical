"""Native 150ep Lung controls with a step-21 scheduling decision on GPU 3."""
from common import *
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import math
import signal
import clean_seg as cs
import clean_seg_native as native

S='S0'
H4=native.H4
REF=D/'nnunet_stagec/reference'
SPECS={S:dict(path=str(WEIGHTS),sha256=cs.S0_HASH,kind='Official_CRM'),
       F:dict(path=str(X/(F+'.pt')),sha256=F_SHA,kind=KIND)}
BENCH={H4:'LUNG_4090_SAMEHOST_S0_VS_H4X3_BENCHMARK.json',
       F:'LUNG_4090_SAMEHOST_F6X2_BENCHMARK.json'}

def args(out,dual=True):
    return SimpleNamespace(root=ROOT,out=out,uuid=U,reference=REF,mode='lung4',
                           gpu=3,mem_fraction=.44 if dual else .88)

def decision(rates):
    assert len(rates)==2 and all(math.isfinite(x) and x>0 for x in rates)
    return 'dual' if sum(rates)>=2.6 and min(rates)>=1.3 else 'S0_then_F'

def prepare(out):
    if out!=X:
        out.mkdir(exist_ok=True)
        folder=out/'nnUNet_preprocessed'
        if not folder.exists():
            folder.symlink_to(X/folder.name,target_is_directory=True)
    env=cs.environment(args(out))
    assert env['nnUNet_n_proc_DA']=='12' and env['PRIMUS_SEED']=='17'
    return env

def worker(out,arm):
    import torch
    assert os.environ['CUDA_VISIBLE_DEVICES']==U and torch.cuda.device_count()==1
    assert 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==U
    a=args(out,out==X)
    spec=SPECS[arm]
    flags=cs.portable.configure_compiler()
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(a.mem_fraction,0)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:
        torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic=False
    torch.backends.cudnn.benchmark=True
    ne=native.configure_paths(a)
    import native_train as nt
    plans,data,digest=native.get_plan(a,'Lung',arm,spec)
    parent=nt.TRAINERS[S] if arm==S else native.trainer_type(nt,arm,KIND)

    class EndProbe(Exception):
        pass
    class Observed(parent):
        def barrier(self,name,**metrics):
            super().barrier(name,**metrics)
            if name=='step20' and arm==F and out==X and read(X/'Lung_step20.json')['decision']!='dual':
                raise EndProbe()

        def train_step(self,batch):
            result=super().train_step(batch)
            if self.steps==22:
                assert math.isfinite(float(result['loss']))
                self.publish('training',after_step20=self.steps,step22_loss=float(result['loss']))
            return result

    Observed.__name__=parent.__name__
    tr=Observed(plans,'3d_fullres',0,data,device=torch.device('cuda',0))
    path=out/f'Lung_{arm}_150ep.json'
    if path.exists() or any(Path(tr.output_folder).glob('checkpoint_*')):
        raise FileExistsError(path)
    tr.dataset,tr.progress_path,tr.steps='Lung',path,0
    tr.report=dict(dataset='Lung',arm=arm,kind=spec['kind'],started_at=time.time(),history=[],
        epoch=0,val_pseudo_dice=None,memory_disabled=False,host=os.uname().nodename,
        gpu_name=torch.cuda.get_device_name(0),gpu_uuid=U,compiler_flags=flags,mem_fraction=a.mem_fraction)
    try:
        tr.publish('initializing',checkpoint_path=spec['path'],source_sha256=digest)
        with ThreadPoolExecutor(max_workers=1) as tr.digest_pool:
            tr.run_training()
        assert tr.current_epoch==150 and tr.steps==37500
        tr.publish('validating')
        ne.validate(tr,'Lung',arm)
        tr.publish('done')
    except EndProbe:
        assert tr.steps==21 and arm==F and out==X
        tr._shutdown_dataloaders()
        tr.publish('probe_complete')
    except BaseException as exc:
        tr.publish('failed',error=repr(exc))
        tr._shutdown_dataloaders()
        raise

def benchmark(out,opponent):
    ne=native.configure_paths(args(out))
    prep,cases=ne._fold(out,'Lung')
    pilot=ne._pilot(out)
    sources={}
    stats={}
    for arm,base in [(S,X),(opponent,LUNG if opponent==H4 else out)]:
        row=read(base/f'Lung_{arm}_150ep.json')
        assert row['gpu_uuid']==U and row['steps']==37500 and row['status']=='done'
        if arm==H4:
            assert row['source_sha256']==read(OLD/'clean_weights.json')['arms'][H4]['sha256']
            old=read(LUNG/native.filename('lung4','Lung'))
            assert old['status']=='complete' and old['case_ids']==cases
            values=old['views'][ne.PRIMARY]['arms'][arm]['cases']
        else:
            assert row['source_sha256']==SPECS[arm]['sha256']
            meta=read(base/f'validation_Lung_{arm}.json')
            assert meta['arm']==arm and meta['dataset']=='Lung'
            values=ne._score_official('Lung',Path(meta['folder']),prep,cases,pilot)
        assert sorted(values)==cases
        sources[arm]={k:row[k] for k in ('stream_sha256','val_stream_sha256','decoder_sha256','source_sha256','host','gpu_uuid')}
        stats[arm]=dict(**ne._summarize(values),cases=values)
    for k in ('stream_sha256','val_stream_sha256','decoder_sha256','host','gpu_uuid'):
        assert sources[S][k]==sources[opponent][k]
    pair=ne._paired(stats[S]['cases'],stats[opponent]['cases'])
    save(X/BENCH[opponent],dict(status='complete',comparison='same-host GPU 3',dataset='Lung',seed=17,
        fold=0,epochs=150,n_cases=13,case_ids=cases,primary=ne.PRIMARY,grid='native',sources=sources,
        patch_size=[160]*3,tile_step_size=.5,gaussian=True,mirror_axes_primary=[0,1,2],
        nsd_tolerance_mm={'tumor':ne.MSD_TOL},bootstrap=dict(draws=ne.BOOTSTRAPS,seed=17,unit='patient'),
        views={ne.PRIMARY:dict(arms=stats,paired_vs_S0={opponent:pair})}))

def run_wave(out,arms):
    env=prepare(out)
    a=args(out,out==X)
    live={}
    phases=['step1','step20','epoch15']
    active=list(arms)
    paths={arm:out/f'Lung_{arm}_150ep.json' for arm in arms}
    assert not any(p.exists() for p in paths.values())
    for stage in phases:
        assert not (out/f'Lung_{stage}.release').exists()
    while True:
        admission=gpu()
        if idle(admission):
            break
        save(X/'e2.json',dict(status='waiting_for_exclusive',gpu=admission))
        time.sleep(10)
    started=time.time()
    def spawn(arm):
        with (out/'logs'/f'{arm}.log').open('ab') as log:
            return subprocess.Popen([sys.executable,'-B','-u',__file__,'worker',str(out),arm],
                env=dict(env,CUDA_VISIBLE_DEVICES=U,NVIDIA_VISIBLE_DEVICES=U),stdout=log,
                stderr=subprocess.STDOUT,start_new_session=True)
    try:
        for arm in arms:
            live[arm]=spawn(arm)
        route='probing' if out==X else 'solo_F'
        next_check=0
        checked=False
        while True:
            rows={arm:read(p) if p.is_file() else {} for arm,p in paths.items()}
            for arm,p in live.items():
                if p.poll() not in (None,0) or rows[arm].get('status')=='failed':
                    raise RuntimeError(f'{arm} exited, inspect {out}/logs/{arm}.log')
            if time.time()>next_check:
                g=gpu([p.pid for p in live.values() if p.poll() is None])
                assert not g['other_compute_pids'] and g['temp_c']<89 and g['free_mib']>=2048,g
                save(X/'e2.json',dict(status='running',admission=admission,gpu=g,route=route,
                    started=started,workers={k:p.pid for k,p in live.items()},active=active,
                    out=out.name,steps={k:r.get('steps') for k,r in rows.items()}))
                next_check=time.time()+8
            if phases and all(rows[k].get('status')=='waiting_'+phases[0] for k in active):
                stage=phases.pop(0)
                data={k:rows[k] for k in active}
                ref=cs.check_stage(a,'Lung',stage,data,SPECS)
                prev=read(LUNG/f'Lung_{stage}.json')['arms'][H4]
                for row in data.values():
                    cs.portable.check_pair([prev,row],stage)
                g=gpu([p.pid for p in live.values()])
                assert not g['other_compute_pids'] and set(g['our_compute_pids'])=={live[k].pid for k in active},g
                receipt=dict(stage=stage,dataset='Lung',timestamp=time.time(),gpu=g,reference=ref,arms=data)
                if stage=='step20':
                    rates=[v['concurrent_steps_per_second'] for v in data.values()]
                    if out==X:
                        route=decision(rates)
                        if route!='dual':
                            active=[S]
                    receipt.update(decision=route,aggregate_steps_per_second=sum(rates),minimum_per_worker=min(rates))
                save(out/f'Lung_{stage}.json',receipt)
                (out/f'Lung_{stage}.release').touch(exist_ok=False)
                print(stage,route,flush=True)
                next_check=0
            if not checked and 'step20' not in phases and all(rows[k].get('after_step20')==22 for k in active):
                if route!='S0_then_F' or (live[F].poll()==0 and rows[F].get('status')=='probe_complete'):
                    g=gpu([live[k].pid for k in active])
                    assert not g['other_compute_pids'] and len(g['our_compute_pids'])==len(active)
                    save(out/'after_step20.json',dict(status='training',route=route,active=active,gpu=g,
                        losses={k:rows[k]['step22_loss'] for k in active},step=22,time=time.time()))
                    checked=True
            if all(p.poll()==0 for p in live.values()):
                assert not phases and checked
                break
            time.sleep(.25 if not checked else 3)
        final={k:read(paths[k]) for k in active}
        cs.check_stage(a,'Lung','done',final,SPECS)
        for k in active:
            assert final[k]['status']=='done'
        if S in active:
            benchmark(X,H4)
        if F in active:
            benchmark(out,F)
        return route
    finally:
        cs.portable.stop_jobs(live)

def launch():
    assert read(RESULT)['status']=='complete'
    def stop(*_):
        raise InterruptedError('queue interrupted')
    signal.signal(signal.SIGTERM,stop)
    if run_wave(X,[S,F])=='S0_then_F':
        run_wave(X/'solo_f',[F])
    assert all(read(X/p)['status']=='complete' for p in BENCH.values())
    save(X/'e2.json',dict(status='complete',benchmarks=BENCH))

def test():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert decision([1.3,1.3])=='dual' and decision([1.29,1.5])=='S0_then_F'
    assert decision([1.25,1.29])=='S0_then_F'
    env=prepare(X)
    os.environ.update(env)
    ne=native.configure_paths(args(X))
    prep,cases=ne._fold(X,'Lung')
    import native_train as nt
    for arm,spec in SPECS.items():
        plans,data,digest=native.get_plan(args(X),'Lung',arm,spec)
        assert digest==spec['sha256']
    assert native.trainer_type(nt,F,KIND).arm==F
    for stage in ('step1','step20','epoch15','done'):
        orig=cs.reference_row(REF,'Lung',stage)
        last=read(LUNG/f'Lung_{stage}.json')['arms'][H4] if stage!='done' else read(LUNG/f'Lung_{H4}_150ep.json')
        cs.portable.check_pair([orig,last],stage)
    assert len(cases)==13
    save(X/'lung_checks.json',dict(status='passed',original_code=cs.sources(),sha=sha(__file__),
        stream_sha256=last['stream_sha256'],val_stream_sha256=last['val_stream_sha256'],cases=cases))

if __name__=='__main__':
    if sys.argv[1]=='test':
        test()
    elif sys.argv[1]=='worker':
        worker(Path(sys.argv[2]),sys.argv[3])
    else:
        launch()
