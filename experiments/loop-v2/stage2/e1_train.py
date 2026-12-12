"""Supervised Stage-2 E1 training and the shared per-arm one-shot wall-clock guard."""
import argparse
import contextlib
import datetime
import fcntl
import hashlib
import json
import os
import random
import select
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

STAGE2_ROOT = Path('/data2/primus-baseline/loop-v2/stage2')
STAGE1_ROOT = STAGE2_ROOT.parent / 'stage1'
ARMS = ('S0','S2','S2a','S1','S1c','S1f')
PHASES = ('align','train','eval')
PHASE_ARMS = ('S1','S1c','S1f')
ANCHOR_ARMS = ('S1','S1c')
MAX_WALL = 3150.
N_STEPS, BATCH, WARMUP, SEED = 3750, 4, 375, 17
ONLINE_EVERY, ONLINE_STEPS = 625, 32
PEAK = 1e-4 * (4/2)**.5
PROTOCOL = 'E1-B4-seed17-cumulativeFG033-v1'


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def json_atomic(path,obj):
    tmp=path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n')
    os.replace(tmp,path)


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):
            h.update(block)
    return h.hexdigest()


def signature(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _pid_stamp(pid):
    # Linux /proc stat field 22, independent of parenthesized process name.
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]


def _physical_gpu():
    token=os.environ.get('CUDA_VISIBLE_DEVICES','').strip()
    if token in ('0','1'):
        return int(token)
    if token.startswith('GPU-') and ',' not in token:
        text=subprocess.run(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],
                            check=True,capture_output=True,text=True,timeout=5).stdout
        matches=[int(s.split(',')[0]) for s in text.splitlines() if s.split(',')[1].strip().startswith(token)]
        if len(matches)==1 and matches[0] in (0,1):
            return matches[0]
    raise ValueError('Each E1 process requires one visible physical A6000s GPU (0 or 1)')


class ArmJob:
    def __init__(self,arm,phase,directory,start,allowance,physical):
        self.arm,self.phase,self.directory=arm,phase,directory
        self.started,self.allowance,self.physical=start,allowance,physical

    def check(self):
        if time.monotonic()-self.started>=self.allowance:
            raise TimeoutError(f'{self.arm} {self.phase} exhausted its active wall-clock allowance')


def _mark_stopped(directory, arm, event):
    path = directory / (event['phase'] + '.json')
    summary = json.loads(path.read_text()) if path.exists() else {'arm': arm}
    summary.update(status=event['status'], ended_utc=event['ended_utc'],
                   phase_wall_seconds=event['wall_seconds'], error=event.get('error'))
    json_atomic(path, summary)


def _watch(path, run_id, pid, pid_stamp, deadline):
    # An independent CPU process also enforces the deadline during a blocked CUDA operation.
    timeout = max(0., deadline - time.monotonic())
    ready = select.select([sys.stdin.buffer], [], [], timeout)[0]
    if ready and sys.stdin.buffer.read(1) == b'1':
        return  # The owner finalized the ledger itself.
    status = 'interrupted' if ready else 'timed_out'
    error = 'Owner exited before committing its outcome' if ready else 'Cumulative arm wall-clock limit reached'
    ledger = json.loads(path.read_text())
    event = ledger['events'][-1]
    if event['id'] != run_id or event['status'] != 'running':
        return
    if not ready:
        try:
            if _pid_stamp(pid) == pid_stamp:
                os.kill(pid, signal.SIGKILL)
        except (FileNotFoundError, ProcessLookupError):
            pass
    elapsed = min(event['allowance_seconds'], max(0., time.monotonic() - event['started_monotonic']))
    with (path.parent / 'process.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = json.loads(path.read_text())
        event = ledger['events'][-1]
        if event['id'] == run_id and event['status'] == 'running':
            event.update(status=status, error=error, ended_utc=utc(), wall_seconds=elapsed)
            ledger['charged_seconds'] = sum(x.get('wall_seconds', 0.) for x in ledger['events'])
            json_atomic(path, ledger)
            _mark_stopped(path.parent, ledger['arm'], event)


def compile_policy(arm, phase):
    if (arm, phase) not in (('S1', 'train'), ('S1c', 'align'), ('S1c', 'train')):
        return contextlib.nullcontext()
    from torch._inductor import config
    keys = [key for key in config.get_config_copy()
            if key.rsplit('.', 1)[-1] in ('mix_order_reduction', 'mix_order_reductions')]
    if len(keys) != 1:
        raise RuntimeError(f'Cannot identify the Inductor mixed-order reduction setting: {keys}')
    return config.patch({keys[0]: False})


@contextlib.contextmanager
def arm_job(arm,phase):
    if arm not in ARMS or phase not in PHASES or (phase=='align' and arm not in ('S2a','S1c')):
        raise ValueError('Unexpected E1 arm or phase')
    physical=_physical_gpu()
    directory=STAGE2_ROOT/arm
    directory.mkdir(parents=True,exist_ok=True)
    lockdir=STAGE2_ROOT/'locks'; lockdir.mkdir(exist_ok=True)
    path=directory/'budget.json'
    with (lockdir/f'gpu{physical}.lock').open('a+') as gpu_lock, (directory/'process.lock').open('a+') as arm_lock:
        for lock in (gpu_lock,arm_lock):
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ledger=json.loads(path.read_text()) if path.exists() else {'arm':arm,'arm_limit_seconds':MAX_WALL,'events':[]}
        if ledger['arm']!=arm or ledger['arm_limit_seconds']!=MAX_WALL:
            raise ValueError('Arm budget identity mismatch')
        events=ledger['events']
        if any(r['phase']==phase or r['status']!='complete' for r in events):
            raise RuntimeError('This phase already ran or the arm has an incomplete prior phase; one-shot dispatch refused')
        phase_outputs = {'align': ('align.json', 'aligned.safetensors'), 'train': ('train.json', 'checkpoint_final.pt'),
                         'eval': ('eval.json', 'eval_cases')}
        if any((directory / name).exists() for name in phase_outputs[phase]):
            raise RuntimeError(f'Existing {arm}/{phase} artifacts lack a matching clean dispatch; duplicate work refused')
        completed={r['phase'] for r in events}
        required={'align'} if phase=='train' and arm in ('S2a','S1c') else ({'train'} if phase=='eval' else set())
        if not required.issubset(completed):
            raise RuntimeError(f'{arm} {phase} requires completed {sorted(required)}')
        used=sum(r['wall_seconds'] for r in events)
        allowance=MAX_WALL-used
        if allowance<=0:
            raise TimeoutError(f'No active wall budget remains for {arm}')
        start=time.monotonic()
        run_id=uuid.uuid4().hex
        event={'id':run_id,'phase':phase,'status':'running','started_utc':utc(),'started_monotonic':start,'gpu':physical,'pid':os.getpid(),
               'charged_before_seconds':used,'allowance_seconds':allowance}
        events.append(event); ledger['charged_seconds']=used
        json_atomic(path,ledger)
        watchdog=None
        try:
            watchdog=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--budget-watch',
                       str(path),run_id,str(os.getpid()),_pid_stamp(os.getpid()),str(start+allowance)],
                       stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
            job=ArmJob(arm,phase,directory,start,allowance,physical)
            with compile_policy(arm, phase):
                yield job
            job.check()
            event['status']='complete'
        except BaseException as err:
            event.update(status='timed_out' if isinstance(err,TimeoutError) else 'failed',
                         error_type=type(err).__name__,error=str(err))
            raise
        finally:
            event.update(ended_utc=utc(),wall_seconds=time.monotonic()-start)
            ledger['charged_seconds']=used+event['wall_seconds']
            json_atomic(path,ledger)
            if event['status'] != 'complete':
                _mark_stopped(directory, arm, event)
            if watchdog is not None:
                try:
                    watchdog.stdin.write(b'1')
                    watchdog.stdin.close()
                except BrokenPipeError:
                    pass


def environment():
    here=Path(__file__).resolve().parent
    for p in (here.parent,here.parent/'infra',here.parent/'stage1',here):
        s=str(p)
        if s not in sys.path:sys.path.insert(0,s)
    sys.dont_write_bytecode=True
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    import pilot_runner as pilot
    pilot.CACHE,pilot.BENCH=STAGE2_ROOT/'cache',STAGE2_ROOT/'infra'
    pilot.setup_env()
    return pilot


def device_setup(torch,job):
    if torch.cuda.device_count()!=1:
        raise ValueError('Each arm needs exactly one visible accelerator')
    dev=torch.device('cuda',0)
    torch.cuda.set_device(dev)
    p=torch.cuda.get_device_properties(dev)
    if p.major!=12 or 'RTX PRO 6000' not in p.name.upper():
        raise ValueError(f'Unexpected hardware {p.name}')
    import pilot_runner as pilot
    cap=pilot.gpu_budget(dev,fraction=.90,enforce=True)
    torch.manual_seed(SEED);torch.cuda.manual_seed(SEED);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    import torch._dynamo.config as dynamo
    if hasattr(dynamo,'recompile_limit'):
        dynamo.recompile_limit=max(dynamo.recompile_limit,32)
    return dev,{'physical_gpu':job.physical,'uuid':str(p.uuid),'name':p.name,'budget':cap}


def lr_for(step):
    return PEAK*(step/WARMUP) if step<=WARMUP else PEAK*((N_STEPS-step+1)/(N_STEPS-WARMUP+1))**.9


def forced_count(step,split):
    if split=='val':return 2
    # Exact decimal round-to-nearest of cumulative 4*.33*T (never a half tie).
    q=lambda t:(132*t+50)//100
    return q(step)-q(step-1)


def make_loader(data,split,workers,stage1):
    import numpy as np
    from data_stage import make_crop_loader
    nb=N_STEPS if split=='train' else 6*ONLINE_STEPS
    loader=make_crop_loader(batch_size=BATCH,num_workers=workers,n_batches=nb,seed=SEED,
                            split=split,data_dir=data,rank=0,world_size=1,prefetch_factor=2,pin_memory=True)
    plan=loader.dataset.plan
    by_case={}
    for i,row in enumerate(plan):
        step,slot=divmod(i,BATCH);step+=1
        row.update(global_step=step,global_slot=slot,force_requested=slot>=BATCH-forced_count(step,split),
                   force_class=None,selected_voxel=None)
        by_case.setdefault(row['case'],[]).append(i)
    for case,indices in by_case.items():
        bank={}
        if any(plan[i]['force_requested'] for i in indices):
            with np.load(STAGE1_ROOT/'fg_atomic_v1'/(case+'.npz'),allow_pickle=False) as archive:
                for c in (1,2,3):
                    a=archive[str(c)]
                    if a.ndim!=1 or a.dtype!=np.uint32:raise ValueError(f'Wrong coordinate bank for {case} class {c}')
                    if len(a):bank[c]=a
        for i in indices:
            row=plan[i];shape=np.asarray(row['volume_shape'],dtype=np.int64)
            pad=np.maximum(0,160-shape);lo=-pad//2;hi=shape+pad//2+pad%2-160
            rng=np.random.default_rng(np.random.SeedSequence([SEED,2,int(split=='val'),row['global_step'],row['global_slot']]))
            if row['force_requested'] and bank:
                c=tuple(bank)[int(rng.integers(len(bank)))]
                target=np.array(np.unravel_index(int(bank[c][int(rng.integers(len(bank[c])))]),tuple(shape)))
                origin=np.clip(target-80,lo,hi)
                row.update(force_class=c,selected_voxel=target.tolist())
            else:
                origin=rng.integers(lo,hi+1)
            row['start']=origin.tolist()
    q=sum(r['force_requested'] for r in plan)
    if len(plan)!=BATCH*nb or q!=(4950 if split=='train' else 384):raise ValueError('Unexpected E1 foreground quota')
    obs=stage1.empty_observation()
    meta={'patches':len(plan),'requested_slots':q,'requested_fraction':q/len(plan),'plan_sha256':signature(plan),
          'requested_by_class':{str(c):sum(r['force_class']==c for r in plan) for c in (1,2,3)},
          'patients':len(by_case),'queue_budget':loader.queue_budget}
    return loader,stage1.checked_stream(loader,obs),obs,meta


class AnchorCache:
    """The only cache accepted for the E1 VLM loss contains actual augmented training crop targets."""
    def __init__(self,torch,device,data_info,train_info,augmentation_sha,head):
        import stage0_symbasis as foundation
        import e1_models
        import align
        import triton
        self.torch,self.dev,self.head=torch,device,head
        self.teacher=None;self.hits=self.misses=0
        self.meta={'purpose':'E1 augmented training CT official frozen attention embedding',
                   'data_identity':data_info['source_inventory_sha256'],'data_manifest_sha256':data_info['manifest_sha256'],
                   'plan_sha256':train_info['plan_sha256'],'augmentation_sha256':augmentation_sha,
                   'augmentation_key':'(17<<32)|(one_based_step<<1)|0','foundation_sha256':file_sha(foundation.WEIGHTS),
                   'foundation_revision':foundation.REV,'seed':SEED,'batch':BATCH,'dtype':'bf16 autocast, Flash SDPA',
                   'torch':str(torch.__version__),'cuda':torch.version.cuda,'triton':str(triton.__version__),
                   'gpu_model':torch.cuda.get_device_name(device),'foundation_loader_sha256':file_sha(foundation.__file__),
                   'encoder_code_sha256':file_sha(e1_models.__file__),'pooler_code_sha256':file_sha(align.__file__),
                   'head':'native projector and AttentionPool1D'}
        self.directory=STAGE2_ROOT/'cache'/'e1_train_targets'/signature(self.meta)
        self.directory.mkdir(parents=True,exist_ok=True)

    def target(self,x,rows,step):
        import torch
        from e1_models import build,encoder_tokens
        key=signature({'meta':self.meta,'step':step,'rows':rows})
        path=self.directory/f'{step:04d}-{key}.pt'
        with (self.directory/f'{step:04d}.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if path.is_file():
                item=torch.load(path,map_location='cpu',weights_only=True)
                target=item['attention']
                if item['key']!=key or target.shape!=(BATCH,768) or target.dtype!=torch.float32 or not target.isfinite().all():
                    raise ValueError('Mismatched or invalid E1 training target')
                self.hits+=1
                return target.to(self.dev,non_blocking=True)
            if self.teacher is None:
                model=build('S0',self.dev,initialization=True).eval().requires_grad_(False)
                self.teacher=torch.compile(lambda ct:self.head(encoder_tokens(model,ct))[0],mode='default',dynamic=False)
            # x is the exact GPU tensor passed to the segmentation student.
            with torch.no_grad():
                target=self.teacher(x).detach().float()
            cpu=target.cpu()
            if cpu.shape!=(BATCH,768) or not cpu.isfinite().all():raise ValueError('Invalid official E1 teacher vectors')
            tmp=path.with_name(f'.{path.name}.{os.getpid()}.tmp')
            torch.save({'key':key,'step':step,'attention':cpu},tmp);os.replace(tmp,path)
            self.misses+=1
            return target


def _online(torch,ops,net,criterion,source,dev):
    from train import gpu_batch
    stat=torch.zeros(11,device=dev,dtype=torch.float64)
    net.eval()
    with torch.no_grad(),ops.sdpa_context('FLASH_ATTENTION'),torch.autocast('cuda',dtype=torch.bfloat16):
        for _ in range(ONLINE_STEPS):
            torch.compiler.cudagraph_mark_step_begin()
            x,seg=gpu_batch(next(source),BATCH,dev)
            logits=ops._logits(net(x));t=ops._targets(seg);pred=logits>0
            axes=(0,2,3,4)
            loss=criterion(logits,t)
            torch._assert_async(torch.isfinite(loss),'Nonfinite E1 online loss')
            stat[0]+=loss.detach().double()*BATCH;stat[1]+=BATCH
            stat[2:5]+=(pred&t).sum(axes);stat[5:8]+=pred.sum(axes);stat[8:11]+=t.sum(axes)
    v=stat.cpu().tolist()
    if int(v[1])!=128:raise RuntimeError('Each E1 online interval requires 128 crops')
    regions={}
    for i,name in enumerate(('kidney_and_masses','masses','tumor')):
        tp,pred,truth=(int(v[k+i]) for k in (2,5,8))
        regions[name]={'tp':tp,'fp':pred-tp,'fn':truth-tp,'dice':2*tp/(pred+truth) if pred+truth else None}
    net.train()
    scores=[r['dice'] for r in regions.values() if r['dice'] is not None]
    return {'iterations':ONLINE_STEPS,'patches':int(v[1]),'segmentation_loss':v[0]/v[1],
            'regions':regions,'mean_fg_dice':sum(scores)/len(scores) if scores else None}


def supervise(args,job):
    pilot=environment()
    import numpy as np
    import torch
    from torch.nn import functional as F
    from torch._dynamo.utils import counters
    import augmentation
    import train as stage1
    import blackwell_opt as ops
    from data_stage import stage_status
    from e1_models import build,encoder_tokens,forward_joint,parameter_groups,set_depth
    from align import SemanticHead
    device,hardware=device_setup(torch,job)
    random.seed(SEED);np.random.seed(SEED)
    data_info=stage_status()
    data=Path(data_info['data_dir']).resolve()
    if not data_info.get('staged') or not data.is_relative_to('/dev/shm/loop_v2_kits23'):
        raise ValueError('E1 requires the verified RAM-staged original fold')
    tr,train_it,tr_obs,tr_meta=make_loader(data,'train',args.workers,stage1)
    va,val_it,va_obs,va_meta=make_loader(data,'val',args.val_workers,stage1)
    aug_sha=file_sha(augmentation.__file__)
    stream_id=signature([PROTOCOL,data_info['source_inventory_sha256'],tr_meta['plan_sha256'],va_meta['plan_sha256'],aug_sha])
    # Compare a single immutable stream receipt even for concurrently starting arms.
    receipt=STAGE2_ROOT/'e1_sample_stream.json'
    with (STAGE2_ROOT/'locks'/'e1_sample_stream.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if receipt.exists():
            if json.loads(receipt.read_text())['signature']!=stream_id:raise ValueError('Cross-arm E1 sample/augmentation mismatch')
        else:
            json_atomic(receipt,{'signature':stream_id,'protocol':PROTOCOL,'training':tr_meta,'online':va_meta,'augmentation_sha256':aug_sha})
    model=build(args.arm,device,initialization=True).train()
    if args.arm in PHASE_ARMS:set_depth(model,args.arm,16)
    groups=parameter_groups(model)
    params=[p for p in model.parameters() if p.requires_grad]
    if not params:raise ValueError('No trainable E1 parameters')
    anchor=args.arm in ANCHOR_ARMS
    cache=None
    if anchor:
        head=SemanticHead(device).eval().requires_grad_(False)
        if any(p.requires_grad for p in head.parameters()):raise ValueError('E1 pooler and projector must be frozen')
        cache=AnchorCache(torch,device,data_info,tr_meta,aug_sha,head)
        # Joint student pass keeps the anchor differentiable with respect to the same encoder that produces logits.
        def joint(x):
            logits,tokens=forward_joint(model,x)
            return logits,head(tokens)[0]
        train_net=torch.compile(joint,mode='default',dynamic=False)
    else:
        train_net=torch.compile(model,mode='default',dynamic=False)
    val_net=torch.compile(model,mode='default',dynamic=False) if anchor else train_net
    criterion,dice_config=ops._region_loss();criterion=criterion.to(device)
    opt=torch.optim.AdamW(params,lr=PEAK,betas=(.9,.98),weight_decay=.05,fused=True)
    initial_breaks = counters['graph_break'].copy()

    def compile_record():
        breaks = counters['graph_break'] - initial_breaks
        return {'observed_graph_break_count':sum(breaks.values()), 'graph_break_reasons':{str(k):int(v) for k,v in breaks.items()},
                'scope':'process Dynamo counters since before first training forward, includes active teacher and online validation'}

    report={'arm':args.arm,'status':'training','protocol':PROTOCOL,'seed':SEED,'single_gpu':hardware,
            'schedule':{'steps':N_STEPS,'batch':BATCH,'patches':N_STEPS*BATCH,'warmup_updates':WARMUP,'lr_peak':PEAK,
                'poly_exponent':.9,'optimizer':'fused AdamW','betas':[.9,.98],'weight_decay':.05,'clip_norm':1.,
                'online_every_updates':ONLINE_EVERY,'online_per_interval':128,'precision':'BF16 autocast, Flash only, compile(default)'},
            'foreground':{'train_rule':'round(.33*4*i)-round(.33*4*(i-1)) per batch','online_rule':'2 of every 4',
                          'training':tr_meta,'online':va_meta},'augmentation_sha256':aug_sha,'sample_stream_sha256':stream_id,
            'trainable_parameters':sum(p.numel() for p in params),'parameter_groups':groups,'dice_config':dice_config,
            'loss_terms':{'segmentation':'native plan region Dice + BCE','attention_anchor_lambda':.1 if anchor else 0.,
                          'target':'official frozen 581-key CRM on the identical augmented training CT' if anchor else None},
            'shared_gradient_policy':'leaf 1/r hooks installed in e1_models.build' if anchor else 'factory train/freeze policy',
            'train_depth':16 if args.arm in PHASE_ARMS or args.arm=='S0' else 8,'online_validation':[],'intervals':[]}
    if cache:report['anchor_cache_provenance']=cache.meta
    json_atomic(job.directory/'train.json',report)
    stats=torch.zeros(4,device=device,dtype=torch.float64)
    count=0
    torch.cuda.reset_peak_memory_stats(device)
    for step in range(1,N_STEPS+1):
        job.check()
        batch=next(train_it)
        x,seg=stage1.gpu_batch(batch,BATCH,device)
        with torch.no_grad():
            x,seg=augmentation.augment(x,seg,step,0,base_seed=SEED)
        target=ops._targets(seg)
        opt.zero_grad(set_to_none=True);opt.param_groups[0]['lr']=lr_for(step)
        torch.compiler.cudagraph_mark_step_begin()
        with ops.sdpa_context('FLASH_ATTENTION'):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                ref=cache.target(x,tr.dataset.plan[(step-1)*BATCH:step*BATCH],step) if anchor else None
                # An uncached teacher can construct modules. Keep student stochasticity independent of cache hits.
                torch.manual_seed(SEED+step)
                if anchor:
                    y,attn=train_net(x)
                    regularizer=(1-F.cosine_similarity(attn.float(),ref.float(),dim=-1)).mean()
                else:
                    y=train_net(x);regularizer=None
                seg_loss=criterion(ops._logits(y),target)
                loss=seg_loss+.1*regularizer if anchor else seg_loss
            loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,foreach=True)
        torch._assert_async(torch.isfinite(loss.detach())&torch.isfinite(norm),'Nonfinite E1 objective or gradient')
        opt.step()
        stats[0]+=loss.detach().double();stats[1]+=seg_loss.detach().double();stats[3]+=norm.detach().double()
        if anchor:stats[2]+=regularizer.detach().double()
        count+=1
        if step == 1:
            report['compile_after_first_step'] = compile_record()
            json_atomic(job.directory/'train.json',report)
        if step%ONLINE_EVERY==0:
            mean=(stats/count).cpu().tolist()
            report['intervals'].append({'through_step':step,'updates':count,'loss':mean[0],'segmentation_loss':mean[1],
                                        'mean_one_minus_cos_attention':mean[2] if anchor else None,'mean_preclip_norm':mean[3]})
            before=va_obs['requested_slots']; vt=time.monotonic()
            val=_online(torch,ops,val_net,criterion,val_it,device)
            if va_obs['requested_slots']-before!=64:raise ValueError('Online interval requires 64/128 forced foreground slots')
            val.update(step=step,seconds=time.monotonic()-vt,requested_foreground=64)
            report['online_validation'].append(val)
            report['compile_cumulative'] = compile_record()
            report['observed_foreground']={}
            for split, obs in (('training',tr_obs),('online',va_obs)):
                realized = sum(obs['actual_by_class'].values())
                report['observed_foreground'][split] = {**obs, 'realized_slots':realized, 'realized_fraction':realized/obs['patches']}
                if realized != obs['requested_slots']:
                    raise ValueError(f'{split} realized {realized} of {obs["requested_slots"]} forced foreground slots')
            if cache: report['anchor_cache']={'hits':cache.hits,'computed_on_exact_augmented_input':cache.misses}
            json_atomic(job.directory/'train.json',report)
            stats.zero_();count=0
        if step%25==0:
            json_atomic(job.directory/'train.progress.json',{'arm':args.arm,'step':step,'patches':step*BATCH,'lr':lr_for(step),
                      'training_phase_seconds':time.monotonic()-job.started,'training_phase_allowance':job.allowance,
                      'peak_reserved_bytes':torch.cuda.max_memory_reserved(device)})
    if tr_obs['patches']!=15000 or tr_obs['requested_slots']!=4950 or va_obs['patches']!=768 or va_obs['requested_slots']!=384:
        raise ValueError('Final E1 sample counts differ from preregistered plan')
    if len(report['online_validation'])!=6:raise RuntimeError('Expected six online evaluation intervals')
    torch.cuda.synchronize(device);job.check()
    final=job.directory/'checkpoint_final.pt';tmp=final.with_suffix('.tmp')
    torch.save({'schema':'e1-supervised-1','arm':args.arm,'steps':N_STEPS,'train_patches':15000,'seed':SEED,
                'sample_stream_sha256':stream_id,'model':{k:v.detach().cpu() for k,v in model.state_dict().items()}},tmp)
    os.replace(tmp,final)
    report.update(status='complete',checkpoint=str(final),steps=N_STEPS,train_patches=15000,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(device),peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                  training_wall_seconds=time.monotonic()-job.started,finished_utc=utc())
    json_atomic(job.directory/'train.json',report)


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--budget-watch':
        _watch(Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]),sys.argv[5],float(sys.argv[6]))
        return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',required=True,choices=ARMS)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--val-workers',type=int,default=2)
    args=p.parse_args()
    if min(args.workers,args.val_workers)<0:p.error('Worker counts must be nonnegative')
    with arm_job(args.arm,'train') as job:
        supervise(args,job)


if __name__=='__main__':
    main()
