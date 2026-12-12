"""One matched 30-epoch supervised KiTS23 pilot. torchrun for DDP; plain Python on GPU 1."""
import argparse
import contextlib
import hashlib
import json
import os
import random
import signal
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path('/data2/primus-baseline/loop-v2/stage1')
SEED, STEPS, TOTAL, BATCH, WARMUP = 17, 938, 15000, 16, 94
PEAK = 1e-4 * (16 / 2) ** .5
EVAL_EPOCHS = (5, 10, 15, 20, 25, 30)
REGIONS = ('kidney_and_masses', 'masses', 'tumor')
PROTOCOL = 'stage1-v2-atomic-foreground-gpu-augmentation'
ONLINE_STEPS = 8
ATOMIC_CLASSES = (1, 2, 3)


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def atomic(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def save_torch(torch, path, payload):
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, path)


def local_count(step):
    return 8 if step < STEPS else 4


def lr_for(step):
    if step <= WARMUP:
        return PEAK * step / WARMUP
    return PEAK * ((STEPS - step + 1) / (STEPS - WARMUP + 1)) ** .9


def sampled_depths():
    return random.Random(SEED).choices((16, 10, 8), weights=(.60, .20, .20), k=STEPS)


def model_state(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def gathered(dist, world, x):
    if world == 1:
        return [x]
    slots = [None] * world
    dist.all_gather_object(slots, x)
    return slots


def reduced(dist, world, x):
    if world == 2:
        dist.all_reduce(x)
    return x


def force_slot(index, virtual_rank, split):
    step, within = divmod(index, 8)
    size = 8 if split == 'train' and step == STEPS-1 else 16
    position = 2*within + (virtual_rank ^ (step % 2))
    proportion = .33 if split == 'train' else .50
    return step+1, position, position >= round(size * (1-proportion))


def fg_plan(plan, virtual_rank, split, directory):
    import numpy as np
    by_case = {}
    for i, row in enumerate(plan):
        step, position, force = force_slot(i, virtual_rank, split)
        row.update(global_step=step, global_slot=position, force_requested=force, force_class=None, selected_voxel=None)
        by_case.setdefault(row['case'], []).append(i)
    for case, indices in by_case.items():
        locations = {}
        if any(plan[i]['force_requested'] for i in indices):
            with np.load(directory / (case+'.npz'), allow_pickle=False) as bank:
                for c in ATOMIC_CLASSES:
                    flat = bank[str(c)]
                    if flat.ndim != 1 or flat.dtype != np.uint32:
                        raise ValueError(f'Unexpected atomic coordinate cache for {case}, label {c}')
                    if flat.size:
                        locations[c] = flat
        eligible = tuple(locations)
        for i in indices:
            row = plan[i]
            shape = np.asarray(row['volume_shape'], dtype=np.int64)
            pad = np.maximum(0, 160-shape)
            lb = -pad // 2
            ub = shape + pad//2 + pad%2 - 160
            rng = np.random.default_rng(np.random.SeedSequence(
                [SEED, 2, int(split == 'val'), row['global_step'], row['global_slot']]))
            if row['force_requested'] and eligible:
                c = eligible[int(rng.integers(len(eligible)))]
                bank = locations[c]
                chosen = int(bank[int(rng.integers(len(bank)))])
                voxel = np.asarray(np.unravel_index(chosen, tuple(shape)), dtype=np.int64)
                start = np.clip(voxel - 80, lb, ub)
                row.update(force_class=c, selected_voxel=voxel.tolist())
            else:
                start = rng.integers(lb, ub+1)
            row['start'] = start.tolist()
    return {'requested_slots':sum(row['force_requested'] for row in plan),
            'requested_by_class':{str(c):sum(row['force_class']==c for row in plan) for c in ATOMIC_CLASSES},
            'no_eligible_class':sum(row['force_requested'] and row['force_class'] is None for row in plan)}


def empty_observation():
    return {'patches':0,'requested_slots':0,'no_eligible_class':0,
            'requested_by_class':{str(c):0 for c in ATOMIC_CLASSES},
            'actual_by_class':{str(c):0 for c in ATOMIC_CLASSES}}


def checked_stream(loader, observed):
    offset=0
    for ct, seg in loader:
        n=ct.shape[0]
        for j, row in enumerate(loader.dataset.plan[offset:offset+n]):
            if not row['force_requested']:
                continue
            observed['requested_slots'] += 1
            wanted = row['force_class']
            if wanted is None:
                observed['no_eligible_class'] += 1
                continue
            pos = tuple(int(x)-int(s) for x,s in zip(row['selected_voxel'],row['start']))
            if not all(0<=x<160 for x in pos):
                raise ValueError(f"Selected foreground voxel outside crop in {row['case']}")
            actual = int(seg[(j,0,*pos)])
            if actual!=wanted:
                raise ValueError(f"Coordinate cache disagrees with original label in {row['case']}: {wanted} vs {actual}")
            observed['requested_by_class'][str(wanted)] += 1
            observed['actual_by_class'][str(actual)] += 1
        observed['patches']+=n
        offset+=n
        yield ct,seg


def observed_summary(by_shard):
    result = {}
    for split in ('train','val'):
        acc=empty_observation()
        for shard in by_shard.values():
            item=shard[split]
            for key in ('patches','requested_slots','no_eligible_class'):
                acc[key]+=item[key]
            for key in ('requested_by_class','actual_by_class'):
                for c in acc[key]:
                    acc[key][c]+=item[key][c]
        result[split]=acc
    return result


def make_stream(data, virtual_rank, split, workers, prefetch, consumed):
    from data_stage import make_crop_loader
    count = TOTAL // 2 if split == 'train' else len(EVAL_EPOCHS) * ONLINE_STEPS * 8
    nb = STEPS if split == 'train' else len(EVAL_EPOCHS) * ONLINE_STEPS
    loader = make_crop_loader(batch_size=8, num_workers=workers, n_batches=nb, seed=SEED, split=split,
                              data_dir=data, rank=virtual_rank, world_size=2, prefetch_factor=prefetch, pin_memory=True)
    plan = loader.dataset.plan
    del plan[count:]
    if len(plan) != count or consumed > count:
        raise ValueError('Unexpected full split plan or resume offset')
    forced = fg_plan(plan, virtual_rank, split, ROOT/'fg_atomic_v1')
    info = {'virtual_rank':virtual_rank, 'split':split, 'patches':count, 'plan_sha256':digest(plan),
            'distinct_patients':len({r['case'] for r in plan}), 'queue_budget':loader.queue_budget,
            'planned_foreground':forced}
    del plan[:consumed]
    return loader, info


def gpu_batch(pair, n, dev):
    x, seg = pair
    if tuple(x.shape) != (n,1,160,160,160) or seg.shape != x.shape or not x.is_pinned() or not seg.is_pinned():
        raise ValueError('Expected a pinned batch of actual CT and label crops')
    return x.to(dev, non_blocking=True), seg.to(dev, non_blocking=True)


def seed_micro(torch, step, shard):
    # Same CUDA stochastic stream for a given optimizer step and virtual data rank
    # under both hardware topologies. Non-reentrant checkpointing restores it.
    torch.cuda.manual_seed(SEED + 2 * (step-1) + shard)


def augmented_batch(torch, pair, n, dev, step, shard, events):
    from augmentation import augment
    x, seg = gpu_batch(pair,n,dev)
    sample = 10 <= step <= 19
    with torch.no_grad(), torch.autocast('cuda', enabled=False):
        if sample:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
        x, seg = augment(x,seg,step,shard,base_seed=SEED)
        if sample:
            end.record()
            events.append((step,shard,n,begin,end))
    return x, seg


def augmentation_stats(rows):
    import numpy as np
    out={}
    for row in rows:
        key=f"rank{row['rank']}_gpu{row['physical_gpu']}"
        out.setdefault(key,[]).append(row['ms'])
    result={}
    for key, values in out.items():
        median,p95,max_ms=float(np.median(values)),float(np.percentile(values,95)),max(values)
        result[key]={'n':len(values),'median_ms':median,'p95_ms':p95,'max_ms':max_ms,
                     'median_lt_1ms':median<1.,'p95_lt_1ms':p95<1.,'max_lt_1ms':max_ms<1.}
    return result


def train_step(torch, ops, net, criterion, opt, params, sources, shards, dev, step, world, batch_dice, stateful, aug_events):
    from torch.utils.checkpoint import checkpoint
    n = local_count(step)
    lr = lr_for(step)
    opt.param_groups[0]['lr'] = lr
    opt.zero_grad(set_to_none=True)
    torch.compiler.cudagraph_mark_step_begin()
    loss_value = torch.zeros((), device=dev)
    with ops.sdpa_context('FLASH_ATTENTION'), torch.autocast('cuda', dtype=torch.bfloat16):
        if world == 1 and batch_dice:
            logits, targets = [], []
            for shard, source in zip(shards, sources):
                x, seg = augmented_batch(torch,next(source),n,dev,step,shard,aug_events)
                seed_micro(torch, step, shard)
                # Only two CT inputs and two logits must coexist across the forwards.
                # Native BCE and batch-Dice then see the entire global target once.
                y = checkpoint(net, x, use_reentrant=False, preserve_rng_state=True)
                logits.append(ops._logits(y).clone())
                targets.append(ops._targets(seg))
            loss = criterion(torch.cat(logits, dim=0), torch.cat(targets, dim=0))
            tracked = [(buf, buf.detach().clone()) for buf in stateful]
            loss.backward()
            # Recomputed training forwards must not double-update running statistics.
            with torch.no_grad():
                for buf, value in tracked:
                    buf.copy_(value)
            loss_value = loss.detach().float()
        else:
            for shard, source in zip(shards, sources):
                x, seg = augmented_batch(torch,next(source),n,dev,step,shard,aug_events)
                seed_micro(torch, step, shard)
                loss = criterion(ops._logits(net(x)), ops._targets(seg))
                (loss / len(shards)).backward()
                loss_value += loss.detach().float() / len(shards)
    norm = torch.nn.utils.clip_grad_norm_(params, 1., foreach=True)
    torch._assert_async(torch.isfinite(loss_value) & torch.isfinite(norm), 'Non-finite training loss/gradient')
    opt.step()
    return loss_value, norm.detach(), lr


def online(torch, dist, ops, base, net, criterion, sources, shards, dev, world, arm):
    if arm == 1:
        base.set_depth(16)
    net.eval()
    stats = torch.zeros(11, dtype=torch.float64, device=dev)
    with torch.no_grad(), ops.sdpa_context('FLASH_ATTENTION'), torch.autocast('cuda', dtype=torch.bfloat16):
        for _ in range(ONLINE_STEPS):
            torch.compiler.cudagraph_mark_step_begin()
            all_y, all_t = [], []
            for source in sources:
                x, seg = gpu_batch(next(source), 8, dev)
                y = ops._logits(net(x))
                target = ops._targets(seg)
                pred = y > 0
                axes = (0,2,3,4)
                stats[2:5] += (pred & target).sum(axes)
                stats[5:8] += pred.sum(axes)
                stats[8:11] += target.sum(axes)
                all_y.append(y.clone() if world==1 else y)
                all_t.append(target)
            y = all_y[0] if len(all_y) == 1 else torch.cat(all_y)
            t = all_t[0] if len(all_t) == 1 else torch.cat(all_t)
            loss = criterion(y, t)
            torch._assert_async(torch.isfinite(loss), 'Nonfinite online loss')
            stats[0] += loss.detach().double() * (8*len(shards))
            stats[1] += 8*len(shards)
    v = reduced(dist, world, stats).cpu().tolist()
    if int(v[1]) != ONLINE_STEPS*BATCH:
        raise RuntimeError('Each online check requires 8 global iterations / 128 validation patches')
    regions = {}
    for i, name in enumerate(REGIONS):
        tp, pred, truth = (int(v[k+i]) for k in (2, 5, 8))
        regions[name] = {'tp':tp,'fp':pred-tp,'fn':truth-tp,
                         'dice':2*tp/(pred+truth) if pred+truth else None}
    dice = [r['dice'] for r in regions.values() if r['dice'] is not None]
    net.train()
    return {'iterations':ONLINE_STEPS, 'global_patches':ONLINE_STEPS*BATCH, 'mean_loss':v[0]/v[1], 'regions':regions,
            'mean_patch_pooled_fg_dice':sum(dice)/len(dice) if dice else None}


def _device(torch, world, local):
    if world == 2:
        return torch.device('cuda', local)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible:
        return torch.device('cuda', 1 if torch.cuda.device_count() > 1 else 0)
    tokens = [x.strip() for x in visible.split(',')]
    if '1' in tokens:
        return torch.device('cuda', tokens.index('1'))
    if len(tokens) == 1 and tokens[0].startswith('GPU-'):
        return torch.device('cuda', 0)
    raise ValueError('Single GPU fallback requires physical GPU 1')


def execute(args):
    start = time.monotonic()
    sys.dont_write_bytecode = True
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here), str(here.parent/'infra'), str(here.parent), str(here.parents[2])]
    rank, world = int(os.environ.get('RANK',0)), int(os.environ.get('WORLD_SIZE',1))
    local = int(os.environ.get('LOCAL_RANK',0))
    if world not in (1,2) or not 0<=rank<world or not 0<=local<world:
        raise ValueError('Use two local torchrun ranks or one physical GPU 1 process')
    out = ROOT / f'arm{args.arm}'
    out.mkdir(parents=True, exist_ok=True)
    summary, progress = out/'train.json', out/'progress.json'
    resume_path, final = out/'checkpoint_resume.pt', out/'checkpoint_final.pt'
    if rank==0 and (final.exists() or (not args.resume and summary.exists())):
        raise FileExistsError('Existing arm state: a completed arm cannot run again; use --resume for a stopped arm')
    if args.resume and not resume_path.is_file():
        raise FileNotFoundError(resume_path)
    schedule = {'protocol':PROTOCOL,'steps':STEPS,'patches':TOTAL,'full_global_batch':16,'last_global_batch':8,'warmup_steps':94,
                'peak_lr':PEAK,'poly_exponent':.9,'seed':17,'optimizer':'fused AdamW','betas':[.9,.98],
                'weight_decay':.05,'global_clip_norm':1.,'region_order':list(REGIONS),
                'online_checks':list(EVAL_EPOCHS),'iterations_per_check':ONLINE_STEPS,'online_global_batch':16,
                'foreground_train':.33,'foreground_online':.50,'augmentation_base_seed':SEED,
                'phase_sampling':{'16':.60,'10':.20,'8':.20}}
    report = {'arm':args.arm,'protocol':PROTOCOL,'status':'initializing','started_utc':utc(),'schedule':schedule,
              'source':'official 581-key COLIPRI foundation, fresh segmentation decoder, no s17 or teacher KD',
              'epochs':[],'online_validation':[],'execution_segments':[],
              'sampling':'Seed 17. Interleaved virtual shards swap parity each global batch. Slot >= round(B*(1-p)) selects uniform nonempty atomic GT class (1 kidney, 2 tumor, 3 cyst), then a uniform class-index coordinate. Forced origins clip voxel-80 to nnUNet bounds. Original labels verified at the selected voxel before augmentation.',
              'foreground_cache':str(ROOT/'fg_atomic_v1'),
              'epoch_boundary':'first complete global update crossing each 500-patch boundary',
              'online_scope':'patch-pooled Dice and native loss; separate 98-case fast_1view follows training'}
    if rank==0 and not args.resume:
        with summary.open('x') as f:
            json.dump(report,f)
    dist = None
    stop = [False]
    def pause(*_):
        stop[0] = True
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig,pause)
    try:
        import pilot_runner
        pilot_runner.CACHE = ROOT / 'cache'
        pilot_runner.BENCH = ROOT / 'infra'
        pilot_runner.setup_env()
        import numpy as np
        import torch
        import torch.distributed as dist
        from data_stage import resolve_data_dir
        from models import build_model
        import augmentation
        import blackwell_opt as ops
        import torch._dynamo.config as dynamo
        if hasattr(dynamo,'recompile_limit'):
            dynamo.recompile_limit=max(32,dynamo.recompile_limit)
        dev, hw = ops._configure(_device(torch,world,local),.90)
        uuid = hw['uuid'].lower().removeprefix('gpu-')
        physical = next(x['index'] for x in hw['vram_cap']['physical_samples']
                        if str(x['uuid']).lower().removeprefix('gpu-')==uuid)
        if world==2:
            dist.init_process_group('nccl',init_method='env://',device_id=dev,timeout=timedelta(minutes=15))
        if set(gathered(dist,world,physical)) != ({0,1} if world==2 else {1}):
            raise ValueError('Unexpected physical GPUs')
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed(SEED)
        torch.set_num_threads(args.threads)
        torch.cuda.reset_peak_memory_stats(dev)
        data = Path(resolve_data_dir()).resolve()
        if not data.is_relative_to('/dev/shm/loop_v2_kits23'):
            raise RuntimeError(f'Preprocessed staging is unavailable: {data}')
        saved = torch.load(resume_path,map_location='cpu',weights_only=True) if args.resume else None
        past = saved['step'] if saved is not None else 0
        already = min(past*16,TOTAL)
        if saved is not None:
            if saved['arm']!=args.arm or saved['report']['schedule']!=schedule:
                raise ValueError('Resume arm or schedule mismatch')
            if progress.exists() and json.loads(progress.read_text()).get('step',0)>past:
                raise RuntimeError('Progress records completed updates beyond this recovery checkpoint; refusing to replay them')
            report = saved['report']
        shards = [rank] if world==2 else [0,1]
        train_loaders, val_loaders, local_plans = [], [], []
        for shard in shards:
            workers = args.workers if world==2 else max(0,(args.workers+1)//2)
            tr, tinfo = make_stream(data,shard,'train',workers,args.prefetch,already//2)
            va, vinfo = make_stream(data,shard,'val',args.val_workers,1,len(report['online_validation'])*ONLINE_STEPS*8)
            train_loaders.append(tr); val_loaders.append(va)
            local_plans.extend([tinfo,vinfo])
        plan_data = [row for group in gathered(dist,world,local_plans) for row in group]
        planned_slots={s:sum(r['planned_foreground']['requested_slots'] for r in plan_data if r['split']==s)
                       for s in ('train','val')}
        if planned_slots!={'train':4688,'val':384}:
            raise RuntimeError(f'Incorrect deterministic global foreground allocation: {planned_slots}')
        identity = sorted((r['split'],r['virtual_rank'],r['plan_sha256']) for r in plan_data)
        plan_hash = digest(identity)
        aug_hash=hashlib.sha256(Path(augmentation.__file__).read_bytes()).hexdigest()
        if saved is not None and report['sample_stream_sha256']!=plan_hash:
            raise ValueError('Cannot change crop stream during a resumed run')
        if saved is not None and report['augmentation']['source_sha256']!=aug_hash:
            raise ValueError('Cannot change augmentation during a resumed run')
        report.update(sample_stream_sha256=plan_hash, crop_manifests=plan_data, data_dir=str(data),
                      planned_foreground_slots=planned_slots,
                      augmentation={'source_sha256':aug_hash,'base_seed':SEED,'scope':'train only, once per virtual microbatch before region targets, outside checkpoint replay',
                                    'key':'(17 << 32) | (one_based_step << 1) | virtual_rank',
                                    'flip_probability_per_axis':augmentation.FLIP_PROBABILITY,'gain_range':list(augmentation.SCALE_RANGE),
                                    'offset_range':list(augmentation.OFFSET_RANGE),'gaussian_noise_sd':augmentation.NOISE_STD,
                                    'timing_scope':'CUDA event interval around actual augment calls on optimizer steps 10..19; includes output allocation, excludes H2D and encoder'})
        baseline = ROOT/'arm0/train.json'
        if args.arm!=0 and baseline.is_file():
            ref = json.loads(baseline.read_text())
            if (ref.get('sample_stream_sha256')!=plan_hash or ref.get('schedule')!=schedule
                    or ref.get('augmentation',{}).get('source_sha256')!=aug_hash):
                raise RuntimeError('This arm does not match the control crop stream and optimizer schedule')
        base = build_model(args.arm,dev).train()
        if args.arm==1 and not args.resume:
            from phase_model import load_aligned
            aligned = (args.alignment or ROOT/'arm1_aligned.safetensors').resolve(strict=True)
            load_aligned(base,aligned)
            report['encoder_alignment'] = str(aligned)
        elif args.arm!=1 and args.alignment:
            raise ValueError('Only Arm 1 consumes unlabeled alignment')
        if saved is not None:
            base.load_state_dict(saved['model'],strict=True)
        params = [p for p in base.parameters() if p.requires_grad]
        if not params:
            raise ValueError('No trainable segmentation parameters')
        stateful = [b for m in base.modules() for k in ('running_mean','running_var','num_batches_tracked')
                    if (b:=getattr(m,k,None)) is not None]
        net = torch.compile(base,mode='default',dynamic=False)
        if world==2:
            net = torch.nn.parallel.DistributedDataParallel(net,device_ids=[dev.index],output_device=dev.index,
                      broadcast_buffers=False,find_unused_parameters=True,gradient_as_bucket_view=True,bucket_cap_mb=25)
        criterion, config = ops._ddp_loss() if world==2 else ops._region_loss()
        criterion = criterion.to(dev)
        opt = torch.optim.AdamW(params,lr=PEAK,betas=(.9,.98),weight_decay=.05,fused=True)
        if saved is not None:
            opt.load_state_dict(saved['optimizer'])
        carry = torch.tensor(saved['epoch_stats'] if saved else [0.,0.,0.],dtype=torch.float64,device=dev)
        prior_wall = float(saved['wall_seconds']) if saved else 0.
        depth_counts = dict(saved['depth_counts']) if saved else {str(d):0 for d in (8,10,16)}
        previous_obs=report.get('foreground_by_virtual_shard',{})
        observations={str(shard):previous_obs.get(str(shard),{s:empty_observation() for s in ('train','val')}) for shard in shards}
        del saved
        train_sources = [checked_stream(loader,observations[str(shard)]['train']) for loader,shard in zip(train_loaders,shards)]
        val_sources = None
        aug_events=[]
        report.setdefault('augmentation_cuda_events',[])
        def harvest():
            all_obs={k:v for group in gathered(dist,world,observations) for k,v in group.items()}
            report['foreground_by_virtual_shard']=all_obs
            report['foreground_observed']=observed_summary(all_obs)
            if aug_events:
                local_rows=[{'step':s,'rank':rank,'physical_gpu':physical,'virtual_rank':v,'batch':n,'ms':a.elapsed_time(b)}
                            for s,v,n,a,b in aug_events]
                for group in gathered(dist,world,local_rows):
                    report['augmentation_cuda_events'].extend(group)
                aug_events.clear()
                report['augmentation_timing_by_rank']=augmentation_stats(report['augmentation_cuda_events'])
        def observed_val():
            local_values={s:{'val':v['val'],'train':empty_observation()} for s,v in observations.items()}
            parts={k:v for g in gathered(dist,world,local_values) for k,v in g.items()}
            return observed_summary(parts)['val']
        depths = sampled_depths()
        depth = None
        epoch = len(report['epochs'])
        last_epoch_step = report['epochs'][-1]['step'] if epoch else 0
        stats = torch.zeros(3,dtype=torch.float64,device=dev)
        report.update(status='training',precision='BF16 autocast',sdpa='FLASH_ATTENTION',compile_mode='default',
                      dice_config=config,trainable_parameters=sum(p.numel() for p in params),activation_checkpoint_scope=
                      'Single GPU global-batch Dice only: replay each virtual B8 independently and backpropagate one native combined loss')
        hardware = gathered(dist,world,{'rank':rank,'gpu':physical,'budget':hw['vram_cap']})
        report['execution_segments'].append({'world_size':world,'start_step':past,'started_utc':utc(),'hardware':hardware})
        if rank==0:
            atomic(summary,report)
        if world==2:
            dist.barrier(device_ids=[dev.index])
        def current_stats():
            return (reduced(dist,world,stats.detach().clone())+carry).cpu().tolist()
        def save_resume(step,epoch_values):
            if rank==0:
                snapshot={'kind':'supervised_resume','arm':args.arm,'step':step,'model':model_state(base),
                          'optimizer':opt.state_dict(),'report':report,'epoch_stats':epoch_values,'depth_counts':depth_counts,
                          'wall_seconds':prior_wall+time.monotonic()-start}
                save_torch(torch,resume_path,snapshot)
            if world==2:
                dist.barrier(device_ids=[dev.index])
        def tick(step,lr,loss,norm,status='training'):
            if rank==0:
                atomic(progress,{'arm':args.arm,'protocol':PROTOCOL,'status':status,'updated_utc':utc(),'step':step,'steps':STEPS,
                     'real_train_patches':min(step*BATCH,TOTAL),'pseudo_epoch':epoch,'world_size':world,
                     'lr':lr,'last_step_loss':loss,'last_preclip_grad_norm':norm,'online_checks':len(report['online_validation']),
                     'foreground_observed':report.get('foreground_observed',{}),'augmentation_timing_by_rank':report.get('augmentation_timing_by_rank',{}),
                     'elapsed_seconds':prior_wall+time.monotonic()-start,'peak_allocated_bytes_rank0':torch.cuda.max_memory_allocated(dev),
                     'peak_reserved_bytes_rank0':torch.cuda.max_memory_reserved(dev)})
        tick(past,None,None,None)
        for step in range(past+1,STEPS+1):
            if args.arm==1:
                nxt=depths[step-1]
                if nxt!=depth:
                    base.set_depth(nxt); depth=nxt
                depth_counts[str(depth)]+=1
            val,norm,lr = train_step(torch,ops,net,criterion,opt,params,train_sources,shards,dev,step,world,
                                     bool(config['batch_dice']),stateful,aug_events)
            count=local_count(step)*len(shards)
            stats[0]+=val.double()*count; stats[1]+=norm.double()*count; stats[2]+=count
            total = min(step*BATCH,TOTAL)
            did_online=False
            just_epoch=total >= (epoch+1)*500
            if just_epoch:
                epoch+=1
                vals=current_stats()
                if int(vals[2])!=total-sum(e['global_patches'] for e in report['epochs']):
                    raise RuntimeError('Observed global patch count differs from dataset cursor')
                report['epochs'].append({'pseudo_epoch':epoch,'step':step,'optimizer_steps':step-last_epoch_step,
                         'global_patches':int(vals[2]),'cumulative_patches':total,'mean_loss':vals[0]/vals[2],
                         'mean_preclip_grad_norm':vals[1]/vals[2],'last_lr':lr})
                stats.zero_();carry.zero_();last_epoch_step=step
                if epoch in EVAL_EPOCHS:
                    vt=time.monotonic()
                    if val_sources is None:
                        val_sources=[checked_stream(loader,observations[str(shard)]['val']) for loader,shard in zip(val_loaders,shards)]
                    previous_val=report['online_validation'][-1]['cumulative_foreground'] if report['online_validation'] else empty_observation()
                    obs=online(torch,dist,ops,base,net,criterion,val_sources,shards,dev,world,args.arm)
                    end_val=observed_val()
                    delta={k:end_val[k]-previous_val[k] for k in ('patches','requested_slots','no_eligible_class')}
                    for k in ('requested_by_class','actual_by_class'):
                        delta[k]={c:end_val[k][c]-previous_val[k][c] for c in end_val[k]}
                    if delta['patches']!=128 or delta['requested_slots']!=64:
                        raise RuntimeError('Incorrect foreground allocation in online validation')
                    obs.update(foreground=delta,cumulative_foreground=end_val)
                    obs.update(epoch=epoch,step=step,wall_seconds=time.monotonic()-vt)
                    report['online_validation'].append(obs);did_online=True
                    if args.arm==1:depth=16
                if rank==0:
                    atomic(summary,report)
                    print(f'arm {args.arm} epoch {epoch} step {step}/938 patches {total} loss {vals[0]/vals[2]:.5f}',flush=True)
            # A collective at progress boundaries lets SIGUSR1 to either owned
            # rank produce a common durable cursor before switching topology.
            if step % args.progress_steps==0 or just_epoch or step==STEPS:
                pause_flag=torch.tensor(int(stop[0] or (out/'request_pause').is_file()),device=dev)
                wants_pause=bool(reduced(dist,world,pause_flag).item()) and step<STEPS
                sample=reduced(dist,world,torch.stack((val.detach().float(),norm.detach().float()))).cpu().tolist()
                harvest()
                if (did_online and step<STEPS) or wants_pause:
                    if wants_pause:
                        report['status']='paused'
                    save_resume(step,current_stats())
                tick(step,lr,sample[0]/world,sample[1]/world,'paused' if wants_pause else 'training')
                if wants_pause:
                    if rank==0:
                        atomic(summary,report)
                        (out/'request_pause').unlink(missing_ok=True)
                    return 0
        if epoch!=30 or len(report['online_validation'])!=6 or sum(r['global_patches'] for r in report['epochs'])!=TOTAL:
            raise RuntimeError('Incomplete optimizer/data/online validation schedule')
        for split, expected in (('train',TOTAL),('val',len(EVAL_EPOCHS)*ONLINE_STEPS*BATCH)):
            observed=report['foreground_observed'][split]
            if (observed['patches']!=expected or observed['requested_slots']!=planned_slots[split]
                    or sum(observed['actual_by_class'].values())+observed['no_eligible_class']!=planned_slots[split]):
                raise RuntimeError(f'Incomplete foreground sampling evidence for {split}')
        torch.cuda.synchronize(dev)
        peaks=gathered(dist,world,{'rank':rank,'gpu':physical,'allocated_bytes':torch.cuda.max_memory_allocated(dev),
                                  'reserved_bytes':torch.cuda.max_memory_reserved(dev)})
        if rank==0:
            save_torch(torch,final,{'arm':args.arm,'model':model_state(base),'seed':SEED,'steps':STEPS,
                        'train_patches':TOTAL,'sample_stream_sha256':plan_hash,'inference_depth':16 if args.arm==1 else None})
            report.update(status='complete',finished_utc=utc(),optimizer_steps=STEPS,real_train_patches=TOTAL,
                          total_wall_seconds=prior_wall+time.monotonic()-start,checkpoint=str(final),rank_peaks=peaks,
                          phase_depth_step_counts=depth_counts if args.arm==1 else None,online_iterations=len(EVAL_EPOCHS)*ONLINE_STEPS)
            atomic(summary,report)
            tick(STEPS,lr,sample[0]/world,sample[1]/world,'complete')
        if world==2:
            dist.barrier(device_ids=[dev.index])
        return 0
    except BaseException as exc:
        if rank==0:
            report.update(status='failed',error={'type':type(exc).__name__,'message':str(exc),
                          'traceback':traceback.format_exc(limit=8)},updated_utc=utc())
            atomic(summary,report)
        raise
    finally:
        if dist is not None and dist.is_initialized():
            dist.destroy_process_group()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',type=int,choices=(0,2,1,3),required=True)
    p.add_argument('--alignment',type=Path)
    p.add_argument('--resume',action='store_true',help='Continue a durable cursor from this supervised arm')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--val-workers',type=int,default=2)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--prefetch',type=int,default=2)
    p.add_argument('--progress-steps',type=int,default=10)
    args=p.parse_args()
    if min(args.workers,args.val_workers)<0 or min(args.threads,args.prefetch,args.progress_steps)<1:
        p.error('Use nonnegative worker counts and positive thread/prefetch/progress counts')
    return execute(args)


if __name__=='__main__':
    raise SystemExit(main())
