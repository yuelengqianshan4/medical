"""Single-pass KiTS23 Stage-1 validation and frozen-founder embedding comparison."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import datetime
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import threading
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'infra'), str(HERE.parent)]
ART = Path('/data2/primus-baseline/loop-v2/stage1')
THRESHOLDS = (0.01, 0.05, 0.10, 0.20)
DEPTHS = {0: (16,), 1: (8, 16, 10, 18), 2: (8,), 3: (16,)}


def key(t):
    return f'{t:.2f}'


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open('rb') as inp:
        return hashlib.file_digest(inp, 'sha256').hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def claim(path, data):
    """Exclusive dispatch marker. A lost in-flight result is never automatically recomputed."""
    path.parent.mkdir(parents=True,exist_ok=True)
    try:
        with path.open('x') as fp:
            json.dump(data,fp);fp.flush();os.fsync(fp.fileno())
    except FileExistsError:
        return False
    return True


def plans(fv):
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from pilot_runner import DS, TRAINER_DIR
    # Geometry and region label definitions only. No downstream checkpoint or predictions.
    plan_file = DS / 'COLIPRIPlans.json'
    dataset_file = DS / 'dataset.json'
    manager = PlansManager(str(plan_file if plan_file.exists() else TRAINER_DIR / 'plans.json'))
    dataset = read(dataset_file if dataset_file.exists() else TRAINER_DIR / 'dataset.json')
    config = manager.get_configuration('3d_fullres')
    lm = manager.get_label_manager(dataset)
    if tuple(config.patch_size) != fv.PATCH or list(dataset['regions_class_order']) != [1, 3, 2] or lm.num_segmentation_heads != 3:
        raise ValueError('KiTS23 region-head/geometry mismatch')
    return manager, config, lm, dataset, ()


def timed_event():
    import torch
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


def elapsed(pair):
    return pair[0].elapsed_time(pair[1]) / 1000.


def logits(output):
    if isinstance(output, (tuple, list)):
        if len(output) != 1:
            raise ValueError('Multiple segmentation outputs')
        output = output[0]
    if tuple(output.shape[1:]) != (3, 160, 160, 160):
        raise ValueError(f'Unexpected logits shape {tuple(output.shape)}')
    return output


def _add(canvas, coords, rows, fv):
    for i, coord in enumerate(coords):
        canvas[fv.region(coord)].add_(rows[i])


def _phase_case(net, model, ct, batch, g, device, fv, journal):
    """All depths once per window group. Four thresholds select real trained logits before blending."""
    import torch
    volume, coords, revert = fv.pad_and_steps(ct, device)
    canvas = {f'L{d}': torch.zeros((3, *volume.shape[1:]), device=device, dtype=torch.float16) for d in DEPTHS[1]}
    counts = torch.zeros_like(canvas['L16'][0])
    decisions = {key(t): [] for t in THRESHOLDS}
    group_times = []
    padded = 0
    for start in range(0, len(coords), batch):
        active = coords[start:start + batch]
        n = len(active)
        width = fv.group_batch(batch, n, 1, True)
        padded += width
        positions = active + [active[-1]] * (width - n)
        x = torch.stack([volume[fv.region(c)] for c in positions]).contiguous()
        events = {}
        weighted = {}
        for depth in DEPTHS[1]:
            model.set_depth(depth)
            journal.write(json.dumps({'first_real_window':start,'real_count':n,'padded_batch':width,
                                      'depth':depth,'stage':'dispatch'})+'\n');journal.flush()
            t0 = timed_event()
            out = logits(net(x))[:n]
            events[depth] = (t0, timed_event())
            journal.write(json.dumps({'first_real_window':start,'depth':depth,'stage':'host_return'})+'\n');journal.flush()
            if depth == 8:
                r0 = timed_event()
                # Monotonic sigmoid permits one FP32 probability per real window.
                confidence = out.amax(dim=(1,2,3,4)).float().sigmoid()
                events['selector'] = (r0, timed_event())
                probs = confidence.tolist()
                if not all(math.isfinite(p) for p in probs):
                    raise FloatingPointError('Nonfinite shallow region score')
            tile = out.to(torch.float16, copy=True).mul_(g)
            if depth in (8,16):
                weighted[depth] = tile
            else:
                _add(canvas[f'L{depth}'], active, tile, fv)
            del out, tile
        exited = {}
        # Before updating L16, create a threshold canvas only on its first actual exit.
        # It then contains exactly the L16 sum over the preceding no-exit windows.
        for t in THRESHOLDS:
            label = key(t)
            mask = [p < t for p in probs]
            decisions[label].extend(mask)
            exited[label] = sum(mask)
            if label not in canvas and any(mask):
                canvas[label] = canvas['L16'].clone()
            if label in canvas:
                for j, c in enumerate(active):
                    canvas[label][fv.region(c)].add_(weighted[8 if mask[j] else 16][j])
        _add(canvas['L8'], active, weighted[8], fv)
        _add(canvas['L16'], active, weighted[16], fv)
        for c in active:
            counts[fv.region(c)[1:]].add_(g)
        group_times.append((events, n, exited))
    # Equal masks imply byte-identical weighted logits in native accumulation order.
    signatures = {bytes([0])*len(coords): 'L16', bytes([1])*len(coords): 'L8'}
    aliases = {}
    for t in THRESHOLDS:
        label = key(t)
        sig = bytes(decisions[label])
        if sig in signatures:
            aliases[label] = signatures[sig]
            canvas.pop(label, None)
        else:
            signatures[sig] = label
    for name in list(canvas):
        canvas[name] = canvas[name].div_(counts)[(slice(None), *revert)]
    return canvas, aliases, {'real_windows':len(coords), 'padded_windows_per_depth':padded,
                             'exits':{label:sum(m) for label,m in decisions.items()}}, group_times


def _time_groups(groups):
    out = {f'L{d}': 0. for d in DEPTHS[1]}
    out['selector'] = 0.
    costs = {key(t): {'route_then_rerun_gpu_s':0., 'ideal_oracle_gpu_s':0.} for t in THRESHOLDS}
    for events, n, exits in groups:
        t8, t16, selector = elapsed(events[8]), elapsed(events[16]), elapsed(events['selector'])
        for depth in DEPTHS[1]:
            out[f'L{depth}'] += elapsed(events[depth])
        out['selector'] += selector
        for name, m in exits.items():
            p = m / n
            costs[name]['route_then_rerun_gpu_s'] += t8 + selector + (1-p)*t16
            costs[name]['ideal_oracle_gpu_s'] += p*t8 + (1-p)*t16
    return out, costs


def _score(case, props, box, label, signature, bundle=None):
    import numpy as np
    from pilot_runner import atomic_json
    from pilot_runner import native_case_metrics
    path=box/(label+'.metrics.json'); pred_path=box/(label+'.native.npy.gz')
    if path.is_file():
        value=read(path)
        if value.get('signature')!=signature:
            raise ValueError('Stored clinical output belongs to another evaluation')
        return value['metrics'],value['timing']
    if bundle is not None:
        host, first, last = bundle['native']; last.synchronize()
        pred = host.numpy()
        timing={'restore_gpu_s':elapsed(bundle['restore_events']),'transfer_gpu_s':elapsed((first,last))}
        # Native uint8 labels compress well. Keep this only until all outputs of the case are sealed.
        tmp=box/(label+f'.{os.getpid()}.{threading.get_ident()}.partial')
        with gzip.open(tmp,'wb',compresslevel=1) as out:
            np.save(out,pred,allow_pickle=False)
        os.replace(tmp,pred_path)
        atomic_json(box/(label+'.timing.json'),timing)
    elif pred_path.is_file():
        with gzip.open(pred_path,'rb') as inp:
            pred=np.load(inp,allow_pickle=False)
        tm=box/(label+'.timing.json'); timing=read(tm) if tm.is_file() else {'restore_gpu_s':None,'transfer_gpu_s':None}
    else:
        return None
    if not claim(box/(label+'.metric.started'),{'signature':signature,'case':case,'output':label}):
        return None
    start = time.monotonic()
    row = native_case_metrics(case, pred, props)
    timing['clinical_cpu_s']=time.monotonic()-start
    atomic_json(path,{'signature':signature,'metrics':row,'timing':timing})
    return row,timing


def eval_cases(args, rank, model, dev, cases, data, directory, fv, physical, sha, signature, checkpoint_start):
    import torch
    from pilot_runner import atomic_json
    cfg = plans(fv)
    g = fv.gaussian(dev)
    transfer = torch.cuda.Stream(device=dev)
    # One compiled segmentation entry. Phase depth and the fixed tail buckets can specialize it.
    net = torch.compile(model, mode='default', fullgraph=True, dynamic=False)
    rows, inflight = {}, deque()
    pending_reads = deque()
    t0 = time.monotonic()
    index_path = directory / f'eval.rank{rank}.json'
    case_dir = directory / 'eval_cases'
    case_dir.mkdir(parents=True,exist_ok=True)
    pending_dir=directory/'eval_pending'; pending_dir.mkdir(exist_ok=True)
    unresolved={}; retained=0
    prior_rank=read(index_path) if index_path.is_file() else {}
    if prior_rank and prior_rank.get('signature')!=signature:
        raise ValueError('Rank output belongs to another input/configuration')
    def seal(case, info, values):
        absent=[label for label,val in values.items() if val is None]
        if absent:
            unresolved[case]={'reason':'A previous native output or started clinical result is unavailable','outputs':absent}
            return
        meta,aliases=info['timing'],info['aliases']
        fixed={label:v[0] for label,v in values.items()}; metrics_times={label:v[1] for label,v in values.items()}
        for label, source in aliases.items():
            fixed[label] = fixed[source]
        meta.update(metrics_reused_from=aliases,export_timing_by_unique_output=metrics_times)
        out = case_dir / f'{case}.json'
        atomic_json(out, {'case':case,'checkpoint_sha256':sha,'signature':signature,'rank':info['forward_rank'],
                          'gpu_uuid':info['forward_gpu_uuid'],'physical_gpu':info['forward_physical_gpu'],
                          'metrics':fixed,'timing':meta})
        rows[case] = str(out)
        for label in values:
            (pending_dir/case/(label+'.native.npy.gz')).unlink(missing_ok=True)

    def progress():
        progress = {'arm':args.arm,'rank':rank,'physical_gpu':physical,'status':'running',
                    'signature':signature,'assigned':len(cases),'completed':len(rows),'cases':rows,
                    'retained_complete_cases':retained,'unresolved':unresolved,
                    'start_monotonic':prior_rank.get('start_monotonic',checkpoint_start),
                    'last_update_monotonic':time.monotonic()}
        atomic_json(index_path,progress)
        if rank == 0:
            counts = []
            for i in range(int(os.environ.get('WORLD_SIZE','1'))):
                path = directory / f'eval.rank{i}.json'
                if path.exists():
                    counts.append(read(path).get('completed',0))
            atomic_json(directory/'eval.json', {'status':'running','arm':args.arm,'completed_cases':sum(counts),
                        'expected_cases':98,'checkpoint_sha256':sha,'signature':signature,'progress_files':'eval.rank*.json'})

    def flush():
        case,info,futures=inflight.popleft()
        seal(case,info,{label:f.result() for label,f in futures.items()});progress()

    untouched=[]
    for case in cases:
        completed=case_dir/f'{case}.json'; box=pending_dir/case
        if completed.is_file():
            record=read(completed)
            if record.get('signature')!=signature or record['case']!=case or record.get('checkpoint_sha256')!=sha:
                raise ValueError(f'Saved case/protocol mismatch for {case}')
            rows[case]=str(completed);retained+=1
        elif (box/'inference.done.json').is_file():
            info=read(box/'inference.done.json')
            if info.get('signature')!=signature:
                raise ValueError(f'Saved native output/protocol mismatch for {case}')
            _,props,_,_,_=fv.read_case(data,case,False)
            seal(case,info,{label:_score(case,props,box,label,signature) for label in info['outputs']})
        elif (box/'forward.started').exists():
            unresolved[case]={'reason':'An earlier window forward was dispatched without a complete recoverable case; no windows replayed',
                              'window_dispatch_evidence':str(box/'windows.jsonl')}
        else:
            untouched.append(case)
    it=iter(untouched); progress()
    with (torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16), fv.sdpa_scope('flash'),
          ThreadPoolExecutor(max_workers=2) as readers, ThreadPoolExecutor(max_workers=args.metric_workers) as workers):
        while True:
            while len(pending_reads) < 2:
                case = next(it,None)
                if case is None:
                    break
                pending_reads.append(readers.submit(fv.read_case,data,case,True))
            if not pending_reads:
                break
            while inflight and (len(inflight) >= 2 or all(f.done() for f in inflight[0][2].values())):
                flush()
            case, props, ct, _, read_s = pending_reads.popleft().result()
            box=pending_dir/case; box.mkdir(exist_ok=True)
            if not claim(box/'forward.started',{'case':case,'signature':signature,'rank':rank,'time':time.time()}):
                raise RuntimeError(f'Concurrent or duplicate window dispatch for {case}')
            start = time.monotonic()
            with (box/'windows.jsonl').open('a') as journal:
                if args.arm == 1:
                    canvases, aliases, meta, groups = _phase_case(net,model,ct,args.batch_size,g,dev,fv,journal)
                else:
                    name=f'L{DEPTHS[args.arm][0]}'
                    call_index=0
                    def tracked(images):
                        nonlocal call_index
                        journal.write(json.dumps({'group':call_index,'padded_batch':images.shape[0],'depth':name,'stage':'dispatch'})+'\n');journal.flush()
                        value=net(images)
                        journal.write(json.dumps({'group':call_index,'stage':'host_return'})+'\n');journal.flush()
                        call_index+=1
                        return value
                    first = timed_event()
                    y, n, padded, _ = fv.predict_case(tracked,ct,args.batch_size,[()],g,torch.bfloat16,dev,tail_buckets=True)
                    last = timed_event()
                    canvases, aliases, groups = {name:y}, {}, []
                    del y
                    meta = {'real_windows':n,'padded_windows_per_depth':padded}
            if groups:
                groups[-1][0][18][1].synchronize()
                wall,estimates=_time_groups(groups)
            else:
                last.synchronize(); wall,estimates={name:elapsed((first,last))},{}
            meta.update(ct_read_s=read_s,network_gpu_s=wall,routing_projections=estimates)
            info={'signature':signature,'case':case,'timing':meta,'aliases':aliases,'outputs':list(canvases),
                  'forward_rank':rank,'forward_physical_gpu':physical,'forward_gpu_uuid':str(torch.cuda.get_device_properties(dev).uuid)}
            atomic_json(box/'inference.done.json',info)
            futures = {}
            for label in list(canvases):
                # Preserve the separately qualified native resampling/threshold precision.
                with torch.autocast('cuda',enabled=False):
                    bundle = fv.copy_for_export(canvases.pop(label),props,cfg,dev,transfer,'gpu')
                futures[label] = workers.submit(_score,case,props,box,label,signature,bundle)
                del bundle
            meta['enqueue_s']=time.monotonic()-start
            inflight.append((case,info,futures))
            del ct
        while inflight:
            flush()
    torch.cuda.synchronize(dev)
    previous_complete=(prior_rank.get('status')=='complete' and retained==len(cases)
                       and set(prior_rank.get('cases',{}))==set(cases) and prior_rank.get('physical_gpu')==physical)
    if previous_complete:
        atomic_json(index_path,prior_rank);return prior_rank
    rankinfo = {'rank':rank,'physical_gpu':physical,'status':'incomplete' if unresolved else 'complete','assigned':len(cases),'completed':len(rows),
                'gpu_uuid':str(torch.cuda.get_device_properties(dev).uuid),'cases':rows,
                'signature':signature,'unresolved':unresolved,'retained_complete_cases':retained,
                'reopened':bool(prior_rank),'prior_rank_wall_s':prior_rank.get('wall_s'),
                'start_monotonic':prior_rank.get('start_monotonic',checkpoint_start),
                'slide_start_monotonic':prior_rank.get('slide_start_monotonic',t0),'end_monotonic':time.monotonic(),
                'peak_allocated_bytes':torch.cuda.max_memory_allocated(dev),
                'peak_reserved_bytes':torch.cuda.max_memory_reserved(dev)}
    rankinfo['wall_s']=rankinfo['end_monotonic']-checkpoint_start
    atomic_json(index_path,rankinfo)
    return rankinfo


def _crop_records(data, cases):
    import blosc2
    import numpy as np
    import stage0_symbasis as original
    history = read(original.OUT / 'symbasis_stage0.json')['crop_records']
    if len(history)!=12 or [c['case'] for c in history[:4]] != [f'case_{i:05d}' for i in range(4)]:
        raise ValueError('Expected the official 4-anchor + 8-blind Stage-0 manifest')
    blind = [{'case':r['case'],'start':[int(i) for i in r['start']],'cohort':'blind8'} for r in history[4:]]
    if len({r['case'] for r in blind})!=8 or set(cases) & {r['case'] for r in blind}:
        raise ValueError('Blind identities repeat or overlap val')
    rng = np.random.default_rng(17)
    val = []
    for case in rng.choice(sorted(cases),16,replace=False).tolist():
        shape = blosc2.open(str(data/(case+'.b2nd')),mode='r').shape[1:]
        start = [int(rng.integers(0,n-159)) if n>=160 else -((160-n)//2) for n in shape]
        val.append({'case':case,'start':start,'cohort':'val16'})
    return blind+val


def _crop(data, row, device):
    import blosc2
    import numpy as np
    import torch
    vol = blosc2.open(str(data/(row['case']+'.b2nd')),mode='r')
    start, shape = row['start'], vol.shape[1:]
    sl = (slice(None),)+tuple(slice(max(0,a),min(n,a+160)) for a,n in zip(start,shape))
    a = np.ascontiguousarray(vol[sl],dtype=np.float32)
    if a.shape!=(1,160,160,160):
        a=np.pad(a,[(0,0)]+[(max(0,-s),max(0,s+160-n)) for s,n in zip(start,shape)])
    if a.shape!=(1,160,160,160):
        raise ValueError(f'Invalid crop {row} {a.shape}')
    return torch.from_numpy(a).unsqueeze(0).to(device)


def _foundation_heads(device):
    import torch
    from torch.nn import functional as F
    import stage0_symbasis as original
    projector, pool = original._semantic_head(str(device))
    def vectors(t):
        seq = F.linear(t,projector.weight[:,:,0,0,0],projector.bias)
        b,n,_ = seq.shape
        mean = seq.mean(1)
        wq,wk,wv = pool.in_proj_weight.chunk(3)
        bq,bk,bv = pool.in_proj_bias.chunk(3)
        q = F.linear(mean,wq,bq).view(b,12,1,64)
        k = F.linear(seq,wk,bk).view(b,n,12,64).transpose(1,2)
        v = F.linear(seq,wv,bv).view(b,n,12,64).transpose(1,2)
        attended=F.scaled_dot_product_attention(q,k,v,dropout_p=0.).reshape(b,768)
        return pool.out_proj(attended),mean
    return torch.compile(vectors,mode='default',fullgraph=True,dynamic=False)


def _probes(args, model, dev, physical, data, cases, baseline, fv):
    import torch
    from torch.nn import functional as F
    from models import build_model
    from pilot_runner import atomic_json
    import stage0_symbasis as original
    records = _crop_records(data,cases)
    manifest = hashlib.sha256(json.dumps(records,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ref_file = ART / 'official_foundation_embeddings_24.pt'
    info = {'protocol':'BF16 Flash, frozen official 581-key foundation and native image heads',
            'foundation':str(original.WEIGHTS),'revision':original.REV,'seed':17,
            'checkpoint_bytes':original.WEIGHTS.stat().st_size,'foundation_mtime_ns':original.WEIGHTS.stat().st_mtime_ns,
            'manifest_sha256':manifest,'native_heads':'AttentionPool1D and mean projected tokens'}
    heads = _foundation_heads(dev)
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16), fv.sdpa_scope('flash'):
        ref_signature=identity(info)
        part_dir=ART/'official_foundation_probe_parts'/ref_signature
        part_dir.mkdir(parents=True,exist_ok=True)
        if ref_file.is_file():
            ref = torch.load(ref_file,map_location='cpu',weights_only=True)
            if ref['info']!=info or ref['records']!=records or ref['attn'].shape!=(24,768) or ref['proj'].shape!=(24,768):
                raise ValueError('Frozen reference or crop manifest differs across arms')
            refs={i:(ref['attn'][i:i+1],ref['proj'][i:i+1]) for i in range(24)}
        else:
            # Store each measured fixed reference before advancing to the next crop.
            refs={};frozen=None
            for i,r in enumerate(records):
                dest=part_dir/f'{i:02d}.pt'
                if dest.exists():
                    v=torch.load(dest,map_location='cpu',weights_only=True)
                elif claim(part_dir/f'{i:02d}.started',{'record':r,'signature':ref_signature}):
                    if frozen is None:
                        foundation=build_model(0,dev).eval().requires_grad_(False)
                        frozen=torch.compile(foundation.encode,mode='default',fullgraph=True,dynamic=False)
                    a,p=heads(frozen(_crop(data,r,dev)))
                    v={'signature':ref_signature,'record':r,'attn':a.cpu(),'proj':p.cpu()}
                    if not (torch.isfinite(v['attn']).all() and torch.isfinite(v['proj']).all()):
                        raise FloatingPointError('Nonfinite frozen foundation embeddings')
                    tmp=dest.with_suffix('.partial.pt');torch.save(v,tmp);os.replace(tmp,dest)
                else:
                    continue
                if v['signature']!=ref_signature or v['record']!=r:
                    raise ValueError('Stored foundation probe row changed')
                refs[i]=(v['attn'],v['proj'])
            if frozen is not None: del foundation,frozen
            if len(refs)==24:
                ref={'info':info,'records':records,'attn':torch.cat([refs[i][0] for i in range(24)]),
                     'proj':torch.cat([refs[i][1] for i in range(24)])}
                tmp=ref_file.with_suffix('.partial.pt');torch.save(ref,tmp);os.replace(tmp,ref_file)
        encode=torch.compile(model.encode,mode='default',fullgraph=True,dynamic=False)
        per={f'L{d}':[] for d in DEPTHS[args.arm]};times={};warm={};missing=[]
        box=ART/f'arm{args.arm}'/'eval_probe_rows';box.mkdir(exist_ok=True)
        signature=identity([args.signature,ref_signature,str(torch.cuda.get_device_properties(dev).uuid)])
        for d in DEPTHS[args.arm]:
            if args.arm==1: model.set_depth(d)
            name=f'L{d}';values={}; todo=[]
            for i,r in enumerate(records):
                dest=box/f'{name}-{i:02d}.json'
                if dest.is_file():
                    v=read(dest)
                    if v.get('signature')!=signature or v.get('record')!=r:
                        raise ValueError('Stored measured probe row differs from this checkpoint/crop')
                    values[i]=v
                elif i not in refs or (box/f'{name}-{i:02d}.started').exists():
                    missing.append(f'{name}:{i}')
                else: todo.append(i)
            # If resuming after the original warm-up, warm with another untouched real
            # probe before timing the designated crop; every real feature is measured once.
            if 1 in todo and (not todo or todo[0]==1):
                other=next((i for i in todo if i!=1),None)
                if other is not None: todo.remove(other);todo.insert(0,other)
            warmed_by=None
            for i in todo:
                r=records[i];ct=_crop(data,r,dev)
                if i==1 and warmed_by is None:
                    encode(torch.zeros_like(ct));warmed_by={'input':'synthetic zero of matched shape on recovery'}
                if not claim(box/f'{name}-{i:02d}.started',{'signature':signature,'record':r}):
                    missing.append(f'{name}:{i}');continue
                if i==1:
                    torch.cuda.synchronize(dev);first=timed_event()
                tokens=encode(ct)
                t_ms=None
                if i==1:
                    last=timed_event();last.synchronize();t_ms=elapsed((first,last))*1000.
                a,p=heads(tokens)
                vals=[float(F.cosine_similarity(x.float(),y.to(dev).float(),dim=1)) for x,y in zip((a,p),refs[i])]
                if not all(math.isfinite(x) for x in vals):raise FloatingPointError(f'Nonfinite cosine {name} {r}')
                v={'signature':signature,'record':r,'cos_attn':vals[0],'cos_proj':vals[1],
                   'encoder_b1_ms':t_ms,'warmup_input':warmed_by if i==1 else None}
                atomic_json(box/f'{name}-{i:02d}.json',v);values[i]=v
                if warmed_by is None:warmed_by=r
            for i,v in sorted(values.items()):
                per[name].append({**records[i],'cos_attn':v['cos_attn'],'cos_proj':v['cos_proj']})
                if i==1:times[name]=v['encoder_b1_ms'];warm[name]=v['warmup_input']
        if missing:
            return {**info,'status':'incomplete','unresolved_once_started_or_missing_teacher':missing,'per_depth_partial':per}
        summaries={}
        gpu_uuid = str(torch.cuda.get_device_properties(dev).uuid)
        if baseline and (baseline['probe']['gpu_uuid']!=gpu_uuid or baseline['probe']['manifest_sha256']!=manifest):
            raise ValueError('Arm 0 B1 latency came from a different GPU or input manifest')
        t0 = baseline['depths']['L16']['encoder_b1_ms'] if baseline else times['L16']
        for name,rows in per.items():
            by={}
            for cohort in ('blind8','val16'):
                subset=[r for r in rows if r['cohort']==cohort]
                by[cohort]={'n':len(subset),**{k:statistics.fmean(r[k] for r in subset) for k in ('cos_attn','cos_proj')}}
            summaries[name]={'encoder_b1_ms':times[name],'encoder_speedup_vs_arm0':t0/times[name],
                             'multimodal':{**by,'per_crop':rows}}
    return {**info,'reference_file':str(ref_file),'gpu_uuid':gpu_uuid,'physical_gpu':physical,
            'latency_input':records[1],'warmup_input_by_depth':warm,'status':'complete','steady_timed_calls_per_depth':1,
            'endpoint':'raw single CT to normalized dense encoder tokens, decoder excluded',
            'arm0_encoder_b1_ms':t0,'depths':summaries}


def _merge(args, ranks, cases, sha, checkpoint, probe, baseline, directory):
    from pilot_runner import aggregate_case_metrics
    case_data = {}
    for r in ranks:
        for case,path in r['cases'].items():
            entry=read(path)
            if case in case_data or entry['checkpoint_sha256']!=sha or entry['case']!=case:
                raise ValueError(f'Duplicate case or checkpoint mismatch {case}')
            case_data[case]=entry
    if set(case_data)!=set(cases) or len(cases)!=98:
        raise ValueError('All 98 distinct validation cases must appear exactly once')
    n=sum(c['timing']['real_windows'] for c in case_data.values())
    if n!=9949:
        raise ValueError(f'Expected the 9949 native windows of this fold, got {n}')
    def aggregate(name):
        return aggregate_case_metrics({k:v['metrics'][name] for k,v in case_data.items()})
    depths={k:{**v,'metrics':aggregate(k)} for k,v in probe['depths'].items()}
    joint = max(r['end_monotonic'] for r in ranks)-min(r['start_monotonic'] for r in ranks)
    timings={ 'val_98_case_wall_s':joint,'all_98_joint_wall_seconds':joint,
              'sliding_through_native_metrics_wall_s':max(r['end_monotonic'] for r in ranks)-min(r['slide_start_monotonic'] for r in ranks),
              'scope':'all ranks from strict model load through compiled inference, native restoration and clinical metrics; embedding/latency diagnostics excluded',
              'cohort_scope':'all four Phase depths and four adaptive policies jointly' if args.arm==1 else 'single arm and depth',
              'uninterrupted_98_case_interval':not any(r.get('reopened') for r in ranks),
              'recovery_timing':'A recovered validation wall spans first measurement through final completion, including interruption.',
              'real_windows':n,'padded_windows_per_depth':sum(c['timing']['padded_windows_per_depth'] for c in case_data.values()),
              'network_gpu_seconds_by_depth':{k:sum(c['timing']['network_gpu_s'][k] for c in case_data.values()) for k in depths},
              'network_gpu_timing_scope':('model call per depth' if args.arm==1 else 'complete fast_val.predict_case including Gaussian weighting'),
              'peak_allocated_bytes_per_rank':{str(r['rank']):r['peak_allocated_bytes'] for r in ranks},
              'peak_reserved_bytes_per_rank':{str(r['rank']):r['peak_reserved_bytes'] for r in ranks}}
    identities = sorted({str(r['gpu_uuid']) for r in ranks} | {r['gpu_uuid'] for r in case_data.values() if r.get('gpu_uuid')})
    config={'physical_gpu_uuids':identities,'batch_size':args.batch_size,'metric_workers':args.metric_workers,'tail_buckets':True,
            'dtype':'BF16 model / FP16 native Gaussian accumulation','sdpa':'FlashAttention only','compile_mode':'default, fullgraph=True',
            'tta_views':[[]],'window_stride_fraction':0.5,'gaussian_sigma_scale':1/8,'preprocessed_data':str(args.actual_data),
            'native_restore':'pilot_runner.restore_native_gpu via fast_val.copy_for_export',
            'case_shards':'descending estimated native window count, round-robin whole patients on disjoint ranks'}
    if args.arm==0:
        timings['val_wall_speedup_vs_arm0']=1.
    elif baseline:
        b=baseline['configuration']
        same=all(b.get(k)==config[k] for k in ('physical_gpu_uuids','batch_size','metric_workers','tail_buckets','dtype','sdpa','tta_views'))
        timings['arm0_98_case_wall_s']=baseline['timing']['val_98_case_wall_s']
        timings['same_validation_hardware_and_protocol_as_arm0']=same
        timings['val_wall_speedup_vs_arm0']=timings['arm0_98_case_wall_s']/joint if same and args.arm!=1 and timings['uninterrupted_98_case_interval'] and baseline['timing'].get('uninterrupted_98_case_interval',True) else None
    adaptive={}
    if args.arm==1:
        t8=depths['L8']['encoder_b1_ms']; t16=depths['L16']['encoder_b1_ms']; t0=probe['arm0_encoder_b1_ms']
        for tau in THRESHOLDS:
            label=key(tau)
            exits=sum(c['timing']['exits'][label] for c in case_data.values()); p=exits/n
            causal=t8+(1-p)*t16; ideal=p*t8+(1-p)*t16
            costs={v:sum(c['timing']['routing_projections'][label][v] for c in case_data.values()) for v in ('route_then_rerun_gpu_s','ideal_oracle_gpu_s')}
            adaptive[label]={'threshold':tau,'exit_rule':'sigmoid(max of all three L8 foreground-region logits over all window voxels) < tau',
                'exited_windows':exits,'windows':n,'exit_fraction':p,'exit_percent':100*p,'metrics':aggregate(label),
                'encoder_ms_per_window_route_then_rerun':causal,'encoder_ms_per_window_ideal_oracle':ideal,
                'encoder_speedup_vs_arm0':t0/causal,'encoder_speedup_vs_L16':t16/causal,
                'ideal_oracle_speedup_vs_arm0':t0/ideal,'ideal_oracle_speedup_vs_L16':t16/ideal,
                'group_measured_cost_projections':costs,'projected_full_model_speedup_vs_L16_including_selector':timings['network_gpu_seconds_by_depth']['L16']/costs['route_then_rerun_gpu_s'],
                'cost_scope':'B1 encoder projection charges all windows for L8 and nonexits for a fresh L16. Ideal assumes the decision was free and known beforehand. Group estimates include decoder and measured confidence reduction and assume proportional batch cost; all depths really ran for this audit.'}
    return {'schema':'kits23-stage1-one-shot-eval-v1','status':'complete','arm':args.arm,'checkpoint':str(checkpoint),
            'checkpoint_sha256':sha,'checkpoint_key':'model','strict_load':True,'seed':17,'configuration':config,
            'depths':depths,'adaptive':adaptive,'timing':timings,'probe':{k:v for k,v in probe.items() if k!='depths'},
            'ranks':[{k:v for k,v in r.items() if k!='cases'} for r in ranks],
            'per_case_files':str(directory/'eval_cases'/'case_*.json'),'cases':case_data}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm',type=int,required=True,choices=tuple(DEPTHS))
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--metric-workers',type=int,default=3)
    args=parser.parse_args()
    if args.batch_size not in (8,16,24,32,48) or args.metric_workers<1:
        raise ValueError('Use a calibrated infra window batch and at least one clinical-metric worker')
    import pilot_runner as pilot
    pilot.CACHE,pilot.BENCH=ART/'cache',ART/'infra'
    pilot.setup_env()
    import torch
    import torch.distributed as dist
    import torch._dynamo.config as dynamo
    import fast_val as fv
    from models import build_model
    from data_stage import resolve_data_dir
    rank=int(os.environ.get('RANK','0')); local=int(os.environ.get('LOCAL_RANK','0')); world=int(os.environ.get('WORLD_SIZE','1'))
    if world not in (1,2) or not 0<=rank<world or not 0<=local<torch.cuda.device_count():
        raise ValueError('Use one or two local A6000s CUDA ranks')
    dev=torch.device('cuda',local); torch.cuda.set_device(dev)
    props=torch.cuda.get_device_properties(dev)
    if props.major!=12 or 'RTX PRO 6000' not in props.name.upper():
        raise RuntimeError(f'Unexpected GPU {props.name}')
    normalize=lambda s:str(s).lower().removeprefix('gpu-')
    physical=next(row['index'] for row in pilot.gpu_snapshot() if normalize(row['uuid'])==normalize(props.uuid))
    os.environ.setdefault('GLOO_SOCKET_IFNAME','lo')
    if world>1:
        dist.init_process_group('gloo',timeout=datetime.timedelta(hours=4))
    def gather(value):
        if world==1:
            return [value]
        values=[None]*world;dist.all_gather_object(values,value);return values
    directory=ART/f'arm{args.arm}'
    directory.mkdir(parents=True,exist_ok=True)
    checkpoint=directory/'checkpoint_final.pt'
    final=directory/'eval.json'
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    sha = gather(digest(checkpoint) if rank==0 else None)[0]
    lock=None
    if rank==0:
        import fcntl
        lock=(directory/'eval.process.lock').open('a+')
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        torch.set_num_threads(2);torch.manual_seed(17)
        torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
        torch.backends.cudnn.benchmark=False
        if hasattr(dynamo,'recompile_limit'):
            dynamo.recompile_limit=max(64,dynamo.recompile_limit)
        data=Path(resolve_data_dir()).resolve(); args.actual_data=data
        if not data.is_relative_to('/dev/shm/loop_v2_kits23'):
            raise ValueError(f'Stage-1 requires the RAM-staged fold, got {data}')
        data,cases=fv.check_data(SimpleNamespace(data_dir=str(data),calibration_cases=False,cases=None,limit=None,mode='fast_1view'))
        ordered=fv.workload_order(cases,data)
        ids=gather(physical)
        if len(set(ids))!=world or 1 not in ids:
            raise ValueError(f'Expected distinct physical devices and GPU1 for paired latency; got {ids}')
        probe_rank=ids.index(1)
        placement={'physical_gpus_by_rank':ids,'device_uuids_by_rank':gather(str(props.uuid))}
        manifest={'schema':'stage1-eval-once-v2','arm':args.arm,'checkpoint_sha256':sha,'seed':17,'depths':list(DEPTHS[args.arm]),
                  'thresholds':list(THRESHOLDS) if args.arm==1 else [],'batch_size':args.batch_size,'metric_workers':args.metric_workers,
                  'case_order':ordered,'data_dir':str(data),'probe_records':_crop_records(data,cases),
                  'precision':'BF16 model / native FP16 Gaussian canvas','sdpa':'flash','compile_mode':'default fullgraph',
                  'views':1,'gaussian_stride_fraction':.5,'native_restore':'gpu','torch':str(torch.__version__),
                  'inference_source_sha256':{p.name:digest(p) for p in (HERE/'models.py',HERE/'phase_model.py',Path(fv.__file__))}}
        args.signature=identity(manifest)
        if rank==0:
            mfile=directory/'eval.started.json'; old=read(final) if final.is_file() else {}
            if mfile.exists():
                if read(mfile).get('signature')!=args.signature:
                    raise ValueError('The immutable evaluation manifest differs; existing evidence is preserved')
            elif old and (old.get('status')!='error' or old.get('signature') or (directory/'eval_pending').exists()):
                raise ValueError('Evaluation evidence exists without its immutable manifest')
            else:
                pilot.atomic_json(mfile,{'signature':args.signature,'started_unix':time.time(),'manifest':manifest,'initial_placement':placement})
            already=old.get('status')=='complete' and old.get('checkpoint_sha256')==sha and old.get('signature')==args.signature
        else:already=None
        if gather(already)[0]:
            if rank==0: print('Matching one-shot evaluation already complete',final,flush=True)
            return
        baseline=None
        if args.arm:
            baseline=read(ART/'arm0'/'eval.json')
            if baseline['status']!='complete' or baseline['arm']!=0 or not baseline['strict_load']:
                raise ValueError('The matched trained Arm 0 reference is incomplete')
        budget=pilot.gpu_budget(dev,fraction=.90,enforce=True)
        if world>1:
            dist.barrier()
        started=time.monotonic()
        model=build_model(args.arm,dev)
        pack=torch.load(checkpoint,weights_only=True,mmap=True,map_location='cpu')
        if ('model' not in pack or pack.get('arm')!=args.arm or pack.get('seed')!=17 or
                pack.get('steps')!=938 or pack.get('train_patches')!=15000):
            raise ValueError('Final checkpoint must contain the matched 938-step, 15000-patch, seed17 arm')
        model.load_state_dict(pack['model'],strict=True)
        model.eval().requires_grad_(False)
        del pack
        torch.cuda.reset_peak_memory_stats(dev)
        info=eval_cases(args,rank,model,dev,ordered[rank::world],data,directory,fv,physical,sha,args.signature,started)
        info['vram_budget']=budget
        ranks=gather(info)
        pfile=directory/'eval.probe.json'
        probe=None
        if rank==probe_rank:
            stored=read(pfile) if pfile.is_file() else {}
            if stored and stored.get('signature')!=args.signature:
                raise ValueError('Probe evidence belongs to another evaluation')
            if stored.get('status')=='complete':probe=stored
            else:
                probe=_probes(args,model,dev,physical,data,cases,baseline,fv)
                probe['signature']=args.signature;pilot.atomic_json(pfile,probe)
        probe=gather(probe)[probe_rank]
        complete=all(info['status']=='complete' for info in ranks) and probe['status']=='complete'
        if rank==0:
            if complete:
                result=_merge(args,ranks,cases,sha,checkpoint,probe,baseline,directory)
                result['signature']=args.signature
            else:
                rows={case:read(path) for r in ranks for case,path in r['cases'].items()}
                result={'status':'incomplete','arm':args.arm,'checkpoint_sha256':sha,'signature':args.signature,
                        'completed_cases':len(rows),'cases':rows,'probe':probe,'ranks':ranks,
                        'unresolved':{case:reason for r in ranks for case,reason in r.get('unresolved',{}).items()}}
            pilot.atomic_json(final,result)
            print('Evaluation',result['status'],args.arm,len(result['cases']),'cases',str(final),flush=True)
        if world>1:dist.barrier()
        if not complete:
            raise RuntimeError('Untouched work completed. Previously dispatched outputs without durable results are listed in eval.json and were not replayed')
    except Exception as exc:
        pilot.atomic_json(directory/f'eval.error.rank{rank}.json',{'arm':args.arm,'rank':rank,'error':str(exc),'type':type(exc).__name__})
        if rank==0:
            old=read(final) if final.exists() else {}
            if old.get('status') not in ('complete','incomplete') and ('args' not in locals() or old.get('signature') in (None,getattr(args,'signature',None))):
                pilot.atomic_json(final,{**old,'status':'error','arm':args.arm,'checkpoint_sha256':sha,'error':str(exc),'type':type(exc).__name__})
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        if lock is not None:lock.close()


if __name__=='__main__':
    main()
