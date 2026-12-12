"""Read-only KiTS23 tmpfs mirror and pinned training-input benchmark, A6000s."""
import argparse
import contextlib
import errno
import fcntl
import functools
import hashlib
import importlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import time
import uuid
from pathlib import Path


REPO = Path('/home/root123/ddw/primus-baseline')
DATASET = REPO / 'experiments/fold0-data/Dataset220_KiTS2023'
SOURCE = DATASET / 'COLIPRIPlans_3d_fullres'
DATA_AREA = Path('/data2/primus-baseline/loop-v2')
STAGE = Path('/dev/shm/loop_v2_kits23')
BUCKET = STAGE / 'stager-v1'
MIN_FREE = 50 * 1024**3
OWNER = 'loop-v2-kits23-data-stage-v1'
BLOCK = 4 * 1024**2


def _json(path, content):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.publish-', delete=False) as f:
        temp = Path(f.name)
        try:
            json.dump(content, f, sort_keys=True, indent=2, allow_nan=False)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _read(path):
    return json.loads(path.read_text())


def _stamp(s):
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def _inventory(source):
    """Dereference dataset symlinks and catch rewrites, replacements and target changes."""
    files = {}
    allowed_roots = (source.resolve(), REPO.resolve(), DATA_AREA.parent.resolve())
    def scan(directory, ancestors):
        ds = directory.stat(); identity = (ds.st_dev, ds.st_ino)
        if identity in ancestors:
            raise RuntimeError(f'Directory symlink loop in {directory}')
        with os.scandir(directory) as children:
            for entry in children:
                p = Path(entry.path)
                if entry.is_symlink() and not any(p.resolve().is_relative_to(root) for root in allowed_roots):
                    raise RuntimeError(f'Dataset symlink points outside the project data trees: {p}')
                s = entry.stat(follow_symlinks=True)
                if stat.S_ISDIR(s.st_mode):
                    scan(p, ancestors | {identity})
                elif stat.S_ISREG(s.st_mode):
                    files[p.relative_to(source).as_posix()] = _stamp(s)
                else:
                    raise RuntimeError(f'Unsupported dataset member {p}')
    scan(source, set())
    if not files:
        raise RuntimeError(f'Empty dataset source {source}')
    digest = hashlib.sha256(json.dumps([str(source.resolve()), files], sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return files, digest


def _sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for buf in iter(lambda: stream.read(BLOCK), b''):
            h.update(buf)
    return h.hexdigest()


def _free():
    if not STAGE.parent.is_dir():
        return 0
    return shutil.disk_usage(STAGE.parent).free


def _base(source, reason, free=None):
    return {'source': str(source), 'data_dir': str(source), 'staged': False, 'reason': reason,
            'stage_root': str(STAGE), 'manifest_path': None, 'free_tmpfs_bytes': _free() if free is None else free,
            'minimum_free_bytes': MIN_FREE}


def _owned_root():
    if STAGE.is_symlink() or BUCKET.is_symlink() or BUCKET.resolve() != STAGE.parent.resolve() / STAGE.name / BUCKET.name:
        raise RuntimeError(f'Unsafe staging path {BUCKET}')
    return (BUCKET / 'owner').is_file() and not (BUCKET / 'owner').is_symlink() and (BUCKET / 'owner').read_text() == OWNER


@contextlib.contextmanager
def _lock():
    STAGE.mkdir(mode=0o700, exist_ok=True)
    _owned_root()
    BUCKET.mkdir(mode=0o700, exist_ok=True)
    lock = BUCKET / 'publish.lock'
    with os.fdopen(os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), 'r+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if not _owned_root():
            if set(p.name for p in BUCKET.iterdir()) != {'publish.lock'}:
                raise RuntimeError(f'Refusing to claim existing foreign directory {BUCKET}')
            (BUCKET / 'owner').write_text(OWNER)
        yield


def _verify_generation(directory, source, files, identity, deep=False):
    manifest = directory / 'manifest.json'
    if directory.is_symlink() or manifest.is_symlink():
        raise ValueError('Symlink in stage generation control path')
    info = _read(manifest)
    if info.get('owner') != OWNER or info.get('identity') != identity or info.get('source') != str(source.resolve()):
        raise ValueError('Manifest/source identity mismatch')
    if set(info['files']) != set(files):
        raise ValueError('Source/mirror members differ')
    observed = set()
    data_root = directory / 'data'
    for folder,dirs,names in os.walk(data_root,followlinks=False):
        loc=Path(folder)
        if loc.is_symlink() or loc.stat().st_mode & 0o222 or any((loc/d).is_symlink() for d in dirs):
            raise ValueError(f'Writable or linked mirror directory {loc}')
        observed.update((loc/n).relative_to(data_root).as_posix() for n in names)
    if observed != set(files):
        raise ValueError('Unexpected file membership in staged directory')
    for name, before in files.items():
        row = info['files'][name]
        path = directory / 'data' / name
        ds = path.lstat()
        if (row['source_stat'] != before or not stat.S_ISREG(ds.st_mode) or ds.st_mode & 0o222 or
                ds.st_size != before[2] or ds.st_ctime_ns != row['mirror_ctime_ns']):
            raise ValueError(f'Stale or writable staged file {name}')
        if deep and (_sha(path) != row['sha256'] or _sha(source / name) != row['sha256']):
            raise ValueError(f'Source/mirror checksum mismatch for {name}')
    return info


def stage_status(source=SOURCE, *, verify=False):
    source = Path(source)
    if not source.is_dir():
        raise FileNotFoundError(source)
    free = _free()
    if free < MIN_FREE:
        return _base(source, 'tmpfs free space below 50 GiB', free)
    if not _owned_root() or not (BUCKET / 'current.json').is_file():
        return _base(source, 'no published stage', free)
    try:
        pointer = _read(BUCKET / 'current.json')
        files, identity = _inventory(source)
        if pointer.get('owner') != OWNER or pointer.get('identity') != identity:
            return _base(source, 'source tree changed since publication', free)
        directory = BUCKET / _generation_name(pointer, identity)
        info = _verify_generation(directory, source, files, identity, deep=verify)
    except (OSError, ValueError, KeyError) as exc:
        return _base(source, f'unusable stage: {exc}', free)
    return dict(_base(source, 'verified current source metadata and staged files', free), staged=True,
                data_dir=str(directory / 'data'), manifest_path=str(directory / 'manifest.json'), file_count=len(files),
                byte_count=info['bytes'], manifest_sha256=_sha(directory / 'manifest.json'),
                source_inventory_sha256=identity, full_checksum_verified_on_this_call=verify)


def _generation_name(pointer, identity):
    name = pointer['generation']
    if not re.fullmatch('gen-' + re.escape(identity) + '-[0-9a-f]{16}', name):
        raise ValueError('Invalid published generation name')
    return name


def resolve_data_dir(source=SOURCE):
    """Return the immutable fullres mirror for the current source, else the original fullres directory."""
    return Path(stage_status(source)['data_dir'])


def _remove_owned_generation(directory):
    if directory.parent != BUCKET or directory.is_symlink() or not directory.is_dir():
        raise RuntimeError(f'Unsafe cleanup path {directory}')
    name = directory.name
    if not (re.fullmatch(r'gen-[0-9a-f]{64}-[0-9a-f]{16}', name) or re.fullmatch(r'partial-[0-9a-f]{32}', name)):
        raise RuntimeError(f'Unrecognized generation {directory}')
    marker = directory / 'owner'
    if marker.is_symlink() or not marker.is_file() or marker.read_text() != OWNER:
        raise RuntimeError(f'Missing generation ownership marker at {directory}')
    for root, dirs, _ in os.walk(directory, followlinks=False):
        os.chmod(root, 0o700)
    shutil.rmtree(directory)


def _stage_once(source, files, identity):
    work = BUCKET / ('partial-' + uuid.uuid4().hex)
    work.mkdir(mode=0o700)
    (work / 'owner').write_text(OWNER)
    payload = work / 'data'; payload.mkdir()
    files_out = {}; nbytes = 0
    try:
        for name, expected in sorted(files.items()):
            path = payload / name
            path.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            with (source / name).open('rb') as src, path.open('xb') as dest:
                if _stamp(os.fstat(src.fileno())) != expected:
                    raise RuntimeError(f'Source changed while staging {name}')
                for buf in iter(lambda: src.read(BLOCK), b''):
                    h.update(buf); dest.write(buf)
                if _stamp(os.fstat(src.fileno())) != expected:
                    raise RuntimeError(f'Source changed while copying {name}')
            path.chmod(0o444)
            if _sha(path) != h.hexdigest():
                raise RuntimeError(f'Copied file failed SHA-256: {name}')
            files_out[name] = {'source_stat': expected, 'sha256': h.hexdigest(), 'mirror_ctime_ns': path.stat().st_ctime_ns}
            nbytes += expected[2]
            if len(files_out) % 200 == 0:
                print(f'Staged {len(files_out)}/{len(files)} files, {nbytes / 1024**3:.2f} GiB', file=sys.stderr, flush=True)
        if _inventory(source)[1] != identity:
            raise RuntimeError('Source tree changed before stage publication')
        for root, _, _ in os.walk(payload, topdown=False):
            os.chmod(root,0o555)
        _json(work / 'manifest.json', {'owner': OWNER, 'schema': 1, 'source': str(source.resolve()), 'identity': identity,
                                       'bytes': nbytes, 'files': files_out, 'checksum': 'SHA-256 of source stream independently reread on tmpfs'})
        (work / 'manifest.json').chmod(0o444); (work / 'owner').chmod(0o444); work.chmod(0o555)
        final = BUCKET / ('gen-' + identity + '-' + uuid.uuid4().hex[:16])
        os.rename(work, final)
        _json(BUCKET / 'current.json', {'owner': OWNER,'identity':identity,'generation':final.name})
    finally:
        if work.exists():
            _remove_owned_generation(work)


def stage(source=SOURCE):
    source = Path(source)
    if not source.is_dir():
        raise FileNotFoundError(source)
    if _free() < MIN_FREE:
        return _base(source, 'tmpfs free space below 50 GiB')
    started = time.perf_counter()
    with _lock():
        prior = stage_status(source)
        if prior['staged']:
            return dict(prior, reused=True, wall_seconds=time.perf_counter()-started)
        for attempt in range(2):
            files, identity = _inventory(source); byte_count = sum(v[2] for v in files.values())
            if _free() - byte_count < MIN_FREE:
                return _base(source, 'copy would leave less than 50 GiB free on tmpfs')
            try:
                _stage_once(source, files, identity)
                break
            except RuntimeError as exc:
                if attempt or 'Source' not in str(exc):
                    raise
            except OSError as exc:
                if exc.errno == errno.ENOENT and not attempt:
                    continue
                if exc.errno != errno.ENOSPC:
                    raise
                return _base(source, 'tmpfs filled during copy')
        result = stage_status(source)
        return dict(result, reused=False, wall_seconds=time.perf_counter()-started)


def cleanup():
    if not BUCKET.exists() or not _owned_root():
        return {'removed': [], 'reason':'no owned stage'}
    with _lock():
        pointer = BUCKET / 'current.json'
        if pointer.is_file() and not pointer.is_symlink() and _read(pointer).get('owner') == OWNER:
            pointer.unlink()
        removed = []
        for p in sorted(BUCKET.iterdir()):
            if not p.is_symlink() and p.is_dir() and (re.fullmatch(r'gen-[0-9a-f]{64}-[0-9a-f]{16}', p.name) or re.fullmatch(r'partial-[0-9a-f]{32}', p.name)):
                _remove_owned_generation(p); removed.append(p.name)
        return {'removed':removed, 'remaining_control_directory':str(BUCKET)}


@functools.lru_cache(maxsize=1024)
def _image_shape(path, size, mtime_ns):
    import blosc2
    array = blosc2.open(path, mode='r')
    if len(array.shape) != 4 or array.shape[0] != 1:
        raise ValueError(f'Unexpected preprocessed CT shape {path}: {array.shape}')
    return tuple(int(v) for v in array.shape[1:])


def _sample_plan(directory, split, seed, count, rank, world_size):
    import numpy as np
    folds = _read(DATASET / 'splits_final.json')[0]
    if split not in ('train','val') or set(folds['train']) & set(folds['val']):
        raise ValueError('Invalid fold-0 split')
    cases = sorted(folds[split])[rank::world_size]
    if not cases:
        raise ValueError('Empty patient partition')
    plan = []
    for i in range(count):
        rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
        case = cases[int(rng.integers(len(cases)))]
        path = directory / (case+'.b2nd'); s = path.stat()
        shape = _image_shape(str(path), s.st_size, s.st_mtime_ns)
        # Negative origins give symmetric zero-image/-1-label padding for an undersized axis.
        start = [int(rng.integers(0, n-159)) if n >= 160 else -((160-n)//2) for n in shape]
        plan.append({'case':case, 'start':start, 'volume_shape':list(shape)})
    return plan


class _CropDataset:
    def __init__(self, directory, plan):
        self.directory = directory
        self.plan = plan

    def __len__(self):
        return len(self.plan)

    def __getitem__(self, index):
        import blosc2
        import numpy as np
        import torch
        row = self.plan[index]; start = row['start']; case = row['case']; shape = row['volume_shape']
        idx = (slice(None),) + tuple(slice(max(0, i), min(n, i+160)) for i,n in zip(start,shape))
        img = blosc2.open(str(self.directory/(case+'.b2nd')), mode='r')
        seg = blosc2.open(str(self.directory/(case+'_seg.b2nd')), mode='r')
        if tuple(img.shape) != tuple(seg.shape) or tuple(img.shape[1:]) != tuple(shape):
            raise ValueError(f'CT/seg geometry changed for {case}')
        x = np.ascontiguousarray(img[idx], dtype=np.float32)
        y = np.ascontiguousarray(seg[idx], dtype=np.int16)
        if x.shape != (1,160,160,160):
            pad = [(0,0)] + [(max(0, -a), max(0, a+160-n)) for a,n in zip(start,shape)]
            x = np.pad(x,pad,constant_values=0); y = np.pad(y,pad,constant_values=-1)
        return torch.from_numpy(x), torch.from_numpy(y)


def _worker_init(_):
    import blosc2
    import torch
    torch.set_num_threads(1)
    blosc2.set_nthreads(1)


def _available_ram():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) * 1024
    raise RuntimeError('Cannot determine available host RAM')


def _queue_budget(batch, workers, prefetch):
    # Allow for the multiprocessing shared-memory batch, its pinned counterpart,
    # the collating sample list, two borrowed batches and each spawned Python worker.
    one = batch * 160**3 * 6
    ram = _available_ram(); shm = _free()
    for factor in range(prefetch, 0, -1):
        staged = one * (workers * factor + 3)
        estimate = 2 * staged + workers * (one + 512*1024**2)
        if estimate < .50 * ram and staged < .60 * shm:
            return {'requested_prefetch_factor':prefetch, 'prefetch_factor':factor, 'estimated_host_peak_bytes':estimate,
                    'estimated_shm_queue_bytes':staged,'host_available_bytes':ram,'shm_free_bytes':shm}
    raise MemoryError(f'Cannot safely prefetch B={batch}, workers={workers} with RAM={ram} and /dev/shm free={shm}')


def make_crop_loader(*, batch_size, num_workers=8, n_batches=16, seed=17008, split='train', data_dir=None,
                     prefetch_factor=2, pin_memory=True, rank=0, world_size=1):
    """Ordered real crop stream: CT float32 and labels int16, each [B,1,160,160,160].

    rank/world_size slices the sorted patient pool into disjoint partitions. Crop
    identities/coordinates are a pure function of seed and sample index, independent
    of worker count and timing. No intensity augmentation or optimizer step occurs.
    """
    import torch
    if min(batch_size,n_batches,prefetch_factor,world_size) < 1 or num_workers < 0 or not 0 <= rank < world_size:
        raise ValueError('Invalid loader size, queue, or rank')
    directory = Path(data_dir) if data_dir is not None else resolve_data_dir()
    plan = _sample_plan(directory, split, seed, batch_size*n_batches, rank, world_size)
    memory = _queue_budget(batch_size, num_workers, prefetch_factor)
    options = {'multiprocessing_context':'spawn', 'worker_init_fn':_worker_init,
               'prefetch_factor':memory['prefetch_factor']} if num_workers else {}
    loader = torch.utils.data.DataLoader(_CropDataset(directory,plan), batch_size=batch_size, num_workers=num_workers,
                                        shuffle=False, pin_memory=pin_memory, persistent_workers=False,
                                        generator=torch.Generator().manual_seed(seed), **options)
    loader.queue_budget = memory
    return loader


def _bench_env():
    sys.dont_write_bytecode = True
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    from pilot_runner import setup_env
    setup_env()


def _consume_batches(iterator, count, net, device, batch_size, copy_stream, buffers):
    import torch
    compute = torch.cuda.current_stream(device); events = []; host_times = []
    torch.cuda.synchronize(device)
    origin = torch.cuda.Event(enable_timing=True); origin.record(compute); origin.synchronize()
    start = time.perf_counter()
    for j in range(count):
        slot = j % 2
        if j >= 2:
            # At most two batches in flight. Host loading and the next H2D transfer
            # can execute while the preceding real model forward is running.
            events[j-2][3].synchronize()
        t0 = time.perf_counter(); host_x, host_y = next(iterator); host_times.append(time.perf_counter()-t0)
        if not host_x.is_pinned() or not host_y.is_pinned() or tuple(host_x.shape) != (batch_size,1,160,160,160):
            raise RuntimeError('Loader did not return the required pinned full batch')
        if host_y.shape != host_x.shape or host_y.dtype != torch.int16:
            raise RuntimeError('Unexpected real label batch')
        x,y=buffers[slot]
        e0,ready,begin,end = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        with torch.cuda.stream(copy_stream):
            e0.record(copy_stream)
            x.copy_(host_x,non_blocking=True); y.copy_(host_y,non_blocking=True)
            ready.record(copy_stream)
        compute.wait_event(ready); begin.record(compute)
        with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            output = net(x)
        if isinstance(output,torch.Tensor) and output.shape[0] != batch_size:
            raise ValueError('Frozen consumer returned an unexpected batch dimension')
        del output
        end.record(compute); events.append((e0,ready,begin,end))
    events[-1][3].synchronize(); wall = time.perf_counter()-start
    rows = []
    for j,(copy_begin,ready,begin,end) in enumerate(events):
        previous = events[j-1][3] if j else origin
        gap = max(0., previous.elapsed_time(begin))
        # Only count readiness AFTER the previous GPU forward completes. H2D and
        # host queue wait overlapping that forward do not contribute to this stall.
        wait = min(gap, max(0., previous.elapsed_time(ready)))
        rows.append({'host_next_ms': 1000*host_times[j], 'h2d_ms':copy_begin.elapsed_time(ready),
                     'gpu_forward_ms':begin.elapsed_time(end),'gpu_between_consumer_ms':gap,'exposed_data_ready_ms':wait})
    steady_ms = events[0][3].elapsed_time(events[-1][3]) if count > 1 else 0.
    fraction = sum(r['exposed_data_ready_ms'] for r in rows[1:])/steady_ms if steady_ms>0. else None
    return {'batch_rows':rows, 'wall_seconds':wall, 'end_to_end_patches_per_second':count*batch_size/wall,
            'steady_patches_per_second':(count-1)*batch_size/(steady_ms/1000) if steady_ms>0. else None,
            'steady_exposed_data_wait_fraction':fraction, 'target_lt_0.02':fraction < .02 if fraction is not None else None}


def benchmark(args, save):
    _bench_env()
    import torch
    if not torch.cuda.is_available() or args.steps < 2 or args.warmup < 1 or min(args.workers)<1:
        raise ValueError('Benchmark needs CUDA, positive workers, at least one warmup and two measured steps')
    device = torch.device(args.device)
    torch.cuda.set_device(device); torch.set_num_threads(2)
    free,total=torch.cuda.mem_get_info(device)
    safety_fraction=min(1., (torch.cuda.memory_allocated(device)+.90*free)/total)
    torch.cuda.set_per_process_memory_fraction(safety_fraction,device)
    stage_info = stage_status()
    directory = Path(args.data_dir) if args.data_dir else Path(stage_info['data_dir'])
    result={'status':'RUNNING','start_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()), 'device':str(device),
            'gpu_name':torch.cuda.get_device_name(device),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
            'data_directory':str(directory),'stage':stage_info,'free_vram_at_launch_bytes':free,'vram_cap_fraction_of_initial_free':.90,
            'batch_size':args.batch_size,'warmup_batches':args.warmup,'measured_batches':args.steps,'worker_counts':args.workers,
            'sampling':'Uniform patient and valid 160-cube origin in fold-0 train. Native preprocessed intensity and segmentation. Identical ordered crops for all worker counts.',
            'consumer':'Frozen s17 BF16 evaluation forward, with no optimizer updates. CUDA streams overlap pinned input/label H2D with model execution.',
            'worker_setting':'PyTorch DataLoader num_workers, with nnUNet_n_proc_DA set to the same number. Native nnUNet augmentation is outside this loader measurement.',
            'data_wait_definition':'Positive time from the preceding GPU forward end until the next pinned batch H2D is ready, clipped to the inter-forward gap. Steady fraction excludes the first measured batch. Host next() time is also recorded and can overlap compute.',
            'seed':args.seed,'model_factory':args.model_factory,'measurements':{}}
    save(result)
    try:
        name, attr = args.model_factory.split(':',1)
        net = getattr(importlib.import_module(name),attr)(device).to(device).eval().requires_grad_(False)
        buffers = [(torch.empty((args.batch_size,1,160,160,160),device=device,dtype=torch.float32),
                    torch.empty((args.batch_size,1,160,160,160),device=device,dtype=torch.int16)) for _ in range(2)]
        copy_stream=torch.cuda.Stream(device=device)
    except Exception as exc:
        result.update(status='ERROR', error=type(exc).__name__, message=str(exc)); save(result)
        raise
    for workers in args.workers:
        os.environ['nnUNet_n_proc_DA']=str(workers)
        iterator = None
        try:
            loader = make_crop_loader(batch_size=args.batch_size, num_workers=workers, n_batches=args.steps+args.warmup,
                                      seed=args.seed, data_dir=directory, prefetch_factor=args.prefetch_factor)
            plan = loader.dataset.plan
            if 'sample_plan' in result and result['sample_plan'] != plan:
                raise RuntimeError('Crop order differs between worker settings')
            result['sample_plan']=plan
            t0=time.perf_counter(); iterator=iter(loader)
            startup=time.perf_counter()-t0
            warm = _consume_batches(iterator,args.warmup,net,device,args.batch_size,copy_stream,buffers)
            torch.cuda.reset_peak_memory_stats(device)
            row=_consume_batches(iterator,args.steps,net,device,args.batch_size,copy_stream,buffers)
            row.update({'status':'COMPLETE','worker_process_start_seconds':startup,'warmup_wall_seconds':warm['wall_seconds'],
                        'queue_budget':loader.queue_budget,'peak_allocated_bytes':torch.cuda.max_memory_allocated(device),
                        'peak_reserved_bytes':torch.cuda.max_memory_reserved(device),'pin_memory_verified':True,'non_blocking_h2d':True})
        except (MemoryError, RuntimeError, OSError) as exc:
            row={'status':'FAILED','error':type(exc).__name__,'message':str(exc)}
        finally:
            if iterator is not None:
                iterator._shutdown_workers()
        result['measurements'][str(workers)]=row; save(result)
        print(f'Loader workers={workers}, status={row["status"]}, exposed_wait={row.get("steady_exposed_data_wait_fraction")}',file=sys.stderr,flush=True)
    good={k:r for k,r in result['measurements'].items() if r['status']=='COMPLETE'}
    result['status']='COMPLETE' if len(good)==len(args.workers) else 'PARTIAL'
    result['best_measured_workers']=int(max(good,key=lambda k:good[k]['steady_patches_per_second'])) if good else None
    eligible={k:r for k,r in good.items() if r['target_lt_0.02']}
    result['workers_meeting_data_wait_target']=sorted(int(k) for k in eligible)
    result['fastest_workers_meeting_target']=int(max(eligible,key=lambda k:eligible[k]['steady_patches_per_second'])) if eligible else None
    return result


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    for name in ('stage', 'status', 'cleanup'):
        sub = subs.add_parser(name)
        sub.add_argument('--output', type=Path, help='Optional JSON telemetry under /data2/primus-baseline/loop-v2/')
        if name == 'status':
            sub.add_argument('--verify', action='store_true', help='Reread original and staged bytes for every SHA-256.')
    sub=subs.add_parser('bench', help='Pinned real-crop data worker sweep using the frozen GPU consumer')
    sub.add_argument('--workers',type=int,nargs='+',default=[8,12,16]); sub.add_argument('--steps',type=int,default=16)
    sub.add_argument('--warmup',type=int,default=3); sub.add_argument('--batch-size',type=int,default=4)
    sub.add_argument('--prefetch-factor',type=int,default=2); sub.add_argument('--seed',type=int,default=17008)
    sub.add_argument('--device',default='cuda:0'); sub.add_argument('--model-factory',default='pilot_runner:load_s17')
    sub.add_argument('--data-dir',type=Path); sub.add_argument('--output',type=Path,default=DATA_AREA/'infra-benchmark'/'data_loader.json')
    args = parser.parse_args()
    target = args.output.resolve() if args.output else None
    if target and not target.is_relative_to(DATA_AREA.resolve()):
        parser.error('--output belongs under /data2/primus-baseline/loop-v2/')
    if target:
        target.parent.mkdir(parents=True, exist_ok=True)
    def save(result):
        if target:
            _json(target,result)
    if args.command == 'stage':
        result = stage()
    elif args.command == 'status':
        result = stage_status(verify=args.verify)
    elif args.command == 'cleanup':
        result = cleanup()
    else:
        result = benchmark(args,save)
    save(result)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), flush=True)
    if args.command == 'bench' and result['status'] != 'COMPLETE':
        raise SystemExit(2)


if __name__ == '__main__':
    cli()
