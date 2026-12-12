"""Batched KiTS23 fold-0 evaluation of frozen s17 with native nnUNet export."""
import argparse
import contextlib
import hashlib
import itertools
import json
import multiprocessing as mp
import os
import pickle
import queue
import subprocess
import sys
import time
import traceback
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

ROOT = Path('/home/root123/ddw/primus-baseline')
WORK = Path('/data2/primus-baseline/loop-v2')
DATA = ROOT / 'experiments/fold0-data/Dataset220_KiTS2023'
MODEL = (ROOT / 'experiments/train-stats/baseline-s17/nnUNet_results/Dataset220_KiTS2023'
         / 'COLIPRIPrimusTrainer__COLIPRIPlans__3d_fullres')
CKPT = MODEL / 'fold_0/checkpoint_final.safetensors'
PATCH = (160, 160, 160)
BATCHES = (8, 16, 24, 32, 48)


def read_json(path):
    return json.loads(Path(path).read_text())


def prepare_env():
    from pilot_runner import setup_env
    setup_env()


def cuda_inventory(ids):
    proc = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader,nounits'],
                          text=True, capture_output=True, check=True, timeout=8)
    devices = {int(parts[0]): parts[1].strip() for line in proc.stdout.splitlines()
               if len(parts := line.split(',')) == 2}
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    allowed = visible.split(',') if visible is not None else None
    for physical in ids:
        if physical not in (0, 1) or physical not in devices:
            raise ValueError(f'Invalid physical GPU {physical}')
        if allowed is not None and not any(token.strip() == str(physical) or
                (token.strip().startswith('GPU-') and devices[physical].startswith(token.strip())) for token in allowed):
            raise ValueError(f'Physical GPU {physical} is outside CUDA_VISIBLE_DEVICES={visible}')
    return {str(i): devices[i] for i in ids}


def worker_process(pid, root_pid):
    if not root_pid:
        return False
    seen = set()
    while pid > 1 and pid not in seen:
        if pid == root_pid:
            return True
        seen.add(pid)
        try:
            line = next(x for x in Path(f'/proc/{pid}/status').read_text().splitlines() if x.startswith('PPid:'))
            pid = int(line.split()[1])
        except (OSError, ValueError, StopIteration):
            return False
    return False


def secondary_sample(physical, device_uuid, worker_pid):
    sample = {'unix': time.time(), 'physical_gpu': physical}
    def run(*args):
        return subprocess.run(['nvidia-smi', *args], capture_output=True, text=True, check=True, timeout=5).stdout
    try:
        levels = run('-i', str(physical), '--query-gpu=utilization.gpu,memory.free', '--format=csv,noheader,nounits')
        util, free = [int(v.strip()) for v in levels.strip().split(',')]
        applications = run('--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits')
        pids = {int(v[1].strip()) for line in applications.splitlines() if len(v := line.split(',')) == 2 and v[0].strip().lower() == device_uuid.lower()}
        sample.update(utilization_pct=util, free_mib=free, compute_pids=sorted(pids))
    except (OSError, ValueError, subprocess.SubprocessError) as err:
        sample['error'] = str(err)
        return sample
    pid_sm = {}
    try:
        lines = run('pmon', '-i', str(physical), '-s', 'u', '-c', '1').splitlines()
        header = next(s.lstrip('#').split() for s in lines if s.startswith('#') and 'pid' in s.split() and 'sm' in s.split())
        pid_col, sm_col = header.index('pid'), header.index('sm')
        for line in lines:
            parts = line.split()
            if len(parts) > max(pid_col, sm_col) and parts[pid_col].isdigit() and parts[sm_col].isdigit():
                pid_sm[int(parts[pid_col])] = int(parts[sm_col])
    except (OSError, ValueError, StopIteration, subprocess.SubprocessError) as err:
        sample['pmon_unavailable'] = str(err)
    observed = pids | set(pid_sm)
    own = {pid for pid in observed if worker_process(pid, worker_pid)}
    sample.update(worker_pids=sorted(own), external_pids=sorted(observed - own),
                  per_pid_sm_pct={str(pid): pct for pid, pct in pid_sm.items()})
    return sample


def secondary_action(state, sample, now, args, active):
    if sample.get('error'):
        if not active:
            state.update(idle_since=None, consecutive_idle_samples=0)
        return None
    foreign = set(sample['external_pids'])
    sm = sample['per_pid_sm_pct']
    busy = {p for p in foreign if sm.get(str(p), 0) > args.join_util_pct}
    sample['active_external_pids'] = sorted(busy)
    if active:
        if busy:
            state['retire_reason'] = 'External PID-level SM activity above threshold'
            return 'retire'
        # Total SM usage now includes our worker. Do not mistake its own work for contention.
        known = set(state.get('admission_resident_pids', []))
        unknown_new = {p for p in foreign - known if str(p) not in sm}
        if unknown_new and unknown_new & set(state.get('previous_unattributed_new_pids', [])):
            state['retire_reason'] = 'A new external compute PID persisted with unavailable per-PID activity'
            return 'retire'
        state['previous_unattributed_new_pids'] = sorted(unknown_new)
        return None
    quiet = sample['utilization_pct'] <= args.join_util_pct and sample['free_mib'] >= args.join_free_gib * 1024 and not busy
    changed = set(state.get('last_observed_external_pids', [])) != foreign
    state['last_observed_external_pids'] = sorted(foreign)
    if not quiet or changed:
        state.update(idle_since=None, consecutive_idle_samples=0)
    if quiet:
        if state.get('idle_since') is None:
            state['idle_since'] = now
        state['consecutive_idle_samples'] = state.get('consecutive_idle_samples', 0) + 1
        if state['consecutive_idle_samples'] >= 3 and now - state['idle_since'] >= args.join_idle_seconds:
            state['admission_resident_pids'] = sorted(foreign)
            return 'join'
    return None


def check_data(args):
    from data_stage import resolve_data_dir
    data = Path(args.data_dir or resolve_data_dir()).resolve()
    split = read_json(DATA / 'splits_final.json')[0]
    cases = sorted(split['val'])
    if len(cases) != 98 or len(set(cases)) != 98 or set(cases) & set(split['train']):
        raise RuntimeError('Unexpected KiTS23 fold-0 partition')
    if args.calibration_cases:
        cases, args.calibration_geometry = choose_calibration_cases(cases, data)
    if args.cases:
        selected = [c.strip() for c in args.cases.split(',')]
        if not set(selected) <= set(cases) or len(selected) != len(set(selected)):
            raise ValueError('Each --cases ID must be distinct and in the official fold-0 validation set')
        cases = selected
    if args.limit:
        cases = cases[:args.limit]
    if args.mode == 'sweep' and not (args.cases or args.limit):
        cases = cases[:1]
    for case in cases:
        for ext in ('.b2nd', '.pkl'):
            if not (data / (case + ext)).is_file():
                raise FileNotFoundError(data / (case + ext))
    return data, cases


def choose_calibration_cases(cases, data):
    from statistics import median_low
    ranked = []
    for case in cases:
        with (data / (case + '.pkl')).open('rb') as f:
            spacing = [float(s) for s in pickle.load(f)['spacing']]
        ranked.append((max(spacing) / min(spacing), case, spacing))
    ranked.sort()
    ordinary = [r for r in ranked if r[0] <= 3]
    separate = [r for r in ranked if r[0] > 3]
    chosen = [ranked[0], median_low(ordinary or ranked), (separate or ranked)[0], ranked[-1]]
    for r in (ranked[len(ranked)//4], ranked[3*len(ranked)//4], *ranked):
        if len({c for _, c, _ in chosen}) >= 4:
            break
        chosen.append(r)
    selected = list(dict.fromkeys(c for _, c, _ in chosen))
    return selected, {'source': 'official native-spacing metadata from all validation patients',
                      'fold_cases': len(ranked), 'isotropic_cases_in_fold': sum(r[0] <= 1.00001 for r in ranked),
                      'spacing_ratio_above_3_in_fold': len(separate),
                      'selected_spacing_mm': {case: spacing for _, case, spacing in chosen}}


def plans(host=None):
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from nnunetv2.utilities.checkpoints import read_checkpoint_metadata
    manager = PlansManager(host['plans'] if host is not None else read_json(MODEL / 'plans.json'))
    config = manager.get_configuration('3d_fullres')
    dataset = host['dataset'] if host is not None else read_json(MODEL / 'dataset.json')
    labels = manager.get_label_manager(dataset)
    metadata = host['metadata'] if host is not None else read_checkpoint_metadata(str(CKPT))
    axes = tuple(metadata['inference_allowed_mirroring_axes'])
    if len(axes) != 3 or set(axes) != {0, 1, 2}:
        raise ValueError(f'Unexpected s17 mirror axes {axes}')
    if tuple(config.patch_size) != PATCH or labels.num_segmentation_heads != 3 or dataset['regions_class_order'] != [1, 3, 2]:
        raise ValueError('Unexpected frozen s17 patch geometry or region heads')
    return manager, config, labels, dataset, axes


def mirror_views(axes, mode):
    if mode == 'fast_1view':
        return [()]
    # Tensor axes include the batch and channel dimensions.
    mapped = tuple(int(a) + 2 for a in axes)
    return [()] + [v for n in range(1, len(mapped) + 1) for v in itertools.combinations(mapped, n)]


def read_case(data, case, image_needed=True):
    import numpy as np
    import torch
    started = time.monotonic()
    with (data / (case + '.pkl')).open('rb') as src:
        props = pickle.load(src)
    image = None
    if image_needed:
        import blosc2
        arr = blosc2.open(str(data / (case + '.b2nd')), mode='r')
        image = torch.from_numpy(np.ascontiguousarray(arr[:])).pin_memory()
        if image.ndim != 4 or image.shape[0] != 1:
            raise ValueError(f'Invalid preprocessed CT for {case}: {tuple(image.shape)}')
    return case, props, image, started, time.monotonic() - started


def pad_and_steps(image, device):
    from acvl_utils.cropping_and_padding.padding import pad_nd_image
    from nnunetv2.inference.sliding_window_prediction import compute_steps_for_sliding_window
    volume = image.to(device=device, non_blocking=True)
    volume, revert = pad_nd_image(volume, PATCH, 'constant', {'value': 0}, True, None)
    axes = compute_steps_for_sliding_window(tuple(volume.shape[1:]), PATCH, 0.5)
    return volume, list(itertools.product(*axes)), tuple(revert[1:])


def region(c):
    return (slice(None), *(slice(i, i + p) for i, p in zip(c, PATCH)))


def accumulate_group(net, volume, coords, views, batch, g, canvas, counts, dtype):
    """One group of contiguous window/view samples; no device-to-host synchronization."""
    import torch
    real = len(coords)
    width = max(1, batch // len(views))
    # Duplicate a real crop to fill the compile-time batch. Ignore those outputs.
    padded = coords + [coords[-1]] * (width - real)
    images = torch.stack([volume[region(c)] for c in padded], dim=0)
    per_call = min(len(views), batch // width)
    summed = None
    with torch.autocast('cuda', dtype=dtype):
        for v0 in range(0, len(views), per_call):
            group = views[v0:v0 + per_call]
            inputs = [images if not v else torch.flip(images, v) for v in group]
            mixed = inputs[0] if len(inputs) == 1 else torch.cat(inputs, dim=0)
            logits = net(mixed.contiguous())
            if isinstance(logits, (list, tuple)):
                logits = logits[0]
            if logits.shape != (len(group) * width, 3, *PATCH):
                raise ValueError(f'Unexpected s17 logits {tuple(logits.shape)}')
            for j, v in enumerate(group):
                part = logits[j * width:j * width + real]
                if v:
                    part = torch.flip(part, v)
                # s17's original Gaussian canvas and view summation use FP16.
                if summed is None:
                    summed = part.to(dtype=torch.float16, copy=True)
                else:
                    summed.add_(part.to(torch.float16))
    summed.div_(len(views)).mul_(g)
    for i, c in enumerate(coords):
        sl = region(c)
        canvas[sl].add_(summed[i])
        counts[sl[1:]].add_(g)
    return width * len(views)


def group_batch(main_batch, spatial_windows, view_count, tail_buckets):
    needed = spatial_windows * view_count
    if not tail_buckets or needed >= main_batch:
        return main_batch
    return next((b for b in BATCHES if needed <= b <= main_batch), main_batch)


def predict_case(net, ct, batch, views, g, dtype, device, tail_buckets=False):
    import torch
    with torch.inference_mode():
        volume, coords, revert = pad_and_steps(ct, device)
        canvas = torch.zeros((3, *volume.shape[1:]), dtype=torch.float16, device=device)
        counts = torch.zeros_like(canvas[0])
        windows_per_group = max(1, batch // len(views))
        padded_forwards = 0
        batch_groups = {}
        for i in range(0, len(coords), windows_per_group):
            group = coords[i:i + windows_per_group]
            selected = group_batch(batch, len(group), len(views), tail_buckets)
            padded_forwards += accumulate_group(net, volume, group, views, selected, g, canvas, counts, dtype)
            batch_groups[str(selected)] = batch_groups.get(str(selected), 0) + 1
        canvas.div_(counts)
        return canvas[(slice(None), *revert)], len(coords), padded_forwards, batch_groups


def official_predictor(net, details, device):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    plan, conf, _, dataset, axes = details
    predictor = nnUNetPredictor(tile_step_size=.5, use_gaussian=True, use_mirroring=True,
                               perform_everything_on_device=True, device=device, allow_tqdm=False)
    predictor.manual_initialization(net, plan, conf, None, dataset, 'COLIPRIPrimusTrainer', axes)
    return predictor


def compiled_model(net, args):
    import torch
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    if args.compile_mode == 'none':
        return net
    # The batch sweep deliberately exercises five static batch shapes.
    import torch._dynamo
    limit = 'recompile_limit' if hasattr(torch._dynamo.config, 'recompile_limit') else 'cache_size_limit'
    setattr(torch._dynamo.config, limit, max(16, getattr(torch._dynamo.config, limit)))
    return torch.compile(net, mode=args.compile_mode, dynamic=False)


def sdpa_scope(selected):
    if selected == 'auto':
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    name = {'flash': 'FLASH_ATTENTION', 'cudnn': 'CUDNN_ATTENTION', 'efficient': 'EFFICIENT_ATTENTION'}[selected]
    return sdpa_kernel(getattr(SDPBackend, name))


def gaussian(device):
    from nnunetv2.inference.sliding_window_prediction import compute_gaussian
    return compute_gaussian(PATCH, sigma_scale=1./8, value_scaling_factor=10, device=device)


def launch_host_copy(logits, device, transfer):
    import torch
    host = torch.empty(logits.shape, dtype=logits.dtype, device='cpu', pin_memory=True)
    start_copy, end_copy = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    transfer.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(transfer):
        start_copy.record(transfer)
        host.copy_(logits, non_blocking=True)
        logits.record_stream(transfer)
        end_copy.record(transfer)
    return host, start_copy, end_copy


def native_confusion(reference, candidate):
    import numpy as np
    if reference.shape != candidate.shape or reference.ndim != 3:
        raise ValueError(f'Native label shapes differ: {reference.shape} vs {candidate.shape}')
    table = np.zeros((4, 4), dtype=np.int64)
    for start in range(0, reference.shape[0], 16):
        a, b = reference[start:start + 16], candidate[start:start + 16]
        if a.min() < 0 or b.min() < 0 or a.max() > 3 or b.max() > 3:
            raise ValueError('A native restoration returned an unexpected KiTS23 label')
        ids = a.astype(np.uint8, copy=False) * 4 + b.astype(np.uint8, copy=False)
        table += np.bincount(ids.reshape(-1), minlength=16).reshape(4, 4)
    return confusion_summary(table)


def confusion_summary(table):
    import numpy as np
    table = np.asarray(table, dtype=np.int64)
    n = int(table.sum())
    mismatch = n - int(np.trace(table))
    dice = {}
    for key, values in (('kidney_and_masses', [1, 2, 3]), ('masses', [2, 3]), ('tumor', [2]), ('cyst', [3])):
        den = int(table[values, :].sum() + table[:, values].sum())
        tp = int(table[np.ix_(values, values)].sum())
        dice[key] = 2 * tp / den if den else 1.0
    return {'voxel_confusion_reference_rows_gpu_columns': table.tolist(), 'differing_voxels': mismatch, 'native_voxels': n,
            'differing_fraction': mismatch / n if n else None, 'native_region_dice_between_restorations': dice}


def copy_for_export(logits, props, details, device, transfer, method):
    import torch
    bundle = {}
    if method in ('official', 'paired'):
        bundle['logits'] = launch_host_copy(logits, device, transfer)
    if method in ('gpu', 'paired'):
        from pilot_runner import restore_native_gpu
        plan, conf, labels, _, _ = details
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        with torch.inference_mode():
            if method == 'gpu':
                lo, hi = torch.aminmax(logits)
                torch._assert_async(torch.isfinite(lo) & torch.isfinite(hi), 'Nonfinite preprocessed logits before GPU native restoration')
            native = restore_native_gpu(logits, plan, conf, labels, props)
        if native.dtype != torch.uint8 or native.device != device or native.ndim != 3:
            raise ValueError(f'GPU restore must return uint8 native-grid labels, got {native.shape} {native.dtype} {native.device}')
        end.record()
        bundle['restore_events'] = (begin, end)
        bundle['native'] = launch_host_copy(native, device, transfer)
    return bundle


def export_case(args, details, item, info, bundle=None, events=None):
    import numpy as np
    from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape
    from pilot_runner import native_case_metrics
    case, props, _, case_started, read_s = item
    plan, conf, labels, dataset, _ = details
    export_started = time.monotonic()
    ending = dataset['file_ending']
    comparison = None
    official = None
    if bundle is None:
        path = MODEL / 'fold_0/validation' / (case + ending)
        pred = np.asarray(plan.image_reader_writer_class().read_seg(str(path))[0])[0]
        info['official_prediction'] = str(path)
    else:
        anchor, anchor_t, infer_start, infer_end = events
        copy_seconds = 0.0
        if 'logits' in bundle:
            host, c0, c1 = bundle['logits']
            c1.synchronize()
            copy_seconds += c0.elapsed_time(c1) / 1000
            if not np.isfinite(host.numpy()).all():
                raise FloatingPointError(f'Nonfinite sliding-window logits in {case}')
            cpu_start = time.monotonic()
            official = convert_predicted_logits_to_segmentation_with_correct_shape(host, plan, conf, labels, props,
                                                  return_probabilities=False, num_threads_torch=args.threads)
            info['official_cpu_restore_seconds'] = time.monotonic() - cpu_start
        if 'native' in bundle:
            host, c0, c1 = bundle['native']
            c1.synchronize()
            copy_seconds += c0.elapsed_time(c1) / 1000
            g0, g1 = bundle['restore_events']
            info['gpu_native_restore_seconds'] = g0.elapsed_time(g1) / 1000
            pred = host.numpy()
            if official is not None:
                comparison = native_confusion(official, pred)
                spacing = [float(s) for s in props['spacing']]
                comparison.update(native_shape=list(pred.shape), native_spacing=spacing,
                                  isotropic_native_spacing=bool(np.allclose(spacing, spacing[0], rtol=1e-5, atol=1e-6)))
        else:
            pred = official
        info.update(inference_gpu_seconds=infer_start.elapsed_time(infer_end) / 1000,
                    inference_start_monotonic=anchor_t + anchor.elapsed_time(infer_start) / 1000,
                    inference_end_monotonic=anchor_t + anchor.elapsed_time(infer_end) / 1000,
                    transferred_bytes=sum(int(bundle[k][0].numel() * bundle[k][0].element_size()) for k in ('native','logits') if k in bundle),
                    d2h_seconds=copy_seconds)
        if args.save_predictions:
            dest = Path(args.save_predictions)
            dest.mkdir(parents=True, exist_ok=True)
            plan.image_reader_writer_class().write_seg(pred, str(dest / (case + ending)), props)
    restore_done = time.monotonic()
    metrics = native_case_metrics(case, pred, props)
    if comparison is not None:
        comparison['official_metrics'] = native_case_metrics(case, official, props) if comparison['differing_voxels'] else metrics
        comparison['identical_arrays_share_metric_evaluation'] = comparison['differing_voxels'] == 0
    finished = time.monotonic()
    info.update(read_seconds=read_s, native_restore_and_transfer_wait_seconds=restore_done - export_started,
                metric_seconds=finished - restore_done, active_case_wall_seconds=finished - case_started, finished_monotonic=finished)
    row = {'case': case, 'metrics': metrics, 'timing': info}
    if comparison is not None:
        row['paired_native_restoration'] = comparison
    return row


def physical_worker(gpu, uuid, threads):
    # Set visibility before importing torch in each spawn-created worker.
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    prepare_env()
    import torch
    from pilot_runner import gpu_budget
    dev = torch.device('cuda', 0)
    torch.cuda.set_device(dev)
    prop = torch.cuda.get_device_properties(dev)
    actual = str(prop.uuid).lower().removeprefix('gpu-')
    if actual != uuid.lower().removeprefix('gpu-'):
        raise RuntimeError(f'Expected physical GPU {gpu} {uuid}; CUDA reports {actual}')
    torch.set_num_threads(threads)
    limit = gpu_budget(dev, fraction=.90, enforce=True)
    return dev, limit


def next_lower(batch):
    return next((v for v in (32, 24, 16, 8, 4, 2, 1) if v < batch), None)


def oom_error(error):
    import torch
    return isinstance(error, torch.OutOfMemoryError) or 'out of memory' in str(error).lower()


class CaseQueue:
    """All workers share one cursor over the fixed sorted case list."""
    def __init__(self, ctx, cases):
        self.cases = tuple(cases)
        self.cursor = ctx.Value('i', 0)

    def remaining(self):
        return len(self.cases) - self.cursor.value

    def claim(self, retire):
        with self.cursor.get_lock():
            i = self.cursor.value
            if retire.is_set() or i == len(self.cases):
                return None
            self.cursor.value = i + 1
            return self.cases[i]

    def request_retirement(self, retire):
        # A claim either completes before this point or sees the set event.
        with self.cursor.get_lock():
            retire.set()


class WorkerMessages:
    def __init__(self, events, generation):
        self.events = events
        self.generation = generation

    def put(self, message):
        kind, gpu, payload = message
        self.events.put((kind, gpu, self.generation, payload))


class StandbyPermit:
    def __init__(self, ctx):
        self.decision = ctx.Value('i', 0)
        self.wake = ctx.Event()

    def resolve(self, admitted):
        if self.decision.value == 0:
            self.decision.value = 1 if admitted else -1
            self.wake.set()

    def wait(self, stopped):
        while not self.wake.wait(.25):
            if stopped.is_set():
                return False
        return self.decision.value == 1 and not stopped.is_set()


def standby_gpu_evidence(torch):
    pid = os.getpid()
    output = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True,
                             check=True, timeout=5).stdout
    records = [line.strip() for line in output.splitlines() if len(parts := line.split(',')) == 2 and parts[1].strip() == str(pid)]
    fd_targets = []
    for fd in Path('/proc/self/fd').iterdir():
        try:
            target = os.readlink(fd)
        except FileNotFoundError:
            continue
        if target.startswith('/dev/nvidia') or target.startswith('/dev/dri/render'):
            fd_targets.append(target)
    libraries = sorted({line.split()[-1].split('/')[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                        if any(term in line for term in ('/libcuda.so', '/libcudart.so', '/libnvidia-ml.so'))})
    info = {'unix': time.time(), 'torch_cuda_initialized': bool(torch.cuda.is_initialized()),
            'nvidia_compute_rows_for_pid': records, 'gpu_device_fds': sorted(set(fd_targets)),
            'mapped_driver_libraries': libraries}
    if info['torch_cuda_initialized'] or records or fd_targets:
        raise RuntimeError(f'Host preparation observed device access: {info}')
    return info


@contextlib.contextmanager
def cpu_checkpoint_only(torch):
    # The official CPU checkpoint decoder needs tensor operations only. Prevent
    # incidental framework probes from initializing a driver or choosing a GPU.
    from unittest.mock import patch
    def forbidden(*args, **kwargs):
        raise RuntimeError('CUDA initialization attempted during host checkpoint preparation')
    with contextlib.ExitStack() as stack:
        for name, fn in (('is_available', lambda: False), ('device_count', lambda: 0),
                         ('init', forbidden), ('_lazy_init', forbidden), ('set_device', forbidden)):
            stack.enter_context(patch.object(torch.cuda, name, fn))
        if hasattr(getattr(torch, 'accelerator', None), 'is_available'):
            stack.enter_context(patch.object(torch.accelerator, 'is_available', lambda: False))
        for name in ('_cuda_init', '_cuda_setDevice', '_cuda_getDeviceCount'):
            if hasattr(torch._C, name):
                stack.enter_context(patch.object(torch._C, name, forbidden))
        yield


def checkpoint_identity():
    st = CKPT.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def preload_host(uuid, threads):
    # Use the final UUID from the first import onward. Changing CUDA visibility
    # after an earlier device-count probe may permanently hide the GPU.
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    prepare_env()
    import torch
    before = standby_gpu_evidence(torch)
    with cpu_checkpoint_only(torch):
        from nnunetv2.utilities.checkpoints import load_network_weights, read_checkpoint_metadata
        from pilot_runner import FROZEN_SHA
        torch.set_num_threads(threads)
        frozen = read_json(ROOT / 'experiments/train-stats/provenance/freeze.json')
        declared = next(r['checkpoint'] for r in frozen['train_only_seeds'] if r['seed'] == 17)
        identity = checkpoint_identity()
        if (Path(declared['path']).resolve() != CKPT.resolve() or declared['bytes'] != identity[2]
                or declared['sha256'] != FROZEN_SHA):
            raise ValueError('Frozen checkpoint provenance mismatch in host preparation')
        metadata = read_checkpoint_metadata(str(CKPT))
        if (metadata['fold'], metadata['current_epoch'], metadata['inference_allowed_mirroring_axes']) != (0, 150, [0, 1, 2]):
            raise ValueError('Unexpected frozen checkpoint metadata in host preparation')
        host = {'plans': read_json(MODEL / 'plans.json'), 'dataset': read_json(MODEL / 'dataset.json'),
                'metadata': metadata, 'identity': identity, 'weights': load_network_weights(str(CKPT), 'cpu')}
        weights = host['weights']
        if not weights or not all(isinstance(t, torch.Tensor) and t.device.type == 'cpu' for t in weights.values()):
            raise ValueError('Host standby requires every frozen state tensor to be CPU-resident')
        stats = {'cpu_state_tensor_count': len(weights),
                 'cpu_state_bytes': sum(t.numel() * t.element_size() for t in weights.values())}
    if checkpoint_identity() != identity:
        raise ValueError('Frozen checkpoint changed while preparing CPU tensors')
    stats.update(host_cuda_before=before, host_cuda_after=standby_gpu_evidence(torch))
    return host, stats


def model_from_host(host, device):
    from pilot_runner import load_s17
    if checkpoint_identity() != host['identity']:
        raise ValueError('Frozen checkpoint changed between host preload and GPU permit')
    return load_s17(device, prepared_state=host.pop('weights')).eval()


def evaluate_worker(gpu, uuid, args, data, tasks, messages, stop, retire, first_case=None, host=None):
    device, budget = physical_worker(gpu, uuid, args.threads)
    import torch
    from pilot_runner import load_s17
    details = plans(host) if host is not None else plans()
    archived = args.mode == 'exact_official' and args.exact_source == 'archive'
    native = args.mode == 'exact_official' and not archived
    views = mirror_views(details[-1], args.mode)
    dtype = torch.bfloat16 if args.precision == 'bf16' else torch.float16
    net = predictor = g = transfer = None
    if not archived:
        net = model_from_host(host, device) if host is not None else load_s17(device).eval()
        if native:
            predictor = official_predictor(net, details, device)
        else:
            net = compiled_model(net, args)
            g = gaussian(device)
        transfer = torch.cuda.Stream(device=device)
    batch = args.batch_size_by_device[str(gpu)]
    anchor = torch.cuda.Event(enable_timing=True)
    anchor.record()
    anchor.synchronize()
    anchor_t = time.monotonic()
    assigned = 0
    pending = set()
    loading = deque()
    exhausted = False
    fallbacks = []
    # An opportunistic worker holds at most one unfinished patient, including export
    # and metrics. Its first patient was claimed before model loading. GPU 1 keeps
    # its normal prefetch and asynchronous export pipeline.
    optional = first_case is not None
    prefetch = 1 if optional else args.prefetch
    max_pending = 1 if optional else args.metric_workers + 1
    torch.cuda.reset_peak_memory_stats(device)
    ready = {'budget': budget, 'uuid': uuid, 'pid': os.getpid(), 'started_monotonic': time.monotonic()}
    if host is not None:
        ready.update(cuda_ready_unix=time.time(), cuda_ready_monotonic=time.monotonic())
    messages.put(('ready', gpu, ready))

    def completed(block=False):
        nonlocal pending
        if not pending:
            return
        done, pending = wait(pending, timeout=None if block else 0, return_when=FIRST_COMPLETED)
        for future in done:
            messages.put(('case', gpu, future.result()))

    with ThreadPoolExecutor(max_workers=prefetch) as readers, ThreadPoolExecutor(max_workers=args.metric_workers) as exporters:
        if first_case is not None:
            loading.append(readers.submit(read_case, data, first_case, not archived))
        while not stop.is_set():
            completed()
            while len(pending) >= max_pending:
                completed(True)
            while not exhausted and not retire.is_set() and len(loading) < prefetch:
                case = tasks.claim(retire)
                if case is None:
                    exhausted = True
                else:
                    messages.put(('claimed', gpu, case))
                    loading.append(readers.submit(read_case, data, case, not archived))
            if not loading:
                break
            case, props, ct, started, read_s = loading.popleft().result()
            assigned += 1
            # The exporter never retains the pinned input image.
            item = (case, props, None, started, read_s)
            info = {'physical_gpu': gpu, 'view_count': len(views), 'dispatch_monotonic': time.monotonic()}
            if archived:
                pending.add(exporters.submit(export_case, args, details, item, info))
                continue
            while True:
                failure = None
                try:
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    if native:
                        logits = predictor.predict_sliding_window_return_logits(ct)
                        from nnunetv2.inference.sliding_window_prediction import compute_steps_for_sliding_window
                        grid = tuple(max(p, s) for p, s in zip(PATCH, ct.shape[1:]))
                        nwin = 1
                        for steps in compute_steps_for_sliding_window(grid, PATCH, .5): nwin *= len(steps)
                        forwarded = nwin * len(views)
                        batch_groups = {'1': forwarded}
                    else:
                        with sdpa_scope(args.sdpa_backend):
                            logits, nwin, forwarded, batch_groups = predict_case(net, ct, batch, views, g, dtype, device, args.tail_buckets)
                    end.record()
                except RuntimeError as error:
                    if native or not oom_error(error) or args.strict_batch or batch == 1:
                        raise
                    failure = str(error)
                if failure is None:
                    break
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                lower = next_lower(batch)
                fallbacks.append({'case': case, 'attempted_batch': batch, 'retry_batch': lower, 'error': failure})
                batch = lower
            bundle = copy_for_export(logits, props, details, device, transfer, args.native_restore)
            del logits
            info.update(real_spatial_windows=nwin, network_input_patches_including_tail=forwarded,
                        window_groups_by_selected_batch=batch_groups,
                        batch_size=1 if native else batch, enqueue_done_monotonic=time.monotonic())
            pending.add(exporters.submit(export_case, args, details, item, info, bundle, (anchor, anchor_t, start, end)))
            del ct, bundle
        while pending:
            completed(True)
    torch.cuda.synchronize(device)
    messages.put(('finished', gpu, {'cases': assigned, 'budget': budget, 'batch_size_final': batch,
                                     'retired_after_draining_claims': retire.is_set(),
                                     'batch_retries': fallbacks, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                                     'peak_reserved_bytes': torch.cuda.max_memory_reserved(device), 'finished_monotonic': time.monotonic()}))


def sweep_worker(gpu, uuid, args, data, cases, messages):
    device, budget = physical_worker(gpu, uuid, args.threads)
    import torch
    from pilot_runner import load_s17
    details = plans()
    views = mirror_views(details[-1], args.sweep_mode)
    dtype = torch.bfloat16 if args.precision == 'bf16' else torch.float16
    net = compiled_model(load_s17(device).eval(), args)
    g = gaussian(device)
    messages.put(('ready', gpu, {'budget': budget, 'uuid': uuid, 'pid': os.getpid(), 'started_monotonic': time.monotonic()}))
    with torch.inference_mode(), sdpa_scope(args.sdpa_backend):
        for size in BATCHES:
            stats = {'physical_gpu': gpu, 'batch_size': size, 'view_count': len(views),
                     'calibration_cases': cases, 'budget': budget, 'status': 'running'}
            volume = canvas = counts = None
            try:
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                times, warmups = [], []
                for case in cases:
                    _, _, image, _, _ = read_case(data, case)
                    volume, coords, _ = pad_and_steps(image, device)
                    canvas = torch.zeros((3, *volume.shape[1:]), dtype=torch.float16, device=device)
                    counts = torch.zeros_like(canvas[0])
                    width = max(1, size // len(views))
                    for rep in range(2 + args.repetitions):
                        selected = [coords[(i + rep * width) % len(coords)] for i in range(width)]
                        torch.cuda.synchronize(device)
                        start = time.monotonic()
                        n = accumulate_group(net, volume, selected, views, size, g, canvas, counts, dtype)
                        torch.cuda.synchronize(device)
                        seconds = time.monotonic() - start
                        (warmups if rep < 2 else times).append(seconds)
                    del volume, canvas, counts
                    volume = canvas = counts = None
                stats.update(status='measured', warmup_seconds=warmups, steady_batch_seconds=times,
                             represented_spatial_windows=len(times) * width, input_patches=len(times) * n,
                             spatial_windows_per_second=len(times) * width / sum(times),
                             input_patches_per_second=len(times) * n / sum(times))
            except RuntimeError as error:
                stats.update(status='oom' if oom_error(error) else 'error', error=f'{type(error).__name__}: {error}')
            finally:
                stats.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                             peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
                del volume, canvas, counts
                torch.cuda.empty_cache()
            messages.put(('sweep', gpu, stats))
    messages.put(('finished', gpu, {'budget': budget, 'finished_monotonic': time.monotonic()}))


def worker_entry(gpu, uuid, opts, data, cases, tasks, events, stopped, retire, optional, generation, gate=None):
    args = argparse.Namespace(**opts)
    messages = WorkerMessages(events, generation)
    try:
        if args.mode == 'sweep':
            sweep_worker(gpu, uuid, args, Path(data), cases, messages)
        else:
            first = None
            host = None
            if gate is not None:
                if tasks.remaining() and not stopped.is_set() and gate.decision.value >= 0:
                    try:
                        host, evidence = preload_host(uuid, args.threads)
                    except Exception as error:
                        messages.put(('standby_unavailable', gpu, {'error': str(error), 'traceback': traceback.format_exc()}))
                        messages.put(('finished', gpu, {'cases': 0, 'reason': 'Host-only standby unavailable',
                                      'finished_monotonic': time.monotonic()}))
                        return
                    evidence.update(host_ready_unix=time.time(), host_ready_monotonic=time.monotonic(), pid=os.getpid())
                    messages.put(('host_ready', gpu, evidence))
                if host is None or not gate.wait(stopped):
                    messages.put(('finished', gpu, {'cases': 0, 'reason': 'Host standby closed without GPU permit',
                                  'finished_monotonic': time.monotonic()}))
                    return
                messages.put(('permit_received', gpu, {'permit_received_unix': time.time(), 'permit_received_monotonic': time.monotonic()}))
            if optional:
                first = tasks.claim(retire)
                if first is None:
                    reason = 'retired before first claim' if retire.is_set() else 'all cases already claimed'
                    messages.put(('finished', gpu, {'cases': 0, 'reason': reason, 'finished_monotonic': time.monotonic()}))
                    return
                messages.put(('claimed', gpu, first))
            evaluate_worker(gpu, uuid, args, Path(data), tasks, messages, stopped, retire, first, host)
    except Exception as error:
        stopped.set()
        messages.put(('error', gpu, {'error': str(error), 'traceback': traceback.format_exc()}))
        raise


def choose_batches(raw, devices):
    if ':' not in raw:
        values = {str(gpu): int(raw) for gpu in devices}
    else:
        pairs = [part.split(':') for part in raw.split(',')]
        values = {str(int(key)): int(value) for key, value in pairs}
    if set(values) != {str(g) for g in devices} or any(b < 1 for b in values.values()):
        raise ValueError('Provide one positive batch size or one GPU:batch entry per selected physical device')
    return values


def storage_path(path):
    path = Path(path).expanduser().resolve()
    if not path.is_relative_to(WORK):
        raise ValueError(f'Evaluation outputs must be under {WORK}: {path}')
    return path


def fingerprint(args, data, cases, devices):
    from importlib.metadata import version
    import pilot_runner
    def stamp(f):
        st = f.stat()
        return [str(f.resolve()), st.st_size, st.st_mtime_ns]
    return {'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'runner_sha256': hashlib.sha256(Path(pilot_runner.__file__).read_bytes()).hexdigest(),
            'checkpoint': stamp(CKPT), 'plans': stamp(MODEL / 'plans.json'), 'dataset': stamp(MODEL / 'dataset.json'),
            'split': stamp(DATA / 'splits_final.json'), 'data_dir': str(data), 'cases': cases, 'gpus': devices,
            'calibration_geometry': getattr(args, 'calibration_geometry', None),
            'mode': args.mode, 'exact_source': args.exact_source, 'batches': args.batch_size_by_device,
            'precision': args.precision, 'native_restore': args.native_restore, 'compile_mode': args.compile_mode, 'sdpa_backend': args.sdpa_backend, 'sweep_mode': args.sweep_mode,
            'adaptive_secondary': args.adaptive_secondary, 'host_standby': args.host_standby,
            'secondary_admission': {'idle_seconds': args.join_idle_seconds,
                 'low_util_pct': args.join_util_pct, 'minimum_free_gib': args.join_free_gib, 'minimum_observations': 3,
                 'repeat_after_process_exit': True, 'secondary_max_unfinished_cases': 1},
            'repetitions': args.repetitions, 'prefetch': args.prefetch, 'metric_workers': args.metric_workers,
            'threads': args.threads, 'strict_batch': args.strict_batch, 'tail_buckets': args.tail_buckets,
            'torch': version('torch'), 'nnunetv2': version('nnunetv2')}


def workload_order(cases, data):
    import blosc2
    # Largest preprocessed volumes start first. Workers fetch additional whole cases
    # dynamically, so the smaller reserved GPU can use its own safe batch size.
    def cost(c):
        arr = blosc2.open(str(data / (c + '.b2nd')), mode='r')
        n = 1
        for s, p in zip(arr.shape[1:], PATCH):
            n *= max(1, (s - p + p // 2 - 1) // (p // 2) + 1)
        return n
    return sorted(cases, key=cost, reverse=True)


def paired_comparison(metrics, cases, benchmark_dir):
    from pilot_runner import aggregate_case_metrics
    official = read_json(MODEL / 'fold_0/validation/dice.json')['regions']['mean_foreground_dice']
    result = {'official_historical_seconds': 2892, 'official_historical_mean_fg_dice': official,
              'mean_fg_delta_percentage_points': 100 * (metrics['mean_fg_dice'] - official) if len(cases) == 98 else None}
    file = benchmark_dir / 'official_s17.json'
    if not file.is_file():
        return result
    scored = read_json(file)
    if scored.get('status') != 'complete' or not set(cases) <= set(scored.get('cases', {})):
        return result
    baseline = aggregate_case_metrics({c: scored['cases'][c] for c in cases})
    def difference(a, b):
        return (a - b) * 100 if a is not None and b is not None else None
    delta = {key: difference(metrics[key], baseline[key]) for key in ('mean_fg_dice', 'mean_nsd', 'boundary_recall')}
    delta['regions'] = {region: {key: difference(metrics['regions'][region][key], official_values[key])
                                 for key in ('dice','nsd')} for region, official_values in baseline['regions'].items()}
    for group in ('small_tumor','cyst_positive'):
        delta[group] = {key: difference(metrics[group][key], baseline[group][key])
                        for key in ('mean_fg_dice','tumor_dice','cyst_dice','mean_nsd')}
    result.update(paired_reference_file=str(file), paired_n=len(cases), paired_official=baseline,
                  paired_delta_percentage_points=delta,
                  zero_overlap_component_delta=metrics['zero_overlap_tumor_components'] - baseline['zero_overlap_tumor_components'])
    return result


def restore_comparison(rows, aggregate):
    import numpy as np
    pairs = {c: r['paired_native_restoration'] for c, r in rows.items()}
    table = sum(np.asarray(p['voxel_confusion_reference_rows_gpu_columns'], dtype=np.int64) for p in pairs.values())
    result = confusion_summary(table)
    result.update(cases=len(pairs), identical_cases=sum(p['differing_voxels'] == 0 for p in pairs.values()),
                  all_observed_labels_identical=all(p['differing_voxels'] == 0 for p in pairs.values()),
                  isotropic_native_cases=sum(p['isotropic_native_spacing'] for p in pairs.values()),
                  anisotropic_native_cases=sum(not p['isotropic_native_spacing'] for p in pairs.values()),
                  official_native_metrics=aggregate({c: p['official_metrics'] for c, p in pairs.items()}),
                  gpu_native_metrics=aggregate({c: r['metrics'] for c, r in rows.items()}))
    return result


def summarize_worker(worker):
    lives = worker['lifecycles']
    worker['cases'] = sum(len(life['completed_case_ids']) for life in lives)
    worker['batch_retries'] = [retry for life in lives for retry in life.get('batch_retries', [])]
    worker['retired_after_draining_claims'] = any(life.get('retired_after_draining_claims') for life in lives)
    for key in ('peak_allocated_bytes', 'peak_reserved_bytes', 'finished_monotonic'):
        vals = [life[key] for life in lives if key in life]
        if vals:
            worker[key] = max(vals)
    if starts := [life['started_monotonic'] for life in lives if 'started_monotonic' in life]:
        worker['started_monotonic'] = min(starts)
    for key in ('uuid', 'pid', 'budget', 'batch_size_final'):
        vals = [life[key] for life in lives if key in life]
        if vals:
            worker[key] = vals[-1]


def run_workers(args, data, cases, physical, devices, report, session, out):
    from pilot_runner import atomic_json
    ctx = mp.get_context('spawn')
    events = ctx.Queue()
    stopped = ctx.Event()
    expected = set(session['requested_cases'])
    order = workload_order(session['requested_cases'], data) if args.mode != 'sweep' else []
    jobs = CaseQueue(ctx, order)
    admission = session['adaptive_secondary']
    admission.update(admission_count=0, retirement_count=0, host_standby_requested=args.host_standby,
                     lifecycle_records='workers.0.lifecycles')
    active = {}
    owners = {}
    guard = {}
    next_poll = 0.0

    def launch(gpu, optional=False, host_standby=False):
        worker = session['workers'].setdefault(str(gpu), {'lifecycles': []})
        generation = 1 + len(worker['lifecycles'])
        retire = ctx.Event()
        gate = StandbyPermit(ctx) if host_standby else None
        proc = ctx.Process(target=worker_entry, name=f'kits-val-gpu{gpu}-session{generation}',
                  args=(gpu, devices[str(gpu)], vars(args), str(data), cases, jobs, events, stopped, retire, optional, generation, gate))
        life = {'generation': generation, 'status': 'host_preparing' if host_standby else 'starting',
                'host_standby': host_standby, 'launched_unix': time.time(), 'launched_monotonic': time.monotonic(),
                'claimed_case_ids': [], 'completed_case_ids': [], 'claim_prefetch_limit': 1 if optional else args.prefetch}
        proc.start()
        life['pid'] = proc.pid
        worker['lifecycles'].append(life)
        active[gpu] = {'proc': proc, 'retire': retire, 'life': life, 'terminal': False, 'gate': gate}
        summarize_worker(worker)
        return life

    def fail(gpu, life, reason):
        life['error'] = reason
        session['errors'].setdefault(str(gpu), reason)
        stopped.set()

    def reap(idle_queue=False):
        nonlocal guard, next_poll
        changed = False
        for gpu, slot in list(active.items()):
            proc, life = slot['proc'], slot['life']
            code = proc.exitcode
            if code is None:
                continue
            if not slot['terminal']:
                # The process may have exited with its final event still in the pipe.
                if not idle_queue:
                    continue
                now = time.monotonic()
                if now - slot.setdefault('exit_first_seen', now) < 1:
                    continue
            proc.join()
            if not slot['terminal'] or code:
                fail(gpu, life, life.get('error', f'Worker exit code {code}, final event received={slot["terminal"]}'))
            life.update(exitcode=code, process_exit_observed_unix=time.time())
            life['status'] = 'failed' if 'error' in life else ('retired' if slot['retire'].is_set() else 'finished')
            if slot['gate'] and slot['gate'].decision.value != 1 and 'error' not in life:
                life['status'] = 'host_only'
            summarize_worker(session['workers'][str(gpu)])
            proc.close()
            del active[gpu]
            if args.adaptive_secondary and gpu == 0:
                # Start the next quiet interval only after OS process teardown.
                guard = {}
                next_poll = 0.0
            changed = True
        if changed:
            atomic_json(out, report)

    def monitor():
        nonlocal next_poll
        now = time.monotonic()
        slot = active.get(0)
        if not args.adaptive_secondary:
            return
        unclaimed = jobs.remaining()
        if args.host_standby and not slot and unclaimed and not admission['unavailable_reason'] and not stopped.is_set():
            launch(0, optional=True, host_standby=True)
            slot = active[0]
        waiting = slot is not None and slot['gate'] is not None and slot['gate'].decision.value != 1
        if waiting and (not unclaimed or stopped.is_set() or admission['unavailable_reason']):
            if slot['gate'].decision.value == 0:
                slot['life'].update(standby_cancel_unix=time.time(), standby_cancel_reason=admission['unavailable_reason']
                                    or ('global shutdown' if stopped.is_set() else 'all cases claimed'))
                slot['gate'].resolve(False)
            return
        if (admission['unavailable_reason'] or stopped.is_set() or now < next_poll
                or (slot and (slot['retire'].is_set() or slot['terminal']))
                or (not slot and not unclaimed)):
            return
        using_gpu = bool(slot and not waiting)
        observations = admission['observations']
        generation = slot['life']['generation'] if slot else admission['admission_count'] + 1
        sample = secondary_sample(0, devices['0'], slot['proc'].pid if using_gpu else None)
        sample.update(generation=generation, stage='active' if using_gpu else 'waiting', observed_monotonic=now,
                      unclaimed_cases_before_probe=unclaimed)
        observations.append(sample)
        if waiting:
            sample['host_standby_pid'] = slot['proc'].pid
            prepermit = [pid for pid in sample.get('compute_pids', []) if worker_process(pid, slot['proc'].pid)]
            sample['prepermit_worker_compute_pids'] = prepermit
            if prepermit:
                admission['unavailable_reason'] = f'Host standby PID registered CUDA activity before permit: {prepermit}'
                slot['life']['prepermit_violation'] = admission['unavailable_reason']
                slot['gate'].resolve(False)
                atomic_json(out, report)
                return
        action = secondary_action(guard, sample, now, args, using_gpu)
        next_poll = time.monotonic() + 4
        unclaimed_at_decision = jobs.remaining()
        host_ready = not waiting or 'host_ready_unix' in slot['life']
        if action == 'join' and host_ready and unclaimed_at_decision and not stopped.is_set():
            life = slot['life'] if waiting else launch(0, optional=True)
            last = len(observations)
            life.update(admitted_unix=time.time(), admission_resident_pids=guard['admission_resident_pids'],
                        admission_observation_indices=list(range(last - guard['consecutive_idle_samples'], last)),
                        unclaimed_cases_at_launch=unclaimed_at_decision,
                        completed_cases_at_admission=len(report['cases']))
            if waiting:
                life.update(permit_unix=time.time(), permit_monotonic=time.monotonic(), status='permitted')
                slot['gate'].resolve(True)
            admission.setdefault('joined_unix', life['admitted_unix'])
            admission.setdefault('completed_cases_at_admission', len(report['cases']))
            admission.update(joined=True, admission_count=admission['admission_count'] + 1, last_joined_unix=life['admitted_unix'],
                             admission_resident_pids=guard['admission_resident_pids'])
            print(f'[adaptive] GPU 0 session {generation} joined the case queue', flush=True)
        elif action == 'retire':
            jobs.request_retirement(slot['retire'])
            when = time.time()
            reason = guard['retire_reason']
            slot['life'].update(status='draining', retire_requested_unix=when, retire_reason=reason,
                                retire_observation_index=len(observations)-1,
                                primary_completed_at_retirement=len(session['workers']['1']['lifecycles'][0]['completed_case_ids']))
            admission.update(retirement_requested=True, retire_requested_unix=when, retire_reason=reason,
                             retirement_count=admission['retirement_count'] + 1)
            print(f'[adaptive] GPU 0 session {generation} draining after external activity', flush=True)
        atomic_json(out, report)

    try:
        for gpu in physical:
            launch(gpu)
        while active:
            reap()
            if not active:
                break
            monitor()
            try:
                kind, gpu, generation, payload = events.get(timeout=.5)
            except queue.Empty:
                reap(idle_queue=True)
                continue
            slot = active.get(gpu)
            if not slot or generation != slot['life']['generation'] or slot['terminal']:
                raise RuntimeError(f'Unexpected worker event {kind} from GPU {gpu} session {generation}')
            life, worker = slot['life'], session['workers'][str(gpu)]
            if kind == 'claimed':
                if payload not in expected or payload in owners or (slot['gate'] and slot['gate'].decision.value != 1):
                    raise RuntimeError(f'Duplicate or unexpected assignment {payload}')
                owners[payload] = (gpu, generation)
                life['claimed_case_ids'].append(payload)
                continue
            if kind == 'case':
                case = payload['case']
                if owners.get(case) != (gpu, generation) or case in report['cases']:
                    raise RuntimeError(f'Unexpected, duplicate or mismatched completion of {case}')
                payload['timing']['worker_generation'] = generation
                life['completed_case_ids'].append(case)
                report['cases'][case] = payload
                print(f"[{args.mode}] {len(report['cases'])}/{len(cases)} {case} GPU {gpu}", flush=True)
            elif kind == 'sweep':
                report['sweep_rows'].setdefault(str(gpu), {})[str(payload['batch_size'])] = payload
                print(f"[sweep] GPU {gpu} B{payload['batch_size']} {payload['status']} {payload.get('input_patches_per_second')}", flush=True)
            elif kind == 'host_ready':
                life.update(payload, status='host_ready')
            elif kind == 'permit_received':
                life.update(payload)
            elif kind == 'standby_unavailable':
                life['host_error'] = payload
                admission['unavailable_reason'] = payload['error']
                slot['gate'].resolve(False)
            elif kind == 'ready':
                if slot['gate'] and (slot['gate'].decision.value != 1 or 'permit_received_unix' not in life):
                    raise RuntimeError('Standby worker reported CUDA readiness without permit')
                life.update(payload, ready_unix=time.time(), status='draining' if slot['retire'].is_set() else 'active')
                if slot['gate']:
                    life.update(host_preparation_seconds=life['host_ready_monotonic'] - life['launched_monotonic'],
                                host_ready_to_permit_seconds=life['permit_monotonic'] - life['host_ready_monotonic'],
                                permit_to_cuda_ready_seconds=life['cuda_ready_monotonic'] - life['permit_monotonic'])
            elif kind == 'finished':
                slot['terminal'] = True
                life.update(payload, final_message_unix=time.time(), status='awaiting_process_exit')
                if args.mode != 'sweep' and (set(life['claimed_case_ids']) != set(life['completed_case_ids'])
                        or payload['cases'] != len(life['completed_case_ids'])):
                    fail(gpu, life, 'Worker claim, completion and reported case counts differ')
            elif kind == 'error':
                slot['terminal'] = True
                fail(gpu, life, payload)
            else:
                raise RuntimeError(f'Unrecognized worker event {kind}')
            summarize_worker(worker)
            atomic_json(out, report)
    finally:
        stopped.set()
        for slot in active.values():
            if slot['gate']:
                slot['gate'].resolve(False)
        # If the coordinator failed, allow child Queue feeder threads to flush.
        while any(slot['proc'].is_alive() for slot in active.values()):
            try:
                events.get(timeout=.25)
            except queue.Empty:
                pass
        for slot in active.values():
            slot['proc'].join()
            slot['proc'].close()
        events.close()
        events.join_thread()


def execute(args, invocation_started):
    from pilot_runner import BENCH, atomic_json, aggregate_case_metrics
    if args.host_standby:
        args.adaptive_secondary = True
    physical = [int(v) for v in args.devices.split(',')]
    if not physical or len(physical) != len(set(physical)):
        raise ValueError('Specify distinct physical GPU indices')
    possible = list(physical)
    secondary_unavailable = None
    if args.adaptive_secondary:
        if set(physical) not in ({1}, {0,1}) or args.mode not in ('fast_1view','batched_8view'):
            raise ValueError('--adaptive-secondary requires GPU 1 as primary and an accelerated full-volume mode')
        physical, possible = [1], [1, 0]
    args.batch_size_by_device = choose_batches(args.batch_size, possible)
    devices = cuda_inventory(physical)
    if args.adaptive_secondary:
        try:
            devices.update(cuda_inventory([0]))
        except (ValueError, OSError, subprocess.SubprocessError) as err:
            secondary_unavailable = str(err)
    data, cases = check_data(args)
    out = storage_path(args.output or BENCH / (args.mode + '.json'))
    if args.save_predictions:
        args.save_predictions = str(storage_path(args.save_predictions))
    out.parent.mkdir(parents=True, exist_ok=True)
    config = fingerprint(args, data, cases, devices)
    tag = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    previous = read_json(out) if args.resume and out.exists() else None
    if previous is not None and previous.get('configuration_sha256') != tag:
        raise ValueError(f'Existing output has different configuration; choose a new --output for this run: {out}')
    if previous is not None and previous.get('status') == 'complete':
        print(f'Matching complete result: {out}', flush=True)
        return 0
    report = previous or {'configuration_sha256': tag, 'configuration': config, 'cases': {}, 'runs': [], 'sweep_rows': {}}
    pending_cases = [case for case in cases if case not in report['cases']]
    if args.mode == 'sweep':
        pending_cases = cases
        report['sweep_rows'] = {}
    report['status'] = 'running'
    session = {'started_unix': time.time(), 'workers': {}, 'errors': {}, 'requested_cases': pending_cases}
    admission = {'requested': args.adaptive_secondary, 'joined': False, 'retirement_requested': False,
                 'unavailable_reason': secondary_unavailable, 'observations': []}
    session['adaptive_secondary'] = admission
    report['runs'].append(session)
    atomic_json(out, report)
    start = time.monotonic()
    run_workers(args, data, cases, physical, devices, report, session, out)
    session['wall_seconds'] = time.monotonic() - start
    session['finished_unix'] = time.time()
    session['physical_gpu_case_counts'] = {str(i): sum(r['timing']['physical_gpu'] == i and r['case'] in pending_cases
                                                     for r in report['cases'].values()) for i in possible}
    session['actual_active_shards'] = [int(i) for i, n in session['physical_gpu_case_counts'].items() if n]
    if args.adaptive_secondary and not admission['joined'] and not admission['unavailable_reason']:
        admission['unavailable_reason'] = 'GPU 0 did not meet sustained idle/free-memory criteria while cases remained unclaimed'
    if args.mode == 'sweep':
        complete = all(set(report['sweep_rows'].get(str(g), {})) == {str(b) for b in BATCHES} for g in physical)
        success = complete and all(any(r['status'] == 'measured' for r in report['sweep_rows'][str(g)].values()) for g in physical)
        report['scope'] = 'Small calibration-job window/view throughput; native-volume accuracy is scored in the full modes.'
    else:
        complete = set(report['cases']) == set(cases)
        success = complete
        if complete:
            metric_start = time.monotonic()
            report['metrics'] = aggregate_case_metrics({k: r['metrics'] for k, r in report['cases'].items()})
            if args.native_restore == 'paired':
                report['paired_native_restoration'] = restore_comparison(report['cases'], aggregate_case_metrics)
            session['summary_seconds'] = time.monotonic() - metric_start
            session['wall_seconds'] = time.monotonic() - start
            session['finished_unix'] = time.time()
            report['mode_wall_seconds'] = session['wall_seconds'] if len(pending_cases) == len(cases) else None
            timings = [r['timing'] for r in report['cases'].values()]
            gpu_timings = [t for t in timings if 'inference_gpu_seconds' in t]
            report['timing'] = {'scope': 'workers launch through native export, per-case metrics, final metric aggregation',
                'all_98_joint_wall_seconds': report['mode_wall_seconds'] if len(cases) == 98 else None,
                'joint_inference_span_seconds': max(t['inference_end_monotonic'] for t in gpu_timings) - min(t['inference_start_monotonic'] for t in gpu_timings) if gpu_timings and len(pending_cases) == len(cases) else None,
                'gpu_seconds_summed': sum(t['inference_gpu_seconds'] for t in gpu_timings) if gpu_timings else None,
                'inference_gpu_seconds_by_physical_gpu': {str(i): sum(t['inference_gpu_seconds'] for t in gpu_timings if t['physical_gpu'] == i) for i in possible},
                'measured_spatial_windows': sum(t['real_spatial_windows'] for t in gpu_timings) if gpu_timings else None,
                'network_input_patches_including_tail': sum(t['network_input_patches_including_tail'] for t in gpu_timings) if gpu_timings else None,
                'read_seconds_summed': sum(t['read_seconds'] for t in timings), 'metric_seconds_summed': sum(t['metric_seconds'] for t in timings)}
            if len(cases) == 98 and gpu_timings and report['timing']['measured_spatial_windows'] != 9949:
                session['errors']['geometry'] = f"Expected 9949 original windows, got {report['timing']['measured_spatial_windows']}"
            report['comparison'] = paired_comparison(report['metrics'], cases, BENCH)
            report['comparison']['speedup_vs_2892s'] = 2892 / report['mode_wall_seconds'] if len(cases) == 98 and report['mode_wall_seconds'] and gpu_timings else None
            if args.mode == 'batched_8view' and len(cases) == 98:
                report['comparison']['mean_fg_parity_under_0_02_pp'] = abs(report['comparison']['mean_fg_delta_percentage_points']) < .02
    session['invocation_wall_seconds'] = time.monotonic() - invocation_started
    report['status'] = 'complete' if success and not session['errors'] else 'incomplete'
    atomic_json(out, report)
    print(f"{report['status']}: {out} ({session['wall_seconds']:.1f}s)", flush=True)
    return 0 if report['status'] == 'complete' else 1


def main():
    invocation_started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('fast_1view','batched_8view','exact_official','sweep'), required=True)
    parser.add_argument('--devices','--gpus', default='1', help='Physical GPU indices, e.g. 1 or 0,1')
    parser.add_argument('--adaptive-secondary', action='store_true', help='Use GPU 1 continuously and re-admit GPU 0 after each fresh sustained idle interval')
    parser.add_argument('--host-standby', action='store_true', help='Prepare frozen CPU tensors in the next GPU 0 process while it awaits admission; implies --adaptive-secondary')
    parser.add_argument('--join-idle-seconds', type=float, default=15, help='Minimum observed quiet duration on GPU 0; at least three samples are always required')
    parser.add_argument('--join-util-pct', type=int, default=5, help='Admission limit for observed GPU/individual external SM utilization')
    parser.add_argument('--join-free-gib', type=float, default=48, help='Minimum free VRAM on GPU 0 before starting its capped worker')
    parser.add_argument('--batch-size', default='16', help='Window/view pairs per forward, e.g. 24 or 0:16,1:32')
    parser.add_argument('--tail-buckets', action='store_true', help='Use the smallest fitting measured batch size 8/16/24/32/48 for the final group of each case')
    parser.add_argument('--strict-batch', action='store_true', help='Report OOM without reducing the requested batch')
    parser.add_argument('--precision', choices=('bf16','fp16'), default='bf16')
    parser.add_argument('--compile-mode', choices=('default','reduce-overhead','max-autotune-no-cudagraphs','none'), default='default')
    parser.add_argument('--sdpa-backend', choices=('auto','flash','cudnn','efficient'), default='auto')
    parser.add_argument('--sweep-mode', choices=('fast_1view','batched_8view'), default='fast_1view')
    parser.add_argument('--repetitions', type=int, default=3)
    parser.add_argument('--native-restore', choices=('official','gpu','paired'), default='official', help='Native-grid restoration; paired compares both label maps from the same logits')
    parser.add_argument('--exact-source', choices=('archive','predictor'), default='archive')
    parser.add_argument('--prefetch', type=int, default=2, help='Maximum staged reads per GPU worker')
    parser.add_argument('--metric-workers', type=int, default=2)
    parser.add_argument('--threads', type=int, default=2, help='CPU torch threads during native-space restoration')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--calibration-cases', action='store_true', help='Select four actual patients spanning the original native spacing regimes')
    parser.add_argument('--cases', help='Comma-separated original validation case IDs')
    parser.add_argument('--output', help='Result JSON beneath /data2/primus-baseline/loop-v2')
    parser.add_argument('--save-predictions', help='Optional native NIfTI output directory beneath /data2/primus-baseline/loop-v2')
    parser.add_argument('--data-dir', help='Override the read-only preprocessed case directory')
    parser.add_argument('--resume', action='store_true', help='Complete missing cases from a matching interrupted run')
    args = parser.parse_args()
    if min(args.prefetch, args.metric_workers, args.threads, args.repetitions) < 1 or args.limit is not None and args.limit < 1:
        parser.error('Thread, prefetch, repetition and case counts must be positive')
    if args.join_idle_seconds < 0 or not 0 <= args.join_util_pct <= 100 or args.join_free_gib <= 0:
        parser.error('GPU admission needs nonnegative duration, utilization in [0,100], and positive free VRAM')
    if args.calibration_cases and (args.cases or args.limit or args.mode not in ('fast_1view','batched_8view')):
        parser.error('--calibration-cases chooses its own patients for the accelerated prediction modes')
    if args.native_restore != 'official' and args.mode in ('sweep', 'exact_official'):
        parser.error('--native-restore gpu/paired applies to accelerated full-volume prediction modes')
    prepare_env()
    return execute(args, invocation_started)


if __name__ == '__main__':
    raise SystemExit(main())
