"""Blackwell kernel and isolated KiTS23 throughput benchmarks for frozen baseline-s17."""

import argparse
import contextlib
import copy
import datetime
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import threading
import time
import traceback
import uuid

sys.dont_write_bytecode = True
from pilot_runner import BENCH, atomic_json, gpu_budget, load_s17, setup_env

setup_env()
if os.environ.get("BLACKWELL_SHAPE_RETRY") == "no_persistent":
    retry_cache = Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]) / "nonpersistent_reductions"
    retry_cache.mkdir(parents=True, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(retry_cache)
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


ROOT = Path(BENCH) / "blackwell"
MODES = ("default", "reduce-overhead", "max-autotune-no-cudagraphs")
BACKENDS = ("CUDNN_ATTENTION", "FLASH_ATTENTION", "EFFICIENT_ATTENTION")
BATCHES = (2, 4, 6, 8, 10, 12, 16, 20)
GIB = 1024 ** 3
SEED = 17083


def _stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def _save(path, obj):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError(f"Result outside dedicated benchmark directory: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, obj)


def _start(phase):
    runid = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
    directory = ROOT / phase / runid
    directory.mkdir(parents=True, exist_ok=False)
    return directory, {"schema": 1, "phase": phase, "run_id": runid, "started_at": _stamp(),
                       "status": "running", "rows": [], "torch": str(torch.__version__),
                       "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                       "program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       "command": sys.argv, "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}


def _publish(directory, result, done=False):
    if done:
        result["finished_at"] = _stamp()
        result["status"] = "complete" if result.get("accepted") else "partial"
    _save(directory / "result.json", result)
    _save(directory.parent / "latest.json", result)


def _latest(phase):
    file = ROOT / phase / "latest.json"
    return json.loads(file.read_text()) if file.is_file() else {}


def _configure(device, fraction):
    if not 0.85 <= fraction <= 0.92:
        raise ValueError("The allowed free-memory cap fraction is 0.85 through 0.92")
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("This benchmark requires an A6000s CUDA device")
    torch.cuda.set_device(torch.cuda.current_device() if device.index is None else device)
    device = torch.device("cuda", torch.cuda.current_device())
    prop = torch.cuda.get_device_properties(device)
    if prop.major != 12 or "RTX PRO 6000" not in prop.name.upper():
        raise RuntimeError(f"Expected A6000s RTX PRO 6000 Blackwell, found {prop.name}")
    budget = gpu_budget(device, fraction=fraction, enforce=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    return device, {"device": str(device), "gpu": prop.name, "uuid": str(getattr(prop, "uuid", "")),
                    "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "vram_cap": budget,
                    "precision": "BF16", "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                    "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32), "cudnn_benchmark": True}


def sdpa_context(backend):
    if backend is None or backend == "auto":
        return contextlib.nullcontext()
    if backend not in BACKENDS:
        raise ValueError(f"Unknown fused SDPA backend {backend}")
    return sdpa_kernel(getattr(SDPBackend, backend))


def new_optimizer(model):
    """Disposable zero-LR fused AdamW, with the published baseline hyperparameters."""
    return torch.optim.AdamW(model.parameters(), lr=0.0, betas=(0.9, 0.98),
                             weight_decay=0.05, fused=True)


def _sync(device):
    torch.cuda.synchronize(device)


def _event():
    out = torch.cuda.Event(enable_timing=True)
    out.record()
    return out


def _error(exc):
    return {"type": type(exc).__name__, "message": str(exc),
            "traceback": traceback.format_exc(limit=7)}


def _oom(exc):
    return isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()


def _clean():
    gc.collect()
    torch.cuda.empty_cache()


def _relative(a, reference):
    diff = torch.linalg.vector_norm(a.detach().float() - reference, dtype=torch.float64)
    den = torch.linalg.vector_norm(reference, dtype=torch.float64).clamp_min(1e-30)
    number = float(diff / den)
    return number if math.isfinite(number) else None


def _inputs(batch, n, m, device):
    g = torch.Generator(device=device).manual_seed(SEED + n)
    def rand(length):
        y = torch.randn(batch, length, 12, 72, device=device, dtype=torch.bfloat16, generator=g)
        return y.transpose(1, 2)
    q, k, v = [rand(length).requires_grad_() for length in (n, m, m)]
    # All methods see identical, already BF16-rounded inputs and upstream derivatives.
    upstream = rand(n) * (1.0 / math.sqrt(batch * n * 12 * 72))
    volume = None
    gamma = None
    if n != m:
        selected = torch.stack([torch.randperm(7000, generator=g, device=device)[:1024] for _ in range(batch)])
        count = torch.zeros(batch, 1000, device=device, dtype=torch.long).scatter_add(
            1, selected // 7, torch.ones_like(selected))
        volume = torch.cat((8 - count, torch.ones_like(selected)), dim=1).float().log()[:, None, None]
        gamma = torch.linspace(0.5, 1.5, 12, device=device).requires_grad_()
    return q, k, v, gamma, volume, upstream


def _sdpa(q, k, v, gamma, volume, layout):
    if layout == "dense":
        return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
    bias = gamma[None, :, None, None] * volume
    if layout == "sparse_bias":
        return F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype), dropout_p=0.0)
    scale = q.shape[-1] ** -0.5
    q80 = F.pad(torch.cat((q, torch.ones_like(q[..., :1])), -1), (0, 7))
    k80 = F.pad(torch.cat((k, (bias.transpose(-1, -2) / scale).to(k.dtype)), -1), (0, 7))
    v80 = F.pad(v, (0, 8))
    return F.scaled_dot_product_attention(q80, k80, v80, scale=scale, dropout_p=0.0)[..., :72]


def _reference(inputs, tile=256):
    """Full all-key FP32 forward and all three gradients, tiled only on the query axis."""
    q, k, v, gamma, volume, upstream = inputs
    q, k, v = (t.detach().float() for t in (q, k, v))
    k.requires_grad_()
    v.requires_grad_()
    gamma = gamma.detach().float().requires_grad_() if gamma is not None else None
    dk, dv = torch.zeros_like(k), torch.zeros_like(v)
    dg = torch.zeros_like(gamma) if gamma is not None else None
    y = torch.empty_like(q)
    dq = torch.empty_like(q)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with sdpa_kernel(SDPBackend.MATH):
            for start in range(0, q.shape[2], tile):
                sl = slice(start, start + tile)
                qc = q[:, :, sl].detach().requires_grad_()
                bias = gamma[None, :, None, None] * volume if gamma is not None else None
                yc = F.scaled_dot_product_attention(qc, k, v, attn_mask=bias, dropout_p=0.0)
                params = (qc, k, v, gamma) if gamma is not None else (qc, k, v)
                grads = torch.autograd.grad(yc, params, upstream[:, :, sl].float())
                y[:, :, sl].copy_(yc.detach())
                dq[:, :, sl].copy_(grads[0])
                dk.add_(grads[1])
                dv.add_(grads[2])
                if dg is not None:
                    dg.add_(grads[3])
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    return [y, dq, dk, dv] + ([dg] if dg is not None else [])


def _sdpa_trial(inputs, reference, layout, backend, device, reps):
    q, k, v, gamma, volume, upstream = inputs
    params = (q, k, v, gamma) if gamma is not None else (q, k, v)
    row = {"layout": layout, "backend": backend, "q_shape": list(q.shape), "k_shape": list(k.shape),
           "v_shape": list(v.shape), "forced_backend": True, "repetitions": reps,
           "forward_relative_l2_max": 0.01, "gradient_relative_l2_max": 0.02}
    with sdpa_context(backend):
        def step():
            y = _sdpa(q, k, v, gamma, volume, layout)
            grads = torch.autograd.grad(y, params, upstream)
            return (y.detach(), *grads)
        numbers = step()
        names = ("output", "dQ", "dK", "dV", "dGamma")
        errors = {name: _relative(a, b) for name, a, b in zip(names, numbers, reference)}
        row["relative_l2_vs_tiled_fp32"] = errors
        row["numerically_qualified"] = all(
            value is not None and value <= (0.01 if name == "output" else 0.02)
            for name, value in errors.items()
        )
        del numbers
        step()
        _sync(device)
        torch.cuda.reset_peak_memory_stats(device)
        fwd, bwd = [], []
        for _ in range(reps):
            s = _event()
            y = _sdpa(q, k, v, gamma, volume, layout)
            f = _event()
            grads = torch.autograd.grad(y, params, upstream)
            b = _event()
            b.synchronize()
            fwd.append(s.elapsed_time(f))
            bwd.append(f.elapsed_time(b))
            del y, grads
        row.update(forward_ms=fwd, backward_ms=bwd, median_forward_ms=statistics.median(fwd),
                   median_step_ms=statistics.median([x + y for x, y in zip(fwd, bwd)]),
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        try:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                step()
                _sync(device)
            row["dispatch_ops"] = {ev.key: ev.count for ev in prof.key_averages()
                                   if "attention" in ev.key and "aten::" in ev.key}
        except Exception as exc:
            row["profiler_error"] = str(exc)
    row["status"] = "measured"
    return row


def run_sdpa(args):
    directory, result = _start("sdpa")
    device, hardware = _configure(args.device, args.cap)
    result.update(hardware=hardware, reference="BF16 inputs, fixed BF16 cotangent, full FP32 math "
                  "forward/backward with TF32 disabled and 256-query tiles")
    _publish(directory, result)
    for n, m, layouts in ((8000, 8000, ("dense",)), (1024, 2024, ("sparse_bias", "sparse_augmented"))):
        inputs = _inputs(args.batch, n, m, device)
        reference = _reference(inputs)
        for layout in layouts:
            for backend in BACKENDS:
                try:
                    row = _sdpa_trial(inputs, reference, layout, backend, device, args.reps)
                except Exception as exc:
                    row = {"layout": layout, "backend": backend, "status": "oom" if _oom(exc) else "unsupported",
                           "error": _error(exc), "numerically_qualified": False}
                result["rows"].append(row)
                print("SDPA", layout, backend, row["status"], row.get("median_step_ms"), flush=True)
                _clean()
                _publish(directory, result)
        del inputs, reference
        _clean()
    selected = {}
    for family, layouts in (("dense", ("dense",)), ("sparse", ("sparse_bias", "sparse_augmented"))):
        valid = [r for r in result["rows"] if r["layout"] in layouts and r.get("numerically_qualified")]
        selected[family] = {}
        for name, metric in (("forward", "median_forward_ms"), ("training", "median_step_ms")):
            if valid:
                best = min(valid, key=lambda r: r[metric])
                selected[family][name] = {key: best[key] for key in ("layout", "backend", metric)}
    result["selected"] = selected
    result["accepted"] = all("training" in selected[k] for k in ("dense", "sparse"))
    _publish(directory, result, True)
    return result


def _weight_hash(model):
    digest = hashlib.sha256()
    for name, p in model.named_parameters():
        digest.update(name.encode())
        arr = p.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
        digest.update(memoryview(arr))
    return digest.hexdigest()


def _region_loss():
    from pilot_runner import TRAINER_DIR
    from nnunetv2.training.loss.compound_losses import DC_and_BCE_loss
    from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    plans = PlansManager(str(TRAINER_DIR / "plans.json")).get_configuration("3d_fullres")
    kw = {"batch_dice": bool(plans.batch_dice), "do_bg": True, "smooth": 1e-5, "ddp": False}
    return DC_and_BCE_loss({}, kw, use_ignore_label=False, dice_class=MemoryEfficientSoftDiceLoss), kw


def _targets(seg):
    labels = seg[:, 0]
    mass = (labels == 2) | (labels == 3)
    return torch.stack(((labels == 1) | mass, mass, labels == 2), dim=1)


def _logits(output):
    if isinstance(output, (list, tuple)):
        if len(output) != 1:
            raise ValueError("Frozen no-deep-supervision baseline produced multiple outputs")
        output = output[0]
    if output.ndim != 5 or output.shape[1] != 3:
        raise ValueError(f"Expected native three-region logits, got {output.shape}")
    return output


def _card_record(device):
    from pilot_runner import gpu_snapshot
    props = torch.cuda.get_device_properties(device)
    key = str(props.uuid).lower().removeprefix("gpu-")
    idx = torch.cuda.current_device() if device.index is None else device.index
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "").split(",")
    marker = visible[idx].strip() if idx < len(visible) else ""
    records = gpu_snapshot()
    for row in records:
        if row["uuid"].lower().removeprefix("gpu-") == key:
            return row
    for row in records:
        if str(row["index"]) == (marker or str(idx)) or row["uuid"] == marker:
            return row
    raise RuntimeError(f"Cannot attribute nvidia-smi metrics to {device} / {props.uuid}")


class _Monitor:
    def __init__(self, device):
        self.device = device
        self.stop = threading.Event()
        self.rows = []
        self.errors = []

    def sample(self):
        try:
            self.rows.append(_card_record(self.device))
        except Exception as exc:
            self.errors.append(str(exc))

    def loop(self):
        while not self.stop.is_set():
            self.sample()
            self.stop.wait(0.25)

    def __enter__(self):
        self.worker = threading.Thread(target=self.loop, daemon=True)
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.worker.join(timeout=8)
        self.sample()

    def report(self):
        out = {"samples": self.rows, "errors": self.errors,
               "utilization_source": "nvidia-smi utilization.gpu (interval device activity percent)"}
        for name in ("utilization_percent", "power_w", "used_mib"):
            v = [r[name] for r in self.rows if r.get(name) is not None]
            out[name + "_mean"] = statistics.mean(v) if v else None
            out[name + "_max"] = max(v) if v else None
        return out


def _loader(args, split, batches, seed):
    from data_stage import make_crop_loader, resolve_data_dir
    root = Path(args.data_dir) if args.data_dir else resolve_data_dir()
    loader = make_crop_loader(batch_size=args.batch, num_workers=args.workers, n_batches=batches,
                              seed=seed, split=split, data_dir=root, prefetch_factor=args.prefetch,
                              pin_memory=True, rank=args.rank, world_size=args.world)
    return iter(loader), {"split": split, "data_dir": str(root), "workers": args.workers,
                          "requested_prefetch_factor": args.prefetch, "queue_budget": loader.queue_budget,
                          "pin_memory": True, "augmentation": "deterministic real preprocessed crops from Module A",
                          "crop_size": [160, 160, 160], "seed": seed, "rank": args.rank,
                          "world_size": args.world, "source": "data_stage.make_crop_loader"}


def _stats(before, after):
    def delta(group):
        return {str(k): v - before[group].get(k, 0) for k, v in after[group].items()
                if v != before[group].get(k, 0)}
    return {name: delta(name) for name in after}


def _counts():
    from torch._dynamo.utils import counters
    return {name: dict(counters.get(name, {})) for name in ("graph_break", "stats")}


def _make_net(base, mode):
    if mode == "eager":
        return base, 0.0
    tick = time.perf_counter()
    compiled = torch.compile(base, backend="inductor", mode=mode, dynamic=False)
    return compiled, time.perf_counter() - tick


def _wait_barrier(args):
    if args.barrier_dir is None:
        return
    root = Path(args.barrier_dir)
    _save(root / f"ready-{args.rank}.json", {"ready": _stamp(), "pid": os.getpid()})
    start = time.monotonic()
    while not (root / "start.json").is_file():
        if (root / "cancel.json").exists() or time.monotonic() - start > 3600:
            raise RuntimeError("Peer did not reach the concurrent measurement barrier")
        time.sleep(0.1)
    target = json.loads((root / "start.json").read_text())["start_unix"]
    time.sleep(max(0.0, target - time.time()))


class _NativeStep:
    def __init__(self, args, device, net, base, criterion, training):
        self.args, self.device, self.net, self.criterion = args, device, net, criterion
        self.base = base
        self.training = training
        self.opt = new_optimizer(base) if training else None
        shape = (args.batch, 1, 160, 160, 160)
        self.ct = torch.empty(shape, device=device, dtype=torch.float32)
        self.seg = torch.empty(shape, device=device, dtype=torch.int16)

    def __call__(self, source):
        before = time.perf_counter()
        cpu_ct, cpu_seg = next(source)
        data = time.perf_counter() - before
        if cpu_ct.shape != self.ct.shape or cpu_seg.shape != self.seg.shape:
            raise ValueError(f"Expected complete real patch batch {self.ct.shape}, got {cpu_ct.shape}, {cpu_seg.shape}")
        if not cpu_ct.is_pinned() or not cpu_seg.is_pinned():
            raise RuntimeError("Module B requires pinned data_stage CT and label tensors")
        if self.opt is not None:
            self.opt.zero_grad(set_to_none=True)
        if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()
        events = [_event()]
        self.ct.copy_(cpu_ct, non_blocking=True)
        self.seg.copy_(cpu_seg, non_blocking=True)
        events.append(_event())
        with torch.set_grad_enabled(self.training), sdpa_context(self.args.backend):
            target = _targets(self.seg)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = _logits(self.net(self.ct))
                loss = self.criterion(y, target)
            events.append(_event())
            if self.training:
                loss.backward()
                events.append(_event())
                norm = torch.nn.utils.clip_grad_norm_(self.base.parameters(), 1.0, foreach=True)
                self.opt.step()
                # Clone scalar values to keep CUDA-graph-backed storage out of later iterations.
                diagnostics = torch.stack((loss.detach().float(), norm.detach().float())).clone()
            else:
                prediction = y.detach() > 0
                axes = (0, 2, 3, 4)
                tp = (prediction & target).sum(axes)
                fp = (prediction & ~target).sum(axes)
                fn = (~prediction & target).sum(axes)
                diagnostics = torch.cat((loss.detach().float().reshape(1), tp, fp, fn)).clone()
        events.append(_event())
        return data, events, diagnostics


def _timed_block(step, source, n, device, training):
    _sync(device)
    start_unix, start = time.time(), time.perf_counter()
    records = [step(source) for _ in range(n)]
    _sync(device)
    end = time.perf_counter()
    end_unix = time.time()
    intervals = ("h2d", "forward_loss", "backward", "clip_fused_adamw") if training else (
        "h2d", "forward_loss", "online_confusion")
    ms = {name: [] for name in intervals}
    for _, events, _ in records:
        for i, name in enumerate(intervals):
            ms[name].append(events[i].elapsed_time(events[i + 1]))
    wall = end - start
    diagnostics = torch.stack([r[2] for r in records]).detach().float().cpu()
    finite = bool(diagnostics.isfinite().all())
    data_ms = [r[0] * 1000 for r in records]
    measures = {"iterations": n, "patches": n * step.args.batch, "wall_s": wall,
                "start_unix": start_unix, "end_unix": end_unix,
                "patches_per_s": n * step.args.batch / wall, "cuda_segment_ms": ms,
                "mean_cuda_segment_ms": {k: statistics.mean(v) for k, v in ms.items()},
                "data_wait_ms": data_ms, "host_data_wait_fraction": sum(data_ms) / (wall * 1000),
                "finite_loss_and_grad_or_counts": finite,
                "loss_samples": [float(v) if math.isfinite(v) else None for v in diagnostics[:, 0]]}
    if training:
        measures["preclip_grad_norm"] = [float(v) if math.isfinite(v) else None for v in diagnostics[:, 1]]
    else:
        measures["region_tp_fp_fn"] = diagnostics[:, 1:].double().sum(0).tolist()
    return measures


def _case(args, result):
    device, hw = _configure(args.device, args.cap)
    result["hardware"] = hw
    train = args.worker_kind == "train"
    base = load_s17(device).train(train)
    checkpoint_flags = {}
    for name, module in base.named_modules():
        for flag in ("grad_checkpointing", "gradient_checkpointing", "use_checkpoint"):
            if isinstance(getattr(module, flag, None), bool):
                key = (name + "." if name else "") + flag
                checkpoint_flags[key] = getattr(module, flag)
                setattr(module, flag, False)
    from pilot_runner import CKPT, FROZEN_SHA
    result.update(frozen_checkpoint=str(CKPT), declared_checkpoint_sha256=FROZEN_SHA,
                  no_grad_scaler=True, activation_checkpointing=False, optimizer_lr=0.0,
                  checkpoint_flags_before_disabling=checkpoint_flags,
                  optimizer="fused AdamW" if train else None,
                  optimizer_betas=[0.9, 0.98] if train else None,
                  weight_decay=0.05 if train else None, gradient_clip=1.0 if train else None)
    result["initial_param_sha256"] = _weight_hash(base)
    criterion, kw = _region_loss()
    result["dice_config"] = kw
    net, construction = _make_net(base, args.mode)
    step = _NativeStep(args, device, net, base, criterion.to(device), train)
    before = _counts()
    total = 1 + args.warmup + (args.steps if train else 6 * args.val_iters)
    source, meta = _loader(args, "train" if train else "val", total, SEED)
    result["loader"] = meta
    result["compile_construct_s"] = construction
    # Fetch the first pinned batch before the compile timer to isolate first execution.
    fetch = time.perf_counter()
    first = next(source)
    result["first_data_startup_s"] = time.perf_counter() - fetch
    first_measures = _timed_block(step, iter((first,)), 1, device, train)
    del first
    result["first_execution"] = first_measures
    result["cold_construct_plus_first_execution_s"] = construction + first_measures["wall_s"]
    if args.warmup:
        result["warmup"] = _timed_block(step, source, args.warmup, device, train)
    _wait_barrier(args)
    torch.cuda.reset_peak_memory_stats(device)
    if train:
        with _Monitor(device) as mon:
            result["steady"] = _timed_block(step, source, args.steps, device, True)
        result["telemetry"] = mon.report()
    else:
        # Actually execute five pseudo-epochs under each cadence, giving 250 versus 50
        # validation updates with the default protocol, using real held-out crops.
        policies = {}
        for name, epochs in (("each_epoch", (1, 2, 3, 4, 5)), ("every_fifth", (5,))):
            measured = []
            with _Monitor(device) as mon:
                for epoch in epochs:
                    block = _timed_block(step, source, args.val_iters, device, False)
                    block["pseudo_epoch"] = epoch
                    measured.append(block)
            policies[name] = {"validated_epochs": list(epochs), "iterations_per_validation": args.val_iters,
                              "five_epoch_observed_wall_s": sum(r["wall_s"] for r in measured),
                              "observations": measured, "telemetry": mon.report()}
        result["online_cadences"] = policies
    result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    result["peak_budget_fraction"] = result["peak_reserved_bytes"] / hw["vram_cap"]["free_bytes"]
    result["within_enforced_cap"] = result["peak_reserved_bytes"] <= hw["vram_cap"]["allocator_limit_bytes"]
    result["dynamo_counter_deltas"] = _stats(before, _counts())
    result["final_param_sha256"] = _weight_hash(base)
    result["weights_unchanged"] = result["final_param_sha256"] == result["initial_param_sha256"]
    finite = (result["steady"]["finite_loss_and_grad_or_counts"] if train else all(
        r["finite_loss_and_grad_or_counts"] for v in result["online_cadences"].values() for r in v["observations"]))
    result["status"] = "measured" if finite and result["weights_unchanged"] and result["within_enforced_cap"] else "invalid"


def run_worker(args):
    path = Path(args.worker_result)
    row = {"kind": args.worker_kind, "batch": args.batch, "backend": args.backend, "mode": args.mode,
           "rank": args.rank, "world": args.world, "pid": os.getpid(), "started_at": _stamp()}
    try:
        if os.environ.get("BLACKWELL_SHAPE_RETRY") == "no_persistent":
            from torch._inductor import config as inductor_config
            active = inductor_config.triton.persistent_reductions
            row["persistent_reductions_enabled"] = bool(active)
            row["inductor_cache_dir"] = os.environ["TORCHINDUCTOR_CACHE_DIR"]
            if active:
                raise RuntimeError("Nonpersistent retry did not disable Inductor persistent reductions")
        _case(args, row)
    except Exception as exc:
        row["status"] = "oom" if _oom(exc) else "error"
        row["error"] = _error(exc)
        if torch.cuda.is_initialized():
            row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    row["finished_at"] = _stamp()
    _save(path, row)
    print("blackwell worker", row["kind"], row["batch"], row["mode"], row["status"],
          row.get("steady", {}).get("patches_per_s"), row.get("error", {}).get("message", ""), flush=True)
    return 0 if row["status"] == "measured" else 2


def _choose_backend(requested, inference=False):
    if requested != "auto":
        return requested, "command line"
    report = _latest("sdpa")
    key = "forward" if inference else "training"
    record = report.get("selected", {}).get("dense", {}).get(key)
    return ((record["backend"], report["run_id"]) if record else
            ("auto", "PyTorch dispatch; no qualified dense SDPA measurement available"))


def _choose_mode(requested):
    if requested != "auto":
        return requested, "command line"
    report = _latest("compile")
    best = report.get("selected") or {}
    return (best.get("mode", "default"),
            report.get("run_id") if best else "default pending a successful compile-mode calibration")


def _case_cmd(args, out, batch, mode, backend, *, rank=0, world=1, barrier=None, device=None):
    cmd = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "_worker",
           "--device", device or args.device, "--cap", str(args.cap),
           "--worker-kind", "online" if args.phase == "online" else "train",
           "--batch", str(batch), "--backend", backend, "--mode", mode, "--warmup", str(args.warmup),
           "--steps", str(args.steps), "--workers", str(args.workers), "--prefetch", str(args.prefetch),
           "--val-iters", str(args.val_iters), "--rank", str(rank), "--world", str(world),
           "--worker-result", str(out)]
    if args.data_dir:
        cmd.extend(("--data-dir", args.data_dir))
    if barrier is not None:
        cmd.extend(("--barrier-dir", str(barrier)))
    return cmd


def _child_result(path, code, batch, mode, backend):
    if not path.is_file():
        return {"status": "worker_exit", "exit_code": code, "batch": batch, "mode": mode,
                "backend": backend, "error": {"message": "Worker exited before its atomic result"}}
    result = json.loads(path.read_text())
    result["exit_code"] = code
    result["raw_json"] = str(path)
    return result


def _row_error_text(row):
    error = row.get("error") or {}
    return " ".join(str(error.get(k, "")) for k in ("type", "message", "traceback")).lower()


def _cuda_oom_row(row):
    text = _row_error_text(row)
    # Triton's nested OutOfMemoryError can describe per-block shared memory.
    # Device allocator exhaustion has its own error type or an explicit CUDA message.
    error_type = str((row.get("error") or {}).get("type", "")).rsplit(".", 1)[-1].lower()
    return (row.get("status") == "oom" or error_type == "outofmemoryerror" or
            "cuda out of memory" in text or "cuda error: out of memory" in text)


def _triton_shared_failure(row):
    if row.get("status") != "error" or _cuda_oom_row(row):
        return None
    text = _row_error_text(row)
    if "triton" not in text and "inductor" not in text:
        return None
    sizes = re.search(r"required\s*[:=]\s*([0-9,]+).*?hardware\s+limit\s*[:=]\s*([0-9,]+)",
                      text, flags=re.DOTALL)
    required, limit = (int(x.replace(",", "")) for x in sizes.groups()) if sizes else (None, None)
    oversize = required is not None and required > limit
    explicit = "shared memory" in text and (
        oversize or "out of resource" in text or "outofresources" in text or "exceeded" in text)
    named_kernel = "no valid triton configs" in text and "triton_per_fused" in text and oversize
    if not (explicit or named_kernel):
        return None
    return {"category": "Triton per-block shared memory", "required_bytes": required,
            "hardware_limit_bytes": limit}


def _raw_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _row_hash(row):
    data = json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def _attempt_row(row, strategy):
    snap = {"strategy": strategy, "status": row.get("status"), "mode": row.get("mode"),
            "row_sha256": _row_hash(row), "raw_json": row.get("raw_json"),
            "compiler_error": row.get("error"), "resource": _triton_shared_failure(row)}
    if row.get("raw_json") and Path(row["raw_json"]).is_file():
        snap["raw_file_sha256"] = _raw_hash(row["raw_json"])
    if "persistent_reductions_enabled" in row:
        snap["persistent_reductions_enabled"] = row["persistent_reductions_enabled"]
    return snap


def _run_case(args, directory, batch, requested_mode, backend, *, original=None):
    def execute(mode, strategy):
        suffix = {"requested": "", "no_persistent": "-no-persistent",
                  "eager_shape_fallback": "-shape-fallback"}[strategy]
        path = directory / f"b{batch}-{mode}{suffix}.json"
        cmd = _case_cmd(args, path, batch, mode, backend)
        env = dict(os.environ)
        if strategy == "no_persistent":
            env.update(TORCHINDUCTOR_PERSISTENT_REDUCTIONS="0", BLACKWELL_SHAPE_RETRY="no_persistent")
        code = subprocess.run(cmd, check=False, env=env).returncode
        return _child_result(path, code, batch, mode, backend)

    first = original if original is not None else execute(requested_mode, "requested")
    if requested_mode == "eager" or not _triton_shared_failure(first):
        return first
    attempts = [_attempt_row(first, "archived_requested" if original is not None else "requested")]
    row = execute(requested_mode, "no_persistent")
    attempts.append(_attempt_row(row, "no_persistent"))
    strategy = "no_persistent"
    if row.get("status") != "measured" and not _cuda_oom_row(row):
        strategy = "eager_shape_fallback"
        row = execute("eager", strategy)
        attempts.append(_attempt_row(row, strategy))
    return {**row, "requested_mode": requested_mode, "effective_strategy": strategy,
            "scope": "this batch shape only", "attempts": attempts}


def _matched_policy(batch, base_lr):
    full, remainder = divmod(500, batch)
    return {
        "epochs": 30, "patches_per_epoch": 500, "total_patches": 15000,
        "throughput_global_batch": batch, "full_batches_per_epoch": full,
        "tail_batch_per_epoch": remainder, "optimizer_steps_per_epoch": full + bool(remainder),
        "linear_lr": base_lr * batch / 2, "sqrt_lr": base_lr * math.sqrt(batch / 2),
        "base_lr": base_lr, "schedule_unit": "processed patches; include the final shorter batch",
        "exact_effective_batch_2": {"global_batch": 2, "optimizer_steps_per_epoch": 250,
                                   "total_updates": 7500, "lr": base_lr,
                                   "implementation": "Use physical B=2 or prefetch larger batches then "
                                   "execute successive two-patch native forwards, original loss, clipping "
                                   "and optimizer update per pair with matching order, seed and dropout."},
        "microbatch_accumulation": "When GPU memory requires B=1, retain or recompute both logits and "
                                   "evaluate the original joint two-patch batch-Dice+BCE before one clipped "
                                   "update. Two separately averaged nonlinear batch-Dice losses are a distinct control.",
    }


def split_effective_pairs(ct, label):
    """Split an even host prefetch batch while retaining the baseline's optimizer cadence."""
    if ct.shape[0] != label.shape[0] or ct.shape[0] % 2:
        raise ValueError("Supply complete pairs, carrying an odd tail to the next input batch")
    for i in range(0, ct.shape[0], 2):
        yield ct[i:i + 2], label[i:i + 2]


def _best(rows):
    valid = [r for r in rows if r["status"] == "measured" and r.get("steady", {}).get("patches_per_s", 0) > 0]
    if not valid:
        return None
    row = max(valid, key=lambda r: r["steady"]["patches_per_s"])
    return {"batch": row["batch"], "mode": row["mode"], "backend": row["backend"],
            "patches_per_s": row["steady"]["patches_per_s"], "peak_reserved_bytes": row["peak_reserved_bytes"],
            "peak_allocated_bytes": row["peak_allocated_bytes"], "peak_budget_fraction": row["peak_budget_fraction"]}


def _batches(text):
    values = [int(s.strip()) for s in text.split(",") if s.strip()]
    if not values or any(v not in BATCHES for v in values) or sorted(set(values)) != values:
        raise ValueError(f"Use an increasing subsequence of {BATCHES}")
    return values


def _physical_number(visible, device, card_uuid="", inventory=()):
    normal = lambda s: str(s).strip().lower().removeprefix("gpu-")
    if card_uuid:
        candidates = [int(x["index"]) for x in inventory if normal(x.get("uuid", "")) == normal(card_uuid)]
        if len(candidates) == 1:
            return candidates[0]
    tokens = [s.strip() for s in str(visible or "").split(",") if s.strip()]
    match = re.fullmatch(r"cuda(?::(\d+))?", str(device))
    if not match:
        return None
    idx = int(match.group(1) or 0)
    if idx >= len(tokens):
        return None
    token = tokens[idx]
    if token.isdigit():
        return int(token)
    return next((int(x["index"]) for x in inventory if normal(x.get("uuid", "")) == normal(token)), None)


def _guard_gpu1(args):
    from pilot_runner import gpu_snapshot
    inventory = gpu_snapshot()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    card = _physical_number(visible, args.device, inventory=inventory)
    if card is None:
        dev = torch.device(args.device)
        if dev.type == "cuda":
            card = _physical_number(visible, args.device, torch.cuda.get_device_properties(dev).uuid, inventory)
    if card != 1:
        raise ValueError("Use physical GPU1: CUDA_VISIBLE_DEVICES=1 and --device cuda:0")


def _sweep_gpu1(source):
    rows = source.get("rows", [])
    if (source.get("phase") != "sweep" or source.get("status") != "complete" or source.get("recovery_source")
            or len(rows) != len(BATCHES) or {r.get("batch") for r in rows} != set(BATCHES)):
        return False
    cards = set()
    for row in rows:
        hw = row.get("hardware", {})
        if hw:
            cap = hw.get("vram_cap", {})
            card = _physical_number(hw.get("visible_devices", source.get("visible_devices")),
                                    hw.get("device", "cuda:0"), hw.get("uuid", cap.get("device_uuid", "")),
                                    cap.get("physical_samples", []))
            if card is None:
                return False
            cards.add(card)
    top = _physical_number(source.get("visible_devices"), "cuda:0")
    if top is not None and len(str(source.get("visible_devices", "")).split(",")) == 1:
        cards.add(top)
    old16 = next(r for r in rows if r["batch"] == 16)
    return cards == {1} and bool(_triton_shared_failure(old16))


def _source_run(run_id=None):
    root = (ROOT / "sweep").resolve()
    if run_id:
        if Path(run_id).name != run_id or run_id in (".", "..", "latest.json"):
            raise ValueError("--source-run requires an immutable sweep run ID")
        candidates = [root / run_id / "result.json"]
    else:
        candidates = sorted(root.glob("*/result.json"), reverse=True)
    for path in candidates:
        if not path.is_file() or path.resolve().parent.parent != root:
            continue
        payload = path.read_bytes()
        source = json.loads(payload)
        if source.get("run_id") == path.parent.name and _sweep_gpu1(source):
            return source, path, hashlib.sha256(payload).hexdigest()
    raise ValueError("No complete eight-batch physical GPU1 sweep with an original B16 Triton shared-memory error")


def _sweep_metrics(result, base_lr):
    rows = result["rows"]
    best = _best(rows)
    result["selected"] = best
    result["tested_batches"] = [r["batch"] for r in rows if r["status"] == "measured"]
    result["highest_throughput_in_target_band"] = _best(
        [r for r in rows if 0.85 <= r.get("peak_budget_fraction", 0) <= 0.92])
    if best:
        result["matched_policy"] = _matched_policy(best["batch"], base_lr)
        result["relative_to_historical_8p3_patches_s"] = best["patches_per_s"] / 8.3
        control = next((r for r in rows if r["batch"] == 2 and r["status"] == "measured"), None)
        if control:
            result["relative_to_contemporaneous_B2"] = best["patches_per_s"] / control["steady"]["patches_per_s"]


def run_recover(args):
    _guard_gpu1(args)
    source, origin, digest = _source_run(args.source_run)
    original = {r["batch"]: r for r in source["rows"]}
    failed = original[16]
    old_command = source.get("command", [])
    parsed = _parser().parse_known_args(old_command[1:])[0] if len(old_command) >= 2 else None
    reference_loader = (original[2].get("loader") or {})
    run_args = copy.copy(args)
    run_args.cap = float(source["requested_cap_fraction"])
    run_args.steps = int(source["steps"])
    run_args.warmup = int(source["warmup"])
    run_args.workers = int(reference_loader.get("workers", parsed.workers if parsed else args.workers))
    run_args.prefetch = int(reference_loader.get("requested_prefetch_factor", reference_loader.get(
        "prefetch_factor", parsed.prefetch if parsed else args.prefetch)))
    run_args.data_dir = reference_loader.get("data_dir") or (parsed.data_dir if parsed else args.data_dir)
    base_lr = source.get("matched_policy", {}).get("base_lr", parsed.base_lr if parsed else args.base_lr)
    mode, backend = failed["mode"], failed["backend"]
    directory, result = _start("sweep")
    origin_rows = {}
    for batch, row in original.items():
        raw = row.get("raw_json")
        origin_rows[str(batch)] = {"row_sha256": _row_hash(row), "raw_json": raw,
                                   "raw_file_sha256": _raw_hash(raw) if raw and Path(raw).is_file() else None}
    result.update(recovery_source={"run_id": source["run_id"], "result_json": str(origin),
                                   "result_sha256": digest, "physical_gpu": 1,
                                   "program_sha256": source.get("program_sha256"), "row_provenance": origin_rows,
                                   "retained_batches": [b for b in BATCHES if b != 16],
                                   "remeasured_batches": [16], "first_failure": failed},
                  backend=backend, backend_selection=source.get("backend_selection"),
                  mode_selection=source.get("mode_selection"), requested_cap_fraction=run_args.cap,
                  steps=run_args.steps, warmup=run_args.warmup,
                  measurement_scope="retained original GPU1 matrix with isolated B16 retry",
                  inherited_loader={"data_dir": run_args.data_dir, "workers": run_args.workers, "prefetch": run_args.prefetch})
    _save(directory / "result.json", result)
    new16 = _run_case(run_args, directory, 16, mode, backend, original=failed)
    if _raw_hash(origin) != digest:
        raise RuntimeError("Source sweep changed during recovery")
    result["rows"] = [new16 if row["batch"] == 16 else row for row in source["rows"]]
    _sweep_metrics(result, base_lr)
    result["accepted"] = new16.get("status") == "measured"
    _publish(directory, result, True)
    return result


def _dual(directory, args, mode, backend):
    from pilot_runner import gpu_snapshot
    devices = [s.strip() for s in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if s.strip()]
    if len(devices) != 2:
        raise ValueError("Explicitly expose both A6000s GPUs using CUDA_VISIBLE_DEVICES=0,1 for dual mode")
    physical = gpu_snapshot()
    cards = []
    for token in devices:
        matches = [s for s in physical if str(s["index"]) == token or s["uuid"] == token]
        if len(matches) != 1:
            raise ValueError(f"Cannot map visible token to a physical GPU: {token}")
        cards.append(matches[0])
    if {r["index"] for r in cards} != {0, 1}:
        raise ValueError("Dual mode requires physical GPU0 and GPU1 on A6000s")
    sweep_run = _latest("sweep")
    if args.dual_batches:
        bs = [int(s) for s in args.dual_batches.split(",")]
        if len(bs) != 2 or any(b not in BATCHES for b in bs):
            raise ValueError("Specify two valid per-arm batch sizes")
    else:
        sweep = sweep_run.get("rows", [])
        bs = []
        for card in cards:
            limit = card["free_mib"] * 1024 ** 2 * args.cap
            valid = [r for r in sweep if r["status"] == "measured" and r["peak_reserved_bytes"] < limit]
            choice = _best(valid)
            bs.append(choice["batch"] if choice else args.batch)
    outfiles = [directory / f"rank-{i}.json" for i in range(2)]
    procs = []
    plans = []
    for rank in range(2):
        matched = next((r for r in sweep_run.get("rows", []) if r.get("batch") == bs[rank]
                        and r.get("backend") == backend and r.get("status") == "measured"
                        and r.get("effective_strategy") in ("no_persistent", "eager_shape_fallback")
                        and cards[rank]["index"] == 1
                        and (args.mode == "auto" or mode == r.get("requested_mode"))), None)
        arm_mode = matched["mode"] if matched else mode
        plan = {"mode": arm_mode, "strategy": matched["effective_strategy"] if matched else "requested",
                "requested_mode": mode, "source_sweep": sweep_run.get("run_id") if matched else None,
                "source_row_sha256": _row_hash(matched) if matched else None}
        plans.append(plan)
        cmd = _case_cmd(args, outfiles[rank], bs[rank], arm_mode, backend,
                        rank=rank, world=2, barrier=directory, device="cuda:0")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[rank])
        if plan["strategy"] == "no_persistent":
            env.update(TORCHINDUCTOR_PERSISTENT_REDUCTIONS="0", BLACKWELL_SHAPE_RETRY="no_persistent")
        procs.append(subprocess.Popen(cmd, env=env))
    started = time.monotonic()
    while True:
        if all((directory / f"ready-{i}.json").is_file() for i in range(2)):
            _save(directory / "start.json", {"start_unix": time.time() + 1.0})
            break
        if any(p.poll() is not None for p in procs) or time.monotonic() - started > 3600:
            _save(directory / "cancel.json", {"reason": "peer exited before dual measurement", "at": _stamp()})
            break
        time.sleep(0.15)
    rows = [_child_result(outfiles[i], proc.wait(), bs[i], plans[i]["mode"], backend) for i, proc in enumerate(procs)]
    for row, plan in zip(rows, plans):
        row["shape_plan"] = plan
    observation = {"physical_cards_at_launch": cards, "independent_arms": True,
                   "per_rank_batch": bs, "per_rank_shape_plan": plans,
                   "loader_patient_partition": "rank 0 and rank 1 disjoint pools",
                   "synchronous_gradient_allreduce": False}
    if all(r["status"] == "measured" for r in rows):
        blocks = [r["steady"] for r in rows]
        span = max(r["end_unix"] for r in blocks) - min(r["start_unix"] for r in blocks)
        overlap = max(0.0, min(r["end_unix"] for r in blocks) - max(r["start_unix"] for r in blocks))
        observation.update(overlap_s=overlap, measured_union_wall_s=span,
                           total_patches=sum(r["patches"] for r in blocks),
                           aggregate_patches_per_s=sum(r["patches"] for r in blocks) / span,
                           overlap_fraction_shorter=overlap / min(r["wall_s"] for r in blocks))
    return rows, observation


def run_driver(args):
    if args.phase == "probe":
        _guard_gpu1(args)
        if not 2 <= args.batch <= 20:
            raise ValueError("The independent GPU1 probe accepts a single batch between 2 and 20")
    directory, result = _start(args.phase)
    backend, backend_source = _choose_backend(args.backend, inference=args.phase == "online")
    mode, mode_source = _choose_mode(args.mode)
    result.update(backend=backend, backend_selection=backend_source,
                  mode_selection=mode_source, measurement_scope="disposable frozen s17 load per isolated case",
                  requested_cap_fraction=args.cap, steps=args.steps, warmup=args.warmup)
    _publish(directory, result)
    if args.phase == "dual":
        result["rows"], result["dual"] = _dual(directory, args, mode, backend)
        result["accepted"] = result["dual"].get("overlap_s", 0) > 0
    else:
        requested = ([(args.batch, candidate) for candidate in MODES] if args.phase == "compile" else
                     [(b, mode) for b in _batches(args.batches)] if args.phase == "sweep" else
                     [(args.batch, mode)])
        oom_batch = None
        for batch, candidate in requested:
            if args.phase == "sweep" and oom_batch is not None and batch > oom_batch:
                row = {"batch": batch, "mode": candidate, "backend": backend, "status": "above_oom_backoff",
                       "first_oom_batch": oom_batch}
            else:
                row = _run_case(args, directory, batch, candidate, backend)
                if row["status"] == "oom":
                    oom_batch = batch
            result["rows"].append(row)
            candidates = [r for r in result["rows"] if args.phase != "compile" or
                          r.get("effective_strategy") != "eager_shape_fallback"]
            result["selected"] = _best(candidates)
            _publish(directory, result)
        if args.phase == "sweep":
            _sweep_metrics(result, args.base_lr)
        elif args.phase == "probe":
            result["measurement_scope"] = "independent GPU1 saturation probe; excluded from primary sweep and matched pilot projections"
        result["accepted"] = (bool(result.get("selected")) if args.phase != "online" else
                              any(r["status"] == "measured" for r in result["rows"]))
    _publish(directory, result, True)
    return result


def _e4m3(x):
    limit = torch.finfo(torch.float8_e4m3fn).max
    x = x.to(torch.bfloat16).float()
    scale = (x.abs().amax() / limit).clamp_min(1e-12)
    return (x / scale).clamp(-limit, limit).to(torch.float8_e4m3fn).contiguous(), scale


def _native_scaled(a8, w8, a_scale, w_scale, bias):
    # PyTorch's native FP8 GEMM requires a row-major A and column-major B.
    with torch.autocast("cuda", enabled=False):
        out = torch._scaled_mm(a8, w8.t(), scale_a=a_scale, scale_b=w_scale,
                               out_dtype=torch.bfloat16, use_fast_accum=False)
    if isinstance(out, tuple):
        out = out[0]
    return out if bias is None else out + bias


class _E4M3Linear(torch.nn.Module):
    def __init__(self, linear):
        super().__init__()
        weight, scale = _e4m3(linear.weight.detach())
        self.register_buffer("weight8", weight)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().to(torch.bfloat16))
        self.in_features, self.out_features = linear.in_features, linear.out_features

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            a8, a_scale = _e4m3(x.reshape(-1, self.in_features))
            y = _native_scaled(a8, self.weight8, a_scale, self.scale, self.bias)
        return y.reshape(*x.shape[:-1], self.out_features)


def _fp8_block(block):
    clone = copy.deepcopy(block).eval()
    replaced = []
    for name, child in tuple(clone.named_modules()):
        if isinstance(child, torch.nn.Linear):
            if child.in_features % 16 or child.out_features % 16:
                raise ValueError(f"Unaligned native linear projection {name}")
            path, _, attr = name.rpartition(".")
            setattr(clone.get_submodule(path) if path else clone, attr, _E4M3Linear(child))
            replaced.append(name)
    if not replaced:
        raise ValueError("Did not find native linear projections in the sampled EVA block")
    return clone, replaced


def _compare_calls(bf, fp, device, reps):
    # First calls include lazy library / Inductor compilation. Steady calls alternate
    # order and synchronize at their endpoints; only steady wall time determines adoption.
    cold = {}
    outputs = {}
    for name, fn in (("bf16", bf), ("fp8", fp)):
        _sync(device)
        t = time.perf_counter()
        y = fn()
        _sync(device)
        cold[name] = time.perf_counter() - t
        outputs[name] = y.detach().float().clone()
        fn()
    _sync(device)
    wall = {"bf16": [], "fp8": []}
    gpu = {"bf16": [], "fp8": []}
    for rep in range(reps):
        pair = (("bf16", bf), ("fp8", fp))
        for name, fn in (pair if rep % 2 == 0 else reversed(pair)):
            _sync(device)
            time0 = time.perf_counter()
            a = _event()
            fn()
            b = _event()
            b.synchronize()
            wall[name].append((time.perf_counter() - time0) * 1000)
            gpu[name].append(a.elapsed_time(b))
    ref = outputs["bf16"]
    alt = outputs["fp8"]
    return ({"cold_s": cold, "paired_wall_ms": wall, "paired_cuda_ms": gpu,
             "speedup": statistics.median(wall["bf16"]) / statistics.median(wall["fp8"]),
             "relative_l2": _relative(alt, ref),
             "per_crop_relative_l2": [_relative(a, b) for a, b in zip(alt, ref)]},
            ref, alt)


def run_fp8(args):
    directory, result = _start("fp8")
    device, hw = _configure(args.device, args.cap)
    mode, origin = _choose_mode(args.mode)
    backend, source = _choose_backend(args.backend, inference=True)
    result.update(hardware=hw, mode=mode, mode_selection=origin, backend=backend,
                  backend_selection=source, adopted=False, speedup_min=1.15, drift_max_exclusive=1e-2,
                  scale_policy="BF16-rounded activation and weight, tensorwise FP32 amax / 448; "
                               "original calibration-free weights quantized once, activations dynamically "
                               "quantized each linear call; BF16 output, no fast accumulation",
                  qualification="All three full native EVA blocks must qualify on paired steady wall "
                                "time and on every real crop; kernel-only timing cannot qualify adoption")
    _publish(directory, result)
    try:
        if not hasattr(torch, "_scaled_mm") or not hasattr(torch, "float8_e4m3fn"):
            raise RuntimeError("The installed PyTorch build lacks native E4M3 scaled GEMM")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16), sdpa_context(backend):
            model = load_s17(device).eval()
            result["initial_param_sha256"] = _weight_hash(model)
            loader, metadata = _loader(args, "val", 1, SEED + 11)
            ct, _ = next(loader)
            result["loader"] = metadata
            z = model.down_projection(ct.to(device, non_blocking=True)).flatten(2).transpose(1, 2).contiguous()
            x, rope, _ = model.eva._pos_embed(z)
            del z, ct, loader
            inputs = {}
            mlp_inputs = []
            def record_mlp(_module, items):
                mlp_inputs.append(items[0].detach())
            hook = model.eva.blocks[4].mlp.fc1_g.register_forward_pre_hook(record_mlp)
            try:
                for i in range(11):
                    if i in (4, 7, 10):
                        inputs[i] = x.detach()
                    x = model.eva.blocks[i](x, rope=rope)
            finally:
                hook.remove()
            del x
            real = mlp_inputs[0].to(torch.bfloat16)
            linear = model.eva.blocks[4].mlp.fc1_g
            if (linear.in_features, linear.out_features) != (864, 2304):
                raise ValueError("The sampled native MLP is not the requested 864→2304 projection")
            fp_linear = _E4M3Linear(linear).eval()
            a8, a_scale = _e4m3(real.reshape(-1, 864))
            # Give both raw GEMMs cached-weight inputs. Real dynamic cost is separately included below.
            wbf = linear.weight.detach().to(torch.bfloat16)
            bbf = None if linear.bias is None else linear.bias.detach().to(torch.bfloat16)
            def bf_gemm():
                return F.linear(real, wbf, bbf)
            def raw_fp():
                return _native_scaled(a8, fp_linear.weight8, a_scale, fp_linear.scale, fp_linear.bias).reshape(
                    *real.shape[:-1], 2304)
            raw, _, _ = _compare_calls(bf_gemm, raw_fp, device, args.reps)
            dynamic, _, _ = _compare_calls(bf_gemm, lambda: fp_linear(real), device, args.reps)
            result["projection"] = {"shape": list(real.shape), "linear": [864, 2304],
                                    "weight_scale": float(fp_linear.scale), "activation_scale": float(a_scale),
                                    "cached_gemm": raw, "including_dynamic_quantization": dynamic}
            _publish(directory, result)
            for index, value in inputs.items():
                source_block = model.eva.blocks[index]
                clone, replaced = _fp8_block(source_block)
                modes = [mode] if mode == "eager" else [mode, "eager"]
                errors = []
                for selected_mode in modes:
                    try:
                        refblock, _ = _make_net(source_block, selected_mode)
                        altblock, _ = _make_net(clone, selected_mode)
                        def forward(block):
                            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                                torch.compiler.cudagraph_mark_step_begin()
                            return block(value, rope=rope)
                        paired, bf_out, fp_out = _compare_calls(lambda: forward(refblock), lambda: forward(altblock),
                                                                device, args.reps)
                        paired["residual_update_relative_l2"] = _relative(fp_out - value.float(), bf_out - value.float())
                        worst = max((v if v is not None else float("inf") for v in paired["per_crop_relative_l2"]))
                        passed = paired["speedup"] >= 1.15 and worst < 1e-2
                        row = {"index": index, "status": "measured", "execution_mode": selected_mode,
                               "linears": replaced, "passed": passed, "failed_mode_attempts": errors, **paired}
                        break
                    except Exception as exc:
                        errors.append({"mode": selected_mode, "error": _error(exc)})
                        _clean()
                else:
                    row = {"index": index, "status": "unsupported", "passed": False, "errors": errors}
                result["rows"].append(row)
                _publish(directory, result)
            result["final_param_sha256"] = _weight_hash(model)
        result["accepted"] = len(result["rows"]) == 3 and all(r["status"] == "measured" for r in result["rows"])
        result["adopted"] = bool(result["accepted"] and all(r["passed"] for r in result["rows"]) and
                                 result["initial_param_sha256"] == result["final_param_sha256"])
        result["decision"] = "qualified" if result["adopted"] else "retain BF16"
    except Exception as exc:
        result.update(accepted=False, adopted=False, decision="retain BF16", error=_error(exc))
    _publish(directory, result, True)
    return result


def run_summary(args):
    directory, result = _start("summary")
    phases = {name: _latest(name) for name in ("sdpa", "compile", "sweep", "dual", "online")}
    result["source_runs"] = {name: view.get("run_id") for name, view in phases.items()}
    best = phases["sweep"].get("selected") or {}
    result["throughput_optimal"] = best or None
    result["sdpa_selected"] = phases["sdpa"].get("selected")
    result["compile_mode"] = phases["compile"].get("selected")
    result["dual"] = phases["dual"].get("dual")
    fp8 = _latest("fp8")
    result["fp8"] = {"adopted": fp8.get("adopted", False), "run_id": fp8.get("run_id"),
                     "qualification": fp8.get("decision", "Optional test not run")}
    if best:
        result["matched_policy"] = _matched_policy(best["batch"], args.base_lr)
        train_s = 15000 / best["patches_per_s"]
        result["projected_train_30epoch_s"] = train_s
        online = next((r for r in phases["online"].get("rows", []) if r["status"] == "measured"), None)
        if online:
            result["pilot_projections"] = {}
            for name, observed in online["online_cadences"].items():
                vs = observed["five_epoch_observed_wall_s"] * 6
                result["pilot_projections"][name] = {
                    "training_s": train_s, "online_val_s": vs, "final_full_val_s": args.final_val_seconds,
                    "train_plus_online_s": train_s + vs,
                    "train_online_and_final_s": (train_s + vs + args.final_val_seconds
                                                 if args.final_val_seconds is not None else None),
                    "projection_basis": "15000 matched patches / measured steady throughput + "
                                        "six measured five-epoch online cadence cycles; "
                                        "excludes cold compilation, checkpoint I/O and loader startup",
                }
    result["accepted"] = all(view.get("accepted") for view in phases.values())
    _publish(directory, result, True)
    return result


def _ddp_loss():
    from nnunetv2.training.loss.compound_losses import DC_and_BCE_loss
    from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
    _, local = _region_loss()
    config = {**local, "ddp": True}
    loss = DC_and_BCE_loss({}, config, use_ignore_label=False, dice_class=MemoryEfficientSoftDiceLoss)
    if not loss.dc.ddp or bool(loss.dc.batch_dice) != config["batch_dice"]:
        raise RuntimeError("The native Dice loss did not retain the plan's batch_dice and ddp=True")
    return loss, config


def _ddp_loader(args, total_batches):
    from data_stage import make_crop_loader, resolve_data_dir
    root = Path(args.data_dir) if args.data_dir else resolve_data_dir()
    loader = make_crop_loader(batch_size=args.batch, num_workers=args.workers, n_batches=total_batches,
                              seed=SEED, split="train", data_dir=root, prefetch_factor=args.prefetch,
                              pin_memory=True, rank=args.rank, world_size=2)
    plan = list(loader.dataset.plan)
    patients = sorted({record["case"] for record in plan})
    return iter(loader), {"data_dir": str(root), "rank": args.rank, "world_size": 2,
                          "workers": args.workers, "seed": SEED, "pin_memory": True,
                          "queue_budget": loader.queue_budget, "patient_ids": patients,
                          "planned_crops": len(plan), "crop_plan_sha256": _row_hash(plan)}


def _ddp_hook(state, bucket):
    from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook
    buf = bucket.buffer()
    state["calls"] += 1
    state["bytes"] += buf.numel() * buf.element_size()
    if not state["capture"]:
        return allreduce_hook(state["group"], bucket)
    index = bucket.index()
    stride = max(1, math.ceil(buf.numel() / 256))
    state["pre"][index] = buf.detach()[::stride].clone()
    future = allreduce_hook(state["group"], bucket)

    def inspect(fut):
        value = fut.value()
        if isinstance(value, (tuple, list)):
            value = value[0]
        state["post"][index] = value.detach()[::stride].clone()
        return value

    return future.then(inspect)


def _ddp_gather(tensor):
    import torch.distributed as dist
    out = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(out, tensor.contiguous())
    return out


def _ddp_grad_check(base, state, dice, batch_dice, device):
    if not state["pre"] or set(state["pre"]) != set(state["post"]):
        raise RuntimeError("DDP did not expose matching pre- and post-allreduce buckets")
    keys = sorted(state["pre"])
    local = torch.cat([state["pre"][i] for i in keys]).float()
    reduced = torch.cat([state["post"][i] for i in keys]).float()
    sizes = _ddp_gather(torch.tensor([local.numel()], device=device, dtype=torch.int64))
    if len({int(n) for n in sizes}) != 1:
        raise RuntimeError("DDP sampled bucket shapes differ between ranks")
    originals = _ddp_gather(local)
    observed = _ddp_gather(reduced)
    expected = (originals[0].double() + originals[1].double()) * 0.5
    den = expected.norm().clamp_min(1e-30)
    errors = [float((x.double() - expected).norm() / den) for x in observed]
    pre_delta = float((originals[0].double() - originals[1].double()).norm())
    post_delta = float((observed[0].double() - observed[1].double()).abs().max())
    digest = hashlib.sha256()
    finite = []
    count = total = 0
    for name, parameter in base.named_parameters():
        if parameter.grad is not None:
            g = parameter.grad.detach()
            finite.append(g.isfinite().all())
            payload = g.contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
            digest.update(name.encode())
            digest.update(memoryview(payload))
            count += 1
            total += g.numel()
    if not finite:
        raise RuntimeError("Native backward produced no parameter gradients")
    all_finite = all(bool(t) for t in _ddp_gather(torch.stack(finite).all().to(dtype=torch.int32).reshape(1)))
    raw = torch.tensor(list(digest.digest()), device=device, dtype=torch.uint8)
    hashes = [bytes(t.tolist()).hex() for t in _ddp_gather(raw)]
    losses = [float(t) for t in _ddp_gather(dice.detach().float().reshape(1))]
    numeric = all(math.isfinite(t) for t in (pre_delta, post_delta, *errors, *losses))
    dice_match = numeric and max(losses) - min(losses) <= 1e-6 if batch_dice else None
    valid = (numeric and all_finite and pre_delta > 0 and post_delta == 0
             and max(errors) <= 1e-5 and len(set(hashes)) == 1 and dice_match is not False)
    def number(x):
        return x if math.isfinite(x) else None
    return {"verified": valid, "verification_extra_step": 1, "sampled_buckets": len(keys),
            "sampled_gradient_elements": local.numel(), "prereduce_rank_l2_difference": number(pre_delta),
            "postreduce_rank_max_abs_difference": number(post_delta),
            "post_vs_independent_mean_relative_l2": [number(x) for x in errors],
            "tolerance_relative_l2": 1e-5, "postclip_full_gradient_sha256_by_rank": hashes,
            "parameters_with_grad": count, "gradient_elements_hashed": total,
            "all_full_gradients_finite": all_finite, "native_dice_loss_by_rank": [number(x) for x in losses],
            "global_batch_dice_agreement": dice_match}


def _ddp_worker(args):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    path = Path(args.worker_result)
    row = {"rank": args.rank, "world_size": 2, "local_batch": args.batch, "mode": args.mode,
           "backend": args.backend, "started_at": _stamp(), "pid": os.getpid()}
    try:
        dev, hw = _configure(args.device, args.cap)
        row["hardware"] = hw
        rendezvous = Path(args.ddp_store).resolve()
        if not rendezvous.is_relative_to((ROOT / "ddp").resolve()):
            raise ValueError("DDP FileStore must reside inside the dedicated data2 DDP run")
        dist.init_process_group("nccl", rank=args.rank, world_size=2, init_method=rendezvous.as_uri(),
                                device_id=dev, timeout=datetime.timedelta(minutes=15))
        row["process_group"] = {"backend": str(dist.get_backend()), "world_size": dist.get_world_size(),
                                "rank": dist.get_rank(), "rendezvous": "local FileStore"}
        if dist.get_world_size() != 2 or dist.get_rank() != args.rank or str(dist.get_backend()) != "nccl":
            raise RuntimeError("Unexpected distributed process group")
        from pilot_runner import CKPT, FROZEN_SHA
        base = load_s17(dev).train()
        for module in base.modules():
            for flag in ("grad_checkpointing", "gradient_checkpointing", "use_checkpoint"):
                if isinstance(getattr(module, flag, None), bool):
                    setattr(module, flag, False)
        row.update(frozen_checkpoint=str(CKPT), declared_checkpoint_sha256=FROZEN_SHA,
                   initial_param_sha256=_weight_hash(base), optimizer="fused AdamW", optimizer_lr=0.0,
                   gradient_clip=1.0, grad_scaler=False, activation_checkpointing=False)
        # Compile the native backbone with the same graph as the single-GPU cases.
        # DDP wraps it and the eager reducer communicates genuine gradient buckets.
        inner, cost = _make_net(base, args.mode)
        net = DistributedDataParallel(inner, device_ids=[dev.index], output_device=dev.index,
                                      gradient_as_bucket_view=True, broadcast_buffers=False,
                                      find_unused_parameters=True, bucket_cap_mb=25)
        row["compile_construct_s"] = cost
        row["ddp"] = "DDP over native compiled network, 25 MiB buckets, static buffers, unused-parameter search"
        torch.manual_seed(SEED + args.rank)
        torch.cuda.manual_seed(SEED + args.rank)
        state = {"group": dist.group.WORLD, "calls": 0, "bytes": 0, "capture": False,
                 "pre": {}, "post": {}}
        net.register_comm_hook(state, _ddp_hook)
        loss, config = _ddp_loss()
        row["dice_config"] = config
        step = _NativeStep(args, dev, net, base, loss.to(dev), True)
        source, row["loader"] = _ddp_loader(args, 2 + args.warmup + args.steps)
        first = next(source)
        row["first_execution"] = _timed_block(step, iter((first,)), 1, dev, True)
        del first
        if args.warmup:
            row["warmup"] = _timed_block(step, source, args.warmup, dev, True)
        before_calls, before_bytes = state["calls"], state["bytes"]
        torch.cuda.reset_peak_memory_stats(dev)
        with _Monitor(dev) as monitor:
            dist.barrier(device_ids=[dev.index])
            _sync(dev)
            row["sync_window_start_unix"] = time.time()
            row["sync_window_start_monotonic"] = time.monotonic()
            row["steady"] = _timed_block(step, source, args.steps, dev, True)
            dist.barrier(device_ids=[dev.index])
            _sync(dev)
            row["sync_window_end_monotonic"] = time.monotonic()
            row["sync_window_end_unix"] = time.time()
        row["telemetry"] = monitor.report()
        row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(dev)
        row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(dev)
        row["within_enforced_cap"] = row["peak_reserved_bytes"] <= hw["vram_cap"]["allocator_limit_bytes"]
        row["timed_gradient_bucket_allreduces"] = state["calls"] - before_calls
        row["timed_gradient_bucket_payload_bytes"] = state["bytes"] - before_bytes
        verify_batch = next(source)
        local_data = hashlib.sha256()
        for sample in verify_batch:
            local_data.update(memoryview(sample.contiguous().view(torch.uint8).numpy()))
        row["verification_input_sha256"] = local_data.hexdigest()
        native_dice = []
        def read_dice(mod, inputs, output):
            native_dice.append(output.detach().float().clone())
        handle = loss.dc.register_forward_hook(read_dice)
        state["capture"] = True
        try:
            row["verification_step"] = _timed_block(step, iter((verify_batch,)), 1, dev, True)
        finally:
            state["capture"] = False
            handle.remove()
        if len(native_dice) != 1:
            raise RuntimeError("Expected one native Dice value in the verification step")
        row["gradient_check"] = _ddp_grad_check(base, state, native_dice[0], config["batch_dice"], dev)
        row["final_param_sha256"] = _weight_hash(base)
        row["weights_unchanged"] = row["initial_param_sha256"] == row["final_param_sha256"]
        row["status"] = ("measured" if row["gradient_check"]["verified"] and row["weights_unchanged"]
                         and row["steady"]["finite_loss_and_grad_or_counts"] and row["within_enforced_cap"]
                         and row["timed_gradient_bucket_allreduces"] >= args.steps else "invalid")
    except Exception as exc:
        row["status"] = "oom" if _oom(exc) else "error"
        row["error"] = _error(exc)
        if torch.cuda.is_initialized():
            row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    finally:
        row["finished_at"] = _stamp()
        _save(path, row)
        if dist.is_initialized():
            dist.destroy_process_group()
    print("DDP rank", args.rank, "B", args.batch, row["status"],
          row.get("error", {}).get("message", ""), flush=True)
    return 0 if row["status"] == "measured" else 2


def _ddp_trial_summary(rows, batch):
    trial = {"local_batch": batch, "global_batch": batch * 2, "ranks": rows, "world_size": 2,
             "collective_backend": "nccl", "synchronous_gradient_allreduce": True,
             "status": "rank_failure"}
    if len(rows) != 2 or not all(r.get("status") == "measured" for r in rows):
        return trial
    hashes = {r.get("initial_param_sha256") for r in rows} | {r.get("final_param_sha256") for r in rows}
    inputs = [r.get("verification_input_sha256") for r in rows]
    ids = [set(r.get("loader", {}).get("patient_ids", [])) for r in rows]
    cards = [r.get("hardware", {}).get("uuid") for r in rows]
    patches = sum(r["steady"]["patches"] for r in rows)
    clock_name = ("monotonic" if all("sync_window_end_monotonic" in r and "sync_window_start_monotonic" in r
                                     for r in rows) else "unix")
    wall = max(r["sync_window_end_" + clock_name] for r in rows) - min(r["sync_window_start_" + clock_name] for r in rows)
    overlap = min(r["steady"]["end_unix"] for r in rows) - max(r["steady"]["start_unix"] for r in rows)
    checks = {"distinct_physical_cards": len(set(cards)) == 2 and all(cards),
              "ranks_0_and_1": {r.get("rank") for r in rows} == {0, 1},
              "separate_patient_sets": bool(ids[0] and ids[1]) and ids[0].isdisjoint(ids[1]),
              "distinct_real_input_sha256": len(set(inputs)) == 2 and all(inputs),
              "same_unchanged_s17": len(hashes) == 1 and None not in hashes and all(r["weights_unchanged"] for r in rows),
              "equal_per_rank_microsteps": rows[0]["steady"]["iterations"] == rows[1]["steady"]["iterations"],
              "global_patch_accounting": patches == 2 * batch * rows[0]["steady"]["iterations"],
              "nccl_gradients_verified": all(r.get("gradient_check", {}).get("verified") for r in rows)}
    trial.update(status="measured" if wall > 0 and overlap > 0 and all(checks.values()) else "invalid",
                 checks=checks, global_patches=patches, global_sync_wall_s=wall,
                 global_patches_per_s=patches / wall if wall > 0 else None,
                 steady_overlap_s=max(0.0, overlap),
                 window_definition="earliest post-start-barrier time to latest post-end-barrier time, same host",
                 window_clock=clock_name,
                 synchronized_optimizer_microsteps=rows[0]["steady"]["iterations"],
                 rank_uuids=cards, dice_config=rows[0]["dice_config"])
    return trial


def _ddp_stop_owned(procs):
    for proc in procs:
        if proc.poll() is None:
            proc.terminate()
    for proc in procs:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def _ddp_trial(args, directory, batch, mode, backend, visible):
    box = directory / f"local-b{batch}"
    box.mkdir()
    store_file = box / "nccl_filestore"
    outfiles = [box / f"rank-{i}.json" for i in range(2)]
    procs = []
    try:
        for rank, token in enumerate(visible):
            cmd = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "_ddp_worker",
                   "--device", "cuda:0", "--batch", str(batch), "--world", "2", "--rank", str(rank),
                   "--ddp-store", str(store_file), "--worker-result", str(outfiles[rank]), "--mode", mode,
                   "--backend", backend, "--cap", str(args.cap), "--steps", str(args.steps),
                   "--warmup", str(args.warmup), "--workers", str(args.workers), "--prefetch", str(args.prefetch)]
            if args.data_dir:
                cmd.extend(("--data-dir", args.data_dir))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=token, RANK=str(rank), LOCAL_RANK="0",
                       WORLD_SIZE="2", NCCL_SOCKET_IFNAME="=lo", NCCL_SOCKET_FAMILY="AF_INET",
                       NCCL_IB_DISABLE="1")
            env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
            procs.append(subprocess.Popen(cmd, env=env))
        first_failure = None
        while any(p.poll() is None for p in procs):
            if any(p.poll() not in (None, 0) for p in procs):
                first_failure = time.monotonic() if first_failure is None else first_failure
                if time.monotonic() - first_failure > 12:
                    _ddp_stop_owned(procs)
                    break
            time.sleep(0.2)
    finally:
        # Only child handles launched in this trial and its unique FileStore are owned here.
        _ddp_stop_owned(procs)
        store_file.unlink(missing_ok=True)
    rows = []
    for n, p in enumerate(procs):
        if outfiles[n].is_file():
            row = json.loads(outfiles[n].read_text())
        else:
            row = {"rank": n, "status": "worker_exit", "error": {"message": "NCCL rank exited before its result"}}
        row.update(exit_code=p.returncode, raw_json=str(outfiles[n]))
        rows.append(row)
    return _ddp_trial_summary(rows, batch)


def run_ddp(args):
    from pilot_runner import gpu_snapshot
    visible = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    snapshot = gpu_snapshot()
    mapped = [next((r["index"] for r in snapshot if str(r["index"]) == t or r["uuid"] == t), None) for t in visible]
    if len(visible) != 2 or set(mapped) != {0, 1}:
        raise ValueError("DDP requires the two explicitly visible physical A6000s cards, CUDA_VISIBLE_DEVICES=0,1")
    which = ([int(s) for s in args.ddp_batches.split(",")] if args.ddp_batches else [args.batch])
    if which not in ([4], [8], [4, 8]):
        raise ValueError("Pass --ddp-batches 4,8 or --batch 4/8; each value is a per-rank batch")
    mode = "default" if args.mode == "auto" else args.mode
    backend, src = _choose_backend(args.backend)
    directory, result = _start("ddp")
    result.update(collective="real NCCL DistributedDataParallel single model", backend=backend,
                  sdpa_selection=src, mode=mode, measured_local_batches=which,
                  requested_cap_fraction=args.cap, physical_cards_at_launch=snapshot,
                  physical_card_for_rank=mapped, steps=args.steps, warmup=args.warmup,
                  root_checkpoint_updates=0, optimizer_lr=0.0, epoch_training_runs=0,
                  measured_window_excludes="cold start, warmups, telemetry teardown and diagnostic gradient verification")
    _publish(directory, result)
    for batch in which:
        trial = _ddp_trial(args, directory, batch, mode, backend, visible)
        result["rows"].append(trial)
        valid = [r for r in result["rows"] if r["status"] == "measured"]
        if valid:
            best = max(valid, key=lambda r: r["global_patches_per_s"])
            result["selected"] = {k: best[k] for k in ("local_batch", "global_batch", "global_patches",
                                                       "global_sync_wall_s", "global_patches_per_s", "checks")}
            result["matched_policy"] = _matched_policy(best["global_batch"], args.base_lr)
            result["projected_training_s_15000"] = 15000 / best["global_patches_per_s"]
        _publish(directory, result)
        print("DDP local/global batch", batch, batch * 2, trial["status"], trial.get("global_patches_per_s"), flush=True)
    result["accepted"] = bool(result.get("selected"))
    result["all_requested_measured"] = all(r["status"] == "measured" for r in result["rows"])
    _publish(directory, result, True)
    return result


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("sdpa", "compile", "sweep", "recover", "probe", "dual", "ddp", "online", "fp8", "summary", "_worker", "_ddp_worker"))
    parser.add_argument("--ddp-batches", help="Per-rank DDP batches, 4, 8, or 4,8")
    parser.add_argument("--ddp-store", help=argparse.SUPPRESS)
    parser.add_argument("--source-run", help="Immutable prior physical GPU1 eight-batch sweep run ID for recover")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cap", type=float, default=0.90)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--batches", default="2,4,6,8,10,12,16,20")
    parser.add_argument("--dual-batches", help="Two local batch sizes for two independent arms")
    parser.add_argument("--backend", choices=("auto", *BACKENDS), default="auto")
    parser.add_argument("--mode", choices=("auto", "eager", *MODES), default="auto")
    parser.add_argument("--reps", type=int, default=5, help="SDPA timed repetitions")
    parser.add_argument("--steps", type=int, default=5, help="Measured real training microsteps per case")
    parser.add_argument("--warmup", type=int, default=1, help="Extra complete warmups after first call")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--prefetch", type=int, default=2)
    parser.add_argument("--data-dir")
    parser.add_argument("--val-iters", type=int, default=50)
    parser.add_argument("--final-val-seconds", type=float, help="Measured final validation wall time")
    parser.add_argument("--base-lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--worker-kind", choices=("train", "online"), default="train")
    parser.add_argument("--worker-result")
    parser.add_argument("--barrier-dir")
    return parser


def main():
    args = _parser().parse_args()
    if min(args.batch, args.reps, args.steps, args.val_iters, args.prefetch) < 1 or min(args.workers, args.warmup) < 0:
        raise ValueError("Invalid benchmark repetition, loader or batch setting")
    if args.phase == "sdpa":
        result = run_sdpa(args)
    elif args.phase == "ddp":
        result = run_ddp(args)
    elif args.phase == "_ddp_worker":
        return _ddp_worker(args)
    elif args.phase == "fp8":
        result = run_fp8(args)
    elif args.phase == "_worker":
        return run_worker(args)
    elif args.phase == "summary":
        result = run_summary(args)
    elif args.phase == "recover":
        result = run_recover(args)
    else:
        result = run_driver(args)
    print(json.dumps({"phase": args.phase, "status": result["status"], "run_id": result["run_id"],
                      "result": str(ROOT / result["phase"] / result["run_id"] / "result.json")}), flush=True)
    return 0 if result.get("accepted") else 2


if __name__ == "__main__":
    raise SystemExit(main())
