"""Train the KiTS23 E2-V2 backbone and the seed-17 Wave 3 convergence arms."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import random
import signal
import time
from typing import NamedTuple

from train_stream import (BATCH, CACHED_STEPS, LONG_STEPS, SEED, TARGET_CACHE_SHA,
                          FrozenTargets, cumulative_forced, training_stream)


ROOT = Path("/data2/primus-baseline/loop-v2")
OUT = ROOT / "stage3-iter2"
MIDPOINT = 9375
E2_INIT = ROOT / "stage3-clean/E2_Clean/aligned.safetensors"
S2A_INIT = ROOT / "stage2/S2a/aligned.safetensors"
E2_INIT_SHA = "30cfe777ea1bf8dea7b7f960da07a8273287f55ab3fc83115c1e247e8fe0f3ee"
S2A_INIT_SHA = "feadf9f51e36d9bec2eb4f293181bc0d8cb8c9088930a9339e5ba39bdd45678c"
PEAK_LR = 1e-4 * (BATCH / 2) ** .5
SCHEMA = "stage3-iter2-kits-supervised-v1"


class Run(NamedTuple):
    arm: str
    horizon: int
    first: int
    last: int
    train_json: str
    checkpoint: str


RUNS = {
    "e2_v2_train": Run("E2_V2", CACHED_STEPS, 1, CACHED_STEPS,
                       "E2_V2/train.json", "E2_V2/backbone_final.pt"),
    "wave3_e2_v2_75ep": Run("E2_V2", LONG_STEPS, 1, MIDPOINT,
                           "Wave3/E2_V2_75ep_train.json", "Wave3/E2_V2_75ep.pt"),
    "wave3_e2_v2_150ep": Run("E2_V2", LONG_STEPS, MIDPOINT + 1, LONG_STEPS,
                            "Wave3/E2_V2_train.json", "Wave3/E2_V2_150ep.pt"),
    "wave3_s2a_150ep": Run("S2a", LONG_STEPS, 1, LONG_STEPS,
                          "Wave3/S2a_0.1A_train.json", "Wave3/S2a_0.1A_150ep.pt"),
}


def learning_rate(step, horizon):
    warmup = horizon // 10
    if step <= warmup:
        return PEAK_LR * (step / warmup)
    return PEAK_LR * ((horizon - step + 1) / (horizon - warmup + 1)) ** .9


def initial_student(arm, device):
    import torch
    from safetensors import safe_open
    import e1_models
    import e1_train as e1
    from models_iter2 import ElasticLoopV2

    source, sha = (E2_INIT, E2_INIT_SHA) if arm == "E2_V2" else (S2A_INIT, S2A_INIT_SHA)
    if e1.file_sha(source) != sha:
        raise ValueError(f"Wrong Stage-I checkpoint for {arm}: {source}")
    torch.manual_seed(SEED)
    if arm == "E2_V2":
        student = ElasticLoopV2(e1_models.official())
        if len(student.bridges):
            raise ValueError("Expected the bridge-free Stage-I architecture")
        state = student.state_dict()
        backbone = {name for name in state if not name.startswith("gate.")}
        with safe_open(str(source), framework="pt", device="cpu") as checkpoint:
            keys = set(checkpoint.keys())
            old_gate = {name for name in keys if name.startswith("gate.")}
            if old_gate != {"gate.weight", "gate.bias"} or keys - old_gate != backbone:
                raise ValueError("Stage-I non-gate keys do not exactly match E2-V2")
            for name in sorted(backbone):
                value = checkpoint.get_tensor(name)
                if value.shape != state[name].shape or value.dtype != state[name].dtype:
                    raise ValueError(f"Stage-I parameter shape or dtype mismatch at {name}")
                state[name] = value
        student.load_state_dict(state, strict=True)
        student.requires_grad_(True)
        student.gate.requires_grad_(False)
        load_info = {"loaded_non_gate_tensors": len(backbone), "discarded_old_gate_keys": sorted(old_gate),
                     "fresh_gate_keys": sorted(set(state) - backbone), "decoder": "loaded from Stage-I v2 Clean"}
    else:
        student = e1_models.Dense(e1_models.official(), "S2a")
        # The historical S2a alignment is encoder-only. Its audited loader checks
        # every encoder key, tensor shape/dtype and alignment metadata before loading.
        e1_models._load_encoder(student, "S2a", source, "S2a")
        student.requires_grad_(True)
        load_info = {"loaded_encoder_tensors": len(e1_models.encoder_state(student)),
                     "decoder": "original seed-17 COLIPRI initialization, excluded by S2a alignment"}
    student = student.to(device).train()
    if any(getattr(p, "_backward_hooks", None) for p in student.parameters()) or any(
            m._backward_hooks or m._backward_pre_hooks for m in student.modules()):
        raise ValueError(f"Unexpected backward hook on {arm}")
    return student, {"source": str(source), "sha256": sha, **load_info}


def joint_forward(student, head, arm):
    if arm == "E2_V2":
        def joint(ct):
            (h6, h10, h14), rope, grid = student.cycle_states(ct)
            z16 = student.exit_tokens(h14, rope)
            y16 = student.decode(z16, grid)
            y12 = student.decode(student.exit_tokens(h10, rope), grid)
            y8 = student.decode(student.exit_tokens(h6, rope), grid)
            return (y16, y12, y8), head(z16)[0]
    else:
        def joint(ct):
            y8, tokens = student.forward_joint(ct)
            return (y8,), head(tokens)[0]
    return joint


def rng_state(device):
    import numpy as np
    import torch

    key, values, position, has_gaussian, cached = np.random.get_state()
    return {"python": random.getstate(), "numpy": [key, values.tolist(), position, has_gaussian, cached],
            "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state(device)}


def restore_rng(state, device):
    import numpy as np
    import torch

    random.setstate(state["python"])
    key, values, position, has_gaussian, cached = state["numpy"]
    np.random.set_state((key, np.asarray(values, dtype=np.uint32), position, has_gaussian, cached))
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state(state["torch_cuda"], device=device)


def restore_midpoint(run, student, optimizer, cache, observed, stream, source, device):
    import torch
    import e1_train as e1

    mid = RUNS["wave3_e2_v2_75ep"]
    path = OUT / mid.checkpoint
    receipt = json.loads((OUT / mid.train_json).read_text())
    if (receipt["status"] != "complete" or receipt["steps"] != MIDPOINT or receipt["phase"] != "wave3_e2_v2_75ep"
            or receipt["checkpoint_sha256"] != e1.file_sha(path)):
        raise ValueError("Cannot resume without the verified 9,375-step E2-V2 checkpoint")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    expected = {"schema": SCHEMA, "arm": run.arm, "steps": MIDPOINT, "seed": SEED, "horizon": run.horizon,
                "sample_stream_sha256": stream["sample_stream_sha256"], "source_sha256": source["sha256"]}
    if any(saved.get(k) != value for k, value in expected.items()):
        raise ValueError("Wave 3 resume checkpoint has a different run, stream, or initialization")
    student.load_state_dict(saved["model"], strict=True)
    adam = saved["optimizer"]
    if not adam["state"] or any(int(entry["step"].item()) != MIDPOINT for entry in adam["state"].values()):
        raise ValueError("Incomplete midpoint AdamW moments or update counters")
    optimizer.load_state_dict(adam)
    cache.hits, cache.computed = saved["readonly_hits"], saved["online_teacher_steps"]
    observed.update(saved["observed_foreground"])
    if (cache.hits, cache.computed, observed["patches"], observed["requested_slots"]) != (
            CACHED_STEPS, MIDPOINT - CACHED_STEPS, MIDPOINT * BATCH, cumulative_forced(MIDPOINT)):
        raise ValueError("Midpoint teacher/crop counters disagree with the optimizer step")
    restore_rng(saved["rng"], device)
    return {"checkpoint": str(path), "sha256": receipt["checkpoint_sha256"], "steps": MIDPOINT,
            "optimizer": "restored fused AdamW moments and step", "rng": ["Python", "NumPy", "torch CPU", "CUDA"]}


def save_checkpoint(run, student, optimizer, cache, observed, stream, source, device):
    import torch
    import e1_train as e1

    path = OUT / run.checkpoint
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    state = {"schema": SCHEMA, "arm": run.arm, "model": {k: v.detach().cpu() for k, v in student.state_dict().items()},
             "steps": run.last, "horizon": run.horizon, "seed": SEED, "train_patches": BATCH * run.last,
             "sample_stream_sha256": stream["sample_stream_sha256"], "prefix_stream_sha256": stream["prefix_stream_sha256"],
             "source_sha256": source["sha256"], "shared_core_grad_divisor": 1, "readonly_hits": cache.hits,
             "online_teacher_steps": cache.computed, "observed_foreground": observed}
    if run.last == MIDPOINT:
        state.update(optimizer=optimizer.state_dict(), rng=rng_state(device))
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return str(path), e1.file_sha(path)


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}, separators=(",", ":"), allow_nan=False), flush=True)


def train(phase, workers, report, started):
    import torch
    import torch.nn.functional as F
    from torch._inductor import config
    import align
    import augmentation
    import blackwell_opt as ops
    import e1_train as e1
    import train as stage1
    import train_clean as clean

    run = RUNS[phase]
    config_keys = {k: v for k, v in config.get_config_copy().items()
                   if k.split(".")[-1] in ("mix_order_reduction", "mix_order_reductions")}
    if len(config_keys) != 1 or next(iter(config_keys.values())) is not False:
        raise RuntimeError(f"Expected mixed-order reduction disabled: {config_keys}")
    device, hardware = clean.training_device()
    loader, stream, data, prefix_meta = training_stream(run.horizon, run.first, run.last, workers)
    observed = stage1.empty_observation()
    batch_iter = stage1.checked_stream(loader, observed)
    student, source = initial_student(run.arm, device)
    head = align.SemanticHead(device).eval().requires_grad_(False)
    cache = FrozenTargets(device, head, data, prefix_meta, OUT)
    gate = getattr(student, "gate", None)
    gate_params = tuple(gate.parameters()) if gate is not None else ()
    params = [p for p in student.parameters() if p.requires_grad]
    if set(params).intersection(gate_params) or any(p.requires_grad for p in gate_params):
        raise ValueError("The gate entered the trainable backbone")
    core = tuple((student.core if gate is not None else student.net.eva.blocks[2:6]).parameters())
    optimizer = torch.optim.AdamW(params, lr=PEAK_LR, betas=(.9, .98), weight_decay=.05, fused=True)
    criterion, dice_config = ops._region_loss()
    criterion = criterion.to(device)
    forward = torch.compile(joint_forward(student, head, run.arm), mode="default", dynamic=False)
    if run.first != 1:
        report["resumed_from"] = restore_midpoint(run, student, optimizer, cache, observed, stream, source, device)
    exits = ("L16", "L12", "L8") if gate is not None else ("L8",)
    weights = (1., .25, .20) if gate is not None else (1.,)
    names = ("objective", *["segmentation_" + depth for depth in exits], "one_minus_cos_attn",
             "backbone_preclip_norm", "clip_trigger_fraction")
    stats = torch.zeros(len(names), dtype=torch.float64, device=device)
    report.update(device=hardware, source_alignment=source["source"], source_alignment_sha256=source["sha256"],
                  initialization=source, stream=stream, sample_stream_sha256=stream["sample_stream_sha256"],
                  anchor_cache_tag=TARGET_CACHE_SHA, anchor_cache_readonly=str(cache.directory),
                  anchor_cache_provenance=cache.meta, shared_core_grad_divisor=1, mix_order_reduction=False,
                  inductor_config=config_keys, gate_parameters=sum(p.numel() for p in gate_params),
                  gate_trainable_parameters=0, gate_parameters_in_clip=0, backward_hooks=0,
                  backbone_parameters=sum(p.numel() for p in params), segmentation=dice_config,
                  loss_weights={**dict(zip(exits, weights)), "attention_anchor": .10},
                  schedule={"updates": run.horizon, "warmup": run.horizon // 10, "lr_peak": PEAK_LR,
                            "poly_exponent": .9, "batch": BATCH, "optimizer": "fused AdamW", "betas": [.9, .98],
                            "weight_decay": .05, "clip_norm": 1., "precision": "BF16 autocast, FlashAttention"},
                  steps=run.first - 1, intervals=[])
    report_path = OUT / run.train_json
    e1.json_atomic(report_path, report)
    emit("KITS_TRAIN_READY", phase=phase, first=run.first, last=run.last, horizon=run.horizon,
         stream=stream["sample_stream_sha256"], prefix=stream["prefix_stream_sha256"], source=source["sha256"],
         physical_gpu=hardware["physical_gpu"], init_seconds=time.monotonic() - started)
    torch.cuda.reset_peak_memory_stats(device)
    since, count = time.monotonic(), 0
    for step in range(run.first, run.last + 1):
        offset = (step - run.first) * BATCH
        rows = loader.dataset.plan[offset:offset + BATCH]
        ct, seg = stage1.gpu_batch(next(batch_iter), BATCH, device)
        with torch.no_grad():
            ct, seg = augmentation.augment(ct, seg, step, 0, base_seed=SEED)
        truth = ops._targets(seg)
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = learning_rate(step, run.horizon)
        torch.compiler.cudagraph_mark_step_begin()
        with ops.sdpa_context("FLASH_ATTENTION"):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                reference = cache(ct, rows, step)
                torch.manual_seed(SEED + step)
                predictions, attention = forward(ct)
                terms = [criterion(pred, truth) for pred in predictions]
                anchor = (1 - F.cosine_similarity(attention.float(), reference.float(), dim=-1)).mean()
                loss = terms[0]
                for weight, term in zip(weights[1:], terms[1:]):
                    loss = loss + weight * term
                loss = loss + .10 * anchor
            loss.backward()
        first_in_segment = step == run.first
        if first_in_segment:
            core_norm = clean.group_norm([p.grad.detach() for p in core if p.grad is not None]).item()
            decoder_norm = clean.group_norm([p.grad.detach() for p in student.up_projection.parameters()
                                             if p.grad is not None]).item()
            if core_norm <= 0 or decoder_norm <= 0 or any(p.grad is not None for p in (*gate_params, *head.parameters())):
                raise ValueError("Invalid first-step backbone, decoder, gate, or semantic head gradient")
        norm = torch.nn.utils.clip_grad_norm_(params, 1., foreach=True)
        torch._assert_async(torch.isfinite(loss.detach()) & torch.isfinite(norm), "Nonfinite KiTS loss or gradient")
        optimizer.step()
        values = [loss.detach(), *(term.detach() for term in terms), anchor.detach(), norm, (norm > 1.).float()]
        stats.add_(torch.stack(values).double())
        count += 1
        # Drop prior full 3-D predictions before allocating next batch's model outputs.
        del predictions, terms, attention, loss, anchor, reference, values, truth, seg, ct
        if first_in_segment or step == CACHED_STEPS + 1 or step % 25 == 0 or step == run.last:
            metrics = dict(zip(names, (stats / count).tolist()))
            now = time.monotonic()
            row = {"through_step": step, "updates": count, **metrics, "lr": optimizer.param_groups[0]["lr"],
                   "seconds_per_update": (now - since) / count, "wall_seconds": now - started,
                   "readonly_hits": cache.hits, "online_teacher_steps": cache.computed}
            if count > 1 and (run.horizon == CACHED_STEPS or step > CACHED_STEPS):
                row["estimated_remaining_segment_seconds"] = (run.last - step) * row["seconds_per_update"]
            if run.horizon == CACHED_STEPS:
                row["remaining_wall_budget_seconds"] = max(0., 3600 - row["wall_seconds"])
            if step == CACHED_STEPS + 1:
                row.update(teacher_source="online frozen official CRM", augmentation_step=step,
                           post_lookup_rng_seed=SEED + step, first_online_batch_sha256=e1.signature(rows))
            if first_in_segment:
                row.update(preclip_core_norm=core_norm, preclip_decoder_norm=decoder_norm,
                           gate_parameters_with_grad=0, gate_parameters_in_clip=0,
                           shared_core_grad_divisor=1, single_pass_supervised_exits=list(exits),
                           augmentation_step=step, post_lookup_rng_seed=SEED + step,
                           first_batch_cases=[r["case"] for r in rows], first_batch_sha256=e1.signature(rows),
                           teacher_source="readonly E1" if step <= CACHED_STEPS else "online frozen official CRM",
                           allocated_peak_bytes=torch.cuda.max_memory_allocated(device), mix_order_reduction=False)
            report["intervals"].append(row)
            report.update(steps=step, train_patches=BATCH * step, observed_foreground=observed,
                          anchor_cache={"verified_e1_hits": cache.hits, "computed_on_exact_augmented_input": cache.computed},
                          wall_seconds=now - started)
            e1.json_atomic(report_path, report)
            emit("KITS_TRAIN_STEP", phase=phase, step=step, horizon=run.horizon, **row)
            stats.zero_()
            since, count = now, 0
    required = cumulative_forced(run.last)
    if (observed["patches"], observed["requested_slots"], sum(observed["actual_by_class"].values()),
            cache.hits, cache.computed) != (BATCH * run.last, required, required, min(CACHED_STEPS, run.last),
                                             max(0, run.last - CACHED_STEPS)):
        raise ValueError("Training ended with inconsistent actual crops or teacher counters")
    torch.cuda.synchronize(device)
    checkpoint, sha = save_checkpoint(run, student, optimizer, cache, observed, stream, source, device)
    report.update(status="complete", checkpoint=checkpoint, checkpoint_sha256=sha, finished_utc=e1.utc(),
                  peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device),
                  peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device), wall_seconds=time.monotonic() - started)
    e1.json_atomic(report_path, report)
    emit("KITS_TRAIN_COMPLETE", phase=phase, checkpoint=checkpoint, sha256=sha, step=run.last,
         readonly_hits=cache.hits, online_teacher_steps=cache.computed, wall_seconds=report["wall_seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=tuple(RUNS))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("workers must be nonnegative")
    from iter2_runtime import bootstrap
    bootstrap()
    import e1_train as e1

    run = RUNS[args.phase]
    path = OUT / run.train_json
    path.parent.mkdir(parents=True, exist_ok=True)
    locks = OUT / "cache" / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / (args.phase + ".lock")).open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.is_file():
            previous = json.loads(path.read_text())
            if previous.get("status") == "complete":
                if (previous["phase"] != args.phase or previous["steps"] != run.last
                        or previous["checkpoint_sha256"] != e1.file_sha(OUT / run.checkpoint)):
                    raise ValueError("Published training receipt disagrees with its checkpoint")
                emit("KITS_TRAIN_ALREADY_COMPLETE", phase=args.phase, checkpoint=previous["checkpoint"])
                return
        started = time.monotonic()
        report = {"phase": args.phase, "arm": run.arm, "seed": SEED, "status": "running", "started_utc": e1.utc(),
                  "steps": run.first - 1, "segment_first": run.first, "segment_last": run.last,
                  "wall_limit_seconds": 3600 if run.horizon == CACHED_STEPS else None}
        e1.json_atomic(path, report)
        emit("KITS_TRAIN_START", **report)
        if run.horizon == CACHED_STEPS:
            def timeout(_signal, _frame):
                raise TimeoutError("e2_v2_train exhausted its 3,600-second wall-clock cap")

            signal.signal(signal.SIGALRM, timeout)
            signal.alarm(3600)
        try:
            train(args.phase, args.workers, report, started)
        except BaseException as exc:
            report.update(status="failed", error=f"{type(exc).__name__}: {exc}", stopped_utc=e1.utc(),
                          wall_seconds=time.monotonic() - started)
            e1.json_atomic(path, report)
            raise
        finally:
            signal.alarm(0)


if __name__ == "__main__":
    main()
