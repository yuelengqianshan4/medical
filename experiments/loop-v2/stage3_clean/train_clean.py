"""Stage-3 multi-exit alignment and matched KiTS23 training. Run each phase in one queue job."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
LOOP = HERE.parent
ROOT = Path("/data2/primus-baseline/loop-v2")
OUT = ROOT / "stage3-clean"
SEED, BATCH, UPDATES = 17, 4, 3750
STREAM_ID = "845c706be74ca9420651bae51a7909abb72af60830bb70b8dcef2cdf5471df0f"
CACHE_ID = "27f4533e6b94bd1586d85c7a440a074296459c80435b831d0e0e600673a3fd15"
OVERSAMPLE_FOREGROUND_PERCENT = 0.33
for source in (LOOP / "stage2", LOOP / "stage1", LOOP / "infra", LOOP):
    if str(source) not in sys.path:
        sys.path.append(str(source))


def environment():
    import pilot_runner
    pilot_runner.CACHE = OUT / "cache"
    pilot_runner.BENCH = OUT / "infra"
    pilot_runner.setup_env()


@contextmanager
def mixed_order_off():
    from torch._inductor import config
    keys = [key for key in config.get_config_copy()
            if key.split(".")[-1] in ("mix_order_reduction", "mix_order_reductions")]
    if len(keys) != 1:
        raise RuntimeError(f"Expected one Inductor mixed order reduction setting, got {keys}")
    with config.patch({keys[0]: False}):
        if config.get_config_copy()[keys[0]] is not False:
            raise RuntimeError("Inductor mixed order reduction is active")
        yield keys[0]


def streams(train_workers, val_workers):
    import augmentation
    import e1_train as e1
    import train as stage1
    from data_stage import stage_status
    data = stage_status()
    path = Path(data["data_dir"]).resolve()
    if not data.get("staged") or not path.is_relative_to("/dev/shm/loop_v2_kits23"):
        raise RuntimeError(f"Original RAM-staged KiTS23 fold unavailable: {path}")
    train = e1.make_loader(path, "train", train_workers, stage1)
    val = e1.make_loader(path, "val", val_workers, stage1)
    tr_meta, va_meta = train[3], val[3]
    aug_sha = e1.file_sha(augmentation.__file__)
    signature = e1.signature([e1.PROTOCOL, data["source_inventory_sha256"],
                              tr_meta["plan_sha256"], va_meta["plan_sha256"], aug_sha])
    registered = json.loads((e1.STAGE2_ROOT / "e1_sample_stream.json").read_text())
    if signature != STREAM_ID or signature != registered["signature"]:
        raise ValueError(f"KiTS23 E1 sample stream mismatch: {signature}")
    if tr_meta["requested_fraction"] != OVERSAMPLE_FOREGROUND_PERCENT:
        raise ValueError("Expected 33% forced foreground slots")
    return train, val, data, signature


def make_cache(device, data, tr_meta, head, out):
    """The CPU verifier reconstructs every original key without identifying a live CUDA device."""
    import torch
    import triton
    import align
    import augmentation
    import e1_models
    import e1_train as e1
    import e2_train
    import stage0_symbasis as foundation
    reference = ROOT / "stage3-s1c-train" / "S1c" / "train.json"
    provenance = json.loads(reference.read_text())["anchor_cache_provenance"]
    if e1.signature(provenance) != CACHE_ID:
        raise ValueError("The historical augmented teacher cache provenance has changed")
    current = {"data_identity": data["source_inventory_sha256"],
               "data_manifest_sha256": data["manifest_sha256"], "plan_sha256": tr_meta["plan_sha256"],
               "augmentation_sha256": e1.file_sha(augmentation.__file__),
               "foundation_sha256": e1.file_sha(foundation.WEIGHTS),
               "foundation_revision": foundation.REV, "seed": SEED, "batch": BATCH,
               "torch": str(torch.__version__), "cuda": torch.version.cuda, "triton": str(triton.__version__),
               "foundation_loader_sha256": e1.file_sha(foundation.__file__),
               "encoder_code_sha256": e1.file_sha(e1_models.__file__), "pooler_code_sha256": e1.file_sha(align.__file__)}
    if device.type == "cuda":
        current["gpu_model"] = torch.cuda.get_device_name(device)
    for field, value in current.items():
        if provenance[field] != value:
            raise ValueError(f"Teacher cache provenance mismatch at {field}: {value}")
    # Inherit the validated read-through and atomic online-fallback implementations without
    # invoking the historical constructor, which would create its writable stage2/E2 store.
    class CleanCache(e2_train.AnchorCache):
        def __init__(self):
            self.torch, self.dev, self.head = torch, device, head
            self.teacher = None
            self.hits = self.misses = self.e1_hits = self.e1_rejected = 0
            self.meta = provenance
            self.readonly = e1.STAGE2_ROOT / "cache" / "e1_train_targets" / CACHE_ID
            self.directory = out / "teacher_fallback" / CACHE_ID
            if device.type == "cuda":
                self.directory.mkdir(parents=True, exist_ok=True)

    return CleanCache()


def teacher_then_seed(lookup, x, rows, step):
    import torch
    reference = lookup(x, rows, step)
    torch.manual_seed(SEED + step)
    return reference


def cpu_stream_test():
    """Rebuild both real crop plans, open the exact 3,750 archived tensors, and check student RNG."""
    environment()
    import torch
    import e1_train as e1
    if torch.cuda.is_available():
        raise RuntimeError('CPU verification requires CUDA_VISIBLE_DEVICES=""')
    with mixed_order_off() as config_key:
        train, val, data, signature = streams(0, 0)
        plan = train[0].dataset.plan
        cache = make_cache(torch.device("cpu"), data, train[3], None, OUT)
        forced, key_digest = 0, hashlib.sha256()

        def verify_lookup(x, rows, step):
            key = e1.signature({"meta": cache.meta, "step": step, "rows": rows})
            entry = cache.readonly / f"{step:04d}-{key}.pt"
            if not entry.is_file():
                raise FileNotFoundError(f"Missing read-only cache key {entry}")
            key_digest.update(bytes.fromhex(key))
            tensor = cache.target(x, rows, step)
            # A miss in training may initialize a teacher and disturb the RNG. Force the
            # disturbance on CPU so a reseed placed before cache.target fails this test.
            torch.rand(4)
            return tensor

        with torch.random.fork_rng(devices=[]):
            generator = torch.Generator()
            for step in range(1, UPDATES + 1):
                rows = plan[(step - 1) * BATCH:step * BATCH]
                required = (132 * step + 50) // 100 - (132 * (step - 1) + 50) // 100
                actual = sum(row["force_requested"] for row in rows)
                if actual != required or any(row["force_requested"] != (row["force_class"] is not None) for row in rows):
                    raise ValueError(f"Foreground policy differs at step {step}")
                forced += actual
                teacher_then_seed(verify_lookup, None, rows, step)
                expected = torch.rand(4, generator=generator.manual_seed(SEED + step))
                if not torch.equal(torch.rand(4), expected):
                    raise ValueError(f"Post-lookup student RNG mismatch at step {step}")
        if (cache.e1_hits, cache.e1_rejected, cache.misses, forced) != (3750, 0, 0, 4950):
            raise ValueError("Historical read-through cache or foreground quota incomplete")
        return {"passed": True, "stream_sha256": signature, "cache_tag": CACHE_ID,
                "cache_directory": str(cache.readonly), "cache_hits": cache.e1_hits,
                "rejected": cache.e1_rejected, "online_teacher_computations": cache.misses,
                "keys_sha256": key_digest.hexdigest(), "train_plan_sha256": train[3]["plan_sha256"],
                "online_plan_sha256": val[3]["plan_sha256"], "steps": UPDATES, "training_crops": len(plan),
                "forced_foreground": forced, "oversample_foreground_percent": OVERSAMPLE_FOREGROUND_PERCENT,
                "post_lookup_rng_steps_verified": UPDATES, "rng_policy": "torch.manual_seed(17 + one_based_step)",
                "inductor_key": config_key, "mix_order_reduction": False}


def training_device():
    import numpy as np
    import torch
    import e1_train as e1
    random.seed(SEED)
    np.random.seed(SEED)
    return e1.device_setup(torch, SimpleNamespace(physical=e1._physical_gpu()))


def align_student(directory, bridges, workers, config_key):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from safetensors.torch import save_file
    import align as old
    import e1_models
    import e1_train as e1
    from clean_models import build_clean
    from data_stage import _queue_budget, _worker_init, resolve_data_dir

    start = time.monotonic()
    device, hardware = training_device()
    torch.backends.cudnn.benchmark = True
    cases = old.fold_cases()
    data_dir = Path(resolve_data_dir()).resolve()
    if not data_dir.is_relative_to("/dev/shm/loop_v2_kits23"):
        raise RuntimeError("Unlabeled alignment requires the original staged KiTS23 fold")
    data = old.UnlabeledCT(data_dir, cases, 0, 1)
    if len(data) != 16_000:
        raise ValueError("The unlabeled fold has an unexpected crop count")
    queue = _queue_budget(BATCH, workers, 1)
    options = {"multiprocessing_context": "spawn", "prefetch_factor": queue["prefetch_factor"],
               "worker_init_fn": _worker_init} if workers else {}
    loader = torch.utils.data.DataLoader(data, batch_size=BATCH, num_workers=workers, pin_memory=True,
                shuffle=False, generator=torch.Generator().manual_seed(SEED), **options)
    stream = iter(loader)
    student = build_clean(bridges).to(device).train()
    student.up_projection.requires_grad_(False)
    head = old.SemanticHead(device).eval().requires_grad_(False)
    native = e1_models.official().to(device=device, dtype=torch.bfloat16)
    norm_eps = native.eva.blocks[13].norm1.eps
    teacher = old.Teacher(native, head)

    def teacher_targets(ct):
        _, _, h14, z, attn, proj = teacher(ct)
        return h14, z, attn, proj

    def objective(ct, teacher_h14, teacher_z, teacher_attn):
        states, rope, _ = student.cycle_states(ct)
        terms = []
        for state in states:
            z = student.exit_tokens(state, rope)
            attn, _ = head(z)
            terms.append(1 - F.cosine_similarity(z.float(), teacher_z.float(), dim=-1).mean())
            terms.append(1 - F.cosine_similarity(attn.float(), teacher_attn.float(), dim=-1).mean())
        shape = (states[-1].shape[-1],)
        h14 = F.layer_norm(states[-1].float(), shape, eps=norm_eps)
        target = F.layer_norm(teacher_h14.float(), shape, eps=norm_eps)
        terms.append(0.2 * F.mse_loss(h14, target))
        values = torch.stack(terms)
        return values.sum(), values.detach()

    def blind_metrics(ct, ref_attn, ref_proj):
        states, rope, _ = student.cycle_states(ct)
        scores = []
        for state in states:
            attn, proj = head(student.exit_tokens(state, rope))
            scores.append(torch.stack((F.cosine_similarity(attn.float(), ref_attn.float(), dim=-1),
                                       F.cosine_similarity(proj.float(), ref_proj.float(), dim=-1)), dim=-1))
        return torch.stack(scores, dim=1)

    targets = torch.compile(teacher_targets, mode="default", fullgraph=True, dynamic=False)
    train_fn = torch.compile(objective, mode="default", fullgraph=True, dynamic=False)
    # Eight monitoring crops in microbatches only at the initial and final checkpoints.
    # Eager inference avoids spending an extra compiler pass on this 16-crop diagnostic.
    records, images = old.blind_images(data_dir, set(cases), device)
    params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4, betas=(.9, .98), weight_decay=.05, fused=True)
    phase_path = directory / "align.json"
    checkpoint = directory / "aligned.safetensors"
    report = {"status": "running", "arm": directory.name, "started_utc": e1.utc(),
              "optimizer_step": 0, "global_batch": 16, "microbatch": BATCH, "accumulation": 4,
              "seed": SEED, "case_count": len(cases), "crop_order_sha256": hashlib.sha256(
                  np.ascontiguousarray(data.order, dtype="<i8").tobytes()).hexdigest(),
              "device": hardware, "precision": "BF16 autocast, FlashAttention", "optimizer": "AdamW",
              "lr": 1e-4, "betas": [.9, .98], "weight_decay": .05, "clip_norm": 1.,
              "mix_order_reduction": False, "inductor_key": config_key, "use_cycle_bridges": bridges,
              "supervision": "unlabeled CT, three post-Coda final-token and attention-pool cosines, 0.2 normalized pre-Coda T13 MSE",
              "blind_cases": records, "blind_scope": "Eight original Stage-0 monitoring crops on training patients",
              "milestones": {}, "progress": []}
    names = ("L8_dense", "L8_pool", "L12_dense", "L12_pool", "L16_dense", "L16_pool", "weighted_T13_MSE")
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            blind_refs = [teacher_targets(ct)[2:] for ct in images.split(BATCH)]

        def evaluate(step):
            student.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                values = torch.cat([blind_metrics(ct, *ref) for ct, ref in zip(images.split(BATCH), blind_refs)])
            if not torch.isfinite(values).all():
                raise FloatingPointError("Nonfinite alignment monitor score")
            means = values.mean(0).tolist()
            report["milestones"][str(step)] = {f"L{depth}": {"cos_attn": row[0], "cos_proj": row[1]}
                                                for depth, row in zip((8, 12, 16), means)}
            student.train()
            e1.json_atomic(phase_path, report)

        evaluate(0)
        sums = torch.zeros(len(names), device=device)
        for step in range(1, 1001):
            optimizer.zero_grad(set_to_none=True)
            for _ in range(4):
                ct = next(stream).to(device, non_blocking=True)
                torch.compiler.cudagraph_mark_step_begin()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    with torch.no_grad():
                        teacher_h14, teacher_z, teacher_attn, _ = targets(ct)
                    loss, terms = train_fn(ct, teacher_h14, teacher_z, teacher_attn)
                (loss / 4).backward()
                sums.add_(terms / 4)
                del loss, terms, teacher_h14, teacher_z, teacher_attn, ct
            norm = torch.nn.utils.clip_grad_norm_(params, 1., foreach=True)
            torch._assert_async(torch.isfinite(norm), "Nonfinite alignment gradient norm")
            optimizer.step()
            if step % 25 == 0:
                row = dict(zip(names, (sums / 25).tolist()))
                row.update(step=step, seconds=time.monotonic() - start)
                report["optimizer_step"] = step
                report["progress"].append(row)
                e1.json_atomic(phase_path, report)
                print(f"ALIGN {step}/1000 {row}", flush=True)
                sums.zero_()
        evaluate(1000)
    state = {k: v.detach().to(device="cpu", copy=True).contiguous() for k, v in student.state_dict().items()}
    temp = checkpoint.with_suffix(f".{os.getpid()}.tmp")
    save_file(state, str(temp), metadata={"architecture": directory.name, "steps": "1000", "seed": "17",
              "global_batch": "16", "decoder": "full state; original seed-17 decoder untouched during alignment"})
    os.replace(temp, checkpoint)
    report.update(status="complete", images_seen=16_000, steps=1000, checkpoint=str(checkpoint),
                  checkpoint_sha256=e1.file_sha(checkpoint), wall_seconds=time.monotonic()-start)
    e1.json_atomic(phase_path, report)


def gate_objective(gate_logits, shallow_logits, truth, delta, fg_steps):
    """Build detached FP32 per-window Dice+BCE labels and update the foreground-step EMA."""
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        logits = shallow_logits.detach().float()
        flags = truth.flatten(1).any(dim=1).float()
        count = flags.sum()
        prob = logits.sigmoid()
        target = truth.float()
        axes = tuple(range(2, logits.ndim))
        intersect = (prob * target).sum(axes)
        denominator = prob.sum(axes) + target.sum(axes)
        negative_dice = -((2 * intersect + 1e-5) / (denominator + 1e-5)).mean(1)
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none").flatten(1).mean(1)
        window_losses = negative_dice + bce
        current = (window_losses * flags).sum() / count.clamp_min(1)
        updated = torch.where(fg_steps == 0, current, .98 * delta + .02 * current)
        next_delta = torch.where(count > 0, updated, delta)
        hard = (window_losses > next_delta).float()
        enabled = (fg_steps >= 100).float()
        next_fg_steps = fg_steps + (count > 0).long()
    loss_fg = F.binary_cross_entropy_with_logits(gate_logits[:, 0].float(), flags)
    loss_hard = F.binary_cross_entropy_with_logits(gate_logits[:, 1].float(), hard, reduction="none")
    return loss_fg + enabled * (loss_hard * flags).sum() / count.clamp_min(1), next_delta, next_fg_steps


def group_norm(grads):
    import torch
    return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))


def supervise(directory, arm_b, bridges, workers, val_workers, config_key):
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
    import align as old
    import augmentation
    import blackwell_opt as ops
    import e1_train as e1
    import e2_train
    import train as stage1
    from clean_models import build_arm_b, build_clean, S2A_ALIGNED

    started = time.monotonic()
    device, hardware = training_device()
    train, val, data, signature = streams(workers, val_workers)
    tr, train_it, train_obs, tr_meta = train
    _, val_it, val_obs, va_meta = val
    if arm_b:
        source = S2A_ALIGNED
        student = build_arm_b()
    else:
        source = directory / "aligned.safetensors"
        receipt = json.loads((directory / "align.json").read_text())
        if (receipt["status"] != "complete" or receipt["use_cycle_bridges"] != bridges
                or receipt["checkpoint_sha256"] != e1.file_sha(source)):
            raise ValueError("Stage-I alignment receipt and checkpoint do not match")
        student = build_clean(bridges)
        student.load_state_dict(load_file(str(source), device="cpu"), strict=True)
    student = student.to(device).train()
    head = old.SemanticHead(device).eval().requires_grad_(False)
    cache = make_cache(device, data, tr_meta, head, directory)
    params = [p for p in student.parameters() if p.requires_grad]
    core = tuple(student.core.parameters())
    decoder = tuple(student.up_projection.parameters())
    if any(getattr(p, "_backward_hooks", None) for p in core):
        raise RuntimeError("Shared core leaves already have backward hooks")
    criterion, dice_config = ops._region_loss()
    criterion = criterion.to(device)
    optimizer = torch.optim.AdamW(params, lr=e1.PEAK, betas=(.9, .98), weight_decay=.05, fused=True)

    if arm_b:
        def joint(ct):
            deep, tokens = student.forward_joint(ct)
            return deep, head(tokens)[0]

        val_model = torch.compile(student, mode="default", dynamic=False)
    else:
        def joint(ct):
            shallow, deep, tokens, gate = student.joint(ct)
            return shallow, deep, head(tokens)[0], gate

        def val_outputs(ct):
            shallow, deep, _, _ = student.joint(ct)
            return shallow, deep

        val_model = torch.compile(val_outputs, mode="default", dynamic=False)
    forward = torch.compile(joint, mode="default", dynamic=False)
    gate_fn = torch.compile(gate_objective, mode="default", dynamic=False) if not arm_b else None
    delta = torch.zeros((), device=device)
    fg_steps = torch.zeros((), dtype=torch.int64, device=device)
    names = ["objective", "segmentation_L16", "one_minus_cos_attn_L16",
             "core_grad_before_scaling", "core_grad_after_scaling_preclip",
             "decoder_grad_preclip", "global_grad_preclip", "clip_trigger_fraction"]
    if not arm_b:
        names += ["segmentation_L8", "gate_loss"]
    stats = torch.zeros(len(names), device=device, dtype=torch.float64)
    report = {"status": "running", "arm": directory.name, "started_utc": e1.utc(), "seed": SEED,
              "device": hardware, "source_alignment": str(source), "source_alignment_sha256": e1.file_sha(source),
              "protocol": e1.PROTOCOL, "sample_stream_sha256": signature, "anchor_cache_provenance": cache.meta,
              "anchor_cache_readonly": str(cache.readonly), "use_cycle_bridges": bridges,
              "supervised_parameter_count": sum(p.numel() for p in params),
              "foreground": {"training": tr_meta, "online": va_meta, "oversample_foreground_percent": OVERSAMPLE_FOREGROUND_PERCENT},
              "schedule": {"updates": UPDATES, "batch": BATCH, "warmup_steps": e1.WARMUP, "lr_peak": e1.PEAK,
                           "poly_exponent": .9, "optimizer": "fused AdamW", "weight_decay": .05, "betas": [.9, .98],
                           "clip_norm": 1., "precision": "BF16 autocast, FlashAttention"},
              "mix_order_reduction": False, "inductor_key": config_key, "shared_core_grad_divisor": 1 if arm_b else 3,
              "segmentation": dice_config, "loss_weights": {"seg16": 1, "anchor16": .1, "seg8": 0 if arm_b else .5,
                                                           "gate": 0 if arm_b else .2},
              "intervals": [], "online_validation": []}
    if not arm_b:
        report["gate_target"] = {"ema_decay": .98, "warmup": "first 100 optimizer steps containing foreground",
                                 "hard_label": "per-window FP32 native negative region Dice + BCE above foreground EMA"}
    report_path = directory / "train.json"
    e1.json_atomic(report_path, report)
    torch.cuda.reset_peak_memory_stats(device)
    count = 0
    for step in range(1, UPDATES + 1):
        ct, seg = stage1.gpu_batch(next(train_it), BATCH, device)
        with torch.no_grad():
            ct, seg = augmentation.augment(ct, seg, step, 0, base_seed=SEED)
        truth = ops._targets(seg)
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = e1.lr_for(step)
        torch.compiler.cudagraph_mark_step_begin()
        with ops.sdpa_context("FLASH_ATTENTION"):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                rows = tr.dataset.plan[(step - 1) * BATCH:step * BATCH]
                reference = teacher_then_seed(cache.target, ct, rows, step)
                if arm_b:
                    deep, embedding = forward(ct)
                else:
                    shallow, deep, embedding, gate = forward(ct)
                    seg8 = criterion(shallow, truth)
                    gate_loss, delta, fg_steps = gate_fn(gate, shallow, truth, delta, fg_steps)
                seg16 = criterion(deep, truth)
                anchor = (1 - F.cosine_similarity(embedding.float(), reference.float(), dim=-1)).mean()
                loss = seg16 + .1 * anchor
                if not arm_b:
                    loss = loss + .5 * seg8 + .2 * gate_loss
            loss.backward()
        core_grads = [p.grad for p in core if p.grad is not None]
        decoder_grads = [p.grad for p in decoder if p.grad is not None]
        core_before = group_norm(core_grads)
        if arm_b:
            core_after = core_before
        else:
            # Exactly one post-backward division on recurrent leaf gradients, before global clipping.
            torch._foreach_div_(core_grads, 3.)
            core_after = group_norm(core_grads)
        decoder_norm = group_norm(decoder_grads)
        total_norm = torch.nn.utils.clip_grad_norm_(params, 1., foreach=True)
        torch._assert_async(torch.isfinite(loss.detach()) & torch.isfinite(total_norm),
                            "Nonfinite Stage-II objective or gradient")
        optimizer.step()
        values = [loss.detach(), seg16.detach(), anchor.detach(), core_before, core_after,
                  decoder_norm, total_norm, (total_norm > 1.).float()]
        if not arm_b:
            values += [seg8.detach(), gate_loss.detach()]
        stats.add_(torch.stack(values).double())
        count += 1
        if step % 25 == 0:
            interval = {"through_step": step, "updates": count, **dict(zip(names, (stats / count).tolist()))}
            if not arm_b:
                interval.update(foreground_steps=int(fg_steps.item()), delta_ema=float(delta.item()))
            report["intervals"].append(interval)
            report.update(steps=step, train_patches=step*BATCH, wall_seconds=time.monotonic()-started,
                          anchor_cache={"verified_e1_hits": cache.e1_hits, "private_hits": cache.hits-cache.e1_hits,
                                        "rejected_e1_entries": cache.e1_rejected, "computed_on_exact_augmented_input": cache.misses})
            e1.json_atomic(report_path, report)
            print(f"TRAIN {directory.name} {step}/{UPDATES} objective={interval['objective']:.5f} readonly_hits={cache.e1_hits}", flush=True)
            count = 0
            stats.zero_()
        if step % e1.ONLINE_EVERY == 0:
            before = val_obs["requested_slots"]
            if arm_b:
                metrics = {"L16": e1._online(torch, ops, val_model, criterion, val_it, device)}
            else:
                metrics = e2_train._online(torch, ops, student, val_model, criterion, val_it, device)
            if val_obs["requested_slots"] - before != 64:
                raise RuntimeError("The online stream failed its per-interval foreground quota")
            report["online_validation"].append({"step": step, "patches": 128, "exits": metrics})
            e1.json_atomic(report_path, report)
    for observations, patches, forced in ((train_obs, 15000, 4950), (val_obs, 768, 384)):
        if (observations["patches"], observations["requested_slots"], sum(observations["actual_by_class"].values())) != (patches, forced, forced):
            raise RuntimeError(f"Incomplete verified foreground stream: {observations}")
    report["observed_foreground"] = {"training": train_obs, "online": val_obs}
    if cache.hits + cache.misses != UPDATES:
        raise RuntimeError("Teacher target accounting differs from optimizer steps")
    checkpoint = directory / "checkpoint_final.pt"
    temp = checkpoint.with_suffix(f".{os.getpid()}.tmp")
    state = {k: v.detach().cpu() for k, v in student.state_dict().items()}
    torch.save({"schema": "stage3-clean-supervised-v1", "arm": directory.name, "steps": UPDATES,
                "seed": SEED, "train_patches": 15_000, "sample_stream_sha256": signature, "model": state}, temp)
    os.replace(temp, checkpoint)
    report.update(status="complete", finished_utc=e1.utc(), checkpoint=str(checkpoint),
                  wall_seconds=time.monotonic()-started, peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device))
    e1.json_atomic(report_path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("align", "train", "arm_b_train"))
    parser.add_argument("--bridges", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--val-workers", type=int, default=2)
    args = parser.parse_args()
    arm_b = args.phase == "arm_b_train"
    if args.bridges and arm_b:
        parser.error("Arm B has no bridges")
    if min(args.workers, args.val_workers) < 0:
        parser.error("Worker counts must be nonnegative")
    environment()
    name = "Arm_B" if arm_b else "E2_BridgedPrefix" if args.bridges else "E2_Clean"
    directory = OUT / name
    directory.mkdir(exist_ok=True, parents=True)
    with mixed_order_off() as config_key:
        if args.phase == "align":
            align_student(directory, args.bridges, args.workers, config_key)
        else:
            supervise(directory, arm_b, args.bridges, args.workers, args.val_workers, config_key)


if __name__ == "__main__":
    main()
