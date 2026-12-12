"""Conditional one-shot E2 training and its separate two-hour training/evaluation ledger."""
import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
from pickle import UnpicklingError
import random
import subprocess
import sys
import time
import uuid

import e1_train as e1


E2_ROOT = e1.STAGE2_ROOT / "E2"
ACTIVE_LIMIT = 7200.


def environment():
    """Configure all temporary, compiler and infra output locations before importing torch."""
    here = Path(__file__).resolve().parent
    for path in (here.parent, here.parent / "infra", here.parent / "stage1", here):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    import pilot_runner as pilot
    pilot.CACHE = E2_ROOT / "cache"
    pilot.BENCH = E2_ROOT / "infra"
    pilot.setup_env()
    return pilot


class AnchorCache(e1.AnchorCache):
    """Read E1 entries by their original content key; only the E2 store is writable."""
    def __init__(self, torch, device, data_info, train_info, augmentation_sha, head):
        import align
        import e1_models
        import stage0_symbasis as foundation
        import triton
        self.torch, self.dev, self.head = torch, device, head
        self.teacher = None
        self.hits = self.misses = self.e1_hits = self.e1_rejected = 0
        # Preserve every field used by the deployed E1 provenance hash. The old constructor
        # creates a directory under E1, so only its target writer is inherited.
        self.meta = {"purpose":"E1 augmented training CT official frozen attention embedding",
            "data_identity":data_info["source_inventory_sha256"],"data_manifest_sha256":data_info["manifest_sha256"],
            "plan_sha256":train_info["plan_sha256"],"augmentation_sha256":augmentation_sha,
            "augmentation_key":"(17<<32)|(one_based_step<<1)|0","foundation_sha256":e1.file_sha(foundation.WEIGHTS),
            "foundation_revision":foundation.REV,"seed":e1.SEED,"batch":e1.BATCH,"dtype":"bf16 autocast, Flash SDPA",
            "torch":str(torch.__version__),"cuda":torch.version.cuda,"triton":str(triton.__version__),
            "gpu_model":torch.cuda.get_device_name(device),"foundation_loader_sha256":e1.file_sha(foundation.__file__),
            "encoder_code_sha256":e1.file_sha(e1_models.__file__),"pooler_code_sha256":e1.file_sha(align.__file__),
            "head":"native projector and AttentionPool1D"}
        tag = e1.signature(self.meta)
        self.readonly = e1.STAGE2_ROOT / "cache" / "e1_train_targets" / tag
        self.directory = E2_ROOT / "cache" / "e1_train_targets" / tag
        self.directory.mkdir(parents=True, exist_ok=True)

    def target(self, x, rows, step):
        torch = self.torch
        key = e1.signature({"meta": self.meta, "step": step, "rows": rows})
        source = self.readonly / f"{step:04d}-{key}.pt"
        if source.is_file():
            try:
                item = torch.load(source, map_location="cpu", weights_only=True)
                target = item.get("attention") if isinstance(item, dict) else None
                valid = (isinstance(item, dict) and item.get("key") == key and isinstance(target, torch.Tensor)
                         and target.shape == (e1.BATCH, 768) and target.dtype == torch.float32
                         and target.layout == torch.strided and bool(target.isfinite().all()))
            except (OSError, EOFError, UnpicklingError, RuntimeError, ValueError, TypeError):
                valid = False
            if valid:
                self.e1_hits += 1
                self.hits += 1
                return target.to(self.dev, non_blocking=True)
            self.e1_rejected += 1
        # The original implementation verifies any private hit and publishes misses atomically.
        # Its lock, temporary, and destination paths all derive from the private self.directory.
        return super().target(x, rows, step)


def _decision():
    from e2_gate import read_remote_gate
    computed = read_remote_gate()
    if not (computed.get("e1_terminal") is True and computed.get("e2_authorized") is True
            and computed.get("decision") in ("GO", "PIVOT")):
        raise RuntimeError(f"E2 is ineligible: terminal={computed.get('e1_terminal')}, decision={computed.get('decision')}")
    path = e1.STAGE2_ROOT / "e1_decision.json"
    if not path.is_file() or json.loads(path.read_text()) != computed:
        raise RuntimeError("The published E1 gate receipt does not match the current terminal E1 endpoints")
    return computed, e1.file_sha(path)


@contextlib.contextmanager
def e2_job(phase):
    """One E2 training and one four-policy evaluation, sharing 7,200 active seconds."""
    if phase not in ("train", "eval"):
        raise ValueError("Unknown E2 phase")
    decision, decision_sha = _decision()
    physical = e1._physical_gpu()
    E2_ROOT.mkdir(parents=True, exist_ok=True)
    shared_gpu_lock = e1.STAGE2_ROOT / "locks" / f"gpu{physical}.lock"
    # E1 is terminal. Reuse its coordination inode read-only when present; any new lock is E2-local.
    gpu_lock = (shared_gpu_lock.open("rb") if shared_gpu_lock.is_file()
                else (E2_ROOT / f"gpu{physical}.lock").open("a+"))
    budget = E2_ROOT / "budget.json"
    with gpu_lock as device_lock, (E2_ROOT / "process.lock").open("a+") as model_lock:
        for lock in (device_lock, model_lock):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = (json.loads(budget.read_text()) if budget.is_file() else
                  {"arm": "E2", "arm_limit_seconds": ACTIVE_LIMIT, "decision_sha256": decision_sha, "events": []})
        if (ledger.get("arm") != "E2" or ledger.get("arm_limit_seconds") != ACTIVE_LIMIT
                or ledger.get("decision_sha256") != decision_sha):
            raise ValueError("E2 budget identity or signed E1 input changed")
        events = ledger["events"]
        expected = [] if phase == "train" else ["train"]
        if [event["phase"] for event in events] != expected or any(e["status"] != "complete" for e in events):
            raise RuntimeError("E2 phase already ran, a prerequisite failed, or E2 training is incomplete")
        existing = ("train.json","checkpoint_final.pt") if phase == "train" else ("eval.json","eval_cases")
        if any((E2_ROOT / name).exists() for name in existing):
            raise RuntimeError(f"Existing E2 {phase} evidence prevents a duplicate invocation")
        used = sum(e["wall_seconds"] for e in events)
        allowance = ACTIVE_LIMIT - used
        if allowance <= 0:
            raise TimeoutError("E2 exhausted its cumulative two-hour active budget")
        start = time.monotonic()
        run_id = uuid.uuid4().hex
        event = {"id": run_id, "phase": phase, "status": "running", "started_utc": e1.utc(),
                 "started_monotonic": start, "gpu": physical, "pid": os.getpid(),
                 "charged_before_seconds": used, "allowance_seconds": allowance}
        events.append(event)
        ledger["charged_seconds"] = used
        e1.json_atomic(budget, ledger)
        watcher = None
        try:
            # The existing watchdog accepts a ledger path and PID; all E2 state is in its own directory.
            watcher = subprocess.Popen([sys.executable, "-B", str(Path(e1.__file__).resolve()), "--budget-watch",
                    str(budget), run_id, str(os.getpid()), e1._pid_stamp(os.getpid()), str(start + allowance)],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            job = e1.ArmJob("E2", phase, E2_ROOT, start, allowance, physical)
            job.decision = decision
            job.decision_sha256 = decision_sha
            yield job
            job.check()
            summary = json.loads((E2_ROOT / (phase + ".json")).read_text())
            if summary.get("status") != "complete":
                raise RuntimeError(f"E2 {phase} returned without a completed output")
            event["status"] = "complete"
        except BaseException as ex:
            event.update(status="timed_out" if isinstance(ex, TimeoutError) else "failed",
                         error_type=type(ex).__name__, error=str(ex))
            raise
        finally:
            event.update(ended_utc=e1.utc(), wall_seconds=time.monotonic() - start)
            ledger["charged_seconds"] = used + event["wall_seconds"]
            e1.json_atomic(budget, ledger)
            if event["status"] != "complete":
                e1._mark_stopped(E2_ROOT, "E2", event)
            if watcher is not None:
                try:
                    watcher.stdin.write(b"1")
                    watcher.stdin.close()
                except BrokenPipeError:
                    pass


def _online(torch, ops, model, predict, criterion, source, device):
    from train import gpu_batch
    model.eval()
    stats = torch.zeros(2, 11, dtype=torch.float64, device=device)
    with torch.no_grad(), ops.sdpa_context("FLASH_ATTENTION"), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(e1.ONLINE_STEPS):
            torch.compiler.cudagraph_mark_step_begin()
            ct, labels = gpu_batch(next(source), e1.BATCH, device)
            truth = ops._targets(labels)
            outputs = predict(ct)
            for line, logits in zip(stats, outputs):
                pred = logits > 0
                axes = (0,2,3,4)
                loss = criterion(logits, truth)
                torch._assert_async(torch.isfinite(loss), "Nonfinite E2 online loss")
                line[0] += loss.double() * e1.BATCH
                line[1] += e1.BATCH
                line[2:5] += (pred & truth).sum(axes)
                line[5:8] += pred.sum(axes)
                line[8:11] += truth.sum(axes)
    result = {}
    for name, row in zip(("L8","L16"), stats.tolist()):
        if int(row[1]) != 128:
            raise RuntimeError("E2 expected both exits on all 128 identical online crops")
        regions = {}
        for i, label in enumerate(("kidney_and_masses","masses","tumor")):
            tp, pred, true = (int(row[i + k]) for k in (2,5,8))
            regions[label] = {"tp": tp, "fp": pred-tp, "fn": true-tp,
                              "dice": 2 * tp / (pred + true) if pred + true else None}
        dice = [r["dice"] for r in regions.values() if r["dice"] is not None]
        result[name] = {"segmentation_loss": row[0] / row[1], "regions": regions,
                        "mean_fg_dice": sum(dice)/len(dice) if dice else None}
    model.train()
    return result


def supervise(args, job):
    environment()
    import numpy as np
    import torch
    from torch.nn import functional as F
    from torch._dynamo.utils import counters
    import augmentation
    import train as stage1
    import blackwell_opt as ops
    from align import SemanticHead
    from data_stage import stage_status
    import e2_models
    device, hardware = e1.device_setup(torch, job)
    random.seed(e1.SEED)
    np.random.seed(e1.SEED)
    data_info = stage_status()
    data = Path(data_info["data_dir"]).resolve()
    if not data_info.get("staged") or not data.is_relative_to("/dev/shm/loop_v2_kits23"):
        raise RuntimeError("The registered RAM-staged KiTS23 fold is required")
    tr, train_it, tr_obs, tr_meta = e1.make_loader(data, "train", args.workers, stage1)
    va, val_it, va_obs, va_meta = e1.make_loader(data, "val", args.val_workers, stage1)
    aug_sha = e1.file_sha(augmentation.__file__)
    stream = e1.signature([e1.PROTOCOL, data_info["source_inventory_sha256"], tr_meta["plan_sha256"],
                           va_meta["plan_sha256"], aug_sha])
    receipt = json.loads((e1.STAGE2_ROOT / "e1_sample_stream.json").read_text())
    if receipt.get("signature") != stream:
        raise ValueError("E2 train/online sample stream or augmentation differs from E1")
    model = e2_models.build(device, initialization=True).train()
    params = [p for p in model.parameters() if p.requires_grad]
    head = SemanticHead(device).eval().requires_grad_(False)
    cache = AnchorCache(torch, device, data_info, tr_meta, aug_sha, head)
    def training_outputs(x):
        y8, y16, z8, z16 = model.forward_joint(x)
        return y8, y16, head(z8)[0], head(z16)[0]
    def val_outputs(x):
        y8, y16, _, _ = model.forward_joint(x)
        return y8, y16
    train_net = torch.compile(training_outputs, mode="default", dynamic=False)
    val_net = torch.compile(val_outputs, mode="default", dynamic=False)
    criterion, dice_config = ops._region_loss()
    criterion = criterion.to(device)
    optim = torch.optim.AdamW(params, lr=e1.PEAK, betas=(.9,.98), weight_decay=.05, fused=True)
    initial_breaks = counters["graph_break"].copy()
    inherited = e2_models.e1_models.historical.ALIGNED
    report = {"arm":"E2", "status":"training", "started_utc":e1.utc(), "trigger":job.decision["decision"],
              "e1_decision_sha256":job.decision_sha256, "protocol":e1.PROTOCOL, "seed":e1.SEED,
              "single_gpu":hardware, "initialization":{"path":str(inherited),"sha256":e1.file_sha(inherited),
                         "decoder":"fresh native PatchDecode shared by both exits"},
              "schedule":{"updates":e1.N_STEPS,"global_batch":e1.BATCH,"training_patches":15000,
                          "warmup_updates":e1.WARMUP,"peak_lr":e1.PEAK,"poly_exponent":.9,
                          "optimizer":"fused AdamW","betas":[.9,.98],"weight_decay":.05,"clip_norm":1.,
                          "precision":"BF16 autocast, FlashAttention only, compile(default)",
                          "online_every_updates":e1.ONLINE_EVERY,"online_patches_per_interval":128},
              "architecture":{"prefix":list(e2_models.PREFIX),"continuation":list(e2_models.SUFFIX),
                              "carry":"unnormalized coda output and native RoPE","readout":"same final LN and decoder at both exits",
                              "logical_norms":"L16 per-generator occurrence; each logical row used once",
                              "transports":"three aligned bridges in the common prefix",
                              "reinjection":"suffix groups use the retained post-coda state"},
              "loss":{"seg8_weight":.5,"seg16_weight":.5,"anchor8_weight":.05,"anchor16_weight":.05,
                      "segmentation":"native plan region Dice+BCE","anchor":"one minus native attention-pool cosine to the same official augmented CT"},
              "supervised_parameter_count":sum(p.numel() for p in params),"dice_config":dice_config,
              "shared_gradient_factors":dict(zip(("3","6","9","11"), (1/4,1/2,1/2,1/4))),
              "registered_leaf_hooks":len(model._e2_grad_handles),"sample_stream_sha256":stream,
              "foreground":{"training":tr_meta,"online":va_meta},"augmentation_sha256":aug_sha,
              "anchor_cache_provenance":cache.meta,
              "anchor_cache_paths":{"read_only_e1":str(cache.readonly),"writable_e2":str(cache.directory)},
              "intervals":[],"online_validation":[]}
    e1.json_atomic(job.directory / "train.json", report)
    names = ("objective","segmentation_L8","segmentation_L16","one_minus_cos_attn_L8",
             "one_minus_cos_attn_L16","preclip_norm")
    stats = torch.zeros(len(names), dtype=torch.float64, device=device)
    count = 0
    torch.cuda.reset_peak_memory_stats(device)
    for step in range(1, e1.N_STEPS + 1):
        job.check()
        x, labels = stage1.gpu_batch(next(train_it), e1.BATCH, device)
        with torch.no_grad():
            x, labels = augmentation.augment(x, labels, step, 0, base_seed=e1.SEED)
        target = ops._targets(labels)
        optim.zero_grad(set_to_none=True)
        optim.param_groups[0]["lr"] = e1.lr_for(step)
        torch.compiler.cudagraph_mark_step_begin()
        with ops.sdpa_context("FLASH_ATTENTION"):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ref = cache.target(x, tr.dataset.plan[(step-1)*e1.BATCH:step*e1.BATCH], step)
                torch.manual_seed(e1.SEED + step)
                y8, y16, a8, a16 = train_net(x)
                seg8, seg16 = criterion(y8,target), criterion(y16,target)
                anchor8 = (1-F.cosine_similarity(a8.float(),ref.float(),dim=-1)).mean()
                anchor16 = (1-F.cosine_similarity(a16.float(),ref.float(),dim=-1)).mean()
                loss = .5 * (seg8+seg16) + .05 * (anchor8+anchor16)
            loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., foreach=True)
        torch._assert_async(torch.isfinite(loss.detach()) & torch.isfinite(norm), "Nonfinite E2 objective/gradient")
        optim.step()
        stats += torch.stack(tuple(v.detach().double() for v in (loss,seg8,seg16,anchor8,anchor16,norm)))
        count += 1
        if step % e1.ONLINE_EVERY == 0:
            report["intervals"].append({"through_step":step, "updates":count, **dict(zip(names,(stats/count).tolist()))})
            before = va_obs["requested_slots"]
            validation_start = time.monotonic()
            outputs = _online(torch,ops,model,val_net,criterion,val_it,device)
            if va_obs["requested_slots"]-before != 64:
                raise ValueError("Mismatch in the 64/128 online foreground quota")
            report["online_validation"].append({"step":step,"unique_patches":128,"requested_foreground":64,
                "seconds":time.monotonic()-validation_start, "exits":outputs})
            report["observed_foreground"] = {}
            for split, item in (("training",tr_obs),("online",va_obs)):
                realized = sum(item["actual_by_class"].values())
                if realized != item["requested_slots"]:
                    raise ValueError(f"{split} realized foreground quota mismatch")
                report["observed_foreground"][split] = {**item,"realized_slots":realized}
            report["anchor_cache"] = {"verified_e1_hits":cache.e1_hits,"private_e2_hits":cache.hits-cache.e1_hits,
                "rejected_e1_entries":cache.e1_rejected,"computed_on_exact_augmented_input":cache.misses}
            delta = counters["graph_break"] - initial_breaks
            report["compile_graph_breaks"] = {str(k):int(v) for k,v in delta.items()}
            e1.json_atomic(job.directory / "train.json", report)
            stats.zero_()
            count = 0
        if step % 25 == 0:
            e1.json_atomic(job.directory / "train.progress.json", {"arm":"E2","step":step,"patches":step*e1.BATCH,
                "lr":e1.lr_for(step),"wall_seconds":time.monotonic()-job.started,
                "active_phase_allowance_seconds":job.allowance, "peak_reserved_bytes":torch.cuda.max_memory_reserved(device)})
    if ((tr_obs["patches"],tr_obs["requested_slots"],va_obs["patches"],va_obs["requested_slots"]) !=
            (15000,4950,768,384) or len(report["online_validation"]) != 6):
        raise RuntimeError("Incomplete E2 training or online-validation stream")
    torch.cuda.synchronize(device)
    job.check()
    checkpoint = job.directory / "checkpoint_final.pt"
    tmp = checkpoint.with_suffix(".tmp")
    torch.save({"schema":"e2-prefix-supervised-1","arm":"E2","steps":e1.N_STEPS,"train_patches":15000,
                "seed":e1.SEED,"sample_stream_sha256":stream,"decision_sha256":job.decision_sha256,
                "model":{k:v.detach().cpu() for k,v in model.state_dict().items()}},tmp)
    os.replace(tmp,checkpoint)
    report.update(status="complete",checkpoint=str(checkpoint),steps=e1.N_STEPS,train_patches=15000,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                  training_wall_seconds=time.monotonic()-job.started,finished_utc=e1.utc())
    e1.json_atomic(job.directory / "train.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--val-workers", type=int, default=2)
    args = parser.parse_args()
    if min(args.workers,args.val_workers) < 0:
        parser.error("Worker counts must be nonnegative")
    with e2_job("train") as job:
        supervise(args, job)


if __name__ == "__main__":
    main()
