"""Single-GPU, 1,000-update foundation alignment for E1 S2a and S1c."""
import argparse
import hashlib
import json
import math
import os
import random
import time


def score(student, probe, images, reference, records, depths):
    import torch
    import torch.nn.functional as F
    target, attn_ref, proj_ref = reference
    keys = ("rel_l2", "cos_attn", "cos_proj")
    original_depth = student.depth
    result = {}
    student.eval()
    try:
        for depth in depths:
            student.set_depth(depth)
            z, attention, projection = probe(images)
            norm = torch.linalg.vector_norm(target.float().flatten(1), dim=1)
            l2 = torch.linalg.vector_norm((z.float() - target.float()).flatten(1), dim=1) / norm
            rows = torch.stack((l2, F.cosine_similarity(attention.float(), attn_ref.float()),
                                F.cosine_similarity(projection.float(), proj_ref.float())), dim=1).tolist()
            if not all(math.isfinite(v) for row in rows for v in row):
                raise FloatingPointError(f"Nonfinite blind output at L{depth}")
            result[f"L{depth}"] = {
                "per_case": {r["case"]: dict(zip(keys, row)) for r, row in zip(records, rows)},
                "mean": {k: sum(col) / len(rows) for k, col in zip(keys, zip(*rows))}}
    finally:
        student.set_depth(original_depth).train()
    return result


def save(student, path, arm, source):
    from safetensors.torch import save_file
    from e1_models import encoder_state
    state = {n: t.detach().to(device="cpu", copy=True).contiguous() for n, t in encoder_state(student).items()}
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    save_file(state, str(tmp), metadata={"architecture": arm, "steps": "1000", "global_batch": "16",
              "teacher": str(source), "decoder": "excluded", "seed": "17"})
    os.replace(tmp, path)


def run(job, workers):
    from e1_train import device_setup, environment, file_sha, json_atomic
    environment()
    import numpy as np
    import torch
    from pathlib import Path
    from torch.nn.attention import SDPBackend, sdpa_kernel
    import align as old
    import e1_models as models
    from data_stage import _queue_budget, _worker_init, resolve_data_dir

    arm = job.arm
    if job.directory != models.arm_directory(arm) or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("E1 fair alignment requires one GPU and the shared per-arm budget directory")
    if (old.STEPS, old.MICRO, old.GLOBAL, old.SEED, tuple(old.MILESTONES)) != (
            1000, 8, 16, 17, (0, 250, 500, 750, 1000)):
        raise RuntimeError("Historical alignment protocol changed")
    device, hardware = device_setup(torch, job)
    # Preserve Stage-1 native convolution and stochastic settings for the alignment-only job.
    torch.backends.cudnn.benchmark = True
    random.seed(old.SEED)
    np.random.seed(old.SEED)
    history_path = old.ROOT_OUT / "stage1_arm1_align.json"
    receipt = json.loads(history_path.read_text())
    opt = receipt["optimizer"]
    if (receipt.get("status") != "complete" or receipt.get("optimizer_step") != old.STEPS
            or receipt.get("global_batch") != old.GLOBAL or receipt.get("per_gpu_batch") != old.MICRO
            or receipt.get("seed") != old.SEED or opt["learning_rate"] != .0001
            or opt["betas"] != [.9, .98] or opt["weight_decay"] != .05 or opt["clip_norm"] != 1.):
        raise ValueError("Historical stage1_arm1_align.json differs from the registered comparison")
    result_file = job.directory / "align.json"
    weights_file = job.directory / "aligned.safetensors"
    cases = old.fold_cases()
    directory = Path(resolve_data_dir()).resolve()
    if not directory.is_relative_to("/dev/shm/loop_v2_kits23"):
        raise ValueError(f"The original RAM-staged CT fold was not found: {directory}")
    data = old.UnlabeledCT(directory, cases, rank=0, world=1)
    if len(data) != 16000:
        raise RuntimeError("Expected exactly 16,000 historical unlabeled crop slots")
    q = _queue_budget(old.MICRO, workers, 1)
    opts = {"multiprocessing_context": "spawn", "prefetch_factor": q["prefetch_factor"],
            "worker_init_fn": _worker_init} if workers else {}
    loader = torch.utils.data.DataLoader(data, batch_size=old.MICRO, num_workers=workers, pin_memory=True,
                    shuffle=False, generator=torch.Generator().manual_seed(old.SEED), **opts)
    it = iter(loader)
    depths = (8,) if arm == "S2a" else old.DEPTHS
    order = hashlib.sha256(np.ascontiguousarray(data.order, dtype="<i8").tobytes()).hexdigest()
    report = {"schema": "stage2-e1-unlabeled-alignment-1", "arm": arm, "status": "initializing",
              "seed": old.SEED, "target_optimizer_steps": old.STEPS, "optimizer_step": 0,
              "training_case_count": len(cases), "supervision": "unlabeled input CT only",
              "training_case_list_sha256": hashlib.sha256("\n".join(cases).encode()).hexdigest(),
              "patient_order_indices_sha256": order,
              "sample_stream": "Identical global sample-index patient permutation and uniform CT origin mapping from Stage1 UnlabeledCT/read_ct, 16000 slots.",
              "historical_reference": str(history_path), "historical_reference_sha256": file_sha(history_path),
              "unlabeled_loader_and_objective_source": str(Path(old.__file__).resolve()),
              "unlabeled_loader_and_objective_sha256": file_sha(Path(old.__file__)),
              "teacher": {"weights": str(old.foundation.WEIGHTS), "official_keys": 581, "frozen": True},
              "optimizer": opt, "global_batch": old.GLOBAL, "per_gpu_microbatch": old.MICRO,
              "accumulation": 2, "ranks": 1, "depths": list(depths),
              "precision": "BF16 autocast, FlashAttention only, compile(default)",
              "loss": "Historical sum of three per-token channel-normalized MSEs at T5/T9/T13, one minus mean dense token cosine at T15, and one minus native attention-pool cosine.",
              "middle_student_taps": [3,9,11] if arm == "S2a" else "three equal logical phases at L16, matching historical phase boundaries at each shorter depth",
              "gradient_normalization": "No shared-gradient rescaling in foundation alignment, matching the historical training.",
              "hardware": hardware, "milestones": {}, "depth_counts": {str(d): 0 for d in depths},
              "progress": [], "budget": {"alignment_estimate_seconds": 1200, "arm_limit_seconds": 3150,
                                          "arm_scope": "cumulative active alignment, supervised training and evaluation"}}
    json_atomic(result_file, report)
    native = models.official()
    student = models.alignment_model(arm, native).to(device).train()
    student.up_projection.requires_grad_(False)
    head = old.SemanticHead(device)
    teacher = torch.compile(old.Teacher(native.to(device=device, dtype=torch.bfloat16), head),
                            mode="default", fullgraph=True, dynamic=False)
    objective = torch.compile(old.AlignObjective(student, head), mode="default", fullgraph=True, dynamic=False)
    parameters = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=opt["learning_rate"], betas=tuple(opt["betas"]),
                                  weight_decay=opt["weight_decay"], fused=True)
    report["trainable_encoder_parameters"] = sum(p.numel() for p in parameters)
    def embedding(ct):
        z = student.encode(ct)
        a, p = head(z)
        return z, a, p
    probe = torch.compile(embedding, mode="default", fullgraph=True, dynamic=False)
    rng = random.Random(old.SEED)
    records, images = old.blind_images(directory, set(cases), device)
    report["blind_cases"] = records
    report["blind_scope"] = receipt["blind_scope"]
    report["status"] = "running"
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            reference = teacher(images)[3:]

        def milestone(step):
            job.check()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                values = score(student, probe, images, reference, records, depths)
            report["milestones"][str(step)] = values
            report["wall_seconds"] = time.monotonic() - job.started
            json_atomic(result_file, report)
            print("ALIGN_MILESTONE " + json.dumps({"arm": arm, "step": step,
                        "means": {d: item["mean"] for d, item in values.items()}}), flush=True)

        milestone(0)
        torch.cuda.reset_peak_memory_stats(device)
        interval = torch.zeros(5, dtype=torch.float32, device=device)
        # Stage 1's two ranks begin with identical seeded CUDA RNGs. Keep independent virtual
        # streams across the two sequential B8 microbatches of a single-GPU global B16 update.
        virtual_rng = [torch.cuda.get_rng_state(device) for _ in range(2)]
        for step in range(1, old.STEPS + 1):
            job.check()
            depth = 8 if arm == "S2a" else rng.choice(depths)
            student.set_depth(depth)
            report["depth_counts"][str(depth)] += 1
            optimizer.zero_grad(set_to_none=True)
            sub_splits = 2 if os.environ.get("STAGE2_ALIGN_MICROBATCH") == "4" else 1
            for shard in range(2):
                torch.cuda.set_rng_state(virtual_rng[shard], device)
                ct_full = next(it).to(device, non_blocking=True)
                for ct in (ct_full.chunk(sub_splits, dim=0) if sub_splits > 1 else (ct_full,)):
                    torch.compiler.cudagraph_mark_step_begin()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        with torch.no_grad():
                            target = teacher(ct)
                        loss, terms = objective(ct, target)
                    (loss / (2 * sub_splits)).backward()
                    interval.add_(terms * (0.5 / sub_splits))
                    del ct, target, loss, terms
                virtual_rng[shard] = torch.cuda.get_rng_state(device)
                del ct_full
            gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, opt["clip_norm"], foreach=True)
            torch._assert_async(torch.isfinite(gradient_norm), "Nonfinite foundation alignment gradient")
            optimizer.step()
            if step % 25 == 0:
                values = (interval / 25).tolist()
                if not all(math.isfinite(v) for v in values):
                    raise FloatingPointError(f"Nonfinite alignment loss at step {step}")
                row = {"step": step, "mean_loss": sum(values), "terms": dict(zip(
                       ("mid_5","mid_9","mid_13","dense","attention_pool"), values)),
                       "wall_seconds": time.monotonic() - job.started}
                report["optimizer_step"] = step
                report["progress"].append(row)
                report["wall_seconds"] = row["wall_seconds"]
                json_atomic(result_file, report)
                print("ALIGN_PROGRESS " + json.dumps({"arm": arm, **row}), flush=True)
                interval.zero_()
            if step in old.MILESTONES:
                milestone(step)
        job.check()
        if set(report["milestones"]) != set(map(str, old.MILESTONES)):
            raise RuntimeError("Incomplete alignment monitoring trajectory")
        if arm == "S1c" and report["depth_counts"] != receipt["depth_counts"]:
            raise RuntimeError("Cycle alignment depth stream differs from the historical Sequence")
        save(student, weights_file, arm, old.foundation.WEIGHTS)
        report.update(status="complete", images_seen=16000, optimizer_step=1000,
                      peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      checkpoint=str(weights_file), checkpoint_sha256=file_sha(weights_file),
                      checkpoint_contents="all encoder state, excluding the segmentation decoder",
                      wall_seconds=time.monotonic() - job.started)
        job.check()
        json_atomic(result_file, report)
        print("ALIGN_COMPLETE " + str(result_file), flush=True)


def main():
    from e1_train import arm_job
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=("S2a", "S1c"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    with arm_job(args.arm, "align") as job:
        run(job, args.workers)


if __name__ == "__main__":
    main()
