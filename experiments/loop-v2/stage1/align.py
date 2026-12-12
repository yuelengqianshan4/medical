"""Stage 1.1. Run with torchrun --standalone --nproc_per_node=2 align.py, or CUDA_VISIBLE_DEVICES=1 python align.py."""
import argparse
import functools
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import blosc2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "infra")]
import stage0_symbasis as foundation
from data_stage import _queue_budget, _worker_init, resolve_data_dir
from phase_model import ALIGNED, build_phase, encoder_state


STEPS, MICRO, GLOBAL, SEED = 1000, 8, 16, 17
DEPTHS = (8, 10, 16)
MILESTONES = (0, 250, 500, 750, 1000)
ROOT_OUT = Path("/data2/primus-baseline/loop-v2/stage1")


@functools.lru_cache(maxsize=8)
def _open_image(directory, case):
    return blosc2.open(str(Path(directory) / (case + ".b2nd")), mode="r")


def read_ct(directory, case, start=None, sample_index=None):
    image = _open_image(directory, case)
    if len(image.shape) != 4 or image.shape[0] != 1:
        raise ValueError(f"Invalid CT shape {case}: {image.shape}")
    shape = tuple(int(v) for v in image.shape[1:])
    if start is None:
        rng = np.random.default_rng(np.random.SeedSequence([SEED, sample_index, 7301]))
        start = tuple(int(rng.integers(0, n - 159)) if n >= 160 else -((160 - n) // 2)
                      for n in shape)
    index = (slice(None),) + tuple(slice(max(0, o), min(n, o + 160)) for n, o in zip(shape, start))
    crop = np.ascontiguousarray(image[index], dtype=np.float32)
    if crop.shape != (1, 160, 160, 160):
        pads = [(0, 0)] + [(max(0, -o), max(0, o + 160 - n)) for n, o in zip(shape, start)]
        crop = np.pad(crop, pads, constant_values=0)
    if crop.shape != (1, 160, 160, 160):
        raise ValueError(f"Invalid training crop {case}: {crop.shape}")
    return torch.from_numpy(crop)


class UnlabeledCT(torch.utils.data.Dataset):
    def __init__(self, directory, cases, rank, world):
        self.directory, self.rank, self.world = str(directory), rank, world
        self.cases = tuple(cases)
        total = STEPS * GLOBAL
        rng = np.random.default_rng(SEED)
        self.order = np.concatenate([rng.permutation(len(cases))
                                     for _ in range(math.ceil(total / len(cases)))])[:total]

    def __len__(self):
        return len(self.order) // self.world

    def __getitem__(self, local):
        slot = (local // MICRO * self.world + self.rank) * MICRO + local % MICRO
        return read_ct(self.directory, self.cases[int(self.order[slot])], sample_index=slot)


class SemanticHead(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.projector, self.pool = foundation._semantic_head(str(device))
        self.to(device=device, dtype=torch.bfloat16).requires_grad_(False)
        self.eval()

    def forward(self, tokens):
        seq = F.linear(tokens, self.projector.weight[:, :, 0, 0, 0], self.projector.bias)
        b, n, _ = seq.shape
        h, d = self.pool.num_heads, self.pool.embed_dim // self.pool.num_heads
        mean = seq.mean(1)
        wq, wk, wv = self.pool.in_proj_weight.chunk(3)
        bq, bk, bv = self.pool.in_proj_bias.chunk(3)
        q = F.linear(mean, wq, bq).reshape(b, h, 1, d)
        k = F.linear(seq, wk, bk).reshape(b, n, h, d).transpose(1, 2)
        v = F.linear(seq, wv, bv).reshape(b, n, h, d).transpose(1, 2)
        pool = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0).reshape(b, h * d)
        return self.pool.out_proj(pool), mean


class Teacher(nn.Module):
    def __init__(self, native, head):
        super().__init__()
        self.native, self.head = native, head
        self.eval().requires_grad_(False)

    def forward(self, ct):
        x, rope = foundation.make_tokens(self.native, ct)
        mids = []
        for i, block in enumerate(self.native.eva.blocks):
            x = block(x, rope=rope)
            if i in (5, 9, 13):
                mids.append(x)
        terminal = self.native.eva.norm(x)
        attn, proj = self.head(terminal)
        return (*mids, terminal, attn, proj)


class AlignObjective(nn.Module):
    def __init__(self, student, head):
        super().__init__()
        self.student, self.head = student, head

    def forward(self, ct, references):
        z1, z2, z3, z = self.student.encode_phases(ct)
        mids = []
        for pred, target in zip((z1, z2, z3), references[:3]):
            shape = (pred.shape[-1],)
            p = F.layer_norm(pred.float(), shape, eps=self.student.norms.eps)
            t = F.layer_norm(target.float(), shape, eps=self.student.norms.eps)
            mids.append(F.mse_loss(p, t))
        dense = 1. - F.cosine_similarity(z.float(), references[3].float(), dim=-1).mean()
        pooled, _ = self.head(z)
        attn = 1. - F.cosine_similarity(pooled.float(), references[4].float(), dim=-1).mean()
        terms = torch.stack((*mids, dense, attn))
        return terms.sum(), terms.detach()


def write_json(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def save_alignment(student, path):
    from safetensors.torch import save_file
    state = {k: t.detach().to(device="cpu", copy=True).contiguous() for k, t in encoder_state(student).items()}
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    save_file(state, str(tmp), metadata={"architecture": "PhaseODE-[3,6,9,11]", "steps": str(STEPS),
              "global_batch": str(GLOBAL), "teacher": str(foundation.WEIGHTS), "decoder": "excluded"})
    os.replace(tmp, path)


def fold_cases():
    fold = json.loads((foundation.DATA / "splits_final.json").read_text())[0]
    train, val = set(fold["train"]), set(fold["val"])
    if len(train) != 391 or len(val) != 98 or train & val:
        raise ValueError("Expected the original disjoint KiTS23 391/98 fold 0")
    return sorted(train)


def blind_images(directory, train_cases, device):
    archive = json.loads((foundation.OUT / "symbasis_stage0.json").read_text())
    records = archive["crop_records"]
    ids = [r["case"] for r in records]
    if (len(ids) != 12 or len(set(ids)) != 12 or not set(ids).issubset(train_cases)
            or ids[:4] != [f"case_{j:05d}" for j in range(4)]):
        raise ValueError("Frozen Stage-0 blind manifest has unexpected patients")
    records = records[4:]
    batch = torch.stack([read_ct(directory, r["case"], start=r["start"]) for r in records])
    return [{k: r[k] for k in ("case", "start")} for r in records], batch.to(device)


def blind_probe(student, probe, images, reference, records):
    target, attn_ref, proj_ref = reference
    output = {}
    original_depth = student.depth
    student.eval()
    try:
        for depth in DEPTHS:
            student.set_depth(depth)
            z, a, p = probe(images)
            denom = torch.linalg.vector_norm(target.float().flatten(1), dim=1)
            rel = torch.linalg.vector_norm((z.float() - target.float()).flatten(1), dim=1) / denom
            values = torch.stack((rel, F.cosine_similarity(a.float(), attn_ref.float(), dim=-1),
                                  F.cosine_similarity(p.float(), proj_ref.float(), dim=-1)), dim=1)
            rows = values.tolist()
            if not all(math.isfinite(v) for row in rows for v in row):
                raise FloatingPointError(f"Nonfinite blind metric at depth {depth}")
            names = ("rel_l2", "cos_attn", "cos_proj")
            output[f"L{depth}"] = {
                "per_case": {r["case"]: dict(zip(names, row)) for r, row in zip(records, rows)},
                "mean": dict(zip(names, (sum(col) / len(rows) for col in zip(*rows))))}
    finally:
        student.set_depth(original_depth).train()
    return output


def run(args):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", args.local_rank if args.local_rank is not None else 0))
    if world not in (1, 2):
        raise ValueError("Expected two synchronous ranks or single GPU 1 with accumulation")
    if world == 1:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is None or visible == "0,1":
            local = 1
        elif visible != "1":
            raise ValueError("Single-device alignment must use physical GPU 1")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if world == 2:
        dist.init_process_group(backend="nccl", device_id=device)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.benchmark = True
    output = Path(args.output_dir).resolve()
    if not output.is_relative_to(ROOT_OUT):
        raise ValueError(f"Stage-1 artifacts must reside under {ROOT_OUT}")
    output.mkdir(parents=True, exist_ok=True)
    result_file = output / "stage1_arm1_align.json"
    weights_file = output / ALIGNED.name
    if result_file.exists() and json.loads(result_file.read_text()).get("status") == "complete" and weights_file.is_file():
        if rank == 0:
            print(f"Existing completed alignment: {weights_file}", flush=True)
        if world > 1:
            dist.destroy_process_group()
        return
    start = time.monotonic()
    train_cases = fold_cases()
    directory = Path(resolve_data_dir()).resolve()
    if not directory.is_relative_to("/dev/shm/loop_v2_kits23"):
        raise RuntimeError(f"Registered RAM-stage dataset unavailable: {directory}")
    data = UnlabeledCT(directory, train_cases, rank, world)
    memory = _queue_budget(MICRO, args.workers, 1)
    options = {"multiprocessing_context": "spawn", "prefetch_factor": memory["prefetch_factor"],
               "worker_init_fn": _worker_init} if args.workers else {}
    loader = torch.utils.data.DataLoader(data, batch_size=MICRO, num_workers=args.workers, pin_memory=True,
              shuffle=False, generator=torch.Generator().manual_seed(SEED), **options)
    iterator = iter(loader)
    native = foundation.load_model()
    for block in native.eva.blocks:
        block.attn.fused_attn = True
    student = build_phase(native).to(device).train()
    student.up_projection.requires_grad_(False)
    head = SemanticHead(device)
    teacher_model = Teacher(native.to(device=device, dtype=torch.bfloat16), head)
    teacher = torch.compile(teacher_model, mode="default", fullgraph=True, dynamic=False)
    objective = AlignObjective(student, head)
    compiled = torch.compile(objective, mode="default", fullgraph=True, dynamic=False)
    train = (DistributedDataParallel(compiled, device_ids=[local], broadcast_buffers=False,
                                     find_unused_parameters=True) if world > 1 else compiled)
    params = [p for p in student.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.lr, betas=(.9, .98), weight_decay=.05, fused=True)
    accum = GLOBAL // (MICRO * world)
    report = {"schema": "phaseode-foundation-alignment-1", "status": "running", "optimizer_step": 0,
              "target_steps": STEPS, "seed": SEED, "architecture": [0, 1, 3, 6, 9, 11, 14, 15],
              "train_split": "KiTS23 fold 0, 391 CTs, uniformly shuffled all-patient cycles",
              "train_volume_reads": "CT .b2nd only; uniformly sampled spatial origins, symmetric zero padding",
              "blind_scope": "The eight frozen Stage-0 crop coordinates are used only for monitoring. Their patients belong to the 391-patient unlabeled training fold.",
              "data_dir": str(directory), "global_batch": GLOBAL, "per_gpu_batch": MICRO, "ranks": world,
              "accumulation": accum, "precision": "BF16 AMP, FlashAttention only, torch.compile(default)",
              "teacher": {"weights": str(foundation.WEIGHTS), "official_keys": 581, "frozen": True},
              "loss": "sum of three channel-normalized phase MSEs at T5/T9/T13 plus one minus mean per-token cosine to T15 plus one minus native pooled cosine",
              "optimizer": {"name": "fused AdamW", "learning_rate": args.lr, "betas": [.9,.98],
                            "weight_decay": .05, "clip_norm": 1.0, "schedule": "constant during alignment"},
              "depth_distribution": "uniform per optimizer step, same seeded choice on both ranks and accumulation microbatches",
              "trainable_encoder_parameters": sum(p.numel() for p in params),
              "transport_parameters": sum(p.numel() for p in student.bridges.parameters()),
              "phase_update": "Uniform interval-centre logical norm interpolation within each original phase, clamped at endpoints. Each generator receives x + eta*(phase_entry-x). Its complete residual is scaled by (tau/r)*(1+tanh(delta)).",
              "milestones": {}, "depth_counts": {str(d): 0 for d in DEPTHS}, "progress": []}
    if rank == 0:
        write_json(result_file, report)
    depth_rng = random.Random(SEED)

    def embeddings(ct):
        z = student.encode(ct)
        a, p = head(z)
        return z, a, p

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        if rank == 0:
            records, images = blind_images(directory, set(train_cases), device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                reference = teacher(images)[3:]
            probe = torch.compile(embeddings, mode="default", fullgraph=True, dynamic=False)
            report["blind_cases"] = records

        def checkpoint(step):
            if world > 1:
                dist.barrier(device_ids=[local])
            if rank == 0:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    report["milestones"][str(step)] = blind_probe(student, probe, images, reference, records)
                report["optimizer_step"] = step
                report["wall_seconds"] = time.monotonic() - start
                write_json(result_file, report)
                mean = {d: item["mean"] for d, item in report["milestones"][str(step)].items()}
                print("ALIGN_MILESTONE " + json.dumps({"step": step, "means": mean}), flush=True)
            if world > 1:
                dist.barrier(device_ids=[local])

        checkpoint(0)
        torch.cuda.reset_peak_memory_stats(device)
        interval = torch.zeros(5, dtype=torch.float32, device=device)
        for step in range(1, STEPS + 1):
            depth = depth_rng.choice(DEPTHS)
            student.set_depth(depth)
            report["depth_counts"][str(depth)] += 1
            optim.zero_grad(set_to_none=True)
            for _ in range(accum):
                ct = next(iterator).to(device, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    with torch.no_grad():
                        targets = teacher(ct)
                    loss, terms = train(ct, targets)
                (loss / accum).backward()
                interval.add_(terms / accum)
                del ct, targets, loss, terms
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True, foreach=True)
            optim.step()
            if step % 25 == 0:
                if world > 1:
                    dist.all_reduce(interval)
                if rank == 0:
                    values = (interval / (world * 25)).tolist()
                    if not all(math.isfinite(v) for v in values):
                        raise FloatingPointError(f"Nonfinite alignment loss at step {step}")
                    row = {"step": step, "mean_loss": sum(values), "terms": dict(zip(
                           ("mid_5", "mid_9", "mid_13", "dense", "attention_pool"), values)),
                           "wall_seconds": time.monotonic() - start}
                    report["progress"].append(row)
                    report["optimizer_step"] = step
                    write_json(result_file, report)
                    print("ALIGN_PROGRESS " + json.dumps(row), flush=True)
                interval.zero_()
            if step in MILESTONES:
                checkpoint(step)
        peak = torch.tensor(torch.cuda.max_memory_allocated(device), dtype=torch.int64, device=device)
        if world > 1:
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        if rank == 0:
            if set(report["milestones"]) != {str(i) for i in MILESTONES}:
                raise RuntimeError("Incomplete predeclared alignment probe")
            save_alignment(student, weights_file)
            report.update(status="complete", optimizer_step=STEPS, images_seen=STEPS * GLOBAL,
                          wall_seconds=time.monotonic() - start, peak_gpu_allocated_bytes=int(peak.item()),
                          checkpoint=str(weights_file), checkpoint_contents="encoder only, excluding PatchDecode")
            write_json(result_file, report)
            print(f"ALIGN_COMPLETE {result_file}", flush=True)
        if world > 1:
            dist.barrier(device_ids=[local])
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(ROOT_OUT))
    parser.add_argument("--local-rank", "--local_rank", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--workers", type=int, default=6, help="pinned CT loader workers per rank")
    parser.add_argument("--lr", type=float, default=1e-4, help="alignment-only constant AdamW learning rate")
    args = parser.parse_args()
    if args.workers < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--workers must be nonnegative and --lr must be finite and positive")
    run(args)


if __name__ == "__main__":
    main()
