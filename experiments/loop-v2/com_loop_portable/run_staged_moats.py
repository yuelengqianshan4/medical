#!/usr/bin/env python3
"""Portable Stage-D Top-Venue Moats Suite (runs on 4090s / 3090 / A6000s):

Moat D1: NoduleMNIST3D B2 Multi-Seed ({17, 29, 43}) + Single-Variable Signed Memory OFF (delta ≡ 0)
         Ablation across Official_S0 (145.29M), H_6x2 (97.88M), H_6x2_MemoryOFF (97.80M), H_4x3 (86.21M).
Moat D2: Singular-Spectrum Inversion & Zero-Training CoM-Fold Verification across TWO Independent
         Pretrained Vision Transformer Backbones:
         (A) 3D Volumetric COLIPRI-CRM / PrimusV1-M (16x EvaBlock, D=864, 6x2 folding)
         (B) 2D Independent Pretrained ViT-Base/16 (12x Block, D=768, 1 + 5x2 + 1 folding)
         comparing Naive_Mean vs Collinear_Shared vs LLM_AttentionHeavy_Rank vs CoM_Fold_Harmonic_OddEven.
"""
import argparse
import copy
import gc
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, roc_auc_score


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]

EXPECTED_SHA = {
    "Official_S0": "97d66586507d1f48577b5149777d02e12d25787435a2a295cac5563df9291c14",
    "H_6x2": "88994512d9f4b83bf0a963b370a2af42f3fb45f8faae9529f6b9fb042994edb0",
    "H_4x3": "b71a288171d3fdfbc1c098ed86ebb30b53ecf5741485234da711c9105eb078aa",
    "nodule": "5dc6f82bdb2b91f300263522aab82f7c034d0b264692f6d5f4c70179ad27f76b",
}
SEED17_B2_STREAM = "18208e38dedf355ce4cfea1b808f6996df40c45f48fe35ff699c719f753a16d9"


def verify_sha(path: Path, expected: str | None = None) -> str:
    with path.open("rb") as f:
        d = file_digest(f, "sha256").hexdigest()
    if expected and d != expected:
        raise ValueError(f"SHA256 mismatch for {path}: got {d}, expected {expected}")
    return d


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def build_primus_official(weights_path: Path):
    """Portable Official COLIPRI-CRM 3D ViT encoder + VLM semantic head without /data2 hardcoding."""
    from safetensors.torch import load_file
    from dynamic_network_architectures.architectures.primus import Primus

    for p in (REPO / "experiments/loop-v2/stage3_clean", REPO / "experiments/loop-v2/stage2", REPO / "trainers", REPO):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
    from clean_models import positioned
    from trainers.colipri_trainer import COLIPRIPrimusTrainer

    raw = load_file(str(weights_path))
    net = Primus(
        input_channels=1,
        embed_dim=864,
        patch_embed_size=(8, 8, 8),
        num_classes=3,
        eva_depth=16,
        eva_numheads=12,
        input_shape=(160, 160, 160),
        use_abs_pos_embed=False,
        use_rot_pos_emb=True,
        drop_path_rate=0.2,
        scale_attn_inner=True,
        init_values=0.1,
    )
    COLIPRIPrimusTrainer.load_pretrained_weights(net, str(weights_path), verbose=False)

    net.eva.grad_checkpointing = False
    for block in net.eva.blocks:
        block.attn.fused_attn = True

    class PortableEncoder(nn.Module):
        def __init__(self, down, eva):
            super().__init__()
            self.down, self.eva = down, eva

        def prefix(self, x):
            x, r, _ = positioned(self.eva, self.down(x))
            for b in self.eva.blocks[:2]:
                x = b(x, rope=r)
            return x, r

        def suffix(self, x, r):
            for b in self.eva.blocks[14:]:
                x = b(x, rope=r)
            return self.eva.norm(x)

        def forward(self, x):
            x, r = self.prefix(x)
            for b in self.eva.blocks[2:14]:
                x = b(x, rope=r)
            return self.suffix(x, r)

    class PortableHead(nn.Module):
        def __init__(self, sd):
            super().__init__()
            w = sd["image_encoder.projector.weight"]
            b = sd["image_encoder.projector.bias"]
            self.proj_w = nn.Parameter(w[:, :, 0, 0, 0].clone(), requires_grad=False)
            self.proj_b = nn.Parameter(b.clone(), requires_grad=False)
            self.pool = nn.MultiheadAttention(embed_dim=768, num_heads=12, batch_first=True)
            pool_sd = {
                "in_proj_weight": sd["image_encoder.pooler.attn.in_proj_weight"],
                "in_proj_bias": sd["image_encoder.pooler.attn.in_proj_bias"],
                "out_proj.weight": sd["image_encoder.pooler.attn.out_proj.weight"],
                "out_proj.bias": sd["image_encoder.pooler.attn.out_proj.bias"],
            }
            self.pool.load_state_dict(pool_sd, strict=True)
            self.eval().requires_grad_(False)

        def forward(self, tokens):
            q = F.linear(tokens, self.proj_w, self.proj_b)
            return self.pool(q.mean(1, keepdim=True), q, q, need_weights=False)[0][:, 0]

    encoder = PortableEncoder(net.down_projection, net.eva).eval().requires_grad_(False)
    head = PortableHead(raw).eval().requires_grad_(False)
    return encoder, head


class ZeroMemory(nn.Module):
    """Exact single-variable delta ≡ 0 ablation of Signed Trajectory Readout Memory."""

    def forward(self, h, f, k):
        return h, torch.zeros_like(h, dtype=torch.float32)


def build_com_loop_from_ckpt(base_encoder, kind: str, ckpt_path: Path, disable_memory: bool = False):
    for p in (REPO / "experiments/loop-v2/com_loop", REPO / "experiments/loop-v2/stage3_clean", REPO):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
    import com_model

    model = com_model.Loop(base_encoder, kind)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    if disable_memory:
        model.memory = ZeroMemory()
    return model


# ==============================================================================
# MOAT D1: NoduleMNIST3D Multi-Seed ({17, 29, 43}) + Memory-OFF Ablation
# ==============================================================================
def load_nodules(path: Path):
    parts = {"train": 1158, "val": 165, "test": 310}
    data = {}
    with np.load(path, allow_pickle=False) as archive:
        for split, count in parts.items():
            x = archive[f"{split}_images"]
            y = archive[f"{split}_labels"].reshape(-1)
            assert x.dtype == np.uint8 and x.shape == (count, 28, 28, 28)
            assert y.shape == (count,) and set(np.unique(y)) == {0, 1}
            data[split] = torch.from_numpy(x), torch.from_numpy(y).float()
    return data


def prepare_nodule(raw: torch.Tensor, device: torch.device):
    x = raw.to(device=device, dtype=torch.float32).unsqueeze(1).div_(127.5).sub_(1.0)
    return F.interpolate(x, size=(64, 64, 64), mode="trilinear", align_corners=False)


def b2_plan(n: int, seed: int):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total = 300 * 32
    indices = torch.cat([torch.randperm(n, generator=gen) for _ in range((total + n - 1) // n)])[:total]
    orientations = torch.randint(32, (total,), generator=gen)
    digest = sha256(indices.numpy().tobytes() + orientations.numpy().tobytes()).hexdigest()
    if seed == 17 and digest != SEED17_B2_STREAM:
        raise ValueError(f"Seed-17 B2 stream mismatch: {digest}")
    base = torch.arange(28**3).reshape(28, 28, 28)
    planes = []
    for flags in range(8):
        axes = tuple(i for i in range(3) if flags & (1 << i))
        flipped = base.flip(axes) if axes else base
        for turns in range(4):
            planes.append(torch.rot90(flipped, turns, (-2, -1)).reshape(-1))
    return indices.reshape(300, 32), orientations.reshape(300, 32), torch.stack(planes), digest


def b2_lrs(step: int):
    if step <= 60:
        return 1e-3, 0.0
    cosine = 0.5 * (1.0 + math.cos(math.pi * (step - 61) / 239.0))
    return 5e-4 * cosine, 1e-4 * min(1.0, (step - 60) / 30.0)


def b2_metrics(labels: np.ndarray, logits: np.ndarray):
    preds = (logits >= 0.0).astype(int)
    return dict(
        auroc=float(roc_auc_score(labels, logits)),
        auprc=float(average_precision_score(labels, logits)),
        acc=float(accuracy_score(labels, preds)),
        balanced_acc=float(balanced_accuracy_score(labels, preds)),
    )


def grad_norm(module: nn.Module) -> float:
    grads = [p.grad.detach() for p in module.parameters() if p.grad is not None]
    if not grads:
        return 0.0
    return float(torch.linalg.vector_norm(torch.stack([g.norm() for g in grads])))


@torch.inference_mode()
def eval_b2(net, clf, batches_and_labels):
    net.eval()
    clf.eval()
    batches, labels = batches_and_labels
    scores = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for x in batches:
            scores.append(clf(net(x).mean(dim=1)).flatten().float())
    logits = torch.cat(scores).cpu().numpy()
    assert np.isfinite(logits).all()
    return b2_metrics(labels, logits), logits


def train_b2_single(name: str, factory, raw, labels, ids, aug, maps, held, seed: int, device: torch.device):
    t0 = time.monotonic()
    pos = int(labels.sum())
    w0 = len(labels) / (2.0 * (len(labels) - pos))
    w1 = len(labels) / (2.0 * pos)
    torch.manual_seed(seed)
    net = factory().to(device).requires_grad_(True)
    n_params = sum(p.numel() for p in net.parameters())
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        clf = nn.Linear(864, 1)
    clf = clf.to(device)
    opt = torch.optim.AdamW(
        [dict(params=clf.parameters()), dict(params=net.parameters())],
        lr=0.0,
        weight_decay=0.01,
        fused=True,
    )
    best_state, best_step, best_val = None, 0, -1.0
    val_hist, tr_hist = [], []
    for step in range(1, 301):
        net.train(step > 60)
        clf.train()
        hlr, elr = b2_lrs(step)
        opt.param_groups[0]["lr"] = hlr
        opt.param_groups[1]["lr"] = elr
        ix = ids[step - 1]
        flat = raw.index_select(0, ix).flatten(1)
        x = flat.gather(1, maps.index_select(0, aug[step - 1])).view(-1, 28, 28, 28)
        x = prepare_nodule(x, device)
        y = labels.index_select(0, ix)
        w = w0 + y * (w1 - w0)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.set_grad_enabled(step > 60):
                tokens = net(x)
            logits = clf(tokens.mean(dim=1)).flatten().float()
            loss = F.binary_cross_entropy_with_logits(logits, y, weight=w)
        loss.backward()
        hn, en, lv = grad_norm(clf), grad_norm(net), float(loss.detach())
        if not all(math.isfinite(v) for v in (hn, en, lv)):
            raise FloatingPointError(f"{name} seed={seed} nonfinite at step {step}")
        opt.step()
        if step == 1 or step % 50 == 0:
            tr_hist.append(dict(step=step, loss=lv, head_grad=hn, enc_grad=en))
        if step % 60 == 0:
            vm, _ = eval_b2(net, clf, held["val"])
            val_hist.append(dict(step=step, metrics=vm))
            if vm["auroc"] > best_val:
                best_val, best_step = vm["auroc"], step
                best_state = [
                    {k: t.detach().to("cpu", copy=True) for k, t in m.state_dict().items()} for m in (net, clf)
                ]
    for m, st in zip((net, clf), best_state):
        m.load_state_dict(st, strict=True)
    test_m, test_logits = eval_b2(net, clf, held["test"])
    del net, clf, opt
    gc.collect()
    torch.cuda.empty_cache()
    return dict(
        parameters=n_params,
        best_step=best_step,
        best_val_auroc=best_val,
        test=test_m,
        test_logits=test_logits.tolist(),
        train_trace=tr_hist,
        val_trace=val_hist,
        wall_s=round(time.monotonic() - t0, 2),
    )


def bootstrap_metrics(labels, logits, idx):
    # Repeated observations carry their multiplicity. Group equal scores once,
    # so AUROC gives ties half credit and AP uses whole score thresholds.
    order = np.argsort(-logits, kind="stable")
    threshold = np.r_[np.diff(logits[order]) != 0, True]
    y = labels[order].astype(np.int64)
    pred = logits[order] >= 0
    chunks = []
    for start in range(0, len(idx), 512):
        sample = idx[start:start + 512]
        counts = np.zeros((len(sample), len(labels)), dtype=np.int64)
        np.add.at(counts, (np.arange(len(sample))[:, None], sample), 1)
        counts = counts[:, order]
        tp = (counts * y).cumsum(1)[:, threshold]
        fp = counts.cumsum(1)[:, threshold] - tp
        positives, negatives = tp[:, -1], fp[:, -1]
        dt = np.diff(tp, axis=1, prepend=0)
        df = np.diff(fp, axis=1, prepend=0)
        auc = ((tp - 0.5 * dt) * df).sum(1) / (positives * negatives)
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) > 0)
        ap = (precision * dt).sum(1) / positives
        hit = (counts * (pred & (y == 1))).sum(1)
        tn = (counts * (~pred & (y == 0))).sum(1)
        chunks.append(np.stack([auc, ap, (hit + tn) / len(labels),
                                .5 * (hit / positives + tn / negatives)], axis=1))
    return np.concatenate(chunks)


def paired_multiseed_ci(labels: np.ndarray, logits_by_seed_a: list[np.ndarray], logits_by_seed_b: list[np.ndarray], draws: int = 10000):
    rng = np.random.default_rng(17)
    n = len(labels)
    idx = rng.integers(0, n, size=(draws, n))
    idx = idx[labels[idx].min(1) != labels[idx].max(1)]
    deltas, boots = [], []
    for za, zb in zip(logits_by_seed_a, logits_by_seed_b):
        a, b = b2_metrics(labels, za), b2_metrics(labels, zb)
        deltas.append([100 * (b[m] - a[m]) for m in a])
        boots.append(100 * (bootstrap_metrics(labels, zb, idx) - bootstrap_metrics(labels, za, idx)))
    out = {}
    for metric, pt_diffs, arr in zip(a, np.asarray(deltas).T, np.mean(boots, axis=0).T):
        out[metric] = dict(
            mean_delta_pp=float(np.mean(pt_diffs)),
            per_seed_delta_pp=pt_diffs.tolist(),
            ci95_pp=np.percentile(arr, [2.5, 97.5]).tolist(),
            prob_positive=float(np.mean(arr > 0.0)),
        )
    return out


def run_moat_d1(args, base_encoder, device: torch.device):
    verify_sha(args.nodule, EXPECTED_SHA["nodule"])
    verify_sha(args.weights, EXPECTED_SHA["Official_S0"])
    verify_sha(args.h6x2, EXPECTED_SHA["H_6x2"])
    verify_sha(args.h4x3, EXPECTED_SHA["H_4x3"])

    data = load_nodules(args.nodule)
    raw_cpu, y_cpu = data["train"]
    held = {
        s: ([prepare_nodule(x, device) for x in data[s][0].split(32)], data[s][1].numpy()) for s in ("val", "test")
    }
    raw = raw_cpu.to(device)
    labels = y_cpu.to(device)
    test_labels = held["test"][1]

    factories = {
        "Official_S0": lambda: copy.deepcopy(base_encoder),
        "H_6x2": lambda: build_com_loop_from_ckpt(base_encoder, "6x2-IndepOddEven", args.h6x2, disable_memory=False),
        "H_6x2_MemoryOFF": lambda: build_com_loop_from_ckpt(
            base_encoder, "6x2-IndepOddEven", args.h6x2, disable_memory=True
        ),
        "H_4x3": lambda: build_com_loop_from_ckpt(base_encoder, "4x3", args.h4x3, disable_memory=False),
    }

    rates = [float(getattr(b.drop_path1, "drop_prob", 0.0)) for b in base_encoder.eva.blocks]
    np.testing.assert_allclose(rates, np.linspace(0, 0.2, 16), rtol=1e-6)
    seeds = [17, 29, 43]
    out_path = args.out / "STAGE_D_NODULE_MULTISEED_AND_MEMORY_ABLATION.json"
    report = dict(
        status="running",
        host=os.uname().nodename,
        gpu=torch.cuda.get_device_name(device),
        seeds=seeds,
        drop_path=rates,
        batch=32, steps=300, encoder_start_step=61,
        arms=list(factories.keys()),
        per_seed={},
        test_labels=test_labels.astype(int).tolist(),
        dataset_sha256=EXPECTED_SHA["nodule"],
        device_uuid=os.environ.get("CUDA_VISIBLE_DEVICES"),
    )
    save_json(out_path, report)

    for seed in seeds:
        ids_cpu, aug_cpu, maps_cpu, stream_sha = b2_plan(len(raw_cpu), seed)
        ids, aug, maps = ids_cpu.to(device), aug_cpu.to(device), maps_cpu.to(device)
        report["per_seed"][str(seed)] = dict(stream_sha256=stream_sha, models={})
        for arm_name, fn in factories.items():
            print(f"[Moat D1] seed={seed} arm={arm_name} ...", flush=True)
            row = train_b2_single(arm_name, fn, raw, labels, ids, aug, maps, held, seed, device)
            report["per_seed"][str(seed)]["models"][arm_name] = row
            save_json(out_path, report)
            print(f"[Moat D1] seed={seed} arm={arm_name} -> test={row['test']}", flush=True)

    summary = {}
    for arm_name in factories:
        summary[arm_name] = {
            "parameters": report["per_seed"]["17"]["models"][arm_name]["parameters"],
        }
        for m in ("auroc", "auprc", "acc", "balanced_acc"):
            vals = [100.0 * report["per_seed"][str(s)]["models"][arm_name]["test"][m] for s in seeds]
            summary[arm_name][m] = dict(
                mean_pct=float(np.mean(vals)),
                std_pct=float(np.std(vals, ddof=1)),
                per_seed_pct=vals,
            )

    def get_logits(arm_name):
        return [np.asarray(report["per_seed"][str(s)]["models"][arm_name]["test_logits"], dtype=float) for s in seeds]

    report["summary_3seed"] = summary
    report["paired_contrasts_3seed"] = {
        "H_6x2_minus_Official_S0": paired_multiseed_ci(test_labels, get_logits("Official_S0"), get_logits("H_6x2")),
        "H_6x2_minus_H_6x2_MemoryOFF": paired_multiseed_ci(
            test_labels, get_logits("H_6x2_MemoryOFF"), get_logits("H_6x2")
        ),
        "H_4x3_minus_Official_S0": paired_multiseed_ci(test_labels, get_logits("Official_S0"), get_logits("H_4x3")),
    }
    report["status"] = "complete"
    save_json(out_path, report)
    return report


# ==============================================================================
# MOAT D2: Singular-Spectrum Inversion & Zero-Training CoM-Fold on 2 Backbones
# ==============================================================================
def top_left(y: torch.Tensor, k: int):
    if y.size(0) <= y.size(1):
        ev, v = torch.linalg.eigh(y @ y.T)
        u = v[:, -k:]
    else:
        ev, v = torch.linalg.eigh(y.T @ y)
        u = (y @ v[:, -k:]) / ev[-k:].clamp_min(1e-24).sqrt()
    return u.flip(1).contiguous(), ev.flip(0).clamp_min(0)


def harmonic_factors(h0: torch.Tensor, h1: torch.Tensor):
    h0, h1 = h0.double(), h1.double()
    eye = 1e-6 * torch.trace(h0 + h1) / h0.size(0) * torch.eye(h0.size(0), dtype=torch.float64, device=h0.device)
    h0, h1 = h0 + eye, h1 + eye
    chol = torch.linalg.cholesky(h0 + h1)
    f0 = h1 @ torch.cholesky_solve(torch.linalg.cholesky(h0), chol)
    f1 = h0 @ torch.cholesky_solve(torch.linalg.cholesky(h1), chol)
    lp = torch.linalg.cholesky(f0 @ f0.T + f1 @ f1.T + eye)
    return h0, h1, chol, lp


def fold_pair_matrix(w0: torch.Tensor, w1: torch.Tensor, factors, r: int, mode: str):
    h0, h1, chol, lp = factors
    w0, w1 = w0.double(), w1.double()

    def center(a, b):
        return torch.cholesky_solve((a @ h0 + b @ h1).T, chol).T.contiguous()

    if mode == "naive_mean":
        c = 0.5 * (w0 + w1)
        z0 = torch.zeros_like(w0)
        return (c + z0).float(), (c + z0).float(), 1.0
    delta = w1 - w0
    if mode == "collinear_shared":
        u, sq = top_left(delta @ lp, r)
        c = center(w0, w1)
        p0 = u @ (u.T @ (w0 - c))
        p1 = u @ (u.T @ (w1 - c))
        retained = float(sq[:r].sum() / sq.sum().clamp_min(1e-20))
        return (c + p0).float(), (c + p1).float(), retained
    elif mode in ("com_fold_oddeven", "llm_attn_heavy"):
        u, sq = top_left(delta @ lp, 2 * r)
        even, odd = u[:, 1::2], u[:, ::2]
        a0, b0 = even.T @ delta, -even
        a1, b1 = odd.T @ delta, odd
        c = center(w0 - b0 @ a0, w1 - b1 @ a1)
        retained = float(sq[: 2 * r].sum() / sq.sum().clamp_min(1e-20))
        return (c + b0 @ a0).float(), (c + b1 @ a1).float(), retained
    raise ValueError(mode)


@torch.no_grad()
def evaluate_3d_primus_folding(base_encoder, head, nodule_path: Path, device: torch.device):
    """Zero-training spectrum & folding comparison on 3D COLIPRI-CRM (16x EvaBlock, 6x2)."""
    data = load_nodules(nodule_path)
    # 48 train volumes for uncentered input second moments H, 32 unseen val volumes for zero-training audit!
    cal_x = F.interpolate(
        data["train"][0][:48].to(device=device, dtype=torch.float32).unsqueeze(1).div_(127.5).sub_(1.0),
        size=(96, 96, 96),
        mode="trilinear",
        align_corners=False,
    )
    val_x = F.interpolate(
        data["val"][0][:32].to(device=device, dtype=torch.float32).unsqueeze(1).div_(127.5).sub_(1.0),
        size=(96, 96, 96),
        mode="trilinear",
        align_corners=False,
    )
    enc = copy.deepcopy(base_encoder).to(device).eval()
    head = copy.deepcopy(head).to(device).eval()

    mats = ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj", "mlp.fc1_g", "mlp.fc1_x", "mlp.fc2")
    mom_idx = (0, 0, 0, 1, 2, 2, 3)
    moments = {}
    hooks = []

    for i in range(12):
        blk = enc.eva.blocks[i + 2]
        for slot, sub_name in ((0, "attn.q_proj"), (1, "attn.proj"), (2, "mlp.fc1_g"), (3, "mlp.fc2")):
            key = (i, slot)

            def make_hook(k):
                def _hook(_m, inp):
                    z = inp[0].detach().reshape(-1, inp[0].shape[-1]).double()
                    g = (z.T @ z) / max(len(z), 1)
                    moments[k] = g if k not in moments else (moments[k] + g)

                return _hook

            hooks.append(blk.get_submodule(sub_name).register_forward_pre_hook(make_hook(key)))

    for chunk in cal_x.split(4):
        _ = enc(chunk)
    for h in hooks:
        h.remove()

    # 1. Singular-spectrum energy retention by projection type at rank k in {16, 32, 48, 64}
    spectrum_by_module = {name: {str(k): [] for k in (16, 32, 48, 64)} for name in mats}
    factors_cache = {}
    for j in range(6):
        for m, path in enumerate(mats):
            s = mom_idx[m]
            if (j, s) not in factors_cache:
                factors_cache[(j, s)] = harmonic_factors(moments[(j, s)], moments[(j + 6, s)])
            _, _, _, lp = factors_cache[(j, s)]
            w0 = enc.eva.blocks[j + 2].get_submodule(path).weight.double()
            w1 = enc.eva.blocks[j + 8].get_submodule(path).weight.double()
            _, sq = top_left((w1 - w0) @ lp, 128)
            tot = float(sq.sum().clamp_min(1e-20))
            for k in (16, 32, 48, 64):
                spectrum_by_module[path][str(k)].append(float(sq[:k].sum() / tot))

    spectrum_summary = {
        path: {rk: float(np.mean(vals)) for rk, vals in by_r.items()} for path, by_r in spectrum_by_module.items()
    }

    # Reference teacher embeddings on unseen val volumes
    ref_tokens, ref_vlm = [], []
    for chunk in val_x.split(4):
        tok = enc(chunk)
        ref_tokens.append(F.normalize(tok.float(), dim=-1).cpu())
        ref_vlm.append(F.normalize(head(tok).float(), dim=-1).cpu())
    ref_tokens = torch.cat(ref_tokens, dim=0)
    ref_vlm = torch.cat(ref_vlm, dim=0)

    # Calibration feature stats per loop for REPAIR (matching Stage A)
    def eval_folded_variant(mode: str, ranks: tuple[int, ...]):
        student = copy.deepcopy(enc).to(device).eval()
        for j in range(6):
            for m, path in enumerate(mats):
                s = mom_idx[m]
                fac = factors_cache[(j, s)]
                w0 = enc.eva.blocks[j + 2].get_submodule(path).weight
                w1 = enc.eva.blocks[j + 8].get_submodule(path).weight
                nw0, nw1, _ = fold_pair_matrix(w0, w1, fac, ranks[m], mode)
                student.eva.blocks[j + 2].get_submodule(path).weight.copy_(nw0)
                student.eva.blocks[j + 8].get_submodule(path).weight.copy_(nw1)

        # Fit channelwise REPAIR mean/std on cal_x (zero gradient steps)
        t_out1, t_out2, s_out1, s_out2 = [], [], [], []
        for chunk in cal_x[:16].split(4):
            xt, rt = enc.prefix(chunk)
            xs, rs = student.prefix(chunk)
            for b in enc.eva.blocks[2:8]:
                xt = b(xt, rope=rt)
            for b in student.eva.blocks[2:8]:
                xs = b(xs, rope=rs)
            t_out1.append(xt.float().cpu())
            s_out1.append(xs.float().cpu())
            for b in enc.eva.blocks[8:14]:
                xt = b(xt, rope=rt)
            for b in student.eva.blocks[8:14]:
                xs = b(xs, rope=rs)
            t_out2.append(xt.float().cpu())
            s_out2.append(xs.float().cpu())

        def affine_params(t_list, s_list):
            tt = torch.cat(t_list).reshape(-1, 864)
            ss = torch.cat(s_list).reshape(-1, 864)
            mt, st = tt.mean(0), tt.std(0).clamp_min(1e-6)
            ms, ss_std = ss.mean(0), ss.std(0).clamp_min(1e-6)
            scale = (st / ss_std).to(device)
            offset = (mt - scale.cpu() * ms).to(device)
            return scale, offset

        sc1, of1 = affine_params(t_out1, s_out1)
        # Re-run loop 2 calibration after loop 1 REPAIR!
        t_out2b, s_out2b = [], []
        for chunk in cal_x[:16].split(4):
            xt, rt = enc.prefix(chunk)
            xs, rs = student.prefix(chunk)
            for b in enc.eva.blocks[2:8]:
                xt = b(xt, rope=rt)
            for b in student.eva.blocks[2:8]:
                xs = b(xs, rope=rs)
            xs = (xs.float() * sc1 + of1).to(xs.dtype)
            for b in enc.eva.blocks[8:14]:
                xt = b(xt, rope=rt)
            for b in student.eva.blocks[8:14]:
                xs = b(xs, rope=rs)
            t_out2b.append(xt.float().cpu())
            s_out2b.append(xs.float().cpu())
        sc2, of2 = affine_params(t_out2b, s_out2b)

        st_tokens, st_vlm = [], []
        for chunk in val_x.split(4):
            xs, rs = student.prefix(chunk)
            for b in student.eva.blocks[2:8]:
                xs = b(xs, rope=rs)
            xs = (xs.float() * sc1 + of1).to(xs.dtype)
            for b in student.eva.blocks[8:14]:
                xs = b(xs, rope=rs)
            xs = (xs.float() * sc2 + of2).to(xs.dtype)
            tok = student.suffix(xs, rs)
            st_tokens.append(F.normalize(tok.float(), dim=-1).cpu())
            st_vlm.append(F.normalize(head(tok).float(), dim=-1).cpu())
        st_tokens = torch.cat(st_tokens, dim=0)
        st_vlm = torch.cat(st_vlm, dim=0)
        dense_cos = float((ref_tokens * st_tokens).sum(-1).mean())
        vlm_cos = float((ref_vlm * st_vlm).sum(-1).mean())
        del student
        return dict(ranks=list(ranks), nominal_adapter_params=12 * (1728 * sum(ranks[:4]) + 3168 * sum(ranks[4:])), zero_train_vlm_cos=vlm_cos, zero_train_dense_cos=dense_cos)

    inv_ranks = (16, 16, 32, 32, 32, 32, 48)
    # These preset rank tables have different parameter costs. Record both.
    llm_ranks = (48, 48, 44, 44, 20, 20, 16)

    variants = {
        "Naive_Uniform_Mean": eval_folded_variant("naive_mean", (0,) * 7),
        "Collinear_Shared_Subspace": eval_folded_variant("collinear_shared", inv_ranks),
        "LLM_AttentionHeavy_OddEven": eval_folded_variant("llm_attn_heavy", llm_ranks),
        "CoM_Fold_Inverted_Harmonic_OddEven": eval_folded_variant("com_fold_oddeven", inv_ranks),
    }
    del enc, head
    gc.collect()
    torch.cuda.empty_cache()
    return dict(
        backbone="COLIPRI-CRM / PrimusV1-M (3D Volumetric Eva-02 ViT, 16 blocks, D=864, 2+6x2+2)",
        singular_spectrum_retention_by_rank=spectrum_summary,
        zero_training_folding_variants=variants,
    )


@torch.no_grad()
def evaluate_second_backbone_2d_vit(model_name: str, nodule_path: Path, device: torch.device):
    """Independent 2D Pretrained Vision Transformer (timm ViT / EVA-02, 12 blocks -> 1 + 5x2 + 1)."""
    import timm

    model = timm.create_model(model_name, pretrained=True).to(device).eval()
    cfg = model.pretrained_cfg
    img_size = cfg.get("input_size", (3, 224, 224))[-1]
    dim = model.embed_dim
    assert len(model.blocks) == 12, f"Expected 12-block ViT, got {len(model.blocks)}"

    # Build 128 calibration & 128 unseen validation 3-channel (axial/coronal/sagittal) CT images from NoduleMNIST3D
    data = load_nodules(nodule_path)

    def make_2d_slices(vols: torch.Tensor):
        c = vols.shape[-1] // 2
        rgb = torch.stack([vols[:, c, :, :], vols[:, :, c, :], vols[:, :, :, c]], dim=1).float()
        rgb = rgb.div_(127.5).sub_(1.0)
        return F.interpolate(rgb, size=(img_size, img_size), mode="bilinear", align_corners=False)

    cal_imgs = make_2d_slices(data["train"][0][:128]).to(device)
    val_imgs = make_2d_slices(data["val"][0][:128]).to(device)

    # Split fused qkv [3D, D] into explicit q, k, v Linear layers so Q/K/V/Out/FC1/FC2 match 1-to-1!
    def split_qkv_blocks(vit):
        vit = copy.deepcopy(vit)
        for blk in vit.blocks:
            if hasattr(blk.attn, "qkv"):
                qkv = blk.attn.qkv
                d = qkv.in_features
                has_b = qkv.bias is not None
                q = nn.Linear(d, d, bias=has_b, device=qkv.weight.device, dtype=qkv.weight.dtype)
                k = nn.Linear(d, d, bias=has_b, device=qkv.weight.device, dtype=qkv.weight.dtype)
                v = nn.Linear(d, d, bias=has_b, device=qkv.weight.device, dtype=qkv.weight.dtype)
                q.weight.copy_(qkv.weight[:d])
                k.weight.copy_(qkv.weight[d : 2 * d])
                v.weight.copy_(qkv.weight[2 * d :])
                if has_b:
                    q.bias.copy_(qkv.bias[:d])
                    k.bias.copy_(qkv.bias[d : 2 * d])
                    v.bias.copy_(qkv.bias[2 * d :])

                class SplitQKV(nn.Module):
                    def __init__(self, ql, kl, vl):
                        super().__init__()
                        self.q_proj, self.k_proj, self.v_proj = ql, kl, vl

                    def forward(self, z):
                        return torch.cat([self.q_proj(z), self.k_proj(z), self.v_proj(z)], dim=-1)

                blk.attn.qkv = SplitQKV(q, k, v)
        return vit

    teacher = split_qkv_blocks(model).to(device).eval()
    has_swiglu = hasattr(teacher.blocks[0].mlp, "fc1_g")
    if has_swiglu:
        mats = ("attn.qkv.q_proj", "attn.qkv.k_proj", "attn.qkv.v_proj", "attn.proj", "mlp.fc1_g", "mlp.fc1_x", "mlp.fc2")
        mom_idx = (0, 0, 0, 1, 2, 2, 3)
        hook_specs = ((0, "attn.qkv.q_proj"), (1, "attn.proj"), (2, "mlp.fc1_g"), (3, "mlp.fc2"))
        inv_ranks = (16, 16, 32, 32, 32, 32, 48)
        llm_ranks = (48, 48, 44, 44, 20, 20, 16)
    else:
        mats = ("attn.qkv.q_proj", "attn.qkv.k_proj", "attn.qkv.v_proj", "attn.proj", "mlp.fc1", "mlp.fc2")
        mom_idx = (0, 0, 0, 1, 2, 3)
        hook_specs = ((0, "attn.qkv.q_proj"), (1, "attn.proj"), (2, "mlp.fc1"), (3, "mlp.fc2"))
        inv_ranks = (16, 16, 32, 32, 48, 48)
        llm_ranks = (56, 56, 48, 48, 24, 16)

    # Fold blocks [1..10] -> 5 shared layers x 2 loops (Prelude=[0], Core=[1..5]^2, Coda=[11])
    moments = {}
    hooks = []
    for i in range(10):
        blk = teacher.blocks[i + 1]
        for slot, sub_name in hook_specs:
            key = (i, slot)

            def make_hook(k):
                def _hook(_m, inp):
                    z = inp[0].detach().reshape(-1, inp[0].shape[-1]).double()
                    g = (z.T @ z) / max(len(z), 1)
                    moments[k] = g if k not in moments else (moments[k] + g)

                return _hook

            hooks.append(blk.get_submodule(sub_name).register_forward_pre_hook(make_hook(key)))

    for chunk in cal_imgs.split(16):
        _ = teacher.forward_features(chunk)
    for h in hooks:
        h.remove()

    spectrum_by_module = {name: {str(k): [] for k in (16, 32, 48, 64)} for name in mats}
    factors_cache = {}
    for j in range(5):
        for m, path in enumerate(mats):
            s = mom_idx[m]
            if (j, s) not in factors_cache:
                factors_cache[(j, s)] = harmonic_factors(moments[(j, s)], moments[(j + 5, s)])
            _, _, _, lp = factors_cache[(j, s)]
            w0 = teacher.blocks[j + 1].get_submodule(path).weight.double()
            w1 = teacher.blocks[j + 6].get_submodule(path).weight.double()
            _, sq = top_left((w1 - w0) @ lp, 128)
            tot = float(sq.sum().clamp_min(1e-20))
            for k in (16, 32, 48, 64):
                spectrum_by_module[path][str(k)].append(float(sq[:k].sum() / tot))

    spectrum_summary = {
        path: {rk: float(np.mean(vals)) for rk, vals in by_r.items()} for path, by_r in spectrum_by_module.items()
    }

    ref_dense, ref_pooled = [], []
    for chunk in val_imgs.split(16):
        feat = teacher.forward_features(chunk)
        pooled = teacher.forward_head(feat, pre_logits=True)
        ref_dense.append(F.normalize(feat.float(), dim=-1).cpu())
        ref_pooled.append(F.normalize(pooled.float(), dim=-1).cpu())
    ref_dense = torch.cat(ref_dense, dim=0)
    ref_pooled = torch.cat(ref_pooled, dim=0)

    def forward_split_stages(vit, imgs, sc1=None, of1=None, sc2=None, of2=None):
        x = vit.patch_embed(imgs)
        x = vit._pos_embed(x)
        x = vit.patch_drop(x)
        x = vit.norm_pre(x)
        rope = getattr(vit, "rope", None)
        kw = {"rope": rope} if rope is not None else {}

        def run_blk(b, z):
            try:
                return b(z, **kw) if kw else b(z)
            except TypeError:
                return b(z)

        x = run_blk(vit.blocks[0], x)
        for b in vit.blocks[1:6]:
            x = run_blk(b, x)
        if sc1 is not None:
            x = (x.float() * sc1 + of1).to(x.dtype)
        h1 = x
        for b in vit.blocks[6:11]:
            x = run_blk(b, x)
        if sc2 is not None:
            x = (x.float() * sc2 + of2).to(x.dtype)
        h2 = x
        out = vit.norm(run_blk(vit.blocks[11], x))
        return h1, h2, out

    def eval_variant(mode: str, ranks: tuple[int, ...]):
        student = copy.deepcopy(teacher).to(device).eval()
        for j in range(5):
            for m, path in enumerate(mats):
                s = mom_idx[m]
                fac = factors_cache[(j, s)]
                w0 = teacher.blocks[j + 1].get_submodule(path).weight
                w1 = teacher.blocks[j + 6].get_submodule(path).weight
                nw0, nw1, _ = fold_pair_matrix(w0, w1, fac, ranks[m], mode)
                student.blocks[j + 1].get_submodule(path).weight.copy_(nw0)
                student.blocks[j + 6].get_submodule(path).weight.copy_(nw1)

        t1, s1 = [], []
        for chunk in cal_imgs[:64].split(16):
            th1, _, _ = forward_split_stages(teacher, chunk)
            sh1, _, _ = forward_split_stages(student, chunk)
            t1.append(th1.float().cpu())
            s1.append(sh1.float().cpu())

        def fit_aff(tl, sl):
            tt = torch.cat(tl).reshape(-1, dim)
            ss = torch.cat(sl).reshape(-1, dim)
            sc = (tt.std(0).clamp_min(1e-6) / ss.std(0).clamp_min(1e-6)).to(device)
            of = (tt.mean(0) - sc.cpu() * ss.mean(0)).to(device)
            return sc, of

        sc1, of1 = fit_aff(t1, s1)
        t2, s2 = [], []
        for chunk in cal_imgs[:64].split(16):
            _, th2, _ = forward_split_stages(teacher, chunk)
            _, sh2, _ = forward_split_stages(student, chunk, sc1=sc1, of1=of1)
            t2.append(th2.float().cpu())
            s2.append(sh2.float().cpu())
        sc2, of2 = fit_aff(t2, s2)

        st_dense, st_pooled = [], []
        for chunk in val_imgs.split(16):
            _, _, feat = forward_split_stages(student, chunk, sc1=sc1, of1=of1, sc2=sc2, of2=of2)
            pooled = student.forward_head(feat, pre_logits=True)
            st_dense.append(F.normalize(feat.float(), dim=-1).cpu())
            st_pooled.append(F.normalize(pooled.float(), dim=-1).cpu())
        st_dense = torch.cat(st_dense, dim=0)
        st_pooled = torch.cat(st_pooled, dim=0)
        return dict(
            ranks=list(ranks),
            nominal_adapter_params=10 * sum(r * sum(teacher.blocks[1].get_submodule(path).weight.shape) for r, path in zip(ranks, mats)),
            zero_train_pooled_cos=float((ref_pooled * st_pooled).sum(-1).mean()),
            zero_train_dense_cos=float((ref_dense * st_dense).sum(-1).mean()),
        )

    variants = {
        "Naive_Uniform_Mean": eval_variant("naive_mean", (0,) * len(mats)),
        "Collinear_Shared_Subspace": eval_variant("collinear_shared", inv_ranks),
        "LLM_AttentionHeavy_OddEven": eval_variant("llm_attn_heavy", llm_ranks),
        "CoM_Fold_Inverted_Harmonic_OddEven": eval_variant("com_fold_oddeven", inv_ranks),
    }
    return dict(
        backbone=f"Independent 2D Pretrained {model_name} (12 blocks, D={dim}, 1+5x2+1 folding)",
        singular_spectrum_retention_by_rank=spectrum_summary,
        zero_training_folding_variants=variants,
    )


def run_moat_d2(args, base_encoder, head, device: torch.device):
    out_path = args.out / "STAGE_D_SECOND_BACKBONE_SPECTRUM_AND_FOLDING.json"
    report = dict(
        status="running",
        host=os.uname().nodename,
        gpu=torch.cuda.get_device_name(device),
        backbones={},
    )
    save_json(out_path, report)
    print("[Moat D2] Auditing 3D COLIPRI-CRM / PrimusV1-M spectrum & zero-train folding ...", flush=True)
    report["backbones"]["3D_COLIPRI_CRM_PrimusV1M"] = evaluate_3d_primus_folding(
        base_encoder, head, args.nodule, device
    )
    save_json(out_path, report)

    for second_name in args.second_backbones:
        print(f"[Moat D2] Auditing independent 2D backbone {second_name} ...", flush=True)
        report["backbones"][second_name] = evaluate_second_backbone_2d_vit(second_name, args.nodule, device)
        save_json(out_path, report)

    report["status"] = "complete"
    save_json(out_path, report)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True, help="Path to model.safetensors")
    ap.add_argument("--h6x2", type=Path, required=True, help="Path to H_6x2.pt")
    ap.add_argument("--h4x3", type=Path, required=True, help="Path to H_4x3.pt")
    ap.add_argument("--nodule", type=Path, required=True, help="Path to nodulemnist3d.npz")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for Stage-D JSON artifacts")
    ap.add_argument(
        "--second-backbones",
        nargs="+",
        default=["vit_base_patch16_clip_224.openai"],
        help="Independent pretrained timm ViT backbones for Moat D2",
    )
    ap.add_argument("--moat", choices=["all", "d1", "d2"], default="all")
    args = ap.parse_args()

    device = torch.device("cuda", 0)
    print("Building portable COLIPRI-CRM Official Encoder + VLM Head ...", flush=True)
    verify_sha(args.weights, EXPECTED_SHA["Official_S0"])
    verify_sha(args.nodule, EXPECTED_SHA["nodule"])
    base_encoder, head = build_primus_official(args.weights)

    if args.moat in ("all", "d2"):
        run_moat_d2(args, base_encoder, head, device)
    if args.moat in ("all", "d1"):
        from torch.nn.attention import sdpa_kernel, SDPBackend
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            run_moat_d1(args, base_encoder, device)
    print("Stage-D Moats COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
