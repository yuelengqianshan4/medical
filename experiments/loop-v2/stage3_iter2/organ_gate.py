"""Fit the organ-specific gate on two passes over real training-fold windows."""

import math
import time

import numpy as np
import torch
from scipy.stats import rankdata
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from iter2_runtime import io_slot
from models_iter2 import route_scores, select_thresholds
from organ_data import BATCH, SEED, read_windows, volume, windows, write_json
from organ_loss import region_targets, window_losses


def auc(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels, dtype=bool)
    n = int(labels.sum())
    m = len(labels) - n
    if not n or not m:
        return None
    return float((rankdata(scores)[labels].sum() - n * (n + 1) / 2) / (n * m))


def entries_for(study, cases):
    with io_slot():
        return [(case, start) for case in cases for start in windows(volume(study, case, "ct").shape)]


def window_batch(study, entries, labels=False):
    with io_slot():
        images, masks = read_windows(study, entries, with_labels=labels)
    ct = torch.from_numpy(images).to(device="cuda", dtype=torch.bfloat16)
    target = region_targets(torch.from_numpy(masks).to("cuda"), len(study.regions)) if labels else None
    return ct, target


@torch.inference_mode()
def fit_targets(net, study, entries):
    channels = len(study.regions)
    parts = []
    for offset in range(0, len(entries), BATCH):
        ct, y = window_batch(study, entries[offset:offset + BATCH], labels=True)
        with torch.autocast("cuda", dtype=torch.bfloat16), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            state = net.prefix(ct)
            shallow = window_losses(net.finish(*state, 8)[:, :channels], y)
            deep = window_losses(net.finish(*state, 16)[:, :channels], y)
        fg = y[:, 0].flatten(1).any(1)
        mass = y[:, -1].flatten(1).any(1)
        parts.append(torch.stack((fg.float(), mass.float(), shallow - deep), dim=-1).cpu().numpy())
    values = np.concatenate(parts)
    if not np.isfinite(values).all() or not values[:, 0].any():
        raise ValueError("Invalid real-window targets for the organ gate")
    return values[:, 0].astype(bool), values[:, 1].astype(bool), values[:, 2]


def optimize_gate(net, study, entries, fg, mass, hard):
    gate = net.gate.train().requires_grad_(True)
    if {id(p) for p in net.parameters() if p.requires_grad} != {id(p) for p in gate.parameters()}:
        raise RuntimeError("Organ gate optimizer must own only gate parameters")
    optimizer = torch.optim.AdamW(gate.parameters(), lr=2e-3, weight_decay=1e-2, fused=True)
    total_steps = 2 * math.ceil(len(entries) / BATCH)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    target = np.stack((fg, mass, hard), axis=1).astype(np.float32)
    epochs = []
    for epoch in range(2):
        order = np.random.default_rng([SEED, epoch]).permutation(len(entries))
        total_loss = torch.zeros((), device="cuda")
        for offset in range(0, len(order), BATCH):
            indices = order[offset:offset + BATCH]
            ct, _ = window_batch(study, [entries[i] for i in indices])
            y = torch.from_numpy(target[indices]).to("cuda")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                with torch.no_grad():
                    h6 = net.prefix(ct)[0]
                scores = gate(h6).float()
            fg_loss = F.binary_cross_entropy_with_logits(scores[:, 0], y[:, 0], weight=1 + 3 * y[:, 1])
            mass_loss = F.binary_cross_entropy_with_logits(scores[:, 1], y[:, 1])
            hard_bce = F.binary_cross_entropy_with_logits(scores[:, 2], y[:, 2], reduction="none")
            hard_loss = (hard_bce * y[:, 0]).sum() / y[:, 0].sum().clamp_min(1)
            loss = fg_loss + mass_loss + hard_loss
            loss.backward()
            torch._assert_async(torch.isfinite(loss), "Non-finite organ gate objective")
            optimizer.step()
            scheduler.step()
            total_loss += loss.detach() * len(indices)
        epochs.append(dict(epoch=epoch + 1, observed_windows=len(order), mean_loss=float(total_loss / len(order))))
        print(study.dataset, "gate", epochs[-1], flush=True)
    if any(p.grad is not None for n, p in net.named_parameters() if not n.startswith("gate.")):
        raise RuntimeError("Frozen organ backbone received a gate gradient")
    gate.eval().requires_grad_(False)
    return epochs


@torch.inference_mode()
def calibrate(net, study, entries, directory):
    values = []
    for offset in range(0, len(entries), BATCH):
        ct, y = window_batch(study, entries[offset:offset + BATCH], labels=True)
        with torch.autocast("cuda", dtype=torch.bfloat16), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            scores = net.gate(net.prefix(ct)[0]).float()
        keep, deep = route_scores(scores)
        fg = y[:, 0].flatten(1).any(1)
        mass = y[:, -1].flatten(1).any(1)
        values.append(torch.stack((keep, deep, scores[:, 1].sigmoid(), fg.float(), mass.float()), dim=1)
                      .cpu().numpy())
    data = np.concatenate(values)
    if not np.isfinite(data).all():
        raise ValueError("Non-finite calibration probabilities")
    keep, deep, mass_score = data[:, :3].T
    fg, mass = data[:, 3:].astype(bool).T
    # A missing positive stratum supplies no bound on missed windows; keep all in this case.
    tau_bg = select_thresholds(keep, fg, mass) if fg.any() and mass.any() else 0.0
    tau_deep = float(np.quantile(deep[fg], .50)) if fg.any() else 0.0
    surviving = keep >= tau_bg
    receipts = [dict(case=c, start=list(s), p_non_bg=float(k), p_deep=float(d),
                     p_mass=float(m_prob), has_fg=bool(f), has_mass=bool(m))
                for (c, s), (k, d, m_prob, f, m) in zip(entries, data)]
    with io_slot():
        write_json(directory / "gate_calibration_windows.json", receipts)
    return dict(window_count=len(entries), foreground_windows=int(fg.sum()), mass_windows=int(mass.sum()),
                tau_bg=tau_bg, tau_deep=tau_deep, deep_quantile=.50,
                deep_quantile_condition="foreground window in the training-patient calibration split",
                auroc_non_bg=auc(keep, fg), auroc_mass=auc(mass_score, mass),
                fg_recall=float(surviving[fg].mean()) if fg.any() else None,
                mass_recall=float(surviving[mass].mean()) if mass.any() else None,
                skip_fraction=float((~surviving).mean()),
                background_specificity=float((~surviving[~fg]).mean()) if (~fg).any() else None)


def fit_gate(net, study, train, val, directory):
    start = time.monotonic()
    perm = np.random.default_rng(SEED).permutation(sorted(train)).tolist()
    n_cal = max(1, len(train) // 5)
    cal_cases, fit_cases = sorted(perm[:n_cal]), sorted(perm[n_cal:])
    if (set(cal_cases) & set(fit_cases) or (set(cal_cases) | set(fit_cases)) != set(train)
            or set(train) & set(val)):
        raise ValueError("Gate training, calibration and held-out patients overlap")
    net.zero_grad(set_to_none=True)
    net.eval().requires_grad_(False)
    entries = entries_for(study, fit_cases)
    fg, mass, gap = fit_targets(net, study, entries)
    cutoff = float(np.median(gap[fg]))
    hard = gap > cutoff
    report = dict(status="fitting", seed=SEED, train_cases=fit_cases, calibration_cases=cal_cases,
                  patient_split="seed-17 permutation of segmentation-training patients; first one fifth calibrate",
                  fit_windows=len(entries), foreground_windows=int(fg.sum()), mass_windows=int(mass.sum()),
                  hard_target="segmentation_loss_window(L8) - segmentation_loss_window(L16) > train-FG median",
                  median_foreground_gap8=cutoff, hard_fg_windows=int((hard & fg).sum()), batch=BATCH, lr=2e-3,
                  weight_decay=.01, optimizer="AdamW; cosine across all updates", gate_only=True)
    with io_slot():
        write_json(directory / "gate_fit.json", report)
    epochs = optimize_gate(net, study, entries, fg, mass, hard)
    calibration = calibrate(net, study, entries_for(study, cal_cases), directory)
    report.update(status="complete", epochs=epochs, calibration=calibration,
                  non_gate_parameters_with_grad=0, wall_s=time.monotonic() - start)
    with io_slot():
        write_json(directory / "gate_fit.json", report)
    return report
