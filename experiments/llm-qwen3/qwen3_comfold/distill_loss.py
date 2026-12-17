"""Full-vocabulary distillation on aligned next-token targets."""

import torch
import torch.nn.functional as F


def distill_loss(student_logits, teacher_logits, targets, lm_weight=0.25, chunk=1024):
    """Concertina e81aaada, KL(teacher || student) + lm_weight * CE in FP32."""
    vocab = student_logits.size(-1)
    s_all = student_logits.reshape(-1, vocab)
    t_all = teacher_logits.reshape(-1, vocab)
    targets = targets.reshape(-1)
    n = s_all.size(0)
    kl = s_all.new_zeros((), dtype=torch.float32)
    ce = s_all.new_zeros((), dtype=torch.float32)
    for c in range(0, n, chunk):
        s = s_all[c:c + chunk].float()
        t = t_all[c:c + chunk].float()
        kl = kl + F.kl_div(F.log_softmax(s, -1), F.softmax(t, -1), reduction="sum")
        ce = ce + F.cross_entropy(s, targets[c:c + chunk], reduction="sum")
    return kl / n + lm_weight * ce / n


def tiled_backward(student_logits, teacher_logits, targets, tile_rows=128):
    """Backpropagate once through the student and return the detached mean loss.

    Each tile's FP32 loss has its own graph. Scaling before autograd.grad
    rounds the weighted logit gradient to the deployed dtype only once.
    """
    if student_logits.shape != teacher_logits.shape or targets.shape != student_logits.shape[:-1]:
        raise ValueError("Expected aligned student and teacher logits and one target per row")
    n = targets.numel()
    if not n or tile_rows < 1:
        raise ValueError("Expected at least one row per tile and per batch")
    student = student_logits.detach().reshape(n, -1)
    teacher = teacher_logits.detach().reshape(n, -1)
    y = targets.reshape(n)
    gradient = torch.empty_like(student)
    total = student.new_zeros((), dtype=torch.float32)
    for start in range(0, n, tile_rows):
        rows = slice(start, min(start + tile_rows, n))
        leaf = student[rows].detach().requires_grad_(True)
        loss = distill_loss(leaf, teacher[rows], y[rows]) * (leaf.size(0) / n)
        total.add_(loss.detach())
        gradient[rows].copy_(torch.autograd.grad(loss, leaf)[0])
        del leaf, loss
    student_logits.backward(gradient.reshape_as(student_logits))
    return total
