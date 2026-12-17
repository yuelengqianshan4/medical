"""Uncentered teacher input moments for Qwen3's four projection spaces."""

from collections import Counter
from contextlib import ExitStack

import torch

from .topology import PROJECTIONS


# Q/K/V and Gate/Up share inputs. The first projection in each group owns H.
SPACES = (PROJECTIONS[:3], PROJECTIONS[3:4], PROJECTIONS[4:6], PROJECTIONS[6:])


@torch.no_grad()
def collect_moments(teacher, batches, *, expected_rows=None):
    """Consume unpadded input IDs [B,L] or [L]. Return regularized FP32 Grams on CPU."""
    backbone = teacher.model
    device = backbone.embed_tokens.weight.device
    grams, rows = {}, Counter()

    def capture(key):
        def accumulate(module, args):
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            if key in grams:
                grams[key].addmm_(x.T, x)
            else:
                grams[key] = x.T @ x
            rows[key] += x.shape[0]
        return accumulate

    count = 0
    with ExitStack() as stack, torch.autocast(device.type, enabled=False):
        stack.callback(backbone.train, backbone.training)
        backbone.eval()
        stack.callback(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
        torch.set_float32_matmul_precision("highest")
        for i, layer in enumerate(backbone.layers):
            for space in SPACES:
                module, name = space[0]
                proj = layer.get_submodule(f"{module}.{name}")
                stack.enter_context(proj.register_forward_pre_hook(capture((i, name))))
        for ids in batches:
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
            backbone(input_ids=ids.to(device), use_cache=False)
            count += ids.numel()

    if expected_rows is not None and count != expected_rows:
        raise ValueError(f"expected {expected_rows} calibration inputs, received {count}")
    if not count or len(rows) != len(backbone.layers) * len(SPACES) or set(rows.values()) != {count}:
        raise ValueError("each Q/O/Gate/Down hook must see every calibration input once")
    for key, gram in grams.items():
        gram.div_(rows[key])
        diag = gram.diagonal()
        diag.add_(0.001 * diag.mean())
        grams[key] = gram.cpu()
    return grams
