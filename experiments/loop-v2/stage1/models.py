"""Networks for the four supervised diagnostic arms. All inherit official COLIPRI weights."""
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'v3')]
import stage0_symbasis as frozen


class DenseModel(nn.Module):
    def __init__(self, native, shallow=False):
        super().__init__()
        if shallow:
            selected = (0, 1, 3, 6, 9, 11, 14, 15)
            native.eva.blocks = nn.ModuleList([native.eva.blocks[i] for i in selected])
        self.net = native

    def forward(self, ct):
        return self.net(ct)

    def encode(self, ct):
        grid = self.net.down_projection(ct).flatten(2).transpose(1, 2)
        return self.net.eva(grid)[0]


class RoutedAMR(nn.Module):
    """Dense first traversal followed by three 1000-coarse/1536-fine traversals."""
    def __init__(self, native):
        super().__init__()
        from stage0_amr import _CoreBody
        blocks = native.eva.blocks
        self.stem = native.down_projection
        self.decoder = native.up_projection
        self.prelude = nn.ModuleList([blocks[0], blocks[1]])
        self.core = nn.ModuleList([_CoreBody(blocks[i]) for i in (4, 7, 10)])
        self.norms = nn.ModuleList([nn.ModuleList([blocks[i].norm1, blocks[i].norm2]) for i in range(2, 14)])
        self.coda = nn.ModuleList([blocks[14], blocks[15]])
        self.position = native.eva
        self.position.blocks = nn.ModuleList()
        self.router = nn.Linear(864, 1)
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)
        self.beta = nn.Parameter(torch.full((4,), .75))
        ids = torch.arange(8000)
        members = ids.reshape(10, 2, 10, 2, 10, 2).permute(0, 2, 4, 1, 3, 5).reshape(1000, 8)
        self.register_buffer('members', members.flatten(), persistent=False)
        self.register_buffer('anchors', members[:, 0].contiguous(), persistent=False)
        cells = (ids // 400 // 2 * 10 + (ids // 20 % 20) // 2) * 10 + (ids % 20) // 2
        self.register_buffer('cells', cells, persistent=False)

    def _adaptive(self, x, rope, r):
        from stage0_amr import _gather, _pack, _unpack, _zscore
        b, n, width = x.shape
        cell_tokens = x.index_select(1, self.members).reshape(b, 1000, 8, width).float()
        mean = cell_tokens.mean(2)
        # Top-k is discrete. The residual gate below provides the router's
        # supervised gradient; the forward multiplier on each fine delta is one.
        haar = (x.float() - mean.index_select(1, self.cells)).norm(dim=-1)
        learned = self.router(F.layer_norm(x, (width,))).squeeze(-1)
        scores = _zscore(haar) + learned.float()
        ids = scores.argsort(dim=1, descending=True, stable=True)[:, :1536]
        select = torch.zeros((b, n), dtype=torch.bool, device=x.device).scatter(1, ids, True)
        remainder = (~select).index_select(1, self.members).reshape(b, 1000, 8)
        mass = remainder.sum(2)
        coarse = ((cell_tokens * remainder.unsqueeze(-1)).sum(2) / mass.clamp_min(1).unsqueeze(-1)).to(x.dtype)
        fine = _gather(x, ids)
        z = _pack(coarse, fine)
        volume = _pack(mass, torch.ones_like(ids))
        # A finite underflowing bias excludes empty keys and keeps Flash backward
        # products finite for their constant augmented head coordinate.
        log_mass = torch.where(volume > 0, volume.clamp_min(1).float().log(), -1.e4)
        phases = rope.reshape(-1, 8000, rope.shape[-1]).expand(b, -1, -1)
        pos = _pack(phases.index_select(1, self.anchors), _gather(phases, ids)).unsqueeze(1)
        start = z
        for j, layer in enumerate(self.core):
            z = layer(z, self.norms[3*r+j], pos, log_mass)
            z = torch.where(volume.unsqueeze(-1) > 0, z, 0.)
        coarse_delta, fine_delta = _unpack((z.float() - start.float()) * self.beta[r])
        prob = torch.sigmoid(scores.gather(1, ids))
        straight_through = 1. + 2. * (prob - prob.detach())
        lifted = (x.float() + coarse_delta.index_select(1, self.cells)).to(x.dtype)
        fine = (fine.float() + straight_through.unsqueeze(-1)*fine_delta).to(x.dtype)
        return lifted.scatter(1, ids.unsqueeze(-1).expand(-1, -1, width), fine), ids

    def _traverse(self, ct):
        tokens = self.stem(ct).flatten(2).transpose(1, 2).contiguous()
        x, rope, _ = self.position._pos_embed(tokens)
        for layer in self.prelude:
            x = layer(x, rope=rope)
        h = x
        for j, layer in enumerate(self.core):
            h = layer(h, self.norms[j], rope)
        x = (x.float() + self.beta[0]*(h.float()-x.float())).to(x.dtype)
        x, r2 = self._adaptive(x, rope, 1)
        x, r3 = self._adaptive(x, rope, 2)
        x, r4 = self._adaptive(x, rope, 3)
        return x, rope, (r2, r3, r4)

    def routes(self, ct):
        return self._traverse(ct)[2]

    def encode(self, ct):
        x, rope, _ = self._traverse(ct)
        for layer in self.coda:
            x = layer(x, rope=rope)
        return self.position.norm(x)

    def forward(self, ct):
        x = self.encode(ct).transpose(1, 2).reshape(ct.shape[0], 864, 20, 20, 20)
        return self.decoder(x)


def build_model(arm, device):
    native = frozen.load_model()
    native.eva.grad_checkpointing = False
    for block in native.eva.blocks:
        block.attn.fused_attn = True
    arm = int(arm)
    if arm in (0, 2):
        net = DenseModel(native, shallow=(arm == 2))
    elif arm == 1:
        from phase_model import build_phase
        net = build_phase(native)
    elif arm == 3:
        net = RoutedAMR(native)
    else:
        raise ValueError(f'Unknown arm {arm}')
    return net.to(device)
