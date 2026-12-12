"""CPU-only reduced Stage-2 model smoke. Arguments: STAGE2_DIR STAGE1_DIR ARM PHASE."""

import ast, copy, os, sys, types

os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch._inductor import config

stage2_dir, stage1_dir, arm, phase = sys.argv[1:]
sys.path[:0] = [stage2_dir, stage1_dir]
from e1_train import compile_policy


# Weight I/O is unnecessary for synthetic input.
sys.modules["stage0_symbasis"] = types.ModuleType("stage0_symbasis")
import e1_models as e1

source = ast.parse((Path(stage1_dir) / "align.py").read_text())
source.body = [
    n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "AlignObjective"
]
exec(compile(source, "align.py", "exec"))
torch.set_num_threads(1)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 8)

    def forward(self, x, rope=None):
        return self.proj(
            F.scaled_dot_product_attention(x[:, None], x[:, None], x[:, None])[:, 0]
        )


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(8), nn.LayerNorm(8)
        self.attn = Attention()
        self.mlp = nn.Sequential(nn.Linear(8, 8), nn.SiLU())
        self.drop_path1, self.drop_path2 = nn.Identity(), nn.Identity()
        self.gamma_1 = self.gamma_2 = None

    def forward(self, x, rope=None):
        x = x + self.attn(self.norm1(x), rope)
        return x + self.mlp(self.norm2(x))


class EVA(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(Block() for i in range(16))
        self.norm = nn.LayerNorm(8)

    def _pos_embed(self, x):
        return x, None, None


class Head(nn.Module):
    def forward(self, z):
        return z.mean(1), z


def native():
    m = nn.Module()
    m.eva = EVA()
    m.down_projection = nn.Conv3d(1, 8, 1)
    m.up_projection = nn.Conv3d(8, 2, 1)
    return m


def test(arm, phase):
    torch.manual_seed(17)
    base = e1.Elastic(native(), arm).set_depth(16)
    x = torch.randn(1, 1, 2, 2, 2)
    targets = [torch.randn(1, 8, 8) for _ in range(4)] + [torch.randn(1, 8)]

    def run(compiled):
        m = copy.deepcopy(base)
        if phase == "train":
            m.install_gradient_scaling()

            def objective(x):
                y, z = m.forward_joint(x)
                return y.square().mean() + 0.1 * (
                    1 - F.cosine_similarity(z.mean(1), targets[4]).mean()
                )
        else:
            m.up_projection.requires_grad_(False)
            obj = AlignObjective(m, Head())

            def objective(x):
                return obj(x, targets)[0]

        (key,) = [
            k
            for k in config.get_config_copy()
            if k.rsplit(".", 1)[-1] in ("mix_order_reduction", "mix_order_reductions")
        ]
        original = config.get_config_copy()[key]
        with compile_policy(arm, phase):
            assert config.get_config_copy()[key] is False
            fn = (
                torch.compile(objective, fullgraph=True, dynamic=False)
                if compiled
                else objective
            )
            loss = fn(x)
            loss.backward()
        assert config.get_config_copy()[key] == original
        grads = {
            n: p.grad.detach().clone()
            for n, p in m.named_parameters()
            if p.grad is not None
        }
        assert grads and all(torch.isfinite(g).all() for g in grads.values())
        assert all(
            any(p.grad is not None and p.grad.abs().max() > 0 for p in b.parameters())
            for g in m.generators
            for b in g
        )
        return loss.item(), grads

    ref, g = run(False)
    print(arm, "eager", ref, len(g), flush=True)
    val, h = run(True)
    assert g.keys() == h.keys()
    torch.testing.assert_close(
        torch.tensor(val), torch.tensor(ref), atol=2e-5, rtol=2e-4
    )
    for n in g:
        torch.testing.assert_close(
            g[n], h[n], atol=2e-5, rtol=2e-4, msg=lambda t: f"{n}: {t}"
        )
    print(
        arm,
        "PASS",
        val,
        len(h),
        max((g[n] - h[n]).abs().max().item() for n in g),
        flush=True,
    )


print(torch.__version__, torch.empty(()).device, flush=True)
assert (arm, phase) in {("S1", "train"), ("S1c", "align")}
test(arm, phase)
