"""CPU only. Run with the Stage C runtime sourced and CUDA_VISIBLE_DEVICES empty."""
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from native_train import (TRAINERS, DATASETS, LoopSeg, ObservedScaler, UpdateTracker,
                          checked_sha, decoder_sha, hash_batch)


def test_stream():
    batch = {"keys": ["a", "b"], "data": torch.arange(4), "target": torch.zeros(2, dtype=torch.bool)}

    def digest(item):
        h = sha256()
        hash_batch(h, item)
        return h.digest()

    initial = digest(batch)
    assert digest({**batch, "keys": ["b", "a"]}) != initial
    assert digest({**batch, "target": ~batch["target"]}) != initial
    assert digest({**batch, "data": batch["data"].flip(0)}) != initial
    assert digest(batch) == initial


class Tiny(LoopSeg):
    def __init__(self):
        nn.Module.__init__(self)
        self.encoder = nn.Module()
        self.encoder.a, self.encoder.b = nn.Linear(1, 1, False), nn.Linear(1, 1, False)
        self.encoder.memory = nn.Module()
        self.encoder.memory.D, self.encoder.memory.U = nn.Linear(1, 1, False), nn.Linear(1, 1, False)
        self.encoder.memory.e = nn.Parameter(torch.ones(1))
        self.up_projection = nn.Linear(1, 1)

    def forward(self, x):
        return sum(p.sum() for p in self.parameters()) * x


def test_optimizer_and_skips():
    trainer_cls = TRAINERS["H_6x2"]
    trainer = trainer_cls.__new__(trainer_cls)
    trainer.initial_lr, trainer.weight_decay = 1e-4, 0.05
    trainer.warmup_duration_whole_net, trainer.num_epochs, trainer.current_epoch = 15, 150, 0
    trainer.network, trainer.device = Tiny(), torch.device("cpu")
    trainer.training_stage = None
    trainer.print_to_log_file = lambda *args, **kwargs: None
    trainer.optimizer, trainer.lr_scheduler = trainer.configure_optimizers()
    opt = trainer.optimizer
    tracker = UpdateTracker(trainer.network, opt)
    assert len(tracker.params) == 4 and tracker.relative_drift() == 0.0
    assert [g["weight_decay"] for g in opt.param_groups] == [0.05, 0.0]
    assert id(trainer.network.encoder.memory.e) in {id(p) for p in opt.param_groups[0]["params"]}
    assert all(g["fused"] and g["betas"] == (0.9, 0.98) for g in opt.param_groups)
    for epoch in range(150):
        trainer.current_epoch = epoch
        if epoch == 15:
            trainer.optimizer, trainer.lr_scheduler = trainer.configure_optimizers("train")
            assert opt is trainer.optimizer
        trainer.lr_scheduler.step(epoch)
        ref = 1e-4 * ((epoch + 1) / 15 if epoch < 15 else ((150 - epoch) / 135) ** 0.9)
        assert all(abs(g["lr"] - ref) < 1e-15 for g in opt.param_groups)
    trainer.lr_scheduler.step(15)
    scaler = ObservedScaler("cpu")
    with torch.no_grad():
        for p in tracker.params:
            p.add_(0.75)
    for overflow in (True, False, True, False):
        before = [p.detach().clone() for p in tracker.params]
        scale = scaler.get_scale()
        opt.zero_grad(set_to_none=True)
        loss = trainer.network(torch.ones(()))
        scaler.scale(loss).backward()
        if overflow:
            tracker.counter_param.grad.fill_(float("inf"))
        scaler.unscale_(opt)
        norm = nn.utils.clip_grad_norm_(trainer.network.parameters(), 1)
        torch.testing.assert_close(scaler.grad_norm, norm)
        scaler.step(opt)
        scaler.update()
        stepped = [p.detach().clone() for p in tracker.params]
        ok = tracker.after_step(float(loss.detach()), float(norm), scale, scaler.get_scale())
        assert ok != overflow
        for p, old, new, anchor in zip(tracker.params, before, stepped, tracker.initial):
            expected = old if overflow else new - (1e-4 * 0.05) * (new - anchor)
            torch.testing.assert_close(p, expected, rtol=0, atol=0 if overflow else 2e-7)
    assert tracker.updates == 2
    try:
        tracker.after_step(float("nan"), 0.0, scale, scale)
    except FloatingPointError:
        pass
    else:
        raise AssertionError("Nonfinite loss accepted")


def test_models():
    # Build native 160^3 models and load their real endpoints. Probe the same
    # blocks on a small grid to exercise gradients without a training run.
    root = Path(os.environ["OUT"])
    plan_path = Path(os.environ["ROOT"]) / "experiments/fold0-data" / DATASETS["KiTS23"] / "COLIPRIPlans.json"
    plans = json.loads(plan_path.read_bytes())
    arch = plans["configurations"]["3d_fullres"]["architecture"]["arch_kwargs"]
    cfg = SimpleNamespace(network_arch_init_kwargs=arch)
    initial_decoder = None
    for arm, cls in TRAINERS.items():
        torch.manual_seed(17)
        model = cls.build_network_architecture(None, cfg, 1, 3)
        path = (plans["pretrain_info"]["checkpoint_path"] if arm == "S0"
                else root.parent / "com_loop" / f"{arm}.pt")
        checked_sha(path, arm)
        model, mismatch = cls.load_pretrained_weights(model, str(path))
        assert not mismatch and all(p.requires_grad for p in model.parameters())
        if arm == "S0":
            initial_decoder = decoder_sha(model)
            assert sum(p.numel() for p in model.parameters()) == 145291131
        else:
            assert decoder_sha(model) == initial_decoder
            audit = model.encoder.audit()
            assert sum(p.numel() for p in model.parameters()) == audit["seg"]
            check_dynamo(model)
        print(arm, "strict checkpoint, decoder, parameters OK", flush=True)
        del model


def check_dynamo(model):
    model.train()
    enc = model.encoder
    # Use the native cached rotary embedding branch, reduced to eight tokens.
    from timm.layers import RotaryEmbeddingCat
    enc.eva.rope = RotaryEmbeddingCat(48, in_pixels=False, feat_shape=(2, 2, 2), ref_feat_shape=(20, 20, 20))
    x = torch.randn(2, 1, 16, 16, 16)
    probes = [enc.core["p0_0"], enc.a["p0_0"], enc.b[f"p{enc.width}_0"], enc.memory.U.weight]
    for k in range(enc.loops):
        assert enc.eva.blocks[2 + k * enc.width].attn.q_proj.pieces()[0] is probes[0]

    def run_model(net):
        torch.manual_seed(17)
        logits = net(x)
        assert logits.shape == (2, 3, 16, 16, 16) and len(enc.deltas) == enc.loops - 1
        grads = torch.autograd.grad(logits.square().mean(), probes)
        assert all(torch.isfinite(g).all() and g.norm() > 0 for g in grads)
        return [logits.detach(), *grads, *enc.deltas]

    eager = run_model(model)
    compiled = run_model(torch.compile(model, backend="eager", fullgraph=True))
    for a, b in zip(eager, compiled):
        torch.testing.assert_close(a, b)
    print(enc.kind, "Dynamo full graph shared-core, adapter and memory gradients OK", flush=True)


if __name__ == "__main__":
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    torch.set_num_threads(1)
    torch.manual_seed(17)
    test_stream()
    test_optimizer_and_skips()
    test_models()
    print("PASS native Stage C CPU tests", flush=True)
