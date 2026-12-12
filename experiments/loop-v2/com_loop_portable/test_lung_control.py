"""CPU probe for the portable delta=0 Lung worker."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

from run_portable_pair import setup_sys_path, REPO, install_no_memory, NO_MEM


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    setup_sys_path(REPO)
    import torch
    import native_train as nt
    from timm.layers import RotaryEmbeddingCat

    torch.set_num_threads(1)
    install_no_memory(nt)
    source = Path(os.environ["OUT"]).parent / "com_loop/H_6x2.pt"
    nt.checked_sha(source, "H_6x2")
    cfg = SimpleNamespace(network_arch_init_kwargs=dict(
        input_shape=[160]*3, embed_dim=864, patch_embed_size=[8]*3, eva_depth=16,
        eva_numheads=12, use_rot_pos_emb=True, use_abs_pos_embed=False,
        drop_path_rate=.2, init_values=.1, scale_attn_inner=True, num_register_tokens=0))
    for arm in ("H_6x2", NO_MEM):
        torch.manual_seed(17)
        cls = nt.TRAINERS[arm]
        model = cls.build_network_architecture(None, cfg, 1, 2)
        model, mismatch = cls.load_pretrained_weights(model, str(source))
        assert not mismatch
        if arm == "H_6x2":
            expected = {k: v for k, v in model.state_dict().items() if not k.startswith("encoder.memory.")}
            del model
    state = model.state_dict()
    assert state.keys() == expected.keys() and all(torch.equal(v, state[k]) for k, v in expected.items())
    opt = torch.optim.AdamW(model.parameters(), weight_decay=.05)
    tracker = nt.UpdateTracker(model, opt)
    assert set(tracker.params) == set(model.encoder.a.parameters()) | set(model.encoder.b.parameters())
    model.encoder.eva.rope = RotaryEmbeddingCat(48, in_pixels=False, feat_shape=(2,2,2), ref_feat_shape=(20,20,20))
    y = model.train()(torch.randn(2,1,16,16,16))
    assert y.shape == (2,2,16,16,16)
    assert len(model.encoder.deltas) == 1 and model.encoder.deltas[0].count_nonzero() == 0
    y.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print(json.dumps(dict(arm=NO_MEM, parameters=sum(p.numel() for p in model.parameters()),
                          decoder_sha256=nt.decoder_sha(model), delta_nonzero=0, status="passed")))


if __name__ == "__main__":
    main()
