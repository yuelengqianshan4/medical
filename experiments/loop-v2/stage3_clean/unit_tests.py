"""CPU-only acceptance of the actual Stage-3 forward paths and immutable training stream."""
import contextlib
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

import clean_models as models
import train_clean
from bench_clean import test_blend


def params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def maxdiff(x, y):
    return (x - y).abs().max().item()


def prefix_and_routing():
    torch.manual_seed(17)
    net = models.build_clean().eval()
    if (params(net), params(net.gate), params(net.up_projection), params(net.norms)) != (
        73500221, 1730, 1205595, 41472
    ):
        raise AssertionError("Unexpected production architecture")
    assert len(net.bridges) == 0 and not hasattr(net, "eta") and not hasattr(net, "delta")
    ct = torch.randn(3, 1, 24, 24, 24)
    observations = []
    prefix = net.prefix

    def capture(x):
        result = prefix(x)
        observations.append(result[0].detach().clone())
        return result

    with torch.no_grad(), patch.object(net, "prefix", capture):
        result = {d: net.fixed(ct, d) for d in (8, 12, 16)}
        all_deep, ids = net.route(ct, -float("inf"), -float("inf"))
        assert ids.tolist() == [2, 2, 2] and len(observations) == 4
        prefix_errors = [maxdiff(observations[0], h) for h in observations]
        assert max(prefix_errors) == 0
        scores = torch.tensor([[3., 3.], [-3., 3.], [3., -3.]])
        with patch.object(net.gate, "forward", return_value=scores):
            mixed, ids = net.route(ct, .5, .5)
        assert ids.tolist() == [2, 0, 1]
        assert torch.equal(mixed[1], torch.full_like(mixed[1], -8.))
        assert len(observations) == 5
        errors = {"all_deep": maxdiff(result[16], all_deep),
                  "compacted_deep": maxdiff(result[16][0], mixed[0]),
                  "compacted_shallow": maxdiff(result[8][2], mixed[2])}
        if max(errors.values()) >= 1e-6:
            raise AssertionError(f"Route or reordered batch mismatch: {errors}")
        table = net.position.rope.get_embed()
        batched = torch.randn(3, 27, table.shape[-1])
        selection = torch.tensor([2, 0])
        assert models.subset_rope(table, selection, 3) is table
        assert torch.equal(models.subset_rope(batched, selection, 3), batched[selection])

    # Gate BCE may update gate weights only.
    activation = observations[0].requires_grad_()
    net.gate(activation).sum().backward()
    assert activation.grad is None and net.gate.weight.grad is not None
    summary = {"passed": True, "params": params(net), "gate_params": params(net.gate),
               "decoder_params": params(net.up_projection), "logical_LN_params": params(net.norms),
               "depths": [8, 12, 16], "prefix_max_abs_diffs": prefix_errors,
               "ct_shape": list(ct.shape), "gate_input_detached": True,
               "real_weights": True, "full_160_volume_evaluated": False}
    return summary, {"passed": True, "mixed_routes": ids.tolist(), "max_abs_diffs": errors,
                     "unbatched_and_batched_RoPE_checked": True}


def arm_b():
    torch.manual_seed(17)
    b = models.build_arm_b().eval()
    torch.manual_seed(17)
    a = models.e1.Dense(models.e1.official(), "S2a")
    models.e1._load_encoder(a, "S2a", models.S2A_ALIGNED, "S2a")
    a.eval()
    for name, t in a.net.state_dict().items():
        assert torch.equal(t, b.net.state_dict()[name]), name
    assert params(b) == params(a) == 73470843
    assert not any(p._backward_hooks for p in b.parameters())
    decoder_digest = hashlib.sha256()
    for t in b.up_projection.state_dict().values():
        decoder_digest.update(t.contiguous().numpy().tobytes())
    order = []
    with contextlib.ExitStack() as stack, torch.no_grad():
        ct = torch.randn(2, 1, 24, 24, 24)
        # Independent reference uses the original dense S2a blocks, LN and decoder.
        x, rope, grid = models.positioned(a.net.eva, a.net.down_projection(ct))
        for block in a.net.eva.blocks:
            x = block(x, rope=rope)
        z = a.net.eva.norm(x)
        y8 = a.up_projection(z.transpose(1, 2).reshape(2, 864, *grid))
        shallow_error = maxdiff(y8, b.fixed(ct, 8))
        for i, block in enumerate(b.net.eva.blocks):
            def visited(module, args, out, i=i):
                order.append(models.e1.SHALLOW[i])
            stack.enter_context(block.register_forward_hook(visited))
        out = b(ct)
    expected = [0, 1] + [3, 6, 9, 11] * 3 + [14, 15]
    assert order == expected and shallow_error == 0 and torch.isfinite(out).all()
    return {"passed": True, "params": params(b), "block_order": order, "leaf_grad_hooks": 0,
            "all_s2a_tensors_identical": True, "seed17_decoder_sha256": decoder_digest.hexdigest(),
            "one_cycle_vs_s2a_max_abs_diff": shallow_error}


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.device_count():
        raise RuntimeError("CPU acceptance requires CUDA_VISIBLE_DEVICES=''")
    torch.set_num_threads(2)
    # Native FP32 convolution uses the same accumulation order at B1 and B3.
    # oneDNN chooses different transposed-convolution kernels after compaction.
    torch.backends.mkldnn.enabled = False
    first, second = prefix_and_routing()
    third = test_blend()
    fourth = train_clean.cpu_stream_test()
    fifth = arm_b()
    fifth.update(mix_order_reduction=fourth["mix_order_reduction"],
                 forced_foreground=fourth["forced_foreground"], training_crops=fourth["training_crops"])
    receipt = {"status": "passed", "device": "cpu", "mkldnn": torch.backends.mkldnn.enabled, "torch_version": str(torch.__version__),
               "verified_utc": datetime.now(timezone.utc).isoformat(),
               "tests": {"1_exact_prefix": first, "2_routing": second, "3_gaussian": third,
                         "4_cache_rng": fourth, "5_pure_cyclic_and_policy": fifth}}
    assert len(receipt["tests"]) == 5 and all(v["passed"] for v in receipt["tests"].values())
    for filename in ("clean_models.py", "train_clean.py", "bench_clean.py", "unit_tests.py"):
        path = Path(__file__).with_name(filename)
        receipt.setdefault("source_sha256", {})[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    path = train_clean.OUT / "unit_tests.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)
    print(json.dumps(receipt, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
