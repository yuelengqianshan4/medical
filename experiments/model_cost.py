"""Count Primus parameters, single-crop forward MACs and global-batch training FLOPs on meta tensors."""
import argparse
import json
from math import prod
import os
from pathlib import Path

import torch
from dynamic_network_architectures.architectures.primus import Primus
from safetensors import safe_open
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode


MODEL = Path("nnUNet_results/Dataset220_KiTS2023/COLIPRIPrimusTrainer__COLIPRIPlans__3d_fullres")


def count_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def training_flops(model, image, batch_size, tokens, updates):
    model.train()
    batch = image.new_empty((batch_size, *image.shape[1:]))
    with sdpa_kernel(SDPBackend.MATH):
        with FlopCounterMode(display=False) as forward:
            output = model(batch)
        with FlopCounterMode(display=False) as backward:
            output.backward(torch.ones_like(output))
    if any(p.grad is None or p.grad.shape != p.shape for p in model.parameters() if p.requires_grad):
        raise ValueError("Training trace did not produce a gradient for each trainable parameter")
    # Isolate the fused operator's registered arithmetic model, without invoking CUDA.
    blocks = model.eva.blocks
    heads = blocks[0].attn.num_heads
    shape = (batch_size, heads, tokens, model.embed_dim // heads)
    q, k, v = [torch.empty(shape, dtype=torch.float16, device="meta", requires_grad=True) for _ in range(3)]
    with FlopCounterMode(display=False) as flash_forward:
        fused_output = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v)[0]
    with FlopCounterMode(display=False) as flash_backward:
        fused_output.backward(torch.ones_like(fused_output))
    dense_forward = forward.get_flop_counts()["Global"]
    dense_backward = backward.get_flop_counts()["Global"]
    if len(blocks) * flash_forward.get_total_flops() != dense_forward[torch.ops.aten.bmm]:
        raise ValueError("Fused and decomposed attention forward FLOPs disagree")
    extra = len(blocks) * flash_backward.get_total_flops() - dense_backward[torch.ops.aten.bmm]
    step = forward.get_total_flops() + backward.get_total_flops()
    return {
        "global_batch_size": batch_size, "updates": updates,
        "math_forward": {str(k): n for k, n in dense_forward.items()},
        "math_backward": {str(k): n for k, n in dense_backward.items()},
        "math_forward_total": forward.get_total_flops(), "math_backward_total": backward.get_total_flops(),
        "math_step": step, "math_training_total": step * updates,
        "flash_attention_meta_backward_per_block": flash_backward.get_total_flops(),
        "flash_recompute_extra_per_step": extra, "flash_formula_step": step + extra,
        "flash_formula_training_total": (step + extra) * updates,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline"))
    parser.add_argument("--checkpoint", type=Path,
                        default=root / MODEL / "fold_0/checkpoint_final.safetensors")
    checkpoint = parser.parse_args().checkpoint
    directory = checkpoint.parent.parent
    config = json.loads((directory / "plans.json").read_text())["configurations"]["3d_fullres"]
    dataset = json.loads((directory / "dataset.json").read_text())
    with torch.device("meta"):
        # The segmentation trainer constructs this exact class from its plans.
        model = Primus(input_channels=len(dataset["channel_names"]), num_classes=len(dataset["regions_class_order"]),
                       **config["architecture"]["arch_kwargs"]).eval()
        image = torch.empty(1, model.down_projection.proj.in_channels, *config["patch_size"])
    with safe_open(checkpoint, framework="pt", device="cpu") as weights:
        stored = {k: weights.get_slice(k).get_shape() for k in weights.keys() if k != "__nnunet_checkpoint_state__"}
    if stored != {k: list(t.shape) for k, t in model.state_dict().items()}:
        raise ValueError("Model keys and tensor shapes differ from the trained checkpoint")

    stem = model.down_projection.proj
    grid = [s // k for s, k in zip(config["patch_size"], stem.stride)]
    tokens = prod(grid)
    blocks = model.eva.blocks
    block = blocks[0]
    attn = block.attn
    per_block = {
        "qkv": tokens * sum(layer.weight.numel() for layer in (attn.q_proj, attn.k_proj, attn.v_proj)),
        "qk": tokens ** 2 * attn.q_proj.out_features,
        "av": tokens ** 2 * attn.v_proj.out_features,
        "attention_out": tokens * attn.proj.weight.numel(),
        "swiglu": tokens * sum(layer.weight.numel() for layer in (block.mlp.fc1_g, block.mlp.fc1_x, block.mlp.fc2)),
    }
    sites = tokens
    decoder = []
    for layer in model.up_projection.modules():
        if isinstance(layer, torch.nn.ConvTranspose3d):
            decoder.append(sites * layer.weight.numel())
            sites *= prod(layer.stride)
    macs = tokens * stem.weight.numel() + len(blocks) * sum(per_block.values()) + sum(decoder)
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        logits = model(image)
    if counter.get_total_flops() != 2 * macs:
        raise ValueError("Analytic MACs disagree with PyTorch's shape-only forward FLOP counter")
    debug = json.loads((checkpoint.parent / "debug.json").read_text())
    updates = int(debug["num_epochs"]) * int(debug["num_iterations_per_epoch"])
    print(json.dumps({
        "checkpoint": str(checkpoint), "token_grid": grid, "tokens": tokens, "logits_shape": list(logits.shape),
        "blocks": len(blocks), "heads": attn.num_heads, "width": model.embed_dim,
        "mlp_width": block.mlp.fc1_g.out_features,
        "parameters": {"total": count_parameters(model), "stem": count_parameters(stem),
                       "per_block": count_parameters(block), "all_blocks": count_parameters(blocks),
                       "encoder_final_norm": count_parameters(model.eva.norm),
                       "decoder_stages": [count_parameters(m) for m in model.up_projection.decode]},
        "forward_macs": {"total": macs, "stem": tokens * stem.weight.numel(), "per_block": per_block,
                         "decoder_stages": decoder}, "pytorch_forward_flops": counter.get_total_flops(),
        "training_flops": training_flops(model, image, config["batch_size"], tokens, updates),
    }, indent=2))


if __name__ == "__main__":
    main()
