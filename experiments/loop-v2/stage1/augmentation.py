"""Matched CT augmentation on normalized [B,1,160,160,160] crops, in one GPU pass."""
import torch
import triton
import triton.language as tl


FLIP_PROBABILITY = 0.5
SCALE_RANGE = (0.90, 1.10)
OFFSET_RANGE = (-0.10, 0.10)
NOISE_STD = 0.05
SIDE = 160
VOXELS = SIDE ** 3
GROUPS_PER_BLOCK = 256


@triton.jit(do_not_specialize=['rng_key'])
def _augment(CT, SEG, CT_OUT, SEG_OUT, rng_key, SIDE_LEN: tl.constexpr, FLIP_P: tl.constexpr,
             SCALE_MIN: tl.constexpr, SCALE_SPAN: tl.constexpr, OFFSET_MIN: tl.constexpr,
             OFFSET_SPAN: tl.constexpr, SIGMA: tl.constexpr, GROUPS: tl.constexpr):
    sample = tl.program_id(1)
    voxels: tl.constexpr = SIDE_LEN * SIDE_LEN * SIDE_LEN
    groups_per_sample: tl.constexpr = voxels // 4
    # Each sample has a disjoint Philox counter interval. Only the two leading
    # counters are shared across tiles within a sample to keep its transform global.
    counter = (sample * (groups_per_sample + 2)).to(tl.uint32)
    rz, ry, rx, gain_draw = tl.rand4x(rng_key, counter)
    offset_draw, _, _, _ = tl.rand4x(rng_key, counter + 1)
    groups = tl.program_id(0) * GROUPS + tl.arange(0, GROUPS)
    n0, n1, n2, n3 = tl.randn4x(rng_key, counter + 2 + groups.to(tl.uint32))
    # One Philox call supplies four independent normal values per group.
    normal = tl.reshape(tl.join(tl.join(n0, n2), tl.join(n1, n3)), (4 * GROUPS,))
    flat = tl.program_id(0) * (4 * GROUPS) + tl.arange(0, 4 * GROUPS)
    z, y, x = flat // (SIDE_LEN * SIDE_LEN), flat // SIDE_LEN % SIDE_LEN, flat % SIDE_LEN
    iz = tl.where(rz < FLIP_P, SIDE_LEN - 1 - z, z)
    iy = tl.where(ry < FLIP_P, SIDE_LEN - 1 - y, y)
    ix = tl.where(rx < FLIP_P, SIDE_LEN - 1 - x, x)
    origin = sample * voxels + (iz * SIDE_LEN + iy) * SIDE_LEN + ix
    dest = sample * voxels + flat
    ct = tl.load(CT + origin).to(tl.float32)
    label = tl.load(SEG + origin)
    gain = SCALE_MIN + SCALE_SPAN * gain_draw
    bias = OFFSET_MIN + OFFSET_SPAN * offset_draw
    tl.store(CT_OUT + dest, ct * gain + bias + SIGMA * normal)
    tl.store(SEG_OUT + dest, label)


def augment(ct, seg, step, virtual_rank, base_seed=17):
    """Apply one reproducible transform stream for the virtual shard of an optimizer step."""
    if (ct.ndim != 5 or tuple(ct.shape[1:]) != (1, SIDE, SIDE, SIDE) or seg.shape != ct.shape
            or ct.dtype != torch.float32 or seg.dtype != torch.int16 or not ct.is_cuda or seg.device != ct.device
            or not ct.is_contiguous() or not seg.is_contiguous()):
        raise ValueError('Expected matching contiguous GPU CT float32 and labels int16 of shape [B,1,160,160,160]')
    if virtual_rank not in (0, 1) or not 0 <= step < 2**31 or not 0 <= base_seed < 2**31:
        raise ValueError('Use a nonnegative 31-bit optimizer step and base seed, and virtual rank 0 or 1')
    ct_out = torch.empty_like(ct)
    seg_out = torch.empty_like(seg)
    if ct.shape[0]:
        # An exact key for the input triple. Independence from physical rank and
        # arm preserves the stream when the same two shards accumulate on GPU 1.
        rng_key = (base_seed << 32) | (step << 1) | virtual_rank
        grid = (VOXELS // (4 * GROUPS_PER_BLOCK), ct.shape[0])
        _augment[grid](ct, seg, ct_out, seg_out, rng_key, SIDE, FLIP_PROBABILITY,
                       SCALE_RANGE[0], SCALE_RANGE[1] - SCALE_RANGE[0], OFFSET_RANGE[0],
                       OFFSET_RANGE[1] - OFFSET_RANGE[0], NOISE_STD, GROUPS_PER_BLOCK, num_warps=4)
    return ct_out, seg_out
