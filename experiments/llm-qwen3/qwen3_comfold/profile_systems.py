"""Single-model last-logit prefill and fixed-stream cached decode measurements."""

from time import perf_counter

import numpy as np
import torch

from .modeling import FoldedLinear, set_d0

PREFILL_LENGTHS = (512, 768, 1024, 1536, 1792, 2048, 4096)


def arithmetic_crossover(model):
    """Rank-weighted static multiplication threshold, in tokens per call."""
    materialized = factorized = 0
    for module in model.modules():
        if isinstance(module, FoldedLinear):
            if module.gate:
                return None
            o, d = module.base.weight.shape
            r = sum(a.size(0) for a in module.A.values())
            materialized += r * o * d
            factorized += r * (o + d)
    return materialized / factorized if factorized else None


def cache_bytes(cache):
    return sum(t.numel() * t.element_size() for pair in cache for t in pair)


def _check_slots(cache, config, batch, length):
    shape = (batch, config.num_key_value_heads, length, config.head_dim)
    if len(cache) != config.num_hidden_layers:
        raise ValueError("missing logical KV slots")
    for index, (k, v) in enumerate(cache):
        if k.shape != shape or v.shape != shape:
            raise ValueError(f"expected unexpanded KV of shape {shape} at slot {index}")


def _last(model, ids, *, cached, past=None):
    return model(input_ids=ids, logits_to_keep=1, use_cache=cached, past_key_values=past)


def _errors(logits, reference):
    ref = reference.float()
    error = logits.float() - ref
    rel = float((error.norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-12)).max())
    return dict(relative_l2=rel, max_abs=float(error.abs().max()),
                greedy_equal=torch.equal(logits.argmax(-1), ref.argmax(-1)))


@torch.inference_mode()
def check_parity(model, prefix, *, rtol=1e-5, d0_rtol=None):
    """Compare cached and uncached calls, then measure D0 rounding separately.

    Both tolerances bound the worst relative L2 error over the batch.
    Cache parity additionally requires identical greedy tokens on both calls.
    """
    model.eval()
    batch, length = prefix.shape
    first = _last(model, prefix, cached=True)
    _check_slots(first.past_key_values, model.config, batch, length)
    token = first.logits.argmax(-1)
    second = _last(model, token, cached=True, past=first.past_key_values)
    _check_slots(second.past_key_values, model.config, batch, length + 1)
    d0 = any(isinstance(m, FoldedLinear) and m.d0 for m in model.modules())
    if d0_rtol is None:
        d0_rtol = 0.02 if model.dtype == torch.bfloat16 else rtol
    report = {}
    for phase, output, ids in (("prefill", first, prefix),
                               ("decode", second, torch.cat([prefix, token], dim=1))):
        ref = _last(model, ids, cached=False).logits
        cache = _errors(output.logits, ref)
        report[phase] = dict(cache=cache, cache_rtol=rtol)
        if not cache["relative_l2"] <= rtol or not cache["greedy_equal"]:
            raise ValueError(f"{phase} cache parity failed: {cache}")
        if d0:
            set_d0(model, False)
            try:
                unmerged = _last(model, ids, cached=False).logits
            finally:
                set_d0(model, True)
            delta = _errors(ref, unmerged)
            report[phase].update(d0=delta, d0_rtol=d0_rtol)
            if not delta["relative_l2"] <= d0_rtol:
                raise ValueError(f"{phase} D0 drift exceeded tolerance: {delta}")
    return report


def _measure(model, prefix, steps, repetitions, warmup, rtol, d0_rtol):
    device = prefix.device
    cuda = device.type == "cuda"
    parity = check_parity(model, prefix, rtol=rtol, d0_rtol=d0_rtol)
    batch, length = prefix.shape
    durations = []
    peaks, reserved = [], []
    if cuda:
        torch.cuda.empty_cache()
        resident = torch.cuda.memory_allocated(device)
    else:
        resident = None

    for trial in range(-warmup, repetitions):
        cache = None
        if steps:
            cache = _last(model, prefix, cached=True).past_key_values
        initial = cache_bytes(cache) if cache is not None else 0
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        if steps:
            for ids in steps:
                cache = _last(model, ids, cached=True, past=cache).past_key_values
        else:
            cache = _last(model, prefix, cached=True).past_key_values
        if cuda:
            torch.cuda.synchronize(device)
        elapsed = perf_counter() - start
        if trial >= 0:
            durations.append(elapsed)
            if cuda:
                peaks.append(torch.cuda.max_memory_allocated(device))
                reserved.append(torch.cuda.max_memory_reserved(device))
        _check_slots(cache, model.config, batch, length + len(steps))
        final = cache_bytes(cache)
        del cache

    median = float(np.median(durations))
    targets = batch * (len(steps) or length)
    return dict(batch=batch, prefix_length=length, decode_steps=len(steps), parity=parity,
                median_ms=median * 1000, p95_ms=float(np.percentile(durations, 95)) * 1000,
                targets_s=targets / median, resident_allocated_bytes=resident,
                peak_allocated_bytes=max(peaks) if cuda else None,
                peak_reserved_bytes=max(reserved) if cuda else None,
                incremental_peak_bytes=max(peaks) - resident if cuda else None,
                initial_cache_bytes=initial, cache_bytes=final, cache_growth_bytes=final - initial)


@torch.inference_mode()
def profile(model, prefixes, *, prefill_lengths=PREFILL_LENGTHS, decode_prefix=512,
            decode_length=128, repetitions=30, warmup=3, parity_rtol=1e-5, d0_rtol=None):
    """Score one resident model on four frozen rows of prefix and continuation IDs.

    The decode timer covers all single-token calls in one trial. Each trial
    starts with a fresh prefix cache. Set parity_rtol from same-backend probes.
    """
    if prefixes.ndim != 2 or len(prefixes) < 4 or prefixes.shape[1] < max(
            *prefill_lengths, decode_prefix + decode_length):
        raise ValueError("expected four complete rows of matched token IDs")
    if repetitions < 1 or decode_length < 1:
        raise ValueError("expected positive repetitions and decode length")
    model.eval()
    tokens = prefixes.to(device=model.device, dtype=torch.long)
    settings = dict(repetitions=repetitions, warmup=warmup, rtol=parity_rtol, d0_rtol=d0_rtol)
    prefill = [_measure(model, tokens[:1, :n], (), **settings) for n in prefill_lengths]
    decode = []
    for batch in (1, 4):
        prompt = tokens[:batch, :decode_prefix]
        steps = tokens[:batch, decode_prefix:decode_prefix + decode_length].split(1, dim=1)
        decode.append(_measure(model, prompt, steps, **settings))
    spec = getattr(model, "fold_spec", None)
    return dict(arm=spec.arm if spec else "T0", device=str(model.device), dtype=str(model.dtype),
                d0=any(isinstance(m, FoldedLinear) and m.d0 for m in model.modules()),
                arithmetic_crossover=arithmetic_crossover(model), prefill=prefill, decode=decode,
                repetitions=repetitions, warmup=warmup)
