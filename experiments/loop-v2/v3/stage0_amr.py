"""One-shot, zero-training AMR-Loop3D probe on the official COLIPRI encoder."""
import copy
import math
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F
from timm.models.eva import apply_rot_embed_cat


GRID, CELLS, FINE = 8000, 1000, 1536
CORE = (4, 7, 10)
OPTIONS = ((0.75, 0.0), (0.75, 1.0), (1.0, 0.0), (1.0, 1.0))


def _key(beta, weight):
    return f'beta={beta:g},lambda_sem={weight:g}'


def _gather(rows, index):
    return rows.gather(1, index.unsqueeze(-1).expand(-1, -1, rows.shape[-1]))


def _pack(coarse, fine):
    # Every attention tile contains positive-mass fine keys even when adjacent
    # cells are entirely selected. Q, K, V, phases and weights share this order.
    pairs = torch.stack((fine[:, :CELLS], coarse), dim=2).flatten(1, 2)
    return torch.cat((pairs, fine[:, CELLS:]), dim=1)


def _unpack(rows):
    pairs = rows[:, :2 * CELLS]
    return pairs[:, 1::2], torch.cat((pairs[:, ::2], rows[:, 2 * CELLS:]), dim=1)


def _zscore(values):
    var, mean = torch.var_mean(values.float(), dim=1, correction=0, keepdim=True)
    return (values - mean) / var.sqrt().clamp_min(1e-6)


def _blend(x, y, beta):
    return (x.float() + beta * (y.float() - x.float())).to(x.dtype)


def _augmented_attention(attn, x, phase, log_mass):
    b, n, width = x.shape
    heads = attn.num_heads
    q = attn.q_proj(x).reshape(b, n, heads, -1).transpose(1, 2)
    k = attn.k_proj(x).reshape(b, n, heads, -1).transpose(1, 2)
    v = attn.v_proj(x).reshape(b, n, heads, -1).transpose(1, 2)
    half = getattr(attn, 'rotate_half', False)
    q = apply_rot_embed_cat(attn.q_norm(q), phase, half=half).type_as(v)
    k = apply_rot_embed_cat(attn.k_norm(k), phase, half=half).type_as(v)
    # Keep the native 1/sqrt(72) scale after padding to head width 80.
    # A zero-mass remainder has exactly -inf key bias, including after every block.
    scale = attn.scale
    key_volume = (log_mass[:, None, :, None] / scale).expand(-1, heads, -1, -1).to(k.dtype)
    dim = v.shape[-1]
    pad = (-(dim + 1)) % 8
    q = F.pad(torch.cat((q, torch.ones_like(q[..., :1])), dim=-1), (0, pad))
    k = F.pad(torch.cat((k, key_volume), dim=-1), (0, pad))
    v = F.pad(v, (0, pad + 1))
    out = F.scaled_dot_product_attention(q, k, v, dropout_p=attn.attn_drop.p if attn.training else 0., scale=scale)
    out = out[..., :dim].transpose(1, 2).reshape(b, n, width)
    return attn.proj_drop(attn.proj(attn.norm(out)))


class _CoreBody(nn.Module):
    """Original non-norm weights from a single shared EVA block."""
    def __init__(self, src):
        super().__init__()
        self.attn, self.mlp = src.attn, src.mlp
        self.drop_path1, self.drop_path2 = src.drop_path1, src.drop_path2
        self.gamma_1, self.gamma_2 = src.gamma_1, src.gamma_2

    def forward(self, x, norms, rope, log_mass=None):
        h = norms[0](x)
        a = self.attn(h, rope=rope) if log_mass is None else _augmented_attention(self.attn, h, rope, log_mass)
        if self.gamma_1 is not None:
            a = self.gamma_1 * a
        x = x + self.drop_path1(a)
        m = self.mlp(norms[1](x))
        if self.gamma_2 is not None:
            m = self.gamma_2 * m
        return x + self.drop_path2(m)


class AMREncoder(nn.Module):
    def __init__(self, ctx, beta=0.75, lambda_sem=1.0):
        super().__init__()
        eva = ctx.eva
        self.prelude = nn.ModuleList([eva.blocks[i] for i in (0, 1)])
        self.core = nn.ModuleList([_CoreBody(eva.blocks[i]) for i in CORE])
        self.step_norms = nn.ModuleList([nn.ModuleList((eva.blocks[i].norm1, eva.blocks[i].norm2)) for i in range(2, 14)])
        self.coda = nn.ModuleList([eva.blocks[i] for i in (14, 15)])
        self.final_norm = eva.norm
        self.tokenize, self.semantic = ctx.tokens, ctx.attn_weights
        self.beta, self.lambda_sem = beta, lambda_sem
        ids = torch.arange(GRID, device=ctx.rope.device)
        members = ids.reshape(10, 2, 10, 2, 10, 2).permute(0, 2, 4, 1, 3, 5).reshape(CELLS, 8)
        self.register_buffer('members', members.flatten(), persistent=False)
        self.register_buffer('anchors', members[:, 0].contiguous(), persistent=False)
        cell = (ids // 400 // 2 * 10 + (ids // 20 % 20) // 2) * 10 + (ids % 20) // 2
        self.register_buffer('cell', cell, persistent=False)

    def prefix(self, tokens, rope):
        for block in self.prelude:
            tokens = block(tokens, rope=rope)
        return tokens

    def dense_core(self, x, rope):
        for i, body in enumerate(self.core):
            x = body(x, self.step_norms[i], rope)
        return x

    def finish(self, x, rope):
        for block in self.coda:
            x = block(x, rope=rope)
        return self.final_norm(x)

    def adaptive_pass(self, x, rope, step, beta, lambda_sem, diagnostics=False):
        b, n, width = x.shape
        cells = x.index_select(1, self.members).reshape(b, CELLS, 8, width).float()
        means = cells.mean(dim=2)
        deviation = (x.float() - means.index_select(1, self.cell)).norm(dim=-1)
        affinity = self.semantic(x).float()
        scores = _zscore(deviation) + lambda_sem * _zscore((affinity + 1e-12).log())
        # Stable ties use the original raster token index. Membership is frozen
        # for these three blocks and recomputed from the lifted state next pass.
        indices = scores.argsort(dim=1, descending=True, stable=True)[:, :FINE]
        selected = torch.zeros((b, n), device=x.device, dtype=torch.bool).scatter(1, indices, True)
        rem = (~selected).index_select(1, self.members).reshape(b, CELLS, 8)
        mass = rem.sum(dim=2)
        coarse = ((cells * rem.unsqueeze(-1)).sum(dim=2) / mass.clamp_min(1).unsqueeze(-1)).to(x.dtype)
        fine = _gather(x, indices)
        packed = _pack(coarse, fine)
        counts = _pack(mass, torch.ones_like(indices))
        log_mass = counts.float().log()
        phase_table = rope.reshape(-1, GRID, rope.shape[-1]).expand(b, -1, -1)
        phase = _pack(phase_table.index_select(1, self.anchors), _gather(phase_table, indices)).unsqueeze(1)
        hidden = packed
        for j, body in enumerate(self.core):
            hidden = body(hidden, self.step_norms[step + j], phase, log_mass)
            hidden = torch.where(counts.unsqueeze(-1) > 0, hidden, 0.)
        coarse_delta, fine_delta = _unpack((hidden.float() - packed.float()) * beta)
        lifted = (x.float() + coarse_delta.index_select(1, self.cell)).to(x.dtype)
        lifted = lifted.scatter(1, indices.unsqueeze(-1).expand(-1, -1, width), (fine.float() + fine_delta).to(x.dtype))
        evidence = None
        if diagnostics:
            valid = selected | (mass.index_select(1, self.cell) > 0)
            c = coarse.index_select(1, self.cell).float()
            reconstruct = ((x.float() - c) + c - x.float()).abs().amax(dim=-1).masked_fill(selected, 0.)
            evidence = torch.stack((counts.sum(1).float(), valid.sum(1).float(), (mass == 0).sum(1).float(),
                                    (lifted != x).any(dim=-1).float().mean(1), reconstruct.amax(1)), dim=1)
        return lifted, indices, evidence

    def forward(self, images):
        x, rope = self.tokenize(images)
        pre = self.prefix(x, rope)
        x = _blend(pre, self.dense_core(pre, rope), self.beta)
        for step in (3, 6, 9):
            x, _, _ = self.adaptive_pass(x, rope, step, self.beta, self.lambda_sem)
        return self.finish(x, rope)

    def variants(self, pre, rope, diagnostics=False):
        # Batch the four declared configurations and share the dense first pass.
        b = pre.shape[0]
        dense = self.dense_core(pre, rope)
        a, z = _blend(pre, dense, 0.75), _blend(pre, dense, 1.0)
        x = torch.cat((a, a, z, z), dim=0)
        beta = x.new_tensor([v[0] for v in OPTIONS], dtype=torch.float32).repeat_interleave(b).view(-1, 1, 1)
        weight = x.new_tensor([v[1] for v in OPTIONS], dtype=torch.float32).repeat_interleave(b).view(-1, 1)
        routes, checks = [], []
        for step in (3, 6, 9):
            x, ids, info = self.adaptive_pass(x, rope, step, beta, weight, diagnostics)
            routes.append(ids)
            if diagnostics:
                checks.append(info)
        x = self.finish(x, rope)
        results = {}
        for i, option in enumerate(OPTIONS):
            sl = slice(i * b, (i + 1) * b)
            results[option] = {'tokens': x[sl], 'routes': tuple(ids[sl] for ids in routes)}
            if diagnostics:
                results[option]['lifting'] = torch.stack([info[sl] for info in checks], dim=1)
        return results


def _number(value):
    out = float(value)
    return out if math.isfinite(out) else None


def _means(rows):
    return {name: statistics.fmean(r[name] for r in rows) if rows and all(r[name] is not None for r in rows) else None
            for name in ('rel_l2', 'cos_attn', 'cos_proj')}


def _feature_probe(ctx, variants, embed):
    cases = {_key(*option): [] for option in OPTIONS}
    lift = {key: [] for key in cases}
    targets = ctx.teacher_vectors
    for start in range(0, len(ctx.cases), 2):
        sl = slice(start, start + 2)
        ref = ctx.teacher[sl].float().flatten(1)
        ref_norm = ref.norm(dim=1).clamp_min(1e-12)
        results = variants(ctx.pre[sl].contiguous())
        for option, row in results.items():
            key = _key(*option)
            tokens = row['tokens']
            attn, proj = embed(tokens)
            numbers = torch.stack(((tokens.float().flatten(1) - ref).norm(dim=1) / ref_norm,
                                   F.cosine_similarity(attn.float(), targets[0][sl].float(), dim=1),
                                   F.cosine_similarity(proj.float(), targets[1][sl].float(), dim=1)), dim=1).tolist()
            for case, values in zip(ctx.cases[sl], numbers):
                cases[key].append(dict(case=case, **dict(zip(('rel_l2','cos_attn','cos_proj'), map(_number, values)))))
            lift[key].extend(row['lifting'].tolist())
    settings = {}
    for option in OPTIONS:
        key = _key(*option)
        rows = cases[key]
        lifting = {}
        for i, name in enumerate(('r2', 'r3', 'r4')):
            values = list(zip(*(r[i] for r in lift[key])))
            lifting[name] = {'represented_mass_range': [int(min(values[0])), int(max(values[0]))],
                             'represented_voxels_min': int(min(values[1])), 'zero_mass_cells_max': int(max(values[2])),
                             'actual_voxels_changed_fraction_min': _number(min(values[3])),
                             'remainder_decomposition_max_abs': _number(max(values[4]))}
        settings[key] = dict(beta=option[0], lambda_sem=option[1], **_means(rows), per_case=rows,
                             anchor4=_means(rows[:4]), blind8=_means(rows[4:]), lifting=lifting)
    def rank(option):
        row = settings[_key(*option)]
        l2, cosine = row['rel_l2'], row['cos_attn']
        passes = l2 is not None and cosine is not None and l2 < 0.350 and cosine >= 0.88
        return (not passes, l2 if l2 is not None else math.inf)
    winner = min(OPTIONS, key=rank)
    selected = dict(beta=winner[0], lambda_sem=winner[1], key=_key(*winner))
    return {'settings': settings, 'selected': selected, 'n_crops': len(ctx.cases),
            'selection': 'Both 12-crop feature thresholds, then lowest mean per-crop relative L2. Config order breaks ties; lesion labels and timings excluded.'}


def _dynamo_counts():
    from torch._dynamo.utils import counters
    return (sum(int(v) for v in counters['graph_break'].values()), int(counters['stats']['unique_graphs']))


def _speed(ctx, engine):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    results = {}
    compiled = torch.compile(engine, mode='default', fullgraph=True, dynamic=False)
    for batch in (1, 2):
        row = {'batch': batch, 'fullgraph': True, 'compile_mode': 'default', 'precision': 'BF16',
               'backend': 'FlashAttention only', 'steady_repetitions': 1, 'native_ms': None, 'amr_ms': None,
               'speedup': None, 'graph_breaks': None}
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            try:
                row['native_ms'] = float(ctx.base_ms[batch])
                breaks, graphs = _dynamo_counts()
                start = time.monotonic()
                row['amr_ms'] = float(ctx.timing(compiled, ctx.images[:batch]))
                row['first_plus_steady_wall_s'] = time.monotonic() - start
                after_breaks, after_graphs = _dynamo_counts()
                row['graph_breaks'] = after_breaks - breaks
                row['new_unique_graphs'] = after_graphs - graphs
                row['speedup'] = _number(row['native_ms'] / row['amr_ms'])
                row['status'] = 'measured'
            except Exception as exc:
                row['status'] = 'error'
                row['error'] = f'{type(exc).__name__}: {exc}'
        results[str(batch)] = row
        ctx.save('speed', dict(results))
    return results


def run(ctx, *, defer_timing=False):
    from amr_audit import run_audit
    from torch.nn.attention import SDPBackend, sdpa_kernel
    engine = AMREncoder(ctx).eval()
    # Fixed 20^3 geometry and identical B2 evidence outputs for both cohorts:
    # the exact same compiled variants graph handles the 12 and the 40 crops.
    def variants_forward(pre):
        return engine.variants(pre, ctx.rope, diagnostics=True)
    variants = torch.compile(variants_forward, mode='default', fullgraph=True, dynamic=False)
    embed = torch.compile(ctx.embed, mode='default', fullgraph=True, dynamic=False)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        features = _feature_probe(ctx, variants, embed)
    features['execution'] = 'BF16, FlashAttention only, torch.compile(default, fullgraph=True), shared B2 four-setting forward and pooled embeddings'
    ctx.save('features12', features)
    selected = features['selected']
    engine.beta, engine.lambda_sem = selected['beta'], selected['lambda_sem']

    def native_reference(images):
        x, rope = ctx.tokens(images)
        pre = engine.prefix(x, rope)
        teacher = pre
        for i in range(2, 16):
            teacher = ctx.eva.blocks[i](teacher, rope=rope)
        return pre, ctx.eva.norm(teacher)

    native = torch.compile(native_reference, mode='default', fullgraph=True, dynamic=False)

    def predict(images):
        pre, teacher = native(images)
        return variants(pre.contiguous()), teacher

    audit_ctx = copy.copy(ctx)
    audit_ctx.embed = embed
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        audit = run_audit(audit_ctx, predict)
    ctx.save('audit40', audit)

    def finish():
        speed = _speed(ctx, engine)
        feature = features['settings'][selected['key']]
        oracle = audit.get('oracle', {})
        def minimum(value, threshold):
            return value is not None and value >= threshold
        criteria = {'rel_l2': feature['rel_l2'] is not None and feature['rel_l2'] < 0.350,
                    'cos_attn': minimum(feature['cos_attn'], 0.88), 'audit_complete': audit.get('complete') is True,
                    'oracle_boundary': minimum(oracle.get('tumor_boundary'), 0.99),
                    'oracle_small_tumor': minimum(oracle.get('small_tumor'), 0.99),
                    'speed_b1': minimum(speed['1']['speedup'], 1.48), 'speed_b2': minimum(speed['2']['speedup'], 1.48),
                    'zero_graph_breaks': all(row['graph_breaks'] == 0 and row['status'] == 'measured' for row in speed.values())}
        passed = all(criteria.values())
        return {'passed': passed, 'decision': 'PASS' if passed else 'FAIL', 'selected': selected,
                'features12': features, 'audit40': audit, 'speed': speed, 'criteria': criteria,
                'topology': {'prelude': [0,1], 'core': list(CORE), 'coda': [14,15], 'step_norms': list(range(2,14)),
                             'dense_calls': 7, 'symmetric_sparse_calls': 9, 'sparse_sequence': 2536,
                             'head_width': 72, 'augmented_head_width': 80, 'fine': FINE, 'coarse': CELLS,
                             'beta_convention': 'One net residual scaling at each three-block core pass, including its dense first pass.'}}
    return finish if defer_timing else finish()
