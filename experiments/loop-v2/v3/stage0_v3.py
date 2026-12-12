"""One GPU1 invocation for the two predeclared V3 gates."""
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

START = time.monotonic()
BASE = Path(__file__).resolve().parent.parent
ROOT = BASE.parents[1]
ART = Path('/data2/primus-baseline/loop-v2/v3')
RESULT = ART / 'stage0_v3.json'
sys.path[:0] = [str(BASE), str(BASE / 'infra'), str(ROOT)]


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    os.replace(temp, path)


class Gate:
    def __init__(self):
        self.current = None
        self.report = {
            'schema': 'loop-colipri-v3-gates-1', 'started_utc': utc(), 'status': 'running',
            'runtime': {'physical_gpu': 1, 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                        'precision': 'BF16', 'sdpa': 'FlashAttention only',
                        'compile_mode': 'default', 'training_steps': 0,
                        'wall_limit_seconds_including_local_sync': 300,
                        'latency_protocol': 'One compile/first call and one CUDA-event timed call per model and batch. Shared native baselines.'},
            'phaseode': {'status': 'pending'}, 'amr': {'status': 'pending'},
        }

    def publish(self, key, value):
        self.report[key] = value
        self.report['remote_elapsed_s'] = time.monotonic() - START
        atomic(RESULT, self.report)
        print('V3CHECK ' + json.dumps({key: value, 'remote_elapsed_s': self.report['remote_elapsed_s']},
                                      ensure_ascii=False, allow_nan=False, separators=(',', ':')), flush=True)

    def partial(self, key, value):
        slot = self.report[self.current]
        slot.setdefault('parts', {})[key] = value
        self.publish(self.current, slot)


def execute(gate):
    import torch
    import torch.nn.functional as F
    import blosc2
    import numpy as np
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from data_stage import resolve_data_dir
    import stage0_symbasis as s0
    import stage0_phaseode
    import stage0_amr

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '1' or torch.cuda.device_count() != 1:
        raise RuntimeError('The one-shot gate requires physical GPU 1 exclusively')
    torch.manual_seed(17)
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    import torch._dynamo.config as dynamo_config
    if hasattr(dynamo_config, 'recompile_limit'):
        dynamo_config.recompile_limit = max(64, dynamo_config.recompile_limit)

    class NativeTimes(dict):
        def __init__(self, ctx):
            super().__init__()
            self.ctx = ctx
            self.compiled = torch.compile(ctx.native, mode='default', fullgraph=True, dynamic=False)

        def __missing__(self, batch):
            v = self.ctx.timing(self.compiled, self.ctx.images[:batch])
            self[batch] = v
            gate.publish('native_latency_ms', dict(self))
            return v

    class Context:
        def __init__(self):
            self.device = torch.device('cuda', 0)
            self.model = s0.load_model().eval().requires_grad_(False).to(self.device, dtype=torch.bfloat16)
            self.eva = self.model.eva
            for block in self.eva.blocks:
                block.attn.fused_attn = True
            self.projector, self.pooler = s0._semantic_head(str(self.device))
            self.projector.to(torch.bfloat16)
            self.pooler.to(torch.bfloat16)
            self.save = gate.partial
            self.data_dir = Path(resolve_data_dir())
            if not self.data_dir.is_relative_to('/dev/shm/loop_v2_kits23'):
                raise RuntimeError(f'RAM data path unavailable: {self.data_dir}')
            history = json.loads((s0.OUT / 'symbasis_stage0.json').read_text())
            self.records = history['crop_records']
            self.cases = [r['case'] for r in self.records]
            if len(set(self.cases)) != 12 or self.cases[:4] != [f'case_{n:05d}' for n in range(4)]:
                raise ValueError('Invalid historical four-anchor / eight-blind split')
            self.images = torch.empty((12, 1, 160, 160, 160), device=self.device, dtype=torch.float32)
            self.pre = torch.empty((12, 8000, 864), device=self.device, dtype=torch.bfloat16)
            self.teacher = torch.empty_like(self.pre)
            for i, rec in enumerate(self.records):
                path = s0._sym_cache_path(history['native_cache_id'], rec)
                cache = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
                self.pre[i].copy_(cache['prefix'][0])
                self.teacher[i].copy_(cache['teacher'][0])
                if i == 0:
                    self.rope = cache['rope'].to(device=self.device, dtype=torch.bfloat16)
                volume = blosc2.open(str(self.data_dir / (rec['case'] + '.b2nd')), mode='r')
                crop_index = (slice(None), *(slice(s, s + 160) for s in rec['start']))
                self.images[i].copy_(torch.from_numpy(np.ascontiguousarray(volume[crop_index])))
            self.teacher_vectors = self.embed(self.teacher)
            self.base_ms = NativeTimes(self)
            gate.publish('inputs', {'case_ids': self.cases, 'selection': self.cases[:4], 'blind': self.cases[4:],
                'cache_id': history['native_cache_id'], 'stage0_source': str(s0.OUT),
                'frozen_checkpoint': str(s0.WEIGHTS), 'train_split_only': True, 'ram_data': str(self.data_dir),
                'reference': 'Historical official COLIPRI normalized output and block-2 input, cast once to BF16. Native pooler and mean projector evaluated in BF16.',
                'device_name': torch.cuda.get_device_name(0), 'torch': str(torch.__version__)})

        def tokens(self, images):
            return s0.make_tokens(self.model, images)

        def native(self, images):
            tokens, rope = self.tokens(images)
            for block in self.eva.blocks:
                tokens = block(tokens, rope=rope)
            return self.eva.norm(tokens)

        def projected(self, tokens):
            return F.linear(tokens, self.projector.weight[:, :, 0, 0, 0], self.projector.bias)

        def qk(self, seq):
            q_w, k_w, v_w = self.pooler.in_proj_weight.chunk(3)
            q_b, k_b, v_b = self.pooler.in_proj_bias.chunk(3)
            b, n, _ = seq.shape
            mean = seq.mean(dim=1)
            q = F.linear(mean, q_w, q_b).reshape(b, 12, 1, 64)
            k = F.linear(seq, k_w, k_b).reshape(b, n, 12, 64).transpose(1, 2)
            return mean, q, k, v_w, v_b

        def attn_weights(self, tokens):
            seq = self.projected(tokens)
            _, q, k, _, _ = self.qk(seq)
            scores = torch.matmul(q, k.transpose(-2, -1)).float() * (64 ** -0.5)
            return scores.softmax(dim=-1).mean(dim=1).squeeze(1)

        def embed(self, tokens):
            seq = self.projected(tokens)
            mean, q, k, v_w, v_b = self.qk(seq)
            b, n, _ = seq.shape
            v = F.linear(seq, v_w, v_b).reshape(b, n, 12, 64).transpose(1, 2)
            attended = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0).reshape(b, 768)
            return self.pooler.out_proj(attended), mean

        @staticmethod
        def timing(call, images):
            call(images)
            torch.cuda.synchronize()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            out = call(images)
            end.record()
            end.synchronize()
            if not torch.isfinite(out.reshape(-1)[0]):
                raise FloatingPointError('Nonfinite encoder output in paired timing')
            return start.elapsed_time(end)

    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        ctx = Context()
        pending = []
        for key, run in [('phaseode', stage0_phaseode.run), ('amr', stage0_amr.run)]:
            gate.current = key
            started = time.monotonic()
            gate.publish(key, {'status': 'running', 'parts': {}})
            try:
                finish = run(ctx, defer_timing=True)
                pending.append((key, finish, time.monotonic() - started))
            except Exception as err:
                partial = gate.report[key]
                gate.publish(key, {**partial, 'status': 'execution_error', 'error': str(err),
                                   'traceback': traceback.format_exc(limit=5),
                                   'elapsed_seconds': time.monotonic() - started})
        for key, finish, feature_seconds in pending:
            gate.current = key
            started = time.monotonic()
            try:
                result = finish()
                gate.publish(key, {'status': 'complete', 'result': result, 'feature_seconds': feature_seconds,
                                   'elapsed_seconds': feature_seconds + time.monotonic() - started})
            except Exception as err:
                partial = gate.report[key]
                gate.publish(key, {**partial, 'status': 'execution_error', 'error': str(err),
                                   'traceback': traceback.format_exc(limit=5), 'feature_seconds': feature_seconds,
                                   'elapsed_seconds': feature_seconds + time.monotonic() - started})
        gate.publish('status', 'finished')


if __name__ == '__main__':
    ART.mkdir(parents=True, exist_ok=True)
    with (ART / 'stage0_v3.started').open('x') as f:
        f.write(utc() + '\n')
    gate = Gate()
    gate.publish('started_utc', gate.report['started_utc'])
    gate.publish('runtime', gate.report['runtime'])
    try:
        execute(gate)
    except Exception as exc:
        gate.publish('fatal', {'message': str(exc), 'traceback': traceback.format_exc(limit=8)})
        gate.publish('status', 'execution_error')
        raise
