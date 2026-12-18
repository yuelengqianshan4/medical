"""Single-arm Qwen3 distillation with FP32 AdamW masters and fixed token budgets."""

import json
import math
import os
import subprocess
import time
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import torch

from .distill_loss import tiled_backward

DEV_STEPS = {1: (0, 16, 64, 128, 192, 256), 2: (0, 128, 512, 1024, 1536, 2048)}
PRIMARY = ("A-G", "J-G")
CONTROLS = ("A-S", "J-S", "I-B", "P-B", "J-B", "J-BG")
WINDOWS_PER_UPDATE = 16
CONTEXT = 1024
TARGETS_PER_UPDATE = WINDOWS_PER_UPDATE * CONTEXT
GIB = 2**30


def learning_rate(stage, update):
    """One-based update schedule, with zero at both schedule endpoints."""
    warmup, end = DEV_STEPS[stage][1], DEV_STEPS[stage][-1]
    if not 0 <= update <= end:
        raise ValueError(f"Update outside stage {stage}")
    if update <= warmup:
        return 3e-4 * update / warmup
    progress = (update - warmup) / (end - warmup)
    return 1.5e-4 * (1 + math.cos(math.pi * progress))


def h2_decision(anchor_dev, joint_dev, kl_ci):
    """Stage 1 paired dev summaries and J-G minus A-G KL interval at 256."""
    steps = DEV_STEPS[1]
    a, j = anchor_dev[256], joint_dev[256]
    crossing = next((u for u in steps if joint_dev[u]["kl"] <= a["kl"]), None)
    delta = j["nll"] - a["nll"]
    return dict(pause=True, first_crossing=crossing, crossed_by_192=crossing is not None and crossing <= 192,
                kl_differences={u: joint_dev[u]["kl"] - anchor_dev[u]["kl"] for u in steps},
                kl_ci=tuple(kl_ci), nll_difference=delta,
                stage2_eligible=bool(kl_ci[0] <= kl_ci[1] < 0 and delta <= 0))


def track_b_decision(b2, b3, b4):
    """Step-0 KL on the selection C4 split. Ties go to B4."""
    selected, score = ("B3", b3) if b3 < b4 else ("B4", b4)
    gain = (b2 - score) / b2 if b2 > 0 else 0.0
    return dict(pause=True, selected=selected, relative_kl_reduction=gain,
                track_b_eligible=bool(b2 > 0 and score < 4 * b2 / 5))


def check_stage(arm, stage, *, approved=False, decision=None):
    """Apply §9 2A/3A/4A. Eligibility never authorizes another run."""
    decision = decision or {}
    if stage == 1:
        if arm in PRIMARY or (arm in CONTROLS and approved):
            return
        if approved and decision.get("track_b_eligible") and arm in ("B2", decision["selected"]):
            return
    elif stage == 2 and approved and arm in (*PRIMARY, "J-S", "P-G", "PO-G") and decision.get("stage2_eligible"):
        return
    raise PermissionError(f"Stage {stage} {arm} is outside the approved scope or spending rule")


class MasterAdamW:
    """One master, accumulator and AdamW state per distinct student parameter."""

    def __init__(self, model, *, offload=False, slab_elements=16 * 1024**2):
        # named_parameters removes duplicate objects, including the tied lm_head.
        self.names, self.params = zip(*model.named_parameters())
        if not all(p.requires_grad for p in self.params):
            raise ValueError("All student parameters must be trainable")
        self.offload = offload
        self.slab_elements = slab_elements
        self.accumulators = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
        self.masters = []
        for p, acc in zip(self.params, self.accumulators):
            device = "cpu" if offload else p.device
            master = p.detach().to(device=device, dtype=torch.float32, copy=True)
            master.grad = torch.empty_like(master) if offload else acc
            self.masters.append(master)
        self.optimizer = torch.optim.AdamW(self.masters, lr=3e-4, betas=(0.9, 0.999),
                                           eps=1e-8, weight_decay=0.1, foreach=False)
        self.microcount = 0

    @torch.no_grad()
    def accumulate(self):
        for name, p, acc in zip(self.names, self.params, self.accumulators):
            if p.grad is None:
                raise RuntimeError(f"Missing microgradient for {name}")
            acc.add_(p.grad)
            p.grad = None
        self.microcount += 1

    def _transfer(self, dst, src):
        # Bound the largest transfer, including the tied embedding table.
        rows = max(1, self.slab_elements // src[0].numel())
        for start in range(0, len(src), rows):
            slab = slice(start, start + rows)
            dst[slab].copy_(src[slab].to(dtype=dst.dtype))

    def _refresh(self):
        for p, master in zip(self.params, self.masters):
            if self.offload:
                self._transfer(p, master)
            else:
                p.copy_(master)

    @torch.no_grad()
    def step(self, lr):
        """Average once, clip the global norm, update and refresh deployed weights."""
        if not self.microcount:
            raise RuntimeError("Expected at least one accumulated microbatch")
        for master, acc in zip(self.masters, self.accumulators):
            acc.div_(self.microcount)
            if self.offload:
                self._transfer(master.grad, acc)
        norm = torch.nn.utils.clip_grad_norm_(self.masters, 1.0, foreach=False, error_if_nonfinite=True)
        self.optimizer.param_groups[0]["lr"] = lr
        self.optimizer.step()
        self._refresh()
        for acc in self.accumulators:
            acc.zero_()
        self.microcount = 0
        return norm.item()

    def state_dict(self):
        if self.microcount:
            raise RuntimeError("Save at an update boundary")
        return dict(names=self.names, masters=self.masters, optimizer=self.optimizer.state_dict())

    @torch.no_grad()
    def load_state_dict(self, state):
        if state["names"] != self.names:
            raise ValueError("Restart topology differs from the student")
        for m, saved in zip(self.masters, state["masters"], strict=True):
            m.copy_(saved)
        # Release live moments before moving the replacement moments to the card.
        self.optimizer.state.clear()
        self.optimizer.load_state_dict(state["optimizer"])
        self._refresh()
        for p, acc in zip(self.params, self.accumulators):
            p.grad = None
            acc.zero_()
        self.microcount = 0


# §5.3 training envelopes in GiB for B=1,2,4 on the 96 GiB card.
_GPU_ENVELOPES = {"main": (60.084, 63.453, 70.192),
                  "B": (61.279, 64.648, 71.387),
                  "location": (63.703, 67.072, 73.811)}
_CARDS = {"4090s": ("3", "4090"), "A6000s": ("1", "RTX PRO 6000")}


def _smi(index, query):
    return subprocess.check_output(["nvidia-smi", "-i", index, query,
                                    "--format=csv,noheader,nounits"], text=True).strip()


def _exclusive(index):
    pids = _smi(index, "--query-compute-apps=pid").splitlines()
    if any(pid.strip() != str(os.getpid()) for pid in pids):
        raise RuntimeError(f"Selected GPU {index} has another compute process")


@dataclass
class Admission:
    host: str
    uuid: str
    arm: str
    batch_size: int
    initial_free_gib: float
    min_free_gib: float

    def sample(self, phase):
        torch.cuda.synchronize(0)
        free = torch.cuda.mem_get_info(0)[0] / GIB
        reserved = torch.cuda.memory_reserved(0) / GIB
        peak = torch.cuda.max_memory_reserved(0) / GIB
        self.min_free_gib = min(self.min_free_gib, free)
        metrics = dict(phase=phase, initial_free_gib=self.initial_free_gib,
                       allocated_gib=torch.cuda.memory_allocated(0) / GIB,
                       peak_allocated_gib=torch.cuda.max_memory_allocated(0) / GIB,
                       reserved_gib=reserved, peak_reserved_gib=peak,
                       free_gib=free, min_free_gib=self.min_free_gib)
        if self.min_free_gib < 6 or free + reserved - peak < 6 or (self.host == "4090s" and peak > 40):
            raise RuntimeError(f"GPU margin failed: {metrics}")
        return metrics


def admit(host, *, owner_released=False, batch_size=1, arm="A-G"):
    """Run before CUDA initialization, with only the released card visible."""
    if not owner_released:
        raise PermissionError("Device and queue release required")
    index, expected = _CARDS[host]
    if batch_size not in ((1,) if host == "4090s" else (1, 2, 4)):
        raise ValueError(f"Unbudgeted microbatch for {host}")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if mask != index and not mask.startswith("GPU-"):
        raise PermissionError(f"Mask to {host} GPU {index} before admission")
    if torch.cuda.is_initialized():
        raise RuntimeError("Admission must precede CUDA initialization")
    uuid, name, mib = [v.strip() for v in _smi(index, "--query-gpu=uuid,name,memory.free").split(",")]
    if mask not in (index, uuid) or expected not in name:
        raise PermissionError(f"Only {host} GPU {index} may be visible")
    _exclusive(index)
    if host == "4090s":
        available = next(line for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemAvailable:"))
        if int(available.split()[1]) * 1024 < 64 * GIB:
            raise RuntimeError("CPU AdamW requires at least 64 GiB available RAM")
        needed = 46
    else:
        layout = "location" if arm.startswith("L-") else "B" if arm.startswith("B") else "main"
        needed = _GPU_ENVELOPES[layout][(1, 2, 4).index(batch_size)] + 6
    free = float(mib) / 1024
    if free < needed:
        raise RuntimeError(f"GPU {index} has {free:.3f} GiB available, need {needed:.3f} GiB")
    # Bind by physical UUID even when CUDA and nvidia-smi order devices differently.
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(0)
    return Admission(host, uuid, arm, batch_size, free, free)


def _save(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def _restore(path, config, optimizer, cuda):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if state["config"] != config:
        raise ValueError("Restart requires the same arm, stage, topology, stream and placement")
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    if cuda:
        torch.cuda.set_rng_state(state["cuda_rng"], 0)
    return state["update"], state["history"]


def _evaluate(student, dev, update):
    student.eval()
    with torch.no_grad():
        result = dev(student, update)
    student.train()
    return result


def train(student, teacher, windows, *, arm, stage, output_dir, dev, batch_size=1,
          resume=None, admission=None, stop_after=None, approved=False, decision=None,
          stream_id=None, handoff=None, save_restart=_save):
    """Fit one fresh fold or resume its own restart.pt, then return to the caller.

    windows is the frozen seed-17 ordered tensor [N, 1025]. dev(student, update)
    returns JSON metrics. stop_after is an absolute update for segmented runs.
    Use a separate output directory for each stage and arm.
    """
    check_stage(arm, stage, approved=approved, decision=decision)
    steps = DEV_STEPS[stage]
    end = steps[-1] if stop_after is None else stop_after
    if not 1 <= end <= steps[-1] or batch_size not in (1, 2, 4):
        raise ValueError("Invalid training budget or microbatch size")
    if windows.ndim != 2 or windows.size(1) != CONTEXT + 1 or len(windows) < end * WINDOWS_PER_UPDATE:
        raise ValueError(f"Expected at least {end * WINDOWS_PER_UPDATE} ordered 1025-ID windows")
    device = next(student.parameters()).device
    if device.type not in ("cpu", "cuda") or next(teacher.parameters()).device != device:
        raise ValueError("Place both models on the same CPU or admitted CUDA device")
    cuda = device.type == "cuda"
    if cuda:
        if (admission is None or device.index != 0 or admission.batch_size != batch_size
                or admission.arm != arm or admission.uuid != os.environ.get("CUDA_VISIBLE_DEVICES")):
            raise PermissionError("Training requires admission for this device, arm and batch size")
        if any(p.dtype != torch.bfloat16 for m in (student, teacher) for p in m.parameters()):
            raise ValueError("Deploy the teacher and student in BF16 before training")
        torch.cuda.manual_seed(17)
    elif admission is not None:
        raise ValueError("A GPU admission requires CUDA models")
    torch.random.default_generator.manual_seed(17)
    teacher.requires_grad_(False).eval()
    student.requires_grad_(True).train()
    spec = getattr(student, "fold_spec", None)
    if spec is not None:
        from .modeling import set_checkpoint_pairs, set_d0
        from .topology import make_spec, verify_schema

        if spec.arm != arm:
            raise ValueError("Arm differs from the original fold")
        # Device transfer may replace Parameter objects independently.
        for model, layout in ((teacher, make_spec("T0", spec.depth)), (student, spec)):
            if model.lm_head.weight is not model.model.embed_tokens.weight:
                model.lm_head.weight = model.model.embed_tokens.weight
            verify_schema(model, layout)
        set_checkpoint_pairs(student, True)
        set_d0(student, False)
    student.zero_grad(set_to_none=True)
    placement = admission.host if cuda else "cpu"
    config = dict(arm=arm, stage=stage, batch_size=batch_size, seed=17, stream_id=stream_id,
                  placement=placement, spec=spec.to_dict() if spec else None)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    restart = output / "restart.pt"
    trace = output / "updates.jsonl"
    opt = MasterAdamW(student, offload=placement == "4090s")
    if resume is not None:
        start, history = _restore(resume, config, opt, cuda)
        if start >= end:
            raise ValueError("Restart has already reached the requested update")
        # Save/reload telemetry is measured after the snapshot was serialized.
        previous = Path(resume).with_name("updates.jsonl")
        if previous.is_file():
            with previous.open() as log:
                line = next(islice(log, start, None), "")
            if line.endswith("\n"):
                row = json.loads(line)
                if row["update"] == start and row["seconds"] == history[-1]["seconds"] and "memory" in row:
                    history[-1]["memory"] = row["memory"]
    else:
        start = 0
        history = [dict(update=0, targets=0, dev=_evaluate(student, dev, 0))]
    if cuda:
        history[-1]["initial_memory"] = admission.sample("resume" if resume else "dev_0")
    with trace.open("w") as log:
        for row in history:
            print(json.dumps(row, allow_nan=False), file=log)
    for update in range(start + 1, end + 1):
        if cuda:
            _exclusive(_CARDS[placement][0])
            torch.cuda.synchronize(0)
        t0 = time.perf_counter()
        first = (update - 1) * WINDOWS_PER_UPDATE
        total = torch.zeros((), dtype=torch.float32, device=device)
        samples = []
        for ids in windows[first:first + WINDOWS_PER_UPDATE].split(batch_size):
            ids = ids.to(device=device, dtype=torch.long)
            x, y = ids[:, :-1], ids[:, 1:]
            with torch.no_grad():
                t = teacher(input_ids=x, use_cache=False).logits
            s = student(input_ids=x, use_cache=False).logits
            total.add_(tiled_backward(s, t, y))
            if cuda and update <= 2:
                samples.append(admission.sample("backward"))
            del s, t
            opt.accumulate()
            if cuda and update <= 2:
                samples.append(admission.sample("accumulation"))
        loss = total.item() / opt.microcount
        if not math.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at update {update}")
        lr = learning_rate(stage, update)
        norm = opt.step(lr)
        if cuda:
            samples.append(admission.sample("step"))
        elapsed = time.perf_counter() - t0
        row = dict(update=update, targets=update * TARGETS_PER_UPDATE, loss=loss, lr=lr,
                   grad_norm=norm, seconds=elapsed, targets_s=TARGETS_PER_UPDATE / elapsed)
        if update == steps[1] + 20:
            duration = elapsed + sum(item["seconds"] for item in history[-19:])
            row["post_warmup_20_targets_s"] = 20 * TARGETS_PER_UPDATE / duration
        if update in steps:
            row["dev"] = _evaluate(student, dev, update)
            if cuda:
                samples.append(admission.sample("dev"))
        if cuda:
            row["memory"] = samples
        history.append(row)
        yielding = update < end and handoff is not None and handoff()
        if yielding or update in steps or update in (2, steps[1] + 20, end):
            save_restart(restart, dict(config=config, update=update, history=history,
                                       optimizer=opt.state_dict(), rng=torch.get_rng_state(),
                                       cuda_rng=torch.cuda.get_rng_state(0) if cuda else None))
            if cuda:
                samples.append(admission.sample("save"))
            if update == 2:
                _restore(restart, config, opt, cuda)
                if cuda:
                    samples.append(admission.sample("reload"))
        if update == steps[-1]:
            _save(output / "endpoint.pt", dict(spec=config["spec"], config=config,
                                               state_dict=student.state_dict()))
            if cuda:
                samples.append(admission.sample("endpoint"))
        with trace.open("a") as log:
            print(json.dumps(row, allow_nan=False), file=log)
        if yielding:
            return dict(config=config, update=update, pause=True, handoff=True)
    return dict(config=config, update=end, pause=True,
                dev={r["update"]: r["dev"] for r in history if "dev" in r},
                post_warmup_20_targets_s=next((r["post_warmup_20_targets_s"] for r in history
                                              if "post_warmup_20_targets_s" in r), None))
