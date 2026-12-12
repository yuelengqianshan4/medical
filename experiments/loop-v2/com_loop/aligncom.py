"""CoM-Loop Stage B2. No eval-set inputs. All mutable work stays below root."""
import gc
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

NAMES = ("total", "fd_global", "kl_682", "fd_local", "clean_cos",
         "grad_norm_adapter", "grad_norm_core", "valid_keys", "focal_angle_deg")
ARMS = ("H_6x2", "F_6x2", "H_4x3", "G16")
B3_RESERVE = 1500.


def _objective(z, zloc, t, tloc, tsub, bank, valid):
    # Head and teacher use a shared feature space. Compute all reductions in FP32.
    z, zloc = (F.normalize(x.float(), dim=-1) for x in (z, zloc))
    t, tloc, tsub = (F.normalize(x.detach().float(), dim=-1) for x in (t, tloc, tsub))
    d = tloc - tsub
    u = d - (t*d).sum(-1, keepdim=True)*t
    shift = .05*u/u.norm(dim=-1, keepdim=True).clamp_min(1.)
    target = F.normalize(t + shift, dim=-1)

    def logp(x):
        return ((x @ bank.T)/.07).masked_fill(~valid, -torch.inf).log_softmax(-1)

    pt, ps = logp(t), logp(z)
    # Mask before subtraction and multiplication so there is no 0 * (-inf - -inf).
    kl = (pt.exp()*(pt.masked_fill(~valid, 0.) - ps.masked_fill(~valid, 0.))).sum(-1)
    fd = 1. - (z*target).sum(-1)
    local = 1. - (zloc*tloc).sum(-1)
    loss = (fd + .50*kl + .10*local).mean()
    return loss, torch.stack((loss.detach(), fd.detach().mean(), kl.detach().mean(),
                              local.detach().mean(), (z.detach()*t).sum(-1).mean(),
                              valid.float().sum(-1).mean(),
                              shift.norm(dim=-1).atan().rad2deg().mean()))


def _optimizer(net):
    adapters, core = map(list, net.groups())
    managed = adapters + core
    if not adapters or not core or len(set(map(id, managed))) != len(managed):
        raise ValueError("empty group or duplicate parameter in net.groups()")
    if not set(map(id, managed)) <= set(map(id, net.parameters())):
        raise ValueError("unregistered trainable parameter")
    net.eval().requires_grad_(False)
    matrices, skip = [], []
    for p in adapters:
        p.requires_grad_(True)
        # Loop identities (k-1,864), LayerNorm weights and all bias vectors.
        (skip if p.ndim < 2 or (p.shape[-1] == 864 and p.numel() <= 1728) else matrices).append(p)
    opt = torch.optim.AdamW([dict(params=matrices, weight_decay=0.),
                             dict(params=skip, weight_decay=0.),
                             dict(params=core, weight_decay=0.)],
                            lr=0., betas=(.9, .98), eps=1e-8,
                            fused=adapters[0].is_cuda)
    return adapters, core, opt


def _schedule(step, thaw, core, opt):
    q = min(1., step/40.)*(.1 + .45*(1.+math.cos(math.pi*max(step-40, 0)/460.)))
    adapter_lr = 2.5e-5*q
    core_lr = 3.75e-6*q*min(1., (step-100)/40.) if thaw and step > 100 else 0.
    if step == 101:
        for p in core:
            if p in opt.state:
                raise AssertionError("frozen core already has Adam state")
            p.requires_grad_(thaw)
    for group, lr in zip(opt.param_groups, (adapter_lr, adapter_lr, core_lr)):
        group["lr"] = lr
    return adapter_lr, core_lr


def _fork(net, opt, device):
    return dict(model=net.state_dict(), optimizer=opt.state_dict(), next_step=101,
                torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
                numpy_rng=np.random.get_state(),
                cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def _restore(state, net, opt, device):
    net.load_state_dict(state["model"], strict=True)
    opt.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    if state["next_step"] != 101:
        raise AssertionError("wrong branch cursor")


def _save(obj, path):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _forward(net, head, batch, bank):
    ct, t, tloc, tsub, region, valid = batch
    if (ct.shape != (4, 1, 192, 192, 192) or valid.shape != (4, 682)
            or valid.dtype != torch.bool or region.shape != (4, 1728)
            or any(x.shape != (4, 768) for x in (t, tloc, tsub))):
        raise ValueError("unexpected teacher cache layout")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tokens = net(ct)
        if tokens.shape != (4, 13824, 864):
            raise ValueError("wrong 192^3 feature grid")
        z = head(tokens)
        zloc = head(tokens.gather(1, region.unsqueeze(-1).expand(-1, -1, 864)))
    return _objective(z, zloc, t, tloc, tsub, bank, valid)


def _gate_samples(net):
    # Odd stride to avoid aliasing a fixed subset of channels. No RNG consumed.
    if len(net.deltas) not in (1, 2):
        raise ValueError("wrong gate count")
    return torch.stack([d.detach().flatten()[::11521].float().clone() for d in net.deltas])


def _quantiles(samples):
    x = torch.cat(samples, dim=1).cpu()
    if not torch.isfinite(x).all():
        raise FloatingPointError("nonfinite gate")
    def values(a):
        return dict(zip(("p10", "p50", "p90"), torch.quantile(
            a, torch.tensor([.10, .50, .90])).tolist()))
    return {**values(x.flatten()), "by_loop": [values(a) for a in x],
            "n": x.numel(), "stride": 11521}


def _assert_holdout(initial, best, current):
    floor=min(initial-.010,.985)
    peak_floor=min(best-.015,.985)
    limit=max(floor,peak_floor)
    if not all(map(math.isfinite,(initial,best,current))) or current<limit:
        raise FloatingPointError(f"invalid holdout {current}, floor {limit}, initial {initial}, best {best}")
    return limit


def _held(health, net):
    with torch.no_grad():
        result = float(health(net.eval()))
    net.eval()
    if not math.isfinite(result):
        raise FloatingPointError("nonfinite holdout")
    return result


def _branch_audit(adapters, gradients, arm, audit):
    # CPU reference is retained only from H101 until F101. Flash-attention
    # backward may use nondeterministic reductions, so record actual differences.
    label = "clipped_grad" if gradients else "updated"
    x = torch.cat([(p.grad if gradients else p).detach().flatten()
                   for p in adapters]).cpu().float()
    if arm == "H_6x2":
        audit[label] = x
        return None
    reference = audit.pop(label)
    delta = x - reference
    return dict(max_abs=float(delta.abs().max()), bitwise=bool(torch.equal(x, reference)),
                rel_l2=float(delta.norm()/reference.norm().clamp_min(1e-12)))


def _run_arm(arm, root, factory, head, health, check, stream, doc, emit, audit):
    start = time.monotonic()
    device = stream.bank.device
    frozen = arm == "F_6x2"
    fork_path = root / "H_6x2_step100_fork.pt"
    entry = doc["arms"][arm] = dict(status="initializing", intervals=[])
    net = factory(arm)
    adapters, core, opt = _optimizer(net)
    entry.update(adapter_numel=sum(p.numel() for p in adapters),
                 core_numel=sum(p.numel() for p in core), thaw_core=not frozen)
    if frozen:
        # Trusted artifact written earlier by the same process. CPU RNG states
        # must stay on CPU even if model parameters reside on the GPU.
        state = torch.load(fork_path, map_location="cpu", weights_only=False)
        _restore(state, net, opt, device)
        del state
        parent = doc["arms"]["H_6x2"]
        entry.update(holdout_step0=parent["holdout_step0"], fork=fork_path.name,
                     inherited_steps=100, intervals=parent["intervals"][:4])
    else:
        entry["holdout_step0"] = _held(health, net)
    bestpath=root/(arm+"_best.pt")
    if frozen:
        import shutil
        prefix=parent["prefix_best"]
        entry.update(best_step=prefix["step"],best_cos=prefix["cos"])
        shutil.copyfile(root/prefix["weight"],bestpath)
    else:
        entry.update(best_step=0,best_cos=entry["holdout_step0"])
        _save(net.state_dict(),bestpath)
    entry.update(status="running",best_weight=bestpath.name)
    emit()
    interval = []
    gates = []
    stamp = time.monotonic()
    first = 101 if frozen else 1
    for step in range(first, 501):
        doc.update(current_arm=arm, current_step=step)
        check()
        lr, clr = _schedule(step, not frozen, core, opt)
        opt.zero_grad(set_to_none=True)
        batch = stream.batch(step)
        loss, metrics = _forward(net, head, batch, stream.bank)
        gates.append(_gate_samples(net))
        loss.backward()
        ga = torch.nn.utils.clip_grad_norm_(adapters, 1.)
        gc_norm = (torch.nn.utils.clip_grad_norm_(core, 1.) if clr
                   else ga.new_zeros(()))
        values = torch.cat((metrics[:5], ga[None], gc_norm[None], metrics[5:]))
        if not torch.isfinite(torch.cat((values, gates[-1].flatten()))).all().item():
            raise FloatingPointError(f"nonfinite metrics/gradient/gate {values.tolist()}")
        if any(p.grad is None for p in adapters) or any((p.grad is None) == bool(clr) for p in core):
            raise RuntimeError("unexpected detached parameter or gradient on frozen core")
        interval.append(values)
        if entry["intervals"]:
            mean0 = entry["intervals"][0]["total"]
            if float(values[0]) > max(1., 8.*mean0):
                raise FloatingPointError(f"loss spike {float(values[0])} vs first mean {mean0}")
        compare = step == 101 and arm in ARMS[:2]
        if compare:
            before = _branch_audit(adapters, True, arm, audit)
        opt.step()
        if compare:
            after = _branch_audit(adapters, False, arm, audit)
            if frozen:
                entry["step101_comparison"] = dict(clipped_grad=before, updated=after)
        del loss, metrics, batch
        if step % 25:
            continue
        torch.cuda.synchronize(device)
        trained = time.monotonic() - stamp
        data = torch.stack(interval).cpu()
        row = dict(zip(NAMES, data.mean(0).tolist()))
        row.update(step=step, loss_last=float(data[-1, 0]), lr_adapter=lr, lr_core=clr,
                   adapter_clip_rate=float((data[:, 5] > 1).float().mean()),
                   core_clip_rate=float((data[:, 6] > 1).float().mean()),
                   gate_delta=_quantiles(gates), train_s_per_step=trained/25.,
                   holdout_cos=_held(health, net))
        row["incl_health_s_per_step"] = (time.monotonic() - stamp)/25.
        entry["intervals"].append(row)
        if step == 25:
            row["estimated_remaining_b2_all_arms_s"] = (
                {"H_6x2": 1875, "H_4x3": 975, "G16": 475}[arm]*row["incl_health_s_per_step"])
        row["guard_floor"]=_assert_holdout(entry["holdout_step0"],entry["best_cos"],row["holdout_cos"])
        if row["holdout_cos"]>entry["best_cos"]:
            _save(net.state_dict(),bestpath)
            entry.update(best_step=step,best_cos=row["holdout_cos"])
        row["peak_cos"]=entry["best_cos"]
        if row["total"] > 2.*entry["intervals"][0]["total"]:
            raise FloatingPointError("25-step mean loss > 2x first interval")
        if step == 100 and arm == "H_6x2":
            _save(_fork(net, opt, device), fork_path)
            entry["fork_written"] = fork_path.name
            import shutil
            prefix_path=root/"H_6x2_step100_prefix_best.pt"
            shutil.copyfile(bestpath,prefix_path)
            entry["prefix_best"]=dict(step=entry["best_step"],cos=entry["best_cos"],weight=prefix_path.name)
        emit()
        print(arm, json.dumps(row, allow_nan=False), flush=True)
        interval.clear()
        gates.clear()
        stamp = time.monotonic()
    _save(net.state_dict(), root / (arm + ".pt"))
    from folddata import sha
    entry.update(status="complete",duration_s=time.monotonic()-start,updates_executed=501-first,
                 endpoint=arm+".pt",endpoint_step=500,endpoint_sha256=sha(root/(arm+".pt")),
                 best_sha256=sha(bestpath),benchmark_weight="step500")
    emit()


def train(root, factory, head, health, check, remaining):
    """Run complete arms in priority order. remaining() measures campaign time."""
    from viewcache import ViewStream
    root = Path(root)
    path = root / "stage_b_train_telemetry.json"
    start = time.monotonic()
    done = []
    doc = dict(status="running", phase="R2", arms={}, completed=done, alpha_focal=.05,
               tau=.07, kl_scale=.5, local_scale=.1, h14_am=0., batch_size=4,
               optimizer="AdamW(.9,.98,eps=1e-8), wd=0 all groups, separate clip=1", adapter_peak=2.5e-5, core_peak=3.75e-6,
               holdout_rule="stop below max(min(initial-.010,.985),min(best-.015,.985)), or nonfinite",
               loss_guard="per-step > max(1,8*first25) or 25-step mean > 2*first25",
               interval_steps=25, target_b2_s=4080, b3_reserve_s=B3_RESERVE,
               mode="eval with gradients, eager BF16 autocast")

    def emit():
        doc["elapsed_s"] = time.monotonic() - start
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)

    try:
        check()
        stream = ViewStream(root)
        if (stream.bank.shape != (682, 768) or stream.bank.dtype != torch.float32
                or not stream.bank.is_cuda or not torch.isfinite(stream.bank).all()
                or (stream.bank.norm(dim=-1)-1.).abs().max().item() > 1e-4):
            raise ValueError("invalid FP32 teacher bank")
        stream.bank = F.normalize(stream.bank.detach(), dim=-1)
        if isinstance(head, torch.nn.Module):
            head.eval().requires_grad_(False)
        audit = {}
        for arm in ARMS:
            check()
            doc.update(current_arm=arm, current_step=0)
            left = float(remaining())
            if done:
                # Predict a *complete* arm including holdout and checkpoint overhead.
                costs = [doc["arms"][a]["duration_s"]/doc["arms"][a]["updates_executed"]
                         for a in done]
                need = max(costs)*(400 if arm == "F_6x2" else 500)*1.05
                doc.setdefault("budget_check", {})[arm] = dict(
                    remaining_s=left, projected_arm_s=need, reserve_s=B3_RESERVE)
                if need + B3_RESERVE > left:
                    doc["deferred"] = list(ARMS[len(done):])
                    break
            with torch.enable_grad():
                _run_arm(arm, root, factory, head, health, check, stream, doc, emit, audit)
            done.append(arm)
            gc.collect()
            torch.cuda.empty_cache()
        doc.update(status="complete" if len(done) >= 3 else "budget_limited")
        emit()
        return done
    except BaseException as exc:
        doc.update(status="stopped", error=f"{type(exc).__name__}: {exc}")
        entry = doc["arms"].get(doc.get("current_arm"))
        if entry is not None and entry["status"] != "complete":
            entry["status"] = "stopped"
        emit()
        raise


def cpu_test():
    """Numerical objective, scheduler, optimizer fork and holdout checks, CPU only."""
    import copy
    x = torch.tensor([[1., 0.]])
    y = torch.tensor([[0., 1.]])
    # u=(0,2) has to be capped. Deliberately mask the key most similar to t.
    z = y.clone().requires_grad_()
    zl = x.clone().requires_grad_()
    t = x.clone().requires_grad_()
    keys = torch.cat((x, y, -y), dim=0)
    valid = torch.tensor([[False, True, True]])
    loss, numbers = _objective(z, zl, t, y, -y, keys, valid)
    lp = torch.zeros(2, dtype=torch.float64).log_softmax(0)
    lq = torch.tensor([1./.07, -1./.07], dtype=torch.float64).log_softmax(0)
    kl = float((lp.exp()*(lp-lq)).sum())
    fd = 1.-.05/math.sqrt(1.+.05**2)
    expected = torch.tensor([fd+.5*kl+.10, fd, kl, 1., 0., 2., math.degrees(math.atan(.05))])
    torch.testing.assert_close(numbers, expected, atol=2e-6, rtol=1e-6)
    loss.backward()
    assert t.grad is None and all(torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in (z, zl))
    torch.testing.assert_close(numbers, _objective(z, zl, t, y, -y, keys[1:], valid[:, 1:])[1])

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.adapter = torch.nn.Parameter(torch.tensor([[.2, -.7], [.4, .9]]))
            self.base = torch.nn.Parameter(torch.eye(2))
            self.bias = torch.nn.Parameter(torch.zeros(2))

        def groups(self):
            return [self.adapter, self.bias], [self.base]

        def forward(self, inp):
            return inp @ (self.base + self.adapter) + self.bias

    def update(net, groups, step, thaw):
        ad, c, opt = groups
        alr, clr = _schedule(step, thaw, c, opt)
        opt.zero_grad(set_to_none=True)
        inp = torch.rand(4, 2) + random.random() + float(np.random.random())
        net(inp).square().mean().backward()
        torch.nn.utils.clip_grad_norm_(ad, 1.)
        if clr:
            torch.nn.utils.clip_grad_norm_(c, 1.)
        opt.step()
        return (torch.cat([p.grad.flatten() for p in ad]),
                torch.cat([p.detach().flatten() for p in ad]), alr, clr)

    previous = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        random.seed(17)
        np.random.seed(17)
        torch.default_generator.manual_seed(17)
        h, f = Toy(), Toy()
        hg, fg = _optimizer(h), _optimizer(f)
        assert [g["weight_decay"] for g in hg[-1].param_groups] == [0., 0., 0.]
        for i in range(1, 101):
            _, _, alr, clr = update(h, hg, i, True)
            assert clr == 0. and h.base.grad is None and h.base not in hg[-1].state
            if i == 40:
                assert math.isclose(alr, 2.5e-5)
        device = torch.device("cpu")
        fork = copy.deepcopy(_fork(h, hg[-1], device))
        grad, params, alr, clr = update(h, hg, 101, True)
        assert math.isclose(clr/alr, .15/40.)
        _restore(fork, f, fg[-1], device)
        grad_f, params_f, _, clr_f = update(f, fg, 101, False)
        assert torch.equal(grad, grad_f) and torch.equal(params, params_f)
        assert clr_f == 0. and f.base not in fg[-1].state and f.base.grad is None
        assert h.base in hg[-1].state and not torch.equal(h.base, f.base)
        a, c = _schedule(140, True, hg[1], hg[-1])
        assert math.isclose(c/a, .15)
        a, c = _schedule(500, True, hg[1], hg[-1])
        assert math.isclose(a, 2.5e-6) and math.isclose(c, 3.75e-7)
    finally:
        random.setstate(previous[0])
        np.random.set_state(previous[1])
        torch.set_rng_state(previous[2])
    assert _assert_holdout(1.,1.,.998)==.985
    assert _assert_holdout(1.,1.,.985)==.985
    assert math.isclose(_assert_holdout(.95,.992,.977),.977)
    assert math.isclose(_assert_holdout(.95,.95,.940),.940)
    for initial,best,v in [(1.,1.,.984),(.95,.95,.9399),(.95,.992,.976),(.973695,.981476,.965913),(.8,.8,float("nan"))]:
        try:
            _assert_holdout(initial,best,v)
        except FloatingPointError:
            continue
        raise AssertionError("holdout guard inactive")
    return dict(passed=True,wd_zero=True,adapter_peak=2.5e-5,core_peak=3.75e-6,masked_kl=float(numbers[2]), alpha_focal=.05,
                tangent_angle_deg=float(numbers[-1]), step101_bitwise_adapter_grad_and_update=True,
                step100_no_core_state=True, independent_core_clip=True, holdout_guard=True)
