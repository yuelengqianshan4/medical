"""Four CPU admission tests for the actual gate, organ loss, thresholds and compiler."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from iter2_runtime import CACHE, CACHE_DIRS, CODE, ROOT, atomic_json, bootstrap, file_sha, utc


def gate_test():
    import torch
    from models_iter2 import PreCodaGateV2
    torch.manual_seed(17)
    gate = PreCodaGateV2()
    backbone = torch.nn.Linear(4, 864)
    logits = gate(backbone(torch.randn(2, 151, 4)))
    assert logits.shape == (2, 3) and isinstance(gate.norm, torch.nn.LayerNorm)
    logits.square().mean().backward()
    assert all(p.grad is None for p in backbone.parameters())
    assert all(p.grad is not None and p.grad.isfinite().all() for p in gate.parameters())
    # A reproducible single-token detector isolates the actual max and top-8 pool responses.
    with torch.no_grad():
        for linear in (gate.detector[0], gate.detector[2]):
            linear.weight.zero_()
            linear.bias.zero_()
            linear.weight[0, 0] = 1
        x = torch.zeros(1, 192, 864)
        baseline = gate.pooled_features(x).clone()
        x[0, 191, 0] = 10
        delta = gate.pooled_features(x) - baseline
        peaks = delta[0, ::16].tolist()
        assert peaks[0] > peaks[1] > peaks[2] > peaks[3] > peaks[4] > 0
        torch.testing.assert_close(torch.tensor(peaks[1:]), peaks[0] / torch.tensor([8., 32., 128., 192.]))
    return {"shape": list(logits.shape), "parameters": sum(p.numel() for p in gate.parameters()),
            "layernorm_width": list(gate.norm.normalized_shape), "one_spike_pool_deltas": peaks,
            "backbone_parameters_with_grad": sum(p.grad is not None for p in backbone.parameters())}


def organ_autograd_test(reference_loss):
    import copy
    import math
    from unittest.mock import patch
    import torch
    import organ_train as training
    from organ_loss import positive_dice_stats, positive_weight, region_targets

    class TinyOrgan(torch.nn.Module):
        def __init__(self, arm):
            super().__init__()
            self.encoder = torch.nn.Conv1d(1, 2, 1)
            self.up_projection = torch.nn.Conv1d(2, 3, 1)
            if arm == "E2":
                self.gate = torch.nn.Linear(2, 3).requires_grad_(False)

        def forward(self, x):
            return self.up_projection(self.encoder(x))

        def _encoded(self, x):
            return (self.encoder(x).transpose(1, 2),), (x.shape[-1],)

        def cycle_states(self, x):
            (tokens,), grid = self._encoded(x)
            return (tokens, 2*tokens, 3*tokens), None, grid

        def exit_tokens(self, x, rope):
            return x

        def decode(self, x, grid):
            return self.up_projection(x.transpose(1, 2))

    # Exercise reset_decoder and its receipt in a separate directory on the experiment data mount.
    with tempfile.TemporaryDirectory(dir=CACHE/"tmp", prefix="organ-init-test-") as tmp:
        root = Path(tmp)
        (root/"locks").mkdir()
        head = torch.nn.Module()
        head.decode = torch.nn.Sequential(torch.nn.ConvTranspose3d(2, 3, 2))
        with patch.object(training, "OUT", root):
            digest = training.reset_decoder(head)
            assert training.reset_decoder(head) == digest
        receipt = json.loads((root/"organ_decoder_init_neg1p5_bias.json").read_text())
        assert receipt["decoder_init_sha256"] == digest and receipt["final_bias"] == -1.5
        assert torch.equal(head.decode[-1].bias, torch.full((3,), -1.5))

    schedule = {}
    for step, fraction in ((1, 0), (40, 0), (100, 0), (101, 1/40), (139, 39/40), (140, 1), (1000, 1)):
        curve = step/40 if step <= 40 else ((1001-step)/961)**.9
        head_lr, enc_lr = training.organ_lrs(step)
        assert math.isclose(head_lr, 1.25e-3*curve, rel_tol=1e-12)
        assert math.isclose(enc_lr, 2.5e-4*curve*fraction, rel_tol=1e-12)
        if fraction == 1:
            assert math.isclose(head_lr / enc_lr, 5., rel_tol=1e-12)
        schedule[step] = [head_lr, enc_lr]
    x = torch.linspace(-1, 1, 30).reshape(2, 1, 15)
    labels = torch.arange(30).reshape_as(x) % 3
    results = {}
    for arm, channels in (("S0", 1), ("S2a", 2), ("E2", 2)):
        model = TinyOrgan(arm)
        head, enc = training.organ_param_groups(model)
        assert set(map(id, head)) == set(map(id, model.up_projection.parameters()))
        assert set(map(id, enc)) == set(map(id, model.encoder.parameters()))
        optimizer = torch.optim.AdamW([{"params": head}, {"params": enc}], betas=(.9, .98), weight_decay=.05)
        initial = [p.detach().clone() for p in enc]
        truth = region_targets(labels, channels)
        for step in range(1, 101):
            optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"] = training.organ_lrs(step)
            optimizer.zero_grad(set_to_none=True)
            outputs = training.organ_head_forward(model, arm, channels, x)
            if step in (1, 100):
                for actual, full in zip(outputs, training.organ_forward(model, arm, channels)(x)):
                    torch.testing.assert_close(actual, full)
            loss = training.organ_objective(outputs, truth, positive_weight(step))[0]
            loss.backward()
            assert all(p.grad is None for p in enc) and all(p.grad is not None for p in head)
            optimizer.step()
        assert all(p not in optimizer.state and torch.equal(p, v) for p, v in zip(enc, initial))
        assert all(int(optimizer.state[p]["step"]) == 100 for p in head)

        reference = copy.deepcopy(model)
        forward = torch.compile(training.organ_forward(model, arm, channels), backend="aot_eager", dynamic=False)
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"] = training.organ_lrs(101)
        predictions = forward(x)
        w = positive_weight(101)
        total, main, mid, shallow = training.organ_objective(predictions, truth, pos_weight=w)
        assert all(not p.requires_grad for p in positive_dice_stats(predictions[0].detach(), truth))
        assert torch.is_grad_enabled() and total.grad_fn is not None and all(p.requires_grad for p in predictions)
        features = reference.encoder(x)
        scales = (3, 2, 1) if arm == "E2" else (1,)
        losses = [reference_loss(reference.up_projection(features*scale)[:, :channels], truth, w) for scale in scales]
        expected = (losses[0]+.25*losses[1]+.20*losses[2])/1.45 if arm == "E2" else losses[0]
        torch.testing.assert_close(total, expected)
        torch.testing.assert_close(main, losses[0].detach())
        if arm == "E2":
            torch.testing.assert_close(mid, losses[1].detach())
            torch.testing.assert_close(shallow, losses[2].detach())
        total.backward()
        expected.backward()
        for actual, ref in zip(model.parameters(), reference.parameters()):
            if not actual.requires_grad:
                assert actual.grad is None and actual not in optimizer.state
                continue
            assert actual.grad is not None and actual.grad.isfinite().all()
            torch.testing.assert_close(actual.grad, ref.grad)
        bias_before = model.up_projection.bias.detach().clone()
        optimizer.step()
        assert all(int(optimizer.state[p]["step"]) == 1 for p in enc)
        assert any(not torch.equal(p, v) for p, v in zip(enc, initial))
        delta = float((model.up_projection.bias[:channels].detach() - bias_before[:channels]).abs().max())
        assert delta > 0
        results[arm] = dict(exits=len(predictions), channels=channels, lp_encoder_states=0, step=101,
                            pos_weight=w, decoder_bias_delta_absmax=delta,
                            ft_encoder_states=len(enc), head_updates=101, main=float(main), loss=float(total.detach()))
    return results, {"lr_by_step": schedule, "decoder_bias": -1.5, "decoder_init_fixture_sha256": digest}


def sparse_test():
    import math
    import torch
    from torch.nn import functional as F
    from organ_loss import check_step200, positive_dice_stats, positive_weight, segmentation_loss, window_losses

    # Independent mask-indexed reference covers empty, all-positive and mixed regions.
    def reference(z, y, weight):
        terms = []
        for c in range(y.shape[1]):
            values, pos = z[:, c], y[:, c].bool()
            positive_samples = [j for j in range(len(pos)) if pos[j].any()]
            sample_errors = []
            for j in positive_samples:
                probability = values[j].sigmoid()
                sample_errors.append(1 - (2 * probability[pos[j]].sum() + 1e-5) /
                                     (probability.sum() + pos[j].sum() + 1e-5))
            error = torch.stack(sample_errors).mean() if sample_errors else values.new_zeros(())
            bce = (weight * F.softplus(-values[pos]).sum() + F.softplus(values[~pos]).sum()) / values.numel()
            terms.append(error + .5 * bce)
        return torch.stack(terms).mean()

    weights = {1: 20., 2: 1 + 9.5*(1+math.cos(math.pi/100)), 50: 1 + 9.5*(1+math.sqrt(.5)),
               100: 10.5, 150: 1 + 9.5*(1-math.sqrt(.5)), 199: 1 + 9.5*(1-math.cos(math.pi/200)),
               200: 1., 201: 1., 1000: 1.}
    y = torch.tensor([[[0, 0, 0], [1, 1, 1], [0, 0, 0]],
                      [[0, 0, 0], [1, 1, 1], [1, 0, 1]]])
    z = torch.linspace(-2, 1, y.numel()).reshape(y.shape).requires_grad_()
    for step, expected_weight in weights.items():
        w = positive_weight(step)
        assert math.isclose(w, expected_weight, rel_tol=1e-12)
        if step == 1 or step >= 200:
            assert w == expected_weight
        batch_loss, expected = segmentation_loss(z, y, pos_weight=w), reference(z, y, expected_weight)
        torch.testing.assert_close(batch_loss, expected)
        grad = torch.autograd.grad(batch_loss, z)[0]
        torch.testing.assert_close(grad, torch.autograd.grad(expected, z)[0])
        assert (grad[:, 0] > 0).all()
    expected_windows = torch.stack([reference(z[i:i+1], y[i:i+1], 1.) for i in range(y.shape[0])])
    windows = window_losses(z, y)
    torch.testing.assert_close(windows, expected_windows)
    torch.testing.assert_close(torch.autograd.grad(windows.sum(), z)[0], torch.autograd.grad(expected_windows.sum(), z)[0])
    torch.testing.assert_close(segmentation_loss(z, y), reference(z, y, 1.))
    # Extra blank crops change voxel-mean BCE but contribute nothing to positive-sample Dice.
    one_z, one_y = z[:1, 1:2], y[:1, 1:2].float()
    mixed_z = torch.cat((one_z, torch.full_like(one_z, 2.).expand(3, -1, -1)))
    mixed_y = torch.cat((one_y, torch.zeros_like(one_y).expand(3, -1, -1)))
    one_bce = F.binary_cross_entropy_with_logits(one_z, one_y)
    mixed_bce = F.binary_cross_entropy_with_logits(mixed_z, mixed_y)
    assert mixed_bce > one_bce
    torch.testing.assert_close(segmentation_loss(one_z, one_y) - .5*one_bce,
                               segmentation_loss(mixed_z, mixed_y) - .5*mixed_bce)

    evidence = {"annealing_weights": weights, "gate_window_pos_weight": 1.0}
    for channels, name in ((1, "lung"), (2, "hepatic")):
        positives = torch.zeros(2, channels, 6250)
        positives[0, :, 0] = 1
        positives[1, :, -1] = 1
        if channels == 2:
            # A positive union with an empty tumor channel on a separate sample below.
            assert (positives[:, 1] <= positives[:, 0]).all()
        positive = torch.nn.Parameter(torch.full((channels,), -1.5))
        background = torch.nn.Parameter(torch.full((channels,), -1.5))
        adam = torch.optim.AdamW([positive, background], lr=.35, weight_decay=0.)
        for step in range(40):
            adam.zero_grad(set_to_none=True)
            z = torch.where(positives.bool(), positive[None, :, None], background[None, :, None])
            loss = segmentation_loss(z, positives, pos_weight=positive_weight(step + 1))
            loss.backward()
            if step == 0:
                assert (positive.grad < 0).all() and (background.grad > 0).all()
                first_grad = [positive.grad.tolist(), background.grad.tolist()]
            adam.step()
        assert abs(positives.mean().item() - .00016) < 1e-9
        assert positive.min() > 2.0 and background.max() < -4.
        y = positives.clone()
        y[1, -1] = 0
        z = torch.zeros_like(y)
        summed, n = positive_dice_stats(z, y)
        try:
            check_step200(float(summed) * 50, int(n) * 50)
        except RuntimeError as exc:
            failure = str(exc)
        else:
            raise AssertionError("Collapsed logits passed the step-200 gate")
        assert check_step200(*positive_dice_stats(y*4-2, y)) == 1.
        evidence[name] = {"positive_fraction": positives.mean().item(), "training_steps": 40,
                          "initial_logit": -1.5, "zero_prediction_dice": float(summed / n),
                          "first_gradient_positive_negative": first_grad,
                          "positive_logit": positive.tolist(), "background_logit": background.tolist(),
                          "collapsed_151_to_200": failure}
    evidence["compiled_forward_eager_loss_and_backward"], evidence["lp_ft_schedule_and_decoder"] = organ_autograd_test(reference)
    return evidence


def bench_probe_test():
    import os
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    from unittest.mock import patch
    import time
    import bench_clean as legacy
    import bench_iter2 as bench

    local_os = SimpleNamespace(environ={"CUDA_VISIBLE_DEVICES": "1"}, getpid=os.getpid)
    own = f"GPU-B, {os.getpid()}, 7000"
    results = {}

    def scenario(label, readings, ignored=(), error=None, sleep_count=0, change_owner=False):
        responses = iter(["", *readings])
        sleeps = []
        def smi(*args):
            if args == ("-i", "1", "--query-gpu=utilization.gpu"):
                return "0"
            if args == ("-i", "1", "--query-gpu=index,uuid,name,memory.used,utilization.gpu"):
                return "1, GPU-B, NVIDIA RTX PRO 6000 Blackwell, 14, 0"
            assert args == ("-i", "1", "--query-compute-apps=gpu_uuid,pid,used_memory")
            return next(responses, "")

        def wait(seconds):
            assert seconds == 1
            sleeps.append(seconds)

        with TemporaryDirectory() as tmp:
            flag = Path(tmp) / "PAUSE_IO"
            flag.write_text("scheduler owner")
            with (patch.object(bench, "os", local_os), patch.object(legacy, "os", local_os),
                  patch.object(bench, "time", SimpleNamespace(time=time.time, sleep=wait)),
                  patch.object(bench, "PAUSE_IO", flag), patch.object(legacy, "PAUSE", flag),
                  patch.object(legacy, "smi", smi), patch.object(legacy.ExclusiveGPU, "_poll", lambda self: None)):
                try:
                    with bench.bench_exclusive(legacy) as guard:
                        if change_owner:
                            flag.write_text("another owner")
                            guard.check()
                        guard.sample()
                    evidence = guard.evidence()
                    assert error is None and evidence["transient_probe_pids_ignored"] == list(ignored)
                    assert evidence["other_compute_pids_observed"] == list(ignored)
                except RuntimeError as exc:
                    assert error and error in str(exc), (label, str(exc))
        assert len(sleeps) == sleep_count, (label, sleeps)
        results[label] = {"rechecks": len(sleeps), "result": "rejected" if error else "accepted"}

    scenario("own_and_other_device", [own+"\nGPU-A, 42, 50000"])
    scenario("transient_255", ["gpu-b, 42, 255", own], (42,), sleep_count=1)
    scenario("rotating_transients", ["GPU-B, 42, 1","GPU-B, 43, 100",own], (42,43), sleep_count=2)
    scenario("threshold_256", ["GPU-B, 42, 256"], error="exclusivity lost")
    scenario("persistent_1", ["GPU-B, 42, 1","GPU-B, 42, 1"], error="exclusivity lost", sleep_count=1)
    scenario("new_heavy_during_recheck", ["GPU-B, 42, 1","GPU-B, 43, 512"], error="exclusivity lost", sleep_count=1)
    scenario("unavailable_memory", ["GPU-B, 42, [N/A]"], error="Unknown GPU")
    scenario("pause_owner_lost", [], error="PAUSE_IO barrier", change_owner=True)
    return results


def core_calibration_test():
    import numpy as np
    from bench_clean import Policy
    from bench_iter2 import core_policies
    from gate_fit_iter2 import calibration_window_targets
    from models_iter2 import select_thresholds

    window = np.zeros((160, 160, 160), dtype=np.int8)
    assert calibration_window_targets(window) == (False, False, False, False)
    for point, label, expected in (
            ((32, 32, 32), 1, (True, False, True, False)),
            ((127, 127, 127), 1, (True, False, True, False)),
            ((128, 64, 64), 1, (True, False, False, False)),
            ((24, 64, 64), 2, (True, True, False, True)),
            ((135, 64, 64), 3, (True, True, False, True)),
            ((136, 64, 64), 2, (True, True, False, False))):
        window[point] = label
        assert calibration_window_targets(window) == expected
        window[point] = 0
    window[:8, :8, :8] = 1
    assert calibration_window_targets(window)[2:] == (True, False)
    window[0, 0, 0] = 0
    assert calibration_window_targets(window)[2:] == (False, False)
    window.fill(0)
    window[:4, :4, :4] = 3
    assert calibration_window_targets(window)[2:] == (False, True)
    window[0, 0, 0] = 0
    assert calibration_window_targets(window)[2:] == (False, False)

    scores = np.full(900, .8)
    fg = np.arange(900) < 400
    mass = ~fg
    scores[:5] = [.01, .02, .03, .04, .31]
    scores[400:405] = [.01, .02, .03, .04, .19]
    tau = select_thresholds(scores, fg, mass, core=True)
    assert tau == .19 and np.count_nonzero(scores[fg] < tau) == 4
    assert np.count_nonzero(scores[mass] < tau) == 4
    scores[404] = .45
    assert select_thresholds(scores, fg, mass, core=True) == .31
    try:
        select_thresholds(scores, fg, mass)
    except ValueError:
        pass
    else:
        raise AssertionError("Whole-window calibration must retain the nested-label check")
    policies = core_policies(Policy, lambda **kw: kw, {"tau_bg_core": tau, "tau_deep_core": .43})
    assert [p.name for p in policies] == ["three_tier_core_L8", "three_tier_core_L12"]
    assert [p.run() for p in policies] == [
        {"tau_bg": tau, "tau_deep": .43, "shallow_depth": 8},
        {"tau_bg": tau, "tau_deep": .43, "shallow_depth": 12}]
    return {"core_tau_fixture": tau, "foreground_recall": 396/400, "masses_recall": 496/500,
            "core_policy_names": [p.name for p in policies], "inclusive_voxel_cutoffs": [512, 64]}


def queue_order_test():
    from run_iter2_queue import CLASSIFY, JOBS, admissible, ready
    training_cases = [(4736, True), (25000, True), (25001, False), (58412, False)]
    for memory, expected in training_cases:
        row = {"used_mib": memory, "util": 71, "compute_pids": [38471]}
        assert admissible(row, "lung_S2a") == expected, row
    bench_cases = [(1999, 0, [], True), (2000, 0, [], False),
                   (1999, 0, [38471], False), (1999, 1, [], False)]
    for memory, util, pids, expected in bench_cases:
        row = {"used_mib": memory, "util": util, "compute_pids": pids}
        assert admissible(row, "e2_v2_bench") == expected, row
    states = {name: {"status": "complete"} for name in JOBS}
    lung = [f"lung_{arm}" for arm in ("S2a", "E2", "S0")]
    hepatic = [f"hepatic_{arm}" for arm in ("S2a", "E2", "S0")]
    traversal = [job.key for job in JOBS.values() if job.args[0] == "organ_train.py"]
    assert traversal == [*lung, *hepatic], traversal
    long_runs = ["wave3_e2_v2_75ep", "wave3_s2a_150ep"]
    for name in ["e2_v2_bench", *lung, *hepatic, *long_runs]:
        states[name]["status"] = "pending"
    assert ready(JOBS["e2_v2_bench"], 1, states) and not ready(JOBS["e2_v2_bench"], 0, states)
    for group, prerequisite in ((lung, ["e2_v2_bench"]), (hepatic, lung), (long_runs, hepatic)):
        assert all(not ready(JOBS[name], dev, states) for dev in (0, 1) for name in group)
        for name in prerequisite:
            states[name]["status"] = "complete"
        assert all(ready(JOBS[name], dev, states) for dev in (0, 1) for name in group)
    states[CLASSIFY]["status"] = "pending"
    states["wave3_e2_v2_75ep"]["status"] = "running"
    states["wave3_e2_mid_eval"]["status"] = "pending"
    classify = JOBS[CLASSIFY]
    assert not classify.needs and classify.devices == (1, 0) and classify.cap == 1200
    order = list(JOBS)
    i = order.index("wave3_e2_mid_eval")
    assert order[i:i+3] == ["wave3_e2_mid_eval", CLASSIFY, "wave3_e2_v2_150ep"]
    assert ready(classify, 0, states) and not ready(classify, 1, states)
    busy = {"used_mib": 4736, "util": 80, "compute_pids": [12]}
    assert not admissible(busy, CLASSIFY, 0) and admissible(busy, CLASSIFY, 1)
    states["wave3_e2_v2_75ep"]["status"] = "complete"
    assert ready(JOBS["wave3_e2_mid_eval"], 1, states)
    states["wave3_e2_mid_eval"]["status"] = "complete"
    assert ready(classify, 1, states)
    return {"benchmark_gpu": 1, "priority": ["benchmark", "lung", "hepatic", "long_training"],
            "classification_order": order[i:i+3], "classification_cpu": classification_test(),
            "organ_traversal": traversal, "training_admission_cases": training_cases,
            "benchmark_admission_cases": bench_cases}


def classification_test():
    import numpy as np
    import torch
    import classify_iter2 as c
    bank = c.load_nodules()
    x = c.prepare(torch.stack([torch.zeros((28,28,28), dtype=torch.uint8),
                               torch.full((28,28,28), 255, dtype=torch.uint8)]), "cpu")
    assert x.shape == (2,1,64,64,64) and x[0].max() == -1 and x[1].min() == 1
    ids, poses, maps, digest = c._b2_plan(1158)
    assert ids.shape == poses.shape == (300,32) and maps.shape == (32,28**3)
    assert digest == c._b2_plan(1158)[3]
    assert c._b2_lrs(60) == (.001,0.) and c._b2_lrs(61)[1] == .0001/30
    assert c._b2_lrs(90)[1] == .0001 and c._b2_lrs(300) == (0.,.0001)
    class Encoder:
        def __init__(self):
            self.batches = []
        def prefix(self, x):
            return x
        def advance(self, state, phase):
            self.batches.append(len(state))
            return 3 * state
        def exit(self, state, phase):
            return state
    encoder = Encoder()
    logits, depths = c._b2_compact(encoder, torch.nn.Identity(), torch.tensor([3.,1.,.2,-.1]).view(4,1,1), .9)
    torch.testing.assert_close(logits, torch.tensor([3.,3.,1.8,-.9]))
    assert depths.tolist() == [8,12,16,16] and encoder.batches == [3,2]
    y = np.array([0,1,0,1])
    features = {s:np.array([[-1.],[2.],[-2.],[1.]]) for s in bank}
    probes = c.probe_scores(features, {s:y for s in bank})
    assert probes["test_auroc"] == probes["test_balanced_acc"] == 1.
    return {"split_counts":{s:len(xx) for s,(xx,_) in bank.items()}, "batch_stream_sha256":digest,
            "compact_depths":depths.tolist(), "probe_fixture_auroc":probes["test_auroc"]}


def threshold_test():
    import torch
    from models_iter2 import route_scores, select_thresholds
    # Exactly two permissible FG misses (400*.005) and one mass miss (500*.002
    # is instead exercised with the independent mass-limited cohort below).
    scores = torch.tensor([.04, .37, .38, *([.48] * 397), *([.02] * 60)])
    fg = torch.arange(len(scores)) < 400
    mass = (torch.arange(len(scores)) >= 3) & fg
    tau = select_thresholds(scores, fg, mass)
    assert abs(tau - .38) < 1.e-6 and (scores[fg] >= tau).sum() == 398
    scores2 = torch.tensor([.01, .29, .34, *([.49] * 997)])
    mass2 = torch.arange(1000) < 500
    tau2 = select_thresholds(scores2, torch.ones(1000, dtype=torch.bool), mass2)
    assert abs(tau2 - .29) < 1.e-6 and (scores2[mass2] >= tau2).sum() == 499
    tie = select_thresholds(torch.full((500,), .85), torch.ones(500).bool(), torch.ones(500).bool())
    probs = torch.tensor([[.1, .9, .3], [.7, .2, .4]])
    kept, deep = route_scores(torch.logit(probs))
    torch.testing.assert_close(kept, torch.tensor([.9, .7]))
    torch.testing.assert_close(deep, torch.tensor([.6, .3]))
    assert tie == .5
    return {"core_calibration": core_calibration_test(), "exclusive_probe_debounce": bench_probe_test(), "queue_order": queue_order_test(),
            "tau_fg_limited": tau, "fg_recall": 398/400, "tau_mass_limited": tau2,
            "mass_recall": 499/500, "ceiling": tie, "p_non_bg": kept.tolist(), "p_deep": deep.tolist()}


def compile_probe():
    import torch
    import torch._inductor.config as config
    if config.triton.mix_order_reduction is not False or torch.cuda.is_available():
        raise RuntimeError("Unexpected Inductor/CUDA configuration")
    x = torch.linspace(-1, 1, 96, requires_grad=True).reshape(12, 8)
    def loss(values):
        return (values.sin() * values.square()).sum(dim=1).mean()
    y = torch.compile(loss, fullgraph=True, dynamic=False)(x)
    grad, = torch.autograd.grad(y, x)
    ref = loss(x)
    torch.testing.assert_close(y, ref)
    torch.testing.assert_close(grad, torch.autograd.grad(ref, x)[0])


def disk_test():
    import torch
    from torch._inductor import config
    if config.triton.mix_order_reduction is not False or os.environ["TORCHINDUCTOR_MIX_ORDER_REDUCTION"] != "0":
        raise AssertionError("The compiler or its child worker may enable mixed-order reductions")
    roots = {k: str(Path(os.environ[k]).resolve()) for k in CACHE_DIRS}
    for p in map(Path, roots.values()):
        assert p.is_relative_to(CACHE) and p.stat().st_dev != Path("/").stat().st_dev
    sites = {}
    for p in sorted(CODE.glob("*.py")):
        tree = ast.parse(p.read_text())
        lines = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute) and n.func.attr == "compile"
                 and isinstance(n.func.value, ast.Name) and n.func.value.id == "torch"]
        if lines:
            sites[p.name] = sorted(lines)
    from run_iter2_queue import JOBS
    entries = sorted({job.args[0] for job in JOBS.values()})
    for name in entries:
        entry = (CODE/name).read_text()
        only_cpu = all(job.devices == ("cpu",) for job in JOBS.values() if job.args[0] == name)
        if "bootstrap(" not in entry and not (only_cpu and "setup_paths(" in entry):
            raise AssertionError(f"Unbootstrapped job entry point: {name}")

    # Trace a real Inductor compile AND backward in a separate GPU-hidden process.
    # -ff avoids ambiguous unfinished interleavings; -yy reports the opened file's
    # resolved name, even for openat(dirfd, relative_name).
    with tempfile.TemporaryDirectory(dir=CACHE/"tmp", prefix="compile-audit-") as folder:
        traces = Path(folder)/"calls"
        command = ["strace", "--seccomp-bpf", "-ff", "-qq", "-yy", "-s", "4096", "-e",
                   "trace=open,openat,creat,mkdir,mkdirat,rename,renameat,renameat2,unlink,unlinkat,link,linkat,symlink,symlinkat",
                   "-e", "status=successful", "-o", str(traces), sys.executable, "-B",
                   str(CODE/"unit_tests_iter2.py"), "--compile-probe"]
        subprocess.run(command, check=True, timeout=100, cwd=ROOT)
        opened, mutated, samples = 0, 0, set()
        for trace in Path(folder).glob("calls.*"):
            for line in trace.read_text(errors="replace").splitlines():
                if line.startswith(("open(", "openat(", "creat(")):
                    if not re.search(r'O_WRONLY|O_RDWR|O_CREAT|O_TRUNC|^creat', line):
                        continue
                    result = re.search(r'= \d+<(/[^>]*)>', line)
                    if not result:
                        raise AssertionError(f"Unresolved writable file descriptor: {line}")
                    path = Path(result.group(1).split("<")[0])
                    opened += 1
                    if path.is_relative_to(CACHE/"inductor"):
                        samples.add(path.suffix)
                    paths = [path]
                elif line.startswith(("mkdir", "rename", "unlink", "link", "symlink")):
                    # The source operand of a symlink is not modified.
                    args = re.findall(r'"([^"]+)"', line)
                    if line.startswith("symlink"):
                        args = args[-1:]
                    paths = [Path(a) if Path(a).is_absolute() else ROOT / a for a in args]
                    mutated += 1
                else:
                    continue
                for path in paths:
                    if not (path.is_relative_to(ROOT) or path.is_relative_to("/dev") or path.is_relative_to("/proc")):
                        raise AssertionError(f"Write escaped the experiment data mount: {line}")
        assert opened > 0 and list((CACHE/"inductor").rglob("*.so")), "Inductor CPU executable missing"
    return {"inductor_setting": config.triton.mix_order_reduction, "env_for_compiler_children": "0",
            "compile_sites_in_new_code": sites, "queue_entrypoints": entries, "cpu_compile_and_backward": "passed",
            "traced_writable_opens": opened, "traced_directory_mutations": mutated, "writable_paths_on_root_filesystem": 0,
            "compiler_cache_suffixes_opened": sorted(samples), "data_st_dev": ROOT.stat().st_dev,
            "rootfs_st_dev": Path("/").stat().st_dev, "cache_paths": roots}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile-probe", action="store_true")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Run the CPU admission suite with CUDA_VISIBLE_DEVICES=''")
    start = time.monotonic()
    bootstrap()
    import torch
    torch.set_num_threads(2)
    if torch.cuda.is_available() or torch.cuda.device_count() != 0:
        raise AssertionError("CUDA visible in CPU admission suite")
    if args.compile_probe:
        compile_probe()
        return
    report = {"status": "running", "started_utc": utc(), "torch": str(torch.__version__),
              "visible_gpus": 0, "tests": {}}
    path = ROOT / "unit_tests_iter2.json"
    # The traced compiler probe has its own process and inputs.
    with ThreadPoolExecutor(max_workers=1) as pool:
        compiler = pool.submit(disk_test)
        for name, check in (("gate_forward_backward_and_spike", gate_test), ("sparse_regions_and_step200", sparse_test),
                            ("calibration_recall_bounds", threshold_test), ("compiler_and_filesystem", compiler.result)):
            try:
                measured = check()
            except BaseException as err:
                report["tests"][name] = {"passed": False, "error": repr(err)}
                report.update(status="failed", wall_seconds=time.monotonic() - start)
                atomic_json(path, report)
                raise
            report["tests"][name] = {"passed": True, **measured}
            print(f"PASS {name}", flush=True)
    report.update(status="passed", finished_utc=utc(), wall_seconds=time.monotonic() - start,
                  code_sha256={p.name: file_sha(p) for p in sorted(CODE.glob("*.py"))})
    if report["wall_seconds"] >= 120:
        raise TimeoutError(f"CPU admission took {report['wall_seconds']:.1f}s")
    atomic_json(path, report)


if __name__ == "__main__":
    main()
