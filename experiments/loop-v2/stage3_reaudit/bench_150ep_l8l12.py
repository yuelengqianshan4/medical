"""One-pass, seven-policy fixed-checkpoint L8/L12 diagnostic on physical GPU 1."""
import argparse
import hashlib
import itertools
import json
import os
import random
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from reaudit_runtime import CODE, GLOBAL_PAUSE, ROOT, atomic_json, bootstrap, file_sha, setup_paths, utc

setup_paths()
import numpy as np
import bench_150ep as frozen
from timing_replay_150ep import PauseWitness
from voronoi_150ep import Grid

S0 = "S0_Fixed_L16"
FIXED = "E2_Fixed_L16"
MID = "E2_Fixed_L12"
FAST = "E2_Fixed_L8"
TWO = "E2_Two_Tier_Voronoi_L12"
PRIMARY = "E2_Three_Tier_Voronoi_L8_L12"
RANDOM = "E2_Equal_Budget_Random_L8_L12"
POLICIES = (S0, FIXED, MID, FAST, TWO, PRIMARY, RANDOM)
REFERENCES = (FIXED, MID, RANDOM, S0)
TIER = "diagnosed_post_saturation_followup_zero_retrain"
OUTPUT = ROOT / "Wave3_150ep_L8L12_Exclusive_Bench.json"
CPU_TEST = ROOT / "bench_150ep_l8l12_cpu.json"
PROGRESS = ROOT / "bench_150ep_l8l12.progress.json"
GPU1 = "GPU-6ef3e516-41be-9607-5a42-2f987784592a"

# Lock the exact pre-validation releases, including both gates and their calibration sets.
LOCKED = {
    CODE / "bench_150ep.py": "8217ad3e6618fc5b2b495aa83691b08dc045d9be4739c7bc09fa957604dc9ff8",
    ROOT / "gate_fit_150ep.json": "5ebbe7c8b1bc8b991e57a5f279bf4a0638f8a28f17186f099904624719dd858e",
    ROOT / "unit_tests_reaudit.json": "be17635b02a00e8be8c8548a809486c74826b6e949decf1800530c2c0e7214a7",
    ROOT / "calibration_order_statistics.json": "0f9ef5183bc129fbe5401cf667dbdffaa8ba14aeaffcec8e097f944688f1a694",
}


def read(path):
    return json.loads(path.read_text())


def calibration():
    if any(file_sha(path) != sha for path, sha in LOCKED.items()):
        raise ValueError("Frozen gate, geometry, inference code or calibration changed")
    unit = read(ROOT / "unit_tests_reaudit.json")
    gate = read(ROOT / "gate_fit_150ep.json")
    order = read(ROOT / "calibration_order_statistics.json")
    if not all(doc["status"] == "complete" for doc in (unit, gate, order)):
        raise ValueError("Incomplete preflight records")
    if gate["splits"] != unit["split"] or order["cases"] != gate["splits"]["gate_calibration"]:
        raise ValueError("Gate training/calibration partitions differ from the CPU release")
    if (order["windows"] != 2868 or gate["calibration"] != order["results"]
            or set(order["cases"]) & set(unit["split"]["validation"])):
        raise ValueError("Calibration cohort or order statistics changed")
    for name, sha in gate["source_files"].items():
        if file_sha(CODE / name) != sha:
            raise ValueError("Gate or geometry source changed")
    for arm in ("E2", "S0"):
        record = gate["fit"][arm]
        if file_sha(record["weights_path"]) != record["weights_sha256"]:
            raise ValueError(f"{arm} gate weights changed")
    return unit, gate


def grid_for(row):
    coords = itertools.product(*row["axes"])
    grid = Grid.build(coords, tuple(row["padded"]), tuple(slice(*bounds) for bounds in row["valid"]))
    if len(grid.coords) != row["windows"] or int(grid.protected.sum()) != row["protected_windows"]:
        raise ValueError("Control geometry differs from the original grid")
    return grid


def decide(name, keep, deep, protected, thresholds):
    kept = (keep >= thresholds["voronoi"]["tau_bg"]) | protected
    if name == TWO:
        return kept.long() * 2
    return kept.long() * (1 + (deep >= thresholds["tau_deep"]).long())


def assemble(paths, state, ids):
    from clean_models import subset_rope
    h, rope, grid = state
    output = None
    for tier, depth in ((1, 8), (2, 12)):
        selected = (ids == tier).nonzero(as_tuple=True)[0]
        if not len(selected):
            continue
        if len(selected) == len(h):
            return paths.finish("E2", state, depth)
        part = h.index_select(0, selected), subset_rope(rope, selected, len(h)), grid
        pred = paths.finish("E2", part, depth)
        if output is None:
            output = pred.new_full((len(h), *pred.shape[1:]), -8.)
        output.index_copy_(0, selected, pred)
    if output is None:
        output = h.new_full((len(h), 3, *(8 * n for n in grid)), -8.)
    return output


class DiagnosticPaths(frozen.Paths):
    def __init__(self, device, gate):
        import torch
        from models_iter2 import PreCodaGateV2
        super().__init__(device, gate)
        self.gap8 = PreCodaGateV2()
        state = torch.load(gate["fit"]["E2"]["weights_path"], map_location="cpu", weights_only=True)
        self.gap8.load_state_dict(state["gap8"], strict=True)
        self.gap8 = self.gap8.to(device).eval().requires_grad_(False)
        self.gap8_cal = gate["calibration"]["E2"]["gap8"]

    def predict(self, name, x, shell, random_ids=None):
        import torch
        from models_iter2 import route_scores
        if name in (S0, FIXED, MID, FAST):
            return super().predict(name, x, shell)
        if name not in (TWO, PRIMARY, frozen.RANDOM):
            raise ValueError(f"Unknown policy {name}")
        state = self.prefix["E2"](x)
        gate = self.gates["E2"] if name == TWO else self.gap8
        threshold = self.cal["E2"] if name == TWO else self.gap8_cal
        keep, deep = route_scores(gate(state[0].to(torch.bfloat16)))
        ids = decide(name, keep, deep, shell, threshold)
        if name == frozen.RANDOM:
            if random_ids is None:
                raise ValueError("Random route lacks its matched per-case allocation")
            torch._assert_async(((random_ids == 0) == (ids == 0)).all(), "Random skip decision changed")
            ids = random_ids
        return assemble(self, state, ids), ids


def counts(name, ids):
    if not np.isin(ids, [0, 1, 2]).all():
        raise ValueError("Unknown route ID")
    if name in (S0, FIXED, MID, FAST):
        if not np.all(ids == (2 if name in (S0, FIXED) else 1)):
            raise ValueError("Unexpected fixed path")
        depth = int(name.rsplit("L", 1)[1])
        return dict(total=len(ids), skip=0, L8=len(ids) if depth == 8 else 0,
                    L12=len(ids) if depth == 12 else 0, L16=len(ids) if depth == 16 else 0)
    if name == TWO and (ids == 1).any():
        raise ValueError("Two-tier path reached L8")
    return dict(total=len(ids), skip=int((ids == 0).sum()), L8=int((ids == 1).sum()),
                L12=int((ids == 2).sum()), L16=0)


def rotation():
    # Shuffle six entries once, with the matched pair adjacent on a seven-position circle.
    names = list(POLICIES[:-1])
    random.Random(frozen.SEED).shuffle(names)
    names.insert(names.index(PRIMARY) + 1, RANDOM)
    return names


def paired(rows):
    from scipy.stats import wilcoxon
    if len(rows) != 98:
        raise ValueError("Expected the complete held-out set")
    draws = np.random.default_rng(frozen.SEED).integers(98, size=(10000, 98))
    result = {}
    for name in POLICIES:
        for ref in REFERENCES:
            if name == ref:
                continue
            stats = {}
            for key in ("mean_fg_dice", "tumor"):
                def value(record):
                    metric = record["metrics"]
                    return metric["mean_fg_dice"] if key == "mean_fg_dice" else metric["regions"]["tumor"]["dice"]
                delta = np.array([100 * (value(row[name]) - value(row[ref])) for row in rows])
                boot = delta[draws].mean(axis=1)
                stats[key] = dict(mean_pp=float(delta.mean()), median_pp=float(np.median(delta)),
                                  ci95_pp=np.quantile(boot, [.025, .975]).tolist(),
                                  wins=int((delta > 0).sum()), ties=int((delta == 0).sum()),
                                  losses=int((delta < 0).sum()),
                                  wilcoxon_p=float(wilcoxon(delta).pvalue) if np.any(delta) else 1.)
            result[name + "_minus_" + ref] = stats
    return result


def summarize(cases):
    from e1_eval import aggregate_background
    from pilot_runner import aggregate_case_metrics
    result = {}
    for name in POLICIES:
        records = {case: entry["policies"][name] for case, entry in cases.items()}
        rows = list(records.values())
        clinical = aggregate_case_metrics({case: row["metrics"] for case, row in records.items()})
        totals = {k: sum(r["timing"][k] for r in rows) for k in rows[0]["timing"]}
        windows = {k: sum(r["window_counts"][k] for r in rows) for k in ("total", "skip", "L8", "L12", "L16")}
        if windows["total"] != 9949 or sum(windows[k] for k in ("skip", "L8", "L12", "L16")) != 9949:
            raise ValueError("Incomplete physical window totals")
        safety = {}
        for space in ("native", "preprocessed"):
            fields = ("gt_tumor_voxels", "gt_tumor_voxels_uncovered", "gt_tumor_gaussian_retained",
                      "gt_tumor_gaussian_full", "valid_voxels", "kept_covered_voxels")
            summary = {k: sum(row["safety"][space][k] for row in rows) for k in fields}
            summary["tumor_gaussian_retention_ratio"] = summary["gt_tumor_gaussian_retained"] / summary["gt_tumor_gaussian_full"]
            summary["kept_voxel_fraction"] = summary["kept_covered_voxels"] / summary["valid_voxels"]
            lesions = {c: r["safety"][space]["worst_tumor_cc"] for c, r in records.items()
                       if r["safety"][space]["worst_tumor_cc"]}
            if lesions:
                case = min(lesions, key=lambda c: (lesions[c]["ratio"], c))
                summary["worst_tumor_cc"] = dict(case_id=case, **lesions[case])
            safety[space] = summary
        safety["overall_valid_gaussian_retention_ratio"] = (
            sum(row["safety"]["physical_kept_gaussian"] for row in rows)
            / sum(row["safety"]["physical_all_gaussian"] for row in rows))
        low = sum(row["metrics"]["regions"]["tumor"]["dice"] < .1 for row in rows)
        zero = int(clinical["zero_overlap_tumor_cases"])
        result[name] = dict(clinical=clinical, background=aggregate_background(records), timing=totals,
                            safety=safety, window_counts=windows, mean_fg_dice=clinical["mean_fg_dice"],
                            tumor_dice=clinical["regions"]["tumor"]["dice"], zero_overlap_tumor_cases=zero,
                            below_10pct_tumor_cases=int(low), passes_safety=bool(zero <= 3 and low <= 4 and all(
                                safety[space]["gt_tumor_voxels_uncovered"] == 0 for space in ("native", "preprocessed"))))
    return result


def score_case(case, data, props, geometry, grid, gauss, predictions, directory):
    import blosc2
    import fast_val as fv
    import torch
    from bench_clean import score
    from reaudit_step2_safety import Safety, array_sha
    directory.mkdir(parents=True, exist_ok=False)
    raw = np.asarray(blosc2.open(str(data / (case + "_seg.b2nd")), mode="r")[:])
    seg, coords, revert = fv.pad_and_steps(torch.from_numpy(np.ascontiguousarray(raw)), torch.device("cpu"))
    if tuple(coords) != grid.coords or tuple(s.indices(size)[:2] for s, size in zip(revert, seg.shape[1:])) != grid.valid:
        raise ValueError("Ground truth grid differs from inference windows")
    audit = Safety(grid, seg[0].numpy(), props, geometry, case, gauss)
    policies, masks = {}, {}
    for name, (host, ids, elapsed) in predictions.items():
        safety, mask = audit.scan(ids)
        key = hashlib.sha256((ids != 0).tobytes()).hexdigest()
        masks[key] = mask
        record = dict(timing=elapsed, safety=safety, route_ids=ids.tolist(), route_sha256=array_sha(ids),
                      window_counts=counts(name, ids), coverage_mask_key=key,
                      native_prediction_sha256=array_sha(host.numpy()), native_prediction_shape=list(host.shape),
                      native_prediction_dtype="uint8", native_prediction_file=name + ".labels.blosc")
        frozen.compressed_native(directory, name, host)
        policies[name] = score(case, host, props, record)
    entry = dict(case=case, policy_order=list(predictions), coordinates=grid.coords, policies=policies)
    atomic_json(directory / "coverage_masks.json", dict(encoding="C-order rectilinear bits", masks=masks))
    atomic_json(directory / "case.json", entry)
    return entry


class WatchPause(PauseWitness):
    """Track the external scheduler's marker while delegating polling to the frozen witness."""
    def __init__(self):
        self.path = GLOBAL_PAUSE
        self.token = self.path.read_text()
        self.identity = self.stat()
        self.polls = 0
        self.errors = []
        self.stop = threading.Event()


def measure(report, guard, hardware):
    import torch
    import fast_val as fv
    import evaluate as historic
    import pilot_runner as pilot
    from gate_fit_iter2 import gate_data
    from torch._dynamo.utils import counters

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Only physical GPU 1 may be visible")
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    if str(torch.cuda.get_device_properties(dev).uuid).lower().removeprefix("gpu-") != hardware.uuid:
        raise ValueError("CUDA ordinal does not map to physical GPU 1")
    torch.manual_seed(frozen.SEED)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = max(128, torch._dynamo.config.recompile_limit)
    unit, gate = calibration()
    data, split = gate_data(fv)
    if split != unit["split"]:
        raise ValueError("Live held-out cohort changed")
    order = fv.workload_order(split["validation"], data)
    if len(order) != 98 or set(order) != set(split["validation"]):
        raise ValueError("Wrong held-out roster")
    base_rotation = rotation()
    thresholds = {name: dict(tau_bg=cal["voronoi"]["tau_bg"], tau_deep=cal["tau_deep"])
                  for name, cal in gate["calibration"]["E2"].items()}
    protocol = dict(policies=list(POLICIES), rotation=base_rotation, order=order, seed=frozen.SEED,
                    batch=frozen.BATCH, views=1, step=.5, frozen_files={p.name: v for p, v in LOCKED.items()},
                    checkpoint_sha256={k: rec["checkpoint"]["sha256"] for k, rec in gate["fit"].items()},
                    gate_sha256=gate["fit"]["E2"]["weights_sha256"], thresholds=thresholds,
                    threshold_source="Locked 32-patient, 2868-window calibration. No gate fitting or selection.",
                    routes="Dynamic ID 0 skip except M=1 protection, 1 L8, 2 L12. Two-tier gap12. Three-tier and random gap8.",
                    fixed_ids="1 for L8/L12, 2 for L16. The policy name identifies fixed depth.",
                    random_permutation="default_rng([17, case_index]) on kept IDs. The random-first rotation uses a separate h6 prepass.",
                    timing="Frozen read, gate/compaction, Gaussian blend, native restoration, synchronized CPU export. Scoring occurs outside these intervals.",
                    bootstrap="Paired patient resampling, 10000 draws, seed 17, percentile CI in percentage points.")
    report.update(protocol=protocol, case_directory=str(ROOT / "l8l12_cases" / report["run_id"]))
    directory = Path(report["case_directory"])
    directory.mkdir(parents=True, exist_ok=False)
    atomic_json(directory / "protocol.json", protocol)
    paths = DiagnosticPaths(dev, gate)
    reference_paths = SimpleNamespace(prefix=paths.prefix, gates={"E2": paths.gap8}, cal={"E2": paths.gap8_cal})
    geometry = historic.plans(fv)
    gauss = fv.gaussian(dev)
    host_gauss = gauss.float().cpu().numpy()
    transfer = torch.cuda.Stream(device=dev)
    pilot._surface_impl()
    pilot._diameters()
    cases, pending = {}, deque()
    n_windows = 0
    prepasses = []

    def collect():
        case, future = pending.popleft()
        cases[case] = future.result()

    with ThreadPoolExecutor(max_workers=4) as pool, torch.inference_mode(), fv.sdpa_scope("flash"), torch.autocast("cuda", dtype=torch.bfloat16):
        guard()
        report["warmup"] = frozen.warm(paths, fv, dev)
        # Exercise the additional gate and both routes of the novel three-tier branch.
        for n in (1, 2, frozen.BATCH):
            x = torch.zeros(n, 1, *fv.PATCH, device=dev)
            shell = torch.ones(n, dtype=torch.bool, device=dev)
            paths.predict(PRIMARY, x, shell)
            paths.predict(TWO, x, shell)
            state = paths.prefix["E2"](x)
            assemble(paths, state, torch.arange(n, device=dev) % 3)
        torch.cuda.synchronize(dev)
        guard()
        before = int(counters["stats"]["unique_graphs"])
        for index, case in enumerate(order):
            guard()
            grid = grid_for(unit["cases"][case])
            offset = index % len(base_rotation)
            sequence = base_rotation[offset:] + base_rotation[:offset]
            learned, shuffled = None, None
            if sequence.index(RANDOM) < sequence.index(PRIMARY):
                learned, shuffled = frozen.random_reference(reference_paths, case, index, data, fv, dev, grid)
                prepasses.append(case)
            predictions = {}
            for name in sequence:
                guard()
                # The original run_case uses this single symbol to transfer random IDs to CUDA.
                key = frozen.RANDOM if name == RANDOM else name
                host, props, ids, elapsed, _ = frozen.run_case(
                    paths, key, case, data, fv, dev, gauss, geometry, transfer, grid, shuffled)
                if host.dtype != torch.uint8 or len(ids) != len(grid.coords) or np.any((ids == 0) & grid.protected):
                    raise ValueError("Native type, physical window count or shell invariant failed")
                if name == PRIMARY:
                    if learned is not None and not np.array_equal(learned, ids):
                        raise ValueError("Random-first h6 prepass differs from actual learned route")
                    learned = ids
                    shuffled = frozen.eqbudget(ids, index)
                if name == RANDOM and not np.array_equal(ids, shuffled):
                    raise ValueError("Random route differs from the locked per-case permutation")
                predictions[name] = host, ids, elapsed
            if not np.array_equal(predictions[RANDOM][1], frozen.eqbudget(predictions[PRIMARY][1], index)):
                raise ValueError("Case-level random budget changed")
            if int(counters["stats"]["unique_graphs"]) != before:
                raise RuntimeError("New compiled graph after warmup")
            pending.append((case, pool.submit(score_case, case, data, props, geometry, grid,
                                             host_gauss, predictions, directory / case)))
            while pending and (pending[0][1].done() or len(pending) > 5):
                collect()
            n_windows += len(grid.coords)
            report["cases_complete"] = index + 1
            atomic_json(PROGRESS, dict(status="running", phase="inference", run_id=report["run_id"],
                                       complete_cases=index + 1, scored_cases=len(cases), window_count=n_windows,
                                       new_compiled_graphs=0, checked_utc=utc(), hardware=hardware.evidence()))
        report["timing_ended_utc"] = utc()
        report["new_compiled_graphs_during_timing"] = int(counters["stats"]["unique_graphs"]) - before
        while pending:
            guard()
            collect()
    if len(cases) != 98 or n_windows != 9949 or report["new_compiled_graphs_during_timing"] != 0:
        raise RuntimeError("Incomplete exclusive benchmark")
    policies = summarize(cases)
    pairs = paired([cases[case]["policies"] for case in order])
    totals = {name: rec["timing"] for name, rec in policies.items()}
    ratios = {}
    for name, times in totals.items():
        ratios[name] = dict(gpu_vs_S0=totals[S0]["gpu_model_s"] / times["gpu_model_s"],
                            e2e_vs_S0=totals[S0]["infer_and_restore_wall_s"] / times["infer_and_restore_wall_s"])
    main = dict(ratios[PRIMARY])
    main["two_tier_e2e_vs_three_tier"] = totals[TWO]["infer_and_restore_wall_s"] / totals[PRIMARY]["infer_and_restore_wall_s"]
    fixed = pairs[PRIMARY + "_minus_" + FIXED]
    rank = pairs[PRIMARY + "_minus_" + RANDOM]["tumor"]
    audits = dict(fg_drop_at_most_0p50_pp=fixed["mean_fg_dice"]["mean_pp"] >= -.5,
                  tumor_drop_at_most_0p75_pp=fixed["tumor"]["mean_pp"] >= -.75,
                  passes_dual_grid_clinical_safety=policies[PRIMARY]["passes_safety"],
                  difficulty_ranking=rank["mean_pp"] >= .4 and rank["ci95_pp"][0] > 0,
                  per_case_matched_random_verified=98)
    report.update(policies=policies, cases=cases, paired_bootstrap_B10000=pairs,
                  measured_speed_ratios=main, speed_ratios_by_policy=ratios, timing=totals,
                  total_physical_windows=n_windows, interleaved_policy_count=len(POLICIES),
                  audits=audits, primary=PRIMARY, random_first_prepass_cases=prepasses,
                  scored_cases=len(cases), same_native_prediction_for_timing_and_metrics=True)


def run():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1" or not GLOBAL_PAUSE.is_file():
        raise RuntimeError("Require scheduler admission of GPU 1 and PAUSE_IO")
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite an earlier exclusive benchmark")
    test = read(CPU_TEST)
    if test["status"] != "complete" or test["entry_sha256"] != file_sha(__file__):
        raise RuntimeError("The deployed entry lacks its CPU preflight")
    started = time.monotonic()
    pause = WatchPause()
    hardware = frozen.Hardware(GPU1)
    report = dict(status="running", started_utc=utc(), run_id=f"{time.time_ns()}-{os.getpid()}",
                  cases_complete=0, study_tier=TIER, entry_sha256=file_sha(__file__),
                  cpu_receipt_sha256=file_sha(CPU_TEST), physical_gpu_uuid=GPU1)

    def guard():
        pause.verify()
        hardware.verify()
        if time.monotonic() - started > 1800:
            raise TimeoutError("Thirty-minute R2-B budget expired")

    try:
        with pause, hardware:
            guard()
            report["inductor"] = bootstrap()
            from bench_clean import compile_policy
            with compile_policy():
                measure(report, guard, hardware)
            guard()
        guard()
        evidence = hardware.evidence()
        if not evidence["polls"] or os.getpid() not in evidence["owned_compute_pids"]:
            raise RuntimeError("Missing hardware observations of the benchmark")
        ratios = report["measured_speed_ratios"]
        gates = dict(gpu_vs_S0_ge_1p50=ratios["gpu_vs_S0"] >= 1.5,
                     e2e_vs_S0_ge_1p40=ratios["e2e_vs_S0"] >= 1.4,
                     depth_increment_ge_1p10=ratios["two_tier_e2e_vs_three_tier"] >= 1.10)
        report.update(status="complete", ended_utc=utc(), other_compute_pids=[], hardware=evidence,
                      pause_io=pause.evidence(), exclusive_hardware=True, internally_clean_timing=True,
                      speed_gates=gates, speed_gate_status="DIAGNOSTIC_EXCLUSIVE_THRESHOLDS_PASSED"
                      if all(gates.values()) else "DIAGNOSTIC_EXCLUSIVE_THRESHOLDS_NOT_MET",
                      wall_seconds=time.monotonic() - started)
        atomic_json(OUTPUT, report)
        atomic_json(PROGRESS, dict(status="complete", run_id=report["run_id"], complete_cases=98,
                                   scored_cases=98, window_count=9949, new_compiled_graphs=0,
                                   ended_utc=utc(), output_sha256=file_sha(OUTPUT)))
    except Exception as exc:
        atomic_json(ROOT / "bench_150ep_l8l12.error.json",
                    dict(status="failed", error=repr(exc), run_id=report["run_id"],
                         complete_cases=report["cases_complete"], hardware=hardware.evidence(),
                         pause_io=pause.evidence(), ended_utc=utc()))
        raise


def cpu_check():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU preflight requires CUDA_VISIBLE_DEVICES=''")
    import torch
    from models_iter2 import PreCodaGateV2, route_scores
    from bench_clean import test_blend
    from gate_fit_iter2 import gate_data
    import fast_val as fv
    unit, gate = calibration()
    _, split = gate_data(fv)
    assert unit["split"] == split
    torch.set_num_threads(2)
    state = torch.load(gate["fit"]["E2"]["weights_path"], map_location="cpu", weights_only=True)
    probes = {}
    for key, policy in (("gap8", PRIMARY), ("gap12", TWO)):
        head = PreCodaGateV2().eval()
        head.load_state_dict(state[key], strict=True)
        with torch.no_grad():
            fg, deep = route_scores(head(torch.zeros(3, 128, 864)))
        assert fg.isfinite().all() and deep.isfinite().all()
        cal = gate["calibration"]["E2"][key]
        lower, upper = cal["voronoi"]["tau_bg"], cal["tau_deep"]
        ids = decide(policy, torch.tensor([0., lower, 0., 1.]), torch.tensor([1., 0., 0., upper]),
                     torch.tensor([False, False, True, False]), cal)
        assert ids.tolist() == ([0, 1, 1, 2] if key == "gap8" else [0, 2, 2, 2])
        probes[key] = dict(tau_bg=lower, tau_deep=upper, tie_and_protection_ids=ids.tolist())
    class FakePaths:
        @staticmethod
        def finish(arm, state, depth):
            tokens, rope, _ = state
            assert arm == "E2" and torch.equal(tokens[:, 0], rope[:, 0, 0])
            return (tokens[:, 0] + depth).view(-1, 1, 1, 1, 1).expand(-1, 3, 8, 8, 8)
    tokens = torch.arange(6, dtype=torch.float32).view(6, 1)
    fixture = tokens, tokens.unsqueeze(1), (1, 1, 1)
    for route in ([0, 2, 1, 2, 0, 1], [0] * 6, [1] * 6, [2] * 6, [0, 2, 0, 2, 0, 2]):
        result = assemble(FakePaths(), fixture, torch.tensor(route))
        expected = [(-8. if tier == 0 else i + (8 if tier == 1 else 12)) for i, tier in enumerate(route)]
        assert result.shape == (6, 3, 8, 8, 8) and result[:, 0, 0, 0, 0].tolist() == expected
    windows = protected = random_first = 0
    names = rotation()
    synthetic = []
    for index, case in enumerate(split["validation"]):
        grid = grid_for(unit["cases"][case])
        ids = (np.arange(len(grid.coords)) % 3).astype(np.uint8)
        ids[(ids == 0) & grid.protected] = 1
        perm = frozen.eqbudget(ids, index)
        assert np.array_equal(perm == 0, ids == 0) and counts(RANDOM, perm) == counts(PRIMARY, ids)
        assert np.array_equal(perm, frozen.eqbudget(ids, index))
        windows += len(ids)
        protected += int(grid.protected.sum())
        offset = index % len(names)
        sequence = names[offset:] + names[:offset]
        random_first += int(sequence.index(RANDOM) < sequence.index(PRIMARY))
        synthetic.append({name: {"metrics": {"mean_fg_dice": i / 10., "regions": {"tumor": {"dice": i / 10.}}}}
                          for i, name in enumerate(POLICIES)})
    assert windows == 9949 and random_first == 14
    stats = paired(synthetic)
    assert len(stats) == 24 and abs(stats[PRIMARY + "_minus_" + RANDOM]["tumor"]["mean_pp"] + 10.) < 1e-10
    assert not torch.cuda.is_initialized()
    receipt = dict(status="complete", entry_sha256=file_sha(__file__), study_tier=TIER, cpu_only=True,
                   cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"], cuda_initialized=False,
                   thresholds=probes, cases=len(split["validation"]), window_count=windows,
                   protected_windows=protected, matches_in_random_budget_test=98, random_first_cases=random_first,
                   paired_fixture_comparisons=len(stats), compaction_fixtures=5, gaussian_blend=test_blend(),
                   rotation=names, verified_utc=utc())
    atomic_json(CPU_TEST, receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-check", action="store_true")
    args = parser.parse_args()
    if args.cpu_check:
        cpu_check()
    else:
        run()
