"""Replay the locked 98-case benchmark and compare every native prediction byte."""
import argparse
import hashlib
import itertools
import json
import os
import random
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np


FROZEN_RUNNER = "8217ad3e6618fc5b2b495aa83691b08dc045d9be4739c7bc09fa957604dc9ff8"
CASES = 98
POLICIES = 10
WINDOWS = 9949
CHUNK_VOXELS = 2 ** 20


def read(path):
    return json.loads(path.read_text())


def frozen_bench():
    import bench_150ep as bench
    from reaudit_runtime import file_sha
    if file_sha(bench.__file__) != FROZEN_RUNNER:
        raise RuntimeError("Frozen bench_150ep.py SHA-256 mismatch")
    return bench


def pack_native(prediction):
    import blosc2
    return blosc2.compress2(np.ascontiguousarray(prediction), codec=blosc2.Codec.ZSTD,
                            clevel=1, typesize=1, nthreads=1)


def unpack_native(payload, shape):
    import blosc2
    return np.frombuffer(blosc2.decompress2(payload, nthreads=1), dtype=np.uint8).reshape(shape)


def sha(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def native_difference(archive, replay):
    """Rows are archived labels 0..3, columns are replay labels 0..3."""
    if archive.dtype != np.uint8 or replay.dtype != np.uint8:
        raise ValueError("Only uint8 native label maps are comparable")
    result = dict(archive_shape=list(archive.shape), replay_shape=list(replay.shape),
                  shape_equal=archive.shape == replay.shape, mismatch_bytes=None,
                  mismatch_voxels=None, confusion_4x4=None, first_changed_voxel=None)
    if not result["shape_equal"]:
        return result
    a, b = archive.reshape(-1), replay.reshape(-1)
    counts = np.zeros((4, 4), np.int64)
    for lo in range(0, a.size, CHUNK_VOXELS):
        x, y = a[lo:lo + CHUNK_VOXELS], b[lo:lo + CHUNK_VOXELS]
        if max(int(x.max()), int(y.max())) > 3:
            raise ValueError("Native labels outside the four archived classes")
        if np.array_equal(x, y):
            for k in (1, 2, 3):
                counts[k, k] += np.count_nonzero(x == k)
            continue
        different = np.flatnonzero(x != y)
        if result["first_changed_voxel"] is None:
            i = int(different[0])
            result["first_changed_voxel"] = dict(
                index=[int(v) for v in np.unravel_index(lo + i, archive.shape)],
                archive=int(x[i]), replay=int(y[i]))
        # Count all 16 cells in this chunk. The sole C-order byte is the native label.
        counts += np.bincount((4 * x + y), minlength=16).reshape(4, 4)
    # Diagonal chunks above omitted background counts. All other cells are exact.
    counts[0, 0] += a.size - int(counts.sum())
    errors = a.size - int(counts.trace())
    result.update(confusion_4x4=counts.tolist(), mismatch_bytes=errors, mismatch_voxels=errors)
    return result


def route_difference(anchor, replay):
    prior = np.asarray(anchor["route_ids"], dtype=np.uint8)
    if prior.dtype != replay.dtype or prior.ndim != 1 or replay.ndim != 1:
        raise ValueError("Archived and replayed route vectors must be 1-D uint8")
    expected, archived, observed = anchor["route_sha256"], sha(prior), sha(replay)
    same_shape = prior.shape == replay.shape
    changed = np.flatnonzero(prior != replay).tolist() if same_shape else None
    return dict(archive_shape=list(prior.shape), replay_shape=list(replay.shape),
                recorded_sha256=expected, archive_sha256=archived, replay_sha256=observed,
                archive_hash_verified=expected == archived, shape_equal=same_shape,
                mismatch_bytes=len(changed) if same_shape else None, changed_indices=changed,
                archive_ids_at_changes=prior[changed].tolist() if changed else [],
                replay_ids_at_changes=replay[changed].tolist() if changed else [],
                exact=expected == archived == observed and same_shape and not changed)


def compare_payload(anchor, archived_bytes, replay_bytes, replay_shape, expected_replay_sha):
    archived = unpack_native(archived_bytes, anchor["native_prediction_shape"])
    current = unpack_native(replay_bytes, replay_shape)
    archived_sha, replay_sha = sha(archived), sha(current)
    if replay_sha != expected_replay_sha:
        raise ValueError("In-memory lossless replay spool SHA differs from hot host tensor")
    delta = native_difference(archived, current)
    expected = anchor["native_prediction_sha256"]
    dtype_ok = anchor["native_prediction_dtype"] == "uint8"
    delta.update(archive_dtype=anchor["native_prediction_dtype"], replay_dtype="uint8",
                 recorded_sha256=expected, archive_sha256=archived_sha, replay_sha256=replay_sha,
                 archive_blosc_sha256=hashlib.sha256(archived_bytes).hexdigest(),
                 archive_hash_verified=dtype_ok and archived_sha == expected,
                 exact=dtype_ok and expected == archived_sha == replay_sha
                       and delta["shape_equal"] and delta["mismatch_bytes"] == 0)
    return delta


class PauseWitness:
    """Observe the scheduler's exact PAUSE_IO inode and token throughout the run."""
    def __init__(self, path):
        self.path = path
        self.token = path.read_text()
        if not self.token.startswith(f"reaudit {os.getppid()} "):
            raise RuntimeError("PAUSE_IO token does not belong to this scheduler worker")
        self.identity = self.stat()
        self.polls = 0
        self.errors = []
        self.stop = threading.Event()

    def stat(self):
        info = self.path.stat()
        return info.st_dev, info.st_ino, info.st_ctime_ns, info.st_size

    def sample(self):
        try:
            if self.stat() != self.identity:
                raise RuntimeError("The scheduler's PAUSE_IO marker changed")
        except (OSError, RuntimeError) as err:
            if not self.errors:
                self.errors.append(str(err))
        self.polls += 1

    def verify(self):
        self.sample()
        if self.errors:
            raise RuntimeError(f"PAUSE_IO interrupted: {self.errors}")

    def loop(self):
        while not self.stop.wait(.45):
            self.sample()

    def __enter__(self):
        self.verify()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        self.sample()

    def evidence(self):
        return dict(token=self.token, identity=list(self.identity), samples=self.polls,
                    errors=list(self.errors))


def verified_protocol(b, fv, gate, unit, data, split, root):
    from reaudit_runtime import file_sha
    prior = read(root / "Wave3_150ep_SameCkpt_Bench.json")
    protocol = prior["protocol"]
    if prior["status"] != "complete" or prior["cases_complete"] != CASES:
        raise ValueError("Incomplete archived accuracy run")
    if gate["status"] != "complete" or unit["status"] != "complete" or split != gate["splits"] or split != unit["split"]:
        raise ValueError("Frozen gate and geometry splits differ")
    order = fv.workload_order(split["validation"], data)
    rotation = list(b.POLICIES)
    random.Random(b.SEED).shuffle(rotation)
    parent = Path(b.__file__).parent
    locked = dict(policies=list(b.POLICIES), rotation=rotation, order=order, seed=b.SEED,
                  batch=b.BATCH, views=1, step=.5, runner_sha256=FROZEN_RUNNER,
                  gate_sha256=file_sha(root / "gate_fit_150ep.json"),
                  unit_sha256=file_sha(root / "unit_tests_reaudit.json"),
                  checkpoint_sha256={k:r["checkpoint"]["sha256"] for k,r in gate["fit"].items()},
                  safety_sha256=file_sha(parent / "reaudit_step2_safety.py"),
                  voronoi_sha256=file_sha(parent / "voronoi_150ep.py"),
                  gate_code_sha256=file_sha(parent / "gate_fit_150ep.py"))
    if any(protocol[k] != v for k, v in locked.items()):
        raise ValueError("Replay protocol differs from frozen source, weights, inputs, or ordering")
    if gate["source_files"]["gate_fit_150ep.py"] != locked["gate_code_sha256"] or gate["source_files"]["voronoi_150ep.py"] != locked["voronoi_sha256"]:
        raise ValueError("Gate source provenance differs from its calibration")
    if len(order) != len(set(order)) or len(order) != CASES or set(order) != set(split["validation"]) or len(rotation) != POLICIES:
        raise ValueError("Invalid patient/policy roster")
    if sum(unit["cases"][c]["windows"] for c in order) != WINDOWS:
        raise ValueError("Recorded geometry does not span the 9,949 physical windows")
    return protocol


def audit_cases(cases, archives, spool, root, run_id, guard, audit_progress):
    from reaudit_runtime import file_sha
    route_ok = native_ok = both = source_ok = pairs = 0
    changed, archive_errors = [], []
    total_confusion = np.zeros((4, 4), dtype=np.int64)
    for case, case_data in cases.items():
        guard()
        prefix = root / "step2_cases" / case
        source = archives[case]
        if file_sha(prefix / "case.json") != case_data["archive_case_json_sha256"]:
            raise ValueError(f"Archive manifest changed during replay: {case}")
        for name, row in case_data["policies"].items():
            anchor = source["policies"][name]
            if anchor["native_prediction_file"] != name + ".labels.blosc":
                raise ValueError(f"Unexpected archive label path: {case}, {name}")
            packed = spool.pop((case, name))
            reference = (prefix / anchor["native_prediction_file"]).read_bytes()
            diff = compare_payload(anchor, reference, packed, row["replay_native_shape"],
                                   row["native_prediction_sha256"])
            row["native_comparison"] = diff
            routes = row["route_comparison"]
            shape = diff["confusion_4x4"]
            if shape is not None:
                total_confusion += np.asarray(shape, dtype=np.int64)
            route_ok += int(routes["exact"])
            native_ok += int(diff["exact"])
            both += int(routes["exact"] and diff["exact"])
            source_ok += int(diff["archive_hash_verified"] and routes["archive_hash_verified"])
            if not diff["archive_hash_verified"] or not routes["archive_hash_verified"]:
                archive_errors.append(dict(case=case, policy=name))
            if not (routes["exact"] and diff["exact"]):
                entry = dict(case=case, policy=name, route_exact=routes["exact"],
                             route_mismatch_bytes=routes["mismatch_bytes"],
                             native_exact=diff["exact"], native_mismatch_bytes=diff["mismatch_bytes"])
                if not diff["exact"]:
                    dst = root / "timing_replay_drift" / run_id / case / (name + ".labels.blosc")
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with dst.open("xb") as handle:
                        handle.write(packed)
                    diff["preserved_replay_file"] = str(dst.relative_to(root))
                    diff["preserved_replay_blosc_sha256"] = hashlib.sha256(packed).hexdigest()
                changed.append(entry)
            pairs += 1
        audit_progress(pairs, len(changed))
    if pairs != CASES * POLICIES or spool:
        raise RuntimeError("Incomplete 98 x 10 native/route audit")
    return dict(pairs_checked=pairs, all_980_exact=both == pairs, route_hash_matches=route_ok,
                native_prediction_hash_matches=native_ok, route_and_native_prediction_hash_matches=both,
                archive_route_and_blosc_hash_matches=source_ok, archive_integrity_failures=archive_errors,
                mismatched_pairs=changed, mismatched_pair_count=len(changed),
                confusion_4x4_pooled=total_confusion.tolist(),
                confusion_axes="rows=archived, columns=replay; labels 0,1,2,3",
                equality="C-order native and route bytes, shapes, dtypes, raw SHA-256, and decoded archived Blosc SHA-256; zero tolerance",
                reference="step2_cases/<case>/case.json and its original native labels")


def measure(b, root, report, hardware, guard):
    import torch
    import fast_val as fv
    import evaluate as historic
    from gate_fit_iter2 import gate_data
    from reaudit_runtime import atomic_json, file_sha, utc
    from torch._dynamo.utils import counters
    from voronoi_150ep import Grid
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Replay requires one admitted GPU")
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    if str(torch.cuda.get_device_properties(dev).uuid).lower().removeprefix("gpu-") != hardware.uuid:
        raise RuntimeError("CUDA device UUID differs from the scheduler's physical card")
    torch.manual_seed(b.SEED)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = max(128, torch._dynamo.config.recompile_limit)
    gate = read(root / "gate_fit_150ep.json")
    unit = read(root / "unit_tests_reaudit.json")
    data, split = gate_data(fv)
    protocol = verified_protocol(b, fv, gate, unit, data, split, root)
    report["protocol"] = protocol
    names, order = protocol["rotation"], protocol["order"]
    paths = b.Paths(dev, gate)
    geom, gauss = historic.plans(fv), fv.gaussian(dev)
    # Match the original synchronized host copy before creating the export stream.
    gauss_host = gauss.float().cpu().numpy()
    stream = torch.cuda.Stream(device=dev)
    cases, archives, spool = {}, {}, {}
    times = {k:[] for k in b.POLICIES}
    progress = root / "exclusive_timing.progress.json"
    window_count = 0
    with torch.inference_mode(), fv.sdpa_scope("flash"), torch.autocast("cuda", dtype=torch.bfloat16):
        guard()
        report["warmup"] = b.warm(paths, fv, dev)
        before = int(counters["stats"]["unique_graphs"])
        for idx, case in enumerate(order):
            guard()
            rowmeta = unit["cases"][case]
            fv.read_case(data, case, False)
            coords = list(itertools.product(*rowmeta["axes"]))
            shape = tuple(rowmeta["padded"])
            valid = tuple(slice(*ab) for ab in rowmeta["valid"])
            grid = Grid.build(coords, shape, valid)
            primary, random_ids = b.random_reference(paths, case, idx, data, fv, dev, grid)
            manifest = root / "step2_cases" / case / "case.json"
            archive = read(manifest)
            rotate = names[idx % len(names):] + names[:idx % len(names)]
            if archive["case"] != case or archive["policy_order"] != rotate or [list(x) for x in grid.coords] != archive["coordinates"]:
                raise ValueError(f"Archive case identifier, policy order, or actual coordinates differ: {case}")
            archives[case] = archive
            clock = {}
            for name in rotate:
                host, _, ids, elapsed, _ = b.run_case(paths, name, case, data, fv, dev, gauss,
                                                      geom, stream, grid, random_ids, False)
                if name == b.PRIMARY and not np.array_equal(ids, primary):
                    raise ValueError("Primary random-reference prepass differs from the actual primary route")
                if name == b.RANDOM and not np.array_equal(ids, random_ids):
                    raise ValueError("Random assignment differs from its same-skip budget")
                if np.any((ids == 0) & grid.protected):
                    raise ValueError("Single-covered physical shell skipped")
                if host.numpy().dtype != np.uint8:
                    raise ValueError("Locked native reconstruction requires uint8")
                native = host.numpy()
                routes = route_difference(archive["policies"][name], ids)
                clock[name] = dict(timing=elapsed, native_prediction_sha256=sha(native),
                                   route_sha256=routes["replay_sha256"], replay_native_shape=list(native.shape),
                                   route_comparison=routes)
                # Buffer the lossless output in CPU RAM after run_case has stopped both clocks.
                # All archived mask reads and confusion calculations occur after the 980 time windows.
                spool[case, name] = pack_native(native)
                times[name].append(elapsed)
                del native, host
            cases[case] = dict(case=case, policy_order=rotate, policies=clock,
                               archive_case_json_sha256=file_sha(manifest))
            window_count += rowmeta["windows"]
            report["cases_complete"] = idx + 1
            atomic_json(progress, dict(status="running", phase="timing", complete_cases=idx + 1,
                                       window_count=window_count, hardware=hardware.evidence(),
                                       new_compiled_graphs=int(counters["stats"]["unique_graphs"]) - before))
        ngraphs = int(counters["stats"]["unique_graphs"]) - before
    del gauss_host
    guard()
    totals = {k:{metric:sum(item[metric] for item in samples) for metric in samples[0]}
              for k,samples in times.items()}
    s0, learned, skip = totals["S0_Fixed_L16"], totals[b.PRIMARY], totals["E2_Skip_Only"]
    ratios = dict(gpu_vs_S0=s0["gpu_model_s"] / learned["gpu_model_s"],
                  e2e_vs_S0=s0["infer_and_restore_wall_s"] / learned["infer_and_restore_wall_s"],
                  skip_only_e2e_vs_three_tier=skip["infer_and_restore_wall_s"] / learned["infer_and_restore_wall_s"])
    report.update(cases=cases, timing=totals, new_compiled_graphs_during_timing=ngraphs,
                  total_physical_windows=window_count, interleaved_policy_count=len(names),
                  measured_speed_ratios=ratios, timing_ended_utc=utc())
    def audit_progress(pairs, mismatches):
        atomic_json(progress, dict(status="running", phase="offline_native_audit", complete_cases=len(cases),
                                   window_count=window_count, verified_pairs=pairs, mismatched_pairs=mismatches,
                                   hardware=hardware.evidence(), new_compiled_graphs=ngraphs))
    comparison = audit_cases(cases, archives, spool, root, report["run_id"], guard, audit_progress)
    report["replay_comparison"] = comparison
    for key in ("route_hash_matches", "native_prediction_hash_matches", "route_and_native_prediction_hash_matches"):
        report[key] = comparison[key]


def run():
    from bench_clean import compile_policy
    from reaudit_runtime import GLOBAL_PAUSE, ROOT, atomic_json, file_sha, utc
    from run_reaudit_queue import GPU_UUID
    b = frozen_bench()
    physical = os.environ.get("REAUDIT_PHYSICAL_GPU", "")
    if os.environ.get("REAUDIT_STAGE") != "timing" or physical not in ("0", "1") or os.environ.get("CUDA_VISIBLE_DEVICES") != physical:
        raise RuntimeError("Exclusive timing must use the admitted scheduler worker")
    hardware = b.Hardware(GPU_UUID[int(physical)])
    pause = PauseWitness(GLOBAL_PAUSE)
    report = dict(status="running", started_utc=utc(), run_id=f"{time.time_ns()}-{os.getpid()}",
                  cases_complete=0, replay_runner_sha256=file_sha(__file__), frozen_runner_sha256=FROZEN_RUNNER,
                  physical_gpu_uuid=GPU_UUID[int(physical)], speed_gate_status="AWAITING_VERIFICATION")
    def guard():
        hardware.verify()
        pause.verify()
    try:
        with pause, hardware, compile_policy():
            guard()
            measure(b, ROOT, report, hardware, guard)
            guard()
        guard()
        evidence = hardware.evidence()
        clean = not evidence["other_compute_pids"] and not evidence["errors"] and not pause.errors
        clean = clean and evidence["polls"] > 0 and report["new_compiled_graphs_during_timing"] == 0
        equal = report["replay_comparison"]["all_980_exact"]
        report.update(status="complete", ended_utc=utc(), hardware=evidence, other_compute_pids=evidence["other_compute_pids"],
                      exclusive_hardware=not evidence["other_compute_pids"] and not evidence["errors"],
                      pause_io=pause.evidence(), internally_clean_timing=clean,
                      eligible_for_combination_with_locked_accuracy=clean and equal)
        if not equal:
            report["speed_gate_status"] = "NOT_CERTIFIED_OUTPUT_DRIFT"
        elif not clean:
            report["speed_gate_status"] = "NOT_CERTIFIED_NEW_GRAPHS"
        else:
            report["speed_gate_status"] = "AWAITING_SCHEDULER_POSTRUN_ATTESTATION"
        atomic_json(ROOT / "exclusive_timing.json", report)
    except Exception as exc:
        atomic_json(ROOT / "exclusive_timing.error.json",
                    dict(status="failed", error=str(exc), hardware=hardware.evidence(),
                         pause_io=pause.evidence(), completed_cases=report["cases_complete"]))
        raise


def cpu_check():
    import sys
    from reaudit_runtime import file_sha
    b = frozen_bench()
    a = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.uint8).reshape(2, 2, 2)
    c = a.copy()
    c[1, 0, 1] = 3
    blob = pack_native(a)
    anchor = dict(native_prediction_shape=list(a.shape), native_prediction_dtype="uint8",
                  native_prediction_sha256=sha(a), route_ids=[0, 1, 2],
                  route_sha256=sha(np.array([0, 1, 2], dtype=np.uint8)))
    same = compare_payload(anchor, blob, blob, a.shape, sha(a))
    different = compare_payload(anchor, blob, pack_native(c), c.shape, sha(c))
    shape_change = compare_payload(anchor, blob, pack_native(a.reshape(4, 2)), (4, 2), sha(a))
    tampered = compare_payload({**anchor, "native_prediction_sha256":"0" * 64}, blob, blob, a.shape, sha(a))
    expected = np.diag([2, 2, 2, 2])
    assert same["exact"] and same["confusion_4x4"] == expected.tolist() and same["mismatch_bytes"] == 0
    expected[2, 2] -= 1
    expected[2, 3] += 1
    assert not different["exact"] and different["mismatch_bytes"] == different["mismatch_voxels"] == 1
    assert different["confusion_4x4"] == expected.tolist() and different["first_changed_voxel"] == dict(index=[1, 0, 1], archive=2, replay=3)
    assert not shape_change["exact"] and shape_change["confusion_4x4"] is None
    assert not tampered["archive_hash_verified"] and not tampered["exact"] and tampered["mismatch_bytes"] == 0
    exact_routes = route_difference(anchor, np.array([0, 1, 2], dtype=np.uint8))
    changed_routes = route_difference(anchor, np.array([0, 2, 2], dtype=np.uint8))
    assert exact_routes["exact"] and not changed_routes["exact"] and changed_routes["changed_indices"] == [1]
    assert changed_routes["archive_ids_at_changes"] == [1] and changed_routes["replay_ids_at_changes"] == [2]
    # An equal chunk next to an unequal chunk must retain the original total background count.
    big = np.arange(CHUNK_VOXELS + 93, dtype=np.int64).astype(np.uint8) % 4
    modified = big.copy()
    modified[-1] = 3
    combined = native_difference(big, modified)
    direct = np.bincount(4 * big + modified, minlength=16).reshape(4, 4).tolist()
    assert combined["confusion_4x4"] == direct and combined["mismatch_voxels"] == 1
    if "torch" in sys.modules:
        raise AssertionError("CPU audit unexpectedly imported torch")
    return dict(status="complete", cpu_only=True, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                torch_imported=False, replay_script_sha256=file_sha(__file__), frozen_runner_sha256=file_sha(b.__file__),
                exact_mask=same, single_voxel_difference=different, shape_difference=shape_change,
                corrupted_record_hash_detected=not tampered["archive_hash_verified"],
                route_difference=changed_routes, multi_chunk_confusion_validated=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-check", action="store_true")
    mode.add_argument("--timing-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.cpu_check:
        evidence = cpu_check()
        if args.output:
            from reaudit_runtime import atomic_json
            atomic_json(args.output, evidence)
        print(json.dumps(evidence))
    else:
        from reaudit_runtime import bootstrap
        bootstrap()
        run()
