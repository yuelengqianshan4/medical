"""Complete the preregistered 11-row CT-RATE evaluation using verified Round-1 caches."""
import argparse
import fcntl
import hashlib
import inspect
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from reaudit_runtime import CODE, ROOT, bootstrap, file_sha, setup_paths, utc

V3 = ("S2a_v3_aligned", "StageI_v3")
PARTIAL = ROOT / "CTRATE_PARTIAL_MISSING_ALIGNED_PAIR.json"
OUTPUT = ROOT / "CTRATE_OFFICIAL_BENCHMARK.json"
PROGRESS = ROOT / "ctrate_round2_progress.json"
CHECK = ROOT / "ctrate_round2_cpu.json"
LP = "exploratory_valid_patient_stratified_5fold_cv_lp"
PARTIAL_SHA = "247daa40a11abbfce2666511135ccd9de3347c8fb2b3392ed98a36e05834a5fd"
ENTRY_SHA = "1b2df8e68a912510df1721773dca469f91fa00c91d957bd14feae0c43745164f"


def feature_sha(x):
    import numpy as np
    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


class CachedRows:
    def __init__(self, api):
        import numpy as np
        import ctrate_eval_partial as historical
        self.api = api
        self.new_bank = api.feature_bank
        self.probe_workers = None
        self.original_store = api.store
        if file_sha(PARTIAL) != PARTIAL_SHA or file_sha(api.__file__) != ENTRY_SHA:
            raise ValueError("The frozen evaluator or seven-row result has changed")
        prior_worker = api.read(ROOT / "ctrate_partial_status.json")
        if prior_worker["entry_sha256"] != file_sha(historical.__file__):
            raise ValueError("The historical evaluator differs from its recorded source")
        for name in ("normalize", "fit_scores", "nested_probes", "metrics", "stratified_folds"):
            if inspect.getsource(getattr(api, name)) != inspect.getsource(getattr(historical, name)):
                raise ValueError(f"Probe protocol changed in {name}")
        prior = api.read(PARTIAL)
        self.old = prior["model_rows"]
        manifest = api.read(ROOT / "ctrate_manifest.json")
        rows = manifest["rows"]
        if (prior["manifest_sha256"] != file_sha(ROOT / "ctrate_manifest.json")
                or prior["measured_rows"] != 7 or len(rows) != 1564 or prior["execution_status"] != "complete"):
            raise ValueError("Historical cache no longer refers to the verified cohort")
        index = {row["volume"]: i for i, row in enumerate(rows)}
        self.selected = np.array([index[name] for name in manifest["chest_filtered"]["ct_to_report"]])
        self.groups = np.array([rows[i]["patient_id"] for i in self.selected])
        self.labels = np.array([rows[i]["labels"] for i in self.selected])
        self.classes = manifest["classes"]
        self.outer = api.stratified_folds(self.labels, self.groups, 5, 17)
        self.inner = {}
        for f in range(5):
            train = self.outer != f
            self.inner[f] = api.stratified_folds(self.labels[train], self.groups[train], 5, 17000 + f)
        cv = prior["nested_cv_protocol"]
        if (cv["C"] != list(api.CANDIDATES) or cv["n_outer_folds"] != 5 or cv["n_inner_folds"] != 5
                or len(set(self.groups)) != 1304 or self.classes != prior["classes"]):
            raise ValueError("Nested probe cohort or model selection changed")
        for f in range(5):
            if (sorted(set(self.groups[self.outer == f])) != cv["outer_test_patients"][f]
                    or api.digest(self.inner[f].tolist()) != cv["inner_assignment_sha256"][str(f)]):
                raise ValueError("Patient split hash mismatch")
        self.banks = {}
        self.keys = {}
        self.new_keys = {}
        self.reused = set()
        self.fresh = set()
        seq = api.digest([row["cache_sha256"] for row in rows])
        method = api.digest([inspect.getsource(fn) for fn in (api.source_for, api.image_model, api.image_features)])
        for name, depths in api.DEPTHS.items():
            if name in V3:
                continue
            archive = api.FEATURES / (name + ".npz")
            meta = api.read(api.FEATURES / (name + ".json"))
            identity = meta["identity"]
            if (identity["source_sha256"] != file_sha(api.source_for(name)) or identity["model"] != name
                    or identity["depths"] != list(depths) or identity["feature_method_sha256"] != method
                    or identity["cache_sha256_sequence"] != seq or identity["torch_version"] != api.torch.__version__
                    or file_sha(archive) != meta["archive_sha256"]):
                raise ValueError(f"Historical feature identity mismatch for {name}")
            with np.load(archive, allow_pickle=False) as saved:
                values = {d: saved[str(d)] for d in depths}
            for depth, matrix in values.items():
                key = f"{name}_L{depth}"
                old = self.old[key]
                if (old["features"] != meta or old[LP]["status"] != "complete" or len(old[LP]["folds"]) != 5
                        or matrix.shape != (1564, 768) or not np.isfinite(matrix).all()):
                    raise ValueError(f"Historical row inconsistent for {key}")
                self.keys[feature_sha(api.normalize(matrix)[self.selected])] = key
            self.banks[name] = (values, meta)
        if len(self.keys) != 7 or set(self.keys.values()) != set(self.old):
            raise RuntimeError("Did not recover exactly seven distinct frozen exit matrices")
        self.provenance = dict(entry_sha256=file_sha(__file__), evaluator_sha256=ENTRY_SHA,
                               frozen_result_sha256=PARTIAL_SHA, manifest_sha256=prior["manifest_sha256"],
                               normalized_feature_hash_to_row=self.keys, historical_archives=len(self.banks),
                               historical_rows=len(self.keys), new_arms=list(V3), outer_patients=1304,
                               five_inner_assignments_verified=True)

    def bank(self, name, rows, device):
        if name in self.banks:
            return self.banks[name]
        if name not in V3:
            raise ValueError(f"Unregistered model {name}")
        print("CTRATE_ROUND2_EXTRACT", name, utc(), flush=True)
        values, meta = self.new_bank(name, rows, device)
        for depth, matrix in values.items():
            key = f"{name}_L{depth}"
            sig = feature_sha(self.api.normalize(matrix)[self.selected])
            if sig in self.keys or sig in self.new_keys:
                raise ValueError("Unexpected duplicate v3 exit features")
            self.new_keys[sig] = key
        print("CTRATE_ROUND2_FEATURES", name, meta["wall_s"], utc(), flush=True)
        return values, meta

    def probe(self, x, y, g, classes, outer, inner):
        import numpy as np
        if (classes != self.classes or not np.array_equal(g, self.groups) or not np.array_equal(y, self.labels)
                or not np.array_equal(outer, self.outer)
                or any(not np.array_equal(inner[f], self.inner[f]) for f in range(5))):
            raise ValueError("Nested probe input order or patient splits changed")
        sig = feature_sha(x)
        if sig in self.keys:
            key = self.keys[sig]
            self.reused.add(key)
            return self.old[key][LP]
        key = self.new_keys[sig]
        task = self.probe_workers.submit(fit_one_exit, x, y, g, classes, outer, inner)
        result = task.result()
        self.fresh.add(key)
        return result

    def publish(self, path, obj):
        if path == ROOT / "ctrate_eval_progress.json":
            path = PROGRESS
        if path == OUTPUT:
            if OUTPUT.exists():
                raise FileExistsError(OUTPUT)
            rows = obj["model_rows"]
            if (obj["status"] != "complete" or len(rows) != 11 or self.reused != set(self.old)
                    or len(self.fresh) != 4 or self.reused | self.fresh != set(rows)
                    or obj["paired_patient_bootstrap"]["B"] != 1000
                    or len(obj["paired_patient_bootstrap"]["comparisons"]) != 4
                    or file_sha(PARTIAL) != PARTIAL_SHA):
                raise ValueError("Incomplete Round-2 model matrix or paired bootstrap")
            for key, row in rows.items():
                if (row[LP]["status"] != "complete" or len(row[LP]["folds"]) != 5
                        or set(row["prompt_scores"]) != {"short", "period"}
                        or len(row["retrieval_sensitivities"]) != 5):
                    raise ValueError(f"Missing probe, gallery or prompt for {key}")
            obj["round2"] = dict(self.provenance, reused_probes=sorted(self.reused),
                                 newly_fitted_probes=sorted(self.fresh), completed_utc=utc(),
                                 paired_result_sha256=file_sha(ROOT / "StageI_v3_pair.json"),
                                 new_normalized_feature_hash_to_row=self.new_keys)
        self.original_store(path, obj)

    def check(self):
        for name, (values, _) in self.banks.items():
            for depth, matrix in values.items():
                x = self.api.normalize(matrix)[self.selected]
                result = self.probe(x, self.labels, self.groups, self.classes, self.outer, self.inner)
                if result != self.old[f"{name}_L{depth}"][LP]:
                    raise ValueError("Cached probe lookup mismatch")
        if len(self.reused) != 7 or self.fresh:
            raise ValueError("Incorrect recovery scope")
        self.original_store(CHECK, dict(self.provenance, status="complete", cpu_only=True, utc=utc(),
                                        reused_probes=sorted(self.reused), cuda_visible_devices=""))


def fit_one_exit(x, y, g, classes, outer, inner):
    """Use a separate CPU interpreter for each matrix, preserving the original five folds."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import ctrate_eval as evaluator
    with evaluator.threadpool_limits(1):
        return evaluator.nested_probes(x, y, g, classes, outer, inner)


def probe_pool(max_workers, **kwargs):
    # The frozen evaluator serializes independent outer model rows; each row still uses its five folds.
    return ThreadPoolExecutor(max_workers=4 if max_workers == 1 else max_workers, **kwargs)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--cpu-check", action="store_true")
    args = cli.parse_args()
    setup_paths()
    if args.cpu_check:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise RuntimeError("CPU verification must hide every GPU")
    else:
        if os.environ.get("REAUDIT_PHYSICAL_GPU") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
            raise RuntimeError("Only the assigned GPU 1 is eligible for this evaluation")
        bootstrap()
    import ctrate_eval as api
    with (ROOT / "locks" / "ctrate_round2.lock").open("a+") as lock, api.threadpool_limits(1):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cache = CachedRows(api)
        if args.cpu_check:
            cache.check()
            print("CTRATE_ROUND2_CPU_OK", file_sha(CHECK))
            return
        check = api.read(CHECK)
        if check["status"] != "complete" or check["entry_sha256"] != file_sha(__file__):
            raise ValueError("Round-2 CPU verification missing for this wrapper")
        pair = api.read(ROOT / "StageI_v3_pair.json")
        if (pair["status"] != "complete" or pair["optimizer_step"] != 1000 or len(pair["history"]) != 40
                or pair["training_wall_seconds"] > 7200 or OUTPUT.exists()):
            raise ValueError("Expected a complete, verified paired alignment before first publication")
        for name in V3:
            row = pair["arms"][name]
            if (row["checkpoint_sha256"] != file_sha(api.source_for(name))
                    or row["teacher_targets_sha256"] != pair["teacher_targets_sha256"]
                    or row["input_payload_sha256"] != pair["input_payload_sha256"]):
                raise ValueError("Paired training source or weight mismatch")
        if api.torch.cuda.device_count() != 1:
            raise RuntimeError("The evaluator requires a single visible GPU")
        api.torch.set_num_threads(2)
        api.torch.backends.cuda.matmul.allow_tf32 = False
        api.feature_bank = cache.bank
        api.nested_probes = cache.probe
        api.ThreadPoolExecutor = probe_pool
        api.store = cache.publish
        with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as workers:
            cache.probe_workers = workers
            api.full(api.torch.device("cuda:0"))
        print("CTRATE_ROUND2_COMPLETE", file_sha(OUTPUT))


if __name__ == "__main__":
    main()
