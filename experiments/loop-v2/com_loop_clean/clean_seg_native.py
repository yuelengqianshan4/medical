"""Use the original Stage C trainers, native predictors and paired statistics."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import time

import run_portable_pair as portable
from run_portable_pair import read_json, save_json

H6 = "H_6x2_clean"
NO_MEM = "H_6x2_clean_NoMem"
H4 = "H_4x3_clean"
WAVES = {"paired": {"Lung": (H6, NO_MEM), "KiTS23": (H6, H4)},
         "lung4": {"Lung": (H4,)}, "hepatic": {"Hepatic": (H6,)}}
LUNG_BASE = "LUNG_150EP_NATIVE_BENCHMARK.json"


def filename(mode, dataset):
    if mode == "lung4":
        return "LUNG_H4X3_150EP_CLEAN_NATIVE_BENCHMARK.json"
    suffix = "COM_LOOP" if dataset == "KiTS23" else "NATIVE"
    return f"{dataset.upper()}_150EP_CLEAN_{suffix}_BENCHMARK.json"


def configure_paths(args):
    # The frozen surface-distance routine expects this relative provenance path.
    # Root it in the job cache so no worker creates files in the Git checkout.
    portable.setup_sys_path(args.root)
    import pilot_runner as pilot
    import native_eval as ne

    pilot.ROOT = args.out / "cache"
    pilot.DROOT = args.out.parents[1]
    pilot.LOOP = args.out.parent
    pilot.CACHE = args.out / "cache"
    ne.LOOP = args.root / "experiments/loop-v2"
    return ne


def trainer_type(nt, arm, kind):
    if arm == NO_MEM:
        portable.install_no_memory(nt)
        parent = nt.TRAINERS[portable.NO_MEM]
    else:
        parent = nt.TRAINERS["H_4x3" if arm == H4 else "H_6x2"]
    nt.KINDS[arm] = kind
    return type("StageC_" + arm, (parent,), {"arm": arm})


def get_plan(args, dataset, arm, spec):
    import native_train as nt

    folder = args.out / "nnUNet_preprocessed" / nt.DATASETS[dataset]
    plans = read_json(folder / "COLIPRIPlans.json")
    cfg = plans["configurations"]["3d_fullres"]
    if (plans["dataset_name"], cfg["patch_size"], cfg["spacing"], cfg["batch_size"]) != (
            nt.DATASETS[dataset], [160] * 3, [1] * 3, 2):
        raise ValueError(f"Unexpected native plan for {dataset}")
    plans["continue_training"] = False
    plans["pretrain_info"]["checkpoint_path"] = spec["path"]
    nt.EXPECTED_SHA[arm] = spec["sha256"]
    digest = nt.checked_sha(spec["path"], arm)
    return plans, read_json(folder / "dataset.json"), digest


def worker(args, dataset, arm, spec):
    import torch

    if os.environ["CUDA_VISIBLE_DEVICES"] != args.uuid or torch.cuda.device_count() != 1:
        raise RuntimeError("Incorrect worker GPU visibility")
    flags = portable.configure_compiler()
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction, 0)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    ne = configure_paths(args)
    import native_train as nt

    plans, data, digest = get_plan(args, dataset, arm, spec)
    cls = trainer_type(nt, arm, spec["kind"])
    trainer = cls(plans, "3d_fullres", 0, data, device=torch.device("cuda", 0))
    path = args.out / f"{dataset}_{arm}_150ep.json"
    if path.exists() or any(Path(trainer.output_folder).glob("checkpoint_*")):
        raise FileExistsError(f"Refusing to overwrite {path} or previous checkpoints")
    trainer.dataset, trainer.progress_path, trainer.steps = dataset, path, 0
    trainer.report = dict(dataset=dataset, arm=arm, kind=spec["kind"], started_at=time.time(),
                          history=[], epoch=0, val_pseudo_dice=None, memory_disabled=arm == NO_MEM,
                          host=os.uname().nodename, gpu_name=torch.cuda.get_device_name(0),
                          gpu_uuid=args.uuid, compiler_flags=flags)
    try:
        trainer.publish("initializing", checkpoint_path=spec["path"], source_sha256=digest)
        with ThreadPoolExecutor(max_workers=1) as trainer.digest_pool:
            trainer.run_training()
        if trainer.current_epoch != 150 or trainer.steps != 37500:
            raise RuntimeError("Incomplete native training")
        trainer.publish("validating")
        ne.validate(trainer, dataset, arm)
        trainer.publish("done")
    except BaseException as exc:
        trainer.publish("failed", error=f"{type(exc).__name__}: {exc}")
        trainer._shutdown_dataloaders()
        raise


def lung_baseline(ref, ne, cases):
    base = read_json(ref / LUNG_BASE)
    if (base["status"], base["dataset"], base["epochs"], base["seed"], base["fold"],
            base["case_ids"], base["primary"], base["grid"], base["nsd_tolerance_mm"]) != (
            "complete", "Lung", 150, 17, 0, cases, ne.PRIMARY, "native", {"tumor": ne.MSD_TOL}):
        raise ValueError("Incompatible Lung reference")
    rows = base["views"][ne.PRIMARY]["arms"]["S0"]["cases"]
    if sorted(rows) != cases or abs(ne._summarize(rows)["mean_fg_dice"] - .7389003230454357) > 1e-10:
        raise ValueError("Unexpected Lung S0 score or validation cases")
    return rows


def benchmark(args, dataset):
    started = time.monotonic()
    out, ref = args.out, args.reference
    ne = configure_paths(args)
    prep, cases = ne._fold(out, dataset)
    pilot = ne._pilot(out)
    groups = {ne.PRIMARY: {}}
    sources = {}
    arms = WAVES[args.mode][dataset]
    if dataset == ne.KITS:
        frozen, sources["S0"] = ne._frozen(out, cases, pilot)
        groups = {view: {"S0": rows} for view, rows in frozen.items()}
    elif dataset == "Lung":
        groups[ne.PRIMARY]["S0"] = lung_baseline(ref, ne, cases)
        sources["S0"] = {ne.PRIMARY: str(ref / LUNG_BASE)}
    else:
        arms = ("S0",) + arms
    for arm in arms:
        path = (ref if arm == "S0" else out) / f"validation_{dataset}_{arm}.json"
        meta = read_json(path)
        if (meta["dataset"], meta["arm"]) != (dataset, arm):
            raise ValueError(f"Incorrect validation identity in {path}")
        folder = Path(meta["folder"])
        groups[ne.PRIMARY][arm] = ne._score_official(dataset, folder, prep, cases, pilot)
        sources[arm] = {ne.PRIMARY: str(folder / "summary.json")}
        if dataset == ne.KITS:
            groups[ne.SECONDARY][arm] = meta[ne.SECONDARY]["cases"]
            sources[arm][ne.SECONDARY] = str(path)
        print(dataset, arm, "scored", len(cases), "native masks", flush=True)
    views = {}
    for view, rows in groups.items():
        if any(sorted(c) != cases for c in rows.values()):
            raise ValueError("Validation cases differ across arms")
        paired = {arm: ne._paired(rows["S0"], arm_rows) for arm, arm_rows in rows.items() if arm != "S0"}
        views[view] = dict(arms={k: dict(**ne._summarize(v), cases=v) for k, v in rows.items()},
                           paired_vs_S0=paired)
        if NO_MEM in rows:
            views[view]["paired_vs_NoMem"] = {H6: ne._paired(rows[NO_MEM], rows[H6])}
    report = dict(status="complete", dataset=dataset, seed=17, fold=0, epochs=150, n_cases=len(cases),
                  case_ids=cases, views=views, primary=ne.PRIMARY, sources=sources, grid="native",
                  regions=ne.REGIONS[dataset], patch_size=[160] * 3, tile_step_size=.5, gaussian=True,
                  mirror_axes_primary=[0, 1, 2], nsd_tolerance_mm=ne.KITS_TOL if dataset == ne.KITS
                  else {k: ne.MSD_TOL for k in ne.REGIONS[dataset]},
                  bootstrap=dict(draws=ne.BOOTSTRAPS, seed=17, unit="patient", method="paired percentile",
                                 contrast="arm minus named reference within view, percentage points"),
                  scoring_seconds=time.monotonic() - started,
                  comparison="cross-host S0" if args.mode == "lung4" else "same-host S0",
                  clean_weights={a: read_json(out / f"{dataset}_{a}_150ep.json")["source_sha256"]
                                 for a in WAVES[args.mode][dataset]})
    if dataset == ne.KITS:
        report["secondary"] = dict(view=ne.SECONDARY, batch=8, spatial_windows=9949, mirror_axes=[])
        report["frozen_checkpoint_sha256"] = pilot.FROZEN_SHA
    save_json(out / filename(args.mode, dataset), report)
