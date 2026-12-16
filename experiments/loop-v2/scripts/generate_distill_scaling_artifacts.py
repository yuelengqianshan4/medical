#!/usr/bin/env python3
"""Generate publication tables and 3-panel scaling preview directly from benchmark JSONs."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Any


ROOT = pathlib.Path(__file__).resolve().parents[3]
ENG_DIR = ROOT / "outputs" / "engineer"
OUT_DIR = ENG_DIR / "distill-scaling"

SEALED_PATHS = {
    "p01_equal_budget": ENG_DIR / "com-loop-p01" / "P0_1_EQUAL_BUDGET_BENCHMARK.json",
    "kits23_fold0": ENG_DIR / "com-loop-p01" / "KITS23_P01_PHASEB_BENCHMARK.json",
    "kits23_fold1": ENG_DIR / "com-loop-p02" / "KITS23_FOLD1_150EP_CLEAN_BENCHMARK.json",
    "lung_multiseed": ENG_DIR / "com-loop-clean" / "4090s-ext" / "LUNG_MULTISEED_S29_S43_CLEAN_BENCHMARK.json",
    "hepatic_fold0": ENG_DIR / "com-loop-clean" / "3090" / "HEPATIC_150EP_CLEAN_NATIVE_BENCHMARK.json",
    "p14_efficiency": ENG_DIR / "com-loop-p14" / "P1_4_D0_E2E_BENCHMARK.json",
    "p15b_clip": ENG_DIR / "com-loop-p15" / "P1_5B_MULTIDOMAIN_CLIP_BENCHMARK.json",
    "p15c_clip": ENG_DIR / "com-loop-p15c" / "P1_5C_CLIP_FAIRNESS_BENCHMARK.json",
    "colipri_scaling": ENG_DIR / "com-loop-scale" / "colipri_scaling.json",
    "nnf_rrg_pilot": ENG_DIR / "com-loop-scale" / "nnf_rrg_pilot.json",
    "nnf_rrg_scaling": ENG_DIR / "com-loop-scale" / "nnf_rrg_scaling.json",
    "ctrate_3039_dl": ENG_DIR / "com-loop-clean" / "ctrate_full3039_download_status.json",
}


def load_json(path: pathlib.Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def to_pct(val: float | int | None, units: str | None = None) -> float | None:
    if val is None:
        return None
    f = float(val)
    if units == "fraction":
        return f * 100.0
    if units == "percent":
        return f
    return f * 100.0 if abs(f) <= 1.0 else f


def fmt_num(val: float | None, digits: int = 2, signed: bool = False) -> str:
    if val is None:
        return "pending"
    sign = "+" if signed else ""
    return f"{val:{sign}.{digits}f}"


def fmt_m(params: int | float | None) -> str:
    if params is None:
        return "—"
    return f"{float(params) / 1e6:.2f}M"


def fmt_delta_pct(cur: int | float | None, ref: int | float | None) -> str:
    if cur is None or ref is None or ref == 0:
        return "—"
    if cur == ref:
        return "0.00%"
    return f"{(float(cur) - float(ref)) / float(ref) * 100.0:+.2f}%"


def rel_str(path: pathlib.Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def extract_ct_metrics(payload: dict[str, Any], units: str | None = None) -> dict[str, float | None]:
    """Normalize CT-RATE metric dictionaries from points_pct or milestone metrics."""
    src = payload.get("points_pct") or payload.get("metrics") or payload
    u = "percent" if "points_pct" in payload else units
    zs18 = src.get("ZS18")
    zs16 = src.get("ZS16")
    nod = src.get("ZS/Lung nodule", src.get("Lung_nodule_ZS", src.get("nodule_zs")))
    lp18 = src.get("LP18_converged", src.get("LP18"))
    c2r = src.get("ct_to_report_R@10", src.get("ct_to_report_R10"))
    r2c = src.get("report_to_ct_R@10", src.get("report_to_ct_R10"))
    return {
        "zs18_pct": to_pct(zs18, u),
        "zs16_pct": to_pct(zs16, u),
        "nodule_zs_pct": to_pct(nod, u),
        "lp18_pct": to_pct(lp18, u),
        "ct_to_report_r10_pct": to_pct(c2r, u),
        "report_to_ct_r10_pct": to_pct(r2c, u),
    }


def extract_nodule_metrics(arm_entry: dict[str, Any]) -> dict[str, float | None]:
    s = arm_entry.get("summary_3seed") or arm_entry.get("scores") or arm_entry
    def _m(key: str) -> float | None:
        v = s.get(key)
        if isinstance(v, dict):
            return to_pct(v.get("mean_pct", v.get("pct", v.get("mean"))), "percent" if "mean_pct" in v or "pct" in v else None)
        return to_pct(v)
    return {
        "auroc_pct": _m("auroc"),
        "auprc_pct": _m("auprc"),
        "sens80_pct": _m("sensitivity_at_80_specificity"),
        "sens85_pct": _m("sensitivity_at_85_specificity"),
    }


def discover_p01c(p01c_dir: pathlib.Path) -> dict[str, Any]:
    """Inspect optional P0-1c JSONs without crashing when runs are in progress."""
    found: dict[str, Any] = {
        "ct_rate_1564_rows": {},
        "nodule_3seed_rows": {},
        "training_traces": {},
        "queue": load_json(p01c_dir / "queue_4090s.json"),
        "loaded_files": [],
    }
    if not p01c_dir.is_dir():
        return found

    for path in sorted(p01c_dir.glob("*.json")):
        if path.name in {"queue_4090s.json", "progress3.json", "handoff.json"}:
            continue
        data = load_json(path)
        if not isinstance(data, dict):
            continue
        found["loaded_files"].append(rel_str(path))
        if "ct_rate" in data and isinstance(data["ct_rate"], dict):
            for arm, row in data["ct_rate"].get("model_rows", {}).items():
                found["ct_rate_1564_rows"][arm] = extract_ct_metrics(row)
        elif "metrics" in data and isinstance(data["metrics"], dict) and any(
            k in data["metrics"] for k in ("ZS18", "LP18", "ct_to_report_R10", "ct_to_report_R@10")
        ):
            arm = data.get("arm") or path.stem
            found["ct_rate_1564_rows"][arm] = extract_ct_metrics(data, data.get("units"))
        if "nodulemnist3d" in data and isinstance(data["nodulemnist3d"], dict):
            for arm, row in data["nodulemnist3d"].get("arms", {}).items():
                found["nodule_3seed_rows"][arm] = extract_nodule_metrics(row)
        elif "summary_3seed" in data:
            arm = data.get("arm") or path.stem
            found["nodule_3seed_rows"][arm] = extract_nodule_metrics(data)
        if "trace" in data and isinstance(data["trace"], list) and data["trace"]:
            last = data["trace"][-1]
            found["training_traces"][path.stem] = {
                "parameters": data.get("parameters"),
                "steps_logged": last.get("step"),
                "last_loss": last.get("loss"),
            }
    return found


def discover_ct3039() -> tuple[dict[str, Any] | None, str | None]:
    candidates = [
        OUT_DIR / "CTRATE_FULL3039_BENCHMARK.json",
        OUT_DIR / "ct3039.json",
        ENG_DIR / "com-loop-scale" / "CTRATE_FULL3039_BENCHMARK.json",
        ENG_DIR / "com-loop-clean" / "CTRATE_FULL3039_BENCHMARK.json",
    ]
    for path in candidates:
        data = load_json(path)
        if isinstance(data, dict) and (data.get("model_rows") or data.get("ct_rate") or data.get("milestones")):
            return data, rel_str(path)
    return None, None


def discover_distill_scaling_runs(ds_dir: pathlib.Path, teacher_ct: dict[str, float | None]) -> dict[str, Any]:
    """Read live telemetry plus any landed CoM-Fold-Scale and 3-axis scaling JSONs."""
    out: dict[str, Any] = {
        "telemetry": {
            "ingest_status": load_json(ds_dir / "ingest_status.json"),
            "matrix_queue": load_json(ds_dir / "matrix_queue.json"),
            "release": load_json(ds_dir / "release.json"),
            "ctrate_train": load_json(ds_dir / "ctrate_train.json"),
        },
        "com_fold_scale": {
            "ct_rate_1564": None,
            "nodule_3seed": None,
            "lung_3seed": None,
            "hepatic_f0": None,
            "hepatic_f1": None,
            "kits23_f0": None,
            "kits23_f1": None,
        },
        "axis1_data_scale": [],
        "axis2_distribution": [],
        "axis3_steps_extra": {},
        "loaded_files": [],
    }
    if not ds_dir.is_dir():
        return out

    skip_names = {
        "ingest_status.json",
        "matrix_queue.json",
        "release.json",
        "ctrate_train.json",
        "priority_total.json",
        "MASTER_TABLE_LIVE.json",
        "DISTILL_SCALING_MASTER_SUMMARY.json",
        "CTRATE_FULL3039_BENCHMARK.json",
        "ct3039.json",
    }

    def _delta_point(metrics: dict[str, float | None], ci95: dict[str, Any] | None = None) -> dict[str, Any]:
        zs_ref = teacher_ct.get("zs18_pct")
        lp_ref = teacher_ct.get("lp18_pct")
        c2r_ref = teacher_ct.get("ct_to_report_r10_pct")
        r2c_ref = teacher_ct.get("report_to_ct_r10_pct")
        return {
            **metrics,
            "delta_zs18_pp": None if (metrics["zs18_pct"] is None or zs_ref is None) else metrics["zs18_pct"] - zs_ref,
            "delta_lp18_pp": None if (metrics["lp18_pct"] is None or lp_ref is None) else metrics["lp18_pct"] - lp_ref,
            "delta_ct2r_pp": None if (metrics["ct_to_report_r10_pct"] is None or c2r_ref is None) else metrics["ct_to_report_r10_pct"] - c2r_ref,
            "delta_r2ct_pp": None if (metrics["report_to_ct_r10_pct"] is None or r2c_ref is None) else metrics["report_to_ct_r10_pct"] - r2c_ref,
            "ci95_pp": ci95,
        }

    # Structured axis files (if emitted directly)
    axis1_file = load_json(ds_dir / "axis1_data_scale.json")
    if isinstance(axis1_file, dict):
        out["loaded_files"].append(rel_str(ds_dir / "axis1_data_scale.json"))
        for pt in axis1_file.get("points", []):
            m = extract_ct_metrics(pt, axis1_file.get("units"))
            out["axis1_data_scale"].append({
                "label": pt.get("label") or f"N={pt.get('n_patients')}",
                "n_patients": pt.get("n_patients"),
                "arm": pt.get("arm", "CoM-Fold"),
                **_delta_point(m, pt.get("ci95_pp")),
            })

    axis2_file = load_json(ds_dir / "axis2_distribution.json")
    if isinstance(axis2_file, dict):
        out["loaded_files"].append(rel_str(ds_dir / "axis2_distribution.json"))
        for pt in axis2_file.get("points", []):
            m = extract_ct_metrics(pt, axis2_file.get("units"))
            out["axis2_distribution"].append({
                "regime": pt.get("regime") or pt.get("label"),
                "arm": pt.get("arm", "CoM-Fold"),
                **_delta_point(m, pt.get("ci95_pp")),
            })

    axis3_file = load_json(ds_dir / "axis3_steps.json")
    if isinstance(axis3_file, dict):
        out["loaded_files"].append(rel_str(ds_dir / "axis3_steps.json"))
        for series_name, pts in axis3_file.get("series", {}).items():
            out["axis3_steps_extra"][series_name] = [
                {"step": pt["step"], **_delta_point(extract_ct_metrics(pt, axis3_file.get("units")), pt.get("ci95_pp"))}
                for pt in pts
            ]

    # Individual release JSONs (e.g., H6_top_8000_s8000_ct1564.json, scale_N*_ct1564.json, dist_*_ct1564.json)
    lung_seed_scores: dict[str, dict[str, float]] = {}
    for path in sorted(ds_dir.glob("*.json")):
        if path.name in skip_names or path.name in {"axis1_data_scale.json", "axis2_distribution.json", "axis3_steps.json"}:
            continue
        data = load_json(path)
        if not isinstance(data, dict):
            continue
        out["loaded_files"].append(rel_str(path))
        stem = path.stem

        if stem.endswith("_ct1564"):
            m = extract_ct_metrics(data, data.get("units"))
            dp = _delta_point(m, data.get("ci95_pp"))
            if "H6_top_8000_s8000" in stem or stem == "CoM_Fold_Scale_ct1564":
                out["com_fold_scale"]["ct_rate_1564"] = dp
            m_step = re.search(r"^(H6_top_8000|CoM_Fold_Scale|RRT_SVD_Scale|SVD_LLM_3D_Scale)_s(\d+)_ct1564$", stem)
            if m_step:
                series_key, step_val = m_step.group(1), int(m_step.group(2))
                out["axis3_steps_extra"].setdefault(series_key, []).append({"step": step_val, **dp})
            m_scale = re.search(r"^scale_(?:N)?(\d+)(?:_([A-Za-z0-9_-]+))?_ct1564$", stem)
            if m_scale:
                out["axis1_data_scale"].append({
                    "label": f"N={m_scale.group(1)}",
                    "n_patients": int(m_scale.group(1)),
                    "arm": m_scale.group(2) or data.get("arm", "CoM-Fold"),
                    **dp,
                })
            m_dist = re.search(r"^dist_([A-Za-z0-9_-]+)_ct1564$", stem)
            if m_dist:
                out["axis2_distribution"].append({
                    "regime": m_dist.group(1),
                    "arm": data.get("arm", "CoM-Fold"),
                    **dp,
                })
        elif stem.endswith("_nodule"):
            if "H6_top_8000_s8000" in stem or stem == "CoM_Fold_Scale_nodule":
                out["com_fold_scale"]["nodule_3seed"] = extract_nodule_metrics(data)
        elif stem.startswith("Lung_f0_s") and stem.endswith("_scores"):
            m_s = re.search(r"s(\d+)_scores$", stem)
            if m_s and "mean_fg_dice" in data:
                lung_seed_scores[m_s.group(1)] = {
                    "dice_pct": to_pct(data.get("mean_fg_dice")),
                    "nsd_pct": to_pct(data.get("mean_fg_nsd")),
                }
        elif stem == "Hepatic_f0_s17_scores" and "mean_fg_dice" in data:
            out["com_fold_scale"]["hepatic_f0"] = {
                "dice_pct": to_pct(data.get("mean_fg_dice")),
                "nsd_pct": to_pct(data.get("mean_fg_nsd")),
            }
        elif stem == "Hepatic_f1_s17_scores" and "mean_fg_dice" in data:
            out["com_fold_scale"]["hepatic_f1"] = {
                "dice_pct": to_pct(data.get("mean_fg_dice")),
                "nsd_pct": to_pct(data.get("mean_fg_nsd")),
            }
        elif stem == "KiTS23_f0_s17_scores" and "mean_fg_dice" in data:
            out["com_fold_scale"]["kits23_f0"] = {
                "dice_pct": to_pct(data.get("mean_fg_dice")),
                "nsd_pct": to_pct(data.get("mean_fg_nsd")),
            }
        elif stem == "KiTS23_f1_s17_scores" and "mean_fg_dice" in data:
            out["com_fold_scale"]["kits23_f1"] = {
                "dice_pct": to_pct(data.get("mean_fg_dice")),
                "nsd_pct": to_pct(data.get("mean_fg_nsd")),
            }

    if lung_seed_scores:
        dices = [v["dice_pct"] for v in lung_seed_scores.values() if v["dice_pct"] is not None]
        nsds = [v["nsd_pct"] for v in lung_seed_scores.values() if v["nsd_pct"] is not None]
        out["com_fold_scale"]["lung_3seed"] = {
            "seeds": sorted(lung_seed_scores.keys(), key=int),
            "per_seed": lung_seed_scores,
            "dice_pct": sum(dices) / len(dices) if dices else None,
            "nsd_pct": sum(nsds) / len(nsds) if nsds else None,
        }

    for series_key in out["axis3_steps_extra"]:
        out["axis3_steps_extra"][series_key].sort(key=lambda r: r["step"])
    out["axis1_data_scale"].sort(key=lambda r: (r.get("n_patients") or 0))
    return out


def build_master_data() -> dict[str, Any]:
    sources_loaded: list[str] = []
    pending_sources: list[str] = []

    raw: dict[str, dict[str, Any] | None] = {}
    for key, path in SEALED_PATHS.items():
        obj = load_json(path)
        raw[key] = obj
        if obj is not None:
            sources_loaded.append(rel_str(path))
        else:
            pending_sources.append(rel_str(path))

    p01 = raw["p01_equal_budget"] or {}
    kits_f0 = raw["kits23_fold0"] or {}
    kits_f1 = raw["kits23_fold1"] or {}
    lung_ms = raw["lung_multiseed"] or {}
    hep_f0 = raw["hepatic_fold0"] or {}
    p14 = raw["p14_efficiency"] or {}
    p15b = raw["p15b_clip"] or {}
    p15c = raw["p15c_clip"] or {}
    col_scale = raw["colipri_scaling"] or {}
    nnf_pilot = raw["nnf_rrg_pilot"] or {}
    nnf_scale = raw["nnf_rrg_scaling"] or {}
    ct3039_dl = raw["ctrate_3039_dl"] or {}

    # Exact COLIPRI parameter counts from P1-4 and P0-1 JSONs
    p14_eager_rows = p14.get("rows", {}).get("eager", {})
    colipri_params: dict[str, int | None] = {
        "Official_CRM": p14_eager_rows.get("S0", {}).get("inference", {}).get("result", {}).get("encoder_parameters"),
        "H_6x2_clean": p14_eager_rows.get("H6", {}).get("inference", {}).get("result", {}).get("encoder_parameters"),
        "NonLoop_Pruned11_clean": p14_eager_rows.get("NonLoop_Pruned11", {}).get("inference", {}).get("result", {}).get("encoder_parameters"),
    }
    for arm, audit in p01.get("training_audit", {}).items():
        colipri_params[arm] = audit.get("encoder")
    colipri_params.setdefault("H_6x2_NoMem_StageB_clean", colipri_params.get("H_6x2_clean"))
    colipri_params.setdefault("CoM_Fold_Scale", colipri_params.get("H_6x2_clean"))

    # Backbone 1: COLIPRI CT-RATE 1,564 & NoduleMNIST3D
    ct_model_rows = p01.get("ct_rate", {}).get("model_rows", {})
    teacher_ct = extract_ct_metrics(ct_model_rows.get("Official_CRM", {}))
    nod_arms = p01.get("nodulemnist3d", {}).get("arms", {})

    p01c = discover_p01c(ENG_DIR / "com-loop-p01c")
    sources_loaded.extend(p01c["loaded_files"])

    ds = discover_distill_scaling_runs(OUT_DIR, teacher_ct)
    sources_loaded.extend(ds["loaded_files"])

    ct3039_data, ct3039_path = discover_ct3039()
    if ct3039_path:
        sources_loaded.append(ct3039_path)
    else:
        pending_sources.append("outputs/engineer/distill-scaling/CTRATE_FULL3039_BENCHMARK.json")

    colipri_ct1564_order = [
        ("Official_CRM", "Official Teacher (S0)", "sealed"),
        ("H_6x2_clean", "CoM-Fold (H_6x2, 658 pts, 500 st)", "sealed"),
        ("SharedLarge_6x2_clean", "SharedLarge (658 pts, 500 st)", "sealed"),
        ("NonLoop_Pruned11_clean", "NonLoop_Pruned11 (658 pts, 500 st)", "sealed"),
        ("Iso_CoM_6x2_clean", "Iso-CoM (H1=H2=I, 500 st)", "sealed"),
        ("RRT_SVD_6x2_clean", "RRT-SVD (ICLR'25, 500 st)", "sealed"),
        ("H_4x3_clean", "CoM-Fold H_4x3 (500 st)", "sealed"),
        ("H_6x2_NoMem_StageB_clean", "CoM-Fold NoMem-StageB (500 st)", "sealed"),
    ]
    ct1564_rows: list[dict[str, Any]] = []
    for arm_key, display, status in colipri_ct1564_order:
        ct_m = extract_ct_metrics(ct_model_rows[arm_key]) if arm_key in ct_model_rows else {
            "zs18_pct": None, "zs16_pct": None, "nodule_zs_pct": None,
            "lp18_pct": None, "ct_to_report_r10_pct": None, "report_to_ct_r10_pct": None,
        }
        nod_key = "Official_S0" if arm_key == "Official_CRM" else arm_key
        nod_m = extract_nodule_metrics(nod_arms[nod_key]) if nod_key in nod_arms else {
            "auroc_pct": None, "auprc_pct": None, "sens80_pct": None, "sens85_pct": None,
        }
        ct1564_rows.append({
            "arm": arm_key,
            "label": display,
            "status": status if arm_key in ct_model_rows else "pending",
            "encoder_params": colipri_params.get(arm_key),
            "ct_rate_1564": ct_m,
            "nodule_3seed": nod_m,
        })

    # Dynamic P0-1c rows (SVD_LLM_3D, RRT_SVD_tunedLR, etc.)
    p01c_expected = [
        ("SVD_LLM_3D_500", "SVD-LLM-3D (ICLR'25, P0-1c 500 st)"),
        ("RRT_SVD_tunedLR_500", "RRT-SVD tunedLR (P0-1c 500 st)"),
        ("RRT_SVD_tunedLR_2000", "RRT-SVD tunedLR (P0-1c 2000 st)"),
        ("NonLoop_Pruned11_fairLR_500", "NonLoop_Pruned11 fairLR (P0-1c 500 st)"),
        ("H_6x2_NoREPAIR_500", "CoM-Fold NoREPAIR (P0-1c 500 st)"),
    ]
    for arm_key, display in p01c_expected:
        ct_m = p01c["ct_rate_1564_rows"].get(arm_key)
        nod_m = p01c["nodule_3seed_rows"].get(arm_key)
        trace_info = p01c["training_traces"].get(arm_key)
        ct1564_rows.append({
            "arm": arm_key,
            "label": display,
            "status": "complete" if (ct_m or nod_m) else ("trained_eval_pending" if trace_info else "pending"),
            "encoder_params": (trace_info or {}).get("parameters") or colipri_params.get("H_6x2_clean"),
            "ct_rate_1564": ct_m or {
                "zs18_pct": None, "zs16_pct": None, "nodule_zs_pct": None,
                "lp18_pct": None, "ct_to_report_r10_pct": None, "report_to_ct_r10_pct": None,
            },
            "nodule_3seed": nod_m or {
                "auroc_pct": None, "auprc_pct": None, "sens80_pct": None, "sens85_pct": None,
            },
        })

    # Pre-registered CoM-Fold-Scale row
    cfs_ct = ds["com_fold_scale"]["ct_rate_1564"]
    cfs_nod = ds["com_fold_scale"]["nodule_3seed"]
    ct1564_rows.append({
        "arm": "CoM_Fold_Scale",
        "label": "CoM-Fold-Scale (Max-Balanced, 8000 st)",
        "status": "complete" if (cfs_ct and cfs_nod) else ("partial" if (cfs_ct or cfs_nod) else "pending"),
        "encoder_params": colipri_params.get("H_6x2_clean"),
        "ct_rate_1564": cfs_ct or {
            "zs18_pct": None, "zs16_pct": None, "nodule_zs_pct": None,
            "lp18_pct": None, "ct_to_report_r10_pct": None, "report_to_ct_r10_pct": None,
        },
        "nodule_3seed": cfs_nod or {
            "auroc_pct": None, "auprc_pct": None, "sens80_pct": None, "sens85_pct": None,
        },
    })

    # Strictly separated CT-RATE 3,039 cohort
    ct3039_rows: list[dict[str, Any]] = []
    if ct3039_data:
        model_rows_3039 = (
            ct3039_data.get("ct_rate", {}).get("model_rows")
            or ct3039_data.get("model_rows")
            or ct3039_data.get("milestones")
            or {}
        )
        for arm_key, row in model_rows_3039.items():
            ct3039_rows.append({
                "arm": arm_key,
                "status": "complete",
                "metrics": extract_ct_metrics(row, ct3039_data.get("units")),
            })

    ct3039_section = {
        "cohort": "CT-RATE valid_fixed (3,039 official volumes; strictly separated from RadGenome 1,564)",
        "status": "complete" if ct3039_rows else "pending",
        "download_progress": {
            "verified_volumes": ct3039_dl.get("sha256_verified_files"),
            "expected_volumes": ct3039_dl.get("expected_volumes"),
            "download_status": ct3039_dl.get("status"),
            "updated_utc": ct3039_dl.get("updated_utc"),
        } if ct3039_dl else None,
        "rows": ct3039_rows,
    }

    # Dense 3D Segmentation (Native 150ep, official_8view)
    kits_f0_arms = kits_f0.get("views", {}).get("official_8view", {}).get("arms", {})
    kits_f1_arms = kits_f1.get("views", {}).get("official_8view", {}).get("arms", {})
    hep_f0_arms = hep_f0.get("views", {}).get("official_8view", {}).get("arms", {})

    def _seg_row(arm_data: dict[str, Any] | None) -> dict[str, Any] | None:
        if not arm_data:
            return None
        regs = arm_data.get("regions", {})
        return {
            "n_cases": arm_data.get("n"),
            "mean_fg_dice_pct": to_pct(arm_data.get("mean_fg_dice"), "fraction"),
            "mean_fg_nsd_pct": to_pct(arm_data.get("mean_fg_nsd"), "fraction"),
            "tumor_dice_pct": to_pct(regs.get("tumor", {}).get("dice"), "fraction") if "tumor" in regs else None,
            "missed_masses": regs.get("masses", {}).get("missed_positive_cases") if "masses" in regs else None,
            "missed_tumor": regs.get("tumor", {}).get("missed_positive_cases") if "tumor" in regs else None,
        }

    kits_f0_s0 = _seg_row(kits_f0_arms.get("S0"))
    kits_f0_h6 = _seg_row(kits_f0_arms.get("H_6x2_clean"))
    kits_f1_s0 = _seg_row(kits_f1_arms.get("S0_fold1"))
    kits_f1_h6 = _seg_row(kits_f1_arms.get("H_6x2_fold1_clean"))

    def _avg2(a: float | None, b: float | None) -> float | None:
        return None if (a is None or b is None) else (a + b) / 2.0

    lung_three = lung_ms.get("three_seed", {})
    lung_per_seed: dict[str, dict[str, dict[str, float | None]]] = {}
    for seed_str, sdata in lung_ms.get("per_seed", {}).items():
        lung_per_seed[seed_str] = {}
        for arm_k, adata in sdata.get("arms", {}).items():
            lung_per_seed[seed_str][arm_k] = {
                "dice_pct": to_pct(adata.get("mean_fg_dice"), "fraction"),
                "nsd_pct": to_pct(adata.get("mean_fg_nsd"), "fraction"),
            }

    dense_seg = {
        "protocol": "Native 150 epochs, official 8-view mirror TTA",
        "kits23_fold0_n98": {
            arm: _seg_row(kits_f0_arms.get(arm))
            for arm in ("S0", "H_6x2_clean", "SharedLarge_6x2_clean", "RRT_SVD_6x2_clean")
        },
        "kits23_fold1_n98": {
            "S0": kits_f1_s0,
            "H_6x2_clean": kits_f1_h6,
            "SharedLarge_6x2_clean": None,
            "RRT_SVD_6x2_clean": None,
        },
        "kits23_2fold_mean_n196": {
            "S0": {
                "mean_fg_dice_pct": _avg2(kits_f0_s0["mean_fg_dice_pct"], kits_f1_s0["mean_fg_dice_pct"]) if (kits_f0_s0 and kits_f1_s0) else None,
                "mean_fg_nsd_pct": _avg2(kits_f0_s0["mean_fg_nsd_pct"], kits_f1_s0["mean_fg_nsd_pct"]) if (kits_f0_s0 and kits_f1_s0) else None,
            },
            "H_6x2_clean": {
                "mean_fg_dice_pct": _avg2(kits_f0_h6["mean_fg_dice_pct"], kits_f1_h6["mean_fg_dice_pct"]) if (kits_f0_h6 and kits_f1_h6) else None,
                "mean_fg_nsd_pct": _avg2(kits_f0_h6["mean_fg_nsd_pct"], kits_f1_h6["mean_fg_nsd_pct"]) if (kits_f0_h6 and kits_f1_h6) else None,
            },
        },
        "lung_fold0_3seed_n13": {
            "seeds": lung_ms.get("seeds"),
            "S0": {
                "mean_fg_dice_pct": lung_three.get("dice", {}).get("mean_pct", {}).get("S0"),
                "mean_fg_nsd_pct": lung_three.get("nsd", {}).get("mean_pct", {}).get("S0"),
            },
            "H_6x2_clean": {
                "mean_fg_dice_pct": lung_three.get("dice", {}).get("mean_pct", {}).get("H_6x2_clean"),
                "mean_fg_nsd_pct": lung_three.get("nsd", {}).get("mean_pct", {}).get("H_6x2_clean"),
                "delta_dice_pp": lung_three.get("dice", {}).get("mean_delta_pp"),
                "delta_dice_ci95_pp": lung_three.get("dice", {}).get("ci95_pp"),
                "delta_nsd_pp": lung_three.get("nsd", {}).get("mean_delta_pp"),
                "delta_nsd_ci95_pp": lung_three.get("nsd", {}).get("ci95_pp"),
            },
            "per_seed": lung_per_seed,
        },
        "hepatic_fold0_n61": {
            "S0": _seg_row(hep_f0_arms.get("S0")),
            "H_6x2_clean": _seg_row(hep_f0_arms.get("H_6x2_clean")),
        },
        "hepatic_fold1": {"status": "pending"},
        "com_fold_scale": {
            "kits23_f0": ds["com_fold_scale"]["kits23_f0"],
            "kits23_f1": ds["com_fold_scale"]["kits23_f1"],
            "lung_3seed": ds["com_fold_scale"]["lung_3seed"],
            "hepatic_f0": ds["com_fold_scale"]["hepatic_f0"],
            "hepatic_f1": ds["com_fold_scale"]["hepatic_f1"],
        },
    }

    # P1-4 D0 Efficiency
    p14_summary: dict[str, list[dict[str, Any]]] = {"eager": [], "compile": []}
    for mode in ("eager", "compile"):
        mode_map = p14.get("summary", {}).get(mode, {})
        for arm in p14.get("arms", []):
            row = mode_map.get(arm)
            if not row:
                continue
            enc_p = p14.get("rows", {}).get(mode, {}).get(arm, {}).get("inference", {}).get("result", {}).get("encoder_parameters")
            m_metrics = row.get("metrics") or {}
            p14_summary[mode].append({
                "arm": arm,
                "encoder_params": enc_p,
                "b1_p50_ms": row.get("b1_ms", {}).get("p50"),
                "b4_p50_ms": row.get("b4_ms", {}).get("p50"),
                "adamw_p50_ms": row.get("adamw_ms", {}).get("p50"),
                "adamw_peak_mib": row.get("adamw_peak_mib"),
                "lung13_e2e_s": row["lung13_ms"] / 1000.0 if row.get("lung13_ms") is not None else None,
                "lung_peak_mib": row.get("lung_peak_mib"),
                "lung13_dice_pct": to_pct(m_metrics.get("mean_fg_dice"), "fraction") if m_metrics else None,
            })

    # Backbone 2: nnFoundationViT 40L (551M -> 356M)
    nnf_pilot_cos = nnf_pilot.get("teacher_cosines", {})
    nnf_pilot_rrg = nnf_pilot.get("rrg", {})
    nnf_scale_cos = nnf_scale.get("teacher_cosines", {})
    nnf_scale_rrg = nnf_scale.get("rrg", {})

    teacher_nnf_params = None
    compressed_nnf_params = None
    for v in list(nnf_pilot_cos.values()) + list(nnf_scale_cos.values()):
        teacher_nnf_params = teacher_nnf_params or v.get("teacher_parameters")
        compressed_nnf_params = compressed_nnf_params or v.get("physical_parameters")

    def _nnf_row(rrg_key: str, cos_key: str | None, rrg_dict: dict[str, Any], cos_dict: dict[str, Any], label: str, params: int | None) -> dict[str, Any]:
        r = rrg_dict.get(rrg_key)
        c = cos_dict.get(cos_key) if cos_key else None
        tc = (c or {}).get("teacher_cosine", {})
        return {
            "key": rrg_key,
            "label": label,
            "status": "complete" if r else ("cosine_only_rrg_pending" if c else "pending"),
            "params": params,
            "token_cos": tc.get("token"),
            "pooled_cos": tc.get("pooled"),
            "rouge_l": r.get("rouge_l") if r else None,
            "bleu4": r.get("bleu4") if r else None,
            "clinical_f1": r.get("clinical_keyword_f1") if r else None,
            "n_patients": r.get("n") if r else None,
        }

    nnf_n32_rows = [
        _nnf_row("rrg_Official_0_32", None, nnf_pilot_rrg, nnf_pilot_cos, "Official Teacher (40L)", teacher_nnf_params),
        _nnf_row("rrg_CoM_0_32", "nn_CoM_0", nnf_pilot_rrg, nnf_pilot_cos, "CoM-Fold (step 0)", compressed_nnf_params),
        _nnf_row("rrg_CoM_500_32", "nn_CoM_500", nnf_pilot_rrg, nnf_pilot_cos, "CoM-Fold (step 500)", compressed_nnf_params),
        _nnf_row("rrg_RRT_0_32", "nn_RRT_0", nnf_pilot_rrg, nnf_pilot_cos, "RRT-SVD (step 0)", compressed_nnf_params),
        _nnf_row("rrg_RRT_500_32", "nn_RRT_500", nnf_pilot_rrg, nnf_pilot_cos, "RRT-SVD (step 500)", compressed_nnf_params),
    ]
    nnf_n64_rows = [
        _nnf_row("rrg_Official_0_64", None, nnf_scale_rrg, nnf_scale_cos, "Official Teacher (40L)", teacher_nnf_params),
        _nnf_row("rrg_CoM_1500_64", "nn_CoM_1500", nnf_scale_rrg, nnf_scale_cos, "CoM-Fold (step 1500)", compressed_nnf_params),
        _nnf_row("rrg_RRT_1500_64", "nn_RRT_1500", nnf_scale_rrg, nnf_scale_cos, "RRT-SVD (step 1500)", compressed_nnf_params),
    ]
    # Include any additional future milestones added to nnf_rrg_scaling.json
    seen_n64 = {r["key"] for r in nnf_n64_rows}
    for rrg_key, rdata in sorted(nnf_scale_rrg.items()):
        if rrg_key not in seen_n64:
            arm = rdata.get("arm", "Model")
            step = rdata.get("step", "?")
            cos_k = f"nn_{arm}_{step}"
            nnf_n64_rows.append(
                _nnf_row(rrg_key, cos_k, nnf_scale_rrg, nnf_scale_cos, f"{arm} (step {step})", compressed_nnf_params)
            )

    # Backbone 3: CLIP ViT-B/16 (86.19M -> 55.97M)
    clip_teacher_params = p15b.get("unit_tests", {}).get("teacher_visual_parameters")
    clip_p15c_params: dict[str, int | None] = {}
    for arm_k, tdata in p15c.get("training", {}).items():
        tr = tdata.get("trace", [])
        if tr:
            clip_p15c_params[arm_k] = tr[0].get("parameters")
    clip_loop_params = clip_p15c_params.get("RRT_SVD_CLIP_tunedLR_500") or clip_p15c_params.get("SVD_LLM_CLIP_500")

    p15b_metrics = p15b.get("metrics", {})
    p15c_metrics = p15c.get("metrics", {})
    clip_specs = [
        ("Official_CLIP_ViT_B16_raw", "Official Teacher (ViT-B/16)", p15b_metrics, clip_teacher_params, "P1-5b"),
        ("CoM_Fold_CLIP_500", "CoM-Fold (500 st)", p15c_metrics, clip_loop_params, "P1-5b/c"),
        ("SharedFactor_CLIP_500", "SharedFactor (500 st)", p15b_metrics, clip_loop_params, "P1-5b"),
        ("SVD_LLM_CLIP_500", "SVD-LLM (500 st, non-loop)", p15c_metrics, clip_p15c_params.get("SVD_LLM_CLIP_500"), "P1-5c"),
        ("NonLoop_Pruned_CLIP_500", "NonLoop_Pruned (500 st)", p15c_metrics, clip_p15c_params.get("NonLoop_Pruned_CLIP_500"), "P1-5c"),
        ("RRT_SVD_CLIP_500", "RRT-SVD (500 st, base LR)", p15b_metrics, clip_loop_params, "P1-5b"),
        ("RRT_SVD_CLIP_tunedLR_500", "RRT-SVD (500 st, 3x LR)", p15c_metrics, clip_p15c_params.get("RRT_SVD_CLIP_tunedLR_500"), "P1-5c"),
        ("RRT_SVD_CLIP_tunedLR_2000", "RRT-SVD (2000 st, 3x LR)", p15c_metrics, clip_p15c_params.get("RRT_SVD_CLIP_tunedLR_2000"), "P1-5c"),
    ]
    clip_rows: list[dict[str, Any]] = []
    for arm_key, label, src_map, params, suite in clip_specs:
        m = src_map.get(arm_key)
        if not m:
            continue
        clip_rows.append({
            "arm": arm_key,
            "label": label,
            "suite": suite,
            "visual_params": params,
            "cifar_top1_pct": m.get("cifar_top1", {}).get("pct"),
            "cifar_top5_pct": m.get("cifar_top5", {}).get("pct"),
            "flickr_i2t_r1_pct": m.get("flickr_i2t_R1", {}).get("pct"),
            "flickr_i2t_r10_pct": m.get("flickr_i2t_R10", {}).get("pct"),
            "flickr_t2i_r1_pct": m.get("flickr_t2i_R1", {}).get("pct"),
            "flickr_t2i_r10_pct": m.get("flickr_t2i_R10", {}).get("pct"),
        })

    # Panel C: Distillation Steps (live real data from colipri_scaling.json + any extra landed series)
    step_series: dict[str, list[dict[str, Any]]] = {}
    col_units = col_scale.get("units", "fraction")
    zs_ref = teacher_ct.get("zs18_pct")
    lp_ref = teacher_ct.get("lp18_pct")
    c2r_ref = teacher_ct.get("ct_to_report_r10_pct")
    r2c_ref = teacher_ct.get("report_to_ct_r10_pct")

    for _, ms in col_scale.get("milestones", {}).items():
        arm = ms.get("arm", "unknown")
        series_name = "CoM-Fold (Legacy-658)" if arm == "H_6x2_clean" else ("RRT-SVD (Legacy-658)" if arm == "RRT_SVD_6x2_clean" else arm)
        m = extract_ct_metrics(ms, col_units)
        step_series.setdefault(series_name, []).append({
            "step": int(ms["step"]),
            "holdout_cos": ms.get("holdout_cos"),
            **m,
            "delta_zs18_pp": None if (m["zs18_pct"] is None or zs_ref is None) else m["zs18_pct"] - zs_ref,
            "delta_lp18_pp": None if (m["lp18_pct"] is None or lp_ref is None) else m["lp18_pct"] - lp_ref,
            "delta_ct2r_pp": None if (m["ct_to_report_r10_pct"] is None or c2r_ref is None) else m["ct_to_report_r10_pct"] - c2r_ref,
            "delta_r2ct_pp": None if (m["report_to_ct_r10_pct"] is None or r2c_ref is None) else m["report_to_ct_r10_pct"] - r2c_ref,
        })
    for k in step_series:
        step_series[k].sort(key=lambda r: r["step"])
    for extra_k, extra_pts in ds["axis3_steps_extra"].items():
        step_series[extra_k] = extra_pts

    ingest = ds["telemetry"]["ingest_status"] or {}
    scaling_panels = {
        "teacher_reference_ct_rate_1564": teacher_ct,
        "panel_a_data_scale": {
            "status": "complete" if ds["axis1_data_scale"] else "pending",
            "planned_ticks": [500, 1000, 1500, 2000, 3000],
            "fixed_steps": 2000,
            "live_active_pool": ingest.get("active_ready"),
            "points": ds["axis1_data_scale"],
        },
        "panel_b_distribution_match": {
            "status": "complete" if ds["axis2_distribution"] else "pending",
            "planned_regimes": ["Dist-AbdHeavy", "Dist-Balanced", "Dist-ChestEnriched", "Dist-CTRATE-Chest"],
            "fixed_n": 1000,
            "fixed_steps": 2000,
            "points": ds["axis2_distribution"],
        },
        "panel_c_distillation_steps": {
            "status": "live" if step_series else "pending",
            "planned_max_step": 8000,
            "series": step_series,
        },
    }

    return {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "cohorts_policy": "CT-RATE 1,564 RadGenome and CT-RATE 3,039 valid_fixed are strictly separated in all tables and charts.",
        "sources_loaded": sorted(set(sources_loaded)),
        "pending_sources": sorted(set(pending_sources)),
        "backbone_1_colipri": {
            "teacher_encoder_params": colipri_params.get("Official_CRM"),
            "com_fold_encoder_params": colipri_params.get("H_6x2_clean"),
            "ct_rate_1564_and_nodule": ct1564_rows,
            "ct_rate_3039": ct3039_section,
            "dense_3d_segmentation_150ep_8view": dense_seg,
            "p1_4_d0_efficiency": p14_summary,
        },
        "backbone_2_nnfoundationvit": {
            "teacher_params": teacher_nnf_params,
            "compressed_params": compressed_nnf_params,
            "rrg_n32_pilot": nnf_n32_rows,
            "rrg_n64_scaling": nnf_n64_rows,
        },
        "backbone_3_clip_vit_b16": {
            "teacher_visual_params": clip_teacher_params,
            "compressed_visual_params": clip_loop_params,
            "rows": clip_rows,
        },
        "scaling_panels": scaling_panels,
        "live_telemetry": {
            "distill_scaling_active_ready": ingest.get("active_ready"),
            "distill_scaling_disk_free_gib": ingest.get("disk_free_gib"),
            "matrix_queue_status": (ds["telemetry"]["matrix_queue"] or {}).get("status"),
            "matrix_queue_priority": (ds["telemetry"]["matrix_queue"] or {}).get("priority"),
            "release_pending": (ds["telemetry"]["release"] or {}).get("pending"),
            "p01c_queue_status": (p01c["queue"] or {}).get("status"),
        },
    }


def render_markdown(master: dict[str, Any]) -> str:
    b1 = master["backbone_1_colipri"]
    b2 = master["backbone_2_nnfoundationvit"]
    b3 = master["backbone_3_clip_vit_b16"]
    t_enc = b1["teacher_encoder_params"]
    lines: list[str] = [
        "# Distillation Scaling & Cross-Backbone Master Table (Live JSON-Driven)",
        "",
        f"- Generated UTC: `{master['generated_utc']}`",
        f"- Policy: {master['cohorts_policy']}",
        f"- Sources loaded: `{len(master['sources_loaded'])}` JSON files",
        "",
        "## Table 1A. COLIPRI 3D (144.09M -> 96.67M) — CT-RATE 1,564 RadGenome & NoduleMNIST3D (3-Seed)",
        "",
        "| Model / Arm | Params (Delta) | Status | ZS18 (%) | ZS16 (%) | Nodule ZS (%) | LP18 (%) | CT->R R@10 (%) | R->CT R@10 (%) | Nod AUROC (%) | Nod AUPRC (%) | Nod Sens@80 (%) | Nod Sens@85 (%) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in b1["ct_rate_1564_and_nodule"]:
        ct = r["ct_rate_1564"]
        nd = r["nodule_3seed"]
        p_str = f"{fmt_m(r['encoder_params'])} ({fmt_delta_pct(r['encoder_params'], t_enc)})"
        lines.append(
            f"| {r['label']} | {p_str} | {r['status']} "
            f"| {fmt_num(ct['zs18_pct'])} | {fmt_num(ct['zs16_pct'])} | {fmt_num(ct['nodule_zs_pct'])} "
            f"| {fmt_num(ct['lp18_pct'])} | {fmt_num(ct['ct_to_report_r10_pct'])} | {fmt_num(ct['report_to_ct_r10_pct'])} "
            f"| {fmt_num(nd['auroc_pct'])} | {fmt_num(nd['auprc_pct'])} | {fmt_num(nd['sens80_pct'])} | {fmt_num(nd['sens85_pct'])} |"
        )

    # Table 1B: CT-RATE 3,039
    ct3039 = b1["ct_rate_3039"]
    lines.extend([
        "",
        "## Table 1B. COLIPRI 3D — CT-RATE 3,039 Official `valid_fixed` (Strictly Separated Cohort)",
        "",
    ])
    if ct3039["rows"]:
        lines.extend([
            "| Model / Arm | Status | ZS18 (%) | ZS16 (%) | Nodule ZS (%) | LP18 (%) | CT->R R@10 (%) | R->CT R@10 (%) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in ct3039["rows"]:
            m = r["metrics"]
            lines.append(
                f"| {r['arm']} | {r['status']} | {fmt_num(m['zs18_pct'])} | {fmt_num(m['zs16_pct'])} "
                f"| {fmt_num(m['nodule_zs_pct'])} | {fmt_num(m['lp18_pct'])} "
                f"| {fmt_num(m['ct_to_report_r10_pct'])} | {fmt_num(m['report_to_ct_r10_pct'])} |"
            )
    else:
        dl = ct3039.get("download_progress") or {}
        dl_txt = (
            f"download `{dl.get('verified_volumes')}/{dl.get('expected_volumes')}` volumes (`{dl.get('download_status')}`)"
            if dl.get("verified_volumes") is not None
            else "awaiting evaluation JSON"
        )
        lines.extend([
            "| Cohort | Status | Progress |",
            "| :--- | :--- | :--- |",
            f"| CT-RATE `valid_fixed` (3,039 volumes) | pending | {dl_txt} |",
        ])

    # Table 1C: Dense 3D Segmentation
    seg = b1["dense_3d_segmentation_150ep_8view"]
    lines.extend([
        "",
        "## Table 1C. COLIPRI 3D — Native 150ep 8-View 3D Dense Segmentation",
        "",
        "| Model / Arm | KiTS23 F0 Dice / NSD (%) | KiTS23 F1 Dice / NSD (%) | KiTS23 2-Fold Mean Dice / NSD (%) | MSD Lung 3-Seed Dice / NSD (%) | Hepatic F0 Dice / NSD (%) | Hepatic F1 Dice / NSD (%) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    def _pair(d: dict[str, Any] | None, dk: str = "mean_fg_dice_pct", nk: str = "mean_fg_nsd_pct") -> str:
        if not d or d.get(dk) is None:
            return "pending"
        return f"{fmt_num(d.get(dk))} / {fmt_num(d.get(nk))}"

    seg_rows = [
        (
            "Official Teacher (S0)",
            _pair(seg["kits23_fold0_n98"].get("S0")),
            _pair(seg["kits23_fold1_n98"].get("S0")),
            _pair(seg["kits23_2fold_mean_n196"].get("S0")),
            _pair(seg["lung_fold0_3seed_n13"].get("S0")),
            _pair(seg["hepatic_fold0_n61"].get("S0")),
            "pending",
        ),
        (
            "CoM-Fold (H_6x2, 658 pts)",
            _pair(seg["kits23_fold0_n98"].get("H_6x2_clean")),
            _pair(seg["kits23_fold1_n98"].get("H_6x2_clean")),
            _pair(seg["kits23_2fold_mean_n196"].get("H_6x2_clean")),
            _pair(seg["lung_fold0_3seed_n13"].get("H_6x2_clean")),
            _pair(seg["hepatic_fold0_n61"].get("H_6x2_clean")),
            "pending",
        ),
        (
            "SharedLarge (658 pts)",
            _pair(seg["kits23_fold0_n98"].get("SharedLarge_6x2_clean")),
            _pair(seg["kits23_fold1_n98"].get("SharedLarge_6x2_clean")),
            "pending",
            "pending",
            "pending",
            "pending",
        ),
        (
            "RRT-SVD (658 pts)",
            _pair(seg["kits23_fold0_n98"].get("RRT_SVD_6x2_clean")),
            _pair(seg["kits23_fold1_n98"].get("RRT_SVD_6x2_clean")),
            "pending",
            "pending",
            "pending",
            "pending",
        ),
        (
            "CoM-Fold-Scale (Max-Balanced, 8000 st)",
            _pair(seg["com_fold_scale"].get("kits23_f0"), "dice_pct", "nsd_pct"),
            _pair(seg["com_fold_scale"].get("kits23_f1"), "dice_pct", "nsd_pct"),
            "pending",
            _pair(seg["com_fold_scale"].get("lung_3seed"), "dice_pct", "nsd_pct"),
            _pair(seg["com_fold_scale"].get("hepatic_f0"), "dice_pct", "nsd_pct"),
            _pair(seg["com_fold_scale"].get("hepatic_f1"), "dice_pct", "nsd_pct"),
        ),
    ]
    for row in seg_rows:
        lines.append(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} | {row[6]} |")

    # Table 1D: P1-4 D0 Efficiency
    lines.extend([
        "",
        "## Table 1D. P1-4 D0 Exclusive End-to-End Efficiency (`A6000s GPU 1`)",
        "",
        "| Mode | Arm | Encoder Params | B1 p50 (ms) | B4 p50 (ms) | AdamW p50 (ms) | AdamW Peak (MiB) | Lung-13 E2E (s) | Lung Peak (MiB) | Lung-13 Dice (%) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for mode in ("eager", "compile"):
        for r in b1["p1_4_d0_efficiency"][mode]:
            lines.append(
                f"| {mode} | {r['arm']} | {fmt_m(r['encoder_params'])} "
                f"| {fmt_num(r['b1_p50_ms'])} | {fmt_num(r['b4_p50_ms'])} | {fmt_num(r['adamw_p50_ms'])} "
                f"| {fmt_num(r['adamw_peak_mib'], 1)} | {fmt_num(r['lung13_e2e_s'])} "
                f"| {fmt_num(r['lung_peak_mib'], 1)} | {fmt_num(r['lung13_dice_pct']) if r['lung13_dice_pct'] is not None else '—'} |"
            )

    # Table 2: nnFoundationViT 40L
    t_nnf = b2["teacher_params"]
    lines.extend([
        "",
        "## Table 2. nnFoundationViT 40L (551.36M -> 356.32M) — Frozen-LLM Radiology Report Generation",
        "",
        "| Cohort | Model / Milestone | Params (Delta) | Status | Token Cos | Pooled Cos | ROUGE-L (%) | BLEU-4 (%) | Clinical F1 (%) |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cohort_lbl, rows in (("N=32 Pilot", b2["rrg_n32_pilot"]), ("N=64 Scaling", b2["rrg_n64_scaling"])):
        for r in rows:
            p_str = f"{fmt_m(r['params'])} ({fmt_delta_pct(r['params'], t_nnf)})"
            tc = f"{r['token_cos']:.5f}" if r["token_cos"] is not None else "—"
            pc = f"{r['pooled_cos']:.5f}" if r["pooled_cos"] is not None else "—"
            lines.append(
                f"| {cohort_lbl} | {r['label']} | {p_str} | {r['status']} "
                f"| {tc} | {pc} "
                f"| {fmt_num(to_pct(r['rouge_l'], 'fraction'))} | {fmt_num(to_pct(r['bleu4'], 'fraction'))} "
                f"| {fmt_num(to_pct(r['clinical_f1'], 'fraction'))} |"
            )

    # Table 3: CLIP ViT-B/16
    t_clip = b3["teacher_visual_params"]
    lines.extend([
        "",
        "## Table 3. CLIP ViT-B/16 (86.19M -> 55.97M) — Multi-Domain 2D Zero-Shot & Retrieval",
        "",
        "| Model / Arm | Suite | Visual Params (Delta) | CIFAR-100 Top-1 (%) | CIFAR-100 Top-5 (%) | Flickr I2T R@1 (%) | Flickr I2T R@10 (%) | Flickr T2I R@1 (%) | Flickr T2I R@10 (%) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in b3["rows"]:
        p_str = f"{fmt_m(r['visual_params'])} ({fmt_delta_pct(r['visual_params'], t_clip)})"
        lines.append(
            f"| {r['label']} | {r['suite']} | {p_str} "
            f"| {fmt_num(r['cifar_top1_pct'])} | {fmt_num(r['cifar_top5_pct'])} "
            f"| {fmt_num(r['flickr_i2t_r1_pct'])} | {fmt_num(r['flickr_i2t_r10_pct'])} "
            f"| {fmt_num(r['flickr_t2i_r1_pct'])} | {fmt_num(r['flickr_t2i_r10_pct'])} |"
        )

    # Panel C Step-Scaling Summary Table
    pc = master["scaling_panels"]["panel_c_distillation_steps"]
    lines.extend([
        "",
        "## Table 4. COLIPRI Distillation Step Scaling (CT-RATE 1,564, Delta vs Official Teacher)",
        "",
        "| Series | Step | Holdout Cos | ZS18 (%) | Delta ZS18 (pp) | LP18 (%) | Delta LP18 (pp) | CT->R R@10 (%) | R->CT R@10 (%) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for sname, pts in pc["series"].items():
        for pt in pts:
            hc = f"{pt['holdout_cos']:.5f}" if pt.get("holdout_cos") is not None else "—"
            lines.append(
                f"| {sname} | {pt['step']} | {hc} "
                f"| {fmt_num(pt['zs18_pct'])} | {fmt_num(pt['delta_zs18_pp'], 2, signed=True)} "
                f"| {fmt_num(pt['lp18_pct'])} | {fmt_num(pt['delta_lp18_pp'], 2, signed=True)} "
                f"| {fmt_num(pt['ct_to_report_r10_pct'])} | {fmt_num(pt['report_to_ct_r10_pct'])} |"
            )

    tel = master["live_telemetry"]
    lines.extend([
        "",
        "## Pipeline Readiness Snapshot",
        "",
        f"- Multi-source pool `active_ready`: `{tel.get('distill_scaling_active_ready')}` volumes (`{tel.get('distill_scaling_disk_free_gib')}` GiB free on `4090s`)",
        f"- Scaling queue (`matrix_queue.json`): status=`{tel.get('matrix_queue_status')}`, priority=`{tel.get('matrix_queue_priority')}`",
        f"- `P0-1c` queue (`queue_4090s.json`): status=`{tel.get('p01c_queue_status')}`",
        f"- Release pending items (`release.json`): `{len(tel.get('release_pending') or [])}`",
        "",
    ])
    return "\n".join(lines)


def render_figure_matplotlib(master: dict[str, Any], png_path: pathlib.Path, pdf_path: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    panels = master["scaling_panels"]
    pa = panels["panel_a_data_scale"]
    pb = panels["panel_b_distribution_match"]
    pc = panels["panel_c_distillation_steps"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=300)
    palette = {
        "CoM-Fold (Legacy-658)": "#1f77b4",
        "RRT-SVD (Legacy-658)": "#d62728",
        "H6_top_8000": "#2ca02c",
        "CoM_Fold_Scale": "#2ca02c",
        "SVD_LLM_3D_Scale": "#9467bd",
    }

    # Panel A: Data Scale
    ax = axes[0]
    ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.2, label="Official Teacher (Δ = 0.0 pp)")
    if pa["points"]:
        xs = [p["n_patients"] for p in pa["points"]]
        ys_zs = [p["delta_zs18_pp"] for p in pa["points"]]
        ys_lp = [p["delta_lp18_pp"] for p in pa["points"]]
        ax.plot(xs, ys_zs, "-o", color="#1f77b4", linewidth=2.0, markersize=6, label="CoM-Fold ZS18")
        ax.plot(xs, ys_lp, "--s", color="#1f77b4", linewidth=1.6, markersize=5, alpha=0.8, label="CoM-Fold LP18")
        ax.set_xticks(xs)
    else:
        ticks = pa["planned_ticks"]
        ax.set_xlim(300, 3200)
        ax.set_ylim(-2.2, 1.0)
        ax.set_xticks(ticks)
        ax.set_xticklabels(["500", "1,000", "1,500", "Max-P1", "Ph-2"])
        ax.axvspan(350, 3150, color="#f4f6f8", alpha=0.6, zorder=0)
        ax.text(
            0.5, 0.42,
            f"Pending Data Scale JSONs\n(Fixed Balanced Ratio, S={pa['fixed_steps']:,} steps)\n"
            f"Live pool ready: {pa.get('live_active_pool') or 0} CTs",
            transform=ax.transAxes, ha="center", va="center", fontsize=8.8,
            color="#555555", bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#cccccc"},
        )
    ax.set_title("Panel A: Data Scale (Fixed S = 2,000)")
    ax.set_xlabel("Unique Unlabeled CT Patients (N)")
    ax.set_ylabel("Δ vs Official Teacher (pp, CT-RATE 1,564)")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True)

    # Panel B: Distribution Match
    ax = axes[1]
    ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.2, label="Official Teacher (Δ = 0.0 pp)")
    if pb["points"]:
        regs = [p["regime"] for p in pb["points"]]
        x_idx = list(range(len(regs)))
        w = 0.34
        ax.bar([i - w / 2 for i in x_idx], [p["delta_zs18_pp"] or 0.0 for p in pb["points"]], width=w, color="#1f77b4", label="ZS18 Δ")
        ax.bar([i + w / 2 for i in x_idx], [p["delta_lp18_pp"] or 0.0 for p in pb["points"]], width=w, color="#ff7f0e", label="LP18 Δ")
        ax.set_xticks(x_idx)
        ax.set_xticklabels(regs, rotation=15, ha="right")
    else:
        regs = ["AbdHeavy", "Balanced", "ChestEnr.", "CTRATE-Ch."]
        ax.set_xlim(-0.6, len(regs) - 0.4)
        ax.set_ylim(-2.2, 1.0)
        ax.set_xticks(range(len(regs)))
        ax.set_xticklabels(regs)
        ax.axvspan(-0.55, len(regs) - 0.45, color="#f4f6f8", alpha=0.6, zorder=0)
        ax.text(
            0.5, 0.42,
            f"Pending Distribution Match JSONs\n(Fixed N={pb['fixed_n']:,}, S={pb['fixed_steps']:,} steps)",
            transform=ax.transAxes, ha="center", va="center", fontsize=8.8,
            color="#555555", bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#cccccc"},
        )
    ax.set_title("Panel B: Distribution Match (Fixed N = 1,000)")
    ax.set_xlabel("Unlabeled Domain Composition")
    ax.set_ylabel("Δ vs Official Teacher (pp)")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True)

    # Panel C: Distillation Steps (live real data)
    ax = axes[2]
    ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.2, label="Official Teacher (Δ = 0.0 pp)")
    all_steps: list[int] = []
    all_ys: list[float] = [0.0]
    for sname, pts in pc["series"].items():
        color = palette.get(sname, "#2ca02c")
        xs = [p["step"] for p in pts]
        zs = [p["delta_zs18_pp"] for p in pts]
        lp = [p["delta_lp18_pp"] for p in pts]
        all_steps.extend(xs)
        all_ys.extend([v for v in zs + lp if v is not None])
        ax.plot(xs, zs, "-o", color=color, linewidth=2.0, markersize=5.5, label=f"{sname} ZS18")
        ax.plot(xs, lp, "--s", color=color, linewidth=1.4, markersize=4.5, alpha=0.75, label=f"{sname} LP18")
        for x, y in zip(xs, zs):
            if y is not None and x == max(xs):
                ax.annotate(f"{y:+.2f}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7.8, color=color)

    if all_steps:
        max_s = max(all_steps)
        ax.set_xlim(min(all_steps) * 0.7, max_s * 1.15)
        ax.set_xticks(sorted(set(all_steps)))
        y_lo = min(all_ys) - 0.45
        y_hi = max(all_ys) + 0.55
        ax.set_ylim(y_lo, y_hi)
    ax.set_title("Panel C: Distillation Steps (Live Sealed Data)")
    ax.set_xlabel("Stage-B Distillation Steps")
    ax.set_ylabel("Δ vs Official Teacher (pp)")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, ncol=1)

    fig.suptitle("Distillation Scaling Analysis — COLIPRI 3D (96.67M vs 144.09M Teacher, CT-RATE 1,564)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)


class _SimplePDF:
    """Minimal vector PDF 1.4 canvas used only when matplotlib is not installed."""

    def __init__(self, width: float, height: float) -> None:
        self.w = width
        self.h = height
        self.ops: list[str] = []

    @staticmethod
    def _esc(text: str) -> str:
        safe = text.replace("Δ", "Delta ").replace("→", "->").replace("—", "-").replace("–", "-")
        return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    def rect(self, x: float, y: float, w: float, h: float, fill: tuple[float, float, float] | None = None,
             stroke: tuple[float, float, float] | None = None, lw: float = 0.8) -> None:
        self.ops.append("q")
        if fill:
            self.ops.append(f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg")
        if stroke:
            self.ops.append(f"{stroke[0]:.3f} {stroke[1]:.3f} {stroke[2]:.3f} RG {lw:.2f} w")
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.ops.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re {op}")
        self.ops.append("Q")

    def line(self, x1: float, y1: float, x2: float, y2: float, color: tuple[float, float, float],
             lw: float = 1.0, dash: str | None = None) -> None:
        self.ops.append("q")
        self.ops.append(f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} RG {lw:.2f} w")
        if dash:
            self.ops.append(f"[{dash}] 0 d")
        self.ops.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")
        self.ops.append("Q")

    def polyline(self, pts: list[tuple[float, float]], color: tuple[float, float, float],
                 lw: float = 1.8, dash: str | None = None) -> None:
        if len(pts) < 2:
            return
        self.ops.append("q")
        self.ops.append(f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} RG {lw:.2f} w 1 J 1 j")
        if dash:
            self.ops.append(f"[{dash}] 0 d")
        cmd = [f"{pts[0][0]:.2f} {pts[0][1]:.2f} m"]
        cmd.extend(f"{x:.2f} {y:.2f} l" for x, y in pts[1:])
        self.ops.append(" ".join(cmd) + " S")
        self.ops.append("Q")

    def circle(self, cx: float, cy: float, r: float, fill: tuple[float, float, float]) -> None:
        k = 0.5522847498 * r
        self.ops.append("q")
        self.ops.append(f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg")
        self.ops.append(
            f"{cx + r:.2f} {cy:.2f} m "
            f"{cx + r:.2f} {cy + k:.2f} {cx + k:.2f} {cy + r:.2f} {cx:.2f} {cy + r:.2f} c "
            f"{cx - k:.2f} {cy + r:.2f} {cx - r:.2f} {cy + k:.2f} {cx - r:.2f} {cy:.2f} c "
            f"{cx - r:.2f} {cy - k:.2f} {cx - k:.2f} {cy - r:.2f} {cx:.2f} {cy - r:.2f} c "
            f"{cx + k:.2f} {cy - r:.2f} {cx + r:.2f} {cy - k:.2f} {cx + r:.2f} {cy:.2f} c f"
        )
        self.ops.append("Q")

    def square(self, cx: float, cy: float, r: float, fill: tuple[float, float, float]) -> None:
        self.rect(cx - r, cy - r, 2 * r, 2 * r, fill=fill)

    def text(self, x: float, y: float, s: str, size: float = 9.0,
             color: tuple[float, float, float] = (0.12, 0.12, 0.12),
             bold: bool = False, align: str = "left", rotate90: bool = False) -> None:
        esc = self._esc(s)
        est_w = len(esc) * size * 0.52
        dx = x if align == "left" else (x - est_w / 2.0 if align == "center" else x - est_w)
        font = "/F2" if bold else "/F1"
        self.ops.append("q")
        self.ops.append(f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} rg")
        self.ops.append("BT")
        self.ops.append(f"{font} {size:.2f} Tf")
        if rotate90:
            self.ops.append(f"0 1 -1 0 {x:.2f} {y - est_w / 2.0:.2f} Tm")
        else:
            self.ops.append(f"1 0 0 1 {dx:.2f} {y:.2f} Tm")
        self.ops.append(f"({esc}) Tj ET")
        self.ops.append("Q")

    def to_bytes(self) -> bytes:
        stream = ("\n".join(self.ops) + "\n").encode("latin-1", errors="replace")
        objs = [
            b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
            b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
            (
                f"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.2f} {self.h:.2f}] "
                f"/Contents 4 0 R /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >> endobj\n"
            ).encode("ascii"),
            f"4 0 obj << /Length {len(stream)} >> stream\n".encode("ascii") + stream + b"endstream endobj\n",
            b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
            b"6 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> endobj\n",
        ]
        parts = [b"%PDF-1.4\n"]
        offsets = [0]
        cur = len(parts[0])
        for obj in objs:
            offsets.append(cur)
            parts.append(obj)
            cur += len(obj)
        xref_pos = cur
        xref = [f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii")]
        for off in offsets[1:]:
            xref.append(f"{off:010d} 00000 n \n".encode("ascii"))
        trailer = (
            f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
        return b"".join(parts + xref + [trailer])


def render_figure_vector_fallback(master: dict[str, Any], png_path: pathlib.Path, pdf_path: pathlib.Path) -> None:
    """Zero-dependency vector PDF renderer + macOS sips rasterizer for matplotlib-free sandboxes."""
    W, H = 1080.0, 340.0
    pdf = _SimplePDF(W, H)
    pdf.rect(0, 0, W, H, fill=(1.0, 1.0, 1.0))

    pdf.text(
        W / 2.0, H - 22.0,
        "Distillation Scaling Analysis - COLIPRI 3D (96.67M vs 144.09M Teacher, CT-RATE 1,564)",
        size=13.0, bold=True, align="center",
    )

    panels = master["scaling_panels"]
    pa = panels["panel_a_data_scale"]
    pb = panels["panel_b_distribution_match"]
    pc = panels["panel_c_distillation_steps"]

    box_w, box_h = 285.0, 210.0
    y0 = 62.0
    xs0 = [62.0, 412.0, 762.0]

    colors = {
        "CoM-Fold (Legacy-658)": (0.122, 0.467, 0.706),
        "RRT-SVD (Legacy-658)": (0.839, 0.153, 0.157),
        "H6_top_8000": (0.173, 0.627, 0.173),
        "CoM_Fold_Scale": (0.173, 0.627, 0.173),
        "SVD_LLM_3D_Scale": (0.580, 0.404, 0.741),
    }

    def _draw_frame(x0: float, title: str, xlabel: str, ylabel: str, ymin: float, ymax: float,
                    xticks: list[tuple[float, str]], xmin: float, xmax: float) -> tuple[Any, Any]:
        pdf.rect(x0, y0, box_w, box_h, fill=(0.985, 0.99, 0.995), stroke=(0.82, 0.84, 0.88), lw=0.7)
        pdf.text(x0 + box_w / 2.0, y0 + box_h + 12.0, title, size=10.2, bold=True, align="center")
        pdf.text(x0 + box_w / 2.0, y0 - 34.0, xlabel, size=9.0, align="center")
        pdf.text(x0 - 42.0, y0 + box_h / 2.0, ylabel, size=8.6, rotate90=True)

        def sx(v: float) -> float:
            return x0 + (v - xmin) / (xmax - xmin) * box_w

        def sy(v: float) -> float:
            return y0 + (v - ymin) / (ymax - ymin) * box_h

        # Y grid & ticks
        step_y = 0.5
        cur_y = math.ceil(ymin / step_y) * step_y
        while cur_y <= ymax + 1e-6:
            py = sy(cur_y)
            pdf.line(x0, py, x0 + box_w, py, (0.88, 0.90, 0.92), lw=0.5, dash="2 2")
            pdf.text(x0 - 5.0, py - 3.0, f"{cur_y:+.1f}", size=7.8, color=(0.3, 0.3, 0.3), align="right")
            cur_y += step_y

        # X ticks
        for xv, xlbl in xticks:
            px = sx(xv)
            pdf.line(px, y0, px, y0 - 4.0, (0.25, 0.25, 0.25), lw=0.7)
            pdf.text(px, y0 - 15.0, xlbl, size=7.8, color=(0.25, 0.25, 0.25), align="center")

        # Axes + Teacher Delta=0.0 reference line
        pdf.line(x0, y0, x0 + box_w, y0, (0.2, 0.2, 0.2), lw=0.9)
        pdf.line(x0, y0, x0, y0 + box_h, (0.2, 0.2, 0.2), lw=0.9)
        if ymin <= 0.0 <= ymax:
            y_zero = sy(0.0)
            pdf.line(x0, y_zero, x0 + box_w, y_zero, (0.18, 0.18, 0.18), lw=1.2, dash="5 3")
            pdf.text(x0 + 6.0, y_zero + 5.0, "Official Teacher (Delta = 0.0 pp)", size=7.2, color=(0.2, 0.2, 0.2), align="left")
        return sx, sy

    # Panel A
    if pa["points"]:
        xs_a = [p["n_patients"] for p in pa["points"]]
        ys_a = [v for p in pa["points"] for v in (p["delta_zs18_pp"], p["delta_lp18_pp"]) if v is not None] + [0.0]
        sx, sy = _draw_frame(
            xs0[0], "Panel A: Data Scale (Fixed S = 2,000)", "Unique Unlabeled CT Patients (N)",
            "Delta vs Teacher (pp)", min(ys_a) - 0.5, max(ys_a) + 0.5,
            [(x, str(x)) for x in xs_a], min(xs_a) * 0.8, max(xs_a) * 1.1,
        )
        c = (0.122, 0.467, 0.706)
        pts_z = [(sx(p["n_patients"]), sy(p["delta_zs18_pp"])) for p in pa["points"] if p["delta_zs18_pp"] is not None]
        pts_l = [(sx(p["n_patients"]), sy(p["delta_lp18_pp"])) for p in pa["points"] if p["delta_lp18_pp"] is not None]
        pdf.polyline(pts_z, c, lw=1.8)
        pdf.polyline(pts_l, c, lw=1.3, dash="4 3")
        for px, py in pts_z:
            pdf.circle(px, py, 3.0, c)
        for px, py in pts_l:
            pdf.square(px, py, 2.6, c)
    else:
        _draw_frame(
            xs0[0], "Panel A: Data Scale (Fixed S = 2,000)", "Unique Unlabeled CT Patients (N)",
            "Delta vs Teacher (pp)", -2.2, 0.8,
            [(500, "500"), (1000, "1,000"), (1500, "1,500"), (2000, "Max-P1"), (3000, "Ph-2")],
            300.0, 3200.0,
        )
        pdf.rect(xs0[0] + 24.0, y0 + 52.0, box_w - 48.0, 62.0, fill=(1.0, 1.0, 1.0), stroke=(0.78, 0.80, 0.84), lw=0.8)
        pdf.text(xs0[0] + box_w / 2.0, y0 + 94.0, "Pending Data Scale JSONs", size=9.2, bold=True, color=(0.35, 0.35, 0.35), align="center")
        pdf.text(xs0[0] + box_w / 2.0, y0 + 78.0, f"Fixed balanced ratio, S={pa['fixed_steps']:,} steps", size=8.0, color=(0.42, 0.42, 0.42), align="center")
        pdf.text(xs0[0] + box_w / 2.0, y0 + 63.0, f"Live multi-source pool: {pa.get('live_active_pool') or 0} CTs", size=8.0, color=(0.18, 0.45, 0.65), align="center")

    # Panel B
    if pb["points"]:
        ys_b = [v for p in pb["points"] for v in (p["delta_zs18_pp"], p["delta_lp18_pp"]) if v is not None] + [0.0]
        sx, sy = _draw_frame(
            xs0[1], "Panel B: Distribution Match (Fixed N = 1,000)", "Unlabeled Domain Composition",
            "Delta vs Teacher (pp)", min(ys_b) - 0.5, max(ys_b) + 0.5,
            [(i, p["regime"]) for i, p in enumerate(pb["points"])], -0.6, len(pb["points"]) - 0.4,
        )
        y_zero = sy(0.0)
        for i, p in enumerate(pb["points"]):
            for dx, k, col in ((-0.16, "delta_zs18_pp", (0.122, 0.467, 0.706)), (0.16, "delta_lp18_pp", (1.0, 0.498, 0.055))):
                val = p.get(k)
                if val is None:
                    continue
                yy = sy(val)
                pdf.rect(sx(i + dx) - 8.0, min(y_zero, yy), 16.0, abs(yy - y_zero), fill=col)
    else:
        regs = ["AbdHeavy", "Balanced", "ChestEnr.", "CTRATE-Ch."]
        _draw_frame(
            xs0[1], "Panel B: Distribution Match (Fixed N = 1,000)", "Unlabeled Domain Composition",
            "Delta vs Teacher (pp)", -2.2, 0.8,
            [(i, r) for i, r in enumerate(regs)], -0.6, len(regs) - 0.4,
        )
        pdf.rect(xs0[1] + 24.0, y0 + 52.0, box_w - 48.0, 62.0, fill=(1.0, 1.0, 1.0), stroke=(0.78, 0.80, 0.84), lw=0.8)
        pdf.text(xs0[1] + box_w / 2.0, y0 + 94.0, "Pending Distribution Match JSONs", size=9.2, bold=True, color=(0.35, 0.35, 0.35), align="center")
        pdf.text(xs0[1] + box_w / 2.0, y0 + 78.0, f"Fixed N={pb['fixed_n']:,}, S={pb['fixed_steps']:,} steps", size=8.0, color=(0.42, 0.42, 0.42), align="center")
        pdf.text(xs0[1] + box_w / 2.0, y0 + 63.0, "AbdHeavy / Balanced / ChestEnr. / CTRATE", size=7.6, color=(0.42, 0.42, 0.42), align="center")

    # Panel C: Distillation Steps (live real data)
    all_steps: list[int] = []
    all_ys: list[float] = [0.0]
    for pts in pc["series"].values():
        for p in pts:
            all_steps.append(p["step"])
            for k in ("delta_zs18_pp", "delta_lp18_pp"):
                if p.get(k) is not None:
                    all_ys.append(p[k])
    uniq_steps = sorted(set(all_steps)) or [500, 1000, 2000]
    xmin_c = min(uniq_steps) * 0.70
    xmax_c = max(uniq_steps) * 1.24
    ymin_c = math.floor((min(all_ys) - 0.40) * 2.0) / 2.0
    ymax_c = math.ceil((max(all_ys) + 0.45) * 2.0) / 2.0
    sx, sy = _draw_frame(
        xs0[2], "Panel C: Distillation Steps (Live Sealed Data)", "Stage-B Distillation Steps",
        "Delta vs Teacher (pp)", ymin_c, ymax_c,
        [(s, str(s)) for s in uniq_steps], xmin_c, xmax_c,
    )

    legend_entries: list[tuple[str, tuple[float, float, float], bool]] = []
    for sname, pts in pc["series"].items():
        col = colors.get(sname, (0.173, 0.627, 0.173))
        z_pts = [(sx(p["step"]), sy(p["delta_zs18_pp"])) for p in pts if p.get("delta_zs18_pp") is not None]
        l_pts = [(sx(p["step"]), sy(p["delta_lp18_pp"])) for p in pts if p.get("delta_lp18_pp") is not None]
        pdf.polyline(z_pts, col, lw=1.9)
        pdf.polyline(l_pts, col, lw=1.3, dash="4 3")
        for px, py in z_pts:
            pdf.circle(px, py, 3.0, col)
        for px, py in l_pts:
            pdf.square(px, py, 2.5, col)
        if z_pts:
            last_z = [p["delta_zs18_pp"] for p in pts if p.get("delta_zs18_pp") is not None][-1]
            pdf.text(z_pts[-1][0] + 6.0, z_pts[-1][1] - 2.5, f"{last_z:+.2f}", size=7.4, color=col, bold=True, align="left")
        if l_pts:
            last_l = [p["delta_lp18_pp"] for p in pts if p.get("delta_lp18_pp") is not None][-1]
            if not z_pts or abs(l_pts[-1][1] - z_pts[-1][1]) >= 9.0:
                pdf.text(l_pts[-1][0] + 6.0, l_pts[-1][1] - 2.5, f"{last_l:+.2f}", size=7.0, color=col, align="left")
        short = sname.replace(" (Legacy-658)", " (658)")
        legend_entries.append((f"{short} ZS18 (solid)", col, False))
        legend_entries.append((f"{short} LP18 (dash)", col, True))

    # Compact legend box inside Panel C (middle-left clear zone)
    if legend_entries:
        lx, ly_top = xs0[2] + 8.0, y0 + 132.0
        lh = 11.5 * len(legend_entries) + 8.0
        pdf.rect(lx, ly_top - lh, 132.0, lh, fill=(1.0, 1.0, 1.0), stroke=(0.82, 0.84, 0.88), lw=0.6)
        for idx, (lbl, col, is_dash) in enumerate(legend_entries):
            yy = ly_top - 10.0 - idx * 11.5
            pdf.line(lx + 6.0, yy + 2.5, lx + 22.0, yy + 2.5, col, lw=1.4, dash="3 2" if is_dash else None)
            pdf.text(lx + 26.0, yy, lbl, size=7.0, color=(0.2, 0.2, 0.2))

    pdf_path.write_bytes(pdf.to_bytes())

    sips_bin = shutil.which("sips")
    if sips_bin:
        res = subprocess.run(
            [sips_bin, "-s", "format", "png", "--resampleWidth", "2400", str(pdf_path), "--out", str(png_path)],
            capture_output=True, text=True, check=False,
        )
        if res.returncode != 0 or not png_path.is_file():
            raise RuntimeError(f"sips PDF->PNG conversion failed: {res.stderr.strip()}")
    else:
        raise RuntimeError("Neither matplotlib nor macOS sips is available to rasterize PNG.")


def generate_figure(master: dict[str, Any], png_path: pathlib.Path, pdf_path: pathlib.Path) -> str:
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        render_figure_vector_fallback(master, png_path, pdf_path)
        return "vector_pdf_sips"
    render_figure_matplotlib(master, png_path, pdf_path)
    return "matplotlib"


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate live JSON-driven distillation scaling tables and figure.")
    parser.add_argument("--out-dir", type=pathlib.Path, default=OUT_DIR, help="Output directory")
    args = parser.parse_args()

    out_dir: pathlib.Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    master = build_master_data()
    json_path = out_dir / "MASTER_TABLE_LIVE.json"
    md_path = out_dir / "MASTER_TABLE_LIVE.md"
    png_path = out_dir / "distillation_scaling_analysis_preview.png"
    pdf_path = out_dir / "distillation_scaling_analysis_preview.pdf"

    json_path.write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(master), encoding="utf-8")
    backend = generate_figure(master, png_path, pdf_path)

    print(f"Wrote {rel_str(json_path)}")
    print(f"Wrote {rel_str(md_path)}")
    print(f"Wrote {rel_str(png_path)} and {rel_str(pdf_path)} (backend={backend})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
