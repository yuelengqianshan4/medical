"""Run the frozen 4090s D1 protocol using the clean conversion endpoints."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "com_loop_portable"))
import run_staged_moats as d1

PROTOCOL_SHA = "c79e211aff0f8ed17622dcd353c3253c78bb9b4aa85cb3f3de2a395babb8ae63"
STREAMS = {
    "17": "18208e38dedf355ce4cfea1b808f6996df40c45f48fe35ff699c719f753a16d9",
    "29": "9460f4add34c831923bc22fd356fa04ecae303f434bc7281d916b57705222df8",
    "43": "5280b03f7f97445264ee5a83131726053379f65094bc2e3a64857ebc22354d13",
}
ARMS = ("Official_S0", "H_6x2_clean", "H_6x2_clean_MemoryOFF", "H_4x3_clean")
REPORT = "STAGE_D1_CLEAN_NODULE_BENCHMARK.json"


def clean_name(name):
    return name.replace("H_6x2", "H_6x2_clean").replace("H_4x3", "H_4x3_clean")


def clean_report(report):
    """Rename only model keys and contrasts, preserving logits, metrics and all seeds."""
    def renamed(rows):
        return {clean_name(k): v for k, v in rows.items()}

    result = dict(report, arms=[clean_name(k) for k in report["arms"]])
    result["per_seed"] = {
        seed: dict(row, models=renamed(row["models"])) for seed, row in report["per_seed"].items()
    }
    for k in ("summary_3seed", "paired_contrasts_3seed"):
        if k in report:
            result[k] = renamed(report[k])
    return result


def validate(report):
    assert tuple(report["arms"]) == ARMS
    assert report["seeds"] == [17, 29, 43] and len(report["test_labels"]) == 310
    for seed, row in report["per_seed"].items():
        assert row["stream_sha256"] == STREAMS[seed]
        for name, model in row["models"].items():
            assert name in ARMS and len(model["test_logits"]) == 310
            assert model["train_trace"][-1]["step"] == 300
            assert [v["step"] for v in model["val_trace"]] == [60, 120, 180, 240, 300]
            assert all(v["enc_grad"] > 0 for v in model["train_trace"] if v["step"] > 60)
    if report["status"] == "complete":
        assert set(report["per_seed"]) == set(STREAMS)
        assert all(tuple(row["models"]) == ARMS for row in report["per_seed"].values())
        assert set(report["summary_3seed"]) == set(ARMS) and len(report["paired_contrasts_3seed"]) == 3


def run(data, manifest_sha):
    out = data / "loop-v2/com_loop_clean"
    target = out / REPORT
    if target.exists():
        raise FileExistsError(target)
    manifest = out / "clean_weights.json"
    d1.verify_sha(manifest, manifest_sha)
    checked = json.loads(manifest.read_bytes())
    assert checked["status"] == "complete"
    endpoints = checked["arms"]
    args = SimpleNamespace(
        out=out, weights=data / "weights/model.safetensors", nodule=data / "loop-v2/datasets/nodulemnist3d.npz",
        h6x2=out / "H_6x2_clean.pt", h4x3=out / "H_4x3_clean.pt",
    )
    d1.verify_sha(Path(d1.__file__), PROTOCOL_SHA)
    d1.verify_sha(args.weights, d1.EXPECTED_SHA["Official_S0"])
    expected = d1.EXPECTED_SHA.copy()
    kinds = {}
    for alias, path, allowed in (
        ("H_6x2", args.h6x2, ("6x2-IndepOddEven", "6x2-SharedLarge")),
        ("H_4x3", args.h4x3, ("4x3",)),
    ):
        spec = endpoints[path.stem]
        assert spec["path"] == path.name and spec["kind"] in allowed
        assert spec["sha256"] != expected[alias] and len(spec["sha256"]) == 64
        expected[alias] = spec["sha256"]
        kinds[path] = spec["kind"]
    print("Validated clean manifest", manifest_sha, kinds, flush=True)
    official, _ = d1.build_primus_official(args.weights)
    original_builder, original_save = d1.build_com_loop_from_ckpt, d1.save_json

    def build(encoder, kind, ckpt_path, disable_memory=False):
        return original_builder(encoder, kinds[ckpt_path], ckpt_path, disable_memory=disable_memory)

    def publish(_path, report):
        result = clean_report(report)
        result.update(protocol_sha256=PROTOCOL_SHA, manifest_sha256=manifest_sha,
                      official_sha256=expected["Official_S0"],
                      checkpoints={path.stem: endpoints[path.stem] for path in kinds})
        validate(result)
        original_save(target, result)

    # Limit the adapters to input metadata and the output schema. All model training,
    # initialization, validation selection, test passes and CIs run in the original D1.
    with patch.object(d1, "EXPECTED_SHA", expected), patch.object(d1, "build_com_loop_from_ckpt", build), \
            patch.object(d1, "save_json", publish), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        d1.run_moat_d1(args, official, torch.device("cuda", 0))
    print("Completed", target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    run(args.data.resolve(), args.manifest_sha256)
