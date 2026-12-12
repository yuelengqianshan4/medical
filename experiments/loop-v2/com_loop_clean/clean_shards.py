"""Checkpoint one artifact per D1 seed/arm, then let the original D1 aggregate all 12."""
import argparse
import copy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import clean_nodule as cn

d1 = cn.d1
DATA = Path("/data/ddw/medical_data")
OUT = DATA / "loop-v2/com_loop_clean"
EARLY = OUT / "nodule_h6_input"
SHARDS = OUT / "nodule_shards"
GPU = "GPU-d0550b2a-2978-fa35-2377-0286cd174eec"
H6_SHA = "3abdda50419cfd3e3ed06748ae05c793b59c710ec44d60cdf3858cf88e6f233e"
H6_RECEIPT = "d94bc3d0c7c577f3c7842f203e29b652ac27e7dd985af6a4112a4db8dbabafc4"
TRAIN = d1.train_b2_single
SAVE = d1.save_json


def read_manifest(folder, digest):
    path = folder / "clean_weights.json"
    d1.verify_sha(path, digest)
    doc = json.loads(path.read_bytes())
    assert doc["status"] == "complete"
    h6 = doc["arms"]["H_6x2_clean"]
    assert h6["step"] == 500 and h6["sha256"] == H6_SHA and h6["path"] == "H_6x2_clean.pt"
    return doc


def checksum(obj):
    data = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(data.encode()).hexdigest()


def verified_factory(factory, seed, device):
    def make():
        # Called by train_b2_single immediately after its torch.manual_seed(seed).
        # Compare the entire generator state, not just the initial seed field.
        assert torch.equal(torch.get_rng_state(), torch.Generator().manual_seed(seed).get_state())
        expected = torch.Generator(device=device).manual_seed(seed).get_state()
        assert torch.equal(torch.cuda.get_rng_state(device), expected)
        return factory()
    return make


def checkpointed(specs, first, checksums):
    def invoke(name, factory, raw, labels, ids, aug, maps, held, seed, device):
        arm = cn.clean_name(name)
        stream = sha256(ids.cpu().numpy().tobytes() + aug.cpu().numpy().tobytes()).hexdigest()
        assert stream == cn.STREAMS[str(seed)] and arm in cn.ARMS
        meta = dict(seed=seed, arm=arm, stream_sha256=stream, device_uuid=GPU,
                    protocol_sha256=cn.PROTOCOL_SHA, driver_sha256=d1.verify_sha(Path(__file__)),
                    conversion_h6_receipt_sha256=H6_RECEIPT, input=specs[arm],
                    dataset_sha256=d1.EXPECTED_SHA["nodule"],
                    official_sha256=d1.EXPECTED_SHA["Official_S0"],
                    labels_sha256=checksum(held["test"][1].astype(int).tolist()),
                    rng_check="full CPU and CUDA default states at model factory entry")
        path = SHARDS / f"seed{seed}_{arm}.json"
        if path.exists():
            artifact = json.loads(path.read_bytes())
            assert artifact["meta"] == meta and artifact["sha256"] == checksum([meta, artifact["result"]])
        else:
            if first != (arm != "H_4x3_clean"):
                raise RuntimeError(f"Missing first-phase shard {path}")
            print("Training", seed, arm, stream, flush=True)
            result = TRAIN(arm, verified_factory(factory, seed, device),
                           raw, labels, ids, aug, maps, held, seed, device)
            assert len(result["test_logits"]) == 310 and result["train_trace"][-1]["step"] == 300
            artifact = dict(meta=meta, result=result, sha256=checksum([meta, result]))
            SAVE(path, artifact)
        checksums[path.name] = artifact["sha256"]
        print("Verified", path.name, artifact["sha256"], artifact["result"]["test"], flush=True)
        return artifact["result"]
    return invoke


def first_nine(specs, invoke):
    weights = DATA / "weights/model.safetensors"
    source = DATA / "loop-v2/datasets/nodulemnist3d.npz"
    h6 = EARLY / "H_6x2_clean.pt"
    d1.verify_sha(weights, d1.EXPECTED_SHA["Official_S0"])
    d1.verify_sha(source, d1.EXPECTED_SHA["nodule"])
    d1.verify_sha(h6, H6_SHA)
    base, _ = d1.build_primus_official(weights)
    for i, block in enumerate(base.eva.blocks):
        for drop in (block.drop_path1, block.drop_path2):
            assert abs(float(getattr(drop, "drop_prob", 0.0)) - .2 * i / 15) < 1e-6
    device = torch.device("cuda", 0)
    data = d1.load_nodules(source)
    held = {s: ([d1.prepare_nodule(x, device) for x in data[s][0].split(32)], data[s][1].numpy())
            for s in ("val", "test")}
    raw, labels = [t.to(device) for t in data["train"]]
    kind = specs["H_6x2_clean"]["kind"]
    factories = {
        "Official_S0": lambda: copy.deepcopy(base),
        "H_6x2": lambda: d1.build_com_loop_from_ckpt(base, kind, h6, disable_memory=False),
        "H_6x2_MemoryOFF": lambda: d1.build_com_loop_from_ckpt(base, kind, h6, disable_memory=True),
    }
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for seed in (17, 29, 43):
            ids, aug, maps, stream = d1.b2_plan(len(raw), seed)
            assert stream == cn.STREAMS[str(seed)]
            plan = [v.to(device) for v in (ids, aug, maps)]
            for name, factory in factories.items():
                invoke(name, factory, raw, labels, *plan, held, seed, device)


def run(first, digest):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPU and torch.cuda.device_count() == 1
    assert "GPU-" + str(torch.cuda.get_device_properties(0).uuid) == GPU
    d1.verify_sha(Path(d1.__file__), cn.PROTOCOL_SHA)
    early = read_manifest(EARLY, H6_RECEIPT)
    h6 = early["arms"]["H_6x2_clean"]
    specs = {"Official_S0": {"sha256": d1.EXPECTED_SHA["Official_S0"]},
             "H_6x2_clean": h6, "H_6x2_clean_MemoryOFF": h6}
    SHARDS.mkdir(exist_ok=True)
    checksums = {}
    invoke = checkpointed(specs, first, checksums)
    if first:
        first_nine(specs, invoke)
        assert len(checksums) == 9
        SAVE(SHARDS / "first_nine.json", dict(status="complete", shards=checksums))
        return
    final = read_manifest(OUT, digest)
    for field in ("patients_sha256", "audit_sha256", "b1_sha256"):
        assert early[field] == final[field]
    assert final["arms"]["H_6x2_clean"] == h6
    specs["H_4x3_clean"] = final["arms"]["H_4x3_clean"]
    assert specs["H_4x3_clean"]["step"] == 500
    prior = json.loads((SHARDS / "first_nine.json").read_bytes())
    assert prior["status"] == "complete" and len(prior["shards"]) == 9

    def publish(path, report):
        if report["status"] == "complete":
            assert len(checksums) == 12 and prior["shards"].items() <= checksums.items()
            SAVE(path, dict(report, shard_sha256=checksums, h6_input_manifest_sha256=H6_RECEIPT))
        else:
            SAVE(SHARDS / "merge_progress.json", report)

    with patch.object(d1, "train_b2_single", invoke), patch.object(d1, "save_json", publish):
        cn.run(DATA, digest)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("first", "finish", "h4"))
    parser.add_argument("--manifest-sha256")
    cli = parser.parse_args()
    if cli.phase != "finish":
        run(cli.phase == "first", cli.manifest_sha256)
    else:
        # A fresh worker releases its CUDA context before the segmentation admission check.
        subprocess.run([sys.executable, "-B", "-u", __file__, "h4", "--manifest-sha256",
                        cli.manifest_sha256], check=True)
        time.sleep(2)
        manifest = read_manifest(OUT, cli.manifest_sha256)
        cmd = [sys.executable, "-B", "-u", str(cn.HERE / "clean_seg.py"), "--root", str(cn.HERE.parents[2]),
               "--out", str(OUT.parent / "nnunet_stagec_clean"),
               "--reference", str(OUT.parent / "nnunet_stagec/reference"), "--mode", "lung4",
               "--gpu", "3", "--uuid", GPU, "--sha4", manifest["arms"]["H_4x3_clean"]["sha256"],
               "--budget", "36000", "--mem-fraction", "0.88", "--min-free", "38000"]
        os.execv(sys.executable, cmd)
