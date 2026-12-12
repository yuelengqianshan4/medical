"""Publish the completed H6 endpoint for independent Hepatic while F6/H4 continue."""
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "conversion"))
from folddata import OUT, clean_code, read, sha, split, write


def release():
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Use CPU with assertions enabled")
    split()
    audit = read(OUT / "split_disjointness_audit.json")
    integrity = read(OUT / "stage_b_native_file_audit.json")
    assert integrity["status"] == "complete" and integrity["verified"] == integrity["files"]
    assert audit["b1_materialized"] and audit["patients_sha256"] == integrity["patients_sha256"]
    code = clean_code()
    assert code == read(OUT / "unit_tests.json")["clean_code"]
    recipe = read(OUT / "stage_b_protocol.json")
    assert audit["cache_sha256"] == recipe["target_sha"]
    kind = recipe["arm_to_kind"]["H_6x2"]
    assert kind == read(OUT / "stage_a_clean_folding_audit.json")["selected_6x2"]
    train = read(OUT / "stage_b_train_telemetry.json")
    row = train["arms"]["H_6x2"]
    assert "H_6x2" in train["completed"] and row["status"] == "complete"
    assert row["endpoint_step"] == row["updates_executed"] == 500
    source = OUT / "H_6x2.pt"
    digest = sha(source)
    assert digest == row["endpoint_sha256"]
    target = OUT / "hepatic_release"
    target.mkdir(exist_ok=True)
    dest = target / "H_6x2_clean.pt"
    if not dest.exists():
        os.link(source, dest)
    assert dest.samefile(source)
    info = dict(status="complete", scope="Hepatic only", patients_sha256=audit["patients_sha256"],
                audit_sha256=sha(OUT / "split_disjointness_audit.json"), b1_sha256=recipe["target_sha"],
                code=code, arms={dest.stem: dict(kind=kind, sha256=digest, path=dest.name, step=500)})
    write("hepatic_release/clean_weights.json", info)
    write("stage_b_hepatic_release.json", info)
    print(digest, sha(target / "clean_weights.json"), info["audit_sha256"])


if __name__ == "__main__":
    release()
