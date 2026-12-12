"""Validate the R3 shared-GPU wall-clock exception for the matched Stage-I run."""
from datetime import datetime
import math
import os
import time

from reaudit_runtime import CODE, ROOT
from stage1_v3_data import OUT, digest, read


FIRST_ATTEMPT = "2c9bf78acd8c"
ORIGINAL_BEGIN = datetime.fromisoformat("2026-12-11T21:20:51.773317+00:00").timestamp()
CERT = OUT / "shared_contention_budget.json"


def near(left, right, tolerance):
    return math.isclose(float(left), float(right), rel_tol=0, abs_tol=tolerance)


def shared_contract(result):
    cert = read(CERT)
    begin = cert["phase_begin_epoch"]
    deadline = cert["deadline_epoch"]
    if (cert["status"] != "authorized_shared_contention" or cert["first_attempt"] != FIRST_ATTEMPT
            or not near(begin, ORIGINAL_BEGIN, 0.001)
            or not near(cert["nominal_deadline_epoch"] - begin, 5_400, 0.001)
            or not near(deadline - begin, 7_200, 0.001)):
        raise ValueError("Stage-I shared wall clock is not anchored to the original R3 phase")
    initial = read(ROOT / "receipts" / f"align-{FIRST_ATTEMPT}.json")
    observed = initial["admission"]
    if (initial["key"] != "align" or initial["attempt"] != FIRST_ATTEMPT
            or initial["physical_device"] != 1 or observed["physical_device"] != 1
            or cert["other_compute_pids"] != [2937144] or 2937144 not in observed["other_compute_pids"]
            or not 0 <= datetime.fromisoformat(initial["started_utc"]).timestamp() - begin <= 5):
        raise ValueError("The original Step 3 admission does not confirm shared GPU1")
    pair_sha = digest(CODE / "stage1_v3_pair.py")
    protocol_sha = digest(OUT / "protocol_cpu.json")
    if (initial["entry_sha256"] != pair_sha or cert["training_entry_sha256"] != pair_sha
            or cert["source_protocol_sha256"] != protocol_sha or result["protocol_sha256"] != protocol_sha):
        raise ValueError("Frozen paired training or its verified CPU protocol has changed")
    first, second = result["history"][:2]
    rate = (second["wall_seconds"] - first["wall_seconds"]) / 25
    projected = cert["projected_seconds"]
    from_evidence = second["wall_seconds"] + 950 * rate
    if (cert["observed_step"] != 50 or (first["step"], second["step"]) != (25, 50)
            or not near(second["interval_wall_seconds"], 25 * rate, 0.01)
            or not near(cert["steady_seconds_per_update"], rate, 0.005)
            or not (5_400 < projected <= 7_200 and from_evidence - .1 <= projected <= from_evidence + 60.1)):
        raise ValueError("The shared-window projection differs from actual paired steps 26–50")
    return cert


def main():
    import stage1_v3_pair as pair
    result = read(ROOT / "StageI_v3_pair.json")
    cert = shared_contract(result)
    deadline = cert["deadline_epoch"]
    if (os.environ.get("REAUDIT_STAGE") != "align" or os.environ.get("REAUDIT_PHYSICAL_GPU") != "1"
            or not near(os.environ["REAUDIT_DEADLINE_EPOCH"], deadline, .001)
            or time.time() >= deadline or not pair.CHECKPOINT.is_file() or result["optimizer_step"] < 100):
        raise RuntimeError("The governor lease or paired restart checkpoint is invalid")
    pair.BUDGET_SECONDS = 7_200
    pair.main()


if __name__ == "__main__":
    main()
