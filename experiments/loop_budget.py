"""Account for physical GPU time in the two stage-two ledgers, including failed attempts."""
import argparse
import json
import math
import os
from pathlib import Path

from experiments.baseline_summary import write_summary


LIMIT_SECONDS = {"pilot": 21600, "full": 165600}


def h1_stop_record(root):
    path = root / "attempts/full-queue/stopped.json"
    return json.loads(path.read_bytes()) if path.is_file() else None


def require_h1_active(root):
    record = h1_stop_record(root)
    if record is not None:
        raise SystemExit(f"H1 stopped at {root}: {record['reason']}")


def stage_budget(root, phase):
    attempts = []
    used = 0.0
    reserved = 0
    charged = 0
    for limit in sorted((root / "attempts" / phase).glob("*/limit")):
        folder = limit.parent
        cap = int(limit.read_text())
        if cap < 1:
            raise ValueError(f"Invalid allocation in {limit}")
        elapsed = folder / "elapsed"
        lines = elapsed.read_text().strip().splitlines() if elapsed.is_file() else []
        wall, status = None, None
        if lines:
            duration, code = lines[-1].split()
            wall, status = float(duration), int(code)
            if not math.isfinite(wall) or wall < 0:
                raise ValueError(f"Invalid recorded wall time at {elapsed}")
            used += wall
            # Match the integer-second admission rule in run_loop.sh.
            charged += int(wall) + 1
        else:
            reserved += cap
        attempts.append({"attempt": folder.name, "gpu": (folder / "gpu").read_text().strip(),
                         "limit_seconds": cap, "wall_seconds": wall, "exit_status": status,
                         "log": str(folder / "log")})
    return {"phase": phase, "budget_seconds": LIMIT_SECONDS[phase],
            "completed_wall_seconds": used, "completed_gpu_hours": used / 3600,
            "unsettled_reservation_seconds": reserved,
            "available_to_allocate_seconds": LIMIT_SECONDS[phase] - charged - reserved,
            "attempts": attempts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")) / "loop"
    write_summary({phase: stage_budget(root, phase) for phase in LIMIT_SECONDS}, args.output)
