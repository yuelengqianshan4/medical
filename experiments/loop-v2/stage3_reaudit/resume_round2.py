"""One-shot Round 2 authorization. Keep the original training module and its checkpoint immutable."""
from contextlib import ExitStack
from datetime import datetime
import os
import signal
import time
import traceback

from reaudit_runtime import CODE, DATA, GLOBAL_PAUSE, ROOT, atomic_json, file_sha, setup_paths, utc
from run_reaudit_queue import lease, snapshot, admissible, read, cpu_gate, smoke_passed

START = 1797057404
END_A = START + 1500
OUT = ROOT / "stage1_v3"
R2 = ROOT / "round2"
LOG = OUT / "resumption_receipt.json"


def resume():
    setup_paths()
    R2.mkdir(exist_ok=True)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1" or time.time() >= END_A:
        raise RuntimeError("Physical GPU 1 or Round 2 window unavailable")
    with ExitStack() as locks:
        lease(locks, DATA / "loop-v2/locks/global_gpu1.lock")
        lease(locks, ROOT / "locks/align.lock")
        admission = snapshot(1)
        if GLOBAL_PAUSE.exists() or not admissible("timing", admission) or not cpu_gate() or not smoke_passed():
            raise RuntimeError(f"Resume preflight failed {admission}")
        audit = read(OUT / "incomplete_result_audit.json")
        checkpoint = OUT / "restart.pt"
        previous = ROOT / "StageI_v3_pair.json"
        if LOG.exists() or read(previous)["optimizer_step"] != 875:
            raise RuntimeError("A resumption already exists or original predecessor changed")
        sha = file_sha(checkpoint)
        if sha != "dd4ad56d4340a67b556e9dba03be679a7e156c688ca69002552e6fd785c143f8" or sha != audit["restart_checkpoint"]["sha256"]:
            raise RuntimeError("Unexpected Step 800 digest")
        if file_sha(previous) != audit["last_progress"]["sha256"] or file_sha(CODE / "stage1_v3_pair.py") != audit["training_entry_sha256"]:
            raise RuntimeError("Training entry or predecessor has changed")
        if file_sha(OUT / "protocol_cpu.json") != audit["cpu_protocol_sha256"]:
            raise RuntimeError("Unexpected CPU contract")
        archive = OUT / "round1"
        archive.mkdir(exist_ok=True)
        for source in (previous, OUT / "leakage.json"):
            target = archive / source.name
            if not target.exists():
                os.link(source, target)
            if file_sha(target) != file_sha(source):
                raise ValueError("Prior artifact mismatch")
        restart = OUT / "restart_round2.pt"
        os.link(checkpoint, restart)
        resumed = utc()
        t0 = time.monotonic()
        prior_seconds = audit["worker_elapsed_seconds"]
        receipt = dict(status="running", resumed_utc=resumed, physical_device=1, admission=admission,
                       campaign_start_epoch=START, deadline_epoch=END_A, budget_seconds=7200,
                       pause_seconds=(datetime.fromisoformat(resumed)-datetime.fromisoformat(audit["worker_finished_utc"])).total_seconds(),
                       previous_worker_seconds=prior_seconds, start_step=800, restart_sha256=sha,
                       training_entry_sha256=audit["training_entry_sha256"], cpu_protocol_sha256=audit["cpu_protocol_sha256"],
                       prior_progress_sha256=audit["last_progress"]["sha256"], wrapper_sha256=file_sha(__file__),
                       prior_progress_archive=str(archive/previous.name), active_budget_includes_discarded_work=True)
        def expire(*args):
            raise TimeoutError("Part A or active training time exhausted")
        signal.signal(signal.SIGALRM, expire)
        signal.setitimer(signal.ITIMER_REAL, min(7200-prior_seconds, END_A-time.time()))
        atomic_json(LOG, receipt)
        try:
            import stage1_v3_pair as pair
            import torch
            state = torch.load(restart, weights_only=True, map_location="cpu", mmap=True)
            saved = state["report"]
            if saved["optimizer_step"] != 800 or saved["history"] != read(previous)["history"][:32]:
                raise ValueError("Restart history inconsistent")
            for arm in pair.ARMS:
                moments = state["optim"][arm]["state"]
                if len(moments) != audit["arms"][arm]["optimizer_state_count"] or any(int(x["step"]) != 800 for x in moments.values()):
                    raise ValueError("Optimizer state is incomplete")
            receipt.update(checkpoint_active_seconds=saved["training_wall_seconds"],next_step=801,first_crop_slot=12800)
            atomic_json(LOG,receipt)
            del saved, state
            pair.BUDGET_SECONDS = 7200
            pair.CHECKPOINT = restart
            pair.RECEIPT = R2 / "stage1_progress.json"
            pair.main()
            result = read(pair.RECEIPT)
            if result["status"]!="complete" or [row["step"] for row in result["history"]] != list(range(25,1001,25)):
                raise RuntimeError("Incomplete training ledger")
            elapsed = time.monotonic()-t0
            if elapsed + prior_seconds>7200 or result["wall_seconds"]>7200:
                raise TimeoutError("Active training budget exceeded")
            atomic_json(previous,result)
            receipt.update(status="complete",finished_utc=utc(),resumed_wall_seconds=elapsed,
                cumulative_active_seconds=prior_seconds+elapsed,training_wall_seconds=result["training_wall_seconds"],
                result_sha256=file_sha(previous),end_step=1000)
            atomic_json(LOG,receipt)
        except BaseException:
            receipt.update(status="failed",stopped_utc=utc(),error=traceback.format_exc())
            atomic_json(LOG,receipt)
            raise
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)


if __name__=="__main__":
    resume()

