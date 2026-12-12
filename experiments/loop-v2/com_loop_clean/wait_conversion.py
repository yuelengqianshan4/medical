"""Count only active conversion time during recovery. Use the authorized GPU 1 memory policy."""
from pathlib import Path
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "conversion"))
from folddata import OUT, read, write, sha, clean_code
from clean_seg_wait import idle, LOCK, GPU, PYTHON


def main():
    assert __debug__ and not os.environ["CUDA_VISIBLE_DEVICES"] and Path(sys.executable).samefile(PYTHON)
    state_file = "stage_b_recovery_clock.json"
    clock = OUT / state_file
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = read(OUT / "campaign_Clean_B2_B3.json")
        assert original["status"] == "stopped" and "external compute" in original["error"]
        assert read(OUT / "unit_tests.json")["clean_code"] == clean_code()
        assert read(OUT / "stage_b_native_file_audit.json")["status"] == "complete"
        if clock.exists():
            state = read(clock)
            assert state["status"] == "waiting"
        else:
            remaining = int(original["remaining_s"])
            assert 0 < remaining < 6000
            state = dict(status="waiting", started=time.time(), remaining_active_s=remaining,
                         prior_deadline=original["deadline"], limit_s=6000, attempts=[])
        state.update(pid=os.getpid(), recovery_sha256=sha(HERE / "recover_clean.py"))
        while True:
            assert state["remaining_active_s"] > 15
            current = read(OUT / "stage_b_train_telemetry.json")
            assert current["status"] in ("stopped", "complete", "between_arms")
            if current["status"] == "stopped":
                assert "external compute" in current["error"]
            n = 0
            while n < 2:
                ready, info = idle()
                n = n + 1 if ready else 0
                if n or state.get("external_pids") != info["compute_pids"] or time.time()-state.get("sample",0)>60:
                    state.update(sample=time.time(), gpu=info, external_pids=info["compute_pids"], other_compute_pids=info["other_compute_pids"], consecutive=n)
                    write(state_file, state)
                    print("idle", n, info, flush=True)
                if n < 2:
                    time.sleep(3)
            archive = OUT / "interrupted" / str(time.time_ns())
            archive.mkdir(parents=True)
            for name in ("stage_b_train_telemetry.json", "campaign.json", "stage_b_protocol.json",
                         "unit_tests.json", "gpu_history_Clean_recovery.json", "campaign_Clean_recovery.json"):
                if (OUT/name).exists():
                    shutil.copyfile(OUT/name, archive/name)
            for arm in ("F_6x2", "H_4x3"):
                best = OUT / (arm+"_best.pt")
                if best.exists() and not (OUT/(arm+".pt")).exists():
                    best.rename(archive/best.name)
            seconds = state["remaining_active_s"]
            started = time.time()
            attempt = dict(preflight=info, started=started, archive=str(archive), available_s=seconds)
            state["attempts"].append(attempt)
            state.update(status="running")
            write(state_file, state)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU, NVIDIA_VISIBLE_DEVICES=GPU,
                       COM_END=str(int(started)+seconds))
            proc = subprocess.run(["timeout", "-k", "4s", str(seconds-6)+"s", str(PYTHON),
                                  "-Bu", str(HERE/"recover_clean.py")], env=env)
            attempt.update(ended=time.time(), rc=proc.returncode)
            state["remaining_active_s"] -= int(attempt["ended"] - started + 1)
            campaign = read(OUT / "campaign.json")
            if proc.returncode == 0 and campaign["status"] == "complete":
                state.update(status="complete")
                write(state_file, state)
                return
            err = campaign.get("error", "")
            attempt.update(error=err)
            retry = (campaign["stage"] == "Clean_recovery" and campaign["start"] >= started
                     and "external compute on physical GPU 1" in err)
            state.update(status="waiting" if retry else "stopped")
            write(state_file, state)
            if not retry:
                raise RuntimeError(f"Recovery halted: {err}")


if __name__ == "__main__":
    main()
