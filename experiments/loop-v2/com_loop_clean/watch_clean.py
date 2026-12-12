"""Keep the native references separate. Only top-level metric JSONs cross to the Mac."""
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from watch_cluster_metrics import A6, H3, C4, DEST, pull, state

base = DEST / "com-loop-clean"
a6 = A6 + ":/data2/primus-baseline/loop-v2/"
h3 = H3 + ":/mnt/data4T-2/ddw/medical_data/loop-v2/"
jobs = {
    "convert": (a6 + "com_loop_clean/", base, ["split_disjointness_audit.json", "unit_tests.json",
                "stage_a_clean_folding_audit.json", "stage_b*.json", "heartbeat.json",
                "gpu_history_*.json", "campaign*.json", "clean_weights.json",
                "CTRATE_COM_LOOP_CLEAN_BENCHMARK.json"]),
    "D1": (C4 + "com_loop_clean/", base, ["STAGE_D1_CLEAN_NODULE_BENCHMARK.json"]),
}
for key, folder in [("A6000s", a6), ("3090", h3), ("4090s", C4)]:
    jobs[key] = (folder+"nnunet_stagec_clean/", base / key, ["*.json"])


def main():
    base.mkdir(parents=True, exist_ok=True)
    lock = (base/"sync.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print(os.getpid(), file=lock, flush=True)
    end = time.monotonic()+22*3600
    milestones = {
        "convert": ["CTRATE_COM_LOOP_CLEAN_BENCHMARK.json"],
        "D1": ["STAGE_D1_CLEAN_NODULE_BENCHMARK.json"],
        "A6000s": ["LUNG_150EP_CLEAN_NATIVE_BENCHMARK.json", "KITS23_150EP_CLEAN_COM_LOOP_BENCHMARK.json"],
        "4090s": ["LUNG_H4X3_150EP_CLEAN_NATIVE_BENCHMARK.json"],
        "3090": ["HEPATIC_150EP_CLEAN_NATIVE_BENCHMARK.json"],
    }
    done = set()
    with ThreadPoolExecutor(max_workers=5) as pool:
        while time.monotonic()<end:
            status = dict(pool.map(pull, [(n,j) for n,j in jobs.items() if n not in done]))
            for key, result in status.items():
                if result != "ok":
                    continue
                root = jobs[key][1]
                if all(state(root/k) == "complete" for k in milestones[key]):
                    if key=="convert" and state(root/"campaign.json")!="complete":
                        continue
                    if key in ("A6000s","3090","4090s") and state(root/"campaign_clean.json")!="complete":
                        continue
                    done.add(key)
            print(time.strftime("%Y-%m-%dT%H:%M:%S%z"), status, sorted(done), flush=True)
            if len(done)==len(jobs):
                return
            time.sleep(24)

if __name__ == "__main__":
    main()
