"""Exercise the GPU queue without a driver or a GPU."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import schedule_baseline as queue


FAKE_RUN = """#!/bin/sh
set -eu
NNROOT="$nnUNet_results/baseline-s$PRIMUS_SEED/nnUNet_results"
mkdir -p "$NNROOT"
python3 - "$NNROOT" <<'RUN'
import json, os, sys, time
from pathlib import Path
out = Path(sys.argv[1])
log = Path(os.environ["EVENTS"])
seed = os.environ["PRIMUS_SEED"]
config = os.environ["nnUNet_preprocessed"]
key = ("fold-" if config.endswith("fold0-data") else "all-") + seed
def record(event):
    with log.open("a") as f:
        print(json.dumps([key, event, time.time(), os.environ["CUDA_VISIBLE_DEVICES"]]), file=f)
record("start")
time.sleep(.12)
if os.environ.get("SLOW_CPU") == key:
    (Path(os.environ["PRIMUS_SCHEDULER_DIR"]) / "gpu-end.txt").write_text(str(time.time()))
    time.sleep(.25)
if os.environ.get("FAIL_KEY") == key:
    record("fail")
    sys.exit(1)
report = {"training":{"complete":True,"training_iterations":37500},
          "evaluation":{"complete": True, "dice":{"cases":98}},
          "configuration":{"trainer":{"training_seed":seed,"is_ddp":False},
            "preprocessed_dataset_dir":str(Path(config)/"Dataset220_KiTS2023")}}
(out/"fold0_report.json").write_text(json.dumps(report))
record("end")
RUN
"""


class SchedulerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "experiments/train-stats"
        dataset = self.root / "experiments/fold0-data" / queue.FOLD.parts[0]
        dataset.mkdir(parents=True)
        (dataset / "COLIPRIPlans.json").write_text("{}")
        (self.root / "run.sh").write_text(FAKE_RUN)
        self.events = self.root / "events"
        env = patch.dict(os.environ, PRIMUS_DATA_ROOT=str(self.root / "data"), EVENTS=str(self.events))
        env.start()
        self.addCleanup(env.stop)
        self.args = argparse.Namespace(results=self.output, calibration=None, budget=20, estimate=4.5,
                                       spent_gpu_hours=0, poll=.02, calibrate=False)
        self.cards = [queue.GPU(i, f"GPU-{i}", "model", 20000, 0, False) for i in range(2)]
        self.cards += [queue.GPU(2, "busy", "model", 90000, 1, True),
                       queue.GPU(3, "compute", "model", 90000, 97, False),
                       queue.GPU(4, "full", "model", 100, 0, False)]

    def run_queue(self):
        with patch.object(queue, "gpu_inventory", return_value=self.cards):
            return queue.schedule(self.args, self.root, adjudicate=lambda *_: "passed")

    def test_dispatch_recovery_and_accounting(self):
        with patch.dict(os.environ, FAIL_KEY="fold-29"):
            self.assertEqual(self.run_queue(), 1)
        events = [json.loads(l) for l in self.events.read_text().splitlines()]
        starts = {key: (t, gpu) for key, ev, t, gpu in events if ev == "start"}
        self.assertEqual(set(starts), {"fold-17", "fold-29", "fold-43"})
        self.assertNotEqual(starts["fold-17"][1], starts["fold-29"][1])
        self.assertLess(starts["fold-29"][0], next(t for key, ev, t, _ in events
                                                   if key == "fold-17" and ev == "end"))
        self.assertTrue(all(gpu in {"GPU-0","GPU-1"} for _, _, _, gpu in events))
        records = queue.attempt_records(self.output / "scheduler")
        self.assertEqual([j["exit"] for j in records if j["task"] == "fold-29"], [1])
        self.assertGreater(queue.gpu_hours(records), 0)
        self.assertEqual(self.run_queue(), 0)
        events = [json.loads(l) for l in self.events.read_text().splitlines()]
        self.assertEqual([e[0] for e in events if e[1] == "start"].count("fold-17"), 1)
        self.assertEqual([e[0] for e in events if e[1] == "start"].count("fold-29"), 2)
        self.assertEqual([e[0] for e in events if e[1] == "start"].count("all-17"), 1)
        self.assertEqual(self.run_queue(), 0)
        self.assertEqual(len(events), len(self.events.read_text().splitlines()))

    def test_budget_stops_before_launch(self):
        # A failed manual two-GPU invocation and an interrupted probe are still charged.
        prior = self.output / "baseline-s17/nnUNet_results" / queue.FOLD / "timing/validate/earlier"
        prior.mkdir(parents=True)
        (prior / "config").write_text("PRIMUS_NUM_GPUS=2\n")
        (prior / "wall_seconds.txt").write_text("1800\n")
        (prior / "exit_status.txt").write_text("1\n")
        probe = self.output / "calibration/earlier/account.json"
        probe.parent.mkdir(parents=True)
        probe.write_text(json.dumps(dict(finished=False, allowance_gpu_hours=.5, run_gpu_hours=0)))
        self.args.spent_gpu_hours = 14.1
        self.assertEqual(self.run_queue(), 2)
        self.assertFalse(self.events.exists())

    def test_restart_adopts_inflight_job(self):
        journal = self.output / "scheduler"
        journal.mkdir(parents=True)
        p = queue.launch(self.root, journal, self.output, self.root / "experiments/fold0-data",
                         self.cards[0], "fold-17", 17, 3600, 1)
        try:
            self.assertEqual(self.run_queue(), 0)
        finally:
            p.wait(timeout=3)
        events = [json.loads(l) for l in self.events.read_text().splitlines()]
        self.assertEqual([e[0] for e in events if e[1] == "start"].count("fold-17"), 1)

    def test_inventory_respects_visibility_and_compute_processes(self):
        devices = "0, GPU-aa, ABC, 50000, 0\n1, GPU-bb, ABC, 50000, 0\n2, GPU-cc, ABC, 50000, 0\n"
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="1,GPU-cc"), patch.object(
            queue.subprocess, "check_output", side_effect=[devices, "GPU-bb, 123456\n"]
        ):
            cards = queue.gpu_inventory()
        self.assertEqual([g.uuid for g in cards], ["GPU-bb", "GPU-cc"])
        self.assertEqual([g.uuid for g in cards if g.idle()], ["GPU-cc"])

    def test_calibrated_groups_and_card_time(self):
        calibration = dict(gpu_name="model", jobs_per_gpu=2, min_free_mib=19000,
                           single_patches_per_second=10, concurrent_patches_per_second=11)
        jobs = ["a","b","c"]
        groups = queue.assign(self.cards[:2], jobs.copy(), calibration)
        self.assertEqual([g for _, g in groups], [["a","c"],["b"]])
        calibration["concurrent_patches_per_second"] = 10.4
        self.assertEqual([g for _, g in queue.assign(self.cards[:2], jobs.copy(), calibration)], [["a"],["b"]])
        rows = [dict(gpu="0", start=100, seconds=7, on_gpu=False),
                dict(gpu="0", start=102, seconds=8, limit_seconds=15, on_gpu=True),
                dict(gpu="1", start=102, seconds=3, on_gpu=False)]
        self.assertEqual(queue.gpu_hours(rows) * 3600, 13)
        self.assertEqual(queue.gpu_hours(rows, reserve=True) * 3600, 20)

    def test_failed_group_retries_solo(self):
        calibration = self.output / "calibration/latest.json"
        calibration.parent.mkdir(parents=True)
        calibration.write_text(json.dumps(dict(gpu_name="model", jobs_per_gpu=2, min_free_mib=19000,
                                               single_patches_per_second=10, concurrent_patches_per_second=12,
                                               per_job_estimate_gpu_hours=5, calibration_gpu_hours=.1)))
        self.cards = self.cards[:1]
        with patch.dict(os.environ, FAIL_KEY="fold-17"):
            self.assertEqual(self.run_queue(), 1)
        self.assertEqual(self.run_queue(), 0)
        records = queue.attempt_records(self.output / "scheduler")
        self.assertEqual([r["group"] for r in records if r["task"] == "fold-17"], [2, 1])

    def test_release_during_cpu_scoring_and_preserve_old_ddp(self):
        old = self.root / "experiments/baseline-s17/nnUNet_results" / queue.FOLD / "timing/train/old"
        old.mkdir(parents=True)
        (old / "config").write_text("PRIMUS_NUM_GPUS=2\n")
        (old / "wall_seconds.txt").write_text("10\n")
        self.cards = self.cards[:1]
        with patch.dict(os.environ, SLOW_CPU="fold-17"):
            self.assertEqual(self.run_queue(), 0)
        events = [json.loads(l) for l in self.events.read_text().splitlines()]
        t = {(key, event): at for key, event, at, _ in events}
        self.assertLess(t["fold-29", "start"], t["fold-17", "end"])
        self.assertTrue((self.root / "experiments/development-stats/baseline-s17/nnUNet_results/fold0_report.json").is_file())
        self.assertEqual((old / "wall_seconds.txt").read_text(), "10\n")


if __name__ == "__main__":
    unittest.main()
