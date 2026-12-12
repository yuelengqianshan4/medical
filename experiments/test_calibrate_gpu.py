"""Exercise synchronized calibration and failure accounting without CUDA."""
from contextlib import redirect_stdout
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import calibrate_gpu as calibration
from schedule_baseline import GPU


WORKER = """from pathlib import Path
from datetime import datetime, timezone
import json, sys, time

args = sys.argv
folder = Path(args[args.index('--output-dir') + 1])
gate = Path(args[args.index('--start-gate') + 1])
(folder / 'ready').touch()
while not gate.exists():
    time.sleep(0.005)
if Path('fail').exists() and folder.name.endswith('s29'):
    sys.exit(9)
start = datetime.now(timezone.utc).isoformat()
time.sleep(0.25)
end = datetime.now(timezone.utc).isoformat()
trial = dict(started_utc=start, completed_utc=end, steps=20, optimizer_updates=20,
             mean_loss=0.5, peak_reserved_mib=12000)
(folder / 'benchmark.json').write_text(json.dumps(dict(world_size=1, global_batch_size=2, train=[trial])))
"""


class CalibrationTest(unittest.TestCase):
    def test_overlapping_updates_required(self):
        phase = dict(started_utc="2026-12-02T00:00:00+00:00", completed_utc="2026-12-02T00:00:10+00:00",
                     steps=100, optimizer_updates=100, mean_loss=0.5)
        solo = dict(world_size=1, global_batch_size=2, train=[phase])
        self.assertEqual(calibration.group_rate([solo, solo]), 40.0)
        late = dict(solo, train=[dict(phase, started_utc="2026-12-02T00:00:09+00:00")])
        with self.assertRaisesRegex(ValueError, "overlap"):
            calibration.group_rate([solo, late])
        with self.assertRaisesRegex(ValueError, "optimizer updates"):
            calibration.group_rate([dict(solo, train=[dict(phase, optimizer_updates=99)])])

    def test_two_card_waves_and_failed_probe_cost(self):
        cards = [GPU(i, f"GPU-{i}", "probe", 96000, 0, False) for i in (0, 1)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "run.sh").write_text('exec python3 worker.py "$@"\n')
            (root / "worker.py").write_text(WORKER)
            (root / "Dataset220_KiTS2023/COLIPRIPlans_3d_fullres").mkdir(parents=True)
            dest = root / "calibration"
            with (patch.object(calibration, "ROOT", root),
                  patch.object(calibration, "gpu_inventory", return_value=cards),
                  redirect_stdout(io.StringIO())):
                calibration.calibrate(dest, root, 0.05, 2, 4.5)
                valid = json.loads((dest / "latest.json").read_text())
                self.assertEqual(valid["jobs_per_gpu"], 2)
                self.assertEqual(len(valid["measurements"]["2"]), 2)
                self.assertGreater(valid["run_gpu_hours"], 0)
                (root / "fail").touch()
                with self.assertRaisesRegex(RuntimeError, "Benchmark exited 9"):
                    calibration.calibrate(dest, root, 0.05, 2, 4.5)
            failed = json.loads((dest / "latest.json").read_text())
            self.assertEqual(failed["jobs_per_gpu"], 1)
            self.assertTrue(failed["finished"])
            self.assertGreater(failed["run_gpu_hours"], 0)
            self.assertAlmostEqual(failed["calibration_gpu_hours"], valid["run_gpu_hours"] + failed["run_gpu_hours"])


if __name__ == "__main__":
    unittest.main()
