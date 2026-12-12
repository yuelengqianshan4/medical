"""Replay the historical fold-0 scores and a cross-checkpoint negative control."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter


ROOT = Path(__file__).resolve().parents[2]
FOLD = Path("Dataset220_KiTS2023/COLIPRIPrimusTrainer__COLIPRIPlans__3d_fullres/fold_0")


def main():
    data = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")).resolve()
    source = data / "nnUNet_results" / FOLD
    historical = source / "validation"
    alternate = data / "perf_results/validation_check" / FOLD / "validation"
    replacements = ["case_00009.nii.gz", "case_00010.nii.gz", "case_00011.nii.gz"]
    with TemporaryDirectory(prefix="primus-score-") as tmp:
        out = Path(tmp) / FOLD / "validation"
        out.mkdir(parents=True)
        checkpoint = "checkpoint_final.safetensors"
        (out.parent / checkpoint).symlink_to(source / checkpoint)
        for path in [*historical.glob("*.nii.gz"), historical / "summary.json"]:
            (out / path.name).symlink_to(path)
        env = {
            **os.environ, "nnUNet_raw": str(data / "nnUNet_raw"),
            "nnUNet_preprocessed": str(data / "nnUNet_preprocessed"), "nnUNet_results": tmp,
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        }
        command = [sys.executable, str(ROOT / "run.py"), "evaluate", "--validation"]
        start = perf_counter()
        subprocess.run(command, env=env, check=True)
        for name in ("summary_regions.json", "summary_labels.json"):
            observed, expected = [json.loads((folder / name).read_text(), parse_constant=lambda _: None)
                                  for folder in (out, historical)]
            for summary in (observed, expected):
                summary["metric_per_case"] = {
                    Path(case["prediction_file"]).name: case["metrics"] for case in summary["metric_per_case"]
                }
            if observed != expected:
                raise ValueError(f"Historical scores differ in {name}")
        print(f"98 cases matched in {perf_counter() - start:.2f} seconds", flush=True)
        for name in replacements:
            destination = out / name
            timestamp = destination.stat().st_mtime_ns
            destination.unlink()
            shutil.copyfile(alternate / name, destination)
            os.utime(destination, ns=(timestamp, timestamp))
        start = perf_counter()
        mixed = subprocess.run(command, env=env, text=True, capture_output=True)
        print(mixed.stderr, end="")
        if mixed.returncode == 0 or "Recomputed region counts disagree" not in mixed.stderr or (out / "dice.json").exists():
            raise ValueError("The mixed-checkpoint control did not invalidate the accepted score")
        print(f"Mixed predictions rejected in {perf_counter() - start:.2f} seconds", flush=True)


if __name__ == "__main__":
    main()
