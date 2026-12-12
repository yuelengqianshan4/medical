"""Compare simultaneous GPU measurements inside completed Primus training epochs."""
import argparse
from bisect import bisect_left, bisect_right
import csv
from datetime import datetime
import json
from pathlib import Path
import re
from statistics import mean, median


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIELDS = {"sm_mhz": "clocks.current.sm [MHz]", "power_w": "power.draw [W]",
          "temperature_c": "temperature.gpu", "gpu_active_pct": "utilization.gpu [%]",
          "memory_active_pct": "utilization.memory [%]"}


def read_run(launch, cutoff):
    fold = (ROOT / launch["trainer_debug"]).parent
    log, = fold.glob("training_log_*.txt")
    csv_path, = (fold / "timing").glob("gpu-*.csv")
    epochs = []
    for line in log.read_text().splitlines():
        match = re.fullmatch(r"(\S+ [\d:.]+): Epoch (\d+|time: ([\d.]+) s)\s*", line)
        if not match:
            continue
        timestamp = datetime.fromisoformat(match[1])
        if timestamp > cutoff:
            break
        if match[3] is None:
            epoch, start = int(match[2]), timestamp
        elif epoch >= 5:
            epochs.append((epoch, start, timestamp, float(match[3])))
    # A running sampler may have written only the first part of its last row.
    lines = csv_path.read_text().rsplit("\n", 1)[0].splitlines()
    samples = []
    for row in csv.DictReader(lines, skipinitialspace=True):
        when = datetime.strptime(row["timestamp"], "%Y/%m/%d %H:%M:%S.%f")
        if when > cutoff:
            break
        samples.append((when, int(row["index"]), [float(row[f]) for f in FIELDS.values()]))
    gpu, = {r[1] for r in samples}
    if not epochs:
        raise ValueError(f"No complete epoch after warm-up before {cutoff} at {fold}")
    return {"task": launch.get("task", "fold-" + str(launch["seed"])), "gpu_index": gpu,
            "gpu_uuid": launch["gpu_uuid"], "training_log": str(log.relative_to(ROOT)),
            "gpu_csv": str(csv_path.relative_to(ROOT)), "epochs": epochs, "samples": samples}


def compare(runs):
    left, right = sorted(runs, key=lambda r: r["gpu_index"])
    start = max(r["epochs"][0][1] for r in runs)
    end = min(r["epochs"][-1][2] for r in runs)
    # Both timestamps in each pair must lie within one uninterrupted epoch on each GPU.
    epoch_starts = [[e[1] for e in r["epochs"]] for r in runs]
    right_times = [row[0] for row in right["samples"]]
    selected = []
    for row in left["samples"]:
        a = row[0]
        if not start <= a <= end:
            continue
        j = bisect_left(right_times, a)
        neighbours = right["samples"][max(0, j-1):j+1]
        other = min(neighbours, key=lambda r: abs(r[0]-a))
        b = other[0]
        low, high = min(a, b), max(a, b)
        if (high-low).total_seconds() > 2.5:
            continue
        for run, starts in zip(runs, epoch_starts):
            i = bisect_right(starts, low) - 1
            if i < 0 or high > run["epochs"][i][2]:
                break
        else:
            selected.append((row, other))
    if not selected or len({b[0] for _, b in selected}) != len(selected):
        raise ValueError("No comparable pairs or repeated telemetry sample")
    output = []
    full_durations = []
    for gpu, run in enumerate((left, right)):
        durations = [(e[0], e[3]) for e in run["epochs"] if start <= e[1] and e[2] <= end]
        full_durations.append(dict(durations))
        data = [pair[gpu][2] for pair in selected]
        stats = {name: round(mean(col), 6) for name, col in zip(FIELDS, zip(*data))}
        output.append({k: run[k] for k in ("task", "gpu_index", "gpu_uuid", "training_log", "gpu_csv")}
                      | {"samples": len(data), "mean": stats, "first_full_epoch": durations[0][0],
                         "last_full_epoch": durations[-1][0], "full_epochs": len(durations),
                         "mean_epoch_s": round(mean(d for _, d in durations), 3),
                         "median_epoch_s": round(median(d for _, d in durations), 3)})
    common_ids = sorted(full_durations[0].keys() & full_durations[1].keys())
    seconds = [mean(d[i] for i in common_ids) for d in full_durations]
    return {"common_start": start.isoformat(), "common_end": end.isoformat(),
            "maximum_pair_offset_s": max(abs((a[0]-b[0]).total_seconds()) for a, b in selected),
            "gpu0_extra_mean_epoch_percent": round(100*(output[0]["mean_epoch_s"]/output[1]["mean_epoch_s"]-1), 3),
            "same_epoch_ids": {"first": common_ids[0], "last": common_ids[-1], "count": len(common_ids),
                               "mean_seconds_gpu0_gpu1": [round(s, 3) for s in seconds],
                               "gpu0_extra_percent": round(100*(seconds[0]/seconds[1]-1), 3)},
            "gpus": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", type=datetime.fromisoformat, required=True,
                        help="Inclusive upper bound in Shanghai local time, e.g. 2026-12-02T17:30:00")
    args = parser.parse_args()
    provenance = HERE / "train-stats/provenance"
    records = [("first_wave", "record.json", "captured_launches"), ("second_wave", "second_wave.json", "launches")]
    result = {"until_shanghai": args.until.isoformat()}
    for name, filename, key in records:
        launches = json.loads((provenance / filename).read_text())[key]
        result[name] = compare([read_run(row, args.until) for row in launches])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
