"""Approved seed-17 controls and fresh long runs on the released card."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time

from study_runtime import ROOT, OUT, FOLDS, DATA, S0, admission, disk, gpu, load, now, put, teacher, windows
from study_score import BATCH, evaluate_arm, restore

R = OUT / "receipts"
DATA2 = ROOT / "data/packed_stage2_seed17"
Q4 = Path("/dev/shm/defusal_q2/q4_ct_queue.json")
REQUEST = OUT / "q4ct.request"


class RestartWriter:
    """Copy a single optimizer snapshot to host memory before the next update."""
    def __init__(self, executor):
        self.executor = executor
        self.pending = None

    def finish(self):
        if self.pending is not None:
            self.pending.result()
            self.pending = None

    def save(self, path, state):
        import torch
        from torch.utils._pytree import tree_map_only
        from qwen3_comfold.trainer import _save
        self.finish()
        available = next(s for s in Path("/proc/meminfo").read_text().splitlines()
                         if s.startswith("MemAvailable:"))
        # The update-2 reload reads this file immediately. Keep that boundary synchronous.
        if state["update"] == 2 or int(available.split()[1]) < 64 * 1024**2:
            _save(path, state)
            return
        frozen = tree_map_only(torch.Tensor, lambda t: t.detach().to(device="cpu", copy=True), state)
        self.pending = self.executor.submit(_save, path, frozen)


def requested():
    if REQUEST.exists():
        return True
    try:
        return time.time() - Q4.stat().st_mtime < 90 and load(Q4).get("phase") == "waiting_exclusive"
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def approved():
    gate = load(R / "H1.json")
    h2 = load(R / "H2.json")["decision"]
    assert gate["passed"] and gate["complete"] and gate["arms"] == 26
    assert h2["stage2_eligible"] and h2["kl_ci"][1] < 0 and h2["nll_difference"] <= 0
    selection = gate["selection_only"]
    assert selection["selected"] == "B3" and selection["track_b_eligible"]
    assert selection["relative_kl_reduction"] > .2
    return selection, h2


def train_arm(phase, arm):
    from qwen3_comfold.trainer import train, check_stage
    selection, h2 = approved()
    stage = 2 if phase == "stage2" else 1
    decision = h2 if stage == 2 else selection
    check_stage(arm, stage, approved=True, decision=decision)
    folder = OUT / phase / arm
    if stage == 2:
        import numpy as np
        import torch
        manifest = load(DATA2 / "summary.json")
        assert manifest["state"] == "passed" and manifest["seed"] == 17
        assert manifest["verification"]["residual_matches"] == 0 and manifest["verification"]["disjoint_document_ids"]
        ids = torch.from_numpy(np.load(DATA2 / "train.npy", allow_pickle=False)).long()
        stream = DATA2.name + "/" + manifest["utc"]
        steps = 2048
    else:
        ids, _ = windows("train")
        stream = DATA.name + "/" + load(DATA / "summary.json")["utc"]
        steps = 256
    assert tuple(ids.shape) == (steps * 16, 1025)
    if requested():
        return 75
    adm = admission(arm, BATCH)
    from qwen3_comfold.eval_dist import evaluate
    t = teacher()
    student = restore(t, arm, FOLDS / (arm + ".pt"))
    gpu(t)
    gpu(student)
    x, packs = windows("dev")
    def dev(model, update):
        disk()
        record = evaluate(t, model, x, packs, batch_size=BATCH, tile_rows=128)
        print(now(), arm, "DEV", update, record["kl"], record["nll"], flush=True)
        put(folder / f"dev_{update}.json", update=update, **record)
        return record
    restart = folder / "restart.pt"
    def handoff():
        disk()
        return requested()
    with ThreadPoolExecutor(max_workers=1) as executor:
        writer = RestartWriter(executor)
        result = train(student, t, ids, arm=arm, stage=stage, output_dir=folder, dev=dev,
                       batch_size=BATCH, stream_id=stream, admission=adm, approved=True,
                       decision=decision, resume=restart if restart.exists() else None,
                       handoff=handoff, save_restart=writer.save)
        writer.finish()
    assert restart.stat().st_size > 0
    put(R / f"CHECKPOINT_{phase}_{arm}.json", phase=phase, arm=arm, update=result["update"],
        targets=result["update"]*16384, restart=str(restart), bytes=restart.stat().st_size,
        handoff=result.get("handoff",False), stream=stream, disk_free_gib=disk())
    if result.get("handoff"):
        return 75
    assert result["update"] == steps and result["post_warmup_20_targets_s"] > 0
    assert (folder / "endpoint.pt").is_file()
    put(folder / "train.json", **result, targets=steps*16384, memory=adm.sample("train_end"))
    return 0


if __name__ == "__main__":
    phase, arm, action = sys.argv[1:]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    approved()
    assert arm in {"stage1b": ("A-S","J-S","I-B","P-B","J-B","J-BG","B2","B3"),
                   "stage2": ("A-G","J-G")}[phase]
    if action == "train":
        sys.exit(train_arm(phase, arm))
    assert action == "endpoint"
    evaluate_arm(arm, True, output=OUT / phase, handoff=requested)
