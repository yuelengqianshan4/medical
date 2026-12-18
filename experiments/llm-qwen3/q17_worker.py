"""GPU 1 worker for EXP-Q17 (Step-0, Stage-2 training, Stage-2 endpoint) for P-G and PO-G."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from overnight_worker import DATA2, R, RestartWriter, approved, requested
from study_runtime import FOLDS, OUT, S0, admission, disk, gpu, load, now, put, teacher, windows
from study_score import BATCH, evaluate_arm, restore


def train_stage2(arm):
    import numpy as np
    import torch
    from qwen3_comfold.eval_dist import evaluate
    from qwen3_comfold.trainer import check_stage, train

    _, h2 = approved()
    check_stage(arm, 2, approved=True, decision=h2)
    folder = OUT / "stage2" / arm
    manifest = load(DATA2 / "summary.json")
    assert manifest["state"] == "passed" and manifest["seed"] == 17
    assert manifest["verification"]["residual_matches"] == 0 and manifest["verification"]["disjoint_document_ids"]
    ids = torch.from_numpy(np.load(DATA2 / "train.npy", allow_pickle=False)).long()
    stream = DATA2.name + "/" + manifest["utc"]
    steps = 2048
    assert tuple(ids.shape) == (steps * 16, 1025)
    if requested():
        return 75
    adm = admission(arm, BATCH)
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
        result = train(
            student, t, ids, arm=arm, stage=2, output_dir=folder, dev=dev,
            batch_size=BATCH, stream_id=stream, admission=adm, approved=True,
            decision=h2, resume=restart if restart.exists() else None,
            handoff=handoff, save_restart=writer.save,
        )
        writer.finish()
    assert restart.stat().st_size > 0
    put(
        R / f"CHECKPOINT_stage2_{arm}.json",
        phase="stage2", arm=arm, update=result["update"],
        targets=result["update"] * 16384, restart=str(restart), bytes=restart.stat().st_size,
        handoff=result.get("handoff", False), stream=stream, disk_free_gib=disk(),
    )
    if result.get("handoff"):
        return 75
    assert result["update"] == steps and result["post_warmup_20_targets_s"] > 0
    assert (folder / "endpoint.pt").is_file()
    put(folder / "train.json", **result, targets=steps * 16384, memory=adm.sample("train_end"))
    return 0


if __name__ == "__main__":
    action, arm = sys.argv[1:]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    approved()
    assert arm in ("P-G", "PO-G")
    if action == "step0":
        evaluate_arm(arm, False, output=S0, handoff=requested)
    elif action == "train":
        sys.exit(train_stage2(arm))
    elif action == "endpoint":
        evaluate_arm(arm, True, output=OUT / "stage2", handoff=requested)
    else:
        raise ValueError(f"Unknown action {action!r}")
