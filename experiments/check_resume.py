"""Restore a live run's atomic nnU-Net checkpoint on one CPU thread and compare its saved state."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent


def check(source, scratch):
    config = sorted(source.parent.glob("timing/train/*/config"))[-1]
    env = dict(line.split("=", 1) for line in config.read_text().splitlines())
    os.environ.update(PRIMUS_SEED=env["PRIMUS_SEED"], nnUNet_raw=env["nnUNet_raw"],
                      nnUNet_preprocessed=env["nnUNet_preprocessed"], nnUNet_results=str(scratch / "results"),
                      nnUNet_extTrainer=str(HERE.parent / "trainers"), CUDA_VISIBLE_DEVICES="",
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    import torch
    from nnunetv2.run.run_training_from_pretrained import pretrained_trainer_from_args
    from nnunetv2.utilities.checkpoints import assert_checkpoints_equal, load_checkpoint_file

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # A new best may replace the live path between the trainer load and the independent comparison.
    snapshot = scratch / source.name
    shutil.copyfile(source, snapshot)
    saved = load_checkpoint_file(str(snapshot), map_location="cpu")
    init = saved["init_args"]
    trainer = pretrained_trainer_from_args(
        init["plans"]["dataset_name"], init["configuration"], init["fold"], saved["trainer_name"],
        init["plans"]["plans_name"], from_scratch=False, continue_training=True,
        overwrite_ckpt_path=None, device=torch.device("cpu"),
    )
    trainer.load_checkpoint(str(snapshot))
    weights = trainer.network.state_dict()
    optimizer = trainer.optimizer.state_dict()
    assert_checkpoints_equal(saved["network_weights"], weights)
    assert_checkpoints_equal(saved["optimizer_state"]["state"], optimizer["state"])
    for expected, actual in zip(saved["optimizer_state"]["param_groups"], optimizer["param_groups"], strict=True):
        assert_checkpoints_equal(expected["params"], actual["params"])
    assert_checkpoints_equal(saved["logging"], trainer.logger.get_checkpoint())
    assert_checkpoints_equal(saved["_best_ema"], trainer._best_ema)
    assert_checkpoints_equal(saved["inference_allowed_mirroring_axes"], trainer.inference_allowed_mirroring_axes)
    states = list(optimizer["state"].values())
    steps = sorted({int(s["step"].item()) for s in states})
    counts = Counter(k for state in states for k, value in state.items() if torch.is_tensor(value))
    scaler = saved["grad_scaler_state"]
    if (trainer.use_pretrained_weights or not isinstance(trainer.optimizer, torch.optim.AdamW) or
            trainer.current_epoch != saved["current_epoch"] or len(saved["logging"]["train_losses"]) != trainer.current_epoch or
            min(steps) <= 0 or not scaler or scaler["scale"] <= 0 or
            trainer.grad_scaler is not None or torch.cuda.is_initialized()):
        raise ValueError("Unexpected state after CPU checkpoint restore")
    return {"source": str(source), "seed": trainer.training_seed, "current_epoch": trainer.current_epoch,
            "preprocessed": env["nnUNet_preprocessed"], "restore_device": str(trainer.device),
            "network_state_tensors_equal": len(weights), "optimizer": type(trainer.optimizer).__name__,
            "optimizer_parameters_with_state": len(states), "optimizer_state_tensors_equal": dict(counts),
            "optimizer_steps": steps, "learning_rates": [g["lr"] for g in optimizer["param_groups"]],
            "logging_epochs_equal": len(saved["logging"]["train_losses"]), "best_ema": float(trainer._best_ema),
            "mirroring_axes": list(trainer.inference_allowed_mirroring_axes), "saved_grad_scaler": scaler,
            "cpu_grad_scaler": None, "optimizer_updates_performed": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    source = args.checkpoint.resolve(strict=True)
    with TemporaryDirectory(prefix="primus-resume-") as directory:
        record = check(source, Path(directory))
    kind = source.stem.removeprefix("checkpoint_")
    path = HERE / "seed-check" / f"resume-s{record['seed']}-{kind}-e{record['current_epoch']}.json"
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
