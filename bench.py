import argparse
from copy import deepcopy
from datetime import datetime, timezone
import os
from pathlib import Path
from time import perf_counter, sleep
from uuid import uuid4

import numpy as np
import torch
import torch.distributed as dist
from nnunetv2.run.run_training import init_ddp_process_group
from nnunetv2.run.run_training_from_pretrained import get_trainer_from_args, pretrained_trainer_from_args
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from torch.nn.parallel import DistributedDataParallel

from report import benchmark_directory
from run import CONFIGURATION, DATASET, PLANS, TRAINER, write_json


def synchronize(device):
    torch.cuda.synchronize(device)
    if dist.is_initialized():
        dist.barrier()


def unwrapped_network(network):
    if isinstance(network, DistributedDataParallel):
        network = network.module
    return getattr(network, "_orig_mod", network)


def optimizer_step(trainer, parameter):
    return int(trainer.optimizer.state.get(parameter, {}).get("step", 0))


def scale(trainer):
    return trainer.grad_scaler.get_scale() if trainer.grad_scaler is not None else None


def summarize(seconds):
    return {
        "mean": float(np.mean(seconds)),
        "p50": float(np.percentile(seconds, 50)),
        "p95": float(np.percentile(seconds, 95)),
    }


def measure(step, dataloader, count, device, label):
    synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    waits = []
    losses = []
    started_utc = datetime.now(timezone.utc).isoformat()
    with torch.cuda.nvtx.range(label):
        start = perf_counter()
        for _ in range(count):
            before_batch = perf_counter()
            batch = next(dataloader)
            before_step = perf_counter()
            metrics = step(batch)
            torch.cuda.synchronize(device)
            losses.append(float(metrics["loss"]))
            times.append(perf_counter() - before_batch)
            waits.append(before_step - before_batch)
        wall_seconds = perf_counter() - start
    result = {
        "wall_seconds": wall_seconds,
        "started_utc": started_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "step_samples_seconds": times,
        "loader_wait_samples_seconds": waits,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
        "mean_loss": float(np.mean(losses)),
    }
    if not np.isfinite(losses).all():
        raise RuntimeError("The measured steps produced a non-finite loss")
    return result


def aggregate(phases, global_batch_size):
    steps = len(phases[0]["step_samples_seconds"])
    wall_seconds = max(phase["wall_seconds"] for phase in phases)
    result = {
        "steps": steps,
        "wall_seconds": wall_seconds,
        "started_utc": min(phase["started_utc"] for phase in phases),
        "completed_utc": max(phase["completed_utc"] for phase in phases),
        "patches_per_second": global_batch_size * steps / wall_seconds,
        "step_seconds": summarize(np.max([phase["step_samples_seconds"] for phase in phases], axis=0)),
        "loader_wait_seconds": summarize(np.max([phase["loader_wait_samples_seconds"] for phase in phases], axis=0)),
        "peak_allocated_mib": max(phase["peak_allocated_mib"] for phase in phases),
        "peak_reserved_mib": max(phase["peak_reserved_mib"] for phase in phases),
        "mean_loss": float(np.mean([phase["mean_loss"] for phase in phases])),
    }
    if "optimizer_updates" in phases[0]:
        counts = {phase["optimizer_updates"] for phase in phases}
        scales = {phase["amp_scale_end"] for phase in phases}
        if len(counts) != 1 or len(scales) != 1:
            raise RuntimeError(f"Ranks disagree on optimizer updates or AMP scale: {phases}")
        result["optimizer_updates"] = counts.pop()
        result["optimizer_skips"] = steps - result["optimizer_updates"]
        result["amp_scale_end"] = scales.pop()
    return result


def probe_gradients(trainer, loss, parameters):
    loss_scale = 128.0
    (loss * loss_scale).backward()
    network_parameters = list(trainer.network.parameters())
    torch._foreach_div_([p.grad for p in network_parameters if p.grad is not None], loss_scale)
    norm = torch.nn.utils.clip_grad_norm_(network_parameters, 1)
    if not torch.isfinite(norm):
        raise RuntimeError("Fixed-batch probe produced a non-finite gradient norm")
    return {name: tensor.grad.detach().clone() for name, tensor in parameters.items()}


def probe_adamw_delta(trainer, parameter, gradient):
    sample = torch.nn.Parameter(parameter.detach().clone())
    group = trainer.optimizer.param_groups[0]
    kwargs = {key: group[key] for key in ("lr", "betas", "eps", "weight_decay", "amsgrad", "fused")}
    optimizer = torch.optim.AdamW([sample], **kwargs)
    optimizer.state[sample] = {name: value.clone() for name, value in trainer.optimizer.state[parameter].items()}
    sample.grad = gradient
    optimizer.step()
    return sample.detach() - parameter.detach()


def relative_errors(measured, expected, tolerance, name):
    errors = {}
    for key, reference in expected.items():
        residual = (measured[key] - reference).norm()
        error = float(residual / reference.norm().clamp_min(1e-8))
        if not np.isfinite(error) or error > tolerance:
            raise RuntimeError(f"Fixed-batch {key} {name} relative error {error:.6g} exceeds {tolerance}")
        errors[key] = error
    return errors


def fixed_batch_probe(trainer):
    # Use the same post-augmentation patches and disable stochastic depth for this probe.
    trainer.on_validation_epoch_start()
    model = unwrapped_network(trainer.network)
    output_loss = getattr(trainer.loss, "_orig_mod", trainer.loss)
    reference_loss = deepcopy(output_loss)
    reference_loss.dc.ddp = False
    batch = next(trainer.dataloader_train)
    image = batch["data"].to(trainer.device)
    target = batch["target"].to(trainer.device)
    full_image, full_target = image, target
    if trainer.is_ddp:
        images = [torch.empty_like(image) for _ in range(trainer.world_size)]
        targets = [torch.empty_like(target) for _ in range(trainer.world_size)]
        dist.all_gather(images, image)
        dist.all_gather(targets, target)
        full_image, full_target = torch.cat(images), torch.cat(targets)

    parameters = {
        name: next(getattr(model, name).parameters()) for name in ("down_projection", "eva", "up_projection")
    }
    trainer.optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda"):
        expected = reference_loss(model(full_image), full_target)
    reference_gradients = probe_gradients(trainer, expected, parameters)
    trainer.optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda"):
        measured = output_loss(trainer.network(image), target)
    gradients = probe_gradients(trainer, measured, parameters)
    trainer.optimizer.zero_grad(set_to_none=True)
    loss = measured.detach().clone()
    if trainer.is_ddp:
        dist.all_reduce(loss, op=dist.ReduceOp.AVG)
    torch.testing.assert_close(loss, expected.detach(), rtol=0.002, atol=0.0002)
    reference_updates = {
        name: probe_adamw_delta(trainer, parameter, reference_gradients[name]) for name, parameter in parameters.items()
    }
    updates = {name: probe_adamw_delta(trainer, parameter, gradients[name]) for name, parameter in parameters.items()}
    return {
        "reference_loss": float(expected.detach()),
        "loss": float(loss),
        "gradient_relative_errors": relative_errors(gradients, reference_gradients, 0.03, "gradient"),
        "adamw_delta_relative_errors": relative_errors(updates, reference_updates, 0.03, "AdamW update"),
    }


def checkpoint_roundtrip(trainer, parameter):
    path = Path(trainer.output_folder) / "checkpoint_latest.safetensors"
    current_epoch = trainer.current_epoch
    expected_state = {name: value.detach().clone() for name, value in trainer.optimizer.state[parameter].items()}
    expected_weight = parameter.detach().clone()
    expected_scaler = scale(trainer)
    trainer.save_checkpoint(str(path))
    synchronize(trainer.device)
    trainer._shutdown_dataloaders()
    trainer.dataloader_train = trainer.dataloader_val = None

    resumed = pretrained_trainer_from_args(
        DATASET, CONFIGURATION, 0, TRAINER, PLANS,
        from_scratch=False, continue_training=True, overwrite_ckpt_path=None, device=trainer.device,
    )
    try:
        resumed.load_checkpoint(str(path))
        restored = next(unwrapped_network(resumed.network).up_projection.parameters())
        torch.testing.assert_close(restored, expected_weight, rtol=0, atol=0)
        for name, value in expected_state.items():
            torch.testing.assert_close(resumed.optimizer.state[restored][name], value, rtol=0, atol=0)
        if scale(resumed) != expected_scaler or resumed.current_epoch != current_epoch + 1:
            raise RuntimeError("The roundtrip checkpoint did not restore the expected epoch and AMP scale")

        restored_updates = optimizer_step(resumed, restored)
        resumed.on_train_start()
        resumed.on_train_epoch_start()
        for attempt in range(1, 4):
            loss = float(resumed.train_step(next(resumed.dataloader_train))["loss"])
            updates = optimizer_step(resumed, restored) - restored_updates
            replicas = [(loss, updates)]
            if resumed.is_ddp:
                replicas = [None] * resumed.world_size
                dist.all_gather_object(replicas, (loss, updates))
            if not all(np.isfinite(rank_loss) for rank_loss, _ in replicas):
                raise RuntimeError(f"Resumed step {attempt} produced a non-finite loss: {replicas}")
            if any(rank_updates != updates for _, rank_updates in replicas):
                raise RuntimeError(f"Ranks disagree on resumed optimizer updates: {replicas}")
            if updates == 1:
                return {
                    "path": str(path),
                    "epoch": resumed.current_epoch,
                    "optimizer_updates": restored_updates,
                    "continued_steps_attempted": attempt,
                    "continued_optimizer_updates": updates,
                    "continued_loss": loss,
                }
        raise RuntimeError("The resumed trainer made no AdamW update in three steps")
    finally:
        resumed._shutdown_dataloaders()


def run_rank(args, device):
    start = perf_counter()
    if args.seed is None:
        torch.manual_seed(12345)
    trainer = get_trainer_from_args(DATASET, CONFIGURATION, 0, TRAINER, PLANS, device)
    try:
        trainer.on_train_start()
        trainer_startup = perf_counter() - start
        if args.seed is None:
            torch.manual_seed(12345 + trainer.global_rank)
        trainer.on_train_epoch_start()
        model = unwrapped_network(trainer.network)
        parameter = next(model.up_projection.parameters())
        losses = []
        start = perf_counter()
        for _ in range(args.warmup):
            losses.append(float(trainer.train_step(next(trainer.dataloader_train))["loss"]))
        warmup_seconds = perf_counter() - start
        if not np.isfinite(losses).all():
            raise RuntimeError("The warmup produced a non-finite loss")
        warmup_updates = optimizer_step(trainer, parameter)
        if args.start_gate:
            torch.cuda.synchronize(device)
            (Path(os.environ["nnUNet_results"]) / "ready").touch()
            ready_at = perf_counter()
            while not args.start_gate.is_file():
                if perf_counter() - ready_at > 600:
                    raise TimeoutError("The benchmark coordinator did not release the start gate")
                sleep(0.05)
        train = []
        for _ in range(args.repeats):
            previous_updates = optimizer_step(trainer, parameter)
            trial = measure(trainer.train_step, trainer.dataloader_train, args.steps, device, "primus_train_measure")
            trial["optimizer_updates"] = optimizer_step(trainer, parameter) - previous_updates
            trial["amp_scale_end"] = scale(trainer)
            train.append(trial)
        if not optimizer_step(trainer, parameter):
            raise RuntimeError("AdamW made no parameter updates")

        validation = None
        if args.val_steps:
            trainer.on_validation_epoch_start()
            with torch.no_grad():
                for _ in range(args.val_warmup):
                    trainer.validation_step(next(trainer.dataloader_val))
                validation = measure(
                    trainer.validation_step, trainer.dataloader_val, args.val_steps, device, "primus_val_measure"
                )

        fixed = fixed_batch_probe(trainer) if args.fixed_batch_probe else None
        checkpoint = checkpoint_roundtrip(trainer, parameter) if args.checkpoint_roundtrip else None
        return {
            "rank": trainer.global_rank,
            "gpu": torch.cuda.get_device_name(device),
            "local_batch_size": trainer.batch_size,
            "foreground_oversampling": trainer.oversample_foreground_percent,
            "trainer_startup_seconds": trainer_startup,
            "train_warmup_seconds": warmup_seconds,
            "compile": trainer._do_i_compile(),
            "warmup_optimizer_updates": warmup_updates,
            "train": train,
            "validation": validation,
            "checkpoint_roundtrip": checkpoint,
            "fixed_batch_probe": fixed,
        }
    finally:
        trainer._shutdown_dataloaders()


def main():
    parser = argparse.ArgumentParser(description="Benchmark the official KiTS23 trainer with one or two GPUs.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--start-gate", type=Path, help="Wait for this file after warmup for simultaneous benchmarks")
    parser.add_argument("--val-steps", type=int, default=50)
    parser.add_argument("--val-warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=os.environ.get("PRIMUS_SEED") or None,
                        help="Control model and data randomness with the seeded training protocol. "
                             "Defaults to PRIMUS_SEED, or the original throughput mode if unset.")
    parser.add_argument("--checkpoint-roundtrip", action="store_true")
    parser.add_argument("--fixed-batch-probe", action="store_true")
    args = parser.parse_args()
    if args.seed is not None:
        if not 0 <= args.seed < 2**32:
            parser.error("--seed must be between 0 and 4294967295")
        os.environ["PRIMUS_SEED"] = str(args.seed)
    if min(args.warmup, args.val_steps, args.val_warmup) < 0 or min(args.steps, args.repeats) < 1:
        parser.error("step counts must be nonnegative, with --steps and --repeats at least 1")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size not in (1, 2):
        parser.error("launch with one or two local processes")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = True
    if world_size == 2:
        init_ddp_process_group(device, backend="nccl", init_method="env://")

    try:
        data_root = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline"))
        started_utc = datetime.now(timezone.utc).isoformat()
        os.environ.setdefault("nnUNet_raw", str(data_root / "nnUNet_raw"))
        os.environ.setdefault("nnUNet_preprocessed", str(data_root / "nnUNet_preprocessed"))
        os.environ.setdefault("nnUNet_extTrainer", str(Path(__file__).resolve().parent / "trainers"))
        job_id = os.environ.get("TORCHELASTIC_RUN_ID") or uuid4().hex[:8]
        results = Path(os.environ.get("nnUNet_results") or data_root / "nnUNet_results")
        folder = args.output_dir or benchmark_directory(results, args.seed) / job_id
        folder.mkdir(parents=True, exist_ok=True)
        os.environ["nnUNet_results"] = str(folder.resolve())
        rank_result = run_rank(args, device)
        ranks = [rank_result]
        if dist.is_initialized():
            ranks = [None] * world_size
            dist.all_gather_object(ranks, rank_result)
        global_batch = sum(rank["local_batch_size"] for rank in ranks)
        if global_batch != 2:
            raise RuntimeError(f"Expected global batch 2, got {global_batch}")
        report = {
            "world_size": world_size,
            "compile": rank_result["compile"],
            "compile_config": {
                "nnUNet_compile": os.environ.get("nnUNet_compile"),
                "TORCHINDUCTOR_CACHE_DIR": os.environ.get("TORCHINDUCTOR_CACHE_DIR"),
                "TORCH_LOGS": os.environ.get("TORCH_LOGS"),
            },
            "nnUNet_n_proc_DA": get_allowed_n_proc_DA(),
            "global_batch_size": global_batch,
            "started_utc": started_utc,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "pytorch": torch.__version__,
            "cuda": torch.version.cuda,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "warmup_steps": args.warmup,
            "torch_initialization_seed": 12345 if args.seed is None else args.seed,
            "training_seed": args.seed,
            "trainer_startup_seconds": max(rank["trainer_startup_seconds"] for rank in ranks),
            "train_warmup_seconds": max(rank["train_warmup_seconds"] for rank in ranks),
            "validation_warmup_steps": args.val_warmup,
            "ranks": ranks,
            "train": [aggregate([rank["train"][i] for rank in ranks], global_batch) for i in range(args.repeats)],
            "validation": aggregate([rank["validation"] for rank in ranks], global_batch) if args.val_steps else None,
            "checkpoint_roundtrip": rank_result["checkpoint_roundtrip"],
            "fixed_batch_probe": rank_result["fixed_batch_probe"],
        }
        if rank_result["rank"] == 0:
            report_path = folder / "benchmark.json"
            write_json(report, report_path)
            print(f"Benchmark results: {report_path}", flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
