"""Stage C. The guarded single-rank worker imports run() after selecting its GPU."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256, file_digest
import json
import math
import os
from pathlib import Path
from time import perf_counter, sleep, time

import numpy as np
import torch
from torch import nn
from batchgenerators.dataloading.multi_threaded_augmenter import MultiThreadedAugmenter
from trainers.colipri_trainer import COLIPRIPrimusTrainer
from com_model import Encoder, Loop

DATASETS = {"Lung": "Dataset006_Lung", "Hepatic": "Dataset008_HepaticVessel", "KiTS23": "Dataset220_KiTS2023"}
KINDS = {"H_6x2": "6x2-IndepOddEven", "H_4x3": "4x3"}
EXPECTED_SHA = {
    "S0": "97d66586507d1f48577b5149777d02e12d25787435a2a295cac5563df9291c14",
    "H_6x2": "88994512d9f4b83bf0a963b370a2af42f3fb45f8faae9529f6b9fb042994edb0",
    "H_4x3": "b71a288171d3fdfbc1c098ed86ebb30b53ecf5741485234da711c9105eb078aa",
}
GATE_STRIDE = 11521  # Same deterministic token/channel subsampling as Stage B.


def checked_sha(path, arm):
    with Path(path).open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    if digest != EXPECTED_SHA[arm]:
        raise ValueError(f"{arm} input checkpoint SHA256 mismatch: {digest}")
    return digest


def hash_tensor(h, t):
    h.update(str((tuple(t.shape), t.dtype)).encode())
    h.update(memoryview(t.detach().contiguous().cpu().numpy()).cast("B"))


def hash_batch(h, batch):
    # Read-only, in order. Hash the actual augmented tensors seen by train_step,
    # after the repository's ordered_loader has consumed its warmup batch.
    h.update(json.dumps(list(map(str, batch["keys"]))).encode())
    hash_tensor(h, batch["data"])
    hash_tensor(h, batch["target"])


def decoder_sha(model):
    h = sha256()
    for key, tensor in model.up_projection.state_dict().items():
        h.update(key.encode())
        hash_tensor(h, tensor)
    return h.hexdigest()


class LoopSeg(nn.Module):
    def __init__(self, native, kind):
        super().__init__()
        self.encoder = Loop(Encoder(native.down_projection, native.eva), kind)
        self.up_projection = native.up_projection
        self.requires_grad_(True)

    def forward(self, x):
        # Primus-M, 8^3 patch embedding, no register tokens or patch dropout.
        grid = tuple(d // 8 for d in x.shape[2:])
        tokens = self.encoder(x)
        return self.up_projection(tokens.transpose(1, 2).reshape(x.shape[0], 864, *grid))


class ObservedScaler(torch.amp.GradScaler):
    """Observe unscaled, pre-clip gradients without replacing Primus.train_step."""
    def unscale_(self, optimizer):
        super().unscale_(optimizer)
        gradients = [p.grad for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        self.grad_norm = nn.utils.get_total_norm(gradients)


class UpdateTracker:
    """Read the fused AdamW step counter. A step post-hook also fires on AMP skips."""
    def __init__(self, model, optimizer):
        self.optimizer = optimizer
        self.counter_param = next(model.up_projection.parameters())
        self.updates = 0
        self.params, self.initial = [], []
        if isinstance(model, LoopSeg):
            enc = model.encoder
            self.params = [p for mod in (enc.a, enc.b, enc.memory.D, enc.memory.U) for p in mod.parameters()]
            ids = {id(p) for p in self.params}
            group, = optimizer.param_groups
            group["params"] = [p for p in group["params"] if id(p) not in ids]
            optimizer.add_param_group({**group, "params": self.params, "weight_decay": 0.0})
            self.initial = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def after_step(self, loss, grad_norm, scale_before, scale_after):
        if not math.isfinite(loss) or not math.isfinite(scale_after) or scale_after <= 0:
            raise FloatingPointError(f"Nonfinite loss or invalid AMP scale, loss={loss}, scale={scale_after}")
        step = int(self.optimizer.state[self.counter_param]["step"].item())
        if step == self.updates and scale_after < scale_before:
            return False
        if step != self.updates + 1 or scale_after < scale_before:
            raise RuntimeError("AdamW step count and GradScaler disagree")
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"Nonfinite norm on a successful optimizer update: {grad_norm}")
        self.updates = step
        if self.params:
            base, factors = self.optimizer.param_groups
            if base["lr"] != factors["lr"] or factors["weight_decay"] != 0:
                raise RuntimeError("Incorrect factor LR or weight decay")
            torch._foreach_lerp_(self.params, self.initial, 0.05 * factors["lr"])
        return True

    @torch.no_grad()
    def relative_drift(self):
        if not self.params:
            return None
        delta = torch._foreach_sub(self.params, self.initial)
        return float(nn.utils.get_total_norm(delta) / nn.utils.get_total_norm(self.initial))


class StageC_S0(COLIPRIPrimusTrainer):
    arm = "S0"

    def publish(self, status, **fields):
        self.report.update(fields, status=status, steps=self.steps, updated_at=time())
        tmp = self.progress_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.report, indent=2, allow_nan=False) + "\n")
        tmp.replace(self.progress_path)
        print(self.dataset, self.arm, self.steps, status, flush=True)

    def on_train_start(self):
        self.save_every = 5  # Native latest checkpoints include epoch 15 before the barrier.
        super().on_train_start()
        if (self.training_seed, self.num_epochs, self.num_iterations_per_epoch,
                self.num_val_iterations_per_epoch, self.warmup_duration_whole_net,
                self.initial_lr, self.weight_decay, self.enable_deep_supervision,
                self.oversample_foreground_percent, self.probabilistic_oversampling, self.batch_size
                ) != (17, 150, 250, 50, 15, 1e-4, 0.05, False, 0.33, False, 2):
            raise RuntimeError("Unexpected native training recipe")
        if self.is_ddp or not self._do_i_compile() or not self.grad_scaler.is_enabled():
            raise RuntimeError("Expected compiled, single-rank CUDA AMP")
        for loader, workers in ((self.dataloader_train, 12), (self.dataloader_val, 6)):
            if not isinstance(loader, MultiThreadedAugmenter) or loader.num_processes != workers:
                raise RuntimeError("Unexpected ordered loader or worker count")
        self.model = self.network._orig_mod
        eva = self.model.eva if self.arm == "S0" else self.model.encoder.eva
        for name in ("drop_path1", "drop_path2"):
            rates = [getattr(getattr(block, name), "drop_prob", 0.0) for block in eva.blocks]
            if not np.allclose(rates, np.linspace(0, 0.2, 16)):
                raise RuntimeError(f"Unexpected {name} schedule")
        if not all(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError("Frozen parameters in whole-network training")
        scaler = ObservedScaler("cuda")
        scaler.load_state_dict(self.grad_scaler.state_dict())
        self.grad_scaler = scaler
        self.tracker = UpdateTracker(self.model, self.optimizer)
        self.train_stream, self.val_stream = sha256(), sha256()
        self.publish("training", decoder_sha256=decoder_sha(self.model),
                     parameters=sum(p.numel() for p in self.model.parameters()),
                     proximal_parameters=sum(p.numel() for p in self.tracker.params),
                     train_worker_seeds=self.dataloader_train.seeds, val_worker_seeds=self.dataloader_val.seeds,
                     loss=type(self.loss._orig_mod).__name__, drop_path=rates, gate_stride=GATE_STRIDE,
                     patch_size=self.configuration_manager.patch_size, batch_size=self.batch_size,
                     oversample_foreground_percent=self.oversample_foreground_percent,
                     output_folder=str(self.output_folder), seed=self.training_seed)

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        if self.optimizer is not self.tracker.optimizer:
            raise RuntimeError("Lost AdamW moments at scheduler transition")
        self.train_losses, self.norms, self.gates = [], [], []
        self.epoch_start = perf_counter()
        self.wait_s = 0.0

    def summary(self):
        if not torch.isfinite(nn.utils.get_total_norm([p.detach() for p in self.model.parameters()])):
            raise FloatingPointError("Model contains nonfinite parameters")
        gate = None
        if self.gates:
            values = torch.cat(self.gates)
            gate = torch.quantile(values, values.new_tensor([0.1, 0.5, 0.9])).tolist()
        return dict(
            train_loss=float(np.mean(self.train_losses)),
            grad_norm=float(np.mean(self.norms)) if self.norms else None,
            lr=self.optimizer.param_groups[0]["lr"],
            updates=self.tracker.updates, amp_skipped=self.steps - self.tracker.updates,
            stream_sha256=self.train_stream.hexdigest(), val_stream_sha256=self.val_stream.hexdigest(),
            memory_gate_delta_p10_p50_p90=gate, proximal_delta_rel_l2=self.tracker.relative_drift(),
            peak_allocated_mib=torch.cuda.max_memory_allocated(self.device) / 2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved(self.device) / 2**20,
        )

    def barrier(self, name, **metrics):
        release = self.progress_path.parent / f"{self.dataset}_{name}.release"
        self.publish("waiting_" + name, **metrics)
        started = perf_counter()
        while not release.is_file():
            if self.exit_training_flag:
                raise InterruptedError("Stop requested at " + name)
            sleep(0.25)
        self.publish("training")
        self.wait_s += perf_counter() - started

    def train_step(self, batch):
        pending = self.digest_pool.submit(hash_batch, self.train_stream, batch)
        before = self.grad_scaler.get_scale()
        result = super().train_step(batch)
        pending.result()
        self.steps += 1
        loss = float(result["loss"])
        norm = float(self.grad_scaler.grad_norm)
        if self.tracker.after_step(loss, norm, before, self.grad_scaler.get_scale()):
            self.norms.append(norm)
        self.train_losses.append(loss)
        if self.arm != "S0":
            deltas = self.model.encoder.deltas
            if len(deltas) != self.model.encoder.loops - 1:
                raise RuntimeError("Missing loop memory outputs")
            self.gates.extend(d.flatten()[::GATE_STRIDE].clone() for d in deltas)
        if self.steps == 1:
            self.barrier("step1", **self.summary())
            self.paired_start = perf_counter()
        elif self.steps == 21:
            torch.cuda.synchronize(self.device)
            elapsed = perf_counter() - self.paired_start
            if not self.tracker.updates:
                raise FloatingPointError("All first 21 iterations skipped by AMP")
            self.barrier("step20", **self.summary(), steps_per_second=20 / elapsed,
                         concurrent_steps_per_second=20 / elapsed, concurrent_step_seconds=elapsed,
                         concurrent_iterations=[2, 21])
        return result

    def validation_step(self, batch):
        pending = self.digest_pool.submit(hash_batch, self.val_stream, batch)
        result = super().validation_step(batch)
        pending.result()
        if not math.isfinite(float(result["loss"])):
            raise FloatingPointError("Nonfinite validation loss")
        return result

    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
        self.train_s = perf_counter() - self.epoch_start - self.wait_s

    def on_epoch_end(self):
        epoch = self.current_epoch + 1
        pseudo = float(self.logger.get_value("mean_fg_dice", step=-1))
        if not math.isfinite(pseudo) or not self.norms:
            raise FloatingPointError(f"Invalid pseudo-Dice or zero successful updates in epoch {epoch}")
        if epoch == 1 or epoch % 5 == 0:
            metrics = dict(self.summary(), epoch=epoch, steps=self.steps, val_pseudo_dice=pseudo,
                           val_loss=float(self.logger.get_value("val_losses", step=-1)),
                           steps_per_second=self.num_iterations_per_epoch / self.train_s)
            self.report["history"].append(metrics)
        super().on_epoch_end()
        if epoch == 15:
            self.barrier("epoch15", **metrics)
        elif epoch == 1 or epoch % 5 == 0:
            self.publish("training", **metrics)


class StageCLoop(StageC_S0):
    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=False):
        native = super().build_network_architecture(plans_manager, configuration_manager, num_input_channels,
                                                    num_output_channels, enable_deep_supervision)
        return LoopSeg(native, KINDS[cls.arm])

    @staticmethod
    def load_pretrained_weights(network, pretrained_weights_path, **_adaptation):
        state = torch.load(pretrained_weights_path, map_location="cpu", weights_only=True)
        network.encoder.load_state_dict(state, strict=True)
        return network, False


class StageC_H_6x2(StageCLoop):
    arm = "H_6x2"


class StageC_H_4x3(StageCLoop):
    arm = "H_4x3"


TRAINERS = {cls.arm: cls for cls in (StageC_S0, StageC_H_6x2, StageC_H_4x3)}


def run(dataset, arm):
    root = Path(os.environ["OUT"])
    if root.resolve() != Path("/data2/primus-baseline/loop-v2/nnunet_stagec"):
        raise ValueError("Unexpected Stage C output root")
    for name in ("nnUNet_preprocessed", "nnUNet_results", "nnUNet_raw"):
        if Path(os.environ[name]).resolve() != root / name:
            raise ValueError(f"{name} outside Stage C")
    if os.environ.get("PRIMUS_SEED") != "17" or os.environ.get("PRIMUS_DEFER_VALIDATION") == "1":
        raise ValueError("Stage C requires seed 17 and final validation")
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    folder = root / "nnUNet_preprocessed" / DATASETS[dataset]
    plans = json.loads((folder / "COLIPRIPlans.json").read_bytes())
    cfg = plans["configurations"]["3d_fullres"]
    if (plans["dataset_name"], cfg["patch_size"], cfg["spacing"], cfg["batch_size"]) != (
            DATASETS[dataset], [160] * 3, [1] * 3, 2):
        raise ValueError("Unexpected Stage C plan")
    plans["continue_training"] = False
    if arm in KINDS:
        plans["pretrain_info"]["checkpoint_path"] = str(root.parent / "com_loop" / f"{arm}.pt")
    progress = root / f"{dataset}_{arm}_150ep.json"
    if progress.exists():
        raise FileExistsError(progress)
    trainer = TRAINERS[arm](plans, "3d_fullres", 0, json.loads((folder / "dataset.json").read_bytes()),
                            device=torch.device("cuda", 0))
    trainer.dataset, trainer.progress_path, trainer.steps = dataset, progress, 0
    trainer.report = dict(dataset=dataset, arm=arm, started_at=time(), history=[], epoch=0, val_pseudo_dice=None)
    try:
        if any(Path(trainer.output_folder).glob("checkpoint_*")):
            raise FileExistsError("Refusing to overwrite an existing checkpoint")
        source = plans["pretrain_info"]["checkpoint_path"]
        trainer.publish("initializing", checkpoint_path=source, source_sha256=checked_sha(source, arm))
        with ThreadPoolExecutor(max_workers=1) as trainer.digest_pool:
            trainer.run_training()
        if trainer.current_epoch != 150 or trainer.steps != 37500:
            raise RuntimeError("Incomplete native training")
        trainer.publish("validating")
        from native_eval import validate
        validate(trainer, dataset, arm)
        trainer.publish("done")
    except BaseException as exc:
        trainer.publish("failed", error=f"{type(exc).__name__}: {exc}")
        trainer._shutdown_dataloaders()
        raise
