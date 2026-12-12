"""Publish serialized single-GPU best checkpoints while the next epoch runs."""
from concurrent.futures import ThreadPoolExecutor
import errno
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import torch


def _publish_best(stage, destination):
    started = perf_counter()
    with stage as directory:
        with NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", delete=False) as f:
            temporary = Path(f.name)
        try:
            shutil.copy2(Path(directory) / destination.name, temporary)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return perf_counter() - started


class StagedBestCheckpoint:
    _best_publication = None

    def _wait_for_best_publication(self):
        if self._best_publication is not None:
            pool, future = self._best_publication
            started = perf_counter()
            try:
                elapsed = future.result()
            finally:
                pool.shutdown(wait=True)
                self._best_publication = None
            self.print_to_log_file(f"Best checkpoint published in {elapsed:.2f} s, waited {perf_counter() - started:.2f} s")

    def run_training(self):
        try:
            return super().run_training()
        finally:
            # Also drains the best written on an nnU-Net SIGUSR1 exit epoch.
            self._wait_for_best_publication()

    def _adamw_step_summary(self):
        if not isinstance(self.optimizer, torch.optim.AdamW):
            return None
        counters = []
        for group in self.optimizer.param_groups:
            for parameter in group["params"]:
                state = self.optimizer.state.get(parameter)
                if not state or "step" not in state:
                    return None
                counters.append(state["step"])
        if not counters:
            return None
        # Fused AdamW keeps these scalar counters on the training device.
        steps = torch.stack(counters).tolist()
        low, high = int(min(steps)), int(max(steps))
        if low != high:
            return None
        return {"trainer": type(self).__name__, "seed": self.training_seed,
                "completed_epochs": self.current_epoch,
                "training_iterations": self.current_epoch * self.num_iterations_per_epoch,
                "parameter_states": len(steps), "min_step": low, "max_step": high}

    def on_train_end(self):
        super().on_train_end()
        if (self.is_ddp or self.device.type != "cuda" or self.disable_checkpointing
                or self.num_epochs != 150 or self.current_epoch != self.num_epochs
                or self.training_seed is None
                or not (Path(self.output_folder) / "checkpoint_final.safetensors").is_file()):
            return
        summary = self._adamw_step_summary()
        if summary is None:
            self.print_to_log_file("Final optimizer does not have a common AdamW step across every parameter.")
        else:
            self.print_to_log_file("Final AdamW steps: " + json.dumps(summary))

    def save_checkpoint(self, filename):
        self._wait_for_best_publication()
        spool = os.environ.get("PRIMUS_CHECKPOINT_SPOOL")
        destination = Path(filename)
        if (not spool or self.is_ddp or self.disable_checkpointing or self.device.type != "cuda"
                or destination != Path(self.output_folder) / "checkpoint_best.safetensors"
                or destination.with_suffix(".pth").is_file()):
            return super().save_checkpoint(filename)

        # Primus AdamW stores two moments per parameter; allow room for the logger and header.
        required = 3 * sum(p.numel() * p.element_size() for p in self.network.parameters()) + 4 * 1024**2
        if shutil.disk_usage(spool).free < required:
            self.print_to_log_file("Local checkpoint spool has insufficient space, saving best directly")
            return super().save_checkpoint(filename)

        started = perf_counter()
        stage = None
        try:
            stage = TemporaryDirectory(dir=spool, prefix="primus-best-")
            super().save_checkpoint(str(Path(stage.name) / destination.name))
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="primus-best")
            try:
                future = pool.submit(_publish_best, stage, destination)
            except BaseException:
                pool.shutdown(wait=True)
                raise
            self._best_publication = pool, future
            stage = None  # The publisher owns the completed snapshot.
        except OSError as exc:
            if exc.errno not in (errno.ENOSPC, errno.EDQUOT):
                raise
            if stage is not None:
                stage.cleanup()
                stage = None
            self.print_to_log_file("Local checkpoint spool filled during serialization, saving best directly")
            return super().save_checkpoint(filename)
        finally:
            if stage is not None:
                stage.cleanup()
        self.print_to_log_file(f"Best checkpoint staged in {perf_counter() - started:.2f} s")
