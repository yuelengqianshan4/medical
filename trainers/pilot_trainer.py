from checkpoint_io import StagedBestCheckpoint
from colipri_trainer import COLIPRIPrimusTrainer


class FifteenEpochPilot:
    """Train through the final warmup epoch with the original update schedule."""

    def on_train_start(self):
        self.num_epochs = 15
        super().on_train_start()
        self.print_to_log_file("Matched pilot, 15 epochs of the original 150-epoch schedule")


class COLIPRIPilotBaseline(FifteenEpochPilot, StagedBestCheckpoint, COLIPRIPrimusTrainer):
    pass
