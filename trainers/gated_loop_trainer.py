"""Append a zero-gated second pass through the last two pretrained EVA blocks."""
from copy import deepcopy

import torch
from torch import nn

from checkpoint_io import StagedBestCheckpoint
from colipri_trainer import COLIPRIPrimusTrainer
from pilot_trainer import FifteenEpochPilot


class _GatedTail(nn.Module):
    def __init__(self, original, untied):
        super().__init__()
        self.original = original
        self.extra = deepcopy(original) if untied else None
        self.alpha = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(self, x, rope=None):
        h = self.original[1](self.original[0](x, rope=rope), rope=rope)
        blocks = self.original if self.extra is None else self.extra
        z = blocks[1](blocks[0](h, rope=rope), rope=rope)
        return h + self.alpha * (z - h)


class COLIPRIGatedTrainer(StagedBestCheckpoint, COLIPRIPrimusTrainer):
    untied = False

    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=False):
        network = super().build_network_architecture(
            plans_manager, configuration_manager, num_input_channels, num_output_channels, enable_deep_supervision
        )
        blocks = network.eva.blocks
        if len(blocks) != 16:
            raise ValueError(f"Expected a 16-block COLIPRI encoder, got {len(blocks)}")
        network.eva.blocks = nn.ModuleList([*blocks[:14], _GatedTail(blocks[14:], cls.untied)])
        return network

    @staticmethod
    def load_pretrained_weights(network, pretrained_weights_path, **adaptation):
        blocks = network.eva.blocks
        tail = blocks[-1]
        # Expose the native 16-block layout for the baseline's strict backbone transfer.
        network.eva.blocks = nn.ModuleList([*blocks[:-1], *tail.original])
        try:
            _, mismatch = COLIPRIPrimusTrainer.load_pretrained_weights(network, pretrained_weights_path, **adaptation)
        finally:
            network.eva.blocks = blocks
        if tail.extra is not None:
            tail.extra.load_state_dict(tail.original.state_dict(), strict=True)
        return network, mismatch


class COLIPRIGatedUntiedTrainer(COLIPRIGatedTrainer):
    untied = True


class COLIPRIGatedPilotTrainer(FifteenEpochPilot, COLIPRIGatedTrainer):
    pass


class COLIPRIGatedUntiedPilotTrainer(FifteenEpochPilot, COLIPRIGatedUntiedTrainer):
    pass
