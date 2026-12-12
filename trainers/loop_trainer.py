"""COLIPRI tail sharing and its compute- and parameter-matched controls."""
from torch import nn
from safetensors import safe_open

from checkpoint_io import StagedBestCheckpoint
from colipri_trainer import COLIPRIPrimusTrainer
from pilot_trainer import FifteenEpochPilot


class _Tail(nn.Module):
    """Apply pretrained EVA cores at fixed logical depths with their original DropPath."""

    def __init__(self, original, core_slots, sources, positions, calls):
        super().__init__()
        self.sources = sources
        self.calls = calls
        self.cores = nn.ModuleList([original[i] for i in core_slots])
        for core, slot, source in zip(self.cores, core_slots, sources, strict=True):
            if core.gamma_1 is None or core.gamma_2 is None:
                raise ValueError("COLIPRI tail requires EVA LayerScale on both residual branches")
            if slot != source:
                core.load_state_dict(original[source].state_dict())
        self.attention_drop = nn.ModuleList([original[i].drop_path1 for i in positions])
        self.mlp_drop = nn.ModuleList([original[i].drop_path2 for i in positions])

    def forward(self, x, rope=None):
        for i, core_index in enumerate(self.calls):
            core = self.cores[core_index]
            x = x + self.attention_drop[i](core.gamma_1 * core.attn(core.norm1(x), rope=rope))
            x = x + self.mlp_drop[i](core.gamma_2 * core.mlp(core.norm2(x)))
        return x


class COLIPRILoopTrainer(StagedBestCheckpoint, COLIPRIPrimusTrainer):
    core_slots = (12, 15)
    sources = (12, 15)
    positions = (12, 13, 14, 15)
    calls = (0, 1, 0, 1)

    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=False):
        network = super().build_network_architecture(
            plans_manager, configuration_manager, num_input_channels, num_output_channels, enable_deep_supervision
        )
        original = network.eva.blocks
        if len(original) != 16:
            raise ValueError(f"Expected a 16-block COLIPRI encoder, got {len(original)}")
        tail = _Tail(original, cls.core_slots, cls.sources, cls.positions, cls.calls)
        network.eva.blocks = nn.ModuleList([*original[:12], tail])
        return network

    @staticmethod
    def load_pretrained_weights(network, pretrained_weights_path, **_adaptation):
        prefix = "image_encoder.backbone."
        tail = network.eva.blocks[-1]
        state = network.state_dict()
        mapping = {}
        for key in state:
            if key.startswith("up_projection."):
                continue
            if key.startswith("eva.blocks.12.cores."):
                index, leaf = key.removeprefix("eva.blocks.12.cores.").split(".", 1)
                mapping[key] = f"eva.blocks.{tail.sources[int(index)]}.{leaf}"
            else:
                mapping[key] = key

        expected = {source: tuple(state[key].shape) for key, source in mapping.items()}
        # Validate the two unused source blocks as part of the released 16-block checkpoint.
        for i in (13, 14):
            for leaf, tensor in network.eva.blocks[0].state_dict().items():
                expected[f"eva.blocks.{i}.{leaf}"] = tuple(tensor.shape)
        with safe_open(pretrained_weights_path, framework="pt", device="cpu") as checkpoint:
            actual = {key.removeprefix(prefix): tuple(checkpoint.get_slice(key).get_shape())
                      for key in checkpoint.keys() if key.startswith(prefix)}
            if expected != actual:
                missing = sorted(expected.keys() - actual.keys())
                extra = sorted(actual.keys() - expected.keys())
                shapes = sorted(k for k in expected.keys() & actual.keys() if expected[k] != actual[k])
                raise ValueError(f"COLIPRI backbone mismatch. Missing {missing}, extra {extra}, shape mismatch {shapes}")
            state.update({key: checkpoint.get_tensor(prefix + source) for key, source in mapping.items()})
            network.load_state_dict(state, strict=True)
        return network, False


class COLIPRIUntiedTrainer(COLIPRILoopTrainer):
    core_slots = (12, 13, 14, 15)
    sources = (12, 15, 12, 15)
    calls = (0, 1, 2, 3)


class COLIPRIShallowTrainer(COLIPRILoopTrainer):
    positions = (12, 15)
    calls = (0, 1)


class COLIPRILoopPilotTrainer(FifteenEpochPilot, COLIPRILoopTrainer):
    pass


class COLIPRIUntiedPilotTrainer(FifteenEpochPilot, COLIPRIUntiedTrainer):
    pass


class COLIPRIShallowPilotTrainer(FifteenEpochPilot, COLIPRIShallowTrainer):
    pass
