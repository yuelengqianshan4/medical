"""Preserve the first and last six Primus blocks and repeat a pair from the middle."""
from safetensors import safe_open
from torch import nn

from checkpoint_io import StagedBestCheckpoint
from colipri_trainer import COLIPRIPrimusTrainer
from loop_trainer import _Tail
from pilot_trainer import FifteenEpochPilot


class COLIPRIMiddleTrainer(StagedBestCheckpoint, COLIPRIPrimusTrainer):
    middle_start, middle_end = 6, 10
    source_pair = (6, 9)
    core_initializers = (0, 1)
    calls = (0, 1, 0, 1)

    @classmethod
    def middle_sources(cls):
        return cls.source_pair

    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=False):
        network = super().build_network_architecture(
            plans_manager, configuration_manager, num_input_channels, num_output_channels, enable_deep_supervision
        )
        blocks = network.eva.blocks
        middle = range(cls.middle_start, cls.middle_end)
        layers = cls.middle_sources()
        if len(blocks) != 16 or not layers or len(set(layers)) != len(layers) or not set(layers).issubset(middle):
            raise ValueError(f"Expected distinct original middle blocks for 16-block Primus: {layers}")
        sources = tuple(layers[i] for i in cls.core_initializers)
        # Keep the selected original blocks first, so initializing independent copies cannot overwrite a source.
        slots = (*layers, *(i for i in middle if i not in layers))
        positions = tuple(middle)[:len(cls.calls)]
        group = _Tail(blocks, slots[:len(sources)], sources, positions, cls.calls)
        network.eva.blocks = nn.ModuleList([*blocks[:cls.middle_start], group, *blocks[cls.middle_end:]])
        return network

    @classmethod
    def load_pretrained_weights(cls, network, pretrained_weights_path, **_adaptation):
        prefix = "image_encoder.backbone."
        group = network.eva.blocks[cls.middle_start]
        state = network.state_dict()
        mapping = {}
        for key in state:
            if key.startswith("up_projection."):
                continue
            source = key
            if key.startswith("eva.blocks."):
                packed, leaf = key.removeprefix("eva.blocks.").split(".", 1)
                layer = int(packed)
                if layer == cls.middle_start:
                    core, leaf = leaf.removeprefix("cores.").split(".", 1)
                    layer = group.sources[int(core)]
                elif layer > cls.middle_start:
                    layer += cls.middle_end - cls.middle_start - 1
                source = f"eva.blocks.{layer}.{leaf}"
            mapping[key] = source

        expected = {source: tuple(state[key].shape) for key, source in mapping.items()}
        for layer in set(range(cls.middle_start, cls.middle_end)) - set(group.sources):
            for leaf, value in group.cores[0].state_dict().items():
                expected[f"eva.blocks.{layer}.{leaf}"] = tuple(value.shape)
        with safe_open(pretrained_weights_path, framework="pt", device="cpu") as checkpoint:
            actual = {key.removeprefix(prefix): tuple(checkpoint.get_slice(key).get_shape())
                      for key in checkpoint.keys() if key.startswith(prefix)}
            if actual != expected:
                missing = sorted(expected.keys() - actual.keys())
                extra = sorted(actual.keys() - expected.keys())
                shapes = sorted(key for key in actual.keys() & expected.keys() if actual[key] != expected[key])
                raise ValueError(f"COLIPRI backbone mismatch. Missing {missing}, extra {extra}, shape mismatch {shapes}")
            state.update({key: checkpoint.get_tensor(prefix + source) for key, source in mapping.items()})
            network.load_state_dict(state, strict=True)
        return network, False


class COLIPRIMiddleUntiedTrainer(COLIPRIMiddleTrainer):
    core_initializers = (0, 1, 0, 1)
    calls = (0, 1, 2, 3)


class COLIPRIMiddleShallowTrainer(COLIPRIMiddleTrainer):
    calls = (0, 1)


class COLIPRIMiddlePilotTrainer(FifteenEpochPilot, COLIPRIMiddleTrainer):
    pass


class COLIPRIMiddleUntiedPilotTrainer(FifteenEpochPilot, COLIPRIMiddleUntiedTrainer):
    pass


class COLIPRIMiddleShallowPilotTrainer(FifteenEpochPilot, COLIPRIMiddleShallowTrainer):
    pass
