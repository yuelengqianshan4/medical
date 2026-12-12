import os
import random
from time import perf_counter

import numpy as np
import torch
from batchgenerators.dataloading.multi_threaded_augmenter import MultiThreadedAugmenter
from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform
from dynamic_network_architectures.architectures.primus import Primus
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.nnUNetTrainer.pretraining.pretrainedTrainer import (
    PretrainedTrainer_Primus_150ep,
)
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from safetensors import safe_open


class COLIPRIPrimusTrainer(PretrainedTrainer_Primus_150ep):
    training_seed: int | None = None

    def initialize(self):
        seed = os.environ.get("PRIMUS_SEED")
        self.training_seed = int(seed) if seed else None
        if self.training_seed is not None:
            if not 0 <= self.training_seed < 2**32:
                raise ValueError("PRIMUS_SEED must be between 0 and 4294967295")
            random.seed(self.training_seed)
            np.random.seed(self.training_seed)
            torch.manual_seed(self.training_seed)
            self.print_to_log_file(f"Training seed {self.training_seed}")
        super().initialize()

    def on_train_epoch_start(self):
        if self.training_seed is not None:
            stream = np.random.SeedSequence([self.training_seed, self.global_rank, self.current_epoch, 0])
            python_seed, numpy_seed, torch_seed = map(int, stream.generate_state(3))
            random.seed(python_seed)
            np.random.seed(numpy_seed)
            torch.manual_seed(torch_seed)
        super().on_train_epoch_start()

    @staticmethod
    def get_training_transforms(*args, **kwargs):
        transforms = PretrainedTrainer_Primus_150ep.get_training_transforms(*args, **kwargs)
        if os.environ.get("PRIMUS_SEED"):
            for step in transforms.transforms:
                if isinstance(getattr(step, "transform", None), GaussianBlurTransform):
                    # Timing-based FFT selection changes float32 rounding between runs.
                    step.transform.benchmark = False
        return transforms

    def get_dataloaders(self):
        if self.training_seed is None:
            return super().get_dataloaders()
        workers = get_allowed_n_proc_DA()
        if workers == 0:
            return super().get_dataloaders()

        patch_size = self.configuration_manager.patch_size
        scales = self._get_deep_supervision_scales()
        rotation, dummy_2d, initial_patch, mirror_axes = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        labels = self.label_manager
        transform_args = dict(is_cascaded=self.is_cascaded, foreground_labels=labels.foreground_labels,
                              regions=labels.foreground_regions if labels.has_regions else None,
                              ignore_label=labels.ignore_label)
        train_transform = self.get_training_transforms(
            patch_size, rotation, scales, mirror_axes, dummy_2d,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm, **transform_args,
        )
        val_transform = self.get_validation_transforms(scales, **transform_args)
        train_set, val_set = self.get_tr_and_val_datasets()

        def ordered_loader(dataset, crop_size, transform, count, stream):
            loader = nnUNetDataLoader(
                dataset, self.batch_size, crop_size, patch_size, labels, transforms=transform,
                oversample_foreground_percent=self.oversample_foreground_percent,
                probabilistic_oversampling=self.probabilistic_oversampling,
            )
            # On resume start a distinct stream at the checkpoint's epoch.
            sequence = np.random.SeedSequence([self.training_seed, self.global_rank, self.current_epoch, stream])
            return MultiThreadedAugmenter(
                loader, None, count, num_cached_per_queue=1, seeds=sequence.generate_state(count).tolist(),
                pin_memory=self.device.type == "cuda", wait_time=0.002,
            )

        train = ordered_loader(train_set, initial_patch, train_transform, workers, 1)
        val = ordered_loader(val_set, patch_size, val_transform, max(1, workers // 2), 2)
        self.print_to_log_file(f"Ordered augmentation workers {workers}, starting epoch {self.current_epoch}")
        next(train)
        next(val)
        return train, val

    def perform_actual_validation(self, save_probabilities: bool = False):
        if os.environ.get("PRIMUS_DEFER_VALIDATION") == "1":
            self.print_to_log_file("Final validation deferred to a separate nnU-Net validation run.")
            return
        started = perf_counter()
        super().perform_actual_validation(save_probabilities)
        if self.global_rank == 0:
            self.print_to_log_file(f"Final sliding-window validation wall seconds {perf_counter() - started:.2f}")

    @staticmethod
    def build_network_architecture(
        plans_manager,
        configuration_manager,
        num_input_channels,
        num_output_channels,
        enable_deep_supervision=False,
    ) -> Primus:
        return Primus(
            input_channels=num_input_channels,
            num_classes=num_output_channels,
            **configuration_manager.network_arch_init_kwargs,
        )

    @staticmethod
    def load_pretrained_weights(
        network: Primus, pretrained_weights_path: str, **_adaptation
    ) -> tuple[Primus, bool]:
        # Primus has already initialized the segmentation decoder. Compare every
        # other state entry against the released backbone before transferring it.
        prefix = "image_encoder.backbone."
        state = network.state_dict()
        expected = {key for key in state if not key.startswith("up_projection.")}
        with safe_open(pretrained_weights_path, framework="pt", device="cpu") as checkpoint:
            source = {
                key.removeprefix(prefix): key
                for key in checkpoint.keys()
                if key.startswith(prefix)
            }
            missing = sorted(expected - source.keys())
            unexpected = sorted(source.keys() - expected)
            mismatched = []
            for key in sorted(expected & source.keys()):
                checkpoint_shape = tuple(checkpoint.get_slice(source[key]).get_shape())
                model_shape = tuple(state[key].shape)
                if checkpoint_shape != model_shape:
                    mismatched.append(f"{key} (checkpoint {checkpoint_shape}, model {model_shape})")
            if missing or unexpected or mismatched:
                raise RuntimeError(
                    f"COLIPRI backbone mismatch in {pretrained_weights_path}\n"
                    f"Missing tensors: {missing}\n"
                    f"Unexpected tensors: {unexpected}\n"
                    f"Shape mismatches: {mismatched}"
                )

            state.update({key: checkpoint.get_tensor(source[key]) for key in source})
            network.load_state_dict(state, strict=True)

        print(f"Transferred {len(source)} COLIPRI backbone tensors. Primus decoder initialized for segmentation.")
        return network, False
