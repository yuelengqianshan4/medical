"""The KiTS23 E1 crop/augmentation stream and its immutable attention targets."""
from collections import defaultdict
from pathlib import Path


SEED = 17
BATCH = 4
CACHED_STEPS = 3_750
LONG_STEPS = 18_750
PREFIX_STREAM_SHA = "845c706be74ca9420651bae51a7909abb72af60830bb70b8dcef2cdf5471df0f"
PREFIX_PLAN_SHA = "dc8b54a2acbd1180e2a4c36c4edd967de09523ec28328635d58abb5fcfccb833"
LONG_PLAN_SHA = "01fa72a0d45d4659d935cdfe627d460789f075f377c5132dea2c230c5077154e"
LONG_STREAM_SHA = "0da8c29a1c5d7c4ebfc4f80f4aad0844fb8f840d3763d03dd76686043e91c96d"
TARGET_CACHE_SHA = "27f4533e6b94bd1586d85c7a440a074296459c80435b831d0e0e600673a3fd15"


def cumulative_forced(step):
    return (132 * step + 50) // 100


def assign_training_origins(plan, fg_directory):
    """Extend e1_train.make_loader's global slot/coordinate policy to any step count."""
    import numpy as np
    import e1_train as e1

    by_case = defaultdict(list)
    for index, row in enumerate(plan):
        batch_index, slot = divmod(index, BATCH)
        step = batch_index + 1
        force = slot >= BATCH - e1.forced_count(step, "train")
        row.update(global_step=step, global_slot=slot, force_requested=force,
                   force_class=None, selected_voxel=None)
        by_case[row["case"]].append(row)
    for case, rows in by_case.items():
        bank = {}
        if any(row["force_requested"] for row in rows):
            with np.load(fg_directory / (case + ".npz"), allow_pickle=False) as archive:
                for label in (1, 2, 3):
                    points = archive[str(label)]
                    if points.ndim != 1 or points.dtype != np.uint32:
                        raise ValueError(f"Invalid coordinate bank for {case}, label {label}")
                    if len(points):
                        bank[label] = points
        for row in rows:
            shape = np.asarray(row["volume_shape"], dtype=np.int64)
            pad = np.maximum(0, 160 - shape)
            lower, upper = -pad // 2, shape + pad // 2 + pad % 2 - 160
            rng = np.random.default_rng(np.random.SeedSequence(
                [SEED, 2, 0, row["global_step"], row["global_slot"]]))
            if row["force_requested"]:
                if not bank:
                    raise ValueError(f"Cannot realize a locked foreground slot in {case}")
                label = tuple(bank)[int(rng.integers(len(bank)))]
                points = bank[label]
                voxel = np.array(np.unravel_index(int(points[int(rng.integers(len(points)))]), tuple(shape)))
                origin = np.clip(voxel - 80, lower, upper)
                row.update(force_class=label, selected_voxel=voxel.tolist())
            else:
                origin = rng.integers(lower, upper + 1)
            row["start"] = origin.tolist()


def training_stream(total, first, last, workers):
    import e1_train as e1
    import train_clean as clean
    from data_stage import make_crop_loader

    if total not in (CACHED_STEPS, LONG_STEPS) or not 1 <= first <= last <= total:
        raise ValueError(f"Invalid KiTS horizon or segment: {total}, {first}..{last}")
    # This reconstructs the actual historical train AND validation plans and verifies
    # the source CT inventory, both plan hashes and the augmentation source hash.
    historical, _, data, prefix_sha = clean.streams(workers if total == CACHED_STEPS else 0, 0)
    loader, _, _, prefix_meta = historical
    if (prefix_sha != PREFIX_STREAM_SHA or prefix_meta["plan_sha256"] != PREFIX_PLAN_SHA
            or prefix_meta["requested_slots"] != 4950):
        raise ValueError("The historical E1 15,000-crop prefix does not match")
    if total == LONG_STEPS:
        loader = make_crop_loader(batch_size=BATCH, num_workers=workers, n_batches=total, seed=SEED,
                                  split="train", data_dir=Path(data["data_dir"]), rank=0, world_size=1,
                                  prefetch_factor=2, pin_memory=True)
        assign_training_origins(loader.dataset.plan, e1.STAGE1_ROOT / "fg_atomic_v1")
        if e1.signature(loader.dataset.plan[:CACHED_STEPS * BATCH]) != PREFIX_PLAN_SHA:
            raise ValueError("Long stream does not reproduce every field of the locked 3,750-step plan")
    plan = loader.dataset.plan
    plan_sha = prefix_meta["plan_sha256"] if total == CACHED_STEPS else e1.signature(plan)
    stream_sha = prefix_sha if total == CACHED_STEPS else e1.signature(
        [e1.PROTOCOL, "extended-to-18750", prefix_sha, plan_sha])
    if total == LONG_STEPS and (plan_sha, stream_sha) != (LONG_PLAN_SHA, LONG_STREAM_SHA):
        raise ValueError("The 75,000-crop stream differs from the verified seed-17 Wave 3 plan")
    forced = sum(row["force_requested"] for row in plan)
    if len(plan) != total * BATCH or forced != cumulative_forced(total):
        raise ValueError("Wrong number of crops or forced-foreground slots")
    loader.dataset.plan = plan[(first - 1) * BATCH:last * BATCH]
    segment_forced = sum(row["force_requested"] for row in loader.dataset.plan)
    if segment_forced != cumulative_forced(last) - cumulative_forced(first - 1):
        raise ValueError("Segment foreground quota does not match its global steps")
    metadata = {"sample_stream_sha256": stream_sha, "plan_sha256": plan_sha, "seed": SEED,
                "prefix_stream_sha256": prefix_sha, "prefix_plan_sha256": PREFIX_PLAN_SHA,
                "prefix_patches": BATCH * CACHED_STEPS, "prefix_forced": 4950,
                "patches": total * BATCH, "forced": forced, "oversample_foreground_percent": .33,
                "segment_steps": [first, last], "segment_forced": segment_forced,
                "augmentation_key": "(17 << 32) | (one_based_step << 1) | 0",
                "post_teacher_student_seed": "17 + one_based_step", "queue_budget": loader.queue_budget}
    return loader, metadata, data, prefix_meta


class FrozenTargets:
    """Consume the archived prefix strictly read-only and compute every suffix on the actual augmented CT."""
    def __init__(self, device, head, data, prefix_meta, out):
        import torch
        import train_clean as clean

        # The CPU provenance validator never creates a private fallback directory.
        cache = clean.make_cache(torch.device("cpu"), data, prefix_meta, None, out)
        if (cache.readonly.name != TARGET_CACHE_SHA or cache.meta["gpu_model"] != torch.cuda.get_device_name(device)
                or not cache.readonly.is_dir()):
            raise ValueError("Expected the pinned E1 teacher cache and matching GPU architecture")
        self.device, self.head = device, head
        self.meta, self.directory = cache.meta, cache.readonly
        self.hits = self.computed = 0
        self.online = None

    def __call__(self, ct, rows, step):
        import torch
        import e1_train as e1

        if step <= CACHED_STEPS:
            key = e1.signature({"meta": self.meta, "step": step, "rows": rows})
            item = torch.load(self.directory / f"{step:04d}-{key}.pt", map_location="cpu", weights_only=True)
            value = item["attention"]
            if (item["key"] != key or item["step"] != step or value.shape != (BATCH, 768)
                    or value.dtype != torch.float32 or value.layout != torch.strided
                    or not bool(value.isfinite().all())):
                raise ValueError(f"Invalid historical attention target at step {step}")
            self.hits += 1
            return value.to(self.device, non_blocking=True)
        if self.online is None:
            import e1_models
            native = e1_models.build("S0", self.device).eval().requires_grad_(False)

            def target_on_augmented_ct(x):
                return self.head(e1_models.encoder_tokens(native, x))[0]

            self.online = torch.compile(target_on_augmented_ct, mode="default", dynamic=False)
        with torch.no_grad():
            value = self.online(ct).detach().float()
        if value.shape != (BATCH, 768):
            raise ValueError(f"Wrong official CRM attention shape at step {step}: {tuple(value.shape)}")
        torch._assert_async(value.isfinite().all(), "Nonfinite online CRM attention target")
        self.computed += 1
        return value
