"""CPU-only launch checks. Use the original read-only Stage C receipts as fixtures."""
import argparse
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import clean_seg as run
from clean_seg_native import (H4, H6, NO_MEM, WAVES, configure_paths, get_plan, lung_baseline,
                              trainer_type)


class BarrierChecks(unittest.TestCase):
    def test_admit_shared_before_spawn(self):
        import tempfile
        from unittest.mock import patch

        class ReachedSpawn(Exception):
            pass
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = root / "out"
            out.mkdir()
            (root/"locks").mkdir()
            args = SimpleNamespace(out=out, mode="paired", reference=reference, budget=36000,
                                   mem_fraction=.36, min_free=72000)
            info = dict(free_mib=94979, used_mib=2272, temp_c=85, util=98, other_compute_pids=[77])
            with patch.object(run,"gpu",return_value=info), patch.object(run,"environment",return_value={}), \
                    patch.object(run,"checkpoints",return_value={}), patch.object(run,"launch",side_effect=ReachedSpawn), \
                    patch.object(run.signal,"signal"), patch.object(run.signal,"alarm"):
                with self.assertRaises(ReachedSpawn):
                    run.coordinator(args,{})
            row = run.read_json(out / "campaign_clean.json")
            assert row["admissions"]["Lung"] == info and row["other_compute_pids"] == [77]

    def test_pair_and_single(self):
        for mode, waves in WAVES.items():
            args = SimpleNamespace(mode=mode, reference=reference, uuid=run.DEVICES[mode][1])
            for dataset, arms in waves.items():
                for stage in ("step1", "step20", "epoch15"):
                    if not (reference / f"{dataset}_{stage}.json").is_file():
                        continue
                    base = run.reference_row(reference, dataset, stage)
                    if base is None:
                        continue
                    specs = {arm: {"sha256": arm} for arm in arms}
                    rows = {arm: dict(copy.deepcopy(base), arm=arm, source_sha256=arm, gpu_uuid=args.uuid)
                            for arm in arms}
                    if NO_MEM in rows:
                        rows[NO_MEM]["memory_gate_delta_p10_p50_p90"] = [0., 0., 0.]
                    run.check_stage(args, dataset, stage, rows, specs)
                    for key in ("stream_sha256", "decoder_sha256", "val_stream_sha256", "source_sha256"):
                        broken = copy.deepcopy(rows)
                        broken[arms[-1]][key] = "corrupt"
                        with self.assertRaises(AssertionError):
                            run.check_stage(args, dataset, stage, broken, specs)
                    if NO_MEM in rows:
                        rows[NO_MEM]["memory_gate_delta_p10_p50_p90"] = [0., 0., .1]
                        with self.assertRaises(AssertionError):
                            run.check_stage(args, dataset, stage, rows, specs)


def cpu_models(args):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    ne = configure_paths(args)
    import torch
    import native_train as nt
    from timm.layers import RotaryEmbeddingCat

    torch.set_num_threads(1)
    specs = run.checkpoints(args)
    pilot = ne._pilot(args.out)
    for dataset, arms in WAVES[args.mode].items():
        _, cases = ne._fold(args.out, dataset)
        if dataset == "Lung":
            lung_baseline(args.reference, ne, cases)
        if dataset == ne.KITS:
            ne._frozen(args.out, cases, pilot)
        for stage in ("step1", "step20", "epoch15"):
            run.reference_row(args.reference, dataset, stage)
        for arm in arms:
            spec = specs[arm]
            plans, _, _ = get_plan(args, dataset, arm, spec)
            cfg = SimpleNamespace(network_arch_init_kwargs=plans["configurations"]["3d_fullres"][
                "architecture"]["arch_kwargs"])
            cls = trainer_type(nt, arm, spec["kind"])
            torch.manual_seed(17)
            channels = 2 if dataset == "Lung" else 3
            model = cls.build_network_architecture(None, cfg, 1, channels)
            model, mismatch = cls.load_pretrained_weights(model, spec["path"])
            assert not mismatch and all(p.requires_grad for p in model.parameters())
            assert nt.decoder_sha(model) == (run.DECODER_2 if channels == 2 else run.DECODER_3)
            model.encoder.eva.rope = RotaryEmbeddingCat(
                48, in_pixels=False, feat_shape=(2, 2, 2), ref_feat_shape=(20, 20, 20))
            y = model.train()(torch.randn(2, 1, 16, 16, 16))
            assert y.shape == (2, channels, 16, 16, 16) and torch.isfinite(y).all()
            y.square().mean().backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            if arm == NO_MEM:
                assert model.encoder.deltas[0].count_nonzero() == 0
            print(json.dumps(dict(dataset=dataset, arm=arm, kind=spec["kind"], status="passed",
                                  decoder_sha256=nt.decoder_sha(model))), flush=True)
            del y, model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--models", action="store_true")
    cli, extras = parser.parse_known_args()
    reference = cli.reference
    checks = unittest.main(argv=["checks"], exit=False)
    if not checks.result.wasSuccessful():
        raise SystemExit(1)
    if cli.models:
        import sys

        sys.argv.remove("--models")
        opts = run.arguments()
        os.environ.update(run.environment(opts))
        cpu_models(opts)
