"""CPU checks for Stage C region definitions, native scoring and patient pairing."""

import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import native_eval as ev


def _row(case, vessel, tumor):
    def region(dice):
        return dict(gt=0 if dice is None else 2, pred=0 if dice is None else 2,
                    tp=int(2 * (dice or 0)), dice=dice, nsd=dice)
    return dict(case_id=case, regions=dict(vessel=region(vessel), tumor=region(tumor)),
                tumor_components=int(tumor is not None), zero_overlap_tumor_components=int(tumor == 0))


class TestNativeEval(unittest.TestCase):
    def test_summary_excludes_both_empty_and_detects_zero_overlap(self):
        rows = {"a": _row("a", 1, None), "b": _row("b", .5, 0)}
        report = ev._summarize(rows)
        self.assertEqual(report["mean_fg_dice"], .375)
        self.assertEqual(report["regions"]["tumor"]["n_scored"], 1)
        self.assertEqual(report["regions"]["tumor"]["missed_ids"], ["b"])
        self.assertEqual(report["zero_overlap_tumor_components"], 1)

    def test_region_native_units_and_empties(self):
        gt = np.array([True, False])
        empty = np.zeros_like(gt)
        spacing = (3., 1., 1.)
        surface = (lambda g, p, s: s[0], lambda distance, tolerance_mm: float(distance <= tolerance_mm))
        self.assertIsNone(ev._region(empty, empty, spacing, surface)["nsd"])
        self.assertEqual(ev._region(gt, empty, spacing, surface)["nsd"], 0.)
        self.assertEqual(ev._region(empty, gt, spacing, surface)["dice"], 0.)
        self.assertEqual(ev._region(gt, gt[::-1], spacing, surface)["nsd"], 0.)
        self.assertEqual(ev._region(gt, gt[::-1], (2., 1., 1.), surface)["nsd"], 1.)

    def test_pairing_by_id_and_region_not_row_order(self):
        control = {"a": _row("a", 1, None), "b": _row("b", .5, 0)}
        arm = {"b": _row("b", .5, 1), "a": _row("a", 1, None)}
        delta = ev._paired(control, arm)
        self.assertEqual(delta["mean_fg_dice"]["delta_pp"], 50.)
        self.assertEqual(delta["mean_fg_nsd"]["ci95_pp"], [50., 50.])
        self.assertLess(delta["tumor_dice"]["valid_draws"], ev.BOOTSTRAPS)
        self.assertEqual(delta["vessel_dice"]["valid_draws"], ev.BOOTSTRAPS)
        self.assertEqual(delta["vessel_dice"]["ci95_pp"], [0., 0.])
        with self.assertRaises(ValueError):
            ev._paired(control, {"b": arm["b"]})
        with self.assertRaises(ValueError):
            ev._paired(control, {**arm, "a": _row("a", 1, 0)})

    def test_hepatic_vessel_is_disjoint_and_component_misses_are_separate(self):
        gt = np.zeros((4, 4, 4), dtype=np.uint8)
        gt[0, 0, 0] = 1
        gt[1, 1, 1] = gt[-1, -1, -1] = 2
        pred = gt.copy()
        pred[-1, -1, -1] = 1
        pilot = SimpleNamespace(_native_label=lambda p: (gt, (1, 1, 1), np.eye(4)),
                                _surface_impl=lambda: (lambda g, p, s: 1., lambda d, tolerance_mm: d),
                                _bounds=lambda a: (slice(None),) * 3)
        row = ev._msd_case("Hepatic", "x", pred, np.eye(4), None, pilot)
        self.assertEqual(row["regions"]["vessel"]["gt"], 1)
        self.assertEqual(row["regions"]["vessel"]["dice"], 2/3)
        result = ev._summarize({"x": row})
        self.assertEqual(result["regions"]["tumor"]["missed_positive_cases"], 0)
        self.assertEqual(result["zero_overlap_tumor_components"], 1)
        with self.assertRaises(ValueError):
            ev._msd_case("Hepatic", "x", pred, np.eye(4) * 2, None, pilot)

    def test_incomplete_official_summary_is_rejected(self):
        sample = {"metric_per_case": [{"prediction_file": "x.nii.gz", "metrics": {}}] * 2}
        with patch.object(ev, "_read", return_value=sample), self.assertRaises(ValueError):
            ev._official_counts(Path("validation"), ["x", "y"])

    @unittest.skipUnless((ev.LOOP / "stage3_clean/bench_clean.py").exists(), "Requires A6000s Wave 3 evaluator")
    def test_one_view_policy_calls_tensor_model_with_unpadded_tail(self):
        import sys
        import torch
        from importlib import import_module

        fv = SimpleNamespace(PATCH=(1, 1, 1),
                             pad_and_steps=lambda ct, dev: (ct, range(9), (slice(None),) * 3),
                             region=lambda i: (slice(None), slice(i, i + 1), slice(None), slice(None)))
        seen = []

        def model(x):
            seen.append(x.shape[0])
            return x.repeat(1, 3, 1, 1, 1)

        with patch.object(sys, "path", [str(ev.LOOP / "stage3_clean"), *sys.path]), \
                patch.dict(sys.modules, e1_eval=SimpleNamespace(event=lambda _: None)):
            bench = import_module("bench_clean")
            policy = bench.Policy("StageC_L16", model, depth=16)
            logits, _, codes, _ = bench.forward_volume(
                policy, torch.ones(1, 9, 1, 1), fv, torch.device("cpu"), torch.ones(fv.PATCH))
        self.assertEqual(seen, [8, 1])
        self.assertIsNone(codes)
        self.assertTrue(torch.equal(logits, torch.ones(3, 9, 1, 1)))

    @unittest.skipUnless((ev.LOOP / "infra/pilot_runner.py").exists() and "OUT" in os.environ,
                         "Requires the existing A6000s evaluation archive")
    def test_frozen_sources(self):
        out = Path(os.environ["OUT"])
        pilot = ev._pilot(out)
        val = sorted(ev._read(pilot.DS / "splits_final.json")[0]["val"])
        frozen, _ = ev._frozen(out, val, pilot)
        counts, dice = ev._official_counts(pilot.FOLD / "validation", val)
        self.assertAlmostEqual(ev._summarize(frozen[ev.PRIMARY])["mean_fg_dice"], dice)
        self.assertEqual(counts["case_00417"]["2"]["n_ref"], 69056)
        for view, n in ((ev.PRIMARY, 13379), (ev.SECONDARY, 8846)):
            self.assertEqual(frozen[view]["case_00417"]["tumor_to_cyst_voxels"], n)
            self.assertEqual(ev._paired(frozen[view], frozen[view])["mean_fg_dice"]["ci95_pp"], [0., 0.])


if __name__ == "__main__":
    unittest.main()
