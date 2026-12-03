"""Synthetic checks for Request 103's frozen yield replay and encoding boundaries."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import run_yield as runner


class YieldReleasePolicy(unittest.TestCase):
    def setUp(self):
        self.parts = [
            dict(panel=panel, split=f"i{i // 4}_f{i % 4}" if panel == "ncs_cluster_ood" else f"split_{i:02}")
            for panel, count in runner.PANELS.items()
            for i in range(count)
        ]
        self.release = {runner.key(part, arm): dict(r2=.25, mae=2., rmse=3.)
                        for part in self.parts for arm in ("D", "DU")}
        self.pilot = {key: dict(scores) for key, scores in self.release.items()}
        self.archive = {runner.key(part, arm): dict(r2=.2, mae=2., rmse=3.)
                        for part in self.parts if part["panel"] == "ncs_cluster_ood"
                        for arm in ("DU", "sides")}
        self.samples = runner.sample_parts("ncs_cluster_ood", self.parts)
        self.pilot.update({runner.key(part, arm): self.archive[runner.key(part, arm)]
                           for part in self.samples for arm in ("DU", "sides")})

    def test_complete_grid_and_first_split_choices(self):
        expected = dict(bh_random=5, bh_published_ood=4, suzuki_random=5, uspto_grouped=5, ncs_cluster_ood=4)
        self.assertEqual({name: len(runner.sample_parts(name, self.parts)) for name in runner.PANELS}, expected)
        self.assertEqual([p["split"] for p in self.samples], [f"i0_f{i}" for i in range(4)])
        assignment, audit = runner.choose_jobs(self.parts, self.archive, "tested fixture", self.release, self.pilot)
        self.assertEqual(len(assignment), 207)
        self.assertEqual(len(audit), 15)
        self.assertEqual(assignment[("ncs_cluster_ood", "i9_f3", "DU")], "request102b_matching_cpu_archive")
        self.assertEqual(assignment[("ncs_cluster_ood", "i9_f3", "sides")], "request102b_matching_cpu_archive")
        self.assertEqual(assignment[("uspto_grouped", "split_04", "DU")], "request98_release")
        self.assertEqual(assignment[("uspto_grouped", "split_04", "sides")], "request103_cpu_refit")

    def test_single_archive_metric_mismatch_refits_the_complete_arms(self):
        for arm in ("DU", "sides"):
            identity = runner.key(self.samples[0], arm)
            self.pilot[identity] = self.pilot[identity] | {"mae": 2.1}
        assignment, audit = runner.choose_jobs(self.parts, self.archive, "tested fixture", self.release, self.pilot)
        for part in [r for r in self.parts if r["panel"] == "ncs_cluster_ood"]:
            self.assertEqual(assignment[runner.key(part, "DU")], "request103_cpu_refit")
            self.assertEqual(assignment[runner.key(part, "sides")], "request103_cpu_refit")
        self.assertEqual([x["decision"] for x in audit if x["dataset"] == "ncs_cluster_ood"],
                         ["use_released", "refit_all_splits", "refit_incompatible_archive"])

    def test_ordinary_panel_threshold_selects_complete_arm(self):
        scope = runner.sample_parts("bh_random", self.parts)
        for part in scope:
            self.pilot[runner.key(part, "D")] = dict(r2=.2469, mae=2., rmse=3.)
            self.pilot[runner.key(part, "DU")] = dict(r2=.2471, mae=2., rmse=3.)
        assignment, _ = runner.choose_jobs(self.parts, self.archive, "tested fixture", self.release, self.pilot)
        self.assertEqual(assignment[("bh_random", "split_09", "D")], "request103_cpu_refit")
        self.assertEqual(assignment[("bh_random", "split_09", "DU")], "request98_release")

    def test_missing_admission_stops_before_any_production_setup(self):
        with TemporaryDirectory() as path:
            with self.assertRaises(FileNotFoundError):
                runner.verified_admission(Path(path))
            self.assertFalse((Path(path) / "yield").exists())


class NativeSyntheticChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runner.pin_code()

    @unittest.skipUnless(find_spec("drfp"), "Uses the frozen Request 98 encoder environment")
    def test_native_side_sketch_support_and_block_order(self):
        pairs = ("CC.O", "CCO")
        start, result = runner.encoding_batch((0, pairs, tuple(reversed(pairs)), frozenset()))
        self.assertEqual(start, 0)
        self.assertEqual(result["sides"].shape, (2, 256))
        self.assertEqual(result["sides"].dtype, np.uint8)
        np.testing.assert_array_equal(result["sides"][0, :128], result["sides"][1, 128:])
        np.testing.assert_array_equal(result["sides"][0, 128:], result["sides"][1, :128])
        self.assertTrue(np.any(result["sides"][0, :128] != result["sides"][0, 128:]))

    @unittest.skipUnless(find_spec("torch"), "Uses the native CPU fit environment")
    def test_native_cpu_packed_regressions_are_identical(self):
        import torch
        from fit98 import regression
        from yield_comparators import regression as archive_regression

        packed = np.random.default_rng(42).integers(0, 256, size=(20, 256), dtype=np.uint8)
        target = np.linspace(0, 1, 20)
        train, val, test = np.arange(10), np.arange(10, 15), np.arange(15, 20)
        params = dict(hidden=16, max_epochs=3, patience=2, min_delta=1e-4,
                      learning_rate=.001, weight_decay=.001, batch_size=5, seed=42)
        args = packed, train, val, test, target[train], target[val], params
        current_pred, current_model = regression(*args)
        archived_pred, archived_model = archive_regression(*args)
        np.testing.assert_array_equal(current_pred, archived_pred)
        self.assertEqual(current_model["selected_epoch"], archived_model["selected_epoch"])
        for key, value in current_model["state_dict"].items():
            self.assertTrue(torch.equal(value, archived_model["state_dict"][key]))


if __name__ == "__main__":
    unittest.main()
