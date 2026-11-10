import unittest

import numpy as np

from her2patch.cases import Case
from her2patch.metrics import mean_correlation, pearson, ranks, within_case_correlation
from scripts.score_runs import align, arm_of


def case_of(dab, tissue=None):
    tissue = np.ones(dab.shape, dtype=bool) if tissue is None else tissue
    return Case(1, "val", "3+", dab, np.zeros_like(dab), tissue, np.array([f"t{i}" for i in range(len(dab))]))


def random_dab(n=3, seed=0):
    return np.random.default_rng(seed).uniform(0, 0.5, (n, 14, 14))


class RanksTest(unittest.TestCase):
    def test_ties_share_their_mean_rank(self):
        np.testing.assert_array_equal(ranks([0.3, 0.1, 0.3, 0.2, 0.3]), [4, 1, 4, 2, 4])

    def test_pearson_of_ranks_matches_numpy_spearman_without_ties(self):
        rng = np.random.default_rng(1)
        x, y = rng.normal(size=50), rng.normal(size=50)
        expected = np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1]
        self.assertAlmostEqual(pearson(ranks(x), ranks(y)), expected, places=12)


class PearsonTest(unittest.TestCase):
    def test_matches_numpy(self):
        rng = np.random.default_rng(2)
        x, y = rng.normal(size=40), rng.normal(size=40)
        self.assertAlmostEqual(pearson(x, y), np.corrcoef(x, y)[0, 1], places=12)

    def test_constant_prediction_scores_zero(self):
        self.assertEqual(pearson(np.full(10, 0.2), np.arange(10.0)), 0.0)


class WithinCaseCorrelationTest(unittest.TestCase):
    def test_perfect_and_scaled_predictions_score_one(self):
        dab = random_dab()
        for pred in (dab, 3 * dab + 0.1):
            r = within_case_correlation(case_of(dab), pred)
            for name in ("within-case r", "check: within-case Spearman", "check: per-tile r"):
                self.assertAlmostEqual(r[name], 1.0, places=12, msg=name)

    def test_monotone_but_curved_prediction_is_one_only_for_spearman(self):
        dab = random_dab()
        r = within_case_correlation(case_of(dab), dab**3)
        self.assertAlmostEqual(r["check: within-case Spearman"], 1.0, places=12)
        self.assertLess(r["within-case r"], 0.99)

    def test_constant_prediction_scores_zero(self):
        r = within_case_correlation(case_of(random_dab()), np.full((3, 14, 14), 0.2))
        self.assertEqual(r["within-case r"], 0.0)
        self.assertEqual(r["check: per-tile r"], 0.0)

    def test_glass_is_ignored(self):
        dab = random_dab()
        tissue = np.ones(dab.shape, dtype=bool)
        tissue[:, :5, :] = False
        pred = dab.copy()
        pred[~tissue] = 9.0
        self.assertAlmostEqual(within_case_correlation(case_of(dab, tissue), pred)["within-case r"], 1.0, places=12)

    def test_flat_case_is_still_scored_but_its_flat_tiles_are_not(self):
        flat = 0.1 + 0.001 * random_dab()  # SD about 0.0003, below the flat cutoff
        r = within_case_correlation(case_of(flat), flat)
        self.assertAlmostEqual(r["within-case r"], 1.0, places=12)
        self.assertTrue(np.isnan(r["check: per-tile r"]))
        self.assertEqual(r["tiles scored per tile"], 0)

        dab = random_dab()
        dab[0] = flat[0]
        pred = dab.copy()
        pred[0] = random_dab(1, seed=5)[0]  # a bad prediction on the flat tile does not count
        r = within_case_correlation(case_of(dab), pred)
        self.assertEqual(r["tiles scored per tile"], 2)
        self.assertAlmostEqual(r["check: per-tile r"], 1.0, places=12)

    def test_a_real_map_with_no_variation_is_left_out(self):
        r = within_case_correlation(case_of(np.full((2, 14, 14), 0.1)), random_dab(2))
        self.assertTrue(np.isnan(r["within-case r"]) and np.isnan(r["check: within-case Spearman"]))

    def test_pooled_value_sees_between_tile_pattern(self):
        # Inside each tile the prediction is noise, but it gets which tile is strong right.
        rng = np.random.default_rng(3)
        dab = np.stack([np.full((14, 14), 0.05), np.full((14, 14), 0.6)]) + rng.normal(0, 0.02, (2, 14, 14))
        pred = np.stack([np.full((14, 14), 0.05), np.full((14, 14), 0.6)]) + rng.normal(0, 0.02, (2, 14, 14))
        r = within_case_correlation(case_of(dab), pred)
        self.assertGreater(r["within-case r"], 0.9)
        self.assertLess(abs(r["check: per-tile r"]), 0.3)


class MeanCorrelationTest(unittest.TestCase):
    def test_mean_over_cases_leaves_out_flat_cases(self):
        per_case = [
            {"within-case r": 0.5, "check: within-case Spearman": 0.4, "check: per-tile r": 0.2, "tiles scored per tile": 3},
            {"within-case r": np.nan, "check: within-case Spearman": np.nan, "check: per-tile r": np.nan,
             "tiles scored per tile": 0},
            {"within-case r": 0.1, "check: within-case Spearman": 0.2, "check: per-tile r": 0.0, "tiles scored per tile": 1},
        ]
        means = mean_correlation(per_case)
        self.assertAlmostEqual(means["within-case r"], 0.3)
        self.assertAlmostEqual(means["check: per-tile r"], 0.1)
        self.assertEqual(means["cases left out"], 1)


class ScoreRunsTest(unittest.TestCase):
    def test_saved_predictions_are_put_in_case_order(self):
        dab = random_dab()
        case = case_of(dab)
        saved = {"pred": dab[[2, 0, 1]], "slide": np.array([1, 1, 1]), "name": np.array(["t2", "t0", "t1"])}
        np.testing.assert_array_equal(align(case, saved), dab)

    def test_arm_drops_seed_and_job_time(self):
        self.assertEqual(arm_of("runs/A-resnet50-448-sample-s1-20261109-205208"), "A-resnet50-448-sample")
        self.assertEqual(arm_of("DA-resnet50-448-sample-a1-b0p5-s0"), "DA-resnet50-448-sample-a1-b0p5")


if __name__ == "__main__":
    unittest.main()
