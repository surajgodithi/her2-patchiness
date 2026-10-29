import tempfile
import unittest
from pathlib import Path

import numpy as np

from her2patch.cases import Case, read_scores
from her2patch.floors import (
    case_mean,
    case_mse,
    fit_binned,
    fit_floors,
    floor_predictions,
    predict_binned,
    score_means,
)


def make_case(score, dab, hema=None, tissue=None, slide=1):
    """A case of n tiles from (n, 14, 14) arrays; all squares are tissue by default."""
    dab = np.asarray(dab, dtype=np.float32)
    return Case(
        slide=slide,
        split="train",
        score=score,
        dab=dab,
        hema=np.zeros_like(dab) if hema is None else np.asarray(hema, dtype=np.float32),
        tissue=np.ones(dab.shape, dtype=bool) if tissue is None else tissue,
        name=np.array([f"t{i}" for i in range(len(dab))]),
    )


def flat(n_tiles, value):
    return np.full((n_tiles, 14, 14), value, dtype=np.float32)


class ReadScoresTest(unittest.TestCase):
    def test_reads_semicolons_and_byte_order_mark(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.csv"
            path.write_bytes("﻿slide ID;HER score;set\n1;0;test\n5;3+;training\n21;1+;train\n".encode("utf-8"))
            self.assertEqual(read_scores(path), {1: "0", 5: "3+", 21: "1+"})


class CaseMeanTest(unittest.TestCase):
    def test_glass_squares_are_ignored(self):
        dab = flat(1, 1.0)
        tissue = np.zeros((1, 14, 14), dtype=bool)
        tissue[0, :7] = True
        dab[0, :7] = 0.2
        self.assertAlmostEqual(case_mean(make_case("0", dab, tissue=tissue)), 0.2, places=6)


class ScoreMeansTest(unittest.TestCase):
    def test_cases_count_equally_whatever_their_tile_count(self):
        big = make_case("0", flat(10, 0.0))
        small = make_case("0", flat(1, 1.0))
        strong = make_case("3+", flat(2, 0.8))
        means = score_means([big, small, strong])
        self.assertEqual(set(means), {"0", "3+"})
        self.assertAlmostEqual(means["0"], 0.5, places=6)
        self.assertAlmostEqual(means["3+"], 0.8, places=6)


class BinnedFitTest(unittest.TestCase):
    def test_step_relation_is_recovered(self):
        hema = np.linspace(0, 1, 2 * 196, dtype=np.float32).reshape(2, 14, 14)
        dab = np.where(hema < 0.5, 0.1, 0.9)
        fit = fit_binned([make_case("0", dab, hema)], n_bins=4)
        np.testing.assert_allclose(fit[1], [0.1, 0.1, 0.9, 0.9], atol=1e-6)
        np.testing.assert_allclose(predict_binned(fit, np.array([0.1, 0.9])), [0.1, 0.9], atol=1e-6)

    def test_cases_count_equally_in_bin_means(self):
        # Same hematoxylin everywhere; one case of 10 tiles at DAB 0, one of 1 tile at DAB 1.
        many = make_case("0", flat(10, 0.0), flat(10, 0.5))
        few = make_case("0", flat(1, 1.0), flat(1, 0.5))
        _, means = fit_binned([many, few], n_bins=1)
        np.testing.assert_allclose(means, [0.5], atol=1e-6)


class FloorPredictionsTest(unittest.TestCase):
    def test_floors_give_one_map_per_tile(self):
        hema = np.linspace(0, 0.3, 2 * 196, dtype=np.float32).reshape(2, 14, 14)
        train = [make_case("0", flat(2, 0.01), hema), make_case("3+", flat(2, 0.5), hema)]
        target = make_case("3+", flat(3, 0.3), flat(3, 0.2))
        predictions = floor_predictions(fit_floors(train), target)
        for prediction in predictions.values():
            self.assertEqual(prediction.shape, (3, 14, 14))
        np.testing.assert_allclose(predictions["train mean per score"], 0.5)
        np.testing.assert_allclose(predictions["true case mean"], 0.3)

    def test_hematoxylin_floor_scales_the_pooled_shape_by_the_score_level(self):
        # Both train cases share the same hematoxylin. The 0 case is flat at 0.01;
        # the 3+ case is 0.2 below hematoxylin 0.15 and 0.6 above, so its mean is 0.4.
        # Pooled curve: 0.105 low, 0.305 high, with case-weighted mean 0.205.
        hema = np.linspace(0, 0.3, 2 * 196, dtype=np.float32).reshape(2, 14, 14)
        train = [
            make_case("0", flat(2, 0.01), hema),
            make_case("3+", np.where(hema < 0.15, 0.2, 0.6), hema),
        ]
        target_hema = flat(1, 0.02)
        target_hema[0, 7:] = 0.28
        low = np.zeros((1, 14, 14), dtype=bool)
        low[0, :7] = True
        fits = fit_floors(train)
        strong = floor_predictions(fits, make_case("3+", flat(1, 0.0), target_hema))
        np.testing.assert_allclose(strong["hematoxylin x score"][low], 0.4 * 0.105 / 0.205, atol=1e-5)
        np.testing.assert_allclose(strong["hematoxylin x score"][~low], 0.4 * 0.305 / 0.205, atol=1e-5)
        np.testing.assert_allclose(strong["check: hema per score"][low], 0.2, atol=1e-5)
        np.testing.assert_allclose(strong["check: hema per score"][~low], 0.6, atol=1e-5)
        np.testing.assert_allclose(strong["check: hema pooled"][low], 0.105, atol=1e-5)
        negative = floor_predictions(fits, make_case("0", flat(1, 0.0), target_hema))
        np.testing.assert_allclose(negative["hematoxylin x score"][low], 0.01 * 0.105 / 0.205, atol=1e-6)


class CaseMseTest(unittest.TestCase):
    def test_only_tissue_squares_are_scored(self):
        tissue = np.zeros((1, 14, 14), dtype=bool)
        tissue[0, 0, :4] = True
        case = make_case("0", flat(1, 0.0), tissue=tissue)
        prediction = flat(1, 5.0)
        prediction[0, 0, :4] = [0.0, 0.0, 1.0, 1.0]
        self.assertAlmostEqual(case_mse(case, prediction), 0.5)


if __name__ == "__main__":
    unittest.main()
