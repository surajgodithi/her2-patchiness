import unittest
from types import SimpleNamespace

import numpy as np

from her2patch.controls import case_mean, other_tile, pathologist_order, shuffled_errors
from her2patch.metrics import patchiness_errors

G = 14


def case_of(dab, tissue=None, slide=1):
    tissue = np.ones(dab.shape, bool) if tissue is None else tissue
    return SimpleNamespace(dab=dab, tissue=tissue, slide=slide, score="1+")


def patterned(n, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random((n, G, G)) * 0.4).astype(np.float32)


class OtherTileTest(unittest.TestCase):
    def test_never_itself_and_a_permutation(self):
        for n in (2, 3, 10, 101):
            partner = other_tile(n, np.random.default_rng(n))
            self.assertTrue((partner != np.arange(n)).all())
            self.assertEqual(sorted(partner), list(range(n)))

    def test_fixed_by_seed_and_slide(self):
        dab = patterned(20)
        a = shuffled_errors(case_of(dab), dab)
        b = shuffled_errors(case_of(dab), dab)
        c = shuffled_errors(case_of(dab, slide=2), dab)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)


class ShuffledErrorsTest(unittest.TestCase):
    def test_perfect_prediction_scores_zero_own_but_not_shuffled(self):
        dab = patterned(30)
        case = case_of(dab)
        own = patchiness_errors(case, dab)
        shuffled = shuffled_errors(case, dab)
        for name, value in own.items():
            self.assertAlmostEqual(value, 0.0, msg=name)
        self.assertGreater(shuffled["strong share"], 0)
        self.assertGreater(shuffled["Moran's I"], 0)

    def test_identical_tiles_shuffle_to_zero(self):
        dab = np.repeat(patterned(1), 5, axis=0)
        errors = shuffled_errors(case_of(dab), dab)
        for name, value in errors.items():
            self.assertAlmostEqual(value, 0.0, msg=name)

    def test_uses_the_partner_tissue_mask(self):
        dab = np.repeat(patterned(1), 2, axis=0)
        tissue = np.ones(dab.shape, bool)
        tissue[1, :7] = False  # the other tile has glass on its top half
        errors = shuffled_errors(case_of(dab, tissue), dab)
        self.assertGreater(errors["strong share"] + errors["island count"], 0)


class CutoffTest(unittest.TestCase):
    def test_cutoff_moves_the_strong_squares(self):
        real = np.full((1, G, G), 0.18, np.float32)
        pred = np.full((1, G, G), 0.22, np.float32)
        case = case_of(real)
        self.assertAlmostEqual(patchiness_errors(case, pred)["strong share"], 1.0)
        self.assertAlmostEqual(patchiness_errors(case, pred, cutoff=0.15)["strong share"], 0.0)
        self.assertAlmostEqual(patchiness_errors(case, pred, cutoff=0.25)["strong share"], 0.0)


class PathologistOrderTest(unittest.TestCase):
    def test_perfect_reversed_and_constant(self):
        scores = ["0", "1+", "2+", "3+"]
        self.assertAlmostEqual(pathologist_order([0.01, 0.02, 0.05, 0.3], scores), 1.0)
        self.assertAlmostEqual(pathologist_order([0.3, 0.05, 0.02, 0.01], scores), -1.0)
        self.assertEqual(pathologist_order([0.1] * 4, scores), 0.0)

    def test_ties_in_scores(self):
        scores = ["0", "0", "1+", "3+"]
        expected = np.corrcoef([1, 2, 3, 4], [1.5, 1.5, 3, 4])[0, 1]
        self.assertAlmostEqual(pathologist_order([0.01, 0.02, 0.05, 0.3], scores), expected)

    def test_case_mean_over_tissue_only(self):
        dab = np.zeros((1, G, G), np.float32)
        dab[0, 0, 0] = 9.0
        tissue = np.ones((1, G, G), bool)
        tissue[0, 0, 0] = False
        self.assertEqual(case_mean(case_of(dab, tissue), dab), 0.0)


if __name__ == "__main__":
    unittest.main()
