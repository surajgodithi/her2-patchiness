import unittest

import numpy as np

from her2patch.cases import Case
from her2patch.metrics import (
    MORAN_EPS,
    QUEEN,
    is_flat,
    islands,
    morans_i,
    patchiness_errors,
    proximity,
    strong_share,
)

G = 14


def tiles(*maps):
    return np.stack([np.asarray(m, dtype=np.float64) for m in maps])


def all_tissue(n=1):
    return np.ones((n, G, G), dtype=bool)


def one_strong(r, c):
    tile = np.zeros((G, G))
    tile[r, c] = 1.0
    return tiles(tile)


def brute_force_moran(dab, tissue):
    """Moran's I from an explicit row-standardized queen weight matrix."""
    cells = list(zip(*np.nonzero(tissue)))
    index = {cell: k for k, cell in enumerate(cells)}
    n = len(cells)
    w = np.zeros((n, n))
    for (r, c), k in index.items():
        for dr, dc in QUEEN:
            j = index.get((r + dr, c + dc))
            if j is not None:
                w[k, j] = 1.0
    rows = w.sum(axis=1)
    w[rows > 0] /= rows[rows > 0, None]
    z = np.array([dab[cell] for cell in cells])
    z = z - z.mean()
    return (z @ w @ z / w.sum()) / ((z**2).mean() + MORAN_EPS)


class StrongShareTest(unittest.TestCase):
    def test_glass_is_left_out(self):
        dab = np.zeros((1, G, G))
        dab[0, 0, :10] = 0.5
        tissue = all_tissue()
        tissue[0, 0, :4] = False
        tissue[0, 13, :] = False
        self.assertAlmostEqual(strong_share(dab, tissue)[0], 6 / (196 - 4 - 14))

    def test_cutoff_is_inclusive(self):
        self.assertEqual(strong_share(np.full((1, G, G), 0.2), all_tissue())[0], 1.0)


class IslandsTest(unittest.TestCase):
    def test_single_strong_square_is_not_an_island(self):
        count, size = islands(one_strong(3, 3), all_tissue())
        self.assertEqual((count[0], size[0]), (0, 0))

    def test_diagonal_neighbours_join(self):
        dab = one_strong(3, 3)
        dab[0, 4, 4] = 1.0
        count, size = islands(dab, all_tissue())
        self.assertEqual((count[0], size[0]), (1, 2))

    def test_glass_splits_an_island(self):
        dab = np.zeros((1, G, G))
        dab[0, 6, 2:7] = 1.0
        tissue = all_tissue()
        tissue[0, 5:8, 4] = False
        count, size = islands(dab, tissue)
        self.assertEqual((count[0], size[0]), (2, 2))

    def test_mean_size_over_islands(self):
        dab = np.zeros((1, G, G))
        dab[0, 0, 0:2] = 1.0
        dab[0, 10:12, 10:12] = 1.0
        count, size = islands(dab, all_tissue())
        self.assertEqual((count[0], size[0]), (2, 3))


class MoransITest(unittest.TestCase):
    def test_matches_brute_force_with_glass(self):
        rng = np.random.default_rng(0)
        dab = rng.random((1, G, G))
        tissue = rng.random((1, G, G)) > 0.3
        self.assertAlmostEqual(morans_i(dab, tissue)[0], brute_force_moran(dab[0], tissue[0]), places=10)

    def test_halves_are_strongly_positive_and_stripes_negative(self):
        halves = np.zeros((G, G))
        halves[:, 7:] = 1.0
        stripes = np.tile(np.arange(G) % 2, (G, 1)).astype(float)
        values = morans_i(tiles(halves, stripes), all_tissue(2))
        self.assertGreater(values[0], 0.7)
        self.assertLess(values[1], -0.3)

    def test_constant_map_scores_zero(self):
        self.assertAlmostEqual(morans_i(np.full((1, G, G), 0.3), all_tissue())[0], 0.0, places=12)


class ProximityTest(unittest.TestCase):
    def test_counts_the_window_around_one_strong_square(self):
        dab = one_strong(7, 7)
        for radius, near in [(1, 8), (2, 24), (3, 48)]:
            self.assertAlmostEqual(proximity(dab, all_tissue(), radius)[0], near / 195)

    def test_window_is_cut_at_the_tile_edge(self):
        self.assertAlmostEqual(proximity(one_strong(0, 0), all_tissue())[0], 8 / 195)

    def test_glass_is_not_weak(self):
        tissue = all_tissue()
        tissue[0, 5, 5:10] = False
        self.assertAlmostEqual(proximity(one_strong(7, 7), tissue)[0], (24 - 5) / (195 - 5))

    def test_no_strong_scores_zero_and_no_weak_is_skipped(self):
        values = proximity(tiles(np.zeros((G, G)), np.ones((G, G))), all_tissue(2))
        self.assertEqual(values[0], 0.0)
        self.assertTrue(np.isnan(values[1]))


class FlatTest(unittest.TestCase):
    def test_flat_cutoff(self):
        low, high = np.zeros((G, G)), np.zeros((G, G))
        low[:, 7:] = 0.014  # SD 0.007
        high[:, 7:] = 0.016  # SD 0.008
        np.testing.assert_array_equal(is_flat(tiles(low, high), all_tissue(2)), [True, False])


class PatchinessErrorsTest(unittest.TestCase):
    def test_errors_average_over_tiles_and_skip_flat_tiles_for_moran(self):
        patchy = np.zeros((G, G))
        patchy[:, 7:] = 1.0
        dab = tiles(np.zeros((G, G)), patchy).astype(np.float32)
        case = Case(1, "val", "3+", dab, np.zeros_like(dab), all_tissue(2), np.array(["a", "b"]))
        prediction = np.zeros_like(dab)
        errors = patchiness_errors(case, prediction)
        self.assertAlmostEqual(errors["strong share"], (0 + 0.5) / 2)
        self.assertAlmostEqual(errors["island count"], (0 + 1) / 2)
        self.assertAlmostEqual(errors["island size"], (0 + 98) / 2)
        # Only the patchy tile is scored for Moran's I; the constant prediction scores 0.
        self.assertAlmostEqual(errors["Moran's I"], morans_i(dab[1:], all_tissue())[0], places=5)

    def test_all_strong_prediction_scores_proximity_one_and_all_strong_real_tile_is_skipped(self):
        dab = tiles(one_strong(7, 7)[0], np.ones((G, G))).astype(np.float32)
        case = Case(1, "val", "3+", dab, np.zeros_like(dab), all_tissue(2), np.array(["a", "b"]))
        errors = patchiness_errors(case, np.ones_like(dab))
        # Tile 1: real 24/195, predicted all strong scores 1. Tile 2: real has no weak squares, skipped.
        self.assertAlmostEqual(errors["proximity r2"], 1 - 24 / 195, places=6)


if __name__ == "__main__":
    unittest.main()
