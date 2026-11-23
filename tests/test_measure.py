import unittest

import torch

from scripts.measure_loss_terms import TERMS, term_sizes


def random_maps(n=4, seed=0, glass=True):
    """Random DAB maps in [0, 0.5] and a tissue mask with a glass corner."""
    g = torch.Generator().manual_seed(seed)
    dab = torch.rand(n, 14, 14, generator=g, dtype=torch.float64) * 0.5
    tissue = torch.ones(n, 14, 14, dtype=torch.bool)
    if glass:
        tissue[:, :4, :5] = False
    return dab, tissue


class TermSizesTest(unittest.TestCase):
    def test_mse_has_a_known_value_and_gradient(self):
        dab, tissue = random_maps(glass=False)
        sizes = term_sizes(dab + 0.1, dab, tissue)
        self.assertAlmostEqual(sizes["mse"][0], 0.01, places=10)
        self.assertAlmostEqual(sizes["mse"][1], 2 * 0.1 / 14, places=10)

    def test_a_flat_real_map_gives_a_zero_moran_term(self):
        dab = torch.full((4, 14, 14), 0.3, dtype=torch.float64)
        tissue = torch.ones(4, 14, 14, dtype=torch.bool)
        sizes = term_sizes(random_maps(seed=1)[0], dab, tissue)
        self.assertEqual(sizes["moran"], (0.0, 0.0))

    def test_tiles_do_not_leak_into_each_other(self):
        dab, tissue = random_maps()
        pred = random_maps(seed=1)[0]
        whole = term_sizes(pred, dab, tissue)
        first, second = term_sizes(pred[:2], dab[:2], tissue[:2]), term_sizes(pred[2:], dab[2:], tissue[2:])
        for t in TERMS:
            for i in (0, 1):
                self.assertAlmostEqual(whole[t][i], (first[t][i] + second[t][i]) / 2, places=10)

    def test_options_are_passed_through(self):
        dab, tissue = random_maps()
        pred = random_maps(seed=1)[0]
        default, window_3 = term_sizes(pred, dab, tissue), term_sizes(pred, dab, tissue, window=3)
        self.assertNotAlmostEqual(default["stats"][0], window_3["stats"][0], places=6)
        self.assertEqual(default["mse"], window_3["mse"])


if __name__ == "__main__":
    unittest.main()
