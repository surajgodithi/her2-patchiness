import unittest

import numpy as np
import torch

from her2patch import losses
from her2patch.metrics import MORAN_EPS, morans_i
from her2patch.models import masked_mse


def random_maps(n=4, seed=0, glass=True):
    """Random DAB maps in [0, 0.5] and a tissue mask with a glass corner."""
    g = torch.Generator().manual_seed(seed)
    dab = torch.rand(n, 14, 14, generator=g, dtype=torch.float64) * 0.5
    tissue = torch.ones(n, 14, 14, dtype=torch.bool)
    if glass:
        tissue[:, :4, :5] = False
    return dab, tissue


class LocalMoranTest(unittest.TestCase):
    def test_mean_of_local_values_is_the_global_metric(self):
        dab, tissue = random_maps()
        local, defined = losses.local_morans_i(dab, tissue)
        mean_local = (local.sum(dim=(1, 2)) / defined.sum(dim=(1, 2))).numpy()
        np.testing.assert_allclose(mean_local, morans_i(dab.numpy(), tissue.numpy()), rtol=1e-10)

    def test_constant_map_is_zero(self):
        _, tissue = random_maps(1)
        local, _ = losses.local_morans_i(torch.full((1, 14, 14), 0.3, dtype=torch.float64), tissue)
        self.assertEqual(local.abs().max().item(), 0)

    def test_checkerboard_is_negative_and_halves_are_positive(self):
        r, c = np.indices((14, 14))
        checker = torch.tensor(((r + c) % 2) * 0.4, dtype=torch.float64)[None]
        halves = torch.tensor((c >= 7) * 0.4, dtype=torch.float64)[None]
        tissue = torch.ones(1, 14, 14, dtype=torch.bool)
        for maps, sign in ((checker, -1), (halves, 1)):
            local, defined = losses.local_morans_i(maps, tissue)
            self.assertEqual(np.sign(local[defined].mean().item()), sign)

    def test_glass_and_isolated_squares_are_not_defined(self):
        tissue = torch.zeros(1, 14, 14, dtype=torch.bool)
        tissue[0, 5:9, 5:9] = True
        tissue[0, 0, 13] = True  # a tissue square with no tissue neighbour
        local, defined = losses.local_morans_i(torch.rand(1, 14, 14, dtype=torch.float64), tissue)
        self.assertFalse(defined[0, 0, 13])
        self.assertEqual(defined.sum().item(), 16)
        self.assertEqual(local[~defined].abs().max().item(), 0)

    def test_glass_values_do_not_change_anything(self):
        dab, tissue = random_maps()
        other = dab.clone()
        other[~tissue] = 9.0
        for fn in (lambda d: losses.local_morans_i(d, tissue)[0], lambda d: losses.local_stats(d, tissue)[0]):
            torch.testing.assert_close(fn(dab)[tissue], fn(other)[tissue])


class LocalStatsTest(unittest.TestCase):
    def test_interior_window_matches_numpy(self):
        dab, tissue = random_maps(1, glass=False)
        mean, sd, scored = losses.local_stats(dab, tissue)
        window = dab[0, 4:9, 5:10].numpy()  # centred on (6, 7)
        self.assertAlmostEqual(mean[0, 6, 7].item(), window.mean(), places=12)
        self.assertAlmostEqual(sd[0, 6, 7].item(), np.sqrt(window.var() + MORAN_EPS), places=12)
        self.assertTrue(scored.all())

    def test_corner_window_uses_only_squares_inside_the_tile(self):
        dab, tissue = random_maps(1, glass=False)
        mean, var, _ = losses.local_stats(dab, tissue, spread="var")
        corner = dab[0, :3, :3].numpy()
        self.assertAlmostEqual(mean[0, 0, 0].item(), corner.mean(), places=12)
        self.assertAlmostEqual(var[0, 0, 0].item(), corner.var(), places=12)

    def test_windows_with_too_little_tissue_are_not_scored(self):
        tissue = torch.zeros(1, 14, 14, dtype=torch.bool)
        tissue[0, 0, 0] = tissue[0, 0, 1] = True
        tissue[0, 7:10, 7:10] = True
        _, _, scored = losses.local_stats(torch.rand(1, 14, 14, dtype=torch.float64), tissue, min_window=3)
        self.assertFalse(scored[0, 0, 0] or scored[0, 0, 1])
        self.assertEqual(scored.sum().item(), 9)

    def test_window_of_3_is_supported_and_bad_spread_is_rejected(self):
        dab, tissue = random_maps(1, glass=False)
        mean, _, _ = losses.local_stats(dab, tissue, window=3)
        self.assertAlmostEqual(mean[0, 6, 7].item(), dab[0, 5:8, 6:9].mean().item(), places=12)
        with self.assertRaises(ValueError):
            losses.local_stats(dab, tissue, spread="iqr")

    def test_window_of_1_is_plain_per_square_l1(self):
        dab, tissue = random_maps()
        pred = random_maps(seed=1)[0]
        term = losses.stats_term(pred, dab, tissue, window=1, min_window=1)
        t = tissue.to(dab.dtype)
        l1 = ((pred - dab).abs() * t).sum(dim=(1, 2)) / t.sum(dim=(1, 2))
        torch.testing.assert_close(term, l1, rtol=0, atol=1e-12)

    def test_window_of_1_with_the_default_minimum_scores_nothing(self):
        dab, tissue = random_maps()
        pred = random_maps(seed=1)[0]
        self.assertEqual(losses.stats_term(pred, dab, tissue, window=1).abs().max().item(), 0)


class PatchinessLossTest(unittest.TestCase):
    def test_perfect_prediction_scores_zero(self):
        dab, tissue = random_maps()
        terms = losses.patchiness_loss(dab, dab, tissue, torch.ones(4), a=1, b=1)
        for name, value in terms.items():
            self.assertEqual(value.item(), 0, name)

    def test_with_zero_weights_the_total_is_masked_mse(self):
        dab, tissue = random_maps()
        pred = dab.flip(-1)
        weight = torch.tensor([0.5, 1, 1.5, 1], dtype=torch.float64)
        terms = losses.patchiness_loss(pred, dab, tissue, weight, a=0, b=0)
        torch.testing.assert_close(terms["total"], masked_mse(pred, dab, tissue, weight))
        self.assertGreater(terms["moran"].item(), 0)
        self.assertGreater(terms["stats"].item(), 0)

    def test_total_is_mse_plus_weighted_terms(self):
        dab, tissue = random_maps()
        terms = losses.patchiness_loss(dab.flip(-1), dab, tissue, torch.ones(4), a=2, b=3)
        torch.testing.assert_close(terms["total"], terms["mse"] + 2 * terms["moran"] + 3 * terms["stats"])

    def test_moran_term_is_dropped_where_the_real_map_is_flat(self):
        dab, tissue = random_maps(2)
        dab[0] = 0.1 + 0.001 * dab[0]  # SD about 0.0003, below the flat cutoff
        pred, _ = random_maps(2, seed=1)
        per_tile = losses.moran_term(pred, dab, tissue)
        self.assertEqual(per_tile[0].item(), 0)
        self.assertGreater(per_tile[1].item(), 0)

    def test_moran_variance_option(self):
        dab, tissue = random_maps()
        pred = 0.2 + 0.01 * dab.flip(-1)  # a nearly flat prediction
        own = losses.moran_term(pred, dab, tissue, "own")
        real = losses.moran_term(pred, dab, tissue, "real")
        self.assertFalse(torch.allclose(own, real))
        with self.assertRaises(ValueError):
            losses.moran_term(pred, dab, tissue, "pooled")

    def test_gradients_match_finite_differences(self):
        dab, tissue = random_maps(2, seed=3)
        # An independent map, so no |difference| sits at L1's kink (a flipped copy can, at edge windows).
        pred = random_maps(2, seed=4)[0].requires_grad_()
        weight = torch.tensor([1.0, 0.5], dtype=torch.float64)
        for spread in ("sd", "var"):
            for moran_variance in ("own", "real"):
                def total(p):
                    return losses.patchiness_loss(p, dab, tissue, weight, a=0.7, b=1.3, spread=spread,
                                                  moran_variance=moran_variance)["total"]
                self.assertTrue(torch.autograd.gradcheck(total, (pred,)), (spread, moran_variance))

    def test_gradient_is_finite_for_a_constant_prediction(self):
        dab, tissue = random_maps()
        pred = torch.full_like(dab, 0.2, requires_grad=True)
        losses.patchiness_loss(pred, dab, tissue, torch.ones(4), a=1, b=1)["total"].backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_runs_in_float32_with_a_batch_of_16(self):
        dab, tissue = random_maps(16)
        pred = dab.float().flip(-2).requires_grad_()
        terms = losses.patchiness_loss(pred, dab.float(), tissue, torch.ones(16), a=1, b=1)
        terms["total"].backward()
        self.assertTrue(all(torch.isfinite(v) for v in terms.values()))

    def test_l1_control_total_is_mse_plus_b_times_per_square_l1(self):
        dab, tissue = random_maps()
        pred = random_maps(seed=1)[0]
        weight = torch.ones(4, dtype=torch.float64)
        terms = losses.patchiness_loss(pred, dab, tissue, weight, a=0, b=0.3, window=1, min_window=1)
        t = tissue.to(dab.dtype)
        l1 = (((pred - dab).abs() * t).sum(dim=(1, 2)) / t.sum(dim=(1, 2))).mean()
        torch.testing.assert_close(terms["total"], terms["mse"] + 0.3 * l1, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()


class GlobalMoranAndClippedInputTest(unittest.TestCase):
    """The options Suraj added on 2026-11-24 after the stage 1 check."""

    def test_global_form_is_the_metric_difference_per_tile(self):
        dab, tissue = random_maps()
        pred = random_maps(seed=1)[0]
        per_tile = losses.moran_term(pred, dab, tissue, moran_form="global").numpy()
        expected = np.abs(morans_i(pred.numpy(), tissue.numpy()) - morans_i(dab.numpy(), tissue.numpy()))
        np.testing.assert_allclose(per_tile, expected, rtol=1e-10)

    def test_a_constant_prediction_scores_the_real_morans_i_under_the_global_form(self):
        dab, tissue = random_maps()
        constant = torch.full_like(dab, 0.2)
        per_tile = losses.moran_term(constant, dab, tissue, moran_form="global").numpy()
        np.testing.assert_allclose(per_tile, np.abs(morans_i(dab.numpy(), tissue.numpy())), rtol=1e-10)

    def test_global_form_drops_flat_real_maps_and_rejects_unknown_forms(self):
        dab, tissue = random_maps(2)
        dab[0] = 0.1 + 0.001 * dab[0]
        per_tile = losses.moran_term(random_maps(2, seed=1)[0], dab, tissue, moran_form="global")
        self.assertEqual(per_tile[0].item(), 0)
        self.assertGreater(per_tile[1].item(), 0)
        with self.assertRaises(ValueError):
            losses.moran_term(dab, dab, tissue, moran_form="median")

    def test_clipped_input_scores_negative_values_as_0_and_leaves_mse_raw(self):
        dab, tissue = random_maps()
        pred = random_maps(seed=1)[0] - 0.25  # about half the squares below 0
        weight = torch.ones(4, dtype=torch.float64)
        clipped = losses.patchiness_loss(pred, dab, tissue, weight, a=1, b=1, loss_input="clipped")
        on_clipped_map = losses.patchiness_loss(pred.clamp(min=0), dab, tissue, weight, a=1, b=1)
        raw = losses.patchiness_loss(pred, dab, tissue, weight, a=1, b=1)
        torch.testing.assert_close(clipped["moran"], on_clipped_map["moran"])
        torch.testing.assert_close(clipped["stats"], on_clipped_map["stats"])
        torch.testing.assert_close(clipped["mse"], raw["mse"])
        with self.assertRaises(ValueError):
            losses.patchiness_loss(pred, dab, tissue, weight, a=1, b=1, loss_input="softplus")

    def test_mse_still_pulls_squares_below_0_up_with_clipped_input(self):
        dab, tissue = random_maps()
        pred = torch.full_like(dab, -0.1, requires_grad=True)
        losses.patchiness_loss(pred, dab, tissue, torch.ones(4), a=1, b=1, loss_input="clipped")["total"].backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertTrue((pred.grad[tissue] < 0).all())

    def test_global_form_gradients_match_finite_differences(self):
        dab, tissue = random_maps(2, seed=3)
        pred = (random_maps(2, seed=4)[0] - 0.1).requires_grad_()
        weight = torch.tensor([1.0, 0.5], dtype=torch.float64)
        for loss_input in ("raw", "clipped"):
            def total(p):
                return losses.patchiness_loss(p, dab, tissue, weight, a=0.7, b=1.3, moran_form="global",
                                              loss_input=loss_input)["total"]
            self.assertTrue(torch.autograd.gradcheck(total, (pred,)), loss_input)

    def test_global_form_gradient_is_finite_for_a_constant_prediction(self):
        dab, tissue = random_maps()
        pred = torch.full_like(dab, 0.2, requires_grad=True)
        losses.patchiness_loss(pred, dab, tissue, torch.ones(4), a=1, b=1, moran_form="global",
                               loss_input="clipped")["total"].backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
