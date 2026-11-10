import unittest

import numpy as np
import torch

from her2patch.cases import Case
from her2patch.metrics import tile_metrics
from her2patch.models import ResNetEncoder, StainMapModel, masked_mse
from scripts.train import epochs_since_best, predict, score_val, should_stop


def small_model(frozen=False):
    """ResNet-18 without pretrained weights, so tests never download anything."""
    torch.manual_seed(0)
    return StainMapModel(ResNetEncoder("resnet18", pretrained=False), frozen=frozen, width=16)


class ResNetEncoderTest(unittest.TestCase):
    def test_feature_maps_at_strides_8_16_and_32(self):
        features = ResNetEncoder("resnet18", pretrained=False)(torch.rand(1, 3, 448, 448))
        self.assertEqual([tuple(f.shape[1:]) for f in features], [(128, 56, 56), (256, 28, 28), (512, 14, 14)])

    def test_resnet50_channels(self):
        self.assertEqual(ResNetEncoder("resnet50", pretrained=False).channels, (512, 1024, 2048))

    def test_unknown_encoder_is_rejected(self):
        with self.assertRaises(ValueError):
            ResNetEncoder("vgg16", pretrained=False)


class StainMapModelTest(unittest.TestCase):
    def test_output_is_a_14_by_14_map_at_448_and_224_px(self):
        model = small_model().eval()
        for size in (448, 224):
            self.assertEqual(tuple(model(torch.rand(2, 3, size, size)).shape), (2, 14, 14))

    def test_frozen_encoder_gets_no_gradients_and_keeps_its_statistics(self):
        model = small_model(frozen=True).train()
        self.assertFalse(model.encoder.training)
        stats = model.encoder.stem[1].running_mean.clone()
        model(torch.rand(2, 3, 448, 448)).sum().backward()
        self.assertTrue(all(p.grad is None for p in model.encoder.parameters()))
        self.assertTrue(all(p.grad is not None for p in model.decoder.parameters()))
        torch.testing.assert_close(model.encoder.stem[1].running_mean, stats)

    def test_fine_tuned_encoder_gets_gradients(self):
        model = small_model().train()
        model(torch.rand(2, 3, 448, 448)).sum().backward()
        self.assertTrue(all(p.grad is not None for p in model.encoder.parameters()))


class MaskedMseTest(unittest.TestCase):
    def setUp(self):
        self.tissue = torch.zeros(2, 14, 14, dtype=torch.bool)
        self.tissue[:, :7] = True
        self.dab = torch.zeros(2, 14, 14)

    def test_glass_squares_are_ignored(self):
        prediction = torch.zeros(2, 14, 14)
        prediction[:, 7:] = 5.0
        self.assertEqual(float(masked_mse(prediction, self.dab, self.tissue, torch.ones(2))), 0.0)

    def test_mean_over_tissue_squares_then_weighted_mean_over_tiles(self):
        prediction = torch.zeros(2, 14, 14)
        prediction[0, :7] = 1.0  # tile 0: error 1 on every tissue square
        prediction[1, :7] = 2.0  # tile 1: error 4
        loss = masked_mse(prediction, self.dab, self.tissue, torch.tensor([0.5, 1.5]))
        self.assertAlmostEqual(float(loss), (0.5 * 1 + 1.5 * 4) / 2, places=6)


class PredictTest(unittest.TestCase):
    def test_predictions_are_clipped_at_zero(self):
        model = small_model().eval()
        with torch.no_grad():
            model.decoder.head.bias.fill_(-100.0)  # every raw output far below 0
        raw = model(torch.rand(2, 3, 224, 224))
        self.assertTrue(bool((raw < 0).all()))
        clipped = predict(model, [{"image": torch.rand(2, 3, 224, 224)}], torch.device("cpu"))
        self.assertEqual(clipped.shape, (2, 14, 14))
        self.assertTrue((clipped == 0).all())


class EpochsSinceBestTest(unittest.TestCase):
    def test_counts_epochs_after_the_lowest_val_mse(self):
        self.assertEqual(epochs_since_best([0.03, 0.02]), 0)
        self.assertEqual(epochs_since_best([0.03, 0.02, 0.04, 0.025, 0.05]), 3)

    def test_a_tie_is_not_a_new_best(self):
        self.assertEqual(epochs_since_best([0.02, 0.02]), 1)

    def test_arm_a_seed_0_would_have_stopped_after_epoch_9(self):
        # rounded val MSE of the first 9 epochs of the 2026-11-09 arm A run; best at epoch 4
        mses = [0.0241, 0.0372, 0.0374, 0.0188, 0.0254, 0.0435, 0.0398, 0.0426, 0.0378]
        self.assertEqual([epochs_since_best(mses[:n]) for n in range(1, 10)], [0, 1, 2, 0, 1, 2, 3, 4, 5])


class ShouldStopTest(unittest.TestCase):
    def test_arm_a_seed_1_runs_to_epoch_10_before_stopping(self):
        # rounded val MSE of the 2026-11-09 arm A seed 1 run: best at epoch 1, stopped after epoch 6 without a minimum
        mses = [0.0287, 0.0406, 0.0455, 0.0339, 0.0503, 0.0376, 0.04, 0.04, 0.04, 0.04]
        self.assertTrue(should_stop(mses[:6], patience=5, min_epochs=0))
        self.assertEqual([should_stop(mses[:n], 5, 10) for n in range(6, 11)], [False] * 4 + [True])

    def test_a_late_best_still_needs_patience_epochs_after_it(self):
        mses = [0.05] * 9 + [0.02] + [0.03] * 4
        self.assertFalse(should_stop(mses, 5, 10))
        self.assertTrue(should_stop(mses + [0.03], 5, 10))

    def test_patience_0_never_stops(self):
        self.assertFalse(should_stop([0.01] + [0.05] * 30, 0, 10))


class ScoreValTest(unittest.TestCase):
    def test_perfect_predictions_score_zero_and_cases_are_split_in_order(self):
        rng = np.random.default_rng(0)
        cases = []
        for slide, n in ((1, 3), (2, 2)):
            dab = rng.uniform(0, 0.5, (n, 14, 14)).astype(np.float32)
            cases.append(Case(slide=slide, split="val", score="3+", dab=dab, hema=np.zeros_like(dab),
                              tissue=np.ones((n, 14, 14), dtype=bool), name=np.array([f"t{i}" for i in range(n)])))
        real = {c.slide: tile_metrics(c.dab, c.tissue) for c in cases}
        mse, per_case, patchiness = score_val(cases, np.concatenate([c.dab for c in cases]), real)
        self.assertEqual(mse, 0.0)
        self.assertEqual(per_case, {"wsi001": 0.0, "wsi002": 0.0})
        self.assertTrue(all(v == 0.0 or np.isnan(v) for v in patchiness.values()))


if __name__ == "__main__":
    unittest.main()
