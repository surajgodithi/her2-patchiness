import json
import unittest
from pathlib import Path

import numpy as np
import torch

from her2patch.cases import Case
from her2patch.metrics import tile_metrics
from her2patch.models import Decoder, ResNetEncoder, StainMapModel, UNI2Encoder, masked_mse
from argparse import Namespace

from scripts.score_runs import arm_of
from scripts.train import (base_arm, code_commit, epochs_since_best, loss_weights, predict, resolve_encoder,
                           run_config, run_name, score_val, selection_value, should_stop, val_loss, weights_to_save)


def small_model(frozen=False):
    """ResNet-18 without pretrained weights, so tests never download anything."""
    torch.manual_seed(0)
    return StainMapModel(ResNetEncoder("resnet18", pretrained=False), frozen=frozen, width=16)


def small_uni():
    """The UNI2-h design shrunk to one block and without pretrained weights."""
    torch.manual_seed(0)
    return UNI2Encoder(pretrained=False, depth=1, embed_dim=32, num_heads=2)


class FakeViT(torch.nn.Module):
    """Stands in for the timm model: 9 huge prefix tokens, then patch tokens valued 100 * row + column."""

    num_prefix_tokens = 9

    def forward_features(self, x):
        side = x.shape[-1] // 14
        patches = torch.tensor([[100.0 * r + c] for r in range(side) for c in range(side)])
        tokens = torch.cat([torch.full((9, 1), 1e6), patches])
        return tokens.expand(len(x), -1, -1)


class UNI2EncoderTest(unittest.TestCase):
    def test_token_grid_is_resampled_to_the_resnet_sizes_at_448_and_224_px(self):
        encoder = small_uni().eval()
        for size, sides in ((448, (56, 28, 14)), (224, (28, 14, 7))):
            features = encoder(torch.rand(2, 3, size, size))
            self.assertEqual([tuple(f.shape[1:]) for f in features], [(32, s, s) for s in sides])

    def test_prefix_tokens_are_dropped_and_rows_and_columns_keep_their_places(self):
        encoder = small_uni()
        encoder.net = FakeViT()
        grid = encoder(torch.rand(1, 3, 448, 448))[1][0, 0]
        self.assertLess(float(grid.max()), 4000)
        self.assertLess(float(grid[0, 0]), float(grid[0, -1]))
        self.assertLess(float(grid[0, -1]), float(grid[-1, 0]))

    def test_frozen_model_gives_a_14_by_14_map_and_only_the_decoder_learns(self):
        model = StainMapModel(small_uni(), frozen=True, width=16).train()
        self.assertFalse(model.encoder.training)
        for size in (448, 224):
            self.assertEqual(tuple(model(torch.rand(2, 3, size, size)).shape), (2, 14, 14))
        model(torch.rand(2, 3, 448, 448)).sum().backward()
        self.assertTrue(all(p.grad is None for p in model.encoder.parameters()))
        self.assertTrue(all(p.grad is not None for p in model.decoder.parameters()))

    def test_decoder_is_a_similar_size_to_the_resnet_50_one(self):
        count = lambda channels: sum(p.numel() for p in Decoder(channels).parameters())
        self.assertAlmostEqual(count((512, 1024, 2048)) / 1e6, 1.64, places=1)
        self.assertAlmostEqual(count((1536, 1536, 1536)) / 1e6, 1.77, places=1)


class ArmSettingsTest(unittest.TestCase):
    def test_each_arm_gets_its_default_encoder(self):
        self.assertEqual(resolve_encoder("A", None), "resnet50")
        self.assertEqual(resolve_encoder("B", "resnet18"), "resnet18")
        self.assertEqual(resolve_encoder("C", None), "uni2h")

    def test_arm_and_encoder_must_match(self):
        with self.assertRaises(ValueError):
            resolve_encoder("C", "resnet50")
        with self.assertRaises(ValueError):
            resolve_encoder("A", "uni2h")

    def test_arm_c_saves_only_the_decoder(self):
        model = StainMapModel(small_uni(), frozen=True, width=16)
        self.assertEqual(set(weights_to_save(model, "C")), set(model.decoder.state_dict()))
        self.assertEqual(set(weights_to_save(model, "B")), set(model.state_dict()))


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
        mse, per_case, patchiness, correlation = score_val(cases, np.concatenate([c.dab for c in cases]), real)
        self.assertAlmostEqual(correlation["within-case r"], 1.0, places=6)
        self.assertEqual(correlation["cases left out"], 0)
        self.assertEqual(mse, 0.0)
        self.assertEqual(per_case, {"wsi001": 0.0, "wsi002": 0.0})
        self.assertTrue(all(v == 0.0 or np.isnan(v) for v in patchiness.values()))


    def test_val_loss_is_zero_for_perfect_predictions_and_averages_cases(self):
        rng = np.random.default_rng(1)
        cases = []
        for slide, n in ((1, 3), (2, 2)):
            dab = rng.uniform(0, 0.5, (n, 14, 14)).astype(np.float32)
            cases.append(Case(slide=slide, split="val", score="3+", dab=dab, hema=np.zeros_like(dab),
                              tissue=np.ones((n, 14, 14), dtype=bool), name=np.array([f"t{i}" for i in range(n)])))
        perfect = val_loss(cases, np.concatenate([c.dab for c in cases]), 1.0, 1.0)
        self.assertEqual(set(perfect), {"total", "mse", "moran", "stats"})
        self.assertTrue(all(v == 0.0 for v in perfect.values()))
        # Case 1 is off by 0.1 everywhere, case 2 is perfect: the MSE is averaged over cases, not tiles.
        shifted = np.concatenate([cases[0].dab + 0.1, cases[1].dab])
        self.assertAlmostEqual(val_loss(cases, shifted, 0, 0)["mse"], 0.01 / 2, places=6)


class ArmDTest(unittest.TestCase):
    def args(self, **kw):
        base = dict(arm="D", base="A", encoder="resnet50", size=448, balance="sample", moran_weight=1.0,
                    stats_weight=0.5, seed=2, window=5, min_window=3, spread="sd", moran_variance="own",
                    warmup_epochs=2, select="val_mse", moran_form="local", loss_input="raw")
        return Namespace(**{**base, **kw})

    def test_run_names(self):
        self.assertEqual(run_name(self.args()), "DA-resnet50-448-sample-a1-b0p5-s2")
        self.assertEqual(run_name(self.args(arm="A", base=None)), "A-resnet50-448-sample-s2")

    def test_arm_d_names_tag_options_that_are_not_the_defaults(self):
        self.assertEqual(run_name(self.args(moran_weight=0.01, stats_weight=0.1, seed=0)),
                         "DA-resnet50-448-sample-a0p01-b0p1-s0")
        self.assertEqual(run_name(self.args(moran_weight=0, stats_weight=0.3, window=1, min_window=1, seed=0)),
                         "DA-resnet50-448-sample-a0-b0p3-w1m1-s0")
        self.assertEqual(run_name(self.args(window=3, min_window=3)), "DA-resnet50-448-sample-a1-b0p5-w3m3-s2")
        self.assertEqual(run_name(self.args(base="C", encoder="uni2h", spread="var", moran_variance="real",
                                            warmup_epochs=0, select="val_loss")),
                         "DC-uni2h-448-sample-a1-b0p5-var-mreal-wu0-selloss-s2")

    def test_global_moran_and_clipped_loss_input_are_tagged_after_mreal(self):
        self.assertEqual(run_name(self.args(moran_weight=0.003, stats_weight=0, seed=0, moran_form="global",
                                            loss_input="clipped")),
                         "DA-resnet50-448-sample-a0p003-b0-mglob-clip-s0")
        self.assertEqual(run_name(self.args(moran_variance="real", moran_form="global", warmup_epochs=0)),
                         "DA-resnet50-448-sample-a1-b0p5-mreal-mglob-wu0-s2")
        for a in (0.003, 0.01, 0.03, 0.1):
            name = run_name(self.args(moran_weight=a, stats_weight=0, seed=0, moran_form="global",
                                      loss_input="clipped"))
            self.assertLessEqual(len(name), 47, name)

    def test_the_stats_only_run_and_the_l1_control_get_different_names(self):
        stats_only = self.args(moran_weight=0, stats_weight=0.3)
        l1_control = self.args(moran_weight=0, stats_weight=0.3, window=1, min_window=1)
        self.assertNotEqual(run_name(stats_only), run_name(l1_control))
        self.assertEqual(arm_of(run_name(l1_control)), "DA-resnet50-448-sample-a0-b0p3-w1m1")

    def test_baseline_names_ignore_the_loss_options(self):
        self.assertEqual(run_name(self.args(arm="B", base=None, window=1, min_window=1)), "B-resnet50-448-sample-s2")

    def test_base_arm(self):
        self.assertEqual(base_arm("D", "C"), "C")
        self.assertEqual(base_arm("B", None), "B")
        with self.assertRaises(ValueError):
            base_arm("D", None)
        with self.assertRaises(ValueError):
            base_arm("A", "B")

    def test_loss_weights_are_zero_for_baselines_and_during_warm_up(self):
        self.assertEqual(loss_weights("A", 5, 1.0, 2.0, 2), (0.0, 0.0))
        self.assertEqual(loss_weights("D", 2, 1.0, 2.0, 2), (0.0, 0.0))
        self.assertEqual(loss_weights("D", 3, 1.0, 2.0, 2), (1.0, 2.0))
        self.assertEqual(loss_weights("D", 1, 1.0, 2.0, 0), (1.0, 2.0))

    def test_warm_up_epochs_are_never_the_best_epoch(self):
        # Arm D, 2 warm-up epochs: epoch 1 has the lowest val MSE but must not be chosen.
        mses = [0.010, 0.030, 0.020, 0.025]
        selected = [selection_value("D", e, 2, m) for e, m in enumerate(mses, start=1)]
        self.assertEqual(selected[:2], [float("inf")] * 2)
        self.assertEqual(int(np.argmin(selected)), 2)
        self.assertEqual(epochs_since_best(selected), 1)

    def test_selection_value_is_unchanged_for_baselines_and_after_warm_up(self):
        self.assertEqual(selection_value("A", 1, 2, 0.01), 0.01)
        self.assertEqual(selection_value("D", 3, 2, 0.01), 0.01)
        self.assertEqual(selection_value("D", 1, 0, 0.01), 0.01)

    def test_patience_counts_from_the_first_epoch_after_warm_up(self):
        # Warm-up epochs 1 and 2, then no improvement after epoch 3: patience 5 stops after epoch 8, not 7.
        selected = [selection_value("D", e, 2, m) for e, m in enumerate([0.01, 0.01] + [0.02] + [0.03] * 5, start=1)]
        self.assertFalse(should_stop(selected[:7], patience=5, min_epochs=0))
        self.assertTrue(should_stop(selected, patience=5, min_epochs=0))



class RunConfigTest(unittest.TestCase):
    def test_every_argument_is_saved_with_paths_as_strings(self):
        args = Namespace(arm="D", base="A", window=1, min_window=1, moran_weight=0.0, out=Path("runs"))
        config = run_config(args, "abc1234")
        self.assertEqual(config["commit"], "abc1234")
        self.assertEqual(config["args"]["window"], 1)
        self.assertEqual(config["args"]["out"], "runs")
        json.dumps(config)  # must be plain JSON

    def test_commit_comes_from_the_launcher_before_git(self):
        self.assertEqual(code_commit({"HER2PATCH_COMMIT": "abc1234"}, git=lambda: self.fail("asked git")), "abc1234")

    def test_commit_falls_back_to_git_then_to_none(self):
        self.assertEqual(code_commit({}, git=lambda: "def5678"), "def5678")

        def no_git():
            raise OSError("no git")
        self.assertIsNone(code_commit({}, git=no_git))


if __name__ == "__main__":
    unittest.main()
