import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import scripts.score_predictions as score_predictions
from her2patch.cases import Case
from her2patch.models import ResNetEncoder, StainMapModel
from scripts.predict import check_split, load_weights
from scripts.score_predictions import mean_over_cases, score_cases, share_from
from scripts.train import weights_to_save


def small_model(frozen=False, seed=0):
    """ResNet-18 without pretrained weights, so tests never download anything."""
    torch.manual_seed(seed)
    return StainMapModel(ResNetEncoder("resnet18", pretrained=False), frozen=frozen, width=16)


def random_cases():
    rng = np.random.default_rng(0)
    cases = []
    for slide, n in ((1, 3), (2, 2)):
        dab = rng.uniform(0, 0.5, (n, 14, 14)).astype(np.float32)
        cases.append(Case(slide=slide, split="val", score="3+", dab=dab, hema=np.zeros_like(dab),
                          tissue=np.ones((n, 14, 14), dtype=bool), name=np.array([f"t{i}" for i in range(n)])))
    return cases


class CheckSplitTest(unittest.TestCase):
    def test_test_needs_final(self):
        with self.assertRaises(SystemExit):
            check_split("test", False)
        self.assertIsNone(check_split("test", True))
        self.assertIsNone(check_split("val", False))

    def test_the_scoring_script_uses_the_same_guard(self):
        self.assertIs(score_predictions.check_split, check_split)


class LoadWeightsTest(unittest.TestCase):
    def test_a_base_a_checkpoint_round_trips(self):
        model, other = small_model(), small_model(seed=1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "best.pt"
            torch.save(weights_to_save(model, "A"), path)
            load_weights(other, "A", path)
        model.eval(), other.eval()
        image = torch.rand(2, 3, 224, 224)
        with torch.no_grad():
            torch.testing.assert_close(model(image), other(image))

    def test_a_base_c_checkpoint_loads_into_the_decoder_only(self):
        model, other = small_model(frozen=True), small_model(frozen=True, seed=1)
        encoder_before = {k: v.clone() for k, v in other.encoder.state_dict().items()}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "best.pt"
            torch.save(weights_to_save(model, "C"), path)
            load_weights(other, "C", path)
        for k, v in other.encoder.state_dict().items():
            torch.testing.assert_close(v, encoder_before[k])
        for k, v in other.decoder.state_dict().items():
            torch.testing.assert_close(v, model.decoder.state_dict()[k])

    def test_a_decoder_only_file_loaded_as_arm_a_fails_loudly(self):
        model, other = small_model(), small_model(seed=1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "best.pt"
            torch.save(weights_to_save(model, "C"), path)
            with self.assertRaises(RuntimeError):
                load_weights(other, "A", path)


class ScoreCasesTest(unittest.TestCase):
    def test_perfect_predictions_score_zero(self):
        rows = score_cases(random_cases(), lambda c: c.dab)
        self.assertEqual([r["case"] for r in rows], ["wsi001", "wsi002"])
        for r in rows:
            self.assertEqual(r["MSE"], 0.0)
            self.assertAlmostEqual(r["within-case r"], 1.0, places=6)
            for m in score_predictions.PATCHINESS:
                self.assertTrue(r[m] == 0.0 or math.isnan(r[m]))

    def test_predictions_are_clipped_at_0(self):
        cases = random_cases()
        self.assertEqual(score_cases(cases, lambda c: c.dab * 0 - 1)[0]["MSE"],
                         score_cases(cases, lambda c: c.dab * 0)[0]["MSE"])

    def test_mean_over_cases_ignores_nan(self):
        rows = [{"case": "wsi001", "score": "0", "MSE": 0.1, "Moran's I": float("nan")},
                {"case": "wsi002", "score": "3+", "MSE": 0.3, "Moran's I": 0.2}]
        self.assertEqual(mean_over_cases(rows), {"MSE": 0.2, "Moran's I": 0.2})

    def test_share_from_one_case(self):
        rows = [dict({"case": f"wsi00{i}"}, **{m: float(i) for m in score_predictions.PATCHINESS}) for i in (1, 3)]
        self.assertEqual(share_from(rows, "wsi003")["strong share"], 0.75)


if __name__ == "__main__":
    unittest.main()
