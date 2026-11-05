import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from her2patch.cases import Case
from her2patch.data import TileDataset, dihedral, make_loader, read_he, tile_weights


def write_tile(path, rgb):
    """Save a 1024 px tile losslessly (PNG content under a .jpg name, as PIL reads by content)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path, format="PNG")


def marked_tile(row, col):
    """A white tile with one 64 px square of the central crop painted black."""
    rgb = np.full((1024, 1024, 3), 255, dtype=np.uint8)
    top, left = 64 + 64 * row, 64 + 64 * col
    rgb[top : top + 64, left : left + 64] = 0
    return rgb


def make_case(tiles_dir, slide, n_tiles, split="train", mark=(0, 0)):
    """A case whose tiles have one square marked in the image, the DAB map and the tissue mask."""
    names = [f"wsi{slide:03d}_id{i}_x0_y{1024 * i}.jpg" for i in range(n_tiles)]
    for name in names:
        write_tile(Path(tiles_dir) / "HE" / split / name, marked_tile(*mark))
    dab = np.zeros((n_tiles, 14, 14), dtype=np.float32)
    dab[:, mark[0], mark[1]] = 1.0
    tissue = dab > 0
    return Case(slide=slide, split=split, score="0", dab=dab, hema=np.zeros_like(dab), tissue=tissue,
                name=np.array(names))


class ReadHeTest(unittest.TestCase):
    def test_crop_and_reduce_average_blocks_of_the_central_896_px(self):
        rng = np.random.default_rng(0)
        rgb = rng.integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.jpg"
            write_tile(path, rgb)
            image = read_he(path)
        self.assertEqual(image.shape, (448, 448, 3))
        expected = rgb[64:960, 64:960].astype(np.float64).reshape(448, 2, 448, 2, 3).mean(axis=(1, 3))
        self.assertLessEqual(np.abs(image - expected).max(), 0.5)

    def test_reduce_by_four_gives_224_px(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.jpg"
            write_tile(path, marked_tile(0, 0))
            self.assertEqual(read_he(path, reduce=4).shape, (224, 224, 3))

    def test_wrong_tile_size_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.jpg"
            Image.new("RGB", (512, 512)).save(path, format="PNG")
            with self.assertRaises(ValueError):
                read_he(path)


class DihedralTest(unittest.TestCase):
    def test_eight_transforms_are_all_different(self):
        a = np.arange(9).reshape(3, 3)
        seen = {dihedral(a, k, flip).tobytes() for k in range(4) for flip in (False, True)}
        self.assertEqual(len(seen), 8)


class TileDatasetTest(unittest.TestCase):
    def test_item_shapes_and_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            item = TileDataset([make_case(tmp, 1, 2)], tmp, "train")[0]
        self.assertEqual(item["image"].shape, (3, 448, 448))
        self.assertEqual(item["image"].dtype, torch.float32)
        self.assertGreaterEqual(item["image"].min(), 0.0)
        self.assertLessEqual(item["image"].max(), 1.0)
        self.assertEqual(item["dab"].shape, (14, 14))
        self.assertEqual(item["tissue"].dtype, torch.bool)
        self.assertEqual(item["slide"], 1)
        self.assertEqual(float(item["weight"]), 1.0)

    def test_augmentation_moves_the_image_and_maps_together(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = TileDataset([make_case(tmp, 1, 1, mark=(2, 5))], tmp, "train", augment=True)
            torch.manual_seed(0)
            positions = set()
            for _ in range(64):
                item = dataset[0]
                # The black square in the 448 px image is 32 px per map square.
                dark = (item["image"].mean(axis=0) < 0.5).nonzero()
                image_square = tuple((dark.min(axis=0).values // 32).tolist())
                dab_square = tuple(int(i) for i in item["dab"].nonzero()[0])
                tissue_square = tuple(int(i) for i in item["tissue"].nonzero()[0])
                self.assertEqual(image_square, dab_square)
                self.assertEqual(tissue_square, dab_square)
                positions.add(dab_square)
        self.assertEqual(len(positions), 8)

    def test_no_augmentation_leaves_maps_as_they_are(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = make_case(tmp, 1, 1, mark=(2, 5))
            item = TileDataset([case], tmp, "train")[0]
        np.testing.assert_array_equal(item["dab"].numpy(), case.dab[0])

    def test_case_from_another_split_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                TileDataset([make_case(tmp, 1, 1, split="val")], tmp, "train")


class TileWeightsTest(unittest.TestCase):
    def test_every_case_gets_the_same_total_and_the_mean_is_one(self):
        slides = [1] * 9 + [2] * 3
        weights = tile_weights(slides)
        self.assertAlmostEqual(weights[:9].sum(), weights[9:].sum(), places=5)
        self.assertAlmostEqual(weights.mean(), 1.0, places=6)


class MakeLoaderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cases = [make_case(self.tmp.name, 1, 12), make_case(self.tmp.name, 2, 3)]

    def tearDown(self):
        self.tmp.cleanup()

    def loader(self, case_balance, **kwargs):
        return make_loader(self.cases, self.tmp.name, "train", batch_size=5, case_balance=case_balance, **kwargs)

    def test_sample_draws_cases_about_equally_with_unit_weights(self):
        loader = self.loader("sample")
        slides = Counter()
        for _ in range(40):
            for batch in loader:
                slides.update(batch["slide"].tolist())
                self.assertTrue(torch.all(batch["weight"] == 1.0))
        share = slides[2] / sum(slides.values())
        self.assertAlmostEqual(share, 0.5, delta=0.05)

    def test_loss_visits_every_tile_once_and_weights_cases_equally(self):
        slides, weight_per_slide = Counter(), Counter()
        for batch in self.loader("loss"):
            for slide, weight in zip(batch["slide"].tolist(), batch["weight"].tolist()):
                slides[slide] += 1
                weight_per_slide[slide] += weight
        self.assertEqual(slides, Counter({1: 12, 2: 3}))
        self.assertAlmostEqual(weight_per_slide[1], weight_per_slide[2], places=4)

    def test_none_keeps_tile_order_for_evaluation(self):
        slides = [s for batch in self.loader(None) for s in batch["slide"].tolist()]
        self.assertEqual(slides, [1] * 12 + [2] * 3)

    def test_same_seed_gives_the_same_draws(self):
        first = [batch["slide"].tolist() for batch in self.loader("sample", seed=3)]
        second = [batch["slide"].tolist() for batch in self.loader("sample", seed=3)]
        self.assertEqual(first, second)

    def test_unknown_case_balance_is_rejected(self):
        with self.assertRaises(ValueError):
            self.loader("tiles")


if __name__ == "__main__":
    unittest.main()
