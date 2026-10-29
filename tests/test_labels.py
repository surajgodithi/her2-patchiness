import unittest

import numpy as np

from her2patch.labels import (
    CROP_PX,
    GRID,
    MIN_TISSUE_SQUARES,
    RGB_FROM_HED,
    SQUARE_PX,
    TILE_PX,
    dab_map,
    hema_map,
    keep_tile,
    tissue_mask,
)

MARGIN = (TILE_PX - CROP_PX) // 2


def white_tile():
    return np.full((TILE_PX, TILE_PX, 3), 255, dtype=np.uint8)


def stain_colour(stain, density):
    """RGB of a pure stain (0 hematoxylin, 1 eosin, 2 DAB) at an optical density."""
    return np.round(255 * 10 ** (-density * RGB_FROM_HED[stain])).astype(np.uint8)


def paint_squares(tile, rows, cols, colour):
    """Fill whole grid squares, given as slices in grid units."""
    r = slice(MARGIN + rows.start * SQUARE_PX, MARGIN + rows.stop * SQUARE_PX)
    c = slice(MARGIN + cols.start * SQUARE_PX, MARGIN + cols.stop * SQUARE_PX)
    tile[r, c] = colour


class DabMapTest(unittest.TestCase):
    def test_white_tile_has_no_dab(self):
        dab = dab_map(white_tile())
        self.assertEqual(dab.shape, (GRID, GRID))
        self.assertEqual(dab.dtype, np.float32)
        self.assertTrue((dab == 0).all())

    def test_known_dab_density_is_recovered_in_the_painted_squares(self):
        tile = white_tile()
        paint_squares(tile, slice(2, 5), slice(3, 7), stain_colour(2, 0.5))
        dab = dab_map(tile)
        painted = np.zeros((GRID, GRID), dtype=bool)
        painted[2:5, 3:7] = True
        np.testing.assert_allclose(dab[painted], 0.5, atol=0.01)
        np.testing.assert_allclose(dab[~painted], 0.0, atol=1e-6)

    def test_hematoxylin_alone_gives_almost_no_dab(self):
        tile = white_tile()
        paint_squares(tile, slice(0, GRID), slice(0, GRID), stain_colour(0, 0.5))
        np.testing.assert_allclose(dab_map(tile), 0.0, atol=0.01)

    def test_border_outside_the_central_crop_is_ignored(self):
        tile = np.broadcast_to(stain_colour(2, 1.0), (TILE_PX, TILE_PX, 3)).copy()
        tile[MARGIN:-MARGIN, MARGIN:-MARGIN] = 255
        self.assertTrue((dab_map(tile) == 0).all())
        self.assertFalse(tissue_mask(tile).any())

    def test_wrong_tile_size_is_rejected(self):
        with self.assertRaises(ValueError):
            dab_map(np.full((512, 512, 3), 255, dtype=np.uint8))


class HemaMapTest(unittest.TestCase):
    def test_white_tile_has_no_hematoxylin(self):
        hema = hema_map(white_tile())
        self.assertEqual(hema.shape, (GRID, GRID))
        self.assertEqual(hema.dtype, np.float32)
        self.assertTrue((hema == 0).all())

    def test_known_hematoxylin_density_is_recovered_in_the_painted_squares(self):
        tile = white_tile()
        paint_squares(tile, slice(6, 9), slice(1, 4), stain_colour(0, 0.4))
        hema = hema_map(tile)
        painted = np.zeros((GRID, GRID), dtype=bool)
        painted[6:9, 1:4] = True
        np.testing.assert_allclose(hema[painted], 0.4, atol=0.01)
        np.testing.assert_allclose(hema[~painted], 0.0, atol=1e-6)

    def test_hematoxylin_is_recovered_from_a_mix_with_eosin(self):
        density = 0.3 * RGB_FROM_HED[0] + 0.5 * RGB_FROM_HED[1]
        colour = np.round(255 * 10 ** -density).astype(np.uint8)
        tile = np.broadcast_to(colour, (TILE_PX, TILE_PX, 3)).copy()
        np.testing.assert_allclose(hema_map(tile), 0.3, atol=0.01)

    def test_colour_off_the_two_stain_plane_still_gives_positive_hematoxylin(self):
        # Magenta of the kind the HER2match H&E tiles show. Three-stain unmixing
        # with DAB gives this pixel negative hematoxylin.
        tile = np.broadcast_to(np.array([245, 114, 164], dtype=np.uint8), (TILE_PX, TILE_PX, 3)).copy()
        self.assertTrue((hema_map(tile) > 0.03).all())

    def test_eosin_alone_gives_almost_no_hematoxylin(self):
        tile = white_tile()
        paint_squares(tile, slice(0, GRID), slice(0, GRID), stain_colour(1, 0.5))
        np.testing.assert_allclose(hema_map(tile), 0.0, atol=0.01)

    def test_border_outside_the_central_crop_is_ignored(self):
        tile = np.broadcast_to(stain_colour(0, 1.0), (TILE_PX, TILE_PX, 3)).copy()
        tile[MARGIN:-MARGIN, MARGIN:-MARGIN] = 255
        self.assertTrue((hema_map(tile) == 0).all())


class TissueMaskTest(unittest.TestCase):
    def test_white_tile_is_all_glass(self):
        mask = tissue_mask(white_tile())
        self.assertEqual(mask.shape, (GRID, GRID))
        self.assertEqual(mask.dtype, bool)
        self.assertFalse(mask.any())

    def test_pixel_threshold_sits_between_grey_238_and_237(self):
        # Optical density is 0.0300 at 238 and 0.0318 at 237; tissue is above 0.03.
        self.assertFalse(tissue_mask(np.full((TILE_PX, TILE_PX, 3), 238, dtype=np.uint8)).any())
        self.assertTrue(tissue_mask(np.full((TILE_PX, TILE_PX, 3), 237, dtype=np.uint8)).all())

    def test_square_with_exactly_half_tissue_counts_as_tissue(self):
        tile = white_tile()
        top, left = MARGIN + 5 * SQUARE_PX, MARGIN + 8 * SQUARE_PX
        tile[top : top + SQUARE_PX, left : left + SQUARE_PX // 2] = 100
        mask = tissue_mask(tile)
        self.assertTrue(mask[5, 8])
        self.assertEqual(mask.sum(), 1)

    def test_square_with_just_under_half_tissue_is_glass(self):
        tile = white_tile()
        top, left = MARGIN + 5 * SQUARE_PX, MARGIN + 8 * SQUARE_PX
        tile[top : top + SQUARE_PX, left : left + SQUARE_PX // 2 - 1] = 100
        self.assertFalse(tissue_mask(tile).any())


class KeepTileTest(unittest.TestCase):
    def test_tile_needs_forty_tissue_squares(self):
        mask = np.zeros((GRID, GRID), dtype=bool)
        mask.flat[: MIN_TISSUE_SQUARES - 1] = True
        self.assertFalse(keep_tile(mask))
        mask.flat[MIN_TISSUE_SQUARES - 1] = True
        self.assertTrue(keep_tile(mask))


if __name__ == "__main__":
    unittest.main()
