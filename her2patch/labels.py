"""DAB targets and tissue masks for HER2match tile pairs.

Every number here is fixed in docs/project-brief.md under "Fixed design".
A tile is 1024 px at 0.25 microns per pixel. Its central 896 px is cut into a
14 by 14 grid of 64 px squares, 16 microns each.
"""

import numpy as np

TILE_PX = 1024
CROP_PX = 896
GRID = 14
SQUARE_PX = CROP_PX // GRID
TISSUE_OD = 0.03
MIN_TISSUE_SQUARES = 40

# Ruifrok and Johnston stain vectors; rows are hematoxylin, eosin and DAB.
RGB_FROM_HED = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
HED_FROM_RGB = np.linalg.inv(RGB_FROM_HED)
# H&E slides carry no DAB, so hematoxylin there is unmixed against hematoxylin
# and eosin only, by least squares. Columns are hematoxylin and eosin.
HE_FROM_RGB = np.linalg.pinv(RGB_FROM_HED[:2])


def optical_density(rgb):
    """Optical density (log base 10) per channel of a uint8 RGB image.

    Pixel values of 0 are read as 1 so the log stays finite.
    """
    return -np.log10(np.maximum(rgb.astype(np.float32), 1.0) / 255.0)


def central_crop(tile):
    """Central 896 px of a 1024 px RGB tile."""
    if tile.shape != (TILE_PX, TILE_PX, 3):
        raise ValueError(f"expected a {TILE_PX} px RGB tile, got shape {tile.shape}")
    margin = (TILE_PX - CROP_PX) // 2
    return tile[margin : margin + CROP_PX, margin : margin + CROP_PX]


def per_square(pixel_map):
    """Mean of an 896 px map over each 64 px square, giving a 14 by 14 grid."""
    return pixel_map.reshape(GRID, SQUARE_PX, GRID, SQUARE_PX).mean(axis=(1, 3))


def stain_map(tile, to_stain):
    """Mean optical density per square of one stain, as float32.

    to_stain is the unmixing column for that stain, e.g. HED_FROM_RGB[:, 2] for DAB.
    Negative values from unmixing are clipped to 0 before averaging.
    """
    od = optical_density(central_crop(tile))
    # Written out per channel: matmul on Apple's BLAS raises spurious warnings.
    density = od[..., 0] * to_stain[0] + od[..., 1] * to_stain[1] + od[..., 2] * to_stain[2]
    return per_square(np.maximum(density, 0.0)).astype(np.float32)


def dab_map(ihc_tile):
    """Mean DAB optical density per square of an IHC tile, as float32."""
    return stain_map(ihc_tile, HED_FROM_RGB[:, 2])


def hema_map(he_tile):
    """Mean hematoxylin optical density per square of an H&E tile, as float32."""
    return stain_map(he_tile, HE_FROM_RGB[:, 0])


def tissue_mask(he_tile):
    """True for each square where at least half the H&E pixels are tissue."""
    od = optical_density(central_crop(he_tile)).mean(axis=2)
    return per_square(od > TISSUE_OD) >= 0.5


def keep_tile(mask):
    """A tile is kept when it has at least 40 tissue squares."""
    return int(mask.sum()) >= MIN_TISSUE_SQUARES
