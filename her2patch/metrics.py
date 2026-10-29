"""Patchiness metrics per tile, computed the same way on real and predicted maps.

Definitions are fixed in docs/project-brief.md ("Definitions" and "Evaluation").
Every function takes DAB maps of shape (n, 14, 14) and the matching tissue mask;
glass squares are never scored.
"""

import numpy as np

STRONG_DAB = 0.2
FLAT_SD = 0.0075
MORAN_EPS = (FLAT_SD / 3) ** 2
MIN_ISLAND = 2
PROXIMITY_RADIUS = 2
PROXIMITY_CHECK_RADII = (1, 3)
QUEEN = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]


def shifted(maps, dr, dc, pad):
    """maps moved by (dr, dc) squares, filled with 0 from outside the tile; pad >= |dr|, |dc|."""
    grid = maps.shape[1]
    padded = np.pad(maps, ((0, 0), (pad, pad), (pad, pad)))
    return padded[:, pad + dr : pad + dr + grid, pad + dc : pad + dc + grid]


def strong(dab, tissue):
    return (dab >= STRONG_DAB) & tissue


def tissue_sd(dab, tissue):
    """Standard deviation of DAB over each tile's tissue squares."""
    t = tissue.astype(np.float64)
    n = t.sum(axis=(1, 2))
    mean = (dab * t).sum(axis=(1, 2)) / n
    return np.sqrt((((dab - mean[:, None, None]) * t) ** 2).sum(axis=(1, 2)) / n)


def is_flat(dab, tissue):
    """True for tiles whose map counts as flat (DAB SD over tissue below 0.0075)."""
    return tissue_sd(dab, tissue) < FLAT_SD


def strong_share(dab, tissue):
    """Share of tissue squares with DAB of 0.2 or more."""
    return strong(dab, tissue).sum(axis=(1, 2)) / tissue.sum(axis=(1, 2))


def island_sizes(strong_tile):
    """Sizes of 8-connected groups of strong squares in one tile, all sizes."""
    seen = np.zeros_like(strong_tile)
    rows, cols = strong_tile.shape
    sizes = []
    for r0, c0 in zip(*np.nonzero(strong_tile)):
        if seen[r0, c0]:
            continue
        seen[r0, c0] = True
        stack, size = [(r0, c0)], 0
        while stack:
            r, c = stack.pop()
            size += 1
            for dr, dc in QUEEN:
                rr, cc = r + dr, c + dc
                if 0 <= rr < rows and 0 <= cc < cols and strong_tile[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True
                    stack.append((rr, cc))
        sizes.append(size)
    return sizes


def islands(dab, tissue):
    """Island count and mean island size (squares) per tile; size is 0 with no islands.

    An island is an 8-connected group of at least 2 strong tissue squares.
    """
    count = np.zeros(len(dab))
    size = np.zeros(len(dab))
    for i, tile in enumerate(strong(dab, tissue)):
        kept = [s for s in island_sizes(tile) if s >= MIN_ISLAND]
        if kept:
            count[i], size[i] = len(kept), np.mean(kept)
    return count, size


def morans_i(dab, tissue):
    """Global Moran's I per tile over tissue squares: queen neighbours, row-standardized.

    The epsilon is added to the variance in the denominator, so a constant map scores 0.
    """
    t = tissue.astype(np.float64)
    n = t.sum(axis=(1, 2))
    mean = (dab * t).sum(axis=(1, 2)) / n
    z = (dab - mean[:, None, None]) * t
    neighbour_sum = sum(shifted(z, dr, dc, 1) for dr, dc in QUEEN)
    neighbour_count = sum(shifted(t, dr, dc, 1) for dr, dc in QUEEN)
    has_neighbours = tissue & (neighbour_count > 0)
    lag = np.where(has_neighbours, neighbour_sum / np.maximum(neighbour_count, 1), 0.0)
    covariance = (z * lag).sum(axis=(1, 2)) / np.maximum(has_neighbours.sum(axis=(1, 2)), 1)
    variance = (z**2).sum(axis=(1, 2)) / n
    return covariance / (variance + MORAN_EPS)


def proximity(dab, tissue, radius=PROXIMITY_RADIUS):
    """Share of weak tissue squares within `radius` squares of a strong one, diagonals included.

    Weak is any tissue square below the strong cutoff. A tile with no strong squares
    scores 0; a tile with no weak squares is NaN here, and patchiness_errors decides
    what that means.
    """
    s = strong(dab, tissue)
    near = np.zeros_like(s)
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            near |= shifted(s, dr, dc, radius)
    weak = tissue & ~s
    n_weak = weak.sum(axis=(1, 2))
    share = (weak & near).sum(axis=(1, 2)) / np.maximum(n_weak, 1)
    share = np.where(s.any(axis=(1, 2)), share, 0.0)
    return np.where(n_weak > 0, share, np.nan)


def tile_metrics(dab, tissue):
    """Every metric per tile, keyed by name. Checks are marked."""
    dab = dab.astype(np.float64)
    count, size = islands(dab, tissue)
    metrics = {
        "strong share": strong_share(dab, tissue),
        "island count": count,
        "island size": size,
        "Moran's I": morans_i(dab, tissue),
        f"proximity r{PROXIMITY_RADIUS}": proximity(dab, tissue),
    }
    for radius in PROXIMITY_CHECK_RADII:
        metrics[f"check: proximity r{radius}"] = proximity(dab, tissue, radius)
    return metrics


def patchiness_errors(case, prediction, real=None):
    """Mean absolute error per metric over the case's tiles.

    Moran's I skips tiles whose real map is flat. Proximity skips tiles whose real
    map has no weak squares; a predicted map with no weak squares scores 1, since
    no weak square is far from a strong one. A metric with no scorable tile in the
    case is NaN. Pass real=tile_metrics(case.dab, case.tissue) to reuse it across
    predictions.
    """
    real = tile_metrics(case.dab, case.tissue) if real is None else real
    predicted = tile_metrics(prediction, case.tissue)
    flat = is_flat(case.dab, case.tissue)
    errors = {}
    for name in real:
        value = predicted[name]
        if "proximity" in name:
            value = np.where(np.isnan(value), 1.0, value)
        error = np.abs(value - real[name])
        if name == "Moran's I":
            error = np.where(flat, np.nan, error)
        errors[name] = float(np.nanmean(error)) if np.isfinite(error).any() else float("nan")
    return errors
