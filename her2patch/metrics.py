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


def strong(dab, tissue, cutoff=STRONG_DAB):
    return (dab >= cutoff) & tissue


def tissue_sd(dab, tissue):
    """Standard deviation of DAB over each tile's tissue squares."""
    t = tissue.astype(np.float64)
    n = t.sum(axis=(1, 2))
    mean = (dab * t).sum(axis=(1, 2)) / n
    return np.sqrt((((dab - mean[:, None, None]) * t) ** 2).sum(axis=(1, 2)) / n)


def is_flat(dab, tissue):
    """True for tiles whose map counts as flat (DAB SD over tissue below 0.0075)."""
    return tissue_sd(dab, tissue) < FLAT_SD


def strong_share(dab, tissue, cutoff=STRONG_DAB):
    """Share of tissue squares with DAB of 0.2 (or `cutoff`) or more."""
    return strong(dab, tissue, cutoff).sum(axis=(1, 2)) / tissue.sum(axis=(1, 2))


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


def islands(dab, tissue, cutoff=STRONG_DAB):
    """Island count and mean island size (squares) per tile; size is 0 with no islands.

    An island is an 8-connected group of at least 2 strong tissue squares.
    """
    count = np.zeros(len(dab))
    size = np.zeros(len(dab))
    for i, tile in enumerate(strong(dab, tissue, cutoff)):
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


def proximity(dab, tissue, radius=PROXIMITY_RADIUS, cutoff=STRONG_DAB):
    """Share of weak tissue squares within `radius` squares of a strong one, diagonals included.

    Weak is any tissue square below the strong cutoff. A tile with no strong squares
    scores 0; a tile with no weak squares is NaN here, and patchiness_errors decides
    what that means.
    """
    s = strong(dab, tissue, cutoff)
    near = np.zeros_like(s)
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            near |= shifted(s, dr, dc, radius)
    weak = tissue & ~s
    n_weak = weak.sum(axis=(1, 2))
    share = (weak & near).sum(axis=(1, 2)) / np.maximum(n_weak, 1)
    share = np.where(s.any(axis=(1, 2)), share, 0.0)
    return np.where(n_weak > 0, share, np.nan)


def tile_metrics(dab, tissue, cutoff=STRONG_DAB):
    """Every metric per tile, keyed by name. Checks are marked. `cutoff` is the strong cutoff (threshold control)."""
    dab = dab.astype(np.float64)
    count, size = islands(dab, tissue, cutoff)
    metrics = {
        "strong share": strong_share(dab, tissue, cutoff),
        "island count": count,
        "island size": size,
        "Moran's I": morans_i(dab, tissue),
        f"proximity r{PROXIMITY_RADIUS}": proximity(dab, tissue, cutoff=cutoff),
    }
    for radius in PROXIMITY_CHECK_RADII:
        metrics[f"check: proximity r{radius}"] = proximity(dab, tissue, radius, cutoff)
    return metrics


def patchiness_errors(case, prediction, real=None, cutoff=STRONG_DAB):
    """Mean absolute error per metric over the case's tiles.

    Moran's I skips tiles whose real map is flat. Proximity skips tiles whose real
    map has no weak squares; a predicted map with no weak squares scores 1, since
    no weak square is far from a strong one. A metric with no scorable tile in the
    case is NaN. Pass real=tile_metrics(case.dab, case.tissue, cutoff) to reuse it
    across predictions.
    """
    real = tile_metrics(case.dab, case.tissue, cutoff) if real is None else real
    predicted = tile_metrics(prediction, case.tissue, cutoff)
    return errors_between(predicted, real, is_flat(case.dab, case.tissue))


def errors_between(predicted, real, flat):
    """Mean absolute error per metric between two tile_metrics results, under patchiness_errors' rules.

    flat marks the tiles whose real map is flat; Moran's I is not scored there.
    """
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


# Within-case correlation, Tuhin's definitions 2026-11-10 for Suraj to confirm
# (docs/project-brief.md, "Open definitions"). A reported metric, never used to pick epochs.

CONSTANT_SD = 1e-6  # OD; a predicted map with SD below this is constant (rounding aside) and scores 0


def ranks(values):
    """Ranks from 1, ties sharing their mean rank, for Spearman's correlation."""
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_values)) + 1]
    ends = np.r_[starts[1:], len(values)]
    tied_rank = (starts + ends + 1) / 2  # mean of the ranks starts+1 .. ends
    out = np.empty(len(values))
    out[order] = np.repeat(tied_rank, ends - starts)
    return out


def pearson(predicted, real):
    """Pearson's r of two 1-d arrays. The caller rules out a flat real map; a constant prediction scores 0."""
    p = np.asarray(predicted, dtype=np.float64) - np.mean(predicted)
    r = np.asarray(real, dtype=np.float64) - np.mean(real)
    if np.sqrt(np.mean(p**2)) < CONSTANT_SD:
        return 0.0
    return float((p * r).sum() / np.sqrt((p**2).sum() * (r**2).sum()))


def within_case_correlation(case, prediction):
    """Correlation of predicted and real DAB inside one case, over tissue squares.

    Headline: Pearson's r over all the case's tissue squares pooled. Checks:
    Spearman's rho, pooled the same way, and Pearson's r per tile averaged over
    the case's tiles. Every case is scored for the pooled values (Tuhin's
    choice 2026-11-10: the 0.0075 flat cutoff was set on tiles, and would leave
    out half the val cases, a 2+ case among them); only a real map with no
    variation at all (SD below CONSTANT_SD) gives NaN. The per-tile check skips
    tiles whose real map is flat (SD below 0.0075), as Moran's I does. A constant
    prediction scores 0. Also returns how many tiles the per-tile check scored.
    """
    tissue = case.tissue
    real, pred = case.dab[tissue].astype(np.float64), prediction[tissue].astype(np.float64)
    out = {"within-case r": np.nan, "check: within-case Spearman": np.nan, "check: per-tile r": np.nan}
    if real.std() >= CONSTANT_SD:
        out["within-case r"] = pearson(pred, real)
        out["check: within-case Spearman"] = pearson(ranks(pred), ranks(real))
    scored = ~is_flat(case.dab, tissue)
    per_tile = [pearson(prediction[i][tissue[i]], case.dab[i][tissue[i]]) for i in np.flatnonzero(scored)]
    if per_tile:
        out["check: per-tile r"] = float(np.mean(per_tile))
    out["tiles scored per tile"] = int(scored.sum())
    return {k: v if k == "tiles scored per tile" else float(v) for k, v in out.items()}


def mean_correlation(per_case):
    """Mean over cases of each correlation, leaving out cases where it is NaN, and how many were left out."""
    names = [k for k in per_case[0] if k != "tiles scored per tile"]
    means = {k: float(np.nanmean([c[k] for c in per_case])) if any(np.isfinite(c[k]) for c in per_case)
             else float("nan") for k in names}
    means["cases left out"] = int(sum(np.isnan(c["within-case r"]) for c in per_case))
    return means
