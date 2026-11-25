"""The patchiness loss: MSE plus a local Moran's I term plus a local mean and spread term.

    L = MSE + a * |M(pred) - M(real)| + b * |S(pred) - S(real)|

from the proposal, with the definitions fixed in docs/project-brief.md
("Loss" and "Definitions"): L1 on both added terms, queen neighbours,
row-standardized over tissue squares only, a 5-square window for the local
mean and spread, the Moran term dropped where the real map is flat, and the
Moran epsilon added to the variance for real and predicted maps alike.

Choices the brief does not fix yet are arguments, so none is locked in
before Suraj decides (Tuhin's proposals 2026-11-10, defaults marked):

    moran_variance   "own" (default): each map's local Moran's I is divided by
                     its own tile variance, Anselin's form; the mean of the
                     local values over squares with neighbours is then the
                     global Moran's I of her2patch.metrics. "real": both maps
                     use the real map's variance, which keeps a near-constant
                     prediction from getting large gradients.
    spread           "sd" (default): local SD, sqrt(var + eps), in the same
                     units as the local mean. "var": local variance, as in the
                     proposal, about 100 times smaller than the mean.
    min_window       a square's window statistics count only if its window
                     holds at least this many tissue squares (default 3).
                     Windows are tissue-only and stop at the tile edge.

Options added 2026-11-24 by Suraj after the stage 1 check
(docs/sessions/2026-11-24-moran-loss-check.md), defaults unchanged:

    moran_form       "local" (default): L1 of local Moran's I per square, which
                     a map with no pattern scores well on. "global": L1 of each
                     tile's global Moran's I, the metric's value per tile.
    loss_input       "raw" (default): every term sees the raw output. "clipped":
                     the Moran and stats terms see the output clipped at 0, as
                     scoring does; MSE still sees the raw output, which keeps
                     the level anchored and gradients alive below 0.

Every function takes torch tensors of shape (n, 14, 14): DAB maps and a bool
tissue mask. Each term is a mean over each tile's scored squares, then a
weighted mean over the tiles in the batch, as in masked_mse; a tile with no
scored square (or a flat real map, for Moran) adds 0.
"""

import torch
import torch.nn.functional as F

from her2patch.metrics import FLAT_SD, MORAN_EPS, QUEEN

WINDOW = 5
MIN_WINDOW = 3


def shifted(maps, dr, dc, pad=1):
    """maps moved by (dr, dc) squares, filled with 0 from outside the tile, as in metrics.shifted."""
    grid = maps.shape[1]
    padded = F.pad(maps, (pad, pad, pad, pad))
    return padded[:, pad + dr : pad + dr + grid, pad + dc : pad + dc + grid]


def tile_mean_var(dab, t):
    """Mean and variance of DAB over each tile's tissue squares; t is the tissue mask as floats."""
    n = t.sum(dim=(1, 2)).clamp(min=1)
    mean = (dab * t).sum(dim=(1, 2)) / n
    var = (((dab - mean[:, None, None]) * t) ** 2).sum(dim=(1, 2)) / n
    return mean, var


def local_morans_i(dab, tissue, variance=None, eps=MORAN_EPS):
    """Local Moran's I per square and the mask of squares it is defined on.

    I_i = z_i * lag_i / (var + eps), with z the deviation from the tile's tissue
    mean, lag the mean z of the square's tissue queen neighbours, and var the
    tile's tissue variance (or `variance`, one value per tile, if given).
    Defined on tissue squares with at least one tissue neighbour; 0 elsewhere.
    """
    t = tissue.to(dab.dtype)
    mean, var = tile_mean_var(dab, t)
    var = var if variance is None else variance
    z = (dab - mean[:, None, None]) * t
    neighbour_sum = sum(shifted(z, dr, dc) for dr, dc in QUEEN)
    neighbour_count = sum(shifted(t, dr, dc) for dr, dc in QUEEN)
    defined = tissue & (neighbour_count > 0)
    lag = neighbour_sum / neighbour_count.clamp(min=1)
    local = z * lag / (var + eps)[:, None, None]
    return torch.where(defined, local, torch.zeros_like(local)), defined


def box_sum(maps, window):
    """Sum over the window centred on each square, counting only squares inside the tile."""
    kernel = torch.ones(1, 1, window, window, dtype=maps.dtype, device=maps.device)
    return F.conv2d(maps[:, None], kernel, padding=window // 2)[:, 0]


def local_stats(dab, tissue, window=WINDOW, spread="sd", min_window=MIN_WINDOW, eps=MORAN_EPS):
    """Local mean and spread over the tissue squares of each window, and the mask of scored squares.

    Scored squares are tissue squares whose window holds at least min_window
    tissue squares. spread is "sd" (sqrt(var + eps)) or "var".
    """
    if spread not in ("sd", "var"):
        raise ValueError(f"spread must be 'sd' or 'var', got {spread!r}")
    t = tissue.to(dab.dtype)
    count = box_sum(t, window)
    n = count.clamp(min=1)
    mean = box_sum(dab * t, window) / n
    var = (box_sum(dab**2 * t, window) / n - mean**2).clamp(min=0)
    scored = tissue & (count >= min_window)
    return mean, torch.sqrt(var + eps) if spread == "sd" else var, scored


def tile_average(values, mask):
    """Mean of values over each tile's masked squares; 0 for a tile with none."""
    m = mask.to(values.dtype)
    return (values * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp(min=1)


def moran_term(prediction, dab, tissue, moran_variance="own", moran_form="local"):
    """Per tile, 0 where the real map is flat: "local", mean |local I(pred) - local I(real)| over squares
    with neighbours; "global", |global I(pred) - global I(real)|, the global I being the mean of local I."""
    if moran_variance not in ("own", "real"):
        raise ValueError(f"moran_variance must be 'own' or 'real', got {moran_variance!r}")
    if moran_form not in ("local", "global"):
        raise ValueError(f"moran_form must be 'local' or 'global', got {moran_form!r}")
    _, real_var = tile_mean_var(dab, tissue.to(dab.dtype))
    real_i, defined = local_morans_i(dab, tissue)
    pred_i, _ = local_morans_i(prediction, tissue, real_var if moran_variance == "real" else None)
    flat = real_var.sqrt() < FLAT_SD
    if moran_form == "local":
        per_tile = tile_average((pred_i - real_i).abs(), defined)
    else:
        per_tile = (tile_average(pred_i, defined) - tile_average(real_i, defined)).abs()
    return torch.where(flat, torch.zeros_like(per_tile), per_tile)


def stats_term(prediction, dab, tissue, window=WINDOW, spread="sd", min_window=MIN_WINDOW):
    """Per tile: mean of |local mean diff| + |local spread diff| over scored squares."""
    real_mean, real_spread, scored = local_stats(dab, tissue, window, spread, min_window)
    pred_mean, pred_spread, _ = local_stats(prediction, tissue, window, spread, min_window)
    return tile_average((pred_mean - real_mean).abs() + (pred_spread - real_spread).abs(), scored)


def mse_term(prediction, dab, tissue):
    """Per tile: squared error over tissue squares, as in models.masked_mse."""
    return tile_average((prediction - dab) ** 2, tissue)


def patchiness_loss(prediction, dab, tissue, weight, a, b, window=WINDOW, spread="sd",
                    moran_variance="own", min_window=MIN_WINDOW, moran_form="local", loss_input="raw"):
    """The total loss and each unweighted term, each a weighted mean over tiles.

    Returns a dict with "total", "mse", "moran" and "stats". With a = b = 0 the
    total equals masked_mse and the extra terms are still computed, for logging.
    """
    if loss_input not in ("raw", "clipped"):
        raise ValueError(f"loss_input must be 'raw' or 'clipped', got {loss_input!r}")
    pattern = prediction.clamp(min=0) if loss_input == "clipped" else prediction
    terms = {
        "mse": mse_term(prediction, dab, tissue),
        "moran": moran_term(pattern, dab, tissue, moran_variance, moran_form),
        "stats": stats_term(pattern, dab, tissue, window, spread, min_window),
    }
    terms = {k: (weight * v).mean() for k, v in terms.items()}
    terms["total"] = terms["mse"]
    if a:  # a weight of 0 adds nothing, not even 0 * NaN
        terms["total"] = terms["total"] + a * terms["moran"]
    if b:
        terms["total"] = terms["total"] + b * terms["stats"]
    return terms
