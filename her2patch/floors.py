"""The three floors every model must beat, and per-case MSE to score them.

Each floor gives a 14 by 14 DAB prediction for every tile. Fits use train cases
only, with each case weighted equally (docs/project-brief.md, "Evaluation").
"""

import numpy as np

N_BINS = 20


def case_mean(case):
    """Mean DAB over the case's tissue squares."""
    return float(case.dab[case.tissue].mean())


def score_means(train_cases):
    """Mean DAB per HER2 score: the mean of case means over train cases with that score."""
    by_score = {}
    for case in train_cases:
        by_score.setdefault(case.score, []).append(case_mean(case))
    return {score: float(np.mean(means)) for score, means in by_score.items()}


def tissue_squares(cases):
    """Hematoxylin, DAB and a weight per tissue square, so that each case sums to 1."""
    hema = np.concatenate([c.hema[c.tissue] for c in cases]).astype(np.float64)
    dab = np.concatenate([c.dab[c.tissue] for c in cases]).astype(np.float64)
    weight = np.concatenate([np.full(int(c.tissue.sum()), 1.0 / c.tissue.sum()) for c in cases])
    return hema, dab, weight


def fit_binned(train_cases, n_bins=N_BINS):
    """Mean DAB in each of n_bins hematoxylin bins of equal case-weighted size.

    Returns (edges, means): n_bins - 1 inner edges and n_bins bin means.
    """
    hema, dab, weight = tissue_squares(train_cases)
    order = np.argsort(hema)
    cumulative = np.cumsum(weight[order]) / weight.sum()
    quantiles = np.arange(1, n_bins) / n_bins
    edges = hema[order][np.searchsorted(cumulative, quantiles)]
    bins = np.searchsorted(edges, hema, side="right")
    totals = np.bincount(bins, weight, n_bins)
    if (totals == 0).any():
        raise ValueError("a hematoxylin bin has no squares; use fewer bins")
    return edges, np.bincount(bins, weight * dab, n_bins) / totals


def predict_binned(fit, hema):
    edges, means = fit
    return means[np.searchsorted(edges, hema, side="right")].astype(np.float32)


def fit_floors(train_cases):
    """Everything the floors learn from train cases.

    The hematoxylin floor takes the shape of its curve from the binned fit
    pooled over all train cases, and its level from the HER2 score: the score's
    mean DAB times the pooled curve divided by the curve's case-weighted mean.
    Two checks: the binned fit made separately per score, and the pooled fit as
    it is (the proposal's "hematoxylin alone").
    """
    pooled = fit_binned(train_cases)
    hema, _, weight = tissue_squares(train_cases)
    by_score = {}
    for case in train_cases:
        by_score.setdefault(case.score, []).append(case)
    return {
        "score_means": score_means(train_cases),
        "binned_pooled": pooled,
        "pooled_mean": float(np.sum(weight * predict_binned(pooled, hema)) / weight.sum()),
        "binned_per_score": {s: fit_binned(cs) for s, cs in sorted(by_score.items())},
    }


def predict_scaled(fits, score, hema):
    """The score's mean DAB, scaled by the pooled hematoxylin curve relative to its mean."""
    shape = predict_binned(fits["binned_pooled"], hema) / fits["pooled_mean"]
    return (fits["score_means"][score] * shape).astype(np.float32)


def floor_predictions(fits, case):
    """Every floor's DAB maps for one case, keyed by floor name. Checks are marked."""
    return {
        "train mean per score": np.full_like(case.dab, fits["score_means"][case.score]),
        "true case mean": np.full_like(case.dab, case_mean(case)),
        "hematoxylin x score": predict_scaled(fits, case.score, case.hema),
        "check: hema per score": predict_binned(fits["binned_per_score"][case.score], case.hema),
        "check: hema pooled": predict_binned(fits["binned_pooled"], case.hema),
    }


def case_mse(case, prediction):
    """Squared error averaged over all the case's tissue squares."""
    return float(((prediction - case.dab)[case.tissue].astype(np.float64) ** 2).mean())
