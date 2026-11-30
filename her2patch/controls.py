"""The proposal's three controls, scored from saved predictions with no training.

Definitions are fixed in docs/project-brief.md ("Definitions", "Controls", decided 2026-11-30):

- Shuffled label: each predicted map is scored against the real map of another tile of the
  same case, drawn at random with a fixed seed, using the usual patchiness metrics.
- Threshold: the strong-cutoff metrics re-scored at cutoffs 0.15 and 0.25.
- Pathologist order: Spearman's rho over cases between each case's mean predicted DAB over
  its tissue squares and its HER2 score.
"""

import numpy as np

from her2patch.metrics import errors_between, is_flat, pearson, ranks, tile_metrics

THRESHOLD_CUTOFFS = (0.15, 0.25)
SHUFFLE_SEED = 0
SCORE_VALUE = {"0": 0, "1+": 1, "2+": 2, "3+": 3}


def other_tile(n, rng):
    """For each of n >= 2 tiles, the index of another tile, at random; no tile is paired with itself."""
    order = rng.permutation(n)
    partner = np.empty(n, dtype=int)
    partner[order] = np.roll(order, -1)
    return partner


def shuffled_errors(case, prediction, seed=SHUFFLE_SEED):
    """Patchiness error of each predicted map against the real map of another tile in the case.

    The predicted map keeps its own tile's tissue mask and the real map keeps its own; Moran's I
    skips pairs whose real map is flat, as in patchiness_errors. The pairing depends only on the
    seed and the slide, so every model is scored against the same pairs.
    """
    partner = other_tile(len(case.dab), np.random.default_rng([seed, case.slide]))
    predicted = tile_metrics(prediction, case.tissue)
    real_dab, real_tissue = case.dab[partner], case.tissue[partner]
    return errors_between(predicted, tile_metrics(real_dab, real_tissue), is_flat(real_dab, real_tissue))


def case_mean(case, prediction):
    """Mean predicted DAB over the case's tissue squares."""
    return float(prediction[case.tissue].mean())


def pathologist_order(case_means, scores):
    """Spearman's rho over cases between mean DAB and HER2 score ("0" to "3+"); 0 if the means are all equal."""
    return pearson(ranks(case_means), ranks([SCORE_VALUE[s] for s in scores]))
