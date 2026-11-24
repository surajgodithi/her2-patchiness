"""Measure each patchiness-loss term's value and gradient size on saved predictions, per case.

Run from the repo root, after build_labels, on one run's saved predictions:

    uv run python -m scripts.measure_loss_terms runs/A-resnet50-448-sample-s1/val_predictions.npz

For each case it prints the mean over tiles of the MSE, Moran and stats terms
(her2patch/losses.py), the mean over tiles of each term's gradient L2 norm with
respect to the predicted map, and the Moran and stats gradient sizes as ratios
to MSE's. It then prints the weights a and b that would match MSE's value, and
those that would match its gradient size, from the mean over cases. It only
reports; how a and b are set is an open definition (docs/project-brief.md).
Test is held back: --split takes train or val only.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from her2patch.cases import load_cases
from her2patch.losses import MIN_WINDOW, WINDOW, moran_term, mse_term, stats_term
from scripts.score_runs import align

TERMS = ("mse", "moran", "stats")


def term_sizes(prediction, dab, tissue, **options):
    """Each term's mean value over tiles and the mean over tiles of its gradient's L2 norm.

    The gradient is of the tile's own term with respect to that tile's predicted map.
    Returns {"mse": (value, gradient), "moran": (...), "stats": (...)}.
    """
    stats_options = {k: options[k] for k in ("window", "spread", "min_window") if k in options}
    moran_options = {k: options[k] for k in ("moran_variance",) if k in options}
    prediction = torch.as_tensor(prediction, dtype=torch.float64).detach().clone().requires_grad_()
    dab = torch.as_tensor(dab, dtype=torch.float64)
    tissue = torch.as_tensor(tissue, dtype=torch.bool)
    functions = {"mse": lambda: mse_term(prediction, dab, tissue),
                 "moran": lambda: moran_term(prediction, dab, tissue, **moran_options),
                 "stats": lambda: stats_term(prediction, dab, tissue, **stats_options)}
    sizes = {}
    for term, fn in functions.items():
        per_tile = fn()
        (g,) = torch.autograd.grad(per_tile.sum(), prediction, allow_unused=True)
        grad = 0.0 if g is None else g.flatten(1).norm(dim=1).mean().item()
        sizes[term] = (per_tile.mean().item(), grad)
    return sizes


def matching_weights(mean):
    """a and b that make the Moran and stats terms the size of MSE, by value and by gradient size."""
    def ratio(x, y):
        return x / y if y else float("nan")
    return {"values": (ratio(mean["mse"][0], mean["moran"][0]), ratio(mean["mse"][0], mean["stats"][0])),
            "gradients": (ratio(mean["mse"][1], mean["moran"][1]), ratio(mean["mse"][1], mean["stats"][1]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("predictions", type=Path, help="one saved predictions .npz (pred, slide, name)")
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--window", type=int, default=WINDOW)
    parser.add_argument("--spread", choices=["sd", "var"], default="sd")
    parser.add_argument("--moran-variance", choices=["own", "real"], default="own")
    parser.add_argument("--min-window", type=int, default=MIN_WINDOW)
    parser.add_argument("--labels", type=Path, default=Path("data/her2match/labels"))
    parser.add_argument("--scores", type=Path, default=Path("data/her2match/HER2match_scores.csv"))
    args = parser.parse_args()
    options = dict(window=args.window, spread=args.spread, moran_variance=args.moran_variance,
                   min_window=args.min_window)

    saved = np.load(args.predictions)
    cases = [c for c in load_cases(args.labels, args.scores) if c.split == args.split]
    rows = {f"wsi{c.slide:03d}": (c.score, term_sizes(align(c, saved), c.dab, c.tissue, **options)) for c in cases}

    header = (f"{'case':14} {'score':>5} " + " ".join(f"{t + ' value':>12}" for t in TERMS) + " "
              + " ".join(f"{t + ' grad':>12}" for t in TERMS) + f" {'moran/mse':>10} {'stats/mse':>10}")
    print(f"loss terms on {args.split} ({args.predictions}), options {options}")
    print(header)

    def line(label, score, sizes):
        ratios = [sizes[t][1] / sizes["mse"][1] if sizes["mse"][1] else float("nan") for t in ("moran", "stats")]
        return (f"{label:14} {score:>5} " + " ".join(f"{sizes[t][0]:12.5g}" for t in TERMS) + " "
                + " ".join(f"{sizes[t][1]:12.5g}" for t in TERMS) + " " + " ".join(f"{r:10.4g}" for r in ratios))

    for name, (score, sizes) in rows.items():
        print(line(name, score, sizes))
    mean = {t: tuple(float(np.mean([s[t][i] for _, s in rows.values()])) for i in (0, 1)) for t in TERMS}
    print(line("mean over cases", "", mean))

    weights = matching_weights(mean)
    print(f"\nweights that match loss values:    a = {weights['values'][0]:.4g}, b = {weights['values'][1]:.4g}")
    print(f"weights that match gradient sizes: a = {weights['gradients'][0]:.4g},  b = {weights['gradients'][1]:.4g}")
    print("measured on clipped predictions with respect to the predicted map, not through the network; "
          "nothing here sets a or b")


if __name__ == "__main__":
    main()
