"""Score the proposal's three controls on one split from saved predictions; test only behind --final.

Run from the repo root, after build_labels:

    uv run python -m scripts.score_controls --split val runs/*/*/val_predictions.npz

Definitions are in docs/project-brief.md ("Definitions", "Controls") and her2patch/controls.py.
For the floors and every file it prints:

1. Shuffled label: each patchiness error next to the error against the real map of another
   tile of the same case. A model that predicts tile-specific pattern scores well below it.
2. Threshold: strong share, island count, island size and proximity at strong cutoffs
   0.15, 0.2 and 0.25.
3. Pathologist order: Spearman's rho over cases between mean predicted DAB and HER2 score,
   with the real maps' own rho as the reference.

Every number is a mean over cases; the last block of each table is the mean ± SD over files
that share a run name up to the seed. Predictions are clipped at 0, as in scoring.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from her2patch.cases import load_cases
from her2patch.controls import THRESHOLD_CUTOFFS, case_mean, pathologist_order, shuffled_errors
from her2patch.floors import fit_floors, floor_predictions
from her2patch.metrics import STRONG_DAB, patchiness_errors
from scripts.predict import check_split
from scripts.score_predictions import PATCHINESS
from scripts.score_runs import align, arm_of

STRONG_METRICS = ("strong share", "island count", "island size", "proximity r2")


def mean_over(rows, names):
    return {n: float(np.nanmean([r[n] for r in rows])) for n in names}


def score_entry(cases, predict_case):
    """One dict of control numbers for one model or floor, each a mean over cases."""
    preds = [np.clip(predict_case(c), 0, None) for c in cases]
    out = {}
    own = [patchiness_errors(c, p) for c, p in zip(cases, preds)]
    shuffled = [shuffled_errors(c, p) for c, p in zip(cases, preds)]
    for name in PATCHINESS:
        out[f"{name}"] = mean_over(own, [name])[name]
        out[f"{name} shuffled"] = mean_over(shuffled, [name])[name]
    for cutoff in THRESHOLD_CUTOFFS:
        rows = [patchiness_errors(c, p, cutoff=cutoff) for c, p in zip(cases, preds)]
        for name in STRONG_METRICS:
            out[f"{name} @{cutoff}"] = mean_over(rows, [name])[name]
    out["order rho"] = pathologist_order([case_mean(c, p) for c, p in zip(cases, preds)], [c.score for c in cases])
    return out


def table(title, entries, groups, columns, width=14):
    print(f"\n{title}")
    print(f"{'':50} " + " ".join(f"{c:>{width}}" for c in columns))
    for label, values in entries.items():
        print(f"{label:50} " + " ".join(f"{values[c]:{width}.4f}" for c in columns))
    if groups:
        print(f"{'mean ± SD over seeds':50}")
        for arm, rows in groups.items():
            cells = []
            for c in columns:
                v = [r[c] for r in rows]
                sd = np.std(v, ddof=1) if len(v) > 1 else 0.0
                cells.append(f"{f'{np.mean(v):.3f}±{sd:.3f}':>{width}}")
            print(f"{f'{arm} ({len(rows)})':50} " + " ".join(cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("predictions", nargs="*", type=Path, help=".npz files holding pred, slide and name")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--final", action="store_true", help="allow --split test; only once every model is frozen")
    parser.add_argument("--labels", type=Path, default=Path("data/her2match/labels"))
    parser.add_argument("--scores", type=Path, default=Path("data/her2match/HER2match_scores.csv"))
    args = parser.parse_args()
    check_split(args.split, args.final)

    cases = load_cases(args.labels, args.scores)
    fits = fit_floors([c for c in cases if c.split == "train"])
    split_cases = [c for c in cases if c.split == args.split]

    entries = {}
    for name in floor_predictions(fits, split_cases[0]):
        if not name.startswith("check:"):
            entries[name] = score_entry(split_cases, lambda c, n=name: floor_predictions(fits, c)[n])
    groups = defaultdict(list)
    for path in args.predictions:
        saved = np.load(path)
        label = path.parent.name
        entries[label] = score_entry(split_cases, lambda c, s=saved: align(c, s))
        groups[arm_of(label)].append(entries[label])

    shuffled_columns = [c for name in PATCHINESS for c in (name, f"{name} shuffled")]
    table(f"1. Shuffled label: patchiness error, own tile and another tile of the same case ({args.split})",
          entries, groups, shuffled_columns)
    for cutoff in (THRESHOLD_CUTOFFS[0], STRONG_DAB, THRESHOLD_CUTOFFS[1]):
        columns = list(STRONG_METRICS) if cutoff == STRONG_DAB else [f"{n} @{cutoff}" for n in STRONG_METRICS]
        table(f"2. Threshold: strong cutoff {cutoff} ({args.split})", entries, groups, columns)
    real_rho = pathologist_order([float(c.dab[c.tissue].mean()) for c in split_cases], [c.score for c in split_cases])
    table(f"3. Pathologist order: Spearman's rho of case mean DAB against HER2 score, over "
          f"{len(split_cases)} {args.split} cases (real maps: {real_rho:.3f})", entries, groups, ["order rho"])
    if args.split == "test":
        print("\nTEST scored: do not use these numbers to change any model or setting")


if __name__ == "__main__":
    main()
