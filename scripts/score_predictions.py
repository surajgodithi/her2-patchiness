"""Score saved predictions on one split, per case, next to the floors; test only behind --final.

Run from the repo root, after build_labels:

    uv run python -m scripts.score_predictions --split val runs/*/*/val_predictions.npz

Each file holds pred, slide and name (val_predictions.npz from training, or
predictions_<split>.npz from scripts.predict). The floors are fitted on train.
For every entry it prints MSE, the patchiness error of each headline metric and
within-case r per case, their mean over cases, and the share of each patchiness
error that comes from the case with the highest real mean DAB. Then one table
with every entry's mean over cases, and the mean ± SD over files that share a run
name up to the seed. Predictions are clipped at 0 again here, which changes
nothing for files already clipped. Test is held back: --split test needs --final.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from her2patch.cases import load_cases
from her2patch.floors import case_mse, fit_floors, floor_predictions
from her2patch.metrics import patchiness_errors, tile_metrics, within_case_correlation
from scripts.predict import check_split
from scripts.score_runs import align, arm_of

PATCHINESS = ("strong share", "island count", "island size", "Moran's I", "proximity r2")
COLUMNS = ("MSE",) + PATCHINESS + ("within-case r",)


def score_cases(cases, predict_case):
    """One dict per case: MSE, within-case r and every patchiness error; predict_case(case) gives (n, 14, 14)."""
    rows = []
    for case in cases:
        pred = np.clip(predict_case(case), 0, None)
        real = tile_metrics(case.dab, case.tissue)
        rows.append({"case": f"wsi{case.slide:03d}", "score": case.score, "MSE": case_mse(case, pred),
                     "within-case r": within_case_correlation(case, pred)["within-case r"],
                     **patchiness_errors(case, pred, real)})
    return rows


def mean_over_cases(rows):
    """The NaN-ignoring mean over cases of every numeric column."""
    names = [k for k, v in rows[0].items() if not isinstance(v, str)]
    return {k: float(np.nanmean([r[k] for r in rows])) for k in names}


def top_case(cases):
    """The case with the highest real mean DAB over its tissue squares."""
    return max(cases, key=lambda c: c.dab[c.tissue].mean())


def share_from(rows, case_label):
    """That case's share of the sum over cases, for each patchiness column (NaN cases count as 0)."""
    row = next(r for r in rows if r["case"] == case_label)
    return {m: row[m] / np.nansum([r[m] for r in rows]) for m in PATCHINESS}


def cells(values, names=COLUMNS):
    return " ".join(f"{values[n]:14.4f}" if n in values else f"{'':14}" for n in names)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("predictions", nargs="+", type=Path, help=".npz files holding pred, slide and name")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--final", action="store_true", help="allow --split test; only once every model is frozen")
    parser.add_argument("--labels", type=Path, default=Path("data/her2match/labels"))
    parser.add_argument("--scores", type=Path, default=Path("data/her2match/HER2match_scores.csv"))
    args = parser.parse_args()
    check_split(args.split, args.final)

    cases = load_cases(args.labels, args.scores)
    fits = fit_floors([c for c in cases if c.split == "train"])
    split_cases = [c for c in cases if c.split == args.split]
    top = top_case(split_cases)
    top_label = f"wsi{top.slide:03d}"

    entries = {}
    for name in floor_predictions(fits, split_cases[0]):
        if not name.startswith("check:"):
            entries[name] = score_cases(split_cases, lambda c, n=name: floor_predictions(fits, c)[n])
    files = {}
    for path in args.predictions:
        saved = np.load(path)
        files[path.parent.name] = score_cases(split_cases, lambda c, s=saved: align(c, s))
    entries.update(files)

    for label, rows in entries.items():
        print(f"\n{label}, per {args.split} case")
        print(f"{'case':16} " + " ".join(f"{c:>14}" for c in COLUMNS))
        for r in rows:
            print(f"{r['case'] + ' ' + r['score']:16} {cells(r)}")
        print(f"{'mean over cases':16} {cells(mean_over_cases(rows))}")
        print(f"{'share from ' + top_label:16} {cells(share_from(rows, top_label))}")

    print(f"\nmean over {args.split} cases (patchiness: NaN cases left out)")
    print(f"{'':50} " + " ".join(f"{c:>14}" for c in COLUMNS))
    for label, rows in entries.items():
        print(f"{label:50} {cells(mean_over_cases(rows))}")

    groups = defaultdict(list)
    for label, rows in files.items():
        groups[arm_of(label)].append(mean_over_cases(rows))
    print("\nmean ± SD over files with the same run name up to the seed")
    print(f"{'':30} " + " ".join(f"{c:>17}" for c in COLUMNS))
    for arm, means in groups.items():
        values = [(np.mean([m[c] for m in means]), np.std([m[c] for m in means], ddof=1) if len(means) > 1 else 0.0)
                  for c in COLUMNS]
        print(f"{f'{arm} ({len(means)})':30} " + " ".join(f"{f'{m:.4f} ± {sd:.4f}':>17}" for m, sd in values))
    if args.split == "test":
        print("\nTEST scored: do not use these numbers to change any model or setting")


if __name__ == "__main__":
    main()
