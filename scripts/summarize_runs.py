"""Print every run's val numbers at its best epoch and as the mean of epochs 3 to 10, per run and per arm.

Run from the repo root, with each run folder holding its log.jsonl (from runs/<name>/
or fetched from S3 to runs/<job>/<name>/):

    uv run python -m scripts.summarize_runs runs/*/*

Reads only the logs, so every number is a val number logged during training. The
floors are fitted on train and scored on val, as in score_floors. Test is not used.
The best epoch is the last one the log marks with epochs_since_best 0 (so arm D's
warm-up epochs are never picked), or the lowest val MSE in logs without that key.
The mean of epochs 3 to 10 is a check on how noisy the best epoch is, not a
selection rule. Runs are grouped by name up to the seed, as in score_runs.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from her2patch.cases import load_cases
from her2patch.floors import case_mse, fit_floors, floor_predictions
from her2patch.metrics import patchiness_errors, tile_metrics, within_case_correlation
from scripts.score_runs import arm_of

COLUMNS = ("val MSE", "strong share", "island count", "island size", "Moran's I", "proximity r2", "within-case r")
FLOORS = ("train mean per score", "true case mean", "hematoxylin x score")
READOUTS = ("at best", "window")


def read_log(path):
    """One dict per line of a log.jsonl."""
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def best_row(rows):
    """The best epoch's row: the last marked epochs_since_best 0, else the lowest val MSE."""
    if all("epochs_since_best" in r for r in rows):
        return [r for r in rows if r["epochs_since_best"] == 0][-1]
    return min(rows, key=lambda r: r["val_mse"])


def numbers(row):
    """The reported numbers in one log row, flat and in a fixed order; a missing correlation is NaN."""
    out = {"val MSE": row["val_mse"]}
    out.update({f"MSE {case}": v for case, v in row["val_mse_per_case"].items()})
    out.update(row["val_patchiness"])
    out["within-case r"] = row.get("val_correlation", {}).get("within-case r", float("nan"))
    return out


def window_mean(rows, first=3, last=10):
    """Each number's mean over the epochs from first to last inclusive; NaN if no such row has it."""
    window = [numbers(r) for r in rows if first <= r["epoch"] <= last]
    names = list(dict.fromkeys(n for r in window for n in r))
    out = {}
    for n in names:
        values = np.array([r.get(n, np.nan) for r in window], dtype=float)
        out[n] = float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")
    return out


def summarize(rows, first=3, last=10):
    """Epoch count, best epoch, and both readouts of one run's log."""
    best = best_row(rows)
    return {"epochs": len(rows), "best epoch": best["epoch"], "at best": numbers(best),
            "window": window_mean(rows, first, last)}


def arm_table(summaries):
    """For each readout and number: (mean, sample SD) over the runs; SD is 0.0 for one run."""
    table = {}
    for readout in READOUTS:
        names = list(dict.fromkeys(n for s in summaries for n in s[readout]))
        table[readout] = {}
        for n in names:
            values = np.array([s[readout].get(n, np.nan) for s in summaries], dtype=float)
            sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            table[readout][n] = (float(np.mean(values)), sd)
    return table


def job_label(run):
    """The job folder's name for runs/<job>/<name>/, else the run folder's own name."""
    run = Path(run)
    return run.parent.name if run.parent.name.startswith(run.name) else run.name


def floor_numbers(labels, scores):
    """Val numbers for each floor, fitted on train: MSE, patchiness error and within-case r, mean over cases."""
    cases = load_cases(labels, scores)
    fits = fit_floors([c for c in cases if c.split == "train"])
    val = [c for c in cases if c.split == "val"]
    per_case = {n: [] for n in FLOORS}
    for case in val:
        real = tile_metrics(case.dab, case.tissue)
        predictions = floor_predictions(fits, case)
        for n in FLOORS:
            row = {"val MSE": case_mse(case, predictions[n])}
            row.update(patchiness_errors(case, predictions[n], real))
            row["within-case r"] = within_case_correlation(case, predictions[n])["within-case r"]
            per_case[n].append(row)
    return {n: {c: float(np.nanmean([r[c] for r in rows])) for c in COLUMNS} for n, rows in per_case.items()}


def header(first_label):
    return f"{first_label:48} " + " ".join(f"{c:>14}" for c in COLUMNS)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+", type=Path, help="run folders holding log.jsonl")
    parser.add_argument("--first", type=int, default=3, help="first epoch of the window (default 3)")
    parser.add_argument("--last", type=int, default=10, help="last epoch of the window (default 10)")
    parser.add_argument("--min-epochs", type=int, default=10, help="runs with fewer epochs are skipped")
    parser.add_argument("--labels", type=Path, default=Path("data/her2match/labels"))
    parser.add_argument("--scores", type=Path, default=Path("data/her2match/HER2match_scores.csv"))
    parser.add_argument("--no-floors", action="store_true", help="skip the floor rows")
    args = parser.parse_args()

    runs = {}
    for run in args.runs:
        rows = read_log(run / "log.jsonl")
        if len(rows) < args.min_epochs:
            print(f"skipped {job_label(run)}: {len(rows)} epochs, fewer than {args.min_epochs}")
            continue
        runs[run] = summarize(rows, args.first, args.last)

    titles = {"at best": "at the best epoch", "window": f"mean of epochs {args.first} to {args.last}"}
    for readout in READOUTS:
        print(f"\nper run, {titles[readout]} (val MSE, patchiness error, within-case r)")
        print(header("run") + f" {'epochs':>7} {'best':>5}")
        for run, s in runs.items():
            print(f"{job_label(run):48} " + " ".join(f"{s[readout][c]:14.4f}" for c in COLUMNS)
                  + f" {s['epochs']:7d} {s['best epoch']:5d}")

    groups = defaultdict(list)
    for run, s in runs.items():
        groups[arm_of(run)].append(s)
    tables = {arm: arm_table(summaries) for arm, summaries in groups.items()}
    for readout in READOUTS:
        print(f"\nper arm, {titles[readout]}: mean ± SD over runs with the same name up to the seed")
        print(f"{'arm':30} " + " ".join(f"{c:>17}" for c in COLUMNS))
        for arm, table in tables.items():
            cells = " ".join(f"{f'{m:.4f} ± {sd:.4f}':>17}" for m, sd in (table[readout][c] for c in COLUMNS))
            print(f"{f'{arm} ({len(groups[arm])} runs)':30} {cells}")

    if not args.no_floors:
        if not args.labels.exists():
            print(f"\nfloors skipped: no labels at {args.labels}")
        else:
            print("\nfloors on val, fitted on train (they do not depend on the epoch)")
            print(header("floor"))
            for n, row in floor_numbers(args.labels, args.scores).items():
                print(f"{n:48} " + " ".join(f"{row[c]:14.4f}" for c in COLUMNS))

    print(f"\nthe best epoch is the lowest point of a noisy val curve; the epochs {args.first} to {args.last} mean "
          "is a check, not a selection rule")


if __name__ == "__main__":
    main()
