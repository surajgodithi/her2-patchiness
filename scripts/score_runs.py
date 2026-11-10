"""Score finished runs' saved val predictions on within-case correlation, next to the hematoxylin floor.

Run from the repo root, after build_labels, with each run's folder holding its
val_predictions.npz (from runs/<name>/ or fetched from S3):

    uv run python -m scripts.score_runs runs/A-resnet50-448-sample-s0* runs/B-*

Prints one line per run (mean over val cases, every case scored, as in
her2patch.metrics.within_case_correlation), the per-case Pearson's r, and the
mean and SD over runs that share a name up to the seed. Test is not used.
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from her2patch.cases import load_cases
from her2patch.floors import fit_floors, floor_predictions
from her2patch.metrics import mean_correlation, within_case_correlation

FLOOR = "hematoxylin x score"


def align(case, saved):
    """The saved predictions for this case's tiles, in the case's order."""
    index = {(int(s), str(n)): i for i, (s, n) in enumerate(zip(saved["slide"], saved["name"]))}
    return saved["pred"][[index[(case.slide, Path(str(n)).name)] for n in case.name]]


def arm_of(run_dir):
    """The run name without its seed and job time, e.g. A-resnet50-448-sample."""
    return re.sub(r"-s\d+(-\d{8}-\d{6})?$", "", Path(run_dir).name)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+", type=Path, help="run folders holding val_predictions.npz")
    parser.add_argument("--labels", type=Path, default=Path("data/her2match/labels"))
    parser.add_argument("--scores", type=Path, default=Path("data/her2match/HER2match_scores.csv"))
    args = parser.parse_args()

    cases = load_cases(args.labels, args.scores)
    fits = fit_floors([c for c in cases if c.split == "train"])
    val = [c for c in cases if c.split == "val"]

    rows = {FLOOR: [within_case_correlation(c, floor_predictions(fits, c)[FLOOR]) for c in val]}
    for run in args.runs:
        saved = np.load(run / "val_predictions.npz")
        rows[run.name] = [within_case_correlation(c, align(c, saved)) for c in val]

    columns = list(mean_correlation(rows[FLOOR]))
    print("within-case correlation, mean over val cases (every case scored; per-tile check skips flat tiles)")
    print(f"{'':50} " + " ".join(f"{m:>28}" for m in columns))
    for name, per_case in rows.items():
        means = mean_correlation(per_case)
        print(f"{name:50} " + " ".join(f"{means[m]:28.4f}" for m in columns))

    print("\nwithin-case r per case (nan: real map has no variation at all)")
    print(f"{'':50} " + " ".join(f"{f'wsi{c.slide:03d} {c.score}':>12}" for c in val))
    for name, per_case in rows.items():
        print(f"{name:50} " + " ".join(f"{r['within-case r']:12.4f}" for r in per_case))

    groups = defaultdict(list)
    for run in args.runs:
        groups[arm_of(run)].append(mean_correlation(rows[run.name]))
    print("\nmean ± SD over runs with the same name up to the seed")
    for arm, means in groups.items():
        cells = [f"{m} {np.mean([x[m] for x in means]):.4f} ± {np.std([x[m] for x in means], ddof=1) if len(means) > 1 else 0:.4f}"
                 for m in columns if m != "cases left out"]
        print(f"{arm} ({len(means)} runs): " + "; ".join(cells))


if __name__ == "__main__":
    main()
