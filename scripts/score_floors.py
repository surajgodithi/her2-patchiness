"""Fit the floors on train cases and print per-case MSE on train and val.

Run from the repo root, after build_labels:

    uv run python -m scripts.score_floors

Test cases are not scored here; they are held back until the models are ready.
MSE is averaged over each case's tissue squares, then over cases.
"""

import argparse
from pathlib import Path

import numpy as np

from her2patch.cases import load_cases
from her2patch.floors import case_mse, fit_floors, floor_predictions

SPLITS = ("train", "val")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--labels", type=Path, default=Path("data/her2match/labels"))
    parser.add_argument("--scores", type=Path, default=Path("data/her2match/HER2match_scores.csv"))
    args = parser.parse_args()

    cases = [c for c in load_cases(args.labels, args.scores) if c.split in SPLITS]
    fits = fit_floors([c for c in cases if c.split == "train"])

    print("train mean DAB per score:", {s: round(v, 4) for s, v in sorted(fits["score_means"].items())})
    pooled = fits["binned_pooled"][1]
    print("pooled hematoxylin curve, DAB in each of the 20 bins, low to high hematoxylin:")
    print(" ", np.round(pooled, 3).tolist())
    print(f"hematoxylin floor multiplier per bin (curve / its mean {fits['pooled_mean']:.4f}):")
    print(" ", np.round(pooled / fits["pooled_mean"], 2).tolist())
    print("check, curve fit per score:")
    for score, (_, means) in sorted(fits["binned_per_score"].items()):
        print(f"  {score:3} {np.round(means, 3).tolist()}")

    names = list(floor_predictions(fits, cases[0]))
    print("\nper-case MSE")
    print(f"{'slide':6} {'split':5} {'score':5} " + " ".join(f"{n:>30}" for n in names))
    for split in SPLITS:
        rows = []
        for case in (c for c in cases if c.split == split):
            predictions = floor_predictions(fits, case)
            rows.append([case_mse(case, predictions[n]) for n in names])
            print(f"wsi{case.slide:03d} {split:5} {case.score:5} " + " ".join(f"{v:30.5f}" for v in rows[-1]))
        print(f"{'mean over ' + split + ' cases':18} " + " ".join(f"{v:30.5f}" for v in np.mean(rows, axis=0)))


if __name__ == "__main__":
    main()
