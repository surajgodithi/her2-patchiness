"""Fit the floors on train cases and score them on train and val.

Run from the repo root, after build_labels:

    uv run python -m scripts.score_floors

Test cases are not scored here; they are held back until the models are ready.
MSE is averaged over each case's tissue squares, then over cases. Patchiness
error is the absolute difference per tile between the metric on the floor and
on the real map, averaged over tiles in a case, then over cases. Within-case
correlation is computed per case, then averaged over cases; every case is
scored, and its per-tile check skips flat tiles.
"""

import argparse
from pathlib import Path

import numpy as np

from her2patch.cases import load_cases
from her2patch.floors import case_mse, fit_floors, floor_predictions
from her2patch.metrics import is_flat, mean_correlation, patchiness_errors, tile_metrics, within_case_correlation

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

    for split in SPLITS:
        split_cases = [c for c in cases if c.split == split]
        real = {c.slide: tile_metrics(c.dab, c.tissue) for c in split_cases}
        errors = {n: [] for n in names}
        for case in split_cases:
            predictions = floor_predictions(fits, case)
            for n in names:
                errors[n].append(patchiness_errors(case, predictions[n], real[case.slide]))
        metrics = list(real[split_cases[0].slide])
        print(f"\npatchiness error, mean over {split} cases (cases with no scorable tile are left out)")
        print(f"{'':30} " + " ".join(f"{m:>22}" for m in metrics))
        real_means = []
        for m in metrics:
            values = [real[c.slide][m] for c in split_cases]
            if m == "Moran's I":
                values = [v[~is_flat(c.dab, c.tissue)] for v, c in zip(values, split_cases)]
            real_means.append(np.nanmean([np.nanmean(v) if np.isfinite(v).any() else np.nan for v in values]))
        print(f"{'(real map, mean value)':30} " + " ".join(f"{v:22.4f}" for v in real_means))
        for n in names:
            print(f"{n:30} " + " ".join(f"{np.nanmean([e[m] for e in errors[n]]):22.4f}" for m in metrics))
        for n in names:
            skipped = {m: int(sum(np.isnan(e[m]) for e in errors[n])) for m in metrics}
            if any(skipped.values()):
                print(f"cases left out, {n}:", {m: k for m, k in skipped.items() if k})

    for split in SPLITS:
        split_cases = [c for c in cases if c.split == split]
        per_case = {n: [] for n in names}
        for case in split_cases:
            predictions = floor_predictions(fits, case)
            for n in names:
                per_case[n].append(within_case_correlation(case, predictions[n]))
        print(f"\nwithin-case correlation, mean over {split} cases (every case scored; per-tile check skips flat tiles)")
        columns = list(mean_correlation(per_case[names[0]]))
        print(f"{'':30} " + " ".join(f"{m:>28}" for m in columns))
        for n in names:
            means = mean_correlation(per_case[n])
            print(f"{n:30} " + " ".join(f"{means[m]:28.4f}" for m in columns))
        tiles = [c["tiles scored per tile"] for c in per_case[names[0]]]
        print(f"tiles scored by the per-tile check: {sum(tiles)} of {sum(len(c.name) for c in split_cases)}")


if __name__ == "__main__":
    main()
