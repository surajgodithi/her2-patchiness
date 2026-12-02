"""Make the report's figures from saved predictions and run logs.

Run from the repo root, after build_labels, with the run folders under runs/:

    uv run --with matplotlib python -m scripts.report_figures --out figures

matplotlib is pulled in only for this command (it is not a project dependency).
Only test_cases.png reads test, from the predictions_test.npz files made once after the
freeze (2026-12-01); it scores nothing new and changes no model. Figures:

- examples.png: three val tiles (wsi013 3+, wsi025 2+, wsi015 1+), each the tile at the
  90th percentile of real-map SD in its case (a fixed rule, not hand-picked): H&E, IHC,
  the real DAB map and the best-epoch predictions of arms A, C, D on A and D on C (seed 0).
- val_curves.png: val MSE and Moran's I error per epoch, one row per encoder: arm A's
  four seeds against arm D on A's three, and arm C's two against arm D on C's two, with
  the epochs 3 to 10 window shaded.
- moran_grid.png: Moran's I and island count error (mean of epochs 3 to 10) against the
  Moran weight a, local and global term, against arm A's mean ± SD.
- wsi013_share.png: each arm's patchiness error split into wsi013 and the five other val
  cases (best epoch, seed 0), next to the floors.
- test_cases.png: test MSE per case for each arm (bars: mean over seeds; dots: seeds)
  next to the hematoxylin floor, and each test case's mean predicted DAB against its
  mean H&E hematoxylin, with the range of the train cases' means shaded.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from her2patch.cases import load_cases
from her2patch.floors import fit_floors, floor_predictions
from her2patch.metrics import patchiness_errors, tissue_sd
from scripts.score_runs import align

# The dataviz skill's default categorical order, light mode: slots 1 to 5, fixed per arm
# (validated with its validate_palette.js on 2026-12-02: all checks pass on white).
COLOR = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600", "DC": "#ee7fac"}
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e4e3df"
FLOOR = "#b5b4ae"
RUNS = {
    "A": ["A-resnet50-448-sample-s0-20261109-210359", "A-resnet50-448-sample-s1-20261110-021638",
          "A-resnet50-448-sample-s2-20261110-034512", "A-resnet50-448-sample-s3-20261124-232750"],
    "B": ["B-resnet50-448-sample-s0-20261110-031656", "B-resnet50-448-sample-s1-20261110-010958",
          "B-resnet50-448-sample-s2-20261110-014621"],
    "C": ["C-uni2h-448-sample-s0-20261111-021817", "C-uni2h-448-sample-s1-20261111-181026"],
    "D": ["DA-resnet50-448-sample-a0p01-b0-mglob-clip-s0-20261125-025139",
          "DA-resnet50-448-sample-a0p01-b0-mglob-clip-s1-20261130-233548",
          "DA-resnet50-448-sample-a0p01-b0-mglob-clip-s2-20261201-002214"],
    "DC": ["DC-uni2h-448-sample-a0p01-b0-mglob-clip-s0-20261130-233231",
           "DC-uni2h-448-sample-a0p01-b0-mglob-clip-s1-20261201-011241"],
}
LABEL = {"A": "A: fine-tuned ResNet-50", "B": "B: frozen ResNet-50", "C": "C: frozen UNI2-h",
         "D": "D on A: + global Moran, a = 0.01", "DC": "D on C: + global Moran, a = 0.01"}
SHORT = {"A": "arm A", "B": "arm B", "C": "arm C", "D": "D on A", "DC": "D on C"}
ARMS = ("A", "B", "C", "D", "DC")
GRID_A = [0.003, 0.01, 0.03, 0.1]
PATCHINESS = ("strong share", "island count", "island size", "Moran's I", "proximity r2")


def run_dir(job):
    return next(Path("runs", job).iterdir())


def log(job):
    return [json.loads(line) for line in (run_dir(job) / "log.jsonl").open()]


def best_epoch(rows):
    """The epoch summarize_runs calls best: the last one logged with epochs_since_best 0, else the lowest val MSE."""
    marked = [r for r in rows if r.get("epochs_since_best") == 0]
    return marked[-1] if marked else min(rows, key=lambda r: r["val_mse"])


def window(rows, key):
    return float(np.mean([key(r) for r in rows if 3 <= r["epoch"] <= 10]))


def grid_job(a, form):
    tag = f"a{str(a).replace('.', 'p')}-b0-" + ("mglob-clip-" if form == "global" else "")
    return next(p.name for p in Path("runs").glob(f"DA-resnet50-448-sample-{tag}s0-*"))


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def dab_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("dab", ["#fbf6f0", "#c8915a", "#6b3a12", "#2e1606"])


def examples(cases, out, plt):
    from PIL import Image
    val = {c.slide: c for c in cases if c.split == "val"}
    shown = ("A", "C", "D", "DC")
    saved = {arm: np.load(run_dir(RUNS[arm][0]) / "val_predictions.npz") for arm in shown}
    rows = []
    for slide in (13, 25, 15):
        case = val[slide]
        sd = tissue_sd(case.dab, case.tissue)
        i = int(np.argsort(sd)[int(0.9 * (len(sd) - 1))])
        rows.append((case, i))
    cols = ["H&E", "IHC (HER2)", "real DAB"] + [SHORT[a] for a in shown]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(12.6, 5.6))
    for r, (case, i) in enumerate(rows):
        name = str(case.name[i]).split("/")[-1]
        crop = (64, 64, 960, 960)  # the central 896 px, as for the labels
        he = Image.open(Path("data/her2match/tiles/HE/val") / name).crop(crop)
        ihc = Image.open(Path("data/her2match/tiles/IHC/val") / name).crop(crop)
        glass = ~case.tissue[i]
        maps = [case.dab[i]] + [np.clip(align(case, saved[a])[i], 0, None) for a in shown]
        vmax = max(0.3, float(case.dab[i][case.tissue[i]].max()))
        for c, ax in enumerate(axes[r]):
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if c == 0:
                ax.imshow(he)
                ax.set_ylabel(f"wsi{case.slide:03d} ({case.score})", color=INK, fontsize=9)
            elif c == 1:
                ax.imshow(ihc)
            else:
                m = np.ma.masked_where(glass, maps[c - 2])
                cmap = dab_cmap()
                cmap.set_bad("#d9d9d9")
                im = ax.imshow(m, cmap=cmap, vmin=0, vmax=vmax)
            if r == 0:
                ax.set_title(cols[c], color=INK, fontsize=9)
        cb = fig.colorbar(im, ax=axes[r].tolist(), fraction=0.012, pad=0.01)
        cb.ax.tick_params(labelsize=7, colors=MUTED, labelcolor=INK)
        cb.set_label("DAB (OD)", fontsize=7, color=INK)
    fig.suptitle("Val tiles at the 90th percentile of real-map SD in their case; grey = glass (not scored)",
                 fontsize=9, color=MUTED, y=0.995)
    fig.savefig(out / "examples.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def val_curves(out, plt):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True)
    metrics = [("val MSE", lambda r: r["val_mse"]), ("Moran's I error", lambda r: r["val_patchiness"]["Moran's I"])]
    for row, (encoder, pair) in enumerate((("ResNet-50", ("A", "D")), ("UNI2-h", ("C", "DC")))):
        for col, (title, key) in enumerate(metrics):
            ax = axes[row, col]
            ax.axvspan(2.5, 10.5, color=GRID, alpha=0.5, linewidth=0)
            for arm in pair:
                for k, job in enumerate(RUNS[arm]):
                    rows = log(job)
                    ax.plot([r["epoch"] for r in rows], [key(r) for r in rows], color=COLOR[arm], linewidth=1.4,
                            alpha=0.9, label=f"{SHORT[arm]} ({len(RUNS[arm])} seeds)" if k == 0 else None)
                    best = best_epoch(rows)
                    ax.plot(best["epoch"], key(best), "o", color=COLOR[arm], markersize=7,
                            markeredgecolor="white", markeredgewidth=1.2)
            style(ax)
            ax.set_title(f"{title}, {encoder}", color=INK, fontsize=10, loc="left")
            ax.set_xticks(range(1, 21, 2))
            ax.text(10.4, ax.get_ylim()[0], "epochs 3–10 ", ha="right", va="bottom", fontsize=7, color=MUTED)
        axes[row, 1].legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper right")
    for ax in axes[1]:
        ax.set_xlabel("epoch", color=INK, fontsize=9)
    fig.tight_layout()
    fig.text(0.99, 0.0, "dot: each run's best epoch (lowest val MSE)", ha="right", va="top", fontsize=7, color=MUTED)
    fig.savefig(out / "val_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def moran_grid(out, plt):
    base = {m: [window(log(j), lambda r, m=m: r["val_patchiness"][m]) for j in RUNS["A"]]
            for m in ("Moran's I", "island count")}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, metric in zip(axes, ("Moran's I", "island count")):
        mean, sd = np.mean(base[metric]), np.std(base[metric], ddof=1)
        ax.axhspan(mean - sd, mean + sd, color=COLOR["A"], alpha=0.15, linewidth=0)
        ax.axhline(mean, color=COLOR["A"], linewidth=1.2)
        ax.text(GRID_A[0] * 0.9, mean + sd, "arm A, mean ± SD (4 seeds)", fontsize=7, color=MUTED, va="bottom")
        for form, marker, ls, label in (("local", "o", "--", "local Moran term (stage 1)"),
                                        ("global", "s", "-", "global Moran term, clipped input")):
            ys = [window(log(grid_job(a, form)), lambda r: r["val_patchiness"][metric]) for a in GRID_A]
            ax.plot(GRID_A, ys, ls, marker=marker, color=COLOR["D"] if form == "global" else MUTED,
                    markersize=6, linewidth=1.8, label=label)
        ax.set_xscale("log")
        ax.set_xticks(GRID_A, [str(a) for a in GRID_A])
        style(ax)
        ax.set_title(f"{metric} error (val, mean of epochs 3–10)", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("Moran weight a (b = 0, seed 0)", color=INK, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "moran_grid.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def wsi013_share(cases, out, plt):
    val = [c for c in cases if c.split == "val"]
    fits = fit_floors([c for c in cases if c.split == "train"])
    entries = {"case-mean floor": lambda c: floor_predictions(fits, c)["true case mean"],
               "hematoxylin floor": lambda c: floor_predictions(fits, c)["hematoxylin x score"]}
    for arm in ARMS:
        saved = np.load(run_dir(RUNS[arm][0]) / "val_predictions.npz")
        entries[SHORT[arm]] = lambda c, s=saved: np.clip(align(c, s), 0, None)
    metrics = ("strong share", "island count", "proximity r2")
    fig, axes = plt.subplots(1, len(metrics), figsize=(11, 3.2))
    for ax, metric in zip(axes, metrics):
        labels, top, rest = [], [], []
        for label, pred in entries.items():
            errs = {c.slide: patchiness_errors(c, pred(c))[metric] for c in val}
            labels.append(label)
            top.append(errs[13] / len(val))
            rest.append(sum(v for s, v in errs.items() if s != 13) / len(val))
        y = np.arange(len(labels))[::-1]
        ax.barh(y, top, color=INK, height=0.6, label="from wsi013 (3+)")
        ax.barh(y, rest, left=np.array(top) + 0.002 * max(top), color="#b5b4ae", height=0.6,
                label="from the 5 other val cases")
        ax.set_yticks(y, labels)
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_title(f"{metric} error (mean over cases)", color=INK, fontsize=10, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, labelcolor=INK, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(out / "wsi013_share.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def tissue_mean(case, maps):
    """Mean over all the case's tissue squares, pooled over tiles."""
    return float(maps[case.tissue].astype(np.float64).mean())


def test_cases(cases, out, plt):
    """Test MSE per case, and predicted DAB against H&E hematoxylin per case (after the freeze)."""
    from her2patch.floors import case_mse
    order = {"0": 0, "1+": 1, "2+": 2, "3+": 3}
    test = sorted((c for c in cases if c.split == "test"), key=lambda c: (order[c.score], c.slide))
    train_hema = [tissue_mean(c, c.hema) for c in cases if c.split == "train"]
    fits = fit_floors([c for c in cases if c.split == "train"])
    preds = {arm: [np.load(run_dir(job) / "predictions_test.npz") for job in RUNS[arm]] for arm in ARMS}
    mse = {arm: [[case_mse(c, np.clip(align(c, s), 0, None)) for s in preds[arm]] for c in test] for arm in ARMS}
    dab = {arm: [np.mean([tissue_mean(c, np.clip(align(c, s), 0, None)) for s in preds[arm]]) for c in test]
           for arm in ARMS}
    floor = [case_mse(c, floor_predictions(fits, c)["hematoxylin x score"]) for c in test]

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1.5, 1]})
    x = np.arange(len(test))
    width = 0.8 / (len(ARMS) + 1)
    for k, arm in enumerate(ARMS):
        pos = x - 0.4 + width * (k + 0.5)
        left.bar(pos, [np.mean(v) for v in mse[arm]], width=width - 0.015, color=COLOR[arm],
                 label=f"{LABEL[arm]} ({len(RUNS[arm])} seeds)")
        for p, v in zip(pos, mse[arm]):
            left.plot([p] * len(v), v, "o", color=INK, markersize=2.5, alpha=0.7)
    left.bar(x - 0.4 + width * (len(ARMS) + 0.5), floor, width=width - 0.015, color=FLOOR,
             label="floor: hematoxylin × score")
    left.set_xticks(x, [f"wsi{c.slide:03d}\nHER2 {c.score}" for c in test])
    style(left)
    left.set_title("test MSE per case (bars: mean over seeds; dots: seeds)", color=INK, fontsize=10, loc="left")
    left.legend(frameon=False, fontsize=7.5, labelcolor=INK, loc="upper right")

    right.axvspan(min(train_hema), max(train_hema), color=GRID, alpha=0.6, linewidth=0)
    right.text(min(train_hema), 0.69, " range of the 6\n train cases", fontsize=7, color=MUTED, va="top")
    markers = {"A": "o", "B": "s", "C": "^", "D": "D", "DC": "v"}
    hema = [tissue_mean(c, c.hema) for c in test]
    for arm in ARMS:
        right.plot(hema, dab[arm], markers[arm], color=COLOR[arm], markersize=8, markeredgecolor="white",
                   markeredgewidth=1, linestyle="none", label=SHORT[arm])
    right.plot(hema, [tissue_mean(c, c.dab) for c in test], "X", color=INK, markersize=8, linestyle="none",
               label="real DAB")
    for k, (h, c) in enumerate(sorted(zip(hema, test), key=lambda p: p[0])):
        right.text(h, -0.035 - 0.03 * (k % 2), f"wsi{c.slide:03d}", fontsize=7, color=MUTED, ha="center", va="top")
    right.set_ylim(-0.09, 0.72)
    style(right)
    right.set_title("mean predicted DAB per test case", color=INK, fontsize=10, loc="left")
    right.set_xlabel("case mean hematoxylin from H&E (OD)", color=INK, fontsize=9)
    right.legend(frameon=False, fontsize=7.5, labelcolor=INK, loc="upper left", bbox_to_anchor=(0.0, 0.85))
    fig.tight_layout()
    fig.savefig(out / "test_cases.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("figures"))
    parser.add_argument("--labels", type=Path, default=Path("data/her2match/labels"))
    parser.add_argument("--scores", type=Path, default=Path("data/her2match/HER2match_scores.csv"))
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    args.out.mkdir(parents=True, exist_ok=True)
    cases = load_cases(args.labels, args.scores)
    examples(cases, args.out, plt)
    val_curves(args.out, plt)
    moran_grid(args.out, plt)
    wsi013_share(cases, args.out, plt)
    test_cases(cases, args.out, plt)
    print(f"figures written to {args.out}/")


if __name__ == "__main__":
    main()
