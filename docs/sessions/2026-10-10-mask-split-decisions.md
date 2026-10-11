# 2026-10-10: decisions with Tuhin, first look at tiles, label code

## Goal

Go through the open questions blocking week 1 with Suraj and Tuhin, look at real tiles before fixing the tissue threshold, then build the week 1 labels.

## What changed (files and why)

- `docs/project-brief.md`: updated on Suraj's "go" with the decisions below (target, tissue mask, tumor, evaluation, splits, open decisions, data on disk, changes since the plan). The grid units are now called "squares". The seven loss and metric definitions moved from "Open definitions" into the fixed design.
- `her2patch/labels.py`, `scripts/build_labels.py`, `tests/test_labels.py`: new. DAB per square, tissue mask and the 40-square rule, as fixed in the brief.
- `pyproject.toml`, `uv.lock`, `.python-version`, `.gitignore`: uv environment with numpy and Pillow.
- This note. The first look at tiles used throwaway scripts outside the repo.

## Commands run and results

- Scores file against the split: every HER2 score appears in train, val and test (train 2, 1, 1, 2; val 2, 2, 1, 1; test 2, 1, 1, 1 for 0, 1+, 2+, 3+).
- Filenames: 21,172 tile positions, minimum spacing 1024 px, so tiles sit edge to edge with no overlap. Stitching still untested.
- Read-only look at 510 tiles (30 per slide, seed 0), system Python with numpy and Pillow, nothing installed:
  - H&E pixel optical density (mean of R, G, B, log10): glass peak below 0.02, lowest point 0.02 to 0.04, tissue median about 0.19.
  - Mean tissue squares per tile (of 196) by threshold: 0.03 gives 180.5, 0.05 gives 178.8, 0.10 gives 169.8, 0.15 gives 141.0. By eye, 0.10 and above removes pale stroma.
  - Tiles under 40 tissue squares: 1 of 510 at 0.03 or 0.05 (a fat tile), 7 at 0.10.
  - DAB with fixed Ruifrok and Johnston vectors follows the brown stain by eye. Mean DAB per tissue square: about 0.005 to 0.03 for every 0, 1+ and 2+ slide; 0.25 to 0.40 for three 3+ slides; 0.030 for the fourth 3+ slide (wsi005).
- HER2match paper (arXiv:2506.18484), read through a fetch summary, not line by line: H&E and IHC are the same section restained; mostly-tumor regions were selected by hand before tiling; no tumor masks are provided.
- `uv run python -m unittest`: 10 tests pass.
- `uv run python -m scripts.build_labels`: 21,172 tiles in 1 min 46 s; 21,151 kept, 21 dropped. Mean DAB on tissue squares per slide: 0.005 to 0.021 for 0, 1+ and 2+ slides; 0.27, 0.28 and 0.40 for three 3+ slides; 0.035 for wsi005. The 510 sampled tiles match the first look (DAB within 1e-7, no tissue square differs).
- Commits `28c14fa` (decisions) and `6bf7a42` (label code) pushed to `origin/main`, then this note's final update.
- Not run: registration check between H&E and IHC, any model, any metric, the floors, the data loader.

## Decisions made

Approved by Suraj, with Tuhin present:

- DAB stain vectors are fixed, the same for all cases: the Ruifrok and Johnston vectors. DAB is stored as plain optical density (log base 10).
- Pixel rule: a pixel is tissue if its optical density (mean of R, G, B, log10) is above a fixed 0.03.
- No tumor versus non-tumor step. The target stays the stain map over all tissue squares, and the report says so. A pretrained tumor detector is a backup plan only, if predictions do not look as expected.
- Use the official HER2match split (6 train, 6 val, 5 test cases).
- Weight by case, in the metrics and in training.
- The final model trains on train only; loss weights are set on val.
- The score floor is train-only mean DAB per HER2 score (one train case each for 1+ and 2+).
- Tissue mask comes from the H&E image. A square is tissue if at least half its pixels pass the pixel rule, otherwise glass. Tiles with fewer than 40 tissue squares are dropped.
- Definitions (now in the brief): L1 on the two spatial loss terms; window of 5 squares with 3 as a check; Moran neighborhood queen, row-standardized, tissue squares only; flat maps judged from the real map, Moran term dropped there, small epsilon kept; strong staining threshold fixed; islands use 8 neighbors and a minimum of 2 squares; proximity is the share of weak squares within 2 squares of a strong one.
- Code: package `her2patch` with `scripts/` and `tests/`; uv with numpy and Pillow only; tests use the built-in unittest.
- Tile edges: no design change now. First compare error on the outer ring of squares with the interior on the first baseline.

## Open questions

- Proximity details Claude wrote into the brief with (b) but Suraj did not confirm one by one: diagonals count, weak means any tissue square below the strong threshold, a tile with no strong squares scores 0.
- The numbers for "flat" and "strong", to be proposed from the label distribution.
- How "by case" is applied in training (equal sampling per case, or loss weights).
- Most 0, 1+ and 2+ maps are near zero and nearly flat, so the flat maps rule and the strong staining threshold now matter for most of the data. Test has one 3+ case.
- wsi005 is scored 3+ but is weakly stained on average over all its tiles (0.035). Not investigated.
- Label details Claude chose to match the first look, not confirmed one by one: negative DAB is clipped to 0, each square averages all its pixels, and the mask is computed at full resolution.
- Error bars without folds (seeds, or resampling test cases).
- Still open from the last note: 448 versus 224 px, GPU, experiment naming, hematoxylin floor details, patchiness error reporting, Kapil et al. Methods check, LoRA line, stale plan lines.

## Next steps

1. Tuhin runs `uv sync` and builds the labels; his counts should match the brief.
2. From the label distribution, propose the flat map cutoff, the epsilon and the strong staining cutoff.
3. Rest of week 1: the three floors and the data loader.
4. Check H&E to IHC registration on a few tiles, and look at why wsi005 is weakly stained.
