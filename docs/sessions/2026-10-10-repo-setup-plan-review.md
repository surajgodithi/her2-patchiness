# 2026-10-10: repo setup, plan review, data download

## Goal

Set up the repo and agent skill config, review the updated proposal and 8-week plan, download HER2match.

## What changed (files and why)

- `docs/`: both PDFs moved here; Suraj then replaced each with an updated version.
- `docs/project-brief.md`: new. Fixed design, open decisions, working rules, and "Data on disk" (record, checksums, commands) so both partners hold the same files.
- `CLAUDE.md`: new. Imports the brief; Session notes rules; Agent skills block.
- `docs/agents/*.md`: new. Stock setup-skill templates.
- `.gitignore`: `.DS_Store` and `data/`.

## Commands run and results

- `git init`, commit `6fa68f0`, `gh repo create`: private repo `surajgodithi/her2-patchiness`, pushed. Tuhin invited (write).
- Downloaded `tiles.zip` and `HER2match_scores.csv` from Zenodo 15797050 into `data/her2match/`. Both MD5s match Zenodo. Unzipped to `data/her2match/tiles/`.
- Checked: 21,172 pairs matched by filename; 17 slides, none in two splits; x, y multiples of 1024; score counts 6, 4, 3, 4; official split 6, 6, 5 cases.
- Read Kapil et al. (PMC11130140) through a fetch summary, not line by line.
- No code written, no experiments run. Stitching across tiles not tested.
- Second commit, pushed at Suraj's request: updated plan PDF, brief, `CLAUDE.md`, `.gitignore`, this note. `data/` is ignored and not in git.

## Decisions made

Approved by Suraj:

- GitHub Issues, `CLAUDE.md`, docs under `docs/`, repo name `her2-patchiness`.
- Download tiles and scores only (no whole slides) into `data/her2match/`; unzip and keep the zip.
- In the new proposal: 14 by 14 grid output, target from the central 896 px, 224 px arm at 1.0 micron per pixel, folds stratified by HER2 score, proximity score adapted from Kapil et al.

## Open questions

All undecided; Suraj wants to go through them with Tuhin. Each "lean" is only Claude's suggestion.

Suraj's to decide: 448 vs 224 px; official split vs our own four folds; GPU and where we run; file and experiment naming.

Seven definitions from the plan:

1. Loss norm: L1, L2 or smooth L1. Lean: L1 or smooth L1.
2. Window size: 3, 5 or 7 cells. Lean: 5, with 3 as a check.
3. Moran neighborhood: rook or queen; row-standardized or binary. Lean: queen, row-standardized.
4. Flat maps: skip; epsilon; or judge flat from the real map, drop the Moran term there, keep epsilon. Lean: the third.
5. Strong staining threshold: fixed cutoff or per-slide percentile. Lean: fixed.
6. Island connectivity: 4 or 8 neighbors; minimum 1 or 2+ cells. Lean: 8 and 2.
7. Proximity score: (a) share of tissue cells strong or within r of strong; (b) share of weak cells within r of strong; (c) mean distance from weak to nearest strong. Lean: (a), r of 1 to 3 cells.

Missing from the plan's list: DAB stain vectors (fixed or per slide); tissue mask rule and minimum tissue cells per tile; what the hematoxylin floor fits and on which cases; patchiness error per tile or per case, one number or five; local Moran's I over the whole tile or a sliding window; how each fold's validation case is chosen.

Also to settle:

- Plan says Kapil et al. define proximity "for tumor cells and lymphocytes"; the fetched text says tumor cells only. Check the Methods.
- New proposal drops the LoRA stretch goal sentence; the brief still lists it.
- With three 2+ cases, one of four test folds has no 2+ case.
- Tiles per slide range from 180 to 4,191: weight by tile or by case?
- Stale plan lines: "pixel-level" goal; "about 1.1 microns per pixel" for 224 px.

## Next steps

1. Suraj and Tuhin go through the open questions.
2. Tuhin downloads the data using "Data on disk" in the brief.
3. Rest of week 1: DAB deconvolution and labels, blocked on the stain vector and tissue mask questions.
