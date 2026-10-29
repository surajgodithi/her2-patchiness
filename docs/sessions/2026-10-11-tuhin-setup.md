# 2026-10-11: Tuhin's setup, data download, labels rebuilt

## Goal

Get Tuhin caught up and set up on his machine: clone the repo, install `gh`, download HER2match, set up the environment, and rebuild the labels to check they match Suraj's.

## What changed (files and why)

- This note. No code or brief changes.
- Outside git, on Tuhin's machine only: `gh` 2.102.0 installed with Homebrew and logged in as `tuhinc5203` (Tuhin logged in himself); `.venv/` from `uv sync`; `data/her2match/` with the zip, tiles and labels (`data/` is ignored).

## Commands run and results

- `git status`: clean and up to date with `origin/main` at `f881f90`.
- `gh issue list --state all`: no issues in the repo. `gh label list`: GitHub defaults only; of the five triage labels in `CLAUDE.md`, only `wontfix` exists.
- Download with the commands in the brief: `HER2match_scores.csv` MD5 `4ac9e1419990e8c17e793ed382d54ed0`, `tiles.zip` MD5 `bd476ae775fe2986972090c570abdeb7` and 7,448,464,343 bytes. Both match the brief. Took about 1.5 hours (0.7 to 1.6 MB/s).
- Unzip: HE and IHC each have train 11,610, val 3,582, test 5,980 tiles (21,172). 14 GB with the zip kept.
- `uv sync`: numpy 2.4.6, Pillow 12.3.0.
- `uv run python -m unittest`: 10 tests pass.
- `uv run python -m scripts.build_labels`: 2 min 14 s; 21,172 tiles, 21,151 kept, 21 dropped, 17 files (15 MB). Mean DAB on tissue per slide matches the 2026-10-10 note: 0.005 to 0.021 for 0, 1+ and 2+ slides; wsi009 0.270, wsi010 0.284, wsi013 0.396; wsi005 0.035.
- Not run: anything beyond the above. No floors, loader, metrics or models.

## Decisions made

None. Suraj was not present, and no design decision came up.

## Open questions

Nothing new. All open items in the 2026-10-10 notes and the brief still stand, to go through with Suraj. Also:

- Create the four missing triage labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`)? It is Suraj's repo; not done.
- `CLAUDE.md` points to `GLOSSARY.md` and `docs/adr/`; neither exists yet.

## Next steps

1. With Suraj: propose the flat map cutoff, the Moran epsilon and the strong staining cutoff from the label distribution.
2. The three floors and the data loader.
3. Check H&E to IHC registration on a few tiles, and look at why wsi005 is weakly stained.
