# 2026-11-16: Audit of the project and a plan to the final report

## Goal

Suraj: read the whole repo and the plan, say how to improve both with three weeks left and about $180 of AWS credit, and write it down as plans. Planning only; no code was changed.

**For Tuhin, in short:**
- Best-epoch val numbers flatter every arm. Averaged over epochs 3 to 10, arms A and B are level with the true case-mean floor on val MSE and only arm C is clearly under it.
- The plan is in `plans/README.md`, and `CLAUDE.md` now loads it in every session. Six code plans sit beside it.
- Nine decisions wait for Suraj. None is made.
- Report due Fri 12/4, poster Wed 12/9.

## What changed (files and why)

- `plans/README.md` (new): dates, audit findings, open decisions, proposed schedule, index of code plans.
- `plans/001` to `plans/006` (new): self-contained plans for a summary script, predicting and scoring any split, saving run settings, measuring loss terms, tests for the L1 control, and an EC2 run queue.
- `CLAUDE.md`: loads `plans/README.md` each session.
- This note. No code, tests or brief changed. Nothing is committed.

## Commands run and results

- `python -m unittest`: 129 tests pass.
- Scratch analysis of the 14 kept runs' `log.jsonl` and `val_predictions.npz` (scripts not committed). Val only; test untouched.
- Val MSE, best epoch against the mean of epochs 3 to 10: arm A 0.0199 and 0.0358; arm B 0.0281 and 0.0342; arm C 0.0183 and 0.0296. True case-mean floor 0.0342.
- Arm A's seed SD as a share of each patchiness metric: 7 to 27% at the best epoch, 0 to 7% over epochs 3 to 10.
- wsi013 gives 73 to 91% of arm A seed 1's error on strong share, island count, island size and proximity, and 15% on Moran's I.
- Loss terms on arm A seed 1 val predictions: values MSE 0.0184, Moran 0.213, stats 0.062; gradient sizes 0.0099, 1.33, 0.092. Value-matched a 0.086, b 0.30; gradient-matched a 0.0074, b 0.107. Arm C seed 1 is close to this.
- The stats term with `--window 1 --min-window 1` equals per-square L1 exactly (difference 0.0).
- Tile edges, wsi013: outer ring MSE over interior MSE is 1.07 to 1.20 for arms A and B, 1.42 and 1.01 for arm C seeds 0 and 1.
- Arm A seed 1 and arm B seed 0 `best.pt`, run on this Mac for wsi015's 180 val tiles: mean absolute difference from the saved predictions 5.6e-5 and 1.9e-4, largest 6.5e-3 and 6.8e-3.
- AWS quota and price checks failed: the login had expired. Not run: any training, any AWS job, anything on test.

## Decisions made

Approved by Suraj, 2026-11-16: write the plans; `CLAUDE.md` loads the plan every session; this session is planning only.

Told by Suraj, not checked: EC2 GPU use is now approved; SageMaker runs one job at a time; about $180 of credit is left.

## Open questions

All for Suraj; Claude's suggestions are in `plans/README.md`.

- Arm D's base; how a and b are chosen; whether epochs 3 to 10 is reported beside the best epoch.
- Whether the L1 control joins the ablations; arm C seed 2; tile edges; arm C at 224 px; whether to use EC2.
- Definitions for the shuffled-label, strong-cutoff and pathologist-order controls.
- The brief still says the EC2 quota is 0; it was not edited.

## Next steps

1. Suraj commits and pushes `plans/`, `CLAUDE.md` and this note so Tuhin's sessions see them.
2. Suraj decides items 1 to 4 in `plans/README.md`.
3. Plans 001, 002, 003 and 005, then 004; then a short arm D check and the arm A grid.
4. `aws login --profile her2`, then check the EC2 quota and price before deciding on plan 006.
