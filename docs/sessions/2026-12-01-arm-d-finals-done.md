# 2026-12-01: Arm D finals done

## Goal

Check that the arm D finals finished, score them on val, put the results in the report material, and push. Test is still held back.

## What changed (files and why)

- `docs/report-material.md`:
  - Section 4 gains the arm C finals table and reading. The arm A finals went in overnight (commit `8a9ad09`).
  - Section 3 gains the controls for both arm D finals.
  - "Pending" now lists only test and the figures.
- `plans/README.md`: the finals are marked done.
- This note.

## Commands run and results

- AWS (after Suraj re-ran `aws login`):
  - SageMaker job `DC-uni2h-448-sample-a0p01-b0-mglob-clip-s0-20261130-233231`: Completed, 33,421 billable s (9.3 h).
  - EC2 `i-091975e12500522f9`: ran all three runs with exit 0 and shut down at 11:47 UTC.
  - Nothing is running now on SageMaker or EC2.
- Synced both arm C finals from S3 to `runs/`.
  - Arm D on C, seed 0: best val MSE 0.0167 at epoch 4, stopped after epoch 10.
  - Arm D on C, seed 1: best val MSE 0.0166 at epoch 7, stopped after epoch 12.
- `scripts.summarize_runs`, arm D against its base arm. Mean of epochs 3–10:
  - **Arm A:** Moran's I 0.165 ± 0.003 (3 seeds) against 0.180 ± 0.003 (4 seeds). Val MSE 0.0364 against 0.0373. The other metrics are within arm A's seed SD.
  - **Arm C:** Moran's I 0.154 ± 0.004 against 0.176 ± 0.009 (2 seeds each). Val MSE 0.0291 against 0.0296. Island size 5.89 against 6.06. The others barely move.
  - **Best epoch, arm D on C:** val MSE 0.0166 ± 0.0001, the lowest of any arm. Within-case r 0.35, against 0.31 for arm C.
  - **Best epoch, arm D on A:** no clear difference from arm A.
- `scripts.score_controls --split val` on the five arm D finals (best epoch):
  - Shuffled label: each arm D model's error against its own tile is below its error against a shuffled tile, on every metric.
  - Threshold: arm D on C beats arm D on A at cutoffs 0.15, 0.2 and 0.25.
  - Pathologist rho: arm D on A 0.61 ± 0.24, arm D on C 0.38.
- Cost of the finals, estimated from run times at the brief's prices: SageMaker 9.3 h × $1.127 ≈ $10.46; EC2 about 12.2 h × $0.8048 ≈ $9.82; about $20 in all. Cost Explorer was not checked.
- Not run: anything on test, the figures with the finals, the unit tests (no code changed).

## Decisions made

None today. The finals ran as decided on 2026-11-30.

## Open questions

- Freeze and test date. Proposed (not decided): freeze now that the finals are done, score test Wed 12/2.
- Whether the report figures should include the arm D finals.
- Arm C's within-case r, from two seeds per side, is rough. Whether to say "highest" in the report or just give the numbers.

## Next steps

1. Suraj decides the freeze.
2. Then, for every kept run: `scripts.predict --final`, then `score_predictions` and `score_controls --split test --final`. Arm C and arm D on C need a GPU and the HF token, so they run on SageMaker or EC2.
3. Rerun `scripts.report_figures` with the finals, fill in test in `docs/report-material.md`, and write.
