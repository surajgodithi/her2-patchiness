# 2026-12-01: Arm D finals done, models frozen, test predicted

## Goal

Check that the arm D finals finished, score them on val, put the results in the report material, and push. Then freeze every model and predict test. Test is predicted, not yet scored.

## What changed (files and why)

- `docs/report-material.md`:
  - Section 4 gains the arm C finals table and reading. The arm A finals went in overnight (commit `8a9ad09`).
  - Section 3 gains the controls for both arm D finals.
  - "Pending" now lists only test and the figures.
- `plans/README.md`: the finals are marked done.
- `docs/project-brief.md`, `plans/README.md`: the freeze (commit `55f7890`).
- `scripts/ec2_launch.py`, `scripts/ec2_user_data.sh`, `tests/test_ec2.py`: a new `--predict <job>/<name> <scripts.predict arguments>` option. Arm C needs a GPU and the HF token, and neither UNI2-h's weights nor the token are on the Mac. With the option, after any training queue the instance fetches each run's `best.pt` from S3, runs `scripts.predict`, and copies `predictions_<split>.npz` and `predict.log` back into that run's S3 folder. 3 new tests (commit `55f7890`).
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
- `uv run python -m unittest`: OK after the launcher change.
- Test prediction:
  - EC2 `i-0a2e6d08d518aa8b7`, commit `55f7890`, launched 17:26 UTC (the first try found no g6.xlarge capacity in any zone).
  - Every one of the 31 predictions exited 0, and the instance shut down at 19:15 UTC. That is about 1.9 h, roughly $1.50 at $0.8048 an hour.
  - Each ResNet run took about 50 s at 448 px and 22 s at 224 px; each UNI2-h run about 22 min.
  - 31 `predictions_test.npz` files are in S3, one in each run's folder `s3://her2patch-645111675470/runs/<job>/<name>/`. Each has 5,977 test tiles (5,980 less the 3 dropped). They are not yet synced to the Mac.
  - The 31 runs: A, B (448 and 224 px, all seeds) and C (2 seeds); the arm D finals (3 seeds on A, 2 on C); and as ablations, the 8 stage 1 runs and the 4 global grid runs (one of them is arm D seed 0).
- Not run: scoring on test, the controls on test, the figures with the finals.

## Decisions made

Suraj, 2026-12-01: **freeze every model and predict test.** No model or setting changes after this. The finals themselves ran as decided on 2026-11-30.

## Open questions

- Whether the ablation runs' test scores go in the report. They were predicted so test is touched only once; none of them was used for any choice.
- Whether the report figures should include the arm D finals.
- Arm C's within-case r, from two seeds per side, is rough. Whether to say "highest" in the report or just give the numbers.

## Next steps (in a new session, as Suraj asked)

1. Sync the test predictions:

   ```bash
   aws s3 sync --only-show-errors --exclude "*" --include "*/predictions_test.npz" --include "*/predict.log" s3://her2patch-645111675470/runs/ runs/ --profile her2 --region us-east-1
   ```

2. Score test once, on the synced files: `uv run python -m scripts.score_predictions --split test --final runs/*/*/predictions_test.npz`, then `uv run python -m scripts.score_controls --split test --final` on the same files.
3. Fill in test in `docs/report-material.md`, then rerun `scripts.report_figures` with the finals if Suraj wants them in the figures.
