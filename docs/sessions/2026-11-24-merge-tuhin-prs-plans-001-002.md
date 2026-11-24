# 2026-11-24: Merge Tuhin's plans 003 to 005, build plans 001 and 002

## Goal

Suraj: pull new work from GitHub, merge what is ready, and do plans 001 and 002 so every results table and the test score can be made from committed code. No AWS jobs, no test data.

**For Tuhin, in short:**
- PRs #2, #3 and #4 (plans 003, 005, 004) are merged into `main`. #5 and #6 (the a and b rule, arm D run names) are still open and not decided.
- Plans 001 and 002 are done on local branches, not pushed yet.
- Decisions 1 to 4 in `plans/README.md` are still open, so no arm D run has started.

## What changed (files and why)

- `main`: merged PRs #2, #3 and #4 (merge commits). 139 tests pass.
- `scripts/summarize_runs.py`, `tests/test_summarize.py` (plan 001, branch `plan-001-summarize-runs`): per-run and per-arm tables from `log.jsonl`, at the best epoch and as the mean of epochs 3 to 10, with the floors on val.
- `scripts/predict.py`, `scripts/score_predictions.py`, `tests/test_predict.py` (plan 002, branch `plan-002-predict-and-score`, stacked on plan 001): predictions for any split from `best.pt`, per-case scoring next to the floors. `--split test` exits unless `--final` is passed.
- `plans/README.md`: status rows for 001 to 005; a line that the 11/25 freeze slipped.
- This note.

## Commands run and results

- In a scratch copy, all five open PRs merged together without conflicts: 139 tests OK.
- `measure_loss_terms` on arm A seed 1 val predictions (plan 004 step 3): by value a = 0.0865, b = 0.298; by gradient a = 0.0074, b = 0.107. Same as the 2026-11-16 audit.
- `summarize_runs runs/*/*`: every expected number in plan 001 matched. Per arm, val MSE at the best epoch: A 0.0199 ± 0.0023, B 0.0281 ± 0.0014, C 0.0183 ± 0.0004. Mean of epochs 3 to 10: 0.0358 ± 0.0008, 0.0342 ± 0.0010, 0.0296 ± 0.0010. Floors: 0.0435, 0.0342, 0.0430.
- `predict` on arm A seed 1, val, Apple GPU, 2 min 20 s: 3,573 tiles, mean difference from the saved predictions 7.9e-5, max 0.013 (limits 5e-4 and 3e-2).
- `score_predictions` on arm A seed 1 val: every expected number in plan 002 matched (wsi013 MSE 0.1050, within-case r 0.750; wsi013's share of the patchiness error 0.86, 0.73, 0.91, 0.15, 0.73).
- 158 tests OK on `plan-002-predict-and-score`.
- Not run: any AWS job, any training, arm C through `predict` (needs UNI2-h weights), anything on test.

## Seen in the tables, for the report (not a decision)

On val, the hematoxylin floor's proximity error (0.0328) is below every arm's, at the best epoch (C 0.0647, A 0.0801) and over epochs 3 to 10. Its strong-share error (0.0373) is below every arm's over epochs 3 to 10. Since beating the floors is judged on patchiness error, the report must say this.

## Decisions made

Suraj, 2026-11-24: merge PRs #2 to #4, and do plans 001 and 002 in this session.

## Open questions

- Decisions 1 to 4 in `plans/README.md`, and PRs #5 and #6. Decision 1 (arm D's base) blocks every arm D run.
- A new freeze date. 11/25 is out of reach.
- Whether to push the two branches and open a PR.
- The definitions of the three controls (decision 9). Tuhin's proposal is not in yet.

## Next steps

1. Suraj: decide 1 to 4, #5 and #6.
2. Push plans 001 and 002 and merge them.
3. Short arm D check, then the stage 1 grid on SageMaker.
4. Plan how to predict test for arm C (needs a GPU and the HF token).
