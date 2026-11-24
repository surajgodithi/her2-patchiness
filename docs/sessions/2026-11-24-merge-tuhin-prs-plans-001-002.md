# 2026-11-24: Merge Tuhin's plans 003 to 005, build plans 001 and 002, decide arm D

## Goal

Suraj: pull new work from GitHub, merge what is ready, and do plans 001 and 002 so every results table and the test score can be made from committed code. No AWS jobs, no test data.

**For Tuhin, in short:**
- PRs #2, #3 and #4 (plans 003, 005, 004) are merged into `main`. #5 and #6 (the a and b rule, arm D run names) are still open and not decided.
- Plans 001 and 002 are done on local branches, not pushed yet.
- Plans 001 and 002 are merged too (PR #7).
- Arm D is decided: your proposals #5 (option A) and #6 (option B) are adopted. The grid runs on arm A, and the finals on arm A and arm C. See "Arm D" in the brief. No arm D run has started.

## What changed (files and why)

- `main`: merged PRs #2, #3 and #4 (merge commits). 139 tests pass.
- `scripts/summarize_runs.py`, `tests/test_summarize.py` (plan 001, branch `plan-001-summarize-runs`): per-run and per-arm tables from `log.jsonl`, at the best epoch and as the mean of epochs 3 to 10, with the floors on val.
- `scripts/predict.py`, `scripts/score_predictions.py`, `tests/test_predict.py` (plan 002, branch `plan-002-predict-and-score`, stacked on plan 001): predictions for any split from `best.pt`, per-case scoring next to the floors. `--split test` exits unless `--final` is passed.
- `plans/README.md`: status rows for 001 to 005; a line that the 11/25 freeze slipped.
- `docs/project-brief.md`: a new "Arm D" entry under "Fixed design"; the arm D items removed from the open lists; new scripts under "Code and labels"; two dated lines.
- This note.

## Commands run and results

- In a scratch copy, all five open PRs merged together without conflicts: 139 tests OK.
- `measure_loss_terms` on arm A seed 1 val predictions (plan 004 step 3): by value a = 0.0865, b = 0.298; by gradient a = 0.0074, b = 0.107. Same as the 2026-11-16 audit.
- `summarize_runs runs/*/*`: every expected number in plan 001 matched. Per arm, val MSE at the best epoch: A 0.0199 ± 0.0023, B 0.0281 ± 0.0014, C 0.0183 ± 0.0004. Mean of epochs 3 to 10: 0.0358 ± 0.0008, 0.0342 ± 0.0010, 0.0296 ± 0.0010. Floors: 0.0435, 0.0342, 0.0430.
- `predict` on arm A seed 1, val, Apple GPU, 2 min 20 s: 3,573 tiles, mean difference from the saved predictions 7.9e-5, max 0.013 (limits 5e-4 and 3e-2).
- `score_predictions` on arm A seed 1 val: every expected number in plan 002 matched (wsi013 MSE 0.1050, within-case r 0.750; wsi013's share of the patchiness error 0.86, 0.73, 0.91, 0.15, 0.73).
- 158 tests OK on `plan-002-predict-and-score`.
- Short arm D check on SageMaker, `DA-resnet50-448-sample-a0p0074-b0p107-wu0-s0` (300 steps, a = 0.0074, b = 0.107, no warm-up, commit `c851c66`): every loss term finite, 0.35 s per step (arm A 0.34), val scoring 27 s, 340 billed seconds; `config.json` and `best.pt` written.
- Stage 1 of the grid started 2026-11-24 at 11:47 (Mac time), one job at a time from a queue on Suraj's Mac under `caffeinate -i`: a = 0.003, 0.01, 0.03, 0.1 with b = 0, then b = 0.03, 0.1, 0.3, 1 with a = 0; seed 0, 3 hour cap each. Results not in yet.
- EC2 set up (Suraj approved, 2026-11-24): IAM role and instance profile `her2patch-ec2`; `scripts/ec2_launch.py` and `scripts/ec2_user_data.sh` with 11 tests. Quotas checked: EC2 G instances 4 vCPUs, SageMaker ml.g6.xlarge training 1. The same 300-step check on EC2: 102 s train, 27 s val, launch to shutdown about 6 minutes. us-east-1a and two other zones had no g6.xlarge capacity; the launcher tries each zone.
- Stage 1 split at 12:47: SageMaker finished a = 0.003 (2,980 billed s) and runs a = 0.01, 0.03, 0.1; EC2 instance `i-028250174f051b5a2` runs b = 0.03, 0.1, 0.3, 1 (8 hour limit).
- First three stage 1 runs, mean of epochs 3 to 10 (arm A: val MSE 0.0358, Moran's I error 0.1781): a = 0.003 val MSE 0.0340, Moran 0.1926, one win (strong share 0.0512 against a 0.0515 bar); a = 0.01 val MSE 0.0358, Moran 0.2044, no wins; b = 0.03 val MSE 0.0350, Moran 0.1970, strong share at the bar. All three are worse than arm A on Moran's I error.
- Arm A's three seeds give Moran's I error 0.1785, 0.1784, 0.1776 over epochs 3 to 10, but one run moves between about 0.15 and 0.25 from epoch to epoch, so the seed SD (0.0005) is likely too small. The metric code has not changed since the arm A runs, and arm D's MSE-only path matches arm A's.
- Not run: training to completion, arm C through `predict` (needs UNI2-h weights), anything on test.

## Seen in the tables, for the report (not a decision)

On val, the hematoxylin floor's proximity error (0.0328) is below every arm's, at the best epoch (C 0.0647, A 0.0801) and over epochs 3 to 10. Its strong-share error (0.0373) is below every arm's over epochs 3 to 10. Since beating the floors is judged on patchiness error, the report must say this.

## Decisions made

Suraj, 2026-11-24:
- Arm A at 448 px gets a fourth seed (3) as a noise check for the grid's baseline; it runs on SageMaker after a = 0.1.
- Merge PRs #2 to #4 and #7 (plans 001 and 002).
- Decision 1: the a and b grid runs on arm A; the chosen pair then runs on arm A (seeds 1 and 2) and arm C (seeds 0 and 1).
- Decision 2: Tuhin's option A (PR #5): a win count with a 10% val MSE guard. The baseline is arm A at 448 px, mean of epochs 3 to 10 over its three seeds. Its val MSE is 0.0358, so the guard is 0.0394.
- Decision 3: grid runs are ranked on the mean of epochs 3 to 10. The best-epoch rule for checkpoints stays.
- Decision 4: the L1 control is run.
- Run names: Tuhin's option B (PR #6), with tags for options that differ from the defaults.

## Open questions

- For the L1 control: which b it uses and how many seeds it gets.
- A new freeze date. Sun 11/29 is proposed in `plans/README.md`, not decided.
- Decisions 5 to 8 in `plans/README.md`.
- Whether to merge PRs #5 and #6 as the record of the proposals, or close them.
- The definitions of the three controls (decision 9). Tuhin's proposal is not in yet.

## Next steps

1. Merge the run-name tags (branch `arm-d-run-name-tags`: `option_tags` and `run_name` in `scripts/train.py`, 3 new tests, 161 tests OK).
2. Wait for stage 1 (about 7 to 13 hours). Don't leave tracked files uncommitted while it runs: the launcher refuses a dirty checkout.
3. Rank the grid with `summarize_runs` against arm A's three seeds.
4. Plan how to predict test for arm C (needs a GPU and the HF token).
