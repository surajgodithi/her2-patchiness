# 2026-11-24: Merge Tuhin's PRs, plans 001 and 002, decide arm D, run stage 1 of the grid

## Goal

Suraj: pull and merge the ready work, build plans 001 and 002, decide arm D, set up EC2 beside SageMaker, and run stage 1 of the a and b grid. Test stays held back.

**For Tuhin, in short:** PRs #2 to #4 and #7 are merged. Your proposals #5 (option A) and #6 (option B) are adopted, but the PRs themselves are still open. All 8 stage 1 runs and a fourth arm A seed are done. **Under the decided rule no stage 1 run wins any patchiness metric.** What happens next is not decided yet (see Open questions).

## What changed (files and why)

- `main`: PRs #2, #3, #4 (plans 003, 005, 004) and #7 (plans 001, 002) merged. Suraj's later work went straight to `main`, with no PRs.
- `scripts/summarize_runs.py`, `scripts/predict.py`, `scripts/score_predictions.py` and their tests (plans 001 and 002). Predicting test needs `--final`.
- `scripts/train.py`: run-name tags for options that aren't the defaults (`option_tags`, `run_name`), with 3 tests.
- `scripts/ec2_launch.py`, `scripts/ec2_user_data.sh` and `tests/test_ec2.py`: a queue of runs on one g6.xlarge that copies each run to S3 and terminates itself. IAM role and instance profile `her2patch-ec2`.
- `docs/project-brief.md`: arm D and EC2 under "Fixed design", new scripts, dated lines, and the open question below.
- `plans/README.md`: status rows, decisions 1 to 4 and 8, and the schedule.

## Commands run and results

- Plan checks: every expected number in plans 001 and 002 matched. `measure_loss_terms` gives a = 0.0074, b = 0.107 by gradient size, as in the audit. 170 tests OK at the end of the day.
- 300-step arm D checks: SageMaker 0.35 s/step, 340 billed s. EC2 102 s train, 27 s val, about 1 minute of setup.
- **Stage 1** (arm A base, seed 0). The 4 a runs ran on SageMaker and the 4 b runs on EC2 instance `i-028250174f051b5a2`, in parallel. Every run exited cleanly after 10 epochs.
- Arm A seed 3: val MSE 0.0421 over epochs 3 to 10, worse than seeds 0 to 2 (0.0352 to 0.0366).

  | Arm A over epochs 3 to 10 | Val MSE | Strong share | Island count | Island size | Moran's I | Proximity |
  |---|---|---|---|---|---|---|
  | Mean ± SD, seeds 0–3 | 0.0373 ± 0.0032 | 0.0556 ± 0.0045 | 0.409 ± 0.022 | 6.16 ± 0.29 | 0.1798 ± 0.0032 | 0.1083 ± 0.0071 |

  With four seeds, the Moran's I SD went from 0.0005 to 0.0032.

- Ranking (scratch script, `rank_stage1.py`, built on `summarize_runs`). A run wins a metric if it is below the mean minus the SD. The MSE guard is ≤ 0.0411.

  | Run | Val MSE | Strong share | Island count | Island size | Moran's I | Proximity | Wins |
  |---|---|---|---|---|---|---|---|
  | Win bar | ≤ 0.0411 | < 0.0511 | < 0.387 | < 5.87 | < 0.1765 | < 0.1012 | |
  | a = 0.003 | 0.0340 | 0.0512 | 0.406 | 5.97 | 0.193 | 0.103 | 0 |
  | a = 0.01 | 0.0358 | 0.0534 | 0.414 | 6.10 | 0.204 | 0.109 | 0 |
  | a = 0.03 | 0.0389 | 0.0588 | 0.440 | 6.48 | 0.219 | 0.120 | 0 |
  | a = 0.1 | 0.0373 | 0.0583 | 0.468 | 6.27 | 0.250 | 0.128 | 0 |
  | b = 0.03 | 0.0350 | 0.0515 | 0.409 | 6.01 | 0.197 | 0.104 | 0 |
  | b = 0.1 | 0.0354 | 0.0525 | 0.413 | 5.98 | 0.196 | 0.106 | 0 |
  | b = 0.3 | 0.0368 | 0.0534 | 0.401 | 6.04 | 0.215 | 0.105 | 0 |
  | b = 1 | 0.0410 | 0.0589 | 0.406 | 6.40 | 0.213 | 0.112 | 0 |

  - No run wins a metric, and none is out on MSE.
  - As a check against the three-seed baseline: a = 0.003 wins only strong share (0.0512 against 0.0515), and b = 1 is out (0.0410 against 0.0393).
- Billed time today:
  - SageMaker: 4.22 h, about $4.76 at $1.127/h.
  - EC2: about 3.1 h, about $2.50 at $0.8048/h.
  - Both prices were checked today from the AWS Pricing API.
- Not run: stage 2, arm C through `predict`, anything on test.

## Seen in the tables, for the report (not a decision)

- **Moran's I error rises with the Moran weight:** 0.180 (arm A), then 0.193, 0.204, 0.219 and 0.250 for a = 0.003 to 0.1.
  - Every b-only run is worse than arm A on Moran's I too, at 0.196 to 0.215.
  - One possible cause is that the loss scores local Moran's I per square while the metric is one global value per tile. This isn't checked yet.
- The hematoxylin floor's proximity error (0.0328) is below every arm's on val, at both readouts.

## Decisions made

Suraj, 2026-11-24:
- Merge PRs #2 to #4 and #7. Commit his own work to `main`, with no PRs.
- Arm D decisions 1 to 4, and the run names, are as in the brief under "Arm D".
- Use EC2 beside SageMaker (decision 8).
- Arm A at 448 px gets a fourth seed (seed 3) as the grid's baseline.

## Open questions

- **After stage 1 no run won a metric.** Does stage 2 still run (best a and b by the tie-breaks), or does arm D go straight to the gradient-matched weights (a = 0.0074, b = 0.107)? And should the Moran's I result be looked into before more arm D runs?
- For the L1 control: which b it uses and how many seeds it gets.
- The freeze date (Sun 11/29 is proposed); decisions 5 to 7 and 9; and whether to merge or close PRs #5 and #6.

## Next steps

1. Suraj decides how arm D continues after stage 1.
2. Then the arm D finals (arm A seeds 1 and 2, arm C seeds 0 and 1) and the L1 control, split across EC2 and SageMaker.
3. Plan how to predict test for arm C (needs a GPU and the HF token).
