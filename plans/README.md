# Plan to the final report

Written 2026-11-16 from a read-only audit of the repo at commit `6d7bed5`. `CLAUDE.md` loads this file in every session. It is a plan, not a record of decisions: `docs/project-brief.md` still wins on anything it fixes, and every item marked "proposed" waits for Suraj.

Keep this file current. When a plan below is done, a decision is made or a date slips, edit the matching line here in the same session.

## Dates

- **Fri 2026-12-04**: final report due.
- **Wed 2026-12-09**: poster session.
- About $180 of AWS credit left (Suraj, 2026-11-16).

## What the audit found

"Epochs 3–10" means the average of the per-epoch val numbers over epochs 3 to 10, which every kept run has.

1. **Best-epoch val numbers flatter every arm.** The best epoch is the low point of a noisy curve driven by wsi013. Val MSE at the best epoch against epochs 3–10: arm A 0.0199 against 0.0358, arm B 0.0281 against 0.0342, arm C 0.0183 against 0.0296. The true case-mean floor is 0.0342. So arm A beats arm B only at the best epoch, and only arm C is clearly under the floor on a typical epoch. Test results will likely look like the typical epoch.
2. **Seed spread is far smaller on epochs 3–10.** For arm A it is 7 to 27% of each patchiness metric at the best epoch and 0 to 7% over epochs 3–10. Arm D's effect is easier to see there.
3. **Four of five headline metrics are mostly wsi013.** It gives 73 to 91% of arm A's error on strong share, island count, island size and proximity. The floors score zero on the five low cases for free. Test has one 3+ case, wsi009.
4. **The Moran term's gradient is much larger than MSE's.** Measured on arm A and C val predictions, about 130 times on average and 125 to 711 times on the low cases. Matching loss values gives a ≈ 0.09, b ≈ 0.30; matching gradient sizes gives a ≈ 0.008, b ≈ 0.11.
5. **The mean-and-spread term is partly a plain L1 loss.** With `--window 1 --min-window 1` it is exactly per-square L1, so that run is a ready-made control for "is the gain spatial?".
6. **Tile edges.** On wsi013 the outer ring's MSE is 7 to 20% above the interior for arms A and B, and 1% and 42% for the two arm C seeds.

Gaps: nothing can score test yet; runs do not save their settings; every results table so far came from uncommitted scratch scripts; the proposal's shuffled-label, strong-cutoff and pathologist-order controls are not built.

## Decisions for Suraj (1 to 4 decided 2026-11-24)

| # | Decision | Claude's suggestion, or what was decided |
|---|---|---|
| 1 | Which baseline arm D retrains | **Decided 2026-11-24:** grid and ablations on arm A, then the chosen a and b on arm A (seeds 1 and 2) and arm C (seeds 0 and 1) |
| 2 | How a and b are chosen | **Decided 2026-11-24:** Tuhin's option A (PR #5): 8 one-term runs then 3 two-term runs; most wins over arm A by more than its seed SD, out if val MSE is more than 10% worse; see the brief, "Arm D" |
| 3 | Report epochs 3–10 beside the best epoch | **Decided 2026-11-24:** yes; the grid is ranked on it; the best-epoch rule for checkpoints stays |
| 4 | Add the plain L1 control to the ablations | **Decided 2026-11-24:** yes; **dropped 2026-11-30**, since b = 0 in the finals |
| 5 | Arm C seed 2 | **Decided 2026-11-30:** skip |
| 6 | Tile edges | **Decided 2026-11-30:** close with no change; report the gap |
| 7 | Arm C at 224 px | **Decided 2026-11-30:** skip |
| 8 | Use EC2 for the arm C runs | **Decided 2026-11-24:** yes, and for any run: one g6.xlarge beside the SageMaker job (`scripts/ec2_launch.py`) |
| 9 | Definitions of the three promised controls | **Decided 2026-11-30:** evaluation-only, from saved predictions; see the brief, "Definitions" |

Arm D run names are decided too (2026-11-24, Tuhin's option B in PR #6): tags for options that are not the defaults.

## Proposed schedule

| Dates | Work |
|---|---|
| Mon 11/16 to Thu 11/19 | Decisions 1 to 4. Plans 001 to 005. Short arm D check. Start the arm A grid. Start the report sections that do not depend on arm D. |
| Fri 11/20 to Tue 11/24 | Pick a and b. Arm D final seeds, the Moran-only and stats-only ablations, the L1 control. Arm D on C. The three controls. Arm C at 224 px if approved. |
| Wed 11/25 | Freeze. Score test once, for every arm. |
| Fri 11/27 to Thu 12/3 | Figures and writing only. No new experiments. |
| Fri 12/4 | Submit. Poster for 12/9 from the report figures. |

Proposed runs come to about 54 GPU-hours and about $70.

Slipped (2026-11-24): plans 001 to 005 are done, but no arm D run has started and decisions 1 to 4 are still open, so the Wed 11/25 freeze is out of reach. A new freeze date is not decided.

Proposed (2026-11-24, not decided):

| Dates | Work |
|---|---|
| Tue 11/24 | Run-name tags. Short arm D check on SageMaker. Start stage 1 of the grid. |
| Wed 11/25 to Thu 11/26 | Stage 1 (8 runs, about 8 to 12 hours) and stage 2 (3 runs). Pick a and b. |
| Thu 11/26 to Sat 11/28 | Arm A seeds 1 and 2 and the L1 control (about 4 hours), then arm D on C, two seeds (about 22 hours). |
| Sun 11/29 | Freeze. Score test once, for every arm. |
| Mon 11/30 to Thu 12/3 | Figures and writing only. |
| Fri 12/4 | Submit. |

This assumes jobs start back to back. SageMaker runs one job at a time, so every gap between jobs pushes the freeze back.

Done 2026-11-24 (evening): stage 1 (8 runs, about 50 minutes each, SageMaker and EC2 in parallel) and arm A seed 3. No stage 1 run wins a metric, so the Wed 11/25 to Thu 11/26 row (stage 2, pick a and b) waits for Suraj's call on how arm D continues; see the brief, "Open decisions". The Moran's I check is done (2026-11-24, `docs/sessions/2026-11-24-moran-loss-check.md`): not a bug; the clip at 0 explains most of it for a ≤ 0.03, the local term's preference for less pattern explains a = 0.1, and three options were put to Suraj. He chose (2026-11-24) the global Moran's I term with the clipped input (`--moran-form global --loss-input clipped`) and a four-run grid on arm A (a = 0.003 to 0.1, b = 0); if nothing wins, arm D stops at stage 1. Done 2026-11-25: every global run wins Moran's I and is worse on island count; which a goes forward, stage 2 and the finals wait for Suraj (`docs/sessions/2026-11-25-global-moran-grid.md`).

**2026-11-30:** Suraj decided the arm D finals (a = 0.01, b = 0, global + clipped, no stage 2; arm A s1, s2 and arm C s0, s1) and the cuts above. Launched 23:32 UTC: arm C s0 on SageMaker, and arm A s1, arm A s2 and arm C s1 queued on EC2 `i-091975e12500522f9`. Arm A s1 and s2 done 12/1 about 01:10 UTC; over epochs 3 to 10 arm D on A wins Moran's I (0.165 ± 0.003 against 0.180 ± 0.003) with the other metrics within seed SD (`docs/report-material.md`, section 4). Arm C s0 and s1 done 12/1 (09:03 and 11:47 UTC); over epochs 3 to 10 arm D on C wins Moran's I too (0.154 ± 0.004 against 0.176 ± 0.009), and nothing is running (`docs/sessions/2026-12-01-arm-d-finals-done.md`). All arm D finals are done. **Freeze decided 2026-12-01 (Suraj):** test is predicted on EC2 for every kept run (`scripts/ec2_launch.py --predict`) and scored once. Writing Wed to Thu, submit Fri 12/4.

**Where things stood (2026-11-25):** see "Start here" in `docs/sessions/2026-11-25-global-moran-grid.md`. In short: the global Moran grid is done; Suraj picks a (rule: 0.1, suggestion: 0.01), decides stage 2 and the arm C options, then the arm D finals run, then freeze and test. The freeze date is still not decided.

## Code plans

Each file is self-contained and written for a session with no memory of the audit. Read the whole plan before starting, honor its STOP conditions, and update its row here when done. None of them launches an AWS job or touches test data.

| Plan | Title | Priority | Effort | Depends on | Status |
|------|-------|----------|--------|------------|--------|
| [001](001-summarize-runs.md) | One committed script for every results table, with both readouts | P1 | S–M | — | DONE on branch `plan-001-summarize-runs` (2026-11-24): `scripts/summarize_runs.py`; every expected number in step 3 matched |
| [002](002-predict-and-score-a-split.md) | Predict and score any split from a saved checkpoint | P1 | M | — | DONE on branch `plan-002-predict-and-score` (2026-11-24): `scripts/predict.py` and `scripts/score_predictions.py`; val checks matched; arm C not checked (needs UNI2-h weights); no test predictions made |
| [003](003-save-run-settings.md) | Save each run's settings and refuse to append to an old log | P1 | S | — | DONE (2026-11-23, Tuhin), merged as PR #2 on 2026-11-24 |
| [004](004-measure-loss-terms.md) | Measure each loss term's value and gradient size | P2 | S | — | DONE (2026-11-23, Tuhin), merged as PR #4 on 2026-11-24; step 3's check on arm A s1 run 2026-11-24: a 0.0865 and b 0.298 by value, 0.0074 and 0.107 by gradient, as in the audit |
| [005](005-l1-control-test.md) | Pin the plain L1 control with tests | P2 | S | — | DONE (2026-11-23, Tuhin), merged as PR #3 on 2026-11-24 |
| [006](006-ec2-run-queue.md) | Run a queue of training runs on one EC2 instance that shuts itself down | P3 | M | 003 | DONE differently (2026-11-24): `scripts/ec2_launch.py` with `scripts/ec2_user_data.sh`, one instance per queue, launched from the Mac |

Status values: TODO, IN PROGRESS, DONE, BLOCKED (with a one-line reason), REJECTED (with a one-line reason).

### Who does what (Tuhin's proposal, 2026-11-16; for Suraj to confirm)

- **Tuhin**, starting Wed 2026-11-18: plans 003, 005 and 004, in that order. Then proposals for decision 2 (how a and b are chosen), the arm D run name and decision 9 (the three controls), and a short arm D check once 003 is in and decision 1 is made. His list is in [tuhin-next-steps.md](tuhin-next-steps.md).
- **Suraj**: plans 001 and 002, since he has the run files. Plan 006 only if decision 8 is yes.
- Suraj has not confirmed this split in the repo yet. Plans 003, 004 and 005 are done on their own branches (2026-11-23), not merged; status rows for all three are on the 003 branch.

### Dependency notes

- 003 should land before any arm D run, since ablations share a run name.
- 006 needs 003 so EC2 runs record their settings; skip 006 if decision 8 is no.
- 004 gives better numbers once 002 can produce train predictions, but runs today on any `val_predictions.npz`.

## AWS facts to re-check

- Checked 2026-11-24: the EC2 quota for G instances is 4 vCPUs (one g6.xlarge); the SageMaker quota for ml.g6.xlarge training jobs is 1. g6.xlarge is $0.8048 an hour on EC2 and $1.127 on SageMaker, both from the AWS Pricing API, effective 2026-11-01. The brief is updated.
- The brief records $0.8048 an hour for g6.xlarge and $1.127 for ml.g6.xlarge, effective 2026-11-01. Look both up again before relying on them.
- SageMaker runs one job at a time on our quota (Suraj, 2026-11-16).

## Considered and rejected

- Caching UNI2-h features: about 290 GB with the eight flips and turns, and the brief decided to run it live.
- bf16 for arm C: decided against on 2026-11-10; too few arm C runs remain to reopen it.
- Spot instances: need resume logic; money is not the limit.
- Forcing GPU determinism: seeds are treated as repeats, and it would not shrink the spread.
- CI and linting: 129 tests run in 6 seconds by hand.
- Caching arm C's val features inside a run: saves about $2 a run across two or three runs.
