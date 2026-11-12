# 2026-11-11: Arm C seeds 0 and 1, and every training run so far

## Goal

Suraj: finish arm C (frozen UNI2-h, 448 px) seeds 0 and 1, decide on seed 2 afterwards, and give Tuhin one place listing every run, its result and its cost.

**For Tuhin, in short:**
- Arm C's two seeds agree: best val MSE 0.0180 and 0.0185. Arm C is level with arm A on strong share and island count and size, and a little better on val MSE, Moran's I, proximity and within-case r. The gaps are mostly within arm A's seed spread.
- Arm C clearly beats arm B. No arm beats the floors on island count or proximity.
- Val MSE swings a lot between epochs (seed 1: 0.0185 to 0.0410). It is mostly wsi013's level, so "best epoch" is partly luck.
- Nothing is running. Seed 2 and arm D's base are still to decide. About $31.90 spent in all.

## What changed (files and why)

- `docs/project-brief.md`: dated lines for arm C seeds 0 and 1 (`8d7ccd2` and this commit).
- This note. No code changed. Queue and check scripts were scratch files, not committed.

## Commands run and results

Every kept run. Val, best epoch by val MSE. r is within-case correlation; the hematoxylin floor scores 0.236. Cost is $1.127 per billed hour.

| Run | Epochs | Best | Val MSE | wsi013 MSE | r | Billed s | Cost |
|---|---|---|---|---|---|---|---|
| A 448 s0 | 20 | 4 | 0.0188 | 0.105 | 0.257 | 5,640 | $1.77 |
| A 448 s1 | 11 | 6 | 0.0183 | 0.105 | 0.272 | 3,213 | $1.01 |
| A 448 s2 | 10 | 4 | 0.0226 | 0.120 | 0.222 | 2,932 | $0.92 |
| B 448 s0 | 10 | 4 | 0.0266 | 0.139 | 0.309 | 1,410 | $0.44 |
| B 448 s1 | 14 | 9 | 0.0293 | 0.166 | 0.285 | 1,953 | $0.61 |
| B 448 s2 | 10 | 4 | 0.0283 | 0.154 | 0.294 | 1,415 | $0.44 |
| A 224 s0 | 10 | 2 | 0.0341 | 0.199 | 0.270 | 928 | $0.29 |
| A 224 s1 | 15 | 10 | 0.0394 | 0.231 | 0.142 | 1,315 | $0.41 |
| A 224 s2 | 10 | 4 | 0.0295 | 0.167 | 0.203 | 942 | $0.29 |
| B 224 s0 | 10 | 4 | 0.0269 | 0.144 | 0.296 | 640 | $0.20 |
| B 224 s1 | 10 | 1 | 0.0281 | 0.148 | 0.266 | 867 | $0.27 |
| B 224 s2 | 14 | 9 | 0.0337 | 0.188 | 0.233 | 802 | $0.25 |
| C 448 s0 | 10 | 4 | 0.0180 | 0.094 | 0.296 | 31,614 | $9.90 |
| C 448 s1 | 12 | 7 | 0.0185 | 0.098 | 0.321 | 39,688 | $12.42 |

Arms at 448 px, mean over seeds at the best epoch (patchiness errors, lower is better):

| | Val MSE | Strong | Isl. count | Isl. size | Moran | Prox. | r |
|---|---|---|---|---|---|---|---|
| A (3 seeds) | 0.0199 | 0.031 | 0.394 | 4.70 | 0.175 | 0.080 | 0.250 |
| B (3 seeds) | 0.0281 | 0.047 | 0.587 | 5.73 | 0.175 | 0.119 | 0.296 |
| C (2 seeds) | 0.0183 | 0.031 | 0.392 | 4.66 | 0.170 | 0.065 | 0.308 |
| Best floor | 0.034 | 0.037 | 0.289 | 7.9 | 0.24 | 0.033 | 0.236 |

- Arm C val MSE by epoch. Seed 0: 0.036, 0.026, 0.031, **0.018**, 0.027, 0.029, 0.029, 0.035, 0.033, 0.029. Seed 1: 0.035, 0.031, 0.030, 0.031, 0.040, 0.026, **0.0185**, 0.041, 0.031, 0.025, 0.032, 0.040. Moran's I error stayed near 0.15 to 0.19 on most epochs while val MSE swung. Both seeds stopped early, as the rules require. Each epoch took about 52 to 55 minutes.
- Normalized MSE check (each case's MSE divided by its own variance, so 0 means as good as predicting the true case mean): the checked runs score 0.32 to 0.54 on wsi013 (3+), and far worse on all five low cases, mostly because it predicts too much stain there. Suraj chose not to add this as a metric.
- Not kept: 3 setup checks ($0.23), 3 runs that stopped before epoch 10 and were re-run ($1.82), the 300-step arm C check ($0.63).
- Total billed: 101,930 s (28.3 h), about $31.91. Cost Explorer showed $7.28 of November usage on 2026-11-11, all offset by credits, but it lagged the newer jobs.
- The AWS login expired overnight on 2026-11-11, which left the GPU idle about 6.5 h; nothing was billed. The EC2 GPU quota is still 0 and the 2026-11-08 increase request still shows `CASE_OPENED`; SageMaker works, so this is not blocking.

## Decisions made

Approved by Suraj, 2026-11-11: run arm C seed 1 and decide seed 2 after it, to keep budget for arm D; keep training as it is, with no metric changes (within-case R² was proposed and not adopted).

## Open questions

- Arm C seed 2: the two seeds agree on val MSE, so a third mostly firms up error bars (about $12, 11 h). Claude suggested skipping it and reporting arm C with two seeds. Not decided; the brief still says three seeds per arm.
- Arm D's base: arm C scores a little better, but each arm D run on C costs about 11 h and $12, against about 1 h and $1 to $2 on arm A. Claude suggested arm A. Not decided.
- How to set a and b; arm D naming; 448 px for arms C and D (proposed).
- Proposed, not decided: a log-scaled DAB target as a cheap arm A test of whether target scaling fixes the false stain on low cases.

## Next steps

1. Suraj decides arm C seed 2 and arm D's base.
2. Measure each loss term on that base's `best.pt` to scale a and b; short arm D check; small a and b grid on val; three seeds.
3. Refresh the AWS login before any long job.
