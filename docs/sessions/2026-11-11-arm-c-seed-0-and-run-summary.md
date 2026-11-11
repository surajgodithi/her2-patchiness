# 2026-11-11: Arm C seed 0 done, seed 1 running, every run so far

## Goal

Suraj: finish arm C seed 0, start seed 1, and give Tuhin one place listing every training run so far, its result and its cost.

**For Tuhin, in short:** arm C seed 0's best epoch (4) is the best single run so far on val MSE and beats arm A's three-seed means on every patchiness metric but Moran's I, but its val MSE jumped between 0.018 and 0.035 across epochs, so one seed proves little. Seed 1 is running. Seed 2 waits on seed 1 to save budget for arm D. About $19.50 spent, all within credits so far.

## What changed (files and why)

- `docs/project-brief.md`: dated line for arm C seed 0 and the seed 2 hold (`8d7ccd2`).
- This note. No code changed. Queue scripts were scratch files, not committed.

## Commands run and results

Every kept training run (val, best epoch by val MSE; r is within-case correlation, hematoxylin floor 0.236; cost at $1.127 per billed hour):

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

- Arm means and patchiness errors per arm are in `2026-11-10-review-tuhin-branches.md`. Arm C seed 0 at epoch 4: strong 0.028, island count 0.368, island size 4.45, Moran 0.189, proximity 0.061. It beats arm A's three-seed means on all but Moran's I; still loses to the floors on island count (0.289) and proximity (0.033), as every arm does.
- Arm C seed 0, val MSE by epoch: 0.036, 0.026, 0.031, **0.018**, 0.027, 0.029, 0.029, 0.035, 0.033, 0.029; r stayed 0.27 to 0.32 except 0.20 at epoch 9. Stopped early after epoch 10, as the rules require. About 40 min train and 12 min val per epoch.
- Not kept: 3 setup checks (745 s, $0.23); 3 runs that stopped before epoch 10 and were re-run (5,827 s, $1.82); the 300-step arm C check (1,999 s, $0.63).
- Total billed: 62,242 s (17.3 h), about $19.49. Cost Explorer showed $7.28 of November usage, all offset by credits, but it had not caught up with the 224 px and arm C jobs.
- Arm C seed 1 (`C-uni2h-448-sample-s1-20261111-181026`) started 10:10. Epoch 1: val MSE 0.0353, r 0.325 (seed 0 epoch 1: 0.0361, 0.279).
- The AWS login expired at 01:26. Seed 0 still finished on AWS, but the queue could not launch seed 1 until Suraj logged in at 10:07: about 6.5 h idle, nothing billed. The three-seed queue was stopped before it could reach seed 2.

## Decisions made

Approved by Suraj, 2026-11-11: run arm C seed 1; decide seed 2 after seed 1, to keep budget for arm D and the loss runs. The fixed design still says three seeds per arm until that decision.

## Open questions

- Arm C seed 2: decide when seed 1 is in. Run it if seeds 0 and 1 disagree.
- Arm D's base. Arm C may score best, but every arm D run on C costs about 9 h and $10 against about 1 h and $1 to $2 on arm A (estimates from measured epoch times); a grid plus three seeds is roughly 6 to 8 runs.
- 448 px for arms C and D: proposed, not decided. How to set a and b; arm D naming.

## Next steps

1. Seed 1 finishes (about 19:00 if it also stops after epoch 10); compare with seed 0; Suraj decides seed 2.
2. Pick arm D's base; measure each loss term on its `best.pt` to scale a and b; short arm D check.
3. Keep the AWS login fresh before long queues.
