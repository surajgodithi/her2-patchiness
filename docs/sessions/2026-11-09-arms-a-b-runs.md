# 2026-11-09: Arms A and B on SageMaker, three seeds each, and early stopping

## Goal

Train arm A (fine-tuned ResNet-50 U-Net) and arm B (frozen ResNet-50, same decoder), 448 px, equal sampling, three seeds each, on SageMaker, and compare them with the floors on val.

## What changed (files and why)

- `scripts/train.py`: early stopping. `--patience 5`: stop after 5 epochs without a new best val MSE. `--min-epochs 10`: never stop before epoch 10. `--epochs 20` stays the cap. Each `log.jsonl` line has `epochs_since_best`.
- `scripts/sagemaker_launch.py`: passes both to the job.
- `tests/test_models.py`: tests for both rules, using the val MSE of the first arm A runs. 79 tests pass.
- `docs/project-brief.md`: "Training" (early stopping, three seeds), arm B timing, dated lines.
- Commits `9ea4162`, `9179577`, `1659488` and this note.

## Commands run and results

- Ten SageMaker jobs on ml.g6.xlarge. Arm A epoch about 4.5 min, arm B about 2 min. Each arm A run reached its best val MSE at epoch 4 or 6 and none improved after; arm B at epoch 4 or 9.
- Runs that count (all reach at least 10 epochs): arm A seed 0 (20 epochs, commit `6f4d16b`, before early stopping), arm A seeds 1 and 2 and arm B seeds 0, 1 and 2 (commit `1659488`). Three earlier runs stopped before epoch 10 (arm A seeds 1 and 2, arm B seed 0) and were re-run; they stay in S3 and are not used.
- Best epoch on val, mean ± SD over 3 seeds (range):

| | Val MSE | Strong share | Island count | Island size | Moran's I | Proximity r2 |
|---|---|---|---|---|---|---|
| A, fine-tuned | 0.0199 ± 0.0023 (0.0183–0.0226) | 0.031 ± 0.005 | 0.394 ± 0.073 | 4.70 ± 0.32 | 0.175 ± 0.014 | 0.080 ± 0.022 |
| B, frozen | 0.0281 ± 0.0014 (0.0266–0.0293) | 0.048 ± 0.002 | 0.587 ± 0.080 | 5.73 ± 0.10 | 0.175 ± 0.001 | 0.119 ± 0.017 |
| Floor: train mean per score | 0.0435 | 0.079 | 0.443 | 8.36 | 0.425 | 0.137 |
| Floor: true case mean | 0.0342 | 0.088 | 0.289 | 23.4 | 0.425 | 0.034 |
| Floor: hematoxylin × score | 0.0430 | 0.037 | 0.354 | 7.86 | 0.243 | 0.033 |

- Both arms beat all three floors on val MSE, island size and Moran's I. Neither beats the case-mean or hematoxylin floors on island count or proximity. Arm A beats all floors on strong share; arm B does not beat hematoxylin on it. Arm B does not beat any floor on island count.
- Arm A is better than arm B on val MSE and on four of five patchiness metrics, with ranges that do not overlap; Moran's I is the same. Three seeds only.
- Val MSE is mostly wsi013, the only 3+ val case (0.10 to 0.17 at the best epochs); the other five cases average 0.001 to 0.004.
- Same seed is not repeatable on the GPU: arm A seed 1 gave val MSE 0.0376 at epoch 6 in one run and 0.0183 in the other. Arm B repeats to about 0.001.
- Billed: 23,135 s in all, about $7.24 at $1.127/h, including about $1.82 for the three replaced runs and $0.23 for setup checks. AWS billing had not posted SageMaker charges yet at 20:30, so credit coverage is still not confirmed.
- Across-seed numbers came from each run's `log.jsonl` with a scratch script, not committed.
- Session end, 2026-11-09: no SageMaker job running, nothing left running locally. Run files (`best.pt`, `val_predictions.npz`, `log.jsonl`) are in S3 under `runs/<job>/` and on Suraj's Mac under `runs/`, not in git.

## Decisions made

Approved by Suraj: early stopping with patience 5 on val MSE; at least 10 epochs before stopping; three seeds per arm; re-run the seeds that stopped before epoch 10.

## Open questions

- Best epoch is chosen by val MSE, which is mostly wsi013. Options raised, none decided: keep it and say so in the report; select on a number one case cannot swamp, such as the median of per-case MSE. The second changes the fixed design.
- Not known: whether the EC2 appeal was sent; whether the credit covers SageMaker.

## Next steps

1. With Suraj's go: the 224 px runs for arms A and B, three seeds each (not launched; session ended here).
2. Tile edges: compare outer ring with interior on arm A (open decision).
3. Commit a small script for across-seed summaries, if wanted.
