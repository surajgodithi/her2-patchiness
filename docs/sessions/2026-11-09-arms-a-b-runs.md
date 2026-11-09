# 2026-11-09: First full arm A and arm B runs on SageMaker, and early stopping

## Goal

Run arm A (fine-tuned ResNet-50 U-Net, 448 px, equal sampling, seed 0) for the full 20 epochs on SageMaker, then add early stopping and run arm B (frozen encoder) with it.

## What changed (files and why)

- `scripts/train.py`: `--patience` (default 5; 0 turns it off). Training stops once val MSE has gone that many epochs without a new best; `--epochs` stays the cap. Each `log.jsonl` line now has `epochs_since_best`.
- `scripts/sagemaker_launch.py`: passes `--patience` to the job.
- `tests/test_models.py`: `EpochsSinceBestTest`, including this run's first 9 epochs (would have stopped after epoch 9, best epoch 4).
- `docs/project-brief.md`: early stopping in "Training", dated line in "Changes since the plan".

## Commands run and results

- Job `A-resnet50-448-sample-s0-20261109-210359`, commit `6f4d16b`, ml.g6.xlarge, 20 epochs, no early stopping: completed, 5,640 billed s, about $1.77 at $1.127/h. About 245 s training and 27 s val scoring per epoch.
- Outputs fetched to `runs/<job>/` (ignored by git). `best.pt` and `val_predictions.npz` are from epoch 4; no val prediction below 0.
- Train loss fell steadily, 0.0156 (epoch 1) to 0.0040 (epoch 20). Val MSE did not: best 0.0188 at epoch 4, then 0.025 to 0.047 with no trend (0.0395 at epoch 20).
- Val MSE is almost all wsi013, the only 3+ val case: 0.10 to 0.28 per epoch. The other five val cases are near 0.001 (0.0006 to 0.004).
- Epoch 4 against the floors on val (from `score_floors`, run this session):
  - MSE 0.0188, below all three floors (score 0.0435, case mean 0.0342, hematoxylin 0.0430).
  - Patchiness error: strong share 0.028, island size 4.40 and Moran's I 0.161 beat all three floors. Island count 0.374 beats train mean (0.443) but not hematoxylin (0.354) or case mean (0.289). Proximity r2 0.077 beats train mean (0.137) but not case mean (0.034) or hematoxylin (0.033).
  - One seed, one run: not yet a result.
- Job `B-resnet50-448-sample-s0-20261109-225519`, commit `9ea4162`, arm B (frozen ResNet-50, 1.6M trainable parameters against 25.1M in arm A), seed 0, patience 5: stopped early after epoch 9 ("no new best val MSE for 5 epochs"), as planned. 1,294 billed s, about $0.41. About 94 s training and 27 s val per epoch.
- Arm B val MSE: 0.0400, 0.0356, 0.0312, 0.0266 (epoch 4, best), then 0.032 to 0.040. wsi013 again dominates (0.14 to 0.23); the other five cases 0.0017 to 0.0051.
- Arm B epoch 4: val MSE 0.0266, below all three floors. Patchiness error: strong share 0.046, island count 0.629, island size 5.73, Moran's I 0.178, proximity r2 0.131. Beats all three floors on island size and Moran's I; worse than all three on island count; strong share beats train mean and case mean but not hematoxylin; proximity beats only train mean.
- Arm A is better than arm B on val MSE and on every patchiness metric (one seed each).
- `uv run python -m unittest`: 76 tests pass. Early stopping worked end to end in the arm B job.

## Decisions made

Approved by Suraj: early stopping with patience 5 on val MSE, 20 epochs as the cap, from arm B on; this arm A run left at the full 20 epochs.

## Open questions

- The best epoch is chosen by val MSE, which is driven by one case (wsi013). Epoch 4 may be partly luck. Not discussed further; the rule is unchanged.
- Re-run arm A seed 0 with early stopping, or keep this run as is? Not decided.
- From the earlier note, still not known: whether the EC2 appeal was sent, and whether SageMaker is covered by the credit.

## Next steps

1. With Suraj's go: more seeds for arms A and B, then the 224 px runs.
2. Tile edges: compare outer ring with interior on this baseline (open decision).
