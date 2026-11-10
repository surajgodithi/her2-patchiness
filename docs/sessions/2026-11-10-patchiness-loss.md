# 2026-11-10: Patchiness loss, arm D and within-case correlation built

## Goal

Tuhin: build the patchiness loss (plan week 5) and arm D. Choices the brief does not fix are options, so none is locked in before Suraj decides. Then, to see whether the models learn pattern inside a case or only its level, define and build within-case correlation (plan week 4).

## What changed (files and why)

All on branch `patchiness-loss`, cut from `uni2h-arm` (arm C changed `train.py`).

- `her2patch/losses.py` (new): local Moran's I (queen, row-standardized, tissue only, epsilon in the denominator), local mean and spread over a tissue-only window, and `patchiness_loss` = MSE + a·Moran term + b·stats term, both L1. The Moran term is 0 on tiles whose real map is flat. Each term is a mean over the tile's scored squares, then a weighted mean over tiles, as in `masked_mse`.
- `scripts/train.py`: arm D (`--arm D --base A|B|C`); flags `--moran-weight`, `--stats-weight`, `--warmup-epochs`, `--window`, `--spread`, `--moran-variance`, `--min-window`, `--select`. All arms now train through `patchiness_loss`; with a = b = 0 it equals `masked_mse` (tested). Each epoch logs the train and val loss terms. The val loss is per case, then averaged over cases, on clipped predictions, always with the run's full weights.
- `scripts/sagemaker_launch.py`: arm D for base arms A and B, with the same flags; the run name comes from `scripts.train.run_name`.
- `tests/test_losses.py` (new, 17 tests); `tests/test_models.py`: 4 tests for val loss, run names, base arm and warm-up.
- `her2patch/metrics.py`: `within_case_correlation`, `mean_correlation`, `pearson`, `ranks` (Spearman without scipy).
- `scripts/score_floors.py`: prints within-case correlation for the floors. `scripts/train.py`: logs it each epoch (`val_correlation`), never for selection.
- `scripts/score_runs.py` (new): scores finished runs from `val_predictions.npz`, next to the hematoxylin floor; mean ± SD over seeds.
- `tests/test_correlation.py` (new, 13 tests).
- `docs/project-brief.md`: open loss options and the correlation definitions under "Open definitions", both under "Code and labels", dated lines.

## Commands run and results

- `uv run python -m unittest`: 121 tests pass at the end of the session (107 after the loss).
- The first gradient check failed only because its test prediction was a flipped copy of the real map: at some edge windows both held the same values, so the SD difference sat at L1's kink. With an independent random prediction, `gradcheck` passes for both spread and both Moran variance options. The loss code was not changed for this.
- Tests confirm: the mean of the local Moran's I equals `metrics.morans_i`; constant maps give 0; a checkerboard is negative; glass values change nothing; window statistics match numpy, also at corners.
- 30-step arm D check on Tuhin's Mac (MPS), real data: `train --arm D --base A --moran-weight 1 --stats-weight 1 --warmup-epochs 0 --max-steps 30`, output to a scratch folder, not `runs/`. Finished without error in 4 min (61 s train, 97 s val). Val: MSE 0.0430, Moran term 0.214, stats term 0.203, total 0.460. Both added terms are about 5 times MSE at a = b = 1 on this barely trained model. Patchiness error: strong share 0.097, island count 2.09, island size 7.69, Moran's I 0.236, proximity r2 0.480. 30 steps only, not a result and not comparable with the baselines.
- The SageMaker job name for an arm D run with fractional weights is valid (checked with `job_name`; no job launched).
- Not run: anything on AWS, the term sizes on a trained baseline, a run with warm-up.
- First version, with the flat rule at the case level: it left out 3 of 6 val cases, wsi002 (0, case SD 0.0062), wsi022 (0, 0.0063) and wsi025 (2+, 0.0062). Hematoxylin floor 0.105 over the other three. Changed to score every case (decision below).
- `score_floors`, every case scored, within-case r on val: hematoxylin floor 0.236 (Spearman 0.210, per tile 0.285); both constant floors 0. Per case: wsi002 0.549, wsi013 −0.018, wsi015 0.190, wsi018 0.144, wsi022 0.289, wsi025 0.260. On train: 0.117. The per-tile check scores 978 of 3,573 val tiles.
- The floor is highest on the two HER2 0 cases. Not checked: one guess is that the DAB channel picks up some hematoxylin in color deconvolution, which would give the floor a correlation unrelated to HER2.
- The case-mean floor got correlations of about 1e-8 instead of 0, from rounding; the cutoff for a constant prediction was raised from 1e-12 to 1e-6 OD.
- `score_runs` on the 30-step arm D check, every case scored: per case wsi002 0.019, wsi013 0.619, wsi015 0.451, wsi018 0.136, wsi022 0.041, wsi025 0.053. 30 steps, not a result.
- Fetching the A and B runs from S3 failed: the AWS connector had lost its connection. The six runs are not scored. `runs/` on Tuhin's Mac holds only earlier short checks. Suraj has the AWS login and will connect and score them.

## Decisions made

Approved by Tuhin: build the loss now, with undecided choices behind flags. Within-case correlation, Tuhin's choices for Suraj to confirm: Pearson headline with Spearman as a check; pooled per case with per-tile as a check; every case scored for the pooled values (first set as skipping flat cases, changed once that left out 3 of 6 val cases), flat tiles skipped in the per-tile check, constant predictions score 0; the bar is the hematoxylin floor; computed in metrics, score_floors, train.py and for the old runs.

Not decided (for Suraj; defaults are Tuhin's proposals): own vs real variance in the Moran term; local SD vs variance; min 3 tissue squares per window; 2 warm-up epochs; best epoch by val MSE vs val loss; how a and b are set, and the rule for choosing them without a combined score; arm D run naming.

## Open questions

- Does the hematoxylin floor's high r on HER2 0 cases (0.55, 0.29) come from deconvolution crosstalk? Not checked.
- Should warm-up epochs be skipped when picking arm D's best epoch? Right now a warm-up epoch can be chosen.
- All of the above, plus which arm D retrains: arm A is best so far, but arm C has not been run on AWS.
- The loss cannot target islands or proximity directly (the 0.2 cutoff is not differentiable); the report should say so.
- Term sizes on a trained baseline (needed to scale a and b) are not measured: arm A's `best.pt` is in S3 and on Suraj's Mac, not on Tuhin's.

## Next steps

1. Suraj connects AWS, fetches the six A and B `val_predictions.npz` from `runs/<job>/` in S3, and runs `uv run python -m scripts.score_runs <run folders>` against the hematoxylin floor (the go or no-go check).
2. Suraj decides the open loss and correlation options.
3. Measure each term on arm A's best checkpoint (train and val) to scale a and b.
4. Short arm D check on AWS, then the a, b grid on val.
5. Merge `uni2h-arm` and `patchiness-loss` into `main` once Suraj has looked.
