# Material for the final report

Numbers, tables, figures and wording to draw on for the CS 230 report. Written 2026-11-30 from runs and scripts in this repo. **Every number here is on val. Test has not been scored yet**, and the arm D finals are done (section 4). Each section names the command or file it comes from, so a number can be rechecked.

The fixed design is `docs/project-brief.md`; where this file and the brief differ, the brief wins.

## Pending (fill in after the freeze)

- **Arm D finals:** all done (2026-12-01). See section 4 for both encoders and section 3 for their controls.
- **Test** for every arm, scored once after the freeze: `scripts.predict --final`, then `scripts.score_predictions --split test --final` and `scripts.score_controls --split test --final`. Test has one 3+ case, wsi009.
- Rerun `uv run --offline --with matplotlib python -m scripts.report_figures` once the finals are in, if the figures should show them.

## 1. Setup, for Methods

**Data.** HER2match (Zenodo 10.5281/zenodo.15797050, CC BY-NC-SA 4.0).
- 17 breast cancer cases, with registered H&E and HER2 IHC tile pairs of 1024 × 1024 px. There are 21,172 pairs, and 21,151 are kept after the 40-tissue-square rule.
- The official split is by case: 6 train, 6 val and 5 test cases, with 11,610, 3,582 and 5,980 tiles. Every HER2 score appears in each set.
- HER2 scores over all 17 cases: 0 in 6, 1+ in 4, 2+ in 3 and 3+ in 4.
- Val cases: wsi002 (0), wsi013 (3+), wsi015 (1+), wsi018 (1+), wsi022 (0) and wsi025 (2+).

**Target.**
- The DAB channel of the IHC tile's central 896 px, from colour deconvolution with the fixed Ruifrok and Johnston vectors, as optical density (log10).
- It is averaged over 16 µm squares, giving a 14 × 14 grid per tile. The model predicts this grid, not a pixel map.
- Tissue is H&E optical density above 0.03; a square counts as tissue if at least half its pixels are. Glass squares are never scored.
- There is no tumor/non-tumor step: the target is every tissue square.

**Input.** The H&E tile's central 896 px, downsampled to 448 px (224 px for the size comparison). Augmentation is flips and 90° rotations only.

**Arms.** All share one U-Net style decoder (width 128).
- **A:** fine-tuned ImageNet ResNet-50.
- **B:** frozen ImageNet ResNet-50.
- **C:** frozen UNI2-h, a pathology ViT. Its final token grid is resampled to the ResNet's stride 8, 16 and 32 sizes, so these three inputs carry no extra multi-scale information.
- **D:** an arm retrained with the patchiness loss.

**Training.**
- AdamW, learning rate 1e-4, weight decay 1e-4, batch size 16, up to 20 epochs.
- Early stopping after 5 epochs without a new best val MSE, never before epoch 10.
- Cases are balanced by sampling a case uniformly, then a tile within it.
- The checkpoint is the epoch with the lowest val MSE.
- Output is unbounded in training and clipped at 0 before scoring.
- Seeds 0 to 2 for each arm, plus seed 3 for arm A. Arm C has two seeds (budget).

**Loss for arm D.** MSE plus a × (L1 difference in a Moran's I term) plus b × (L1 difference in local mean and SD over a 5-square window).
- The Moran term is dropped on tiles whose real map is flat (SD < 0.0075).
- Arm D trains with MSE only for its first 2 epochs.
- The final form uses each tile's **global** Moran's I, computed on the output **clipped at 0** (`--moran-form global --loss-input clipped`). MSE stays on the raw output.
- Final weights: a = 0.01, b = 0. Section 4 explains why.

**Metrics.** Patchiness error per tile is the absolute difference between predicted and real, averaged over a case's tiles and then over cases.
- **Strong share:** the share of tissue squares with DAB ≥ 0.2. The cutoff is the low point between the background and 3+ peaks of the train histogram.
- **Island count and mean island size:** 8-connected groups of ≥ 2 strong squares.
- **Global Moran's I:** queen neighbours, row-standardized, with an epsilon of (0.0075/3)². Flat real tiles are not scored.
- **Proximity:** the share of weak squares within 2 squares of a strong one, our adaptation of Kapil et al.
- Also reported: val MSE, and within-case correlation (Pearson's r over a case's pooled tissue squares, averaged over cases).

**Floors.** Three non-learned baselines, fitted on train.
- The train-mean DAB per HER2 score.
- The true case-mean DAB.
- DAB from local hematoxylin times the HER2 score's level.
- The two score floors are given the HER2 score; the models never see it.

**Compute.** One NVIDIA L4 (24 GB) per run, on SageMaker ml.g6.xlarge or EC2 g6.xlarge in us-east-1.
- Arm A: about 4.6 min per epoch, including 27 s of val scoring.
- Arm B: about 2 min per epoch.
- Arm C: about 53 min per epoch (3.3 s per step; val scoring takes 744 s).
- AWS usage up to 2026-11-29 was $43.07, all covered by course credits (Cost Explorer).

## 2. Main results on val

### Two readouts, and why both are reported

The best epoch is the low point of a noisy val curve, and that curve is driven mostly by one case (wsi013; Figure 2). So every number is given two ways:
- **at the best epoch** (the checkpoint we keep);
- **as the mean of epochs 3–10**, which every run reaches. This is closer to what a typical epoch, and likely test, looks like.

Source: `uv run python -m scripts.summarize_runs runs/*/*`. Cells are mean ± SD over seeds. Patchiness columns are errors, so lower is better.

**At the best epoch**

| | val MSE | Strong share | Island count | Island size | Moran's I | Proximity | Within-case r |
|---|---|---|---|---|---|---|---|
| A, fine-tuned ResNet-50 (4 seeds) | 0.0233 ± 0.0071 | 0.036 ± 0.012 | 0.429 ± 0.092 | 5.04 ± 0.74 | 0.177 ± 0.012 | 0.091 ± 0.028 | 0.249 ± 0.021 |
| B, frozen ResNet-50 (3) | 0.0281 ± 0.0014 | 0.048 ± 0.002 | 0.587 ± 0.080 | 5.73 ± 0.10 | 0.175 ± 0.001 | 0.119 ± 0.017 | 0.296 ± 0.012 |
| C, frozen UNI2-h (2) | **0.0183 ± 0.0004** | **0.031 ± 0.004** | 0.392 ± 0.034 | **4.66 ± 0.30** | **0.170 ± 0.027** | 0.065 ± 0.005 | **0.309 ± 0.018** |
| Floor: train mean per score | 0.0435 | 0.079 | 0.443 | 8.36 | 0.425 | 0.137 | 0 |
| Floor: true case mean | 0.0342 | 0.088 | **0.289** | 23.38 | 0.425 | 0.034 | 0 |
| Floor: hematoxylin × score | 0.0430 | 0.037 | 0.354 | 7.86 | 0.243 | **0.033** | 0.236 |

**Mean of epochs 3–10**

| | val MSE | Strong share | Island count | Island size | Moran's I | Proximity |
|---|---|---|---|---|---|---|
| A (4) | 0.0373 ± 0.0032 | 0.056 ± 0.005 | 0.409 ± 0.022 | 6.16 ± 0.29 | 0.180 ± 0.003 | 0.108 ± 0.007 |
| B (3) | 0.0342 ± 0.0010 | 0.055 ± 0.002 | 0.516 ± 0.033 | 6.31 ± 0.15 | 0.171 ± 0.003 | 0.115 ± 0.007 |
| C (2) | **0.0296 ± 0.0010** | **0.047 ± 0.001** | 0.453 ± 0.010 | **6.06 ± 0.06** | 0.176 ± 0.009 | 0.087 ± 0.002 |

The best-epoch within-case r comes from `scripts.score_predictions` on the saved best-epoch predictions; A and B logged no per-epoch r for seeds 0–2.

### What the tables say

1. **UNI2-h (arm C) is the best encoder on most measures.** It has the lowest val MSE at both readouts, the best strong-share and island-size errors, and the highest within-case r. Its lead in MSE over A shrinks at the best epoch (0.0183 vs 0.0233) but holds over epochs 3–10 (0.0296 vs 0.0373, more than 2 of A's seed SDs apart).
2. **The best epoch flatters every arm.** Arm A's val MSE is 0.0233 at the best epoch but 0.0373 over epochs 3–10.
   - Against the case-mean floor (0.0342), A beats it only at the best epoch, B ties it over epochs 3–10, and C beats it at both.
   - Seed SDs are also much smaller over epochs 3–10: arm A's island-size SD is 0.74 at the best epoch and 0.29 over epochs 3–10.
3. **Fine-tuning (A) beats freezing (B) only at the best epoch.** Over epochs 3–10 their MSE is within error (0.0373 ± 0.0032 vs 0.0342 ± 0.0010). A is better on island count (0.41 vs 0.52) and B is slightly better on Moran's I.
4. **Beating the floors is mixed.**
   - The models beat all three floors on island size and Moran's I.
   - On strong share, C beats all three floors at the best epoch and A roughly matches the hematoxylin floor (0.036 vs 0.037), while B is worse than it (0.048). Over epochs 3–10, no arm beats the hematoxylin floor's 0.037.
   - The case-mean and hematoxylin floors beat every model on island count and proximity.
   - The reason is structural: on the five low-HER2 val cases, almost no square reaches the 0.2 cutoff, so a floor that predicts low DAB scores almost exactly 0 there for free, while a model pays for every false-positive island (Figure 3). The report should say this plainly, as the brief requires.
5. **Within-case correlation passes the go/no-go check, through wsi013 alone.** Every arm beats the hematoxylin floor (0.236): A 0.249, B 0.296 and C 0.309. Per case, wsi013's r is 0.68–0.78 for every model, while the five low cases sit between 0.00 and 0.50.
6. **Input size.** Arm A is worse at 224 px on every measure except Moran's I over epochs 3–10, where it is slightly better (0.174 vs 0.180). Its val MSE is higher at both readouts (best-epoch MSE 0.0343 ± 0.0049 vs 0.0233; epochs 3–10 0.0454 vs 0.0373). Arm B is about the same at both sizes (0.0296 vs 0.0281 best; 0.0364 vs 0.0342 over epochs 3–10). Fine-tuning appears to use the extra resolution; the frozen ResNet doesn't.

### One case drives most of the headline metrics

wsi013 (3+) contributes most of the error on four of the five patchiness metrics (`scripts.score_predictions`, the "share from wsi013" row). For arm A seed 0 at the best epoch:

| Metric | Share of the error from wsi013 |
|---|---|
| strong share | 82% |
| island count | 62% |
| island size | 89% |
| proximity | 64% |
| Moran's I | 20% |

For the floors, the share is 93–100% on every metric except Moran's I. Moran's I is the only metric spread evenly over cases. Test has a single 3+ case (wsi009), so the test numbers will hinge on it in the same way. Suggested wording: "With 6 val and 5 test cases, and one 3+ case in each, our comparisons rest mostly on how well each model reproduces one strongly positive slide."

## 3. Controls (the proposal's three)

These come from `uv run python -m scripts.score_controls --split val <runs>`, on best-epoch predictions; definitions are in the brief. Each needs only saved predictions, no training.

**Shuffled label.** Each prediction is scored against the real map of another, random tile from the same case. If a model only learned case-level staining, both errors would be about equal.

| Error: own tile → shuffled tile | Strong share | Island count | Island size | Moran's I | Proximity |
|---|---|---|---|---|---|
| A (4 seeds) | 0.036 → 0.063 | 0.43 → 0.47 | 5.04 → 9.11 | 0.177 → 0.206 | 0.091 → 0.112 |
| B (3) | 0.047 → 0.068 | 0.59 → 0.63 | 5.73 → 9.03 | 0.175 → 0.204 | 0.119 → 0.139 |
| C (2) | 0.031 → 0.060 | 0.39 → 0.46 | 4.66 → 8.71 | 0.170 → 0.203 | 0.065 → 0.093 |
| D on A (3) | 0.045 → 0.066 | 0.45 → 0.48 | 5.51 → 8.97 | 0.173 → 0.212 | 0.100 → 0.117 |
| D on C (2) | 0.030 → 0.061 | 0.42 → 0.50 | 4.58 → 8.83 | 0.146 → 0.168 | 0.067 → 0.098 |

- Every model is better on its own tile for every metric, so the predictions carry tile-specific information.
- The gap is large for strong share and island size (the error nearly doubles) and small for island count and Moran's I (+10–20%). The models place stain in the right tiles more reliably than they reproduce its spatial texture within a tile.

**Strong cutoff.** Strong share, island count, island size and proximity were re-scored at cutoffs of 0.15 and 0.25. The order is the same at all three cutoffs: C ≤ A < B on every one of these metrics, by arm means. The conclusions do not hang on the 0.2 cutoff. The arm D finals keep this order too: arm D on C beats arm D on A on all four metrics at every cutoff.

**Pathologist order.** Spearman's rho over the 6 val cases, between each case's mean predicted DAB and its HER2 score:

| | rho |
|---|---|
| A | 0.17 ± 0.15 |
| B | 0.33 ± 0.12 |
| C | 0.49 ± 0.15 |
| D on A | 0.61 ± 0.24 |
| D on C | 0.38 ± 0.00 |
| Real DAB maps | 0.59 |
| Score floors (given the score) | 0.98 and 0.88 |

- Even the real stain doesn't order the val cases perfectly: wsi013 (3+) is clearly highest, but the 2+ and 1+ cases' mean DAB doesn't follow their scores.
- The models recover part of this order, and among the baselines UNI2-h does best. With the loss, arm A rises to 0.61 and arm C falls to 0.38. With 6 cases and SDs this large, this check is weak; report it as a sanity check only.

## 4. The patchiness loss (arm D)

### Stage 1: a local Moran's I term made Moran's I worse

Eight runs on arm A, seed 0, changing one term at a time. Numbers are means of epochs 3–10.

| Run | Moran's I error |
|---|---|
| Arm A, 4 seeds | 0.180 ± 0.003 |
| a = 0.003 | 0.193 |
| a = 0.01 | 0.204 |
| a = 0.03 | 0.219 |
| a = 0.1 | 0.250 |
| b = 0.03 to 1 (stats-term runs) | 0.196 to 0.215 |

No stage 1 run beat arm A on any patchiness metric by more than arm A's seed SD (`docs/sessions/2026-11-24-merge-tuhin-prs-plans-001-002.md`).

**Why: no bug, two causes** (`docs/sessions/2026-11-24-moran-loss-check.md`):

1. **The clip at 0 (a ≤ 0.03).**
   - With the term on, the raw output on the five low cases sinks below 0 on 66–96% of tissue squares. The Moran term ignores a constant shift, so only MSE holds the level.
   - Clipping before scoring then zeroes most of the map.
   - On the raw output these runs score 0.17–0.18 at the best epoch, inside arm A's seed range; after the clip they score 0.21–0.22.
2. **The local term prefers no pattern (clear at a = 0.1).**
   - Local Moran's I per square is heavy-tailed: per case the median is 0.09–0.29 while the maximum reaches 11–47. An L1 loss on each square pulls toward the median, and a map with no pattern sits near it.
   - A constant prediction scores a lower local Moran loss (0.48) than any trained model (0.54–0.66).
   - Perturbing arm A seed 0's predictions:

| Change to arm A seed 0 | Local Moran loss | Moran's I error |
|---|---|---|
| none | 0.663 | 0.161 |
| squares shuffled within tile | 0.576 | 0.430 |
| constant map | 0.478 | 0.425 |

   The loss falls steadily as the pattern is destroyed, while the metric is best near the real Moran's I.

Suggested wording: "A per-square L1 penalty on local Moran's I rewards maps with less spatial structure, because L1 on a heavy-tailed quantity pulls toward its median, and the median sits near the value of a featureless map."

### The fix: global Moran's I on the clipped output

The term was changed to the L1 difference in each tile's global Moran's I (the metric itself, per tile), computed on the output clipped at 0. Four runs on arm A, seed 0, b = 0, means of epochs 3–10 (`docs/sessions/2026-11-25-global-moran-grid.md`; Figure 4):

| Run | val MSE | Strong share | Island count | Island size | Moran's I | Proximity |
|---|---|---|---|---|---|---|
| Arm A, mean ± SD (4 seeds) | 0.0373 ± 0.0032 | 0.056 ± 0.005 | 0.409 ± 0.022 | 6.16 ± 0.29 | 0.180 ± 0.003 | 0.108 ± 0.007 |
| a = 0.003 | 0.0359 | 0.055 | 0.443 | 6.21 | **0.170** | 0.111 |
| **a = 0.01 (chosen)** | 0.0349 | 0.054 | 0.447 | 6.07 | **0.168** | 0.113 |
| a = 0.03 | 0.0332 | 0.052 | 0.486 | 6.11 | **0.160** | 0.116 |
| a = 0.1 | 0.0390 | 0.060 | 0.466 | 6.69 | **0.152** | 0.123 |

- Every run beats arm A on Moran's I by more than arm A's seed SD, and Moran's I falls steadily as a rises.
- Every run is worse than arm A on island count by more than its seed SD.
- No run fails the MSE guard (≤ 10% above arm A).
- **Choice of a = 0.01 (Suraj, 2026-11-30).** The pre-registered tie-break picks a = 0.1, which has the best Moran's I but is also worse on island size and proximity. a = 0.01 wins Moran's I and is worse on island count only. The report should say the rule was set aside, and why.
- **Stage 2 (adding b) was not run:** no stats-only run won anything in stage 1.
- **The L1 control was dropped:** it tests the stats term, and b = 0.

### Finals on arm A: three seeds (done 2026-12-01)

Seeds 1 and 2 with a = 0.01, b = 0, global + clipped, plus grid seed 0, against arm A's four seeds (`uv run python -m scripts.summarize_runs runs/A-resnet50-448-sample-s*/* runs/DA-resnet50-448-sample-a0p01-b0-mglob-clip-s*/*`). Mean ± SD over seeds:

| Readout | Arm | val MSE | Strong share | Island count | Island size | Moran's I | Proximity |
|---|---|---|---|---|---|---|---|
| Epochs 3–10 | A (4 seeds) | 0.0373 ± 0.0032 | 0.056 ± 0.005 | 0.409 ± 0.022 | 6.16 ± 0.29 | 0.180 ± 0.003 | 0.108 ± 0.007 |
| Epochs 3–10 | D on A (3 seeds) | 0.0364 ± 0.0018 | 0.055 ± 0.002 | 0.413 ± 0.030 | 6.08 ± 0.03 | **0.165 ± 0.003** | 0.108 ± 0.004 |
| Best epoch | A (4 seeds) | 0.0233 ± 0.0071 | 0.036 ± 0.012 | 0.429 ± 0.092 | 5.04 ± 0.74 | 0.177 ± 0.012 | 0.091 ± 0.028 |
| Best epoch | D on A (3 seeds) | 0.0281 ± 0.0006 | 0.045 ± 0.003 | 0.447 ± 0.140 | 5.51 ± 0.60 | 0.173 ± 0.014 | 0.100 ± 0.023 |

- **Epochs 3–10:** the term lowers Moran's I error by 0.015, about 5 of arm A's seed SDs. Every arm D seed (0.162, 0.166, 0.168) is below every arm A seed (0.178 to 0.185). The other four metrics and val MSE stay within arm A's seed SD. The island-count cost seen on grid seed 0 (0.447) does not hold up: seeds 1 and 2 score 0.392 and 0.401.
- **Best epoch:** no clear difference. Moran's I is 0.173 against 0.177, well inside the seed spread. Arm D's MSE is higher (0.0281 against 0.0233), but arm A's best-epoch MSE spreads over 0.018 to 0.034 across its seeds.
- So the gain shows on a typical epoch and is lost in the noise of the best-epoch pick. The report should give both readouts.

### Finals on arm C: two seeds (done 2026-12-01)

Seeds 0 and 1 with the same options, against arm C's two seeds (`uv run python -m scripts.summarize_runs runs/C-uni2h-448-sample-s*/* runs/DC-uni2h-448-sample-a0p01-b0-mglob-clip-s*/*`). Mean ± SD over seeds:

| Readout | Arm | val MSE | Strong share | Island count | Island size | Moran's I | Proximity | Within-case r |
|---|---|---|---|---|---|---|---|---|
| Epochs 3–10 | C (2 seeds) | 0.0296 ± 0.0010 | 0.047 ± 0.001 | 0.453 ± 0.010 | 6.06 ± 0.06 | 0.176 ± 0.009 | 0.087 ± 0.002 | 0.285 ± 0.004 |
| Epochs 3–10 | D on C (2 seeds) | 0.0291 ± 0.0009 | 0.047 ± 0.002 | 0.446 ± 0.013 | 5.89 ± 0.19 | **0.154 ± 0.004** | 0.085 ± 0.002 | 0.298 ± 0.007 |
| Best epoch | C (2 seeds) | 0.0183 ± 0.0004 | 0.031 ± 0.004 | 0.392 ± 0.034 | 4.66 ± 0.30 | 0.170 ± 0.027 | 0.065 ± 0.005 | 0.309 ± 0.018 |
| Best epoch | D on C (2 seeds) | **0.0166 ± 0.0001** | 0.030 ± 0.002 | 0.422 ± 0.022 | 4.58 ± 0.06 | 0.146 ± 0.009 | 0.067 ± 0.003 | 0.352 ± 0.011 |

- **Epochs 3–10:** Moran's I error falls by 0.022, from 0.176 to 0.154. Both arm D seeds (0.151, 0.157) are below both arm C seeds (0.170, 0.182). Val MSE, strong share, island count and proximity barely move. Island size improves slightly, 5.89 against 6.06.
- **Best epoch:** arm D on C has the lowest val MSE of any arm (0.0166) and the highest within-case r (0.35). Its Moran's I is 0.146 against 0.170, though arm C's two seeds spread widely here (0.150 and 0.189).
- **Both encoders agree:** the term lowers Moran's I error by 0.015 on A and 0.022 on C, with no clear cost elsewhere.
- **Caveats:**
  - Arm C has only two seeds per side, so its SDs are rough.
  - The best epochs fall at the same epochs as arm C's (4 and 7), so the best-epoch MSE gain may partly be luck in where the dips fall.
  - Arm D on C stopped after epochs 10 and 12. Seed 0 billed 9.3 h on SageMaker, and seed 1 ran 10.6 h on EC2 (01:12 to 11:47 UTC).

**Reading for the report.** A loss aimed directly at a spatial statistic moves that statistic. On one seed it looked like a trade against island count. With three seeds on arm A and two on arm C, Moran's I improves on both encoders, and nothing else changes beyond seed noise. The patchiness metrics are still not one thing: the term moves Moran's I only. That's why the brief reports each metric separately, with no combined score.

## 5. Smaller findings

- **Loss term scale** (`scripts.measure_loss_terms`, plan 004): the local Moran term's gradient is about 130 times MSE's on average, and 125–711 times on the low cases. Matching gradient sizes gives a ≈ 0.0074 and b ≈ 0.107; matching values gives a ≈ 0.087 and b ≈ 0.30.
- **Tile edges** (audit, `plans/README.md` item 6): on wsi013 the outer ring of squares has 7–20% higher MSE than the interior for arms A and B, and 1% and 42% for the two arm C seeds. Closed with no change; report it as a limitation.
- **The stats term as plain L1:** with window 1, the mean-and-spread term reduces exactly to per-square L1 (tests in plan 005).

## 6. Limitations to state

- 17 cases, with 6 val and 5 test. There is a single 3+ case in val (wsi013) and in test (wsi009), and most patchiness error comes from it.
- Error bars come from 2–4 seeds per arm, not from resampling cases; arm C has 2 seeds.
- The best-epoch checkpoint is chosen on val MSE, which is mostly wsi013, so val numbers at the best epoch are optimistic. Epochs 3–10 are given as the check.
- The target is DAB over all tissue, with no tumor mask, and the stain vectors are fixed, not fitted per slide.
- The proximity score is our adaptation of Kapil et al., not their exact definition.
- UNI2-h's token grid is resampled to three sizes, so arm C's decoder gets no real multi-scale input.
- a = 0.01 was chosen against the pre-registered tie-break, after seeing the grid.

## 7. Figures

Made by `uv run --offline --with matplotlib python -m scripts.report_figures --out figures`. `--offline` uses uv's cached matplotlib, since PyPI downloads timed out on 2026-11-30. The PNGs are in `figures/` at 200 dpi.

1. **`figures/examples.png`.** Three val tiles: wsi013 (3+), wsi025 (2+) and wsi015 (1+).
   - Each is the tile at the 90th percentile of real-map SD in its case, a fixed rule, not hand-picked.
   - Columns: H&E, IHC, the real DAB map, and arms A, C and D (seed 0, best epoch). Grey squares are glass.
   - The colour scale is per row, from 0 to max(0.3, the real map's maximum), so predictions above it saturate.
   - What it shows: on wsi013 all three models find the strongly stained region. Arm C is smoother and lower. On the 1+ tile, C and D predict strong islands where the real stain is weak, which is the false-positive cost behind the island-count result.
2. **`figures/val_curves.png`.** Val MSE and Moran's I error per epoch for arm A (4 seeds), arm C (2) and the a = 0.01 grid run, with the epochs 3–10 window shaded and each run's best epoch dotted. It shows that the best epoch is a noisy low point.
3. **`figures/wsi013_share.png`.** Strong-share, island-count and proximity error (best epoch, seed 0) split into wsi013 and the five other val cases, for the two non-trivial floors and arms A–D. The floors get nearly all their error from wsi013, and the models lose to them on the low cases.
4. **`figures/moran_grid.png`.** Moran's I and island-count error (mean of epochs 3–10) against the Moran weight a, for the local term (stage 1) and the global term on clipped output, with arm A's mean ± SD band. The local term moves Moran's I the wrong way, and the global term the right way, at a cost in island count.
