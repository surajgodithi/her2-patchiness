# Dataset, Methods and Experimental setup (trimmed draft)

Trimmed 2026-12-01 from the LaTeX sections in `report/main.tex` (about 1,540 words) to about 1,000 words counting the equations, roughly 1½ pages in the NeurIPS style with the two equations. That leaves about 3½ of the 5 pages for the introduction, related work, results (with tables and figures) and conclusion. `main.tex` still has the longer version. Citations are written as `[@key]`, using the keys in `report/references.bib`. Notes for the authors are at the end.

---

## 3 Dataset

We use HER2match [@klockner2025gans; @her2match2025zenodo] (Zenodo, CC BY-NC-SA 4.0). It has 17 breast cancer cases, each a single section stained with H&E and then HER2 IHC, registered and cut into 21,172 tile pairs of 1024 × 1024 px at 0.25 µm per pixel. Each case has a pathologist HER2 score: 0 in 6 cases, 1+ in 4, 2+ in 3 and 3+ in 4. We use the official split by case: 6 training, 6 validation and 5 test cases (11,610, 3,582 and 5,980 tiles). Validation and test each have a single 3+ case. Cases are weighted equally in training and in every metric.

**Target.** From the central 896 px of each IHC tile we take the DAB (HER2) channel by colour deconvolution with fixed stain vectors [@ruifrok2001quantification], as optical density, and average it over 16 µm squares. This gives a 14 × 14 map per tile, which is the model's output. A square is tissue if at least half its pixels have H&E optical density above 0.03. Glass is never scored, and tiles with fewer than 40 tissue squares are dropped, leaving 21,151 tiles. There is no tumour mask: the target covers all tissue.

**Input.** The central 896 px of the H&E tile, downsampled to 448 px (224 px for a resolution comparison). Augmentation is flips and 90° rotations only.

## 4 Methods

**Models.** All models share one U-Net style decoder [@ronneberger2015unet] that takes encoder features at strides 8, 16 and 32 and outputs the 14 × 14 map $\hat{y}$. The encoders are:

- Arm A: an ImageNet ResNet-50 [@he2016deep], fine-tuned.
- Arm B: the same ResNet-50, frozen.
- Arm C: UNI2-h [@uni2h2025; @chen2024uni], a pathology vision transformer pretrained on histology images, frozen. Its token grid is resampled to the three ResNet feature sizes, so these inputs carry no extra multi-scale information.

Arms A–C train with MSE over tissue squares. Arm D retrains arms A and C with the patchiness loss.

**Patchiness loss.** Arm D adds a term on each tile's spatial autocorrelation:

$$
\mathcal{L} = \mathrm{MSE}(\hat{y}, y) + a\,\bigl|I(\hat{y}_+) - I(y)\bigr| + b\,\mathcal{L}_{\text{stats}}(\hat{y}_+, y),
$$

where $\hat{y}_+ = \max(\hat{y}, 0)$ and $I$ is the tile's global Moran's I [@moran1950notes] over its tissue squares $T$:

$$
I(x) = \frac{\frac{1}{|N|}\sum_{i \in N} z_i\,\ell_i}{\frac{1}{|T|}\sum_{i \in T} z_i^2 + \varepsilon},
$$

- $z_i$ is square $i$'s deviation from the tile's tissue mean.
- $\ell_i$ is the mean of $z$ over its tissue neighbours, using 8-neighbour, row-standardized weights.
- $N$ is the set of squares with at least one tissue neighbour.
- $\varepsilon = (0.0075/3)^2$, so a constant map scores $I = 0$.

$I$ is a ratio of quadratic forms, so it is differentiable. The term is dropped on tiles whose real map is flat, meaning its DAB SD is below 0.0075. $\mathcal{L}_{\text{stats}}$ is the L1 difference in local mean and SD over 5 × 5 windows. The pattern terms see the clipped output, as scoring does, while MSE anchors the level. A first version compared *local* Moran's I [@anselin1995lisa] square by square, and it made the metric worse (Section 5).

**Optimisation.** AdamW [@loshchilov2019decoupled]. Each batch draws a case uniformly, then a tile within it. Arm D uses MSE alone for its first 2 epochs.

## 5.1 Experimental setup

**Training.** Learning rate and weight decay are both 1e-4, batch size 16, and up to 20 epochs. Predictions are clipped at 0 before scoring. We keep the epoch with the lowest validation MSE, and stop after 5 epochs without improvement, never before epoch 10. Validation MSE is dominated by its single 3+ case, so we report each validation number both at that epoch and as the mean over epochs 3–10. Results are mean ± SD over seeds: 4 for arm A, 3 for arm B and for the 224 px runs, and 2 for arm C. Each run used one NVIDIA L4 GPU.

**Choosing a and b.** We tuned the weights on arm A, one seed at a time, against arm A's four seeds over epochs 3–10. A run *wins* a metric if its error is lower by more than arm A's seed SD, and is excluded if its MSE is more than 10% higher. No run varying $b$ alone won any metric, so $b = 0$. Of $a \in \{0.003, 0.01, 0.03, 0.1\}$, our pre-set rule (most wins, then lowest Moran's I error) picks 0.1. We chose $a = 0.01$ after seeing the grid, because 0.1 was also worse on island size and proximity. Arm D then ran on arm A with 3 seeds and on arm C with 2.

**Metrics.** A square is *strong* if its DAB is at least 0.2, the trough between the background and 3+ peaks of the training histogram. For the predicted and the real map of each tile we compute five statistics:

- the share of strong squares;
- the number of islands, meaning 8-connected groups of at least 2 strong squares;
- their mean size;
- Moran's I, on non-flat tiles;
- proximity: the share of weak squares within 2 squares of a strong one, adapted from [@kapil2024her2].

Each error is the absolute difference between predicted and real, averaged over tiles, then over cases. Each metric is reported on its own. We also report MSE and within-case correlation: Pearson's $r$ over a case's tissue squares, averaged over cases.

**Floors and controls.** We compare against three predictors fitted on training cases that use no image features beyond hematoxylin:

- the training-mean DAB for the case's HER2 score;
- the case's true mean DAB;
- a hematoxylin-to-DAB curve scaled to the score's mean.

They are given information the models never see, so we judge them on the patchiness metrics. We also run three controls from saved predictions:

- scoring each prediction against another tile from the same case;
- strong cutoffs of 0.15 and 0.25;
- Spearman's ρ between each case's mean predicted DAB and its HER2 score.

All choices were made on validation. Test was scored once, after every model was frozen.

---

## Notes for the authors (not for the report)

- **What was cut** (appendix candidates, all still in `main.tex`):
  - the tissue rule's pixel detail;
  - tiles per case (180 to 4,191);
  - the reason for 16 µm squares;
  - how AdamW differs from Adam;
  - the 99th-percentile basis of the flat cutoff;
  - the 5 × 5 window's edge rules;
  - the geospatial loss citation (Klemmer);
  - the 0.5 and 1.0 µm per pixel figures;
  - per-arm epoch times and AWS;
  - the hematoxylin floor's fitting details;
  - the full stage 1 grid values for $b$.
- **Must stay** (the project brief requires these in the report):
  - a = 0.01 was chosen against the pre-set rule;
  - there is no tumour mask;
  - UNI2-h's three inputs carry no extra multi-scale information;
  - floors are judged on patchiness error, not MSE.
- **Not true yet:** "Test was scored once" holds only after Suraj scores test.
- **Word count:** about 1,000 words in the sections above (counting equation tokens), excluding these notes. The real page count depends on the results tables and figures, so check it once the whole report is in LaTeX.
