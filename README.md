# Does Spatially Aware Training Preserve HER2 Patchiness in H&E-to-HER2 Prediction?

**Suraj Godithi and Tuhin Chatterjee** · Stanford CS 230 (Deep Learning) final project, December 2026

HER2 staining in breast tumors is patchy, and the pattern of strong and weak regions matters (for example, for the bystander effect of antibody-drug conjugates). Published H&E-to-HER2 models are mostly judged on image quality. We ask two questions:

1. Do predicted HER2 maps keep the **spatial pattern** of staining, not just its average level?
2. Does a **spatial loss** (a Moran's I term added to MSE) help them keep it?

From an H&E tile, an encoder with a convolutional decoder predicts a 14 × 14 map of HER2 (DAB) optical density on 16 micron squares. We train four arms on the public HER2match dataset, score them with five patchiness metrics, and compare them with three simple floors, per case.

**Short answer:** on validation, the Moran's I loss lowered Moran's I error and left the other patchiness metrics within seed variation. On the five held-out test cases, scored once, it did not beat the baselines on most metrics, no model beat any floor on MSE, and the result is dominated by one HER2-0 case and one 3+ case. Frozen UNI2-h was the strongest encoder on validation and test.

## Contents

- [Method in brief](#method-in-brief)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Reproducing the results](#reproducing-the-results)
- [Training on AWS](#training-on-aws)
- [Limitations](#limitations)
- [Citation, data licence and acknowledgements](#citation-data-licence-and-acknowledgements)

## Method in brief

**Data.** [HER2match](https://zenodo.org/records/15797050) (Klöckner et al., 2025; CC BY-NC-SA 4.0): 17 breast cancer cases, each section stained with H&E and then HER2 IHC, tiled into 21,172 registered 1024 × 1024 pairs at 0.25 µm per pixel, with a pathologist HER2 score per case (0 in 6 cases, 1+ in 4, 2+ in 3, 3+ in 4). We use the dataset's official split by case: 6 train, 6 validation and 5 test cases (11,610, 3,582 and 5,980 tiles). No other data is used.

**Target.** The central 896 px of each IHC tile is unmixed with the fixed Ruifrok–Johnston stain vectors, and its DAB optical density is averaged over 64 px (16 µm) squares, giving a 14 × 14 map. A pixel is tissue if its H&E optical density is above 0.03, a square is tissue if at least half its pixels are, and tiles with fewer than 40 tissue squares are dropped (21,151 kept). Glass squares are never scored. The matching H&E crop is reduced to 448 px (or 224 px).

**Models.** Every arm shares one U-Net style decoder (width 128) on feature maps at strides 8, 16 and 32.

| Arm | Encoder | Trainable parameters | Loss |
|---|---|---|---|
| A | ImageNet ResNet-50, fine-tuned | 25.1 M | MSE |
| B | ImageNet ResNet-50, frozen | 1.6 M (decoder) | MSE |
| C | [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h) pathology ViT, frozen; its token grid is resampled to the three map sizes | 1.8 M (decoder) | MSE |
| D | Arm A's or arm C's setup | as its base | MSE + Moran's I term |

**Training.** AdamW, learning rate 1e-4, weight decay 1e-4, batch size 16, at most 20 epochs, cases sampled equally, flips and 90° rotations only. Training stops after 5 epochs without a new best validation MSE, never before epoch 10, and keeps the best-MSE checkpoint. Predictions are clipped at 0 before scoring. The models never see the HER2 score.

**Patchiness loss (arm D).** `MSE(ŷ, y) + a · |I(ŷ⁺) − I(y)| + b · S(ŷ⁺, y)`, where `I` is each tile's global Moran's I over its tissue squares (queen neighbours, row-standardised), `ŷ⁺` is the output clipped at 0, and `S` compares local mean and spread in a 5 × 5 window. The Moran term is dropped on tiles whose real map is flat. The first two epochs are MSE only. The final setting is **a = 0.01, b = 0**, chosen by a grid on arm A against arm A's four seeds. A first version that compared local Moran's I square by square made Moran's I error worse; the report explains why.

**Metrics.** Five patchiness metrics per tile, each scored as the absolute difference between predicted and real maps, averaged over tiles in a case and then over cases:

- strong-area share (DAB ≥ 0.2),
- island count and mean island size (8-connected strong squares, at least 2),
- global Moran's I,
- proximity: the share of weak squares within 2 squares of a strong one (adapted from Kapil et al., 2024).

We also report MSE and within-case Pearson's r.

**Floors.** Three simple baselines that every model must beat:

- the train-mean DAB per HER2 score,
- the true case-mean DAB,
- a hematoxylin-density curve scaled to the score's train mean.

The two score floors know the HER2 score, which the models never see.

**Controls**, scored from saved predictions with no training:

- shuffled labels (each prediction against another tile of the same case),
- strong cutoffs of 0.15 and 0.25,
- the rank order of cases against their pathologist HER2 score.

## Results

All numbers are at each run's best epoch, mean ± SD over seeds (A: 4 seeds, B: 3, C: 2, D on A: 3, D on C: 2), at 448 px. Patchiness columns are errors, so lower is better; higher is better for r.

**Validation (6 cases)**

| | MSE | Strong | Islands | Isl. size | Moran | Prox. | r |
|---|---|---|---|---|---|---|---|
| A, fine-tuned ResNet-50 | 0.0233 ± 0.0071 | 0.036 ± 0.012 | 0.429 ± 0.092 | 5.04 ± 0.74 | 0.177 ± 0.012 | 0.091 ± 0.028 | 0.249 ± 0.021 |
| B, frozen ResNet-50 | 0.0281 ± 0.0014 | 0.048 ± 0.002 | 0.587 ± 0.080 | 5.73 ± 0.10 | 0.175 ± 0.001 | 0.119 ± 0.017 | 0.296 ± 0.012 |
| C, frozen UNI2-h | 0.0183 ± 0.0004 | 0.031 ± 0.004 | 0.392 ± 0.034 | 4.66 ± 0.30 | 0.170 ± 0.027 | 0.065 ± 0.005 | 0.309 ± 0.018 |
| D on A | 0.0281 ± 0.0006 | 0.045 ± 0.003 | 0.447 ± 0.140 | 5.51 ± 0.60 | 0.173 ± 0.014 | 0.100 ± 0.023 | 0.235 ± 0.077 |
| D on C | **0.0166** ± 0.0001 | **0.030** ± 0.002 | 0.422 ± 0.022 | **4.58** ± 0.06 | **0.146** ± 0.009 | 0.067 ± 0.003 | **0.352** ± 0.011 |
| Floor: train mean per score | 0.0435 | 0.079 | 0.443 | 8.36 | 0.425 | 0.137 | 0 |
| Floor: true case mean | 0.0342 | 0.088 | **0.289** | 23.38 | 0.425 | 0.034 | 0 |
| Floor: hematoxylin × score | 0.0430 | 0.037 | 0.354 | 7.86 | 0.243 | **0.033** | 0.236 |

**Test (5 cases, scored once after every model was frozen)**

| | MSE | Strong | Islands | Isl. size | Moran | Prox. | r |
|---|---|---|---|---|---|---|---|
| A | 0.0710 ± 0.0081 | 0.149 ± 0.020 | 1.142 ± 0.162 | 20.17 ± 1.64 | 0.205 ± 0.005 | 0.284 ± 0.040 | 0.249 ± 0.017 |
| B | 0.1124 ± 0.0085 | 0.220 ± 0.007 | 1.385 ± 0.110 | 29.57 ± 1.09 | 0.221 ± 0.015 | 0.386 ± 0.020 | **0.279** ± 0.006 |
| C | 0.0549 ± 0.0084 | 0.104 ± 0.019 | 0.984 ± 0.228 | 11.62 ± 1.76 | 0.182 ± 0.017 | 0.214 ± 0.037 | 0.209 ± 0.021 |
| D on A | 0.1163 ± 0.0892 | 0.176 ± 0.092 | 0.961 ± 0.162 | 26.30 ± 15.53 | 0.211 ± 0.014 | 0.280 ± 0.102 | 0.258 ± 0.031 |
| D on C | 0.0575 ± 0.0039 | 0.115 ± 0.009 | 1.098 ± 0.088 | 13.00 ± 0.93 | **0.169** ± 0.004 | 0.240 ± 0.022 | 0.231 ± 0.005 |
| Floor: train mean per score | 0.0410 | **0.058** | 0.353 | **5.68** | 0.429 | 0.105 | 0 |
| Floor: true case mean | 0.0385 | 0.143 | **0.312** | 26.13 | 0.429 | 0.103 | 0 |
| Floor: hematoxylin × score | **0.0348** | 0.074 | 0.387 | 10.83 | 0.278 | **0.097** | 0.117 |

What the tables say:

- **Validation.** Arm C and D on C have the lowest MSE, and every arm beats the floors on MSE. Averaged over epochs 3 to 10, a steadier readout than the best epoch, the Moran term lowers Moran's I error on both encoders: from 0.180 to 0.165 on A, and from 0.176 to 0.154 on C. The other four metrics stay within the base arm's seed SD.
- **Test.** No model beats any floor on MSE, and every floor beats every model on island count. The models do beat the floors on Moran's I error. Arm D did not reliably beat its base arm.
- **Two cases dominate.** On test, the ResNet arms over-stain wsi016, a HER2-0 slide: its MSE is 0.324 for arm B against 0.007 for arm C. Within-case r is driven by wsi009, the only 3+ test case. On validation, wsi013, the only 3+ validation case, accounts for most of the patchiness error.
- **A possible cause, after the fact.** wsi016's H&E is darker than every training case, and the darkest training slide is also the main strongly stained one. So the ResNets may have learned that dark H&E means HER2. Arm C's predictions do not follow hematoxylin on that slide. We did not test this further.
- **Controls.** Every model scores better against its own tile than against a shuffled tile of the same case, on validation and on test (one tiny exception on test). The order C < A < B on strong-share error holds at cutoffs of 0.15, 0.2 and 0.25.

Raw test output is in [`results/test_scores.txt`](results/test_scores.txt) and [`results/test_controls.txt`](results/test_controls.txt).

### Figures

| | |
|---|---|
| ![Validation examples](figures/examples.png) | ![Validation curves](figures/val_curves.png) |
| Validation tiles: H&E, IHC, the real DAB map and predictions of arms A, C, D on A and D on C. | Validation MSE and Moran's I error per epoch, base arms against arm D. |
| ![Test per case](figures/test_cases.png) | ![Moran grid](figures/moran_grid.png) |
| Test MSE per case, and mean predicted DAB against mean H&E hematoxylin per test case. | The Moran-weight grid, local against global term, against arm A's mean ± SD. |

[`figures/wsi013_share.png`](figures/wsi013_share.png) splits each arm's validation error into the part from wsi013 and the part from the other five cases.

## Repository layout

```
her2patch/          the package
  labels.py           DAB and hematoxylin unmixing, tissue mask, 14 x 14 targets
  cases.py            case list, HER2 scores, splits
  data.py             PyTorch data loader (case-balanced sampling, flips and rotations)
  models.py           ResNet-50 and UNI2-h encoders with the shared decoder
  losses.py           the patchiness loss (local or global Moran's I, local mean and spread)
  metrics.py          the five patchiness metrics and within-case correlation
  floors.py           the three floors
  controls.py         shuffled-label, threshold and pathologist-order controls
scripts/            command-line entry points (run with `uv run python -m scripts.<name>`)
  build_labels.py     build targets and masks for every tile
  score_floors.py     fit the floors on train, score them on train and val
  train.py            train one arm (A, B, C or D) and score val every epoch
  summarize_runs.py   every run at its best epoch and as the mean of epochs 3 to 10
  score_runs.py       within-case correlation from saved val predictions
  predict.py          predict any split from a run's best.pt (test only with --final)
  score_predictions.py  score saved predictions per case next to the floors
  score_controls.py   the three controls from saved predictions
  measure_loss_terms.py  each loss term's value and gradient size
  report_figures.py   the report's figures
  sagemaker_launch.py, sagemaker_entry.py   run training as a SageMaker job
  ec2_launch.py, ec2_user_data.sh           run a queue of runs on one EC2 GPU instance
tests/              unit tests (190, about 6 seconds)
results/            the one test scoring, as printed
figures/            the report's figures
report/             early LaTeX draft of the report (template, Dataset and Methods)
plans/              the plan to the final report and the code plans it produced
```

## Setup

You need Python 3.11 and [uv](https://docs.astral.sh/uv/). The dependencies are numpy, Pillow, PyTorch, torchvision and timm, with versions locked in `uv.lock`.

```bash
uv sync
```

```bash
uv run python -m unittest
```

### Data

The data is not in the repo (`data/` is git-ignored). Download the tiles (about 7.4 GB) and the scores from Zenodo into `data/her2match/`:

```bash
mkdir -p data/her2match && cd data/her2match
curl -L -C - -o tiles.zip "https://zenodo.org/api/records/15797050/files/tiles.zip/content"
curl -L -o HER2match_scores.csv "https://zenodo.org/api/records/15797050/files/HER2match_scores.csv/content"
md5 tiles.zip HER2match_scores.csv   # md5sum on Linux
mkdir tiles && unzip -q tiles.zip -x '__MACOSX/*' -d tiles
```

The MD5 sums should be `bd476ae775fe2986972090c570abdeb7` (tiles.zip) and `4ac9e1419990e8c17e793ed382d54ed0` (scores). The whole-slide images are not needed. Zenodo serves about 0.7 MB/s per connection, so allow a few hours; `-C -` resumes a broken download.

### UNI2-h (arm C only)

UNI2-h is gated on Hugging Face. Request access on its [model card](https://huggingface.co/MahmoodLab/UNI2-h), then set `HF_TOKEN` to a read token before training or predicting with arm C. Arms A and B use torchvision's ImageNet ResNet-50 and need no token.

## Reproducing the results

Run every command from the repo root.

**1. Build the labels.** This writes one file per slide to `data/her2match/labels/` and takes about two minutes on a laptop. It should report 21,172 tiles, 21,151 kept and 21 dropped.

```bash
uv run python -m scripts.build_labels
```

**2. Score the floors** on train and val (about 5 seconds):

```bash
uv run python -m scripts.score_floors
```

**3. Train.** Each run writes `runs/<name>/` with `log.jsonl` (per-epoch train and val numbers), `config.json` (every argument and the commit), `best.pt` and `val_predictions.npz`. A short check:

```bash
uv run python -m scripts.train --arm A --max-steps 300
```

The baselines, one seed each (we used seeds 0 to 3 for A at 448 px, 0 to 2 for B, 0 and 1 for C):

```bash
uv run python -m scripts.train --arm A --seed 0
```

```bash
uv run python -m scripts.train --arm B --seed 0
```

```bash
uv run python -m scripts.train --arm C --seed 0
```

Add `--size 224` for the 224 px comparison. The final arm D setting, on arm A or arm C:

```bash
uv run python -m scripts.train --arm D --base A --moran-weight 0.01 --stats-weight 0 --moran-form global --loss-input clipped --seed 1
```

Run names follow `arm-encoder-size-balance-seed`, for example `A-resnet50-448-sample-s0`. Arm D runs add the base, the weights and a tag for each non-default option: `DA-resnet50-448-sample-a0p01-b0-mglob-clip-s1`.

**4. Summarise and score.** The first command prints every run at its best epoch and as the mean of epochs 3 to 10, next to the floors. The second scores saved predictions per case. The third runs the three controls.

```bash
uv run python -m scripts.summarize_runs runs/*/*
```

```bash
uv run python -m scripts.score_predictions --split val runs/*/*/val_predictions.npz
```

```bash
uv run python -m scripts.score_controls --split val runs/*/*/val_predictions.npz
```

Use `runs/*` in place of `runs/*/*` if your runs sit directly under `runs/`. Runs fetched from AWS land one level deeper.

**5. Test.** Test is held back by design: `predict`, `score_predictions` and `score_controls` refuse `--split test` unless `--final` is passed. We passed it once, after every model was frozen (2026-12-01).

```bash
uv run python -m scripts.predict runs/<run> --arm A --split test --final
```

```bash
uv run python -m scripts.score_predictions --split test --final runs/*/*/predictions_test.npz
```

`--arm` is the base arm, so an arm D run on A passes `--arm A`. Arm C needs `HF_TOKEN` and, in practice, a GPU.

**6. Figures.** matplotlib is pulled in for this command only:

```bash
uv run --with matplotlib python -m scripts.report_figures --out figures
```

## Training on AWS

All reported runs trained on one NVIDIA L4 (g6.xlarge in us-east-1). An arm A epoch took about 4.6 minutes, arm B about 2 minutes and arm C about 53 minutes, at 448 px. Two launchers ship committed code only and copy run files to an S3 bucket while they train:

- `scripts/sagemaker_launch.py` runs one training job, for example `uv run python -m scripts.sagemaker_launch --arm A --max-steps 300`.
- `scripts/ec2_launch.py` starts one instance that trains a queue of runs, or predicts from finished ones (`--predict`), and then terminates itself. A timer set at boot caps its life with `--max-hours`.

Arm C jobs get only the name of an AWS Secrets Manager secret holding the Hugging Face token, never the token itself. The bucket, role and secret are our own; to reuse the launchers you would point them at yours. See the docstrings at the top of each script.

## Limitations

- **Small data.** There are 17 cases, and strong staining is in very few of them: one 3+ case in validation (wsi013) and one in test (wsi009) carry most of the patchiness error.
- **Few seeds.** Two to four seeds per arm. Several test differences are inside seed spread.
- **DAB is a stain proxy**, not calibrated HER2 concentration. The target covers all tissue, with no tumour versus non-tumour step.
- **No stain normalisation or colour augmentation.** This may explain the over-staining of the dark HER2-0 test slide.
- **The final loss weight was chosen after seeing the grid.** We set aside the preset tie-break rule, which picked a = 0.1, because that weight was worse than arm A on island count, island size and proximity. Combining the Moran term with the local-statistics term (b > 0) was not run.
- **Validation is a poor guide.** Best-epoch validation numbers flatter every arm, since validation MSE is noisy and mostly wsi013. The report gives both the best epoch and the mean of epochs 3 to 10.

## Citation, data licence and acknowledgements

If you use this code, please cite the report:

```bibtex
@misc{godithi2026her2patchiness,
  title  = {Does Spatially Aware Training Preserve {HER2} Patchiness in {H\&E}-to-{HER2} Prediction?},
  author = {Godithi, Suraj and Chatterjee, Tuhin},
  year   = {2026},
  note   = {Stanford CS 230 final project},
  url    = {https://github.com/surajgodithi/her2-patchiness}
}
```

**Data.** HER2match is by Klöckner et al. and is licensed CC BY-NC-SA 4.0 (Zenodo, doi:[10.5281/zenodo.15797050](https://doi.org/10.5281/zenodo.15797050)). It is not redistributed here, and any use of it must follow that licence. **UNI2-h** is by the Mahmood Lab and is used under its own terms on Hugging Face.

**Contributions.** We planned the project and made every decision together.

- Suraj Godithi built the DAB labels, tissue masks, floors, patchiness metrics and controls; added the global Moran form and the clipped input to the loss; and ran every training job on AWS.
- Tuhin Chatterjee built the data loader, the ResNet model and training script, the UNI2-h arm, the first patchiness loss with arm D, and within-case correlation; added run-settings logging and loss-term measurement; proposed how a and b were chosen and how arm D runs are named; and drafted the report.

**AI disclosure.** We used Claude Code in this repository for coding, debugging and documentation, including this README. Every number comes from the repository's logs and result files.
