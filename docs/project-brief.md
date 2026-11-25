# Project brief

Stanford CS 230 final project, Suraj Godithi and Tuhin Chatterjee.

We predict a HER2 stain map from an H&E image of breast tumor tissue (virtual staining). HER2 staining is patchy, and the pattern of strong and weak regions matters. Most work only checks image quality. We ask whether predicted maps keep the spatial pattern, and whether a spatial loss helps.

## Sources, in reading order

1. [docs/CS230_proposal.pdf](CS230_proposal.pdf): the proposal. Read it end to end before any work.
2. [docs/CS 230 8-week plan (UNI2-h).pdf](<CS 230 8-week plan (UNI2-h).pdf>): orders the work week by week. It is a snapshot and partly out of date; "Changes since the plan" below wins where they differ.
3. This file: what the proposal leaves unsaid, what is still open, and how we work.

## Fixed design

These change only with explicit approval. If one looks wrong, say so and explain, and leave it as it is.

- **Data**: only the public HER2match dataset from Zenodo (17 cases, registered H&E and HER2 IHC tile pairs, CC BY-NC-SA 4.0). No restricted or lab data, no other datasets.
- **Target**: the DAB channel from color deconvolution of the central 896 px of each 1024 px IHC tile (matching the 448 px H&E crop), averaged over 16 micron squares. The stain vectors are the fixed Ruifrok and Johnston vectors, the same for all cases, and DAB is stored as plain optical density (log base 10). The model output is this 14 by 14 grid of squares, not a pixel map.
- **Tissue mask**: taken from the H&E image. A pixel is tissue if its optical density (mean of R, G and B, log base 10) is above 0.03. A square is tissue if at least half its pixels are; otherwise it is glass and is not scored. Tiles with fewer than 40 tissue squares are dropped.
- **Tumor**: no tumor versus non-tumor step. The target is the stain map over all tissue squares, and the report says so. A pretrained tumor detector is a backup plan only, if predictions do not look as expected.
- **Models**: a fine-tuned ImageNet ResNet U-Net, a frozen ImageNet ResNet, and a frozen pathology ViT (UNI2-h, with Phikon-v2 as the fallback). Each gets a decoder of the same design and similar size. Arm C loads UNI2-h with `timm`; its final token grid is resampled to the sizes of the ResNet's stride 8, 16 and 32 maps, so the shared decoder fits unchanged, and the report says these three inputs carry no extra multi-scale information. The frozen UNI2-h runs live on each batch, not from cached features (all decided 2026-11-10, from Tuhin's 2026-11-09 choices), and in 32-bit like the other arms; bf16 was considered for speed and not used (decided 2026-11-10). Arm C jobs run with a 20 hour cap (`--max-hours 20`), since an epoch takes about 53 minutes. The baselines (A, B and C) train with MSE only, as the control. The best baseline encoder is then retrained with the patchiness loss (arm D). LoRA fine-tuning of a pathology model is a stretch goal.
- **Training** (decided 2026-11-08, from Tuhin's 2026-11-05 proposals): ResNet-50 for the ResNet arms; the U-Net style decoder in `her2patch/models.py` (width 128); AdamW, learning rate 1e-4, weight decay 1e-4, batch size 16, 20 epochs. Cases are balanced by equal sampling (`case_balance="sample"`). The best epoch is the one with the lowest val MSE, for every arm, arm D included; arm D's warm-up epochs cannot be picked as best (decided 2026-11-10; `selection_value` in `scripts/train.py`, so patience also counts from the first epoch after warm-up). Val MSE is mostly wsi013, the one 3+ val case; the geometric mean of per-case MSE was checked and not adopted, since it trades wsi013 accuracy for the low cases and wins on no clear set of patchiness metrics (see `docs/sessions/2026-11-10-review-tuhin-branches.md`). The report shows per-case results and says the choice is driven by wsi013. Patchiness error is logged every epoch and reported at that epoch. Training stops early once val MSE has gone 5 epochs without a new best, but never before epoch 10, with 20 epochs as the cap (decided 2026-11-09: patience after the first full arm A run had its best at epoch 4; the minimum after arm A seed 1 stopped after epoch 6 with its best at epoch 1). The model output stays unbounded in training, and predictions are clipped at 0 before scoring, since real DAB is never below 0. Error bars come from repeated seeds, three per arm (seeds 0, 1 and 2, decided 2026-11-09); test-case resampling can be added later from saved predictions. The 448 versus 224 px comparison is run, and dropped only if time runs short. Runs are named arm, encoder, input size, case balance and seed, e.g. `A-resnet50-448-sample-s0`. Training runs on AWS in us-east-1, with $200 of credit and another $100 on request. The chosen machine is a g6.xlarge (one NVIDIA L4 with 24 GB, 4 vCPUs, $0.8048 an hour on EC2 from the AWS Pricing API, effective 2026-11-01). Our EC2 GPU quota is 0 (an increase was refused on 2026-11-08), so runs go through SageMaker training jobs on the same machine, ml.g6.xlarge, at $1.127 an hour, billed only while a job runs (decided 2026-11-09). Since 2026-11-24 runs also go on EC2, one g6.xlarge at a time beside the one SageMaker job (decided 2026-11-24): the EC2 quota for G instances is now 4 vCPUs, exactly one g6.xlarge, and the SageMaker quota for ml.g6.xlarge training jobs is 1. Both prices were re-checked on 2026-11-24 from the AWS Pricing API and are unchanged. A budget emails at 25, 50, 80 and 100% of $200 a month, counting usage before credits.
- **Loss**: MSE plus a term on local Moran's I plus a term on local mean and spread. The weights are set on validation cases. Options decided 2026-11-10, from Tuhin's proposals (`her2patch/losses.py`): each map's local Moran's I is divided by its own tile variance plus epsilon (`--moran-variance own`); the spread is the local SD, sqrt(variance + epsilon), in the same units as the local mean (`--spread sd`); windows are tissue-only, stop at the tile edge, and a square counts if its window holds at least 3 tissue squares (`--min-window 3`); arm D trains with MSE only for its first 2 epochs (`--warmup-epochs 2`). Two options added 2026-11-24 (Suraj, after the stage 1 check in `docs/sessions/2026-11-24-moran-loss-check.md`), defaults unchanged: `--moran-form global` makes the Moran term the L1 difference of each tile's global Moran's I (the metric's value per tile) in place of local Moran's I per square, since a map with no pattern scores well on the local form; `--loss-input clipped` computes the Moran and stats terms on the output clipped at 0, as scoring does, while MSE stays on the raw output. These are used together for the global grid below.
- **Arm D** (decided 2026-11-24, from Tuhin's proposals of 2026-11-23, PRs #5 and #6): the weights a and b are chosen by a grid on arm A at 448 px, one seed (0) per run, and then used on arm A and on arm C. Stage 1 changes one term at a time: a = 0.003, 0.01, 0.03 and 0.1 with b = 0, and b = 0.03, 0.1, 0.3 and 1 with a = 0. These eight runs are also the Moran-only and stats-only ablations. Stage 2 runs the best a with the best b, and that pair with each weight one step smaller. Every grid run, and the arm A baseline's seeds, are read as the mean over epochs 3 to 10 of each val number; best-epoch numbers are reported beside it but not used for the choice, and the best-epoch rule for checkpoints does not change. A run wins a patchiness metric if its error is below the baseline's mean by more than the baseline's seed SD on that metric. Arm A at 448 px gets a fourth seed (seed 3) for this baseline (decided 2026-11-24): its three seeds agree on Moran's I error to within 0.001 over epochs 3 to 10, while a single run's Moran's I error moves between about 0.15 and 0.25 from epoch to epoch, so their SD looked too small to judge a grid run against. The other arms keep three seeds. A run is out if its val MSE is more than 10% above the baseline's. The pick is the run with the most wins; ties go to the lower Moran's I error, then to the smaller weights. If no run wins a metric, arm D uses the gradient-matched weights (a = 0.0074, b = 0.107), and the report says the loss did not help on val. The chosen a and b then run on arm A with seeds 1 and 2 (seed 0 comes from the grid), and on arm C with seeds 0 and 1. The plain L1 control (a = 0, `--window 1 --min-window 1`) is run too. Every run's per-case table is reported. Run names: a run with the decided options keeps the name it has now, e.g. `DA-resnet50-448-sample-a0p01-b0p1-s0`; each option that differs adds a tag before the seed, in this order: `w<window>m<min-window>` (e.g. `w1m1` for the L1 control), `var`, `mreal`, `mglob`, `clip`, `wu<n>`, `selloss`. Global grid (decided 2026-11-24, Suraj, option C1 + C2): a = 0.003, 0.01, 0.03 and 0.1 with b = 0, `--moran-form global --loss-input clipped`, arm A at 448 px, seed 0 (e.g. `DA-resnet50-448-sample-a0p003-b0-mglob-clip-s0`), read with the same win rule and MSE guard against arm A's four seeds. If no run wins a metric, arm D stops at stage 1 and the report gives the negative result with its causes. A name must fit 47 characters.
- **Definitions** for the loss and metrics, decided 2026-10-10 (the three cutoffs on 2026-10-28, from train-case labels only):
  - Loss norm: L1 on the Moran's I term and on the local mean and variance term. The per-square term stays MSE.
  - Window size: 5 squares for local mean and variance, with 3 as a check.
  - Moran neighborhood: queen, row-standardized, over tissue squares only.
  - Flat maps: flatness is judged from the real map. A real map is flat if the standard deviation of its DAB over tissue squares is below 0.0075, about the 99th percentile for HER2 0 train tiles. Where the real map is flat the Moran term is dropped; elsewhere an epsilon of (0.0075/3)², about 6.3e-6, is added to the variance in the denominator, for real and predicted maps alike, so a constant map has Moran's I of 0.
  - Strong staining threshold: DAB of 0.2 or more, the same for all cases. It sits at the low point between the background and 3+ peaks of the train DAB histogram.
  - Islands: 8-neighbor connectivity over strong tissue squares, with a minimum size of 2 squares. Glass breaks an island, and islands stop at the tile edge. Per tile we take the island count and the mean island size, which is 0 when there are no islands.
  - Moran's I as a metric: one global value per tile, with the same neighborhood and epsilon. Tiles whose real map is flat are not scored.
  - Within-case correlation (decided 2026-11-10, from Tuhin's choices; the plan's week 4 go or no-go check, reported only, never used to pick epochs): Pearson's r between predicted and real DAB over all of a case's tissue squares pooled, then averaged over cases. Checks: Spearman's rho pooled the same way, and Pearson's r per tile averaged over the case's tiles. Every case is scored for the pooled values; only a real map with no variation at all (SD below 1e-6) would be left out, since the 0.0075 cutoff was set on tiles and at the case level would leave out 3 of the 6 val cases. The per-tile check skips tiles whose real map is flat. A constant prediction (SD below 1e-6) scores 0. The bar is the hematoxylin floor's mean within-case r; the two constant floors score 0.
  - Proximity score: the share of weak squares within 2 squares of a strong one, counting diagonals. Weak means any tissue square below the strong threshold. A tile with no strong squares scores 0. A tile whose real map has no weak squares is not scored; a predicted map with no weak squares scores 1. Radii of 1 and 3 are checks.
- **Evaluation**: held-out patchiness error is the headline. For each metric (strong area share, island count, island size, Moran's I, proximity) it is the absolute difference per tile between the predicted and the real map, averaged over tiles in a case, then over cases. Each metric is reported on its own; there is no combined score. Models must also beat three floors: train-mean DAB per HER2 score, true case-mean DAB, and DAB predicted from local hematoxylin density and the HER2 score. Beating the floors is judged on patchiness error; MSE against the floors is reported alongside but is not the pass mark, since the two score floors know the HER2 score and the models do not (decided 2026-11-05). We hope to beat the floors on both, and the report says plainly where a model does not beat them on MSE. Hematoxylin for that floor comes from the H&E tile by two-stain unmixing (the Ruifrok and Johnston hematoxylin and eosin vectors only, least squares, clipped at 0), averaged per square. A curve from each square's own hematoxylin to DAB is fit with 20 bins of equal size, pooled over all train cases with cases weighted equally. The floor is the HER2 score's train-mean DAB times that curve divided by the curve's mean, so the shape comes from all train cases and the level from the score. Checks: the same curve fit separately per score, and the pooled curve as it is (the proposal's "hematoxylin alone", which never reaches the strong cutoff). The models never see the HER2 score; only the two score floors use it. Metrics are computed per case, then averaged over cases. The proximity score is our adaptation of the Kapil et al. score, not their exact definition.
- **Augmentation**: flips and 90 degree rotations only, applied to the image and its maps together. No colour augmentation for now.
- **Splits**: by case, never by tile. We use the official HER2match split (6 train, 6 val and 5 test cases). The final model trains on train only, and the loss weights are set on val. Cases are weighted equally in training and in the metrics.

## Open decisions

Suraj decides these. Ask before acting on any of them.

- Tile edges: on the first baseline, compare error on the outer ring of squares with the interior, then decide whether the input or the tiling needs to change.
- Arm D's base and its second encoder were decided on 2026-11-24 (grid on arm A, then arm A and arm C); see "Arm D" under "Fixed design".
- For arm D's L1 control: which b it uses and how many seeds it gets.
- Arm D after stage 1 (2026-11-24): no stage 1 run wins any patchiness metric against arm A's four seeds. Whether stage 2 still runs (best a and best b by the tie-breaks) or arm D goes straight to the gradient-matched weights, and whether the Moran's I result below is looked into first. Looked into on 2026-11-24 (`docs/sessions/2026-11-24-moran-loss-check.md`): no bug. For a = 0.003 to 0.03 most of the rise comes from the clip at 0: the raw output on the low cases sinks below 0 on most squares, and raw Moran's I error is within arm A's seed range. At a = 0.1 the term itself pulls predicted Moran's I down, since it is lowest for a map with no pattern (a constant map beats every trained model on it). Suraj chose (2026-11-24) to change the term to each tile's global Moran's I and compute the pattern terms on the clipped output, then run a small grid; see "Loss" and "Arm D" under "Fixed design".
- Arm D after the global grid (2026-11-25, `docs/sessions/2026-11-25-global-moran-grid.md`): all four runs win Moran's I and all four are worse than arm A on island count by more than its seed SD. Which a goes forward (the decided tie-break picks a = 0.1, which is also worse on island size and proximity), whether stage 2 runs with the new term, and whether the arm C finals use it.

## Open definitions

For each of these, propose options and wait for a decision.

- The flat cutoff, the Moran epsilon and the strong cutoff were decided on 2026-10-28; see "Definitions" under "Fixed design".
- How a and b are set and how arm D runs are named were decided on 2026-11-24; see "Arm D" under "Fixed design".

## Data on disk

We both download the same Zenodo record, so our files are identical. Suraj downloaded and checked it on 2026-10-10.

- **Record**: HER2match dataset, <https://zenodo.org/records/15797050>, DOI 10.5281/zenodo.15797050, published 2025-07-09, CC BY-NC-SA 4.0.
- **Where**: `data/her2match/` in the repo. `data/` is in `.gitignore`, so nothing under it is committed and each of us downloads it.
- **Not downloaded**: the whole slides, `HE_slides.zip` (21.94 GB) and `IHC_slides.zip` (15.54 GB).

| File | Bytes | MD5 |
|---|---|---|
| `tiles.zip` | 7,448,464,343 | `bd476ae775fe2986972090c570abdeb7` |
| `HER2match_scores.csv` | 273 | `4ac9e1419990e8c17e793ed382d54ed0` |

To get the same files, from the repo root (on Linux use `md5sum` in place of `md5`):

```bash
mkdir -p data/her2match && cd data/her2match
curl -L -C - -o tiles.zip "https://zenodo.org/api/records/15797050/files/tiles.zip/content"
curl -L -o HER2match_scores.csv "https://zenodo.org/api/records/15797050/files/HER2match_scores.csv/content"
md5 tiles.zip HER2match_scores.csv
mkdir tiles && unzip -q tiles.zip -x '__MACOSX/*' -d tiles
```

Zenodo served about 0.7 MB/s per connection, so allow a few hours. `-C -` resumes a broken download.

After unzip you should see what Suraj saw:

- Layout `data/her2match/tiles/{HE,IHC}/{train,val,test}/wsiNNN_idN_xN_yN.jpg`, 14 GB with the zip kept.
- 21,172 H&E and 21,172 IHC tiles, every one paired by filename: train 11,610, val 3,582, test 5,980.
- 17 slides, none in more than one split. Tiles per slide range from 180 to 4,191.
- Every x and y in a filename is a multiple of 1024. One pair opened: both 1024 by 1024 px.
- Scores file: semicolon-delimited with a BOM, score column headed `HER score`, and one row says `train` where the others say `training`. Counts: 0 in 6 cases, 1+ in 4, 2+ in 3, 3+ in 4.

The `train`, `val` and `test` folders are the record's own split (6, 6 and 5 cases). We use that split, and every HER2 score appears in each of the three sets. Tiles do not overlap: positions are 1024 px apart and each tile is 1024 px wide.

## Code and labels

Code is in the `her2patch` package, with `scripts/` and `tests/` beside it. The environment is managed with uv (Python 3.11, numpy, Pillow and PyTorch, versions locked in `uv.lock`). From the repo root:

```bash
uv sync
uv run python -m unittest
uv run python -m scripts.build_labels
uv run python -m scripts.score_floors
```

`build_labels` writes one file per slide to `data/her2match/labels/` (34 MB, about two minutes on Suraj's Mac) with DAB, hematoxylin and tissue per square. It should report 21,172 tiles, 21,151 kept and 21 dropped. `score_floors` fits the floors on train and prints per-case MSE and the patchiness error per metric on train and val, in about 5 seconds; test is held back.

The data loader is `her2patch/data.py`. `make_loader` gives batches of H&E images (the central 896 px reduced to 448 px, values in [0, 1], not yet normalized for an encoder) with their DAB maps, tissue masks, slide numbers and loss weights, from kept tiles only. On train, flips and quarter turns are applied to the image and its maps together. `case_balance` is `"sample"` (draw a case uniformly, then a tile in it), `"loss"` (shuffle, and weight each tile by n / (k × n_case)) or `None` (fixed order, for val and test). `reduce=4` gives the 224 px arm. On Tuhin's Mac with 8 workers it reads about 1,100 tiles a second, about 11 seconds per train epoch.

The model is `her2patch/models.py` (ResNet encoder and the shared decoder) and training is `scripts/train.py`, which runs arm A (fine-tuned) or B (frozen) with the settings under "Training" and scores val after each epoch. Predictions are clipped at 0 before scoring. Each run writes `runs/<name>/` (ignored by git): `log.jsonl`, `best.pt` and `val_predictions.npz`. Test is not used. For example, `uv run python -m scripts.train --arm A --max-steps 300` is a short check. On Tuhin's Mac an arm A epoch took about 16 minutes.

On AWS, `scripts/sagemaker_launch.py` starts the same training as a SageMaker job, from committed code only, after `aws login --profile her2`: for example `uv run python -m scripts.sagemaker_launch --arm A --max-steps 300`. Inside the job, `scripts/sagemaker_entry.py` unpacks the H&E tiles, installs the `uv.lock` packages and runs `scripts.train` with 4 workers. Run files are copied to the S3 bucket while the job runs; the launcher prints the commands to follow the log, fetch the files and stop the job. Each job stops after 12 hours unless `--max-hours` says otherwise. Measured on 2026-11-09 (one 300-step arm A check): 0.34 s per step and 27 s of val scoring on ml.g6.xlarge, about 4.6 minutes per epoch, plus about 3.5 billed minutes of setup per job. Arm B (frozen) takes about 94 s of training per epoch, about 2 minutes per epoch with val scoring. Arm C (UNI2-h), and arm D on C, launch the same way (`--arm C`): the job gets only the name of the AWS secret `her2patch/hf-token`, which holds Suraj's read-only Hugging Face token, reads it at start, and downloads the weights from Hugging Face; the token is never in the code, the job settings or the logs. Measured on 2026-11-10 (one 300-step arm C check at 448 px): 3.34 s per step and 744 s of val scoring, about 53 minutes per epoch, so 10 epochs take about 8.8 hours and 20 epochs exceed the 12 hour cap.

The patchiness loss is `her2patch/losses.py`: MSE, plus a times the L1 difference in local Moran's I, plus b times the L1 difference in local mean and spread over a 5-square window, all over tissue squares, with the Moran term dropped on tiles whose real map is flat. How a and b are chosen is under "Arm D" in "Fixed design". Arm D is `scripts/train.py --arm D --base A --moran-weight a --stats-weight b` (also through the SageMaker launcher, for base arms A and B). Every run now logs each loss term on train and val, whatever its weights.

Within-case correlation is printed for the floors by `score_floors` and logged each epoch by `train.py` (`val_correlation`). `uv run python -m scripts.score_runs <run folders>` scores finished runs from their `val_predictions.npz`, next to the hematoxylin floor.

On EC2, `scripts/ec2_launch.py` starts one g6.xlarge (AWS's Deep Learning GPU image for Ubuntu 22.04) that trains a list of runs one after another, from committed code only: for example `uv run python -m scripts.ec2_launch --run "--arm D --base A --stats-weight 0.3" --max-hours 3`. Its startup script, `scripts/ec2_user_data.sh`, fetches the code and data from the S3 bucket, installs the `uv.lock` packages, copies each run to `s3://<bucket>/runs/<run name>-<UTC time>/` every 2 minutes (the SageMaker layout) and its own log to `s3://<bucket>/ec2/<instance id>.log`, then shuts down; the instance terminates on shutdown, and a timer set at boot shuts it down after `--max-hours` whatever happens. It uses the IAM role and instance profile `her2patch-ec2` (bucket and token secret only). Measured on 2026-11-24 (the same 300-step arm D check as on SageMaker): 102 s for 300 steps and 27 s of val scoring, as on SageMaker, and about 1 minute of setup.

Each run also writes `config.json` (every argument and the commit), and training refuses a folder that already holds a `log.jsonl`. `uv run python -m scripts.summarize_runs runs/*/*` prints every run and arm at the best epoch and as the mean of epochs 3 to 10, next to the floors. `scripts.predict` writes a run's predictions for any split from `best.pt`, and `scripts.score_predictions` scores them per case next to the floors; both refuse test unless `--final` is passed. `scripts.measure_loss_terms` prints each loss term's value and gradient size on saved predictions.

## Changes since the plan

Add a dated line here whenever something in the plan PDF stops being true.

- 2026-10-10: HER2match tiles and scores are downloaded and checked; see "Data on disk". Tile filenames carry the slide number and x, y, which answers the plan's "not yet checked" item on coordinates. Stitching maps across tiles is not tested yet.
- 2026-10-10: Tuhin has agreed to the project. The plan's "who does what" row and its one-person fallback are out of date.
- 2026-10-10: UNI2-h access is granted on Suraj's Hugging Face account, so the week 1 "UNI access requested" milestone is already met.
- 2026-10-10: The proposal now carries both Stanford emails, so the "SUNet IDs" row is closed.
- 2026-10-10: The plan's four folds are replaced by the official HER2match split, so the fold-mean floor is now a train-mean floor.
- 2026-10-10: The seven definitions the plan lists as open are decided; see "Definitions" under "Fixed design". For flat maps we chose a third option the plan does not list.
- 2026-10-10: The week 1 labels are built; see "Code and labels". The plan's "make the folds" step is dropped. The three floors and the data loader are still to do.
- 2026-10-28: The flat cutoff, the Moran epsilon and the strong staining cutoff are decided; see "Definitions" under "Fixed design".
- 2026-10-28: The three floors are built and scored on val with MSE; see "Code and labels". The hematoxylin floor details and augmentation are decided. The hematoxylin floor now takes its level from the HER2 score, not from hematoxylin alone as the proposal says. PyTorch is approved for the data loader but not added yet. The loader is still to do.
- 2026-10-28: The patchiness metrics are built and the floors are scored with them on train and val; the rules for edge cases are under "Definitions".
- 2026-11-05: PyTorch is added and the data loader is built; see "Code and labels". With the floors, this finishes week 1. How cases are balanced in training is still open, so the loader supports both options.
- 2026-11-05: Beating the floors is judged on patchiness error, with MSE reported alongside; see "Evaluation" under "Fixed design". The plan's week 4 go or no-go check uses within-case correlation, which this does not change.
- 2026-11-05: We have $100 of AWS credit for GPUs, with another $100 available on request. The plan's GPU row is still open; see "Open decisions".
- 2026-11-08: Tuhin's training proposals are decided: equal sampling, repeated seeds, run naming, AWS, the 448 versus 224 px comparison, ResNet-50, the decoder and optimizer settings, best epoch by val MSE, and predictions clipped at 0 before scoring. See "Training" under "Fixed design".
- 2026-11-08: The plan's GPU row is closed: AWS g6.xlarge in us-east-1. Credit is now $200, with another $100 on request.
- 2026-11-09: AWS refused the EC2 GPU quota increase, so training runs as SageMaker training jobs on ml.g6.xlarge; see "Training" and "Code and labels". An appeal is drafted but not yet known to be sent.
- 2026-11-09: Early stopping with a patience of 5 epochs on val MSE is added, never before epoch 10; see "Training". The first full arm A run (seed 0) ran all 20 epochs without it; arm B seed 0 and arm A seeds 1 and 2 ran with patience but no minimum.
- 2026-11-09: Arms A and B (ResNet-50, 448 px, equal sampling) are trained with three seeds each and scored on val; see the session note `docs/sessions/2026-11-09-arms-a-b-runs.md`. Test is still held back.
- 2026-11-10: The patchiness loss and arm D are built, with unit tests including a gradient check (the plan's week 5 code). Its open options are under "Open definitions"; a and b are not set yet, and arm D has not been trained.
- 2026-11-10: Within-case correlation is built and scored for the floors; see "Open definitions". The six finished A and B runs are not scored yet. The plan's go or no-go check against the case-mean floor becomes a check against the hematoxylin floor, since the case-mean floor scores 0.
- 2026-11-10: Tuhin's `uni2h-arm` and `patchiness-loss` branches are merged into `main`. Suraj confirmed the arm C choices, the loss options and the within-case correlation definitions, and kept the best epoch on val MSE; see "Fixed design". Within-case r on val: arm A 0.250 ± 0.025, arm B 0.296 ± 0.012, hematoxylin floor 0.236, so both pass the go or no-go check, through wsi013 only. See `docs/sessions/2026-11-10-review-tuhin-branches.md`.
- 2026-11-10: The SageMaker launcher runs arm C, using a Hugging Face token kept in AWS Secrets Manager; see "Code and labels". A 300-step check ran on 2026-11-10; a full run does not fit the 12 hour cap, so arm C runs in 32-bit with a 20 hour cap, three seeds at 448 px, one after another (started 2026-11-10).
- 2026-11-11: Arm C seed 0 stopped early after epoch 10; best val MSE 0.0180 at epoch 4, about 8.8 billed hours ($9.90). Seed 1 is running. Whether to run seed 2 is decided after seed 1, to keep budget for arm D (Suraj, 2026-11-11); the fixed design still says three seeds per arm until then.
- 2026-11-11: Arm C seed 1 stopped early after epoch 12; best val MSE 0.0185 at epoch 7, about 11 billed hours ($12.42). Seed 2 and arm D's base are not decided yet. Every run so far is listed in `docs/sessions/2026-11-11-arm-c-seed-0-and-run-summary.md`.
- 2026-11-10: The 224 px runs for arms A and B are done, three seeds each, and scored on val; see `docs/sessions/2026-11-10-review-tuhin-branches.md`. Arm A is worse at 224 px on every measure; arm B is about the same. Test is still held back.
- 2026-11-24: EC2 is in use: one g6.xlarge beside the one SageMaker job, so two runs train at once; see "Training" and "Code and labels". The plan's EC2 queue (plan 006) is replaced by `scripts/ec2_launch.py`.
- 2026-11-24: Tuhin's plans 003 to 005 and Suraj's plans 001 and 002 are merged; see "Code and labels". Test is still held back.
- 2026-11-24: Arm D is decided: a grid on arm A picks a and b by a win count over epochs 3 to 10 with a 10% MSE guard, then arm A gets two more seeds and arm C gets two; run names add tags for options that are not the defaults. See "Arm D" under "Fixed design". A 300-step arm D check passed on SageMaker (0.35 s per step), and stage 1 of the grid started the same day.
- 2026-11-24: Stage 1 of the grid (8 runs, 4 on SageMaker and 4 on EC2 in parallel) and arm A seed 3 are done. Seed 3's val MSE over epochs 3 to 10 is 0.0421 (seeds 0 to 2: 0.0352 to 0.0366), and with it arm A's Moran's I SD is 0.0032, not 0.0005. Against the four seeds no run wins any metric and none is out on MSE; against three seeds a = 0.003 would win strong share only. Moran's I error rises with the Moran weight (0.180 for arm A, then 0.193, 0.204, 0.219, 0.250 for a = 0.003 to 0.1), and every b-only run is also worse than arm A on it. How arm D continues is open; see "Open decisions" and `docs/sessions/2026-11-24-merge-tuhin-prs-plans-001-002.md`.
- 2026-11-24: The Moran's I rise is explained (the clip at 0 for a ≤ 0.03, the local term's preference for less pattern at a = 0.1; `docs/sessions/2026-11-24-moran-loss-check.md`). The loss gets a global Moran's I form and a clipped input for its pattern terms, and a four-run global grid on arm A follows; see "Loss" and "Arm D".
- 2026-11-25: The global grid is done (a = 0.003 to 0.1, b = 0, `--moran-form global --loss-input clipped`). Over epochs 3 to 10 Moran's I error is 0.170, 0.168, 0.160 and 0.152 against arm A's 0.180 ± 0.003, so every run wins Moran's I; island count is 0.44 to 0.49 against 0.41 ± 0.02. None is out on MSE. About $3.50 billed. See `docs/sessions/2026-11-25-global-moran-grid.md`.

## Working rules

1. Read the proposal, then look through the repo and report what is already there.
2. Give a short plan or review first. Start editing once told "go".
3. Splits, labels, metrics, losses and model choices change only with explicit approval.
4. Keep changes small and in separate steps. Announce any refactor, and ask before adding a dependency.
5. Report only results, numbers and citations that were actually run or read. If something was not run, say so.
6. After each step, say what you did, what you ran, what you saw, and what is next or unclear. Keep it short and plain.
