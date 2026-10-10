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
- **Target**: the DAB channel from color deconvolution of the central 896 px of each 1024 px IHC tile (matching the 448 px H&E crop), averaged over 16 micron cells. The model output is this 14 by 14 grid, not a pixel map.
- **Models**: a fine-tuned ImageNet ResNet U-Net, a frozen ImageNet ResNet, and a frozen pathology ViT (UNI2-h, with Phikon-v2 as the fallback). Each gets a decoder of the same design and similar size. The best baseline encoder is then retrained with the patchiness loss. LoRA fine-tuning of a pathology model is a stretch goal.
- **Loss**: MSE plus a term on local Moran's I plus a term on local mean and variance. The weights are set on validation cases.
- **Evaluation**: held-out patchiness error is the headline. Models must also beat three floors: fold-mean DAB per HER2 score, true case-mean DAB, and DAB predicted from local hematoxylin density alone. The proximity score is our adaptation of the Kapil et al. score, not their exact definition.
- **Splits**: by case, never by tile. Folds are stratified by HER2 score.

## Open decisions

Suraj decides these. Ask before acting on any of them.

- 448 px versus 224 px input, tested on one fold. The 224 px arm runs at 1.0 micron per pixel so it keeps 14 cells.
- The official HER2match train, val, test split versus our own four folds.
- Which GPU, and where we run.
- File and experiment naming.

## Open definitions

For each of these, propose options and wait for a decision.

- Loss norm
- Window size
- Moran neighborhood
- Flat maps
- Strong staining threshold
- Island connectivity
- Proximity score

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

The `train`, `val` and `test` folders are the record's own split (6, 6 and 5 cases). Whether we use that split is still an open decision.

## Changes since the plan

Add a dated line here whenever something in the plan PDF stops being true.

- 2026-10-10: HER2match tiles and scores are downloaded and checked; see "Data on disk". Tile filenames carry the slide number and x, y, which answers the plan's "not yet checked" item on coordinates. Stitching maps across tiles is not tested yet.
- 2026-10-10: Tuhin has agreed to the project. The plan's "who does what" row and its one-person fallback are out of date.
- 2026-10-10: UNI2-h access is granted on Suraj's Hugging Face account, so the week 1 "UNI access requested" milestone is already met.
- 2026-10-10: The proposal now carries both Stanford emails, so the "SUNet IDs" row is closed.

## Working rules

1. Read the proposal, then look through the repo and report what is already there.
2. Give a short plan or review first. Start editing once told "go".
3. Splits, labels, metrics, losses and model choices change only with explicit approval.
4. Keep changes small and in separate steps. Announce any refactor, and ask before adding a dependency.
5. Report only results, numbers and citations that were actually run or read. If something was not run, say so.
6. After each step, say what you did, what you ran, what you saw, and what is next or unclear. Keep it short and plain.
