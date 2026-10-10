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

## Changes since the plan

Add a dated line here whenever something in the plan PDF stops being true.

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
