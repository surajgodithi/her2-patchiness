# 2026-11-05: data loader, floor rule, Tuhin's leanings for Suraj

## Goal

Tuhin, working alone with Suraj's knowledge: pull Suraj's 2026-10-28 work, rebuild labels, build the PyTorch data loader, and go through the open decisions.

## What changed (files and why)

- `pyproject.toml`, `uv.lock`: `torch` 2.15.0 added (approved 2026-10-28). `torchvision` not added. Commit `70d1f9b`.
- `her2patch/data.py`: new. H&E tile (central 896 px reduced by 2 to 448 px, values in [0, 1], not normalized) with its DAB map, tissue mask, slide, loss weight; kept tiles only; flips and quarter turns applied to image and maps together. `make_loader` takes `case_balance`: `"sample"`, `"loss"` or `None` (val and test). `reduce=4` gives the 224 px arm. Commit `70d1f9b`.
- `tests/test_data.py`: new, 14 tests. Commit `70d1f9b`.
- `docs/project-brief.md`: loader and PyTorch in "Code and labels"; AWS credit; Tuhin's leanings under "Open decisions"; floor rule in "Evaluation". Commits `3624809`, `fdd53a0`.

## Commands run and results

- `git pull`: Suraj's five 2026-10-28 commits.
- `build_labels` on Tuhin's Mac: 21,172 tiles, 21,151 kept, 21 dropped, 3 min 11 s, 34 MB.
- `score_floors`: val MSE and patchiness errors match the 2026-10-28 note (e.g. MSE 0.0435 score floor, 0.0342 case mean, 0.0430 hematoxylin floor).
- `uv run python -m unittest`: 54 tests pass (40 old, 14 new).
- Loader on real data: train 11,601 tiles (6 cases), val 3,573 (6), test 5,977 (5); batches 32×3×448×448 with 14×14 maps. `"sample"` drew 51 to 67 tiles per train case over 352 draws; `"loss"` weights 0.46 (wsi021) to 7.16 (wsi005). About 1,100 tiles/s with 8 workers, about 11 s per train epoch. One early check had first batches of up to 49 s, probably from several loaders' workers running at once; a clean rerun started in 0.3 s. Not investigated further.
- Test split loaded only to check counts and shapes; nothing scored on test.
- Not run: any model, training script, `torchvision`.

## Decisions made

Approved by Suraj (by phone with Tuhin):

- Beating the floors is judged on patchiness error; MSE is reported alongside but is not the pass mark. We hope to beat the floors on both, and the report says where a model does not on MSE.

## Open questions

**For Suraj to confirm.** Tuhin's leanings, not yet agreed with Suraj; they are listed under "Open decisions" in the brief:

- Case balance in training: equal sampling (`"sample"`). Overfitting risk falls on wsi005 and wsi007 (274 and 270 tiles; others 2,122 to 4,190). The risk comes from equal case weight under either option, not from sampling itself. wsi005 matters most; watch arm A's train versus val error there.
- GPU: AWS, with $100 of credit and another $100 on request.
- Error bars: repeated seeds. Test case resampling can be added later if per-case test predictions are saved.
- Experiment naming: arm, encoder, input size, balance, seed, e.g. `A-resnet50-448-sample-s0`.
- 448 versus 224 px: keep the comparison as the plan has it; drop it if time runs short.

Also: Claude added a line to the brief that the plan's week 4 go or no-go check (within-case correlation) is unchanged by the floor rule; Suraj should check that reading. Still open from before: proximity and label details, tile edges, triage labels, `GLOSSARY.md`, `docs/adr/`.

## Next steps

1. Suraj pulls, reads this note, and confirms or changes the leanings above.
2. Week 2: training script with the encoder as a config option, saving per-case predictions; arm A (fine-tuned ResNet U-Net). Needs `torchvision`, a new dependency, so ask first.
3. Local Moran's I and the patchiness loss (week 5 in the plan).
