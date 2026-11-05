# 2026-11-05: data loader, training script, first arm A check

## Goal

Tuhin, working alone with Suraj's knowledge: pull Suraj's 2026-10-28 work, rebuild labels, build the data loader, go through the open decisions, then start week 2 with the model, training script and a short arm A check on the Mac.

## What changed (files and why)

- `pyproject.toml`, `uv.lock`: `torch` 2.15.0 (approved 2026-10-28) and `torchvision` 0.29.2 (Tuhin approved).
- `her2patch/data.py`, `tests/test_data.py`: loader. Central 896 px reduced to 448 px, values in [0, 1]; DAB, tissue, slide, loss weight; kept tiles only; flips and quarter turns on image and maps together. `case_balance` is `"sample"`, `"loss"` or `None` (val, test). Commit `70d1f9b`.
- `her2patch/models.py`: ResNet encoder (ImageNet normalization inside) and a U-Net style decoder: each encoder map at strides 8, 16, 32 projected to width 128, two upsamplings with skips, 56 by 56 prediction averaged to 14 by 14. Decoder 1.6M parameters. Frozen mode keeps encoder BatchNorm statistics. `masked_mse`: per tile over tissue squares, then weighted mean.
- `scripts/train.py`: arms A (fine-tuned) and B (frozen); val MSE as in `score_floors` plus patchiness error each epoch; best weights and val predictions to `runs/<name>/` (ignored by git). Test is not used.
- `tests/test_models.py`: 9 tests. `.gitignore`: `runs/`.
- `docs/project-brief.md`: loader, PyTorch, AWS credit, Tuhin's leanings, floor rule. Commits `3624809`, `fdd53a0`.

## Commands run and results

- Labels rebuilt: 21,151 kept, 21 dropped. `score_floors` matches the 2026-10-28 note (val MSE 0.0435 score floor, 0.0342 case mean, 0.0430 hematoxylin floor).
- Loader on real data: train 11,601, val 3,573, test 5,977 tiles; about 1,100 tiles/s with 8 workers. Test only loaded to check counts.
- `uv run python -m unittest`: 63 tests pass.
- `train --arm A --max-steps 300` (ResNet-50, 448 px, `"sample"`, seed 0, Mac GPU): 1.30 s/step, 389 s train, 109 s val; about 16 min per epoch on the Mac. Loss over 50 steps 0.042 at step 50, 0.013 at step 300. Val MSE 0.0405, of which wsi013 0.234 and every other case 0.001 to 0.003. Val patchiness error: strong share 0.059, island count 0.46, island size 6.6, Moran's I 0.25, proximity 0.112. One short run; not a result.
- **Negative predictions:** val predictions range from -2.4 to 3.4, and 34% of predicted squares are below 0, though real DAB is never negative (clipped at 0 in the labels). They also make false strong squares: 0.8% of squares on wsi002 (HER2 0) predict 0.2 or more. Likely cause: an unbounded output and very early training; not confirmed.

## Decisions made

Approved by Suraj (by phone with Tuhin): beating the floors is judged on patchiness error; MSE is reported alongside but is not the pass mark. We hope to beat them on both, and the report says where a model does not on MSE.

## Open questions

**For Suraj to confirm.** Tuhin's leanings, listed under "Open decisions" in the brief: equal sampling (overfitting risk sits on wsi005 and wsi007, 274 and 270 tiles, under either balance option; watch wsi005); AWS ($100 credit, another $100 on request); repeated seeds (test resampling can be added later from saved predictions); naming `A-resnet50-448-sample-s0`; keep the 448 versus 224 comparison unless time runs short.

**Also for Suraj, provisional model choices** (Tuhin, not approved): ResNet-50; the decoder above; AdamW, learning rate 1e-4, weight decay 1e-4, batch size 16; best epoch by val MSE. And the output range: softplus (Tuhin is trying it), ReLU, or clipping at evaluation only.

Floor rule, for Suraj to see again: Tuhin considered "both" after the call, then kept "middle". MSE is in the training loss either way; the case-mean floor is a hard MSE bar (0.0342, mostly wsi013); arm D may trade MSE for patchiness. Raise it if you want "both". Claude added a brief line that the week 4 check (within-case correlation) is unchanged; check that reading.

Still open from before: proximity and label details, tile edges, triage labels, `GLOSSARY.md`, `docs/adr/`.

## Next steps

1. Suraj pulls, reads this note, and confirms or changes the items above.
2. Compare the softplus output with this run on the same 300-step check.
3. Real arm A and B runs on AWS once Suraj agrees.
