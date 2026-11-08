# 2026-11-08: pull Tuhin's work, decide training settings, start AWS

## Goal

Pull Tuhin's 2026-11-05 work, report it to Suraj, settle the training settings, and get ready to run arms A and B on AWS.

## What changed (files and why)

- Pulled six commits from `origin/main` (`70d1f9b` to `5a4d4a5`), fast-forward: loader, ResNet model, training script, tests, torch and torchvision, brief and session note. Labels, metrics, floors and splits were untouched.
- `docs/project-brief.md`: new "Training" bullet under "Fixed design" with the decisions below; the decided items removed from "Open decisions" (instance type and tile edges stay open); a dated line under "Changes since the plan".
- `scripts/train.py`: `predict` clips predictions at 0 before scoring and saving; docstring marks settings as decided.
- `her2patch/models.py`: docstring marks ResNet-50 and the decoder as decided.
- `tests/test_models.py`: test that `predict` clips at 0.
- Nothing committed yet.

## Commands run and results

- `git pull --ff-only`: clean. `uv sync`: torch 2.15.0, torchvision 0.29.2.
- `uv run python -m unittest`: 63 tests pass after the pull; 64 after the clipping change.
- AWS CLI 2.36.40 is installed with saved keys but no region. `aws sts get-caller-identity` fails: "The security token included in the request is invalid". No instance was listed or launched.
- Not run: `build_labels`, `score_floors`, `scripts.train`. Tuhin's training numbers are from his note.

## Decisions made

Approved by Suraj this session:

- Tuhin's leanings: equal sampling, AWS, repeated seeds, naming `A-resnet50-448-sample-s0`, keep 448 vs 224 unless time runs short.
- ResNet-50, the 128-wide decoder, AdamW 1e-4, weight decay 1e-4, batch 16, 20 epochs.
- Predictions clipped at 0 before scoring; training uses the raw output.
- Best epoch by val MSE; patchiness error logged each epoch.
- Keep the 14 by 14 DAB map as the output, as in the proposal (Suraj asked whether the project generates full IHC images; it does not).

## Open questions

- Which AWS instance type and region.
- Tile edges (from before), triage labels, `GLOSSARY.md`, `docs/adr/`.
- Brief line saying the week 4 go/no-go check is unchanged: Suraj to check that reading.

## Next steps

1. Suraj refreshes the AWS credentials on this Mac.
2. Pick the region and instance type, check the GPU quota, set up the instance and data.
3. Run arms A and B, seed 0, at 448 px.
