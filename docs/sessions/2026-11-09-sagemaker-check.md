# 2026-11-09: SageMaker setup and the first check run on AWS

## Goal

AWS refused the EC2 GPU quota, so set up SageMaker training jobs and run a 300-step arm A check on AWS.

## What changed (files and why)

- `scripts/sagemaker_launch.py` (new): packs HEAD, uploads it, starts a SageMaker training job on ml.g6.xlarge; prints status, log, fetch and stop commands.
- `scripts/sagemaker_entry.py` (new): runs inside the job; unpacks the H&E tiles, installs the `uv.lock` packages, runs `scripts.train` with 4 workers; drops the container's `PYTHONPATH` and `PYTHONHOME` and sets `LD_LIBRARY_PATH` to the NVIDIA libraries installed with torch.
- `tests/test_sagemaker.py` (new): request, job name, train command, environment cleaning.
- `docs/project-brief.md`: SageMaker in "Training", launcher and measured timing in "Code and labels", dated line in "Changes since the plan".
- Commits `0105712`, `6e0f06d`, `e244e46` and this note; not pushed yet.
- AWS, us-east-1, outside git: bucket `her2patch-<account>` (public access blocked) with `data/he_tiles.tar` (4.24 GB), `data/labels/`, `data/HER2match_scores.csv`; IAM role `her2patch-sagemaker` (that bucket, SageMaker logs, the PyTorch image); budget `her2patch-200-monthly` ($200, emails at 25/50/80/100% to Suraj, before credits).

## Commands run and results

- EC2 G and VT quota: 0 in all 17 regions; request for 8 still `CASE_OPENED` in the API. AWS's email refused it.
- SageMaker quotas, us-east-1: 1 training job each on ml.g6.xlarge, ml.g5.xlarge, ml.g6e.xlarge. AWS Pricing API: ml.g6.xlarge training $1.127/h.
- Upload of the H&E tar from Suraj's Mac: 2,098 s.
- Check job 1: failed after 190 billed s. uv's Python 3.11 loaded the container's 3.13 library through `PYTHONPATH`. The role's log permission was also garbled by Claude's shell command (zsh `:l`); fixed.
- Check job 2: failed after 215 billed s on the first step: cuDNN 9.26 could not load `libcudnn_engines_runtime_compiled`.
- Check job 3, `A-resnet50-448-sample-s0-20261109-205208`, commit `e244e46`: completed, 340 billed s. L4 GPU, driver 595.112.07. Tiles unpacked in 14 s, packages in 29 s. 0.34 s/step after warm-up (Mac: 1.30). Loss over 50 steps 0.042 at step 50, 0.013 at step 300. Val MSE 0.0394, 27 s to score. Patchiness error: strong share 0.058, island count 0.43, island size 6.4, Moran's I 0.27, proximity r2 0.106. Close to Tuhin's 300-step Mac run; one short run, not a result.
- Fetched outputs to `runs/` (ignored by git): no val prediction below 0, so clipping works.
- The three checks billed 745 s, about $0.23.
- `uv run python -m unittest`: 73 tests pass.

## Decisions made

Approved by Suraj: SageMaker training jobs on ml.g6.xlarge while the EC2 quota is 0; jobs install the `uv.lock` versions, not the container's torch 2.10; the budget alert as set up; the 300-step check.

## Open questions

- Has the EC2 appeal been sent (drafted 2026-11-08, with AWS sponsoring the course)? Not known.
- Is SageMaker covered by the credit (Billing → Credits)? Not checked.
- Estimate, not measured: a full 20-epoch arm A run is about 1.6 billed hours, about $1.80. Arm B (frozen) is likely cheaper; not timed.

## Next steps

1. With Suraj's go: full arm A, 20 epochs, seed 0, then arm B.
2. Push the commits so Tuhin has the launcher.
