# 2026-11-08: pull Tuhin's work, decide training settings, start AWS

## Goal

Pull Tuhin's 2026-11-05 work, report it to Suraj, settle the training settings, and get ready to run arms A and B on AWS.

## What changed (files and why)

- Pulled six commits from `origin/main` (`70d1f9b` to `5a4d4a5`), fast-forward: loader, ResNet model, training script, tests, torch and torchvision, brief and session note. Labels, metrics, floors and splits were untouched.
- `docs/project-brief.md`: new "Training" bullet under "Fixed design" with the decisions below, including the instance; the decided items removed from "Open decisions" (tile edges stays open); dated lines under "Changes since the plan".
- `scripts/train.py`: `predict` clips predictions at 0 before scoring and saving; docstring marks settings as decided.
- `her2patch/models.py`: docstring marks ResNet-50 and the decoder as decided.
- `tests/test_models.py`: test that `predict` clips at 0.
- `docs/project-brief.md` "Code and labels": a paragraph on `models.py` and `scripts/train.py`, with the short-check command and `--workers 4` for g6.xlarge.
- Commits `c2f265a` and `cf07b45`, then a last commit with the brief paragraph and this note; all pushed to `origin/main`.
- Outside git: AWS CLI profile `her2` (us-east-1) on Suraj's Mac, signed in with `aws login`.

## Commands run and results

- `git pull --ff-only`: clean. `uv sync`: torch 2.15.0, torchvision 0.29.2.
- `uv run python -m unittest`: 63 tests pass after the pull; 64 after the clipping change.
- AWS CLI 2.36.40: the old saved keys (default profile) are rejected as invalid. Suraj's account is new, so he signed in with `aws login --profile her2`, region us-east-1. `aws sts get-caller-identity` then works (root user). No instances in the account.
- GPU quotas in us-east-1 were all 0 (on-demand and spot, G/VT and P). Suraj submitted a request for 8 on-demand G and VT vCPUs; status `CASE_OPENED` at 12:17 PST, still `CASE_OPENED` (applied quota 0) when checked again later in the session. Nothing launched.
- AWS Pricing API, us-east-1 on-demand Linux, effective 2026-11-01: g4dn.xlarge (T4 16 GB) $0.526/h, g6.xlarge (L4 24 GB) $0.8048/h, g6.2xlarge $0.9776/h, g5.xlarge (A10G 24 GB) $1.006/h, g6e.xlarge (L40S 48 GB) $1.861/h. All offered in us-east-1a to 1f (g6e not in 1f). GPU FP32 and bandwidth figures came from third-party spec sites, not NVIDIA's datasheets.
- Budget estimate, not measured: about 248 g6.xlarge hours for $200. If an epoch on the L4 took as long as on Tuhin's Mac (about 16 min, the only measured figure), a 20-epoch run is about 5.3 h and $4.30; about 20 to 25 runs for the project would cost about $85 to $110. UNI2-h runs will cost more per step; not sized.
- Not run: `build_labels`, `score_floors`, `scripts.train`. Tuhin's training numbers are from his note.

## Decisions made

Approved by Suraj this session:

- Tuhin's leanings: equal sampling, AWS, repeated seeds, naming `A-resnet50-448-sample-s0`, keep 448 vs 224 unless time runs short.
- ResNet-50, the 128-wide decoder, AdamW 1e-4, weight decay 1e-4, batch 16, 20 epochs.
- Predictions clipped at 0 before scoring; training uses the raw output.
- Best epoch by val MSE; patchiness error logged each epoch.
- AWS g6.xlarge in us-east-1, on demand. Credit is $200, another $100 on request.
- Keep the 14 by 14 DAB map as the output, as in the proposal (Suraj asked whether the project generates full IHC images; it does not).

## Open questions

- g6.xlarge has 4 vCPUs, so the loader runs 4 workers, not the default 8. Whether that keeps the GPU busy is not measured; g5.xlarge is the fallback if the L4 is much slower than expected.
- Is the credit applied (Billing → Credits)? Not checked by Claude.
- Signed in as root; a separate admin user later is safer. Not done.
- Tile edges (from before), triage labels, `GLOSSARY.md`, `docs/adr/`.
- Brief line saying the week 4 go/no-go check is unchanged: Suraj to check that reading.

## Next steps

1. Wait for the GPU quota request to be approved (still `CASE_OPENED` at session end); Suraj will say when. Check with `aws service-quotas list-requested-service-quota-change-history --service-code ec2 --profile her2 --region us-east-1`.
2. Set a budget alert, set up the g6.xlarge and copy the data.
3. Time a 300-step arm A run there, then run arms A and B, seed 0, at 448 px. Stop the instance between runs.
4. `aws login` sessions expire; rerun `aws login --profile her2` when they do.
