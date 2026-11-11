# 2026-11-10: Review of Tuhin's branches, arm A diagnosis, best-epoch rule

## Goal

Suraj: catch up on Tuhin's `uni2h-arm` and `patchiness-loss` branches, check whether arm A is learning anything, and decide the best-epoch rule.

## What changed (files and why)

- `main` fast-forwarded to Tuhin's `patchiness-loss` (`40f8b67`), which includes `uni2h-arm`. `uv sync` added `timm`; 121 tests pass on `main`.
- `docs/project-brief.md`: the decisions below moved into "Fixed design" (Models, Training, Loss, Definitions); "Open decisions" gains arm D's base and the second-encoder option; "Open definitions" keeps only a and b and arm D naming; a dated line.
- `scripts/train.py`: `selection_value` makes arm D's warm-up epochs infinite for selection, so they are never the best epoch, save no `best.pt`, and patience counts from the first epoch after warm-up. A run that ends inside its warm-up saves no `best.pt`; short checks should use `--warmup-epochs 0`. `tests/test_models.py`: 3 tests; 124 pass. Not run end to end (no arm D training run yet).
- `scripts/sagemaker_launch.py`, `scripts/sagemaker_entry.py`: arm C (and arm D on C) can launch. UNI2-h jobs get only the secret's name (`HF_TOKEN_SECRET`); the entry script reads the token with the container's boto3 and passes it to training as `HF_TOKEN`, never printed. Weights download to `/opt/ml/input/hf`. The encoder is resolved as `scripts.train` does, so a wrong arm or encoder fails before launch. `tests/test_sagemaker.py`: 5 tests; 129 pass.
- AWS, outside git: secret `her2patch/hf-token` (Suraj stored the token himself; Claude never saw it) and inline policy `her2patch-hf-token` on role `her2patch-sagemaker`, `secretsmanager:GetSecretValue` on that secret only.
- This note. Check scripts were scratch files, not committed.

## Commands run and results

In short, for Tuhin: arm A learns the 3+ cases and paints false stain on the low ones, even on train, so it is the loss and the data, not overfitting; best epoch stays mean val MSE (reasons under Decisions); 224 px hurts arm A and barely moves arm B, so 448 px looks like the size to carry forward; arm C now launches on AWS and its first check is running.

- 224 px runs, three seeds per arm, all completed (commit `80bc9af`; arm B seeds 1 and 2 at `a4f8825`, same training code). Billed 5,494 s in all, about $1.72; arm A about 63 s of training per epoch, arm B 640 to 867 s per job. Best epoch by val MSE, mean ± SD:

| | Val MSE | Strong | Isl. count | Isl. size | Moran | Prox. | Within-case r |
|---|---|---|---|---|---|---|---|
| A 448 | 0.020 ± 0.002 | 0.031 | 0.394 | 4.70 | 0.175 | 0.080 | 0.250 ± 0.025 |
| A 224 | 0.034 ± 0.005 | 0.050 | 0.449 | 6.42 | 0.185 | 0.100 | 0.205 ± 0.064 |
| B 448 | 0.028 ± 0.001 | 0.047 | 0.587 | 5.73 | 0.175 | 0.119 | 0.296 ± 0.012 |
| B 224 | 0.030 ± 0.004 | 0.048 | 0.606 | 6.93 | 0.178 | 0.116 | 0.265 ± 0.032 |

- Arm A is worse at 224 px on every measure; its val MSE equals the true case-mean floor (0.034) and its within-case r drops below the hematoxylin floor (0.236), mostly through wsi013 (r 0.46 to 0.60, against about 0.73 at 448). Arm B at 224 px is within seed spread on most measures, a little worse on island size and r. A guess, not tested: the fine-tuned encoder uses the finer detail and the frozen one does not.
- Arm C check `C-uni2h-448-sample-s0-20261111-010246` (300 steps, 448 px, 2 h cap), started 17:02: tiles 15 s, packages 42 s, Hugging Face token read from the secret at 43 s. Download, speed and val not known when this was written.
- `git fetch`: `main` had nothing new. `origin/patchiness-loss` (`40f8b67`) sits on `origin/uni2h-arm` (`abc83d0`), which sits on `main`. Unit tests in a temporary copy of each: 86 pass (`uni2h-arm`), 121 pass (`patchiness-loss`).
- `scripts.score_runs` (Tuhin's branch) on the six A and B runs, within-case r on val: hematoxylin floor 0.236; arm A 0.250 ± 0.025; arm B 0.296 ± 0.012. Per case, arm A gets 0.71 to 0.75 on wsi013 (3+) and −0.01 to 0.41 on the other five; shuffling predictions between tiles within a case gives about 0. So both arms pass the go or no-go check, but only through wsi013.
- Arm A seed 0 `best.pt` over the train tiles (Suraj's Mac, about 5.5 min): within-case r 0.93 (wsi010, 3+) and 0.80 (wsi005, 3+), but 0.03 to 0.17 on the 0, 1+ and 2+ cases. On those it predicts 2 to 5 times the real mean DAB, with a much wider spread. It never learned the low cases, even on train: underfitting, not overfitting.
- Train labels: only wsi010 has many strong squares (32%); wsi005 has 4.6%; every other train case has about 0%. Val: only wsi013 (48%). The 1+ and 2+ cases have about as little DAB as the 0 cases (val wsi025, 2+, mean 0.007).
- Best-epoch check from the six runs' `log.jsonl`: wsi013 is 94 to 97% of val MSE. In all six runs, mean val MSE picks the same epoch as wsi013 alone; the geometric mean of per-case MSE picks a different epoch in all six. Switching to the geometric mean would make wsi013 MSE worse in 6 of 6 (often about double), strong share and island size error worse in 6 of 6, and island count (5 of 6), Moran's I (5 of 6) and proximity (4 of 6) better.

## Decisions made

Approved by Suraj, 2026-11-10:

- **Best epoch stays mean val MSE** for every arm, arm D included; arm D's warm-up epochs cannot be picked as best. Why, for Tuhin: the geometric mean is a trade, not a fix. It picks epochs with less false stain on the low cases but gives up accuracy on wsi013, the only val case with real strong and weak pattern, and neither rule wins on the patchiness metrics. Keeping it also keeps the six finished runs and the floor comparisons as they are. The report shows per-case results and says the choice is driven by wsi013. The false stain on low cases is for the loss to fix (arm D), not the epoch rule.
- Arm C: Tuhin builds it; `timm` is added; the token grid is resampled to three sizes for the shared decoder (the report notes the three inputs carry no extra multi-scale information); UNI2-h runs live, not cached. Suraj has UNI2-h access on Hugging Face.
- Patchiness loss options: each map's own variance in local Moran's I, local SD for spread, at least 3 tissue squares per window, 2 warm-up epochs of MSE only.
- Within-case correlation definitions as Tuhin built them, with the hematoxylin floor as the bar.

## Open questions

- How to set a and b, and the rule for choosing among them without a combined score; arm D run naming; which base arm D retrains (A, or C once run).
- Arm D on a second encoder: after arm D's results, if budget allows, run the chosen a and b on one more encoder (arm B is cheapest), three seeds, no new grid, to see whether the loss helps beyond one encoder. A small change to the fixed design ("the best baseline encoder" only); decide after arm D. A full grid on every arm was ruled out on cost, mainly arm C. Baselines A, B and C stay MSE-only either way, as the control.
- Colour augmentation: may help with slide colour differences, but cannot add strongly stained cases. A design change; not decided.
- Does the hematoxylin floor's high r on the HER2 0 cases come from crosstalk in colour deconvolution? Not checked.
- 448 px for arm C and arm D, from the 224 px results: proposed, not decided.
- Arm C's time per step and val time on the L4: waiting on the check above.

## Next steps

1. Read the arm C check: if the time per step makes 20 epochs too long for the 12 h limit, try bf16 for the frozen encoder before full runs.
2. Arm C, three seeds, at the size Suraj picks.
3. Measure each loss term on arm A's `best.pt` to scale a and b; short arm D check on AWS.
