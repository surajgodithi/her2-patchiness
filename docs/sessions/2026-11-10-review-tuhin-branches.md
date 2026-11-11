# 2026-11-10: Tuhin's branches merged, best-epoch rule, 224 px runs, first arm C check

## Goal

Suraj: review and merge Tuhin's `uni2h-arm` and `patchiness-loss`, check whether arm A learns anything, decide the best-epoch rule, run the 224 px baselines, and get arm C running on AWS.

**For Tuhin, in short:** arm A learns the 3+ cases but paints false stain on the low ones, even on train, so the issue is the loss and the data, not overfitting. Best epoch stays mean val MSE (reasons under Decisions). 224 px hurts arm A and barely moves arm B. Arm C runs on AWS but is too slow for a full run as it stands.

## What changed (files and why)

- `main` fast-forwarded to `patchiness-loss` (includes `uni2h-arm`); `timm` installed.
- `scripts/train.py`: `selection_value`, so arm D's warm-up epochs are never the best epoch and patience counts from after warm-up. Short arm D checks need `--warmup-epochs 0`, or they save no `best.pt`.
- `scripts/sagemaker_launch.py`, `scripts/sagemaker_entry.py`: arm C (and D on C) launch. The job gets only the secret's name and reads the token at start; it is never printed.
- AWS: secret `her2patch/hf-token` (stored by Suraj; Claude never saw it); role policy `her2patch-hf-token`, read access to that secret only.
- `docs/project-brief.md`: the decisions below, and dated lines. 129 tests pass.

## Commands run and results

- Within-case r on val (`score_runs`): hematoxylin floor 0.236, arm A 0.250 ± 0.025, arm B 0.296 ± 0.012. Arm A gets about 0.73 on wsi013 (3+) and −0.01 to 0.41 on the other five. Both pass the go or no-go check, through wsi013 only.
- Arm A s0 `best.pt` on train: r 0.93 and 0.80 on the two 3+ cases, 0.03 to 0.17 on the rest, predicting 2 to 5 times their real mean DAB. Only wsi010 (32%) and wsi005 (4.6%) have strong squares in train; in val only wsi013 (48%).
- Best epoch: wsi013 is 94 to 97% of val MSE, and mean val MSE picks the same epoch as wsi013 alone in all six A and B runs. The geometric mean of per-case MSE picks other epochs in all six: wsi013 MSE, strong share and island size worse in 6 of 6; island count, Moran's I and proximity better in 4 or 5 of 6.
- 224 px, three seeds per arm, all completed; 5,494 billed s, about $1.72. Best epoch by val MSE, mean ± SD:

| | Val MSE | Strong | Isl. count | Isl. size | Moran | Prox. | Within-case r |
|---|---|---|---|---|---|---|---|
| A 448 | 0.020 ± 0.002 | 0.031 | 0.394 | 4.70 | 0.175 | 0.080 | 0.250 ± 0.025 |
| A 224 | 0.034 ± 0.005 | 0.050 | 0.449 | 6.42 | 0.185 | 0.100 | 0.205 ± 0.064 |
| B 448 | 0.028 ± 0.001 | 0.047 | 0.587 | 5.73 | 0.175 | 0.119 | 0.296 ± 0.012 |
| B 224 | 0.030 ± 0.004 | 0.048 | 0.606 | 6.93 | 0.178 | 0.116 | 0.265 ± 0.032 |

- Arm A at 224 px is worse on every measure and its r falls below the floor. Arm B is within seed spread on most measures. A guess, not tested: the fine-tuned encoder uses the finer detail and the frozen one does not.
- Arm C check `C-uni2h-448-sample-s0-20261111-010246` (300 steps, 448 px): completed, 1,999 billed s, about $0.63. Token read, UNI2-h downloaded and loaded. 3.34 s per step, val 744 s. `best.pt` is 7 MB, decoder only. Val after 300 steps: MSE 0.0339, strong 0.057, island count 0.594, island size 7.01, Moran 0.171, proximity 0.108, r 0.308. One short run, not a result.
- From those timings: about 53 min per epoch (40 train, 12 val), so 10 epochs take about 8.8 h and 20 about 17.6 h, over the 12 h job cap; about $1 per epoch.

## Decisions made

Approved by Suraj, 2026-11-10:

- **Best epoch stays mean val MSE** for every arm, arm D included; warm-up epochs cannot be best. Why: the geometric mean is a trade, not a fix. It gives up accuracy on wsi013, the only val case with strong and weak pattern, to reduce false stain on the low cases, and neither rule wins on the patchiness metrics. Keeping it keeps the finished runs and floor comparisons valid. The report shows per-case results and says wsi013 drives the choice. False stain on low cases is for the loss (arm D) to fix.
- Arm C as Tuhin built it: `timm`, token grid resampled to three sizes (the report notes no extra multi-scale information), UNI2-h run live, not cached.
- Loss options: own variance in local Moran's I, local SD for spread, at least 3 tissue squares per window, 2 warm-up epochs.
- Within-case correlation as Tuhin defined it; the bar is the hematoxylin floor.
- Baselines A, B and C stay MSE-only, as the control.

## Open questions

- How to make arm C fit: bf16 for the frozen encoder (speed-up not measured), a longer job cap, scoring val less often, or 224 px. Not decided.
- 448 px for arms C and D: proposed, not decided.
- Which base arm D retrains; how to set a and b and choose among them; arm D naming.
- Arm D on a second encoder (arm B, three seeds, no new grid), if budget allows; decide after arm D.
- Colour augmentation; whether the hematoxylin floor's high r on HER2 0 cases comes from deconvolution crosstalk. Neither checked.

## Next steps

1. Suraj picks how to speed up arm C; then a 300-step check to compare with the one above.
2. Arm C, three seeds.
3. Measure each loss term on arm A's `best.pt` to scale a and b; short arm D check.
