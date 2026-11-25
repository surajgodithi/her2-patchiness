# 2026-11-25: Global Moran's I term with clipped input, and its grid

## Goal

After the stage 1 check (`docs/sessions/2026-11-24-moran-loss-check.md`), Suraj chose option C1 + C2: score each tile's global Moran's I in place of local Moran's I per square, and compute the pattern terms on the output clipped at 0. Then run a four-run grid on arm A and read it with the decided win rule. If nothing wins, arm D stops at stage 1. Test stays held back.

## Start here: where the project stands (2026-11-25)

For whoever picks this up next. The report is due Fri 2026-12-04; nothing is running on AWS; test is still held back.

**Done**
- **Baselines on val:**
  - arm A (fine-tuned ResNet-50): 4 seeds at 448 px, 3 at 224 px;
  - arm B (frozen ResNet-50): 3 seeds at 448 and 3 at 224;
  - arm C (frozen UNI2-h): seeds 0 and 1 at 448.
- **Floors**, metrics, scripts for both readouts (`summarize_runs`), and predicting and scoring any split (`predict`, `score_predictions`).
- **Arm D stage 1** (local Moran term, 8 runs): no run won any metric, and Moran's I got worse as a rose.
  - Explained in `docs/sessions/2026-11-24-moran-loss-check.md`. It wasn't a bug: the clip at 0 caused most of it at small a, and at a = 0.1 the local term itself favours maps with no pattern.
- **The fix**, chosen by Suraj, is `--moran-form global --loss-input clipped` (commit `6893cb3`). Its grid of four (below) wins Moran's I in every run, but island count gets worse in every run.

**To decide first** (Suraj)
1. **Which a goes forward.** The decided tie-break gives 0.1; Claude suggests 0.01, which does less damage on the other metrics.
2. **Stage 2:** does a combined with b run with the new term?
3. **Arm C finals:** do they use the new options?
4. **Also open:**
   - the L1 control's b and seed count;
   - decisions 5 to 7 and 9 in `plans/README.md` (arm C seed 2, tile edges, arm C at 224 px, the three controls);
   - the freeze date;
   - Tuhin's open PRs #5 and #6, whose proposals were adopted but which are not merged or closed.

**Then, in order**
1. **Arm D finals on arm A**, seeds 1 and 2 (about 1 hour, SageMaker and EC2 in parallel). For example:

   ```bash
   uv run python -m scripts.sagemaker_launch --arm D --base A --moran-weight <a> --stats-weight 0 --moran-form global --loss-input clipped --seed 1 --max-hours 2
   ```

2. **Arm D on arm C**, seeds 0 and 1 (`--base C`, about 9 to 11 hours each, `--max-hours 20`), one on SageMaker and one on EC2.
3. **The L1 control** and any controls that get approved.
4. **Freeze.** Then predict and score test once for every arm (`scripts.predict --final`; arm C needs a GPU and the HF token).
5. **Figures and the report.**

**Watch out**
- A run name has to fit 47 characters, and `job_name` doesn't check this. For example, `--warmup-epochs 0` with a = 0.01 is too long.
- SageMaker runs one job at a time, and EC2 allows one g6.xlarge.

**In short:** all four runs win Moran's I against arm A's four seeds. No stage 1 run did. All four are also worse than arm A on island count, by more than arm A's seed SD. The decided tie-break picks a = 0.1, which is also worse on island size and proximity. Which a to carry forward, and whether stage 2 runs, is Suraj's call.

## What changed (files and why)

- `her2patch/losses.py`: `moran_term(..., moran_form)` takes "local" (default) or "global". `patchiness_loss(..., moran_form, loss_input)` takes `loss_input` "raw" (default) or "clipped". "clipped" puts the Moran and stats terms on `prediction.clamp(min=0)`; MSE stays on the raw output.
- `scripts/train.py`: `--moran-form` and `--loss-input` flags, passed to training and the val loss. New run-name tags `mglob` and `clip`, after `mreal`.
- `scripts/sagemaker_launch.py`: passes both flags through.
- `tests/test_losses.py`: 7 tests, covering:
  - the global form equals the metric difference per tile;
  - a constant map scores the real Moran's I;
  - flat maps are dropped;
  - the clip applies to the pattern terms only;
  - MSE still pulls squares below 0 upward;
  - finite-difference gradients, raw and clipped;
  - a finite gradient on a constant map.
- `tests/test_models.py`: the tags, and the four grid names fit in 47 characters. 178 tests OK.
- `docs/project-brief.md`, `plans/README.md`: the decision (commit `6893cb3`), and now the results.

## Commands run and results

- **300-step check** on SageMaker. Run `DA-resnet50-448-sample-a1-b0-mglob-clip-wu0-s0`: a = 1 and `--warmup-epochs 0`, so the term runs from step 1 and the name fits.
  - 0.35 s per step, 27 s of val scoring.
  - Val global Moran term 0.056; 350 billed s.
- **Grid**: a = 0.003, 0.01, 0.03 and 0.1, with b = 0, `--moran-form global --loss-input clipped`, arm A at 448 px, seed 0.
  - a = 0.003 then a = 0.03 ran on SageMaker (3044 s and 3033 s billed).
  - a = 0.01 then a = 0.1 ran on EC2 instance `i-00ab8c788104716dc`, launched 02:49 UTC and terminated by 04:38 UTC.
  - Every run ran 10 epochs and exited cleanly.
- **Ranking**: scratch script on `summarize_runs.window_mean`, mean of epochs 3 to 10, against arm A's four seeds. It reproduces the stage 1 table. "Worse" means above arm A's mean plus its SD; the brief's rule doesn't count it.

  | Run | Val MSE | Strong share | Island count | Island size | Moran's I | Proximity | Wins | Worse |
  |---|---|---|---|---|---|---|---|---|
  | arm A, mean ± SD | 0.0373 ± 0.0032 | 0.0556 ± 0.0045 | 0.409 ± 0.022 | 6.16 ± 0.29 | 0.1798 ± 0.0032 | 0.1083 ± 0.0071 | | |
  | a = 0.003, global + clip | 0.0359 | 0.0547 | 0.443 | 6.21 | **0.1704** | 0.1109 | Moran's I | island count |
  | a = 0.01, global + clip | 0.0349 | 0.0537 | 0.447 | 6.07 | **0.1675** | 0.1127 | Moran's I | island count |
  | a = 0.03, global + clip | 0.0332 | 0.0522 | 0.486 | 6.11 | **0.1595** | 0.1160 | Moran's I | island count, proximity |
  | a = 0.1, global + clip | 0.0390 | 0.0597 | 0.466 | 6.69 | **0.1515** | 0.1234 | Moran's I | island count, island size, proximity |
  | Stage 1 local, a = 0.003 / 0.01 / 0.03 / 0.1 | 0.0340 / 0.0358 / 0.0389 / 0.0373 | | | | 0.193 / 0.204 / 0.219 / 0.250 | | none | |

  - None is out on MSE (guard ≤ 0.0411).
  - Within-case r is 0.242 to 0.257 for the four runs (arm A's seeds 0 to 2 predate its logging).
- **Best epoch** (reported, not used for the choice): epochs 5, 5, 4 and 4, with val MSE 0.0211, 0.0278, 0.0243 and 0.0239, and Moran's I error 0.189, 0.189, 0.146 and 0.169.
- **Cost**: SageMaker 6427 billed s, about 1.79 h, about $2.01 at $1.127/h. EC2 at most 1.81 h, at most $1.46 at $0.8048/h. Both prices are from the brief, checked 2026-11-24.
- Not run: stage 2 (a with b), more seeds, per-case breakdown of the new runs, anything on test.

## Decisions made

Suraj, 2026-11-24: option C1 + C2 (`--moran-form global --loss-input clipped`), with the four-run grid above, read by the decided rule; arm D stops at stage 1 if nothing wins. Recorded in the brief under "Loss" and "Arm D".

## Open questions

For Suraj. None of these is decided.

- **Which a.** The decided tie-break picks a = 0.1, the lowest Moran's I error. But a = 0.1 is worse than arm A on island count, island size and proximity, while a = 0.003 and a = 0.01 are worse on island count only. Claude's suggestion: a = 0.01, which wins Moran's I with the smallest damage and the second-best MSE. It needs Suraj to set the rule aside.
- **Stage 2.** No b-only run won anything in stage 1. Does stage 2 (best a with best b) still run with the new term, or does b stay 0?
- **The finals.** The decided plan runs the chosen a on arm A seeds 1 and 2, and on arm C seeds 0 and 1; arm C takes about 9 to 11 hours a run. Should the arm C runs use `--moran-form global --loss-input clipped` too?
- **Island count** gets worse in every run, including stage 1 at a ≥ 0.03. Is that worth a look before the finals?

## Next steps

1. Suraj picks a, decides on stage 2 and confirms the finals.
2. Then arm A seeds 1 and 2 (SageMaker and EC2 in parallel), then arm C seeds 0 and 1.
3. Follow-up: `job_name` in `scripts/sagemaker_launch.py` doesn't bound the name's length (its regex doesn't count hyphens), so a name over 47 characters fails only at AWS. The check run needed a = 1 to fit.
