# 2026-11-25: Global Moran's I term with clipped input, and its grid

## Goal

After the stage 1 check (`docs/sessions/2026-11-24-moran-loss-check.md`), Suraj chose option C1 + C2: score each tile's global Moran's I in place of local Moran's I per square, and compute the pattern terms on the output clipped at 0. Then run a four-run grid on arm A and read it with the decided win rule. If nothing wins, arm D stops at stage 1. Test stays held back.

**For Tuhin, in short** (everything since `3acd36e`; continued 2026-11-25):
1. **Why stage 1 made Moran's I worse** (`docs/sessions/2026-11-24-moran-loss-check.md`, commit `a036a8c`). Not a bug, two causes:
   - With the Moran term on, the raw output on the low cases sank below 0 on most squares, and the clip before scoring flattened it.
   - The local Moran term is lowest for a map with no pattern: a constant map beats every trained model on it.
2. **The fix, chosen by Suraj** (commit `6893cb3`): `--moran-form global --loss-input clipped`. Defaults are unchanged, and there are 178 tests.
3. **Grid of four** (this note): every run wins Moran's I, and every run is worse on island count. Which a goes forward, stage 2 and the finals are open. Nothing is running on AWS.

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
