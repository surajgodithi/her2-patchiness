# 2026-11-24: Why the Moran loss makes Moran's I error worse

## Goal

Suraj chose to check the stage 1 Moran's I result before deciding how arm D continues. As the Moran loss weight a rises, val Moran's I error rises: arm A 0.180 (4 seeds), then 0.193, 0.204, 0.219 and 0.250 for a = 0.003 to 0.1. This session ran read-only analysis on the Mac, with no AWS jobs and no test data.

**In short:** no bug. Two things raise the error.

1. **The clip at 0 (a = 0.003 to 0.03).** With the Moran term on, the raw output on the five low cases sinks below 0 on 66 to 96% of tissue squares. The clip before scoring then zeroes most of the map. On the raw output these runs score 0.17 to 0.18 at the best epoch, inside arm A's seed range (0.161 to 0.188). After clipping they score 0.21 to 0.22.
2. **The term itself (clear at a = 0.1).** The local Moran's I term, as defined, is lowest for maps with *no* spatial pattern: a constant map beats every trained model on it. At a = 0.1 the raw output's Moran's I is 0.20 too low.

Neither cause gives the term a way to *help* the metric. On raw output no a run beats arm A s0 (0.162).

## What changed (files and why)

- This note.
- `docs/project-brief.md` ("Open decisions") and `plans/README.md`: one line each pointing here. No loss, metric or model code changed.
- Scratch scripts and unclipped predictions are in the session scratchpad, not the repo.
- From S3: `val_predictions.npz` for the 8 stage 1 runs and arm A seed 3, and `best.pt` for a = 0.003, 0.01, 0.03, 0.1 and b = 0.03. These are under `runs/` and ignored by git.

## Commands run and results

All on val. Predictions are each run's best epoch (by val MSE). `val_predictions.npz` is clipped at 0; the unclipped maps were re-predicted on the Mac (MPS) from `best.pt`. After clipping, they match the saved files to a mean of 0.0001 to 0.0006 (max 0.03), a difference between devices. Numbers are means over the 6 val cases, on tiles whose real map isn't flat.

1. **The loss falls while the metric rises** (from `log.jsonl`, mean of epochs 3 to 10). The val term is scored on clipped output; the train term on raw output.

   | Run | Val Moran loss | Train Moran loss | Moran's I error |
   |---|---|---|---|
   | arm A s3 (s0–s2 predate term logging) | 0.244 | 0.172 | 0.185 |
   | a = 0.003 | 0.230 | 0.168 | 0.193 |
   | a = 0.01 | 0.229 | 0.161 | 0.204 |
   | a = 0.03 | 0.222 | 0.150 | 0.219 |
   | a = 0.1 | 0.211 | 0.141 | 0.250 |

2. **The term is lowest for a map with no pattern.**
   - On real val maps, local Moran's I per square is heavy-tailed. Per case, the mean is 0.31 to 0.53, the median 0.09 to 0.29, and the largest values reach 11 to 47.
   - The tile mean of local I is the global metric. An L1 loss on each square rewards something near the median instead.
   - A constant prediction has local I = 0 everywhere. It scores a Moran loss of 0.39 to 0.57 per case (mean 0.48), while every trained model scores 0.54 to 0.66.

   Perturbing arm A s0's predictions:

   | Change to arm A s0 | Moran loss | Moran's I error | Predicted I |
   |---|---|---|---|
   | none | 0.663 | 0.161 | 0.479 |
   | noise, 0.5 × tile SD | 0.637 | 0.137 | 0.382 |
   | noise, 1 × tile SD | 0.609 | 0.203 | 0.241 |
   | squares shuffled in the tile | 0.576 | 0.430 | −0.005 |
   | 3×3 smoothing | 0.825 | 0.348 | 0.769 |
   | constant | 0.478 | 0.425 | 0 |

   Real maps average I = 0.425. The loss falls steadily as the pattern is destroyed. The metric is best near the real I and rises on both sides.

3. **Raw against clipped output** (best epoch):

   | Run | Error, raw | Error, clipped | Bias, raw | Bias, clipped | Tissue squares < 0 |
   |---|---|---|---|---|---|
   | arm A s0 | 0.162 | 0.161 | +0.050 | +0.054 | 9% |
   | a = 0.003 | 0.182 | 0.212 | +0.054 | −0.027 | 74% |
   | a = 0.01 | 0.170 | 0.221 | −0.011 | −0.097 | 79% |
   | a = 0.03 | 0.171 | 0.222 | −0.038 | −0.119 | 79% |
   | a = 0.1 | 0.256 | 0.241 | −0.199 | −0.184 | 29% |
   | b = 0.03 | 0.154 | 0.155 | +0.013 | −0.005 | 41% |

   Bias is predicted minus real Moran's I. Arm A's four seeds have best-epoch errors of 0.161 to 0.188 (clipped; only s0 was re-predicted raw).

   - On wsi025 (2+), a = 0.01's raw mean is −0.016 against a real mean of 0.007.
   - On the low cases the a runs' raw mean mostly sits 0.01 to 0.02 below real (a = 0.003 on wsi002 is the exception, above it). The Moran term ignores a constant shift, so only the MSE holds the level, and a shift that small costs it little. Why the level drifts down was not established.
   - Raw bias falls steadily with a (+0.05, −0.01, −0.04, −0.20), which is cause 2.

4. **The b runs** lower predicted Moran's I mostly through the epsilon.
   - Clipped bias for b = 0.03, 0.1, 0.3 and 1 is −0.005, −0.045, −0.085 and −0.114.
   - With the epsilon set to 0, b = 1 goes to −0.043; the a runs barely change (a = 0.1: −0.177).
   - On low-case tiles whose real map varies, up to 93% of b = 1's predicted maps are flat (SD < 0.0075). There the epsilon damps the predicted I.

5. **Per case** (best epoch, clipped, as scored):

   | Run | wsi002 0 | wsi013 3+ | wsi015 1+ | wsi018 1+ | wsi022 0 | wsi025 2+ |
   |---|---|---|---|---|---|---|
   | arm A s0 | 0.134 | 0.189 | 0.150 | 0.138 | 0.180 | 0.174 |
   | a = 0.003 | 0.226 | 0.185 | 0.182 | 0.197 | 0.194 | 0.289 |
   | a = 0.01 | 0.200 | 0.200 | 0.187 | 0.190 | 0.219 | 0.331 |
   | a = 0.03 | 0.250 | 0.199 | 0.174 | 0.219 | 0.187 | 0.300 |
   | a = 0.1 | 0.332 | 0.213 | 0.212 | 0.230 | 0.172 | 0.287 |

   Unlike the other metrics, Moran's I is not driven by wsi013. There the error holds at 0.19 to 0.21 in every run, and predicted I stays above real. The rise comes from the five low cases. Non-flat tiles per case: 43, 436, 98, 238, 111, 52.

6. **Bug check:** none found.
   - `local_morans_i` matches the metric: its tile mean is the global `morans_i`, and a test pins this.
   - The sign is z·lag/(var + ε), Anselin's form.
   - The flat mask uses the same 0.0075 cutoff on the real map as `is_flat`, and the epsilon is `MORAN_EPS` for both maps.
   - `tests.test_losses`: 20 tests OK.

7. **Alternatives, scored on the same perturbations of arm A s0** (ranking only, nothing trained):
   - Squared error on local I: constant is still best (1.43 against 2.73 unperturbed).
   - `--moran-variance real`: constant is still best (0.48 against 6.9).
   - L1 on each tile's *global* Moran's I: ranks every perturbation as the metric does, since it is the metric per tile.

Not run: any training, any AWS job, the raw check on arm A seeds 1 to 3 and on b = 0.1 to 1, epochs other than the best, anything on test.

## Decisions made

None. Losses, metrics, the model output and arm D's next step are Suraj's call.

## Open questions

For Suraj. Each option is Claude's suggestion, not decided.

- **A. Stop arm D at stage 1 and report a negative result with these two causes.** No more arm D runs; the budget goes to the controls or arm C at 224 px. This is the cheapest option and is fully supported by runs already done.
- **B. Run the gradient-matched fallback (a = 0.0074, b = 0.107) as the brief says.** a = 0.003 and 0.01 sit on either side of it and both lost after the clip, so expect no win.
- **C. Change the loss or output, then a small new grid on arm A seed 0** (about 4 runs, about 50 minutes each). Either needs Suraj's approval:
  - C1: replace the local Moran term with L1 on each tile's global Moran's I. This aims straight at the metric, and the report would have to say so.
  - C2: score the loss on the clipped (or a non-negative) output in training, so training sees what is scored. This changes the brief's "output stays unbounded in training". C2 alone does not fix cause 2.
- Whatever is chosen, the report can explain why the local term fails: L1 on a heavy-tailed per-square quantity rewards its median, and a map with no pattern sits near it. The clip interacts with a term that ignores the level.

## Next steps

1. Suraj picks A, B or C.
2. If C: a short plan for the change and its tests, then a 300-step check and the small grid.
