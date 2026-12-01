# 2026-11-30: Arm D finals decided, scope cut, three controls built

## Goal

The report is due Fri 2026-12-04. Today's goals: pull the latest results, decide how arm D ends, cut scope to fit the deadline, and launch the final runs. Test is still held back.

## What changed (files and why)

- `docs/project-brief.md`, `plans/README.md`: Suraj's decisions below (commit `43cf13f`).
- `her2patch/metrics.py`: the strong-cutoff metrics take a `cutoff` (default 0.2, so every existing score is unchanged), and `patchiness_errors`' averaging rules move to `errors_between` so the shuffled control can reuse them.
- `her2patch/controls.py`, `scripts/score_controls.py`, `tests/test_controls.py` (9 tests): the three controls, scored from saved predictions (commit `3cc5b59`).

## Commands run and results

- `git fetch`: main was already current; there are no new branches or open PRs from Tuhin since 11/25.
- AWS: the `her2` login had expired, so S3 wasn't synced and nothing was launched. Before the login expired, nothing was running (11/25 note).
- `uv run python -m unittest`: OK, before and after the change.
- `uv run python -m scripts.score_controls --split val <runs>` (best epoch, about 24 s). Arm means ± SD over seeds:
  - **Shuffled label:** every model's error against its own tile is below its error against another tile from the same case, on every metric. Island size: A 5.04 vs 9.11, B 5.73 vs 9.03, C 4.66 vs 8.71. Moran's I: A 0.177 vs 0.206, C 0.170 vs 0.203. The gap is smallest on Moran's I and island count.
  - **Threshold:** at cutoffs 0.15, 0.2 and 0.25, C ≤ A < B on all four strong-cutoff metrics.
  - **Pathologist order:** Spearman's rho over the 6 val cases is 0.169 ± 0.151 for A, 0.333 ± 0.119 for B and 0.486 ± 0.146 for C. The real maps' own rho is only 0.588: wsi013 is 3+, but the 2+ and 1+ cases' mean DAB doesn't follow their scores. The score floors' rho is 0.985 and 0.883, since they are given the score.
- Spend so far (Cost Explorer, through about 11/29): $43.07 of usage, all covered by credits; SageMaker $38.67, EC2 $3.88, the rest $0.52. Tonight's runs should add roughly $20 to $35 (estimated at the brief's prices).
- Launched at 23:32 UTC, after Suraj ran `aws login`, all from commit `3a0fcd1`:
  - SageMaker: `DC-uni2h-448-sample-a0p01-b0-mglob-clip-s0-20261130-233231` (`--max-hours 20`). Training at 3.24 s per step, as for the earlier arm C runs.
  - EC2: `i-091975e12500522f9` (`--max-hours 23`), queue of arm A s1, arm A s2 and arm C s1, with the same options. The first launch found no g6.xlarge capacity in any zone; the retry 3 minutes later worked. Arm A s1 reached epoch 6 by 00:06 UTC, at 247 s of training per epoch.
  - Training output is in each run's `train.log` in S3, not in the instance log `ec2/<id>.log`.
- Not run: the controls on epochs 3 to 10 (they need saved predictions per epoch, and only the best epoch is saved), and anything on test.

## Decisions made

Suraj, 2026-11-30:
- **Arm D finals:** a = 0.01, b = 0, `--moran-form global --loss-input clipped`. This sets the tie-break aside, and the report says so.
- **Stage 2:** not run.
- **Which finals run:** arm A seeds 1 and 2, and arm C seeds 0 and 1, all with these options.
- **Cut:** arm C seed 2, arm C at 224 px, and the L1 control.
- **Tile edges:** closed with no change.
- **The three controls:** evaluation-only, as defined in the brief.

## Open questions

- The freeze date. Proposed: Tue 12/1 evening, once the arm C finals end. Not decided.
- The report: there is no draft or template in the repo yet.

## Next steps

1. Watch the finals. Arm C s0 turns its Moran term on at epoch 3, about 1¾ h in; it is the first arm C run with the term. The arm C runs should end Tue 12/1, by midday to evening.
2. While those run: report draft and figures from the existing runs.
3. At the freeze: `scripts.predict --final` and `score_predictions` / `score_controls --split test --final` for every arm.

## Later the same session: material for the report

- **`docs/report-material.md`:** setup facts for Methods, the val results at both readouts with the floors, the controls, the arm D story (stage 1 failure and why, then the global grid and the choice of a), smaller findings, limitations and figure captions. Every number in it was rechecked against `summarize_runs`, `score_predictions` and `score_controls` output from this session. Test and the arm D finals are marked pending.
- **`scripts/report_figures.py` and `figures/*.png`:** example tiles, val curves, wsi013's share of the error, and the Moran grid. Run with `uv run --offline --with matplotlib`. matplotlib comes from uv's cache and isn't added to the project, since PyPI downloads timed out.
- **Not done:** figures with the arm D finals and test numbers (they wait for the freeze).

## Overnight (to 02:00 UTC 12/1): the arm A finals are done

- Arm D on arm A, seeds 1 and 2: both done on EC2. Seed 1 had its best at epoch 4 (val MSE 0.0287) and stopped after epoch 10. Seed 2 had its best at epoch 6 (0.0277) and stopped after epoch 11.
- `scripts.summarize_runs`, three arm D seeds (grid s0, s1, s2) against arm A's four, mean of epochs 3–10:
  - Moran's I 0.165 ± 0.003 against 0.180 ± 0.003, so arm D wins Moran's I. Every arm D seed is below every arm A seed.
  - Val MSE 0.0364 against 0.0373. Island count 0.413 against 0.409. The other metrics are within arm A's seed SD.
  - At the best epoch there is no clear difference. These results are now in `docs/report-material.md`, section 4.
- Arm C with the term, seed 0 (SageMaker): epoch 1 val MSE 0.0363 and epoch 2 0.0263, both warm-up epochs with MSE only. Epoch 3, the first with the term, was still running.
- Arm C with the term, seed 1 (EC2): started 01:12 UTC, 3.34 s per step.
