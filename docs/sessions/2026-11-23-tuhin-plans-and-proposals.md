# 2026-11-23: Tuhin's code plans 003, 005 and 004, and two proposals

## Goal

Tuhin: pull the repo, then do his share of `plans/README.md` (code plans 003, 005 and 004, then proposals for Suraj). No AWS jobs, no test data.

**For Suraj, in short:**
- Five PRs wait for you; none is merged. Merge order doesn't matter: together they merge without conflicts, and the three code PRs give 139 tests.
  - #2 plan 003: every run writes `config.json` (all arguments plus the commit), and training refuses a folder that already holds a `log.jsonl`. It also carries this note, the plans' status rows and Tuhin's checklist.
  - #3 plan 005: tests pinning that `--window 1 --min-window 1` makes the stats term exactly per-square L1.
  - #4 plan 004: `scripts/measure_loss_terms.py`. Its step 3 check needs your arm A seed 1 run; the command is in the PR.
  - #5: proposal for how a and b are set (decision 2).
  - #6: proposal for arm D run names.
- Nothing new was on `main` since 2026-11-16, so the split of plans and decisions 1 to 9 are still unconfirmed.

## What changed (files and why)

- `scripts/train.py`, `scripts/sagemaker_launch.py`, `tests/test_models.py`, `tests/test_sagemaker.py` (#2): `config.json`, the commit passed to SageMaker jobs as `HER2PATCH_COMMIT`, and the refusal of an old log. `run_name` is unchanged.
- `tests/test_losses.py` (#3): three tests. No loss code changed.
- `scripts/measure_loss_terms.py`, `tests/test_measure.py` (#4): the script and four tests. No loss code changed.
- `plans/proposal-loss-weights.md` (#5), `plans/proposal-arm-d-run-name.md` (#6): the two proposals, each linked from `plans/README.md`.
- `plans/README.md`, `plans/tuhin-next-steps.md` (#2): plans 003 to 005 marked done on their branches, kept on one branch because the rows are adjacent and would conflict.

## Commands run and results

- `git pull`: nothing new on `main` (`b14a722`).
- `uv run python -m unittest`: 132 OK on #2 and #3, 133 on #4, 139 with all three merged in a throwaway copy (129 before).
- Local `scripts.train --arm A --max-steps 1`, stopped once `config.json` appeared: every argument and commit `b14a722`, no token or environment value. A second start with a `log.jsonl` present exited with "already holds a log.jsonl".
- `measure_loss_terms` on the local `A-resnet50-448-sample-s0`, a 1-epoch Mac check (val MSE 0.040), not a kept run: value-matched a = 0.177 and b = 0.341, gradient-matched a = 0.042 and b = 0.160. Not a basis for setting a and b.
- Not run: any AWS job, any full training, anything on test, plan 004's check on arm A seed 1.

## Decisions made

Tuhin, 2026-11-23: do plans 003, 005 and 004 before Suraj confirmed the split, and send both proposals as PRs. Nothing in the proposals is decided.

## Open questions

All for Suraj:
- Confirm the split of plans.
- Decisions 1 to 4 in `plans/README.md`. Arm D's base (decision 1) blocks every arm D run.
- PRs #5 and #6.
- The proposed freeze (Wed 11/25) looks out of reach, since no arm D run has started.

## Next steps

1. Suraj: review and merge #2 to #4, then run plan 004's check on arm A seed 1.
2. Suraj: decide on #5 and #6, and on decisions 1 to 4.
3. Tuhin: a proposal defining the three controls (shuffled-label, strong-cutoff, pathologist-order).
4. Once the base and the a and b rule are set: a short arm D check, then the grid.
