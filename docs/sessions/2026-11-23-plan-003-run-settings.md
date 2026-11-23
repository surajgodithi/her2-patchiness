# 2026-11-23: Plans 003, 005 and 004: run settings, L1 control tests, loss-term sizes

## Goal

Tuhin: pull the latest repo, list what can be done now, then carry out `plans/003-save-run-settings.md`, `plans/005-l1-control-test.md` and `plans/004-measure-loss-terms.md`.

**For Suraj, in short:**
- Plan 003 is done on branch `plan-003-save-run-settings`, not merged or pushed yet.
- Every run now writes `runs/<name>/config.json` with all its arguments and the code's commit, and training refuses to start in a folder that already holds a `log.jsonl`.
- Plan 005 is done on branch `plan-005-l1-control-test`, also not merged: three tests pin that `--window 1 --min-window 1` makes the stats term exactly per-square L1, so that control is safe to run if you approve it (decision 4).
- Plan 004 is done on branch `plan-004-measure-loss-terms`, not merged: `scripts/measure_loss_terms.py` prints each loss term's value and gradient size per case, and the a and b that would match MSE by each. Its check against your arm A seed 1 numbers was not run, because that run is not on Tuhin's Mac; please run it on `A-resnet50-448-sample-s1` (plan 004, step 3).
- Tuhin's proposal for how a and b are set (decision 2) is in PR #5, `plans/proposal-loss-weights.md`. It suggests a staged 11-run arm A grid, chosen by wins over arm A's seed SD with a val MSE guard. Nothing in it is decided.
- Tuhin's arm D run name proposal is in PR #6, `plans/proposal-arm-d-run-name.md`: keep today's names, and add short tags only for non-default options (e.g. `w1m1` for the L1 control). Nothing in it is decided.
- The run name is unchanged; arm D naming is still your call.
- Nothing new was on `main` since 2026-11-16, so the split of plans and decisions 1 to 9 are still unconfirmed in the repo.

## What changed (files and why)

- `scripts/train.py`: `code_commit` (from `HER2PATCH_COMMIT`, else git, else None) and `run_config`; `main` writes `config.json` and stops on an existing log. Docstring lists `config.json`.
- `scripts/sagemaker_launch.py`: `job_environment(encoder, commit)` gives every job `HER2PATCH_COMMIT`, since the job's code has no `.git`.
- `tests/test_models.py`: three tests for `run_config` and `code_commit`. `tests/test_sagemaker.py`: the environment test now checks the commit too.
- `tests/test_losses.py` (on the 005 branch): three tests for the L1 control. No loss code changed.
- `scripts/measure_loss_terms.py` and `tests/test_measure.py` (on the 004 branch): the script and four tests. No loss code changed.
- `plans/README.md`: status rows for 003, 004 and 005, all kept on this branch so the three branches merge without conflicts; `plans/tuhin-next-steps.md`: 003, 004 and 005 ticked.

## Commands run and results

- `git pull`: nothing new on `main` (`b14a722`).
- `uv run python -m unittest`: 132 tests, OK (129 before).
- `uv run python -m scripts.sagemaker_launch --help`: exit 0.
- One local `scripts.train --arm A --max-steps 1` into a scratch folder, stopped once `config.json` appeared: it held every argument and commit `b14a722`, and no token or environment value. With a `log.jsonl` placed in that folder, a second start exited at once with "already holds a log.jsonl". Scratch folder deleted.
- On the 005 branch: `uv run python -m unittest tests.test_losses`, 20 tests OK (17 before); all tests 132 OK. The three new tests passed first time, so the L1 equivalence still holds.
- On the 004 branch: `uv run python -m unittest tests.test_measure`, 4 tests OK; all tests 133 OK. `measure_loss_terms --help` offers only train and val.
- `measure_loss_terms` on the local `A-resnet50-448-sample-s0` predictions, a 1-epoch Mac check (val MSE 0.040), not a kept run: mean over val cases, gradient size Moran/MSE 23.7 and stats/MSE 6.2; value-matched a = 0.177, b = 0.341; gradient-matched a = 0.042, b = 0.160. These differ from the audit's arm A s1 numbers, as expected for a 1-epoch model, and should not be used to set a and b.
- Not run: any AWS job, any full training, anything on test.

## Decisions made

Tuhin, 2026-11-23: do plans 003 and 005 now, before Suraj confirms the split.

## Open questions

- Suraj: confirm the split of plans and decide items 1 to 4 in `plans/README.md`. The proposed freeze (Wed 11/25) looks out of reach, since no arm D run has started.
- Runs from before this change have no `config.json`; their settings are the defaults at their commit.

## Next steps

1. Suraj reviews and merges the three PRs: #2 (plan 003, which also holds the status rows and this note), #3 (plan 005) and #4 (plan 004). Merged together, they give 139 tests. The repo has no CI.
2. Suraj: plan 004's step 3 check on arm A seed 1.
3. Suraj: decide on the a and b proposal (PR #5) and the run name proposal (PR #6).
4. Tuhin: a proposal for the three controls.
