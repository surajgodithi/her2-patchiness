# 2026-11-23: Plans 003 and 005, run settings and the L1 control tests

## Goal

Tuhin: pull the latest repo, list what can be done now, then carry out `plans/003-save-run-settings.md` and `plans/005-l1-control-test.md`.

**For Suraj, in short:**
- Plan 003 is done on branch `plan-003-save-run-settings`, not merged or pushed yet.
- Every run now writes `runs/<name>/config.json` with all its arguments and the code's commit, and training refuses to start in a folder that already holds a `log.jsonl`.
- Plan 005 is done on branch `plan-005-l1-control-test`, also not merged: three tests pin that `--window 1 --min-window 1` makes the stats term exactly per-square L1, so that control is safe to run if you approve it (decision 4).
- The run name is unchanged; arm D naming is still your call.
- Nothing new was on `main` since 2026-11-16, so the split of plans and decisions 1 to 9 are still unconfirmed in the repo.

## What changed (files and why)

- `scripts/train.py`: `code_commit` (from `HER2PATCH_COMMIT`, else git, else None) and `run_config`; `main` writes `config.json` and stops on an existing log. Docstring lists `config.json`.
- `scripts/sagemaker_launch.py`: `job_environment(encoder, commit)` gives every job `HER2PATCH_COMMIT`, since the job's code has no `.git`.
- `tests/test_models.py`: three tests for `run_config` and `code_commit`. `tests/test_sagemaker.py`: the environment test now checks the commit too.
- `tests/test_losses.py` (on the 005 branch): three tests for the L1 control. No loss code changed.
- `plans/README.md`: plan 003 status (005's on its own branch); `plans/tuhin-next-steps.md`: 003 and 005 ticked.

## Commands run and results

- `git pull`: nothing new on `main` (`b14a722`).
- `uv run python -m unittest`: 132 tests, OK (129 before).
- `uv run python -m scripts.sagemaker_launch --help`: exit 0.
- One local `scripts.train --arm A --max-steps 1` into a scratch folder, stopped once `config.json` appeared: it held every argument and commit `b14a722`, and no token or environment value. With a `log.jsonl` placed in that folder, a second start exited at once with "already holds a log.jsonl". Scratch folder deleted.
- On the 005 branch: `uv run python -m unittest tests.test_losses`, 20 tests OK (17 before); all tests 132 OK. The three new tests passed first time, so the L1 equivalence still holds.
- Not run: any AWS job, any full training, anything on test.

## Decisions made

Tuhin, 2026-11-23: do plans 003 and 005 now, before Suraj confirms the split.

## Open questions

- Suraj: confirm the split of plans and decide items 1 to 4 in `plans/README.md`. The proposed freeze (Wed 11/25) looks out of reach, since no arm D run has started.
- Runs from before this change have no `config.json`; their settings are the defaults at their commit.

## Next steps

1. Push both branches and open PRs for Suraj (not done yet). Merged together they give 135 tests.
2. Tuhin: plan 004.
