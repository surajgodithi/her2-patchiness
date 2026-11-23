# 2026-11-23: Plan 003, every run saves its settings

## Goal

Tuhin: pull the latest repo, list what can be done now, then carry out `plans/003-save-run-settings.md`.

**For Suraj, in short:**
- Plan 003 is done on branch `plan-003-save-run-settings`, not merged or pushed yet.
- Every run now writes `runs/<name>/config.json` with all its arguments and the code's commit, and training refuses to start in a folder that already holds a `log.jsonl`.
- The run name is unchanged; arm D naming is still your call.
- Nothing new was on `main` since 2026-11-16, so the split of plans and decisions 1 to 9 are still unconfirmed in the repo.

## What changed (files and why)

- `scripts/train.py`: `code_commit` (from `HER2PATCH_COMMIT`, else git, else None) and `run_config`; `main` writes `config.json` and stops on an existing log. Docstring lists `config.json`.
- `scripts/sagemaker_launch.py`: `job_environment(encoder, commit)` gives every job `HER2PATCH_COMMIT`, since the job's code has no `.git`.
- `tests/test_models.py`: three tests for `run_config` and `code_commit`. `tests/test_sagemaker.py`: the environment test now checks the commit too.
- `plans/README.md`: plan 003 status; `plans/tuhin-next-steps.md`: 003 ticked.

## Commands run and results

- `git pull`: nothing new on `main` (`b14a722`).
- `uv run python -m unittest`: 132 tests, OK (129 before).
- `uv run python -m scripts.sagemaker_launch --help`: exit 0.
- One local `scripts.train --arm A --max-steps 1` into a scratch folder, stopped once `config.json` appeared: it held every argument and commit `b14a722`, and no token or environment value. With a `log.jsonl` placed in that folder, a second start exited at once with "already holds a log.jsonl". Scratch folder deleted.
- Not run: any AWS job, any full training, anything on test.

## Decisions made

Tuhin, 2026-11-23: do plan 003 now, before Suraj confirms the split.

## Open questions

- Suraj: confirm the split of plans and decide items 1 to 4 in `plans/README.md`. The proposed freeze (Wed 11/25) looks out of reach, since no arm D run has started.
- Runs from before this change have no `config.json`; their settings are the defaults at their commit.

## Next steps

1. Push the branch and open a PR for Suraj (not done yet).
2. Tuhin: plan 005, then plan 004.
