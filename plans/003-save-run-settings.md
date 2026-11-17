# Plan 003: Every run saves its settings, and a run never appends to an old log

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving to the
> next step. If anything in the "STOP conditions" section occurs, stop and
> report — do not improvise. When done, update the status row for this plan
> in `plans/README.md`.
>
> **Drift check (run first)**: `git diff --stat 6d7bed5..HEAD -- scripts/train.py scripts/sagemaker_launch.py tests/test_sagemaker.py tests/test_models.py`
> If any of these changed since this plan was written, compare the
> "Current state" excerpts against the live code before proceeding; on a
> mismatch, treat it as a STOP condition.

## Status

- **Priority**: P1
- **Effort**: S
- **Risk**: LOW–MED (touches the training script and the AWS launcher; no numeric behaviour changes)
- **Depends on**: none
- **Category**: tech-debt
- **Planned at**: commit `6d7bed5`, 2026-11-16

## Why this matters

The next two weeks of this project are a grid of arm D runs plus ablations that differ only in settings such as `--window`, `--spread`, `--warmup-epochs`, `--moran-variance` and `--select`. None of those is in the run name, and the run folder does not record them: a stats-only ablation and the plain L1 control (`--window 1 --min-window 1`) would both be named `DA-resnet50-448-sample-a0-b0p3-s0` and be indistinguishable on disk. The settings exist only in AWS job metadata. Separately, `log.jsonl` is opened in append mode, so a second local run with the same name silently mixes two runs in one log. This plan makes every run write a `config.json` with all its settings and the code commit, and makes training refuse to start in a folder that already holds a log.

## Current state

- `scripts/train.py` — training script; builds the run name, creates the folder, appends to `log.jsonl`.
- `scripts/sagemaker_launch.py` — starts the same training as an AWS SageMaker job from the code at `HEAD`; builds the job's environment variables.
- `scripts/sagemaker_entry.py` — runs inside the job and passes its environment through to `scripts.train`. No change needed.
- `tests/test_sagemaker.py`, `tests/test_models.py` — tests for the two scripts.

**Run name** (`scripts/train.py:59-67`) — leave it exactly as it is; the arm D naming scheme is Suraj's undecided call:

```python
def run_name(args):
    """arm-encoder-size-balance-seed; arm D adds its base arm and loss weights, with p for the decimal point
    (SageMaker job names allow no dots), e.g. DA-resnet50-448-sample-a0p5-b2-s0."""
    if args.arm == "D":
        def weight(w):
            return f"{w:g}".replace(".", "p")
        return (f"D{args.base}-{args.encoder}-{args.size}-{args.balance}"
                f"-a{weight(args.moran_weight)}-b{weight(args.stats_weight)}-s{args.seed}")
    return f"{args.arm}-{args.encoder}-{args.size}-{args.balance}-s{args.seed}"
```

**Where the folder is made** (`scripts/train.py:202-211`):

```python
    base = base_arm(args.arm, args.base)
    args.encoder = resolve_encoder(base, args.encoder)
    loss_options = dict(window=args.window, spread=args.spread, moran_variance=args.moran_variance,
                        min_window=args.min_window)

    name = run_name(args)
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = pick_device()
```

**Where the log is appended** (`scripts/train.py:264-265`):

```python
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
```

`args` holds `pathlib.Path` values for `labels`, `scores`, `tiles` and `out`; everything else is a str, int, float or None.

**The launcher's environment** (`scripts/sagemaker_launch.py:68-70`):

```python
def job_environment(encoder):
    """Environment variables for the job: for UNI2-h, the secret's name (not the token) and where weights go."""
    return {"HF_TOKEN_SECRET": HF_SECRET, "HF_HOME": HF_HOME} if encoder == UNI2H else {}
```

and its call site (`scripts/sagemaker_launch.py:138, 157-159`):

```python
    commit = run("git", "rev-parse", "--short", "HEAD")
...
    request = training_request(job, train_args, bucket, f"arn:aws:iam::{account}:role/{ROLE}", code_uri,
                               args.region, args.instance, args.max_hours, commit,
                               environment=job_environment(args.encoder))
```

Inside the job the code is unpacked from a `git archive`, so there is no `.git` folder and `git rev-parse` fails there. That is why the launcher must hand the commit to the job as an environment variable.

**The existing test that pins `job_environment`** (`tests/test_sagemaker.py:63-68`) — you will update it:

```python
    def test_only_uni2h_jobs_get_the_secret_name_and_never_a_token(self):
        self.assertEqual(job_environment("resnet50"), {})
        env = job_environment("uni2h")
        self.assertEqual(env["HF_TOKEN_SECRET"], HF_SECRET)
        self.assertNotIn("HF_TOKEN", env)
        self.assertTrue(env["HF_HOME"].startswith("/opt/ml/"))  # weights land on the job's 50 GB volume
```

**Conventions**: functions take their environment as a parameter with `os.environ` as the default so tests can pass a dict (see `uv_env(environ=os.environ, ...)` and `hf_token_env(environ=os.environ, fetch=secret_string)` in `scripts/sagemaker_entry.py:41, 62`). Tests are `unittest`, methods named as sentences. No new dependencies. Lines up to about 120 characters.

**Security rule**: `config.json` must never hold a secret. It records `vars(args)` and a commit hash only — never the environment. The Hugging Face token reaches training as the `HF_TOKEN` environment variable; do not write environment variables to disk.

## Commands you will need

| Purpose | Command | Expected on success |
|---|---|---|
| Install | `uv sync` | exit 0 |
| All tests | `uv run python -m unittest` | `OK`, 129 tests before this plan |
| Two test files | `uv run python -m unittest tests.test_models tests.test_sagemaker` | `OK` |

## Scope

**In scope**:

- `scripts/train.py`
- `scripts/sagemaker_launch.py`
- `tests/test_models.py`
- `tests/test_sagemaker.py`
- `plans/README.md` (status row only)

**Out of scope** (do NOT touch):

- `run_name` — its format is an open decision of Suraj's; do not add settings to the name.
- Any training behaviour: the loss, the optimizer, the loop, early stopping, what `log.jsonl` rows contain.
- `scripts/sagemaker_entry.py` — it already passes environment variables through (`uv_env` drops only `PYTHONPATH`, `PYTHONHOME` and `LD_LIBRARY_PATH`).
- `docs/project-brief.md`.
- Launching any AWS job.

## Git workflow

- Branch: `plan-003-save-run-settings`, cut from `main`.
- One commit. Message style: one plain imperative sentence, e.g. `Save each run's settings and commit to config.json, and refuse to reuse a folder that holds a log`.
- Do NOT push or open a PR unless the operator tells you to. Do NOT run `scripts.sagemaker_launch`.

## Steps

### Step 1: Add `run_config` and `code_commit` to `scripts/train.py`

Add `import os` and `import subprocess` to the imports, and two functions near `run_name`:

```python
COMMIT_ENV = "HER2PATCH_COMMIT"


def code_commit(environ=os.environ, git=None):
    """The commit of the running code: from the launcher's environment variable, else from git, else None."""
    if environ.get(COMMIT_ENV):
        return environ[COMMIT_ENV]
    git = git or (lambda: subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                         text=True, check=True).stdout.strip())
    try:
        return git()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_config(args, commit):
    """What config.json holds: every argument (paths as strings) and the code's commit. Never the environment."""
    return {"args": {k: str(v) if isinstance(v, Path) else v for k, v in sorted(vars(args).items())},
            "commit": commit}
```

**Verify**: `uv run python -c "from scripts.train import run_config, code_commit; print(code_commit({'HER2PATCH_COMMIT': 'abc'}))"` → prints `abc`.

### Step 2: Refuse an existing log, then write `config.json`

In `main`, replace the line `out.mkdir(parents=True, exist_ok=True)` with:

```python
    if (out / "log.jsonl").exists():
        raise SystemExit(f"{out} already holds a log.jsonl: move or delete that folder, or pass another --out")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.json", "w") as f:
        json.dump(run_config(args, code_commit()), f, indent=1)
```

This sits after `args.encoder = resolve_encoder(...)`, so the saved encoder is the resolved one. Also add one line to the module docstring's list of run files, after the `log.jsonl` entry:

```
    config.json            every argument of the run and the code's commit
```

**Verify**: `uv run python -m unittest tests.test_models` → `OK` (nothing existing breaks).

### Step 3: The launcher hands the commit to the job

In `scripts/sagemaker_launch.py`:

1. Change `job_environment` to take the commit and always return it:

```python
def job_environment(encoder, commit):
    """Environment variables for the job: the code's commit, and for UNI2-h the secret's name (not the token)
    and where weights go."""
    env = {COMMIT_ENV: commit}
    if encoder == UNI2H:
        env.update({"HF_TOKEN_SECRET": HF_SECRET, "HF_HOME": HF_HOME})
    return env
```

2. Import `COMMIT_ENV` on the existing import line: `from scripts.train import COMMIT_ENV, base_arm, resolve_encoder, run_name as train_run_name`.
3. Update the call site to `environment=job_environment(args.encoder, commit)`.

**Verify**: `uv run python -m scripts.sagemaker_launch --help` → exit 0 (this only prints help; it contacts nothing).

### Step 4: Tests

In `tests/test_sagemaker.py`, replace `test_only_uni2h_jobs_get_the_secret_name_and_never_a_token` with:

```python
    def test_every_job_gets_the_commit_and_only_uni2h_jobs_the_secret_name_never_a_token(self):
        self.assertEqual(job_environment("resnet50", "abc1234"), {"HER2PATCH_COMMIT": "abc1234"})
        env = job_environment("uni2h", "abc1234")
        self.assertEqual(env["HER2PATCH_COMMIT"], "abc1234")
        self.assertEqual(env["HF_TOKEN_SECRET"], HF_SECRET)
        self.assertNotIn("HF_TOKEN", env)
        self.assertTrue(env["HF_HOME"].startswith("/opt/ml/"))  # weights land on the job's 50 GB volume
```

In `tests/test_models.py`, add `code_commit` and `run_config` to the `from scripts.train import (...)` line and add a class:

```python
class RunConfigTest(unittest.TestCase):
    def test_every_argument_is_saved_with_paths_as_strings(self):
        args = Namespace(arm="D", base="A", window=1, min_window=1, moran_weight=0.0, out=Path("runs"))
        config = run_config(args, "abc1234")
        self.assertEqual(config["commit"], "abc1234")
        self.assertEqual(config["args"]["window"], 1)
        self.assertEqual(config["args"]["out"], "runs")
        json.dumps(config)  # must be plain JSON

    def test_commit_comes_from_the_launcher_before_git(self):
        self.assertEqual(code_commit({"HER2PATCH_COMMIT": "abc1234"}, git=lambda: self.fail("asked git")), "abc1234")

    def test_commit_falls_back_to_git_then_to_none(self):
        self.assertEqual(code_commit({}, git=lambda: "def5678"), "def5678")

        def no_git():
            raise OSError("no git")
        self.assertIsNone(code_commit({}, git=no_git))
```

Add `import json` and `from pathlib import Path` to that test file's imports if they are not there.

**Verify**: `uv run python -m unittest` → `OK`, 132 tests.

### Step 5: Check the real behaviour without training

Skip if `data/her2match/labels` is missing, and say so.

```
uv run python -m scripts.train --arm A --max-steps 1 --workers 0 --out /tmp/her2patch-plan003
```

This trains one step and scores val once (several minutes on a Mac; you may stop it with Ctrl-C as soon as the first `step`/`epoch` output or a minute has passed — `config.json` is written before training starts).

**Verify**: `cat /tmp/her2patch-plan003/A-resnet50-448-sample-s0/config.json` shows `"arm": "A"`, `"encoder": "resnet50"`, `"window": 5`, `"select": "val_mse"` and a 7-character `"commit"`. Then, if the run reached the end of its epoch so that a `log.jsonl` exists, run the same command again → it exits at once with `already holds a log.jsonl`. Finally `rm -r /tmp/her2patch-plan003`.

## Test plan

- `tests/test_sagemaker.py`: one test replaced (step 4).
- `tests/test_models.py`: new `RunConfigTest` with three tests.
- Verification: `uv run python -m unittest` → `OK`, 132 tests.

## Done criteria

ALL must hold:

- [ ] `uv run python -m unittest` exits 0 with 132 tests
- [ ] `grep -n "config.json" scripts/train.py` shows the write in `main` and the docstring line
- [ ] `grep -n "def run_name" -A 8 scripts/train.py` is unchanged from the excerpt above
- [ ] `grep -rn "environ" scripts/train.py` shows `environ` used only inside `code_commit` (nothing writes the environment to disk)
- [ ] `git status --porcelain` lists only the four in-scope code files and `plans/README.md`
- [ ] No AWS command was run
- [ ] `plans/README.md` status row for 003 updated

## STOP conditions

Stop and report back (do not improvise) if:

- `job_environment` is called from anywhere other than `scripts/sagemaker_launch.py:159` and `tests/test_sagemaker.py` (`grep -rn job_environment .` to check).
- `vars(args)` turns out to hold a value that `json.dump` rejects after the `Path` conversion.
- Any existing test other than the one named in step 4 fails.
- You are about to launch an AWS job to "check" the change. Do not; the unit tests cover the launcher.

## Maintenance notes

- Runs made before this change have no `config.json`; their settings are the defaults at their commit, which the job's `commit` tag in AWS records.
- When Suraj settles the arm D run name, `run_name` may grow new parts; `config.json` stays the full record either way.
- `scripts/summarize_runs.py` (plan 001) groups runs by name. Once arm D ablations exist, grouping should read `config.json` instead.
- A reviewer should confirm that `config.json` cannot contain `HF_TOKEN` or any other environment value.
