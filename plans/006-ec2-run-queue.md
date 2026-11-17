# Plan 006: A queue of training runs on one EC2 instance that shuts itself down

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving to the
> next step. If anything in the "STOP conditions" section occurs, stop and
> report — do not improvise. When done, update the status row for this plan
> in `plans/README.md`.
>
> **This plan has two parts.** Part A (steps 1 to 4) is code and tests you
> write and verify locally. Part B is a checklist for Suraj to run on AWS by
> hand. **You must not run any `aws` command, launch an instance, or change
> anything in an AWS account.**
>
> **Drift check (run first)**: `git diff --stat 6d7bed5..HEAD -- scripts/sagemaker_entry.py scripts/sagemaker_launch.py scripts/train.py tests/test_sagemaker.py`
> If any of these changed since this plan was written, compare the
> "Current state" excerpts against the live code before proceeding; on a
> mismatch, treat it as a STOP condition.

## Status

- **Priority**: P3 (optional: do it only if Suraj decides to use EC2)
- **Effort**: M
- **Risk**: MED (an EC2 instance bills until it is stopped; the shutdown logic is the point of the plan)
- **Depends on**: plans/003-save-run-settings.md (so EC2 runs record their settings and commit)
- **Category**: dx
- **Planned at**: commit `6d7bed5`, 2026-11-16

## Why this matters

Training has run as AWS SageMaker jobs, one at a time, because the EC2 GPU quota was 0. Suraj reported on 2026-11-16 that EC2 is now approved. An EC2 instance lets the long arm C runs (about 9 to 11 hours each) overlap with the short arm A runs on SageMaker, and it does not depend on a laptop login staying alive: on 2026-11-11 an expired login left the GPU idle for 6.5 hours between queued jobs. The danger is cost: SageMaker stops billing when a job ends, but an EC2 instance bills until someone stops it. This plan adds a small queue runner that trains a list of runs one after another, copies each run's files to the project's S3 bucket, and shuts the machine down when the queue ends, fails, or passes a time limit.

## Current state

- `scripts/train.py` — trains one run. It runs anywhere: `python -m scripts.train --arm A --seed 0 --out <folder>` writes `<folder>/<run name>/` with `log.jsonl`, `best.pt`, `val_predictions.npz`. It reads `data/her2match/labels`, `data/her2match/HER2match_scores.csv` and `data/her2match/tiles/HE/<split>/<name>.jpg` by default.
- `scripts/sagemaker_launch.py` — SageMaker launcher. Its docstring (lines 26–31) records the one-time AWS setup:

```
One-time AWS setup, done 2026-11-09 in us-east-1: bucket her2patch-<account>
holding data/he_tiles.tar (the H&E tiles folder as a tar), data/labels/ and
data/HER2match_scores.csv; IAM role her2patch-sagemaker, which SageMaker
assumes to read and write that bucket. Added 2026-11-10: secret
her2patch/hf-token (the Hugging Face token, stored by Suraj) and the role's
policy her2patch-hf-token, which can read that one secret only.
```

  SageMaker jobs copy run files to `s3://<bucket>/runs/<job>/`, and people fetch them to `runs/<job>/` locally. Keep that layout.

- `scripts/sagemaker_entry.py` — runs inside a SageMaker job. Two pieces to reuse or mirror:

```python
def hf_token_env(environ=os.environ, fetch=secret_string):
    """{"HF_TOKEN": token} when the job names a Hugging Face token secret (UNI2-h jobs), else {}."""
    name = environ.get("HF_TOKEN_SECRET")
    return {"HF_TOKEN": fetch(name)} if name else {}
```

  (`scripts/sagemaker_entry.py:62-65`; its default `fetch` uses `boto3`, which is **not** in this project's `uv.lock`, so on EC2 pass a `fetch` that calls the AWS CLI instead.) The tar is unpacked so that `HE/` is at the top of the target folder (`scripts/sagemaker_entry.py:75-77`):

```python
    if not (TILES / "HE").is_dir():
        with tarfile.open(DATA / "he_tiles.tar") as tar:
            tar.extractall(TILES, filter="data")
```

- `tests/test_sagemaker.py` — the exemplar for testing this kind of script: every function takes its collaborators as parameters (an `environ` dict, a `fetch` function) so tests never touch AWS. Example (`tests/test_sagemaker.py:71-76`):

```python
class HfTokenEnvTest(unittest.TestCase):
    def test_token_is_fetched_from_the_named_secret(self):
        asked = []
        env = hf_token_env({"HF_TOKEN_SECRET": "her2patch/hf-token"}, fetch=lambda name: asked.append(name) or "tok")
        self.assertEqual(env, {"HF_TOKEN": "tok"})
        self.assertEqual(asked, ["her2patch/hf-token"])
```

- Arm C (UNI2-h) needs a Hugging Face token as the `HF_TOKEN` environment variable. The token lives in the AWS secret `her2patch/hf-token`.
- After plan 003, `scripts/train.py` reads the code's commit from the environment variable `HER2PATCH_COMMIT` when there is no `.git` folder.

**Security rules** (hard):

- The token is never printed, never written to a file, never put in a command line. It is passed to the training process through its environment only.
- No AWS account id, key or token appears in any file you write. The bucket name is an argument.

**Conventions**: module docstring with a first-line summary and usage; `argparse` with `description=__doc__.split("\n")[0]`; no new dependencies (standard library only for the queue's own logic); tests in `unittest`, methods named as sentences; lines up to about 120 characters. There are no shell scripts in the repo yet; keep the one below short and plain.

## Commands you will need

| Purpose | Command | Expected on success |
|---|---|---|
| Install | `uv sync` | exit 0 |
| All tests | `uv run python -m unittest` | `OK` (129 tests at `6d7bed5`; more if other plans landed) |
| New tests | `uv run python -m unittest tests.test_ec2_queue` | `OK` |
| Shell syntax | `bash -n scripts/ec2_setup.sh` | exit 0, no output |

## Scope

**In scope**:

- `scripts/ec2_queue.py` (create)
- `scripts/ec2_setup.sh` (create)
- `tests/test_ec2_queue.py` (create)
- `plans/README.md` (status row only)

**Out of scope** (do NOT touch):

- `scripts/train.py`, `scripts/sagemaker_launch.py`, `scripts/sagemaker_entry.py` — import `hf_token_env`, edit nothing.
- `pyproject.toml`, `uv.lock` — no new dependency (in particular, do not add `boto3`).
- Any AWS resource: no instance, role, policy, quota or secret is created or changed by you.
- `docs/project-brief.md`.

## Git workflow

- Branch: `plan-006-ec2-run-queue`, cut from `main`.
- One commit, e.g. `Add ec2_queue: run a list of training runs on one instance, copy them to S3 and shut down`.
- Do NOT push or open a PR unless the operator tells you to.

## Steps (Part A: code)

### Step 1: The pure functions of `scripts/ec2_queue.py`

```python
def read_queue(text):
    """One run per line: the arguments for scripts.train. Blank lines and lines starting with # are skipped."""
    # shlex.split each kept line -> list of argument lists

def job_folder(index, now):
    """ec2-YYYYMMDD-HHMMSS-<index>, the run's folder under runs/ and its prefix in S3."""

def train_command(args, out, python=sys.executable):
    """[python, "-m", "scripts.train", *args, "--out", str(out)]; --out comes last so the queue's folder wins."""

def sync_command(folder, bucket):
    """["aws", "s3", "sync", "--only-show-errors", f"{folder}/", f"s3://{bucket}/runs/{folder.name}/"]"""

def shutdown_command(minutes=None):
    """["sudo", "shutdown", "-h", "now"] or, with minutes, ["sudo", "shutdown", "-h", f"+{minutes}"]."""

def child_env(environ, commit=None, token=None):
    """The training process's environment: a copy of environ, plus HER2PATCH_COMMIT and HF_TOKEN when given."""

def run_queue(runs, runs_dir, bucket, env, now, call):
    """Train each run in turn, then copy its folder to S3 whether it passed or failed. Returns [(folder, returncode)].

    call(command, env=None, log=None) runs one command and returns its exit code; a failed run does not
    stop the queue, and a failed copy is reported but does not stop it either.
    """
```

`run_queue` details: for run `i` (from 1), `folder = runs_dir / job_folder(i, now())`; create it; `call(train_command(args, folder), env=env, log=folder / "train.log")`; then `call(sync_command(folder, bucket))`; collect the training exit code.

**Verify**: `uv run python -c "import scripts.ec2_queue"` → exit 0.

### Step 2: Tests

Create `tests/test_ec2_queue.py`:

1. `read_queue` skips blanks and `#` lines and splits quoted arguments: `"--arm A --seed 0\n\n# later\n--arm D --base C --moran-weight 0.01\n"` → two runs, the second `["--arm", "D", "--base", "C", "--moran-weight", "0.01"]`.
2. `job_folder(2, datetime(2026, 11, 20, 8, 5, 3, tzinfo=timezone.utc))` → `"ec2-20261120-080503-2"`.
3. `train_command(["--arm", "A", "--out", "elsewhere"], Path("runs/x"), python="py")` ends with `["--out", "runs/x"]` and starts with `["py", "-m", "scripts.train"]`.
4. `sync_command(Path("runs/ec2-1"), "b")` ends with `["runs/ec2-1/", "s3://b/runs/ec2-1/"]`.
5. `shutdown_command()` and `shutdown_command(90)` give the two forms above.
6. `child_env({"PATH": "/bin"}, commit="abc1234", token="tok")` has both extra keys; with neither given it equals the input; the input dict is not modified.
7. `run_queue` with a fake `call` that records commands and returns 1 for the first training command and 0 otherwise: both runs are trained, each is followed by its sync, and the result is `[(folder1, 1), (folder2, 0)]`. Use `tempfile.TemporaryDirectory()` for `runs_dir` and a counter-based `now`.
8. The token never appears in a command: in the `run_queue` test, pass `env=child_env({}, token="SECRET")` and assert `"SECRET"` is in no recorded command's arguments.

**Verify**: `uv run python -m unittest tests.test_ec2_queue` → `OK`, 8 tests.

### Step 3: `main`

Usage:

```
uv run python -m scripts.ec2_queue queue.txt --bucket <bucket> --max-hours 24
```

Arguments: positional `queue` (text file); `--bucket` (required); `--max-hours` (float, required); `--runs-dir` (default `runs`); `--commit` (optional; sets `HER2PATCH_COMMIT` for training); `--hf-secret` (optional; name of the AWS secret holding the Hugging Face token, needed for arm C); `--region` (default `us-east-1`); `--no-shutdown` (flag, for trying the queue on a laptop).

Order of work in `main`:

1. Read the queue. If it is empty, exit with a message, before anything else.
2. Unless `--no-shutdown`: run `shutdown_command(minutes=int(max_hours * 60))` first. This schedules a shutdown that fires even if this script crashes. If that command fails, exit: an instance that cannot schedule its own shutdown must not start training.
3. If `--hf-secret` is given, get the token with `hf_token_env({"HF_TOKEN_SECRET": name}, fetch=cli_secret)` where `cli_secret(name)` runs `["aws", "secretsmanager", "get-secret-value", "--secret-id", name, "--query", "SecretString", "--output", "text", "--region", region]` with `capture_output=True` and returns its stripped stdout. Never print it.
4. In a `try`, call `run_queue(...)` with a real `call` that uses `subprocess.run(command, env=env, stdout=<log file or None>, stderr=subprocess.STDOUT if log else None).returncode`, and `now=lambda: datetime.now(timezone.utc)`. Print one line per run when it starts and when it ends (folder, exit code); never print the environment.
5. In `finally`: unless `--no-shutdown`, run `shutdown_command()`.

**Verify**: `uv run python -m scripts.ec2_queue --help` → exit 0. Then, on your own machine, a dry run that trains nothing:

```
printf '# empty\n' > /tmp/empty-queue.txt
uv run python -m scripts.ec2_queue /tmp/empty-queue.txt --bucket none --max-hours 1 --no-shutdown
```

→ exits non-zero with the "empty queue" message and runs no `aws` or `shutdown` command.

### Step 4: `scripts/ec2_setup.sh`

```bash
#!/usr/bin/env bash
# One-time setup on a fresh EC2 GPU instance. Run from the repo root:
#     bash scripts/ec2_setup.sh <bucket>
# Copies the labels, scores and H&E tiles from the project's S3 bucket to data/her2match/,
# installs the packages pinned in uv.lock, and checks that PyTorch sees the GPU.
set -euo pipefail
bucket="$1"
mkdir -p data/her2match/tiles
aws s3 sync --only-show-errors "s3://$bucket/data/" data/her2match/
if [ ! -d data/her2match/tiles/HE ]; then
    tar -xf data/her2match/he_tiles.tar -C data/her2match/tiles
fi
python3 -m pip install --quiet uv
python3 -m uv sync --frozen
python3 -m uv run --frozen python -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print(torch.cuda.get_device_name(0))"
ls data/her2match/labels | wc -l
```

**Verify**: `bash -n scripts/ec2_setup.sh` → exit 0, no output. Do not run the script.

## Test plan

- `tests/test_ec2_queue.py`, 8 tests (step 2), modelled on `tests/test_sagemaker.py`.
- No test calls `aws`, `sudo` or `shutdown`: every command goes through the injected `call`.
- Verification: `uv run python -m unittest` → `OK`.

## Done criteria (Part A)

ALL must hold:

- [ ] `uv run python -m unittest` exits 0, including 8 new tests
- [ ] `bash -n scripts/ec2_setup.sh` exits 0
- [ ] `grep -n "print" scripts/ec2_queue.py` shows no line that prints `env`, a token, or a secret's value
- [ ] `grep -rn "boto3" scripts/ec2_queue.py pyproject.toml` returns nothing
- [ ] `git diff 6d7bed5 -- scripts/train.py scripts/sagemaker_launch.py scripts/sagemaker_entry.py pyproject.toml uv.lock` shows only what other plans changed, nothing from this one
- [ ] `git status --porcelain` lists only the three new files and `plans/README.md`
- [ ] No `aws`, `sudo` or `shutdown` command was run
- [ ] `plans/README.md` status row for 006 set to `DONE (code); AWS checklist waits for Suraj`

## STOP conditions

Stop and report back (do not improvise) if:

- A step seems to need `boto3` or any other new package.
- `hf_token_env` in `scripts/sagemaker_entry.py` no longer takes a `fetch` parameter.
- You find yourself about to run `aws`, `sudo shutdown`, or the setup script, for any reason.
- A test can only pass by putting the token into a command line or a file.

## Part B: checklist for Suraj (by hand; not for an executor)

Nothing here has been run. Every price, quota and image name must be looked up live on the day; do not copy numbers from memory or from this file.

1. `aws login --profile her2`.
2. **Quota.** In the Service Quotas console for EC2, find "Running On-Demand G and VT instances" in us-east-1. A g6.xlarge needs 4 vCPUs.
3. **Price.** Look up the current g6.xlarge on-demand price in us-east-1 (the brief recorded $0.8048 an hour, effective 2026-11-01).
4. **Image.** Pick a current AWS Deep Learning AMI for GPU with an NVIDIA driver on Ubuntu from the EC2 console's AMI catalog. The project installs its own PyTorch through `uv`, so only the driver matters.
5. **Role.** The instance needs an instance profile that can read and write the project bucket and, for arm C, read the secret `her2patch/hf-token`. The existing role `her2patch-sagemaker` is for SageMaker to assume and will not attach to an instance as it is. Creating the profile is an account change that is Suraj's to make.
6. **Launch** one g6.xlarge with about 150 GB of disk, shutdown behaviour "stop", and SSH access from your address only.
7. **Code.** From the laptop: `git archive --format=tar.gz HEAD | ssh <host> 'mkdir -p her2patch && tar -xz -C her2patch'`, and note `git rev-parse --short HEAD` for `--commit`.
8. **Setup.** On the instance, in `her2patch/`: `bash scripts/ec2_setup.sh <bucket>`. It should end by printing the GPU's name and `17` (label files). If PyTorch cannot load CUDA, the fix used on SageMaker is in `scripts/sagemaker_entry.py` (`uv_env`, `nvidia_lib_dirs`).
9. **Rehearsal, before any long run.** A queue with the single line `--arm A --max-steps 300`, run inside `tmux` with `--max-hours 1`. Check that the run's folder appears under `s3://<bucket>/runs/ec2-…/` and that the instance stops by itself.
10. **Real queue.** For arm C lines add `--hf-secret her2patch/hf-token`. Give `--max-hours` some slack over the expected total (an arm C run took 8.8 and 11 hours).
11. **Afterwards.** A stopped instance still bills for its disk. Terminate it when the runs are fetched and checked.

## Maintenance notes

- If the queue script itself is killed (not just a run), the scheduled shutdown from step 3.2 still fires at `--max-hours`. That is the only protection in that case, so set it honestly.
- Run files are copied to S3 only after each run ends. If the instance dies mid-run, that run is lost; SageMaker, by contrast, copies while it runs. For 10-hour arm C runs, a follow-up could add a periodic copy.
- Runs land at `runs/ec2-<time>-<n>/<run name>/`, the same two-level layout as SageMaker runs, so `scripts/score_runs.py` and plan 001's `summarize_runs` read them unchanged.
- Add a dated line to `docs/project-brief.md` once EC2 is actually used; the brief still says the EC2 GPU quota is 0.
- A reviewer should trace every path by which the token could reach a log, a file or a command line, and confirm there is none.
