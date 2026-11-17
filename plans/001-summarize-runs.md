# Plan 001: One committed script prints every results table, with both readouts

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving to the
> next step. If anything in the "STOP conditions" section occurs, stop and
> report — do not improvise. When done, update the status row for this plan
> in `plans/README.md`.
>
> **Drift check (run first)**: `git diff --stat 6d7bed5..HEAD -- scripts/score_runs.py scripts/score_floors.py scripts/train.py her2patch/floors.py her2patch/metrics.py`
> If any of these changed since this plan was written, compare the
> "Current state" excerpts against the live code before proceeding; on a
> mismatch, treat it as a STOP condition.

## Status

- **Priority**: P1
- **Effort**: S–M
- **Risk**: LOW (adds one script and one test file; changes no existing code)
- **Depends on**: none
- **Category**: dx
- **Planned at**: commit `6d7bed5`, 2026-11-16

## Why this matters

Every results table in `docs/sessions/` so far was made with scratch scripts that were never committed, so no table in the final report can be regenerated. Worse, the tables only show each run at its best epoch, which is the lowest point of a very noisy val curve: arm A's val MSE is 0.0199 at its best epoch but 0.0358 averaged over epochs 3 to 10, level with the true case-mean floor (0.0342). This plan adds one script that reads the `log.jsonl` of any set of runs and prints both readouts side by side, per run and per arm, next to the floors. It changes no metric and no selection rule; the epochs 3 to 10 average is printed as a check, and whether the report uses it is Suraj's open decision.

## Current state

This is a Stanford CS 230 project that predicts a 14 by 14 HER2 stain (DAB) map from an H&E image. Training runs write one folder each.

- `scripts/train.py` — trains one run and appends one JSON line per epoch to `log.jsonl` in the run folder.
- `scripts/score_runs.py` — scores saved val predictions on within-case correlation; has the helper `arm_of` you will reuse.
- `scripts/score_floors.py` — prints the floors' scores; shows how floors are scored on val.
- `her2patch/floors.py`, `her2patch/metrics.py`, `her2patch/cases.py` — floors, metrics and case loading. Do not change them.

**Where runs live.** Runs fetched from S3 sit at `runs/<job>/<run name>/log.jsonl`, for example `runs/A-resnet50-448-sample-s1-20261110-021638/A-resnet50-448-sample-s1/log.jsonl`. `runs/` is in `.gitignore`. It exists on Suraj's Mac and may be absent on other machines.

**One `log.jsonl` line** (keys vary with the commit that made the run):

```json
{"epoch": 1, "steps": 726, "train_loss": 0.0146, "train_s": 244, "val_s": 27, "val_mse": 0.03097,
 "val_mse_per_case": {"wsi002": 0.0012, "wsi013": 0.1695, "wsi015": 0.0099, "wsi018": 0.0044, "wsi022": 0.0003, "wsi025": 0.0005},
 "val_patchiness": {"strong share": 0.0516, "island count": 0.5726, "island size": 6.2134, "Moran's I": 0.2128,
                    "proximity r2": 0.1197, "check: proximity r1": 0.0890, "check: proximity r3": 0.1399},
 "epochs_since_best": 0}
```

Newer runs also have `loss_weights`, `train_terms`, `val_loss`, `val_correlation` (a dict with `"within-case r"`) and `select`. Older runs lack some keys: the 20-epoch run `A-resnet50-448-sample-s0-20261109-210359` has no `epochs_since_best`, and the 448 px arm A and B runs have no `val_correlation`. Treat any missing number as NaN.

**How train.py marks the best epoch** (`scripts/train.py:130-133` and `:263`):

```python
def epochs_since_best(val_mses):
    """Epochs since the lowest val MSE so far; a tie is not a new best, as in the checkpoint rule."""
    return len(val_mses) - 1 - int(np.argmin(val_mses))
...
               "select": args.select, "epochs_since_best": epochs_since_best(selected)}
```

For arm D the first `--warmup-epochs` epochs can never be the best. So the best epoch of a run is **the last row whose `epochs_since_best` is 0**; when a log has no `epochs_since_best` key at all, it is the row with the lowest `val_mse`.

**The helper to reuse** (`scripts/score_runs.py:33-35`):

```python
def arm_of(run_dir):
    """The run name without its seed and job time, e.g. A-resnet50-448-sample."""
    return re.sub(r"-s\d+(-\d{8}-\d{6})?$", "", Path(run_dir).name)
```

**How floors are scored on val** (pattern in `scripts/train.py:140-155` and `scripts/score_floors.py:33-34, 57-64`):

```python
cases = [c for c in load_cases(args.labels, args.scores) if c.split in SPLITS]
fits = fit_floors([c for c in cases if c.split == "train"])
...
real = {c.slide: tile_metrics(c.dab, c.tissue) for c in split_cases}
predictions = floor_predictions(fits, case)          # dict: floor name -> (n, 14, 14) maps
patchiness_errors(case, predictions[n], real[case.slide])   # dict: metric -> mean abs error over the case's tiles
case_mse(case, predictions[n])
within_case_correlation(case, predictions[n])["within-case r"]
```

A split's number is the mean over its cases (`np.nanmean` for patchiness metrics). The three floors that count are `"train mean per score"`, `"true case mean"` and `"hematoxylin x score"`; names starting with `"check:"` are checks and are not needed here.

**Conventions to match** (see `scripts/score_runs.py` as the exemplar):

- A module docstring whose first line says what the script does, then "Run from the repo root" with an example command.
- `argparse` with `description=__doc__.split("\n")[0]`; default paths `data/her2match/labels` and `data/her2match/HER2match_scores.csv`.
- Plain-text tables printed with f-strings. No new dependencies: only numpy and the standard library (no pandas, no matplotlib).
- Tests use `unittest`, in `tests/test_<topic>.py`, classes named `<Thing>Test`, methods named as sentences (`test_ties_share_their_mean_rank`).
- Lines up to about 120 characters.

**Project rules the script must honor** (from `docs/project-brief.md`):

- The test split is held back. This script reads only logs (val numbers) and scores floors on val. Never load or score test cases.
- Metric definitions do not change without Suraj's approval. Call the existing functions; do not reimplement them.

## Commands you will need

| Purpose | Command | Expected on success |
|---|---|---|
| Install | `uv sync` | exit 0 |
| All tests | `uv run python -m unittest` | `OK`, 129 tests before this plan |
| New tests only | `uv run python -m unittest tests.test_summarize` | `OK` |
| Run the script | `uv run python -m scripts.summarize_runs runs/*/*` | tables printed, exit 0 |

## Scope

**In scope** (the only files you should create or modify):

- `scripts/summarize_runs.py` (create)
- `tests/test_summarize.py` (create)
- `plans/README.md` (status row only)

**Out of scope** (do NOT touch):

- `scripts/train.py`, `scripts/score_runs.py`, `scripts/score_floors.py` — import from them, do not edit them.
- Anything under `her2patch/` — metric and floor definitions are fixed.
- `docs/project-brief.md` — Suraj decides what goes in it.
- Any file under `runs/` or `data/`.

## Git workflow

- Branch: `plan-001-summarize-runs`, cut from `main`.
- One commit. Message style matches the repo: one plain imperative sentence, no prefix, e.g. `Add summarize_runs: per-run and per-arm tables at the best epoch and over epochs 3 to 10`.
- Do NOT push or open a PR unless the operator tells you to.

## Steps

### Step 1: Write the pure functions

Create `scripts/summarize_runs.py` with these functions (no I/O except `read_log`):

- `read_log(path)` → list of dicts, one per line of a `log.jsonl`.
- `best_row(rows)` → the best epoch's row: the last row whose `epochs_since_best` equals 0 if every row has that key, otherwise the row with the lowest `val_mse`.
- `numbers(row)` → a flat dict of the reported numbers in one row, in this order: `"val MSE"` (`row["val_mse"]`); one `"MSE wsiNNN"` entry per key of `row["val_mse_per_case"]`; every entry of `row["val_patchiness"]` under its own name; `"within-case r"` from `row["val_correlation"]["within-case r"]`, or NaN when the row has no `val_correlation`.
- `window_mean(rows, first=3, last=10)` → for each name in `numbers`, the mean over the rows whose `epoch` is from `first` to `last` inclusive (use `np.nanmean`; NaN if no row has the number).
- `summarize(rows, first=3, last=10)` → `{"epochs": len(rows), "best epoch": best_row(rows)["epoch"], "at best": numbers(best_row(rows)), "window": window_mean(rows, first, last)}`.
- `arm_table(summaries)` → takes a list of `summarize` results for runs of one arm and returns, for each readout (`"at best"`, `"window"`) and each name, the mean and the sample SD over runs (`np.std(..., ddof=1)`; SD is 0.0 when there is one run).

**Verify**: `uv run python -c "import scripts.summarize_runs"` → exit 0, no output.

### Step 2: Write the tests

Create `tests/test_summarize.py`, modelled on `tests/test_correlation.py`. Build rows by hand with a small helper, e.g.

```python
def row(epoch, val_mse, since_best=None, strong=0.05):
    r = {"epoch": epoch, "val_mse": val_mse, "val_mse_per_case": {"wsi013": val_mse * 6},
         "val_patchiness": {"strong share": strong}}
    if since_best is not None:
        r["epochs_since_best"] = since_best
    return r
```

Cases to cover:

1. `best_row` picks the last row with `epochs_since_best == 0` (rows with values 0, 0, 1, 2 → the second row).
2. `best_row` falls back to the lowest `val_mse` when the key is missing.
3. An arm D style log where the lowest `val_mse` is in a warm-up epoch but `epochs_since_best` marks a later epoch: `best_row` returns the later one. (Rows: epoch 1 val MSE 0.01 with since-best 0, epoch 2 val MSE 0.02 with since-best 1, epoch 3 val MSE 0.03 with since-best 0 → epoch 3.)
4. `window_mean` averages epochs 3 to 10 only: with 12 rows whose `val_mse` equals the epoch number, `"val MSE"` is 6.5.
5. `numbers` gives NaN for `"within-case r"` when `val_correlation` is absent, and the value when present.
6. `arm_table` gives the mean and the `ddof=1` SD over three runs, and SD 0.0 for one run.

**Verify**: `uv run python -m unittest tests.test_summarize` → `OK`, 6 or more tests.

### Step 3: Add `main`

`main()` takes:

- positional `runs` (one or more folders that hold a `log.jsonl`);
- `--first` (default 3) and `--last` (default 10);
- `--min-epochs` (default 10): a run with fewer rows is listed as skipped and left out of every table;
- `--labels`, `--scores` with the usual defaults; `--no-floors` to skip the floor rows.

It prints, in this order:

1. A line per skipped run: its folder and how many epochs it has.
2. **Per run**: folder name of the job (the parent folder's name when the run sits at `runs/<job>/<name>/`, else the folder's own name), epochs, best epoch, then `val MSE`, the five patchiness metrics (`strong share`, `island count`, `island size`, `Moran's I`, `proximity r2`) and `within-case r` — one table for "at the best epoch" and one for "mean of epochs FIRST to LAST".
3. **Per arm** (group runs by `arm_of(<run name folder>)`): the same columns as `mean ± SD (n runs)`, again one table per readout.
4. **Floors on val**, unless `--no-floors`: one row each for `"train mean per score"`, `"true case mean"` and `"hematoxylin x score"`, same columns, computed with the pattern in "Current state". If the labels folder does not exist, print `floors skipped: no labels at <path>` and continue.
5. A closing line: `the best epoch is the lowest point of a noisy val curve; the epochs FIRST to LAST mean is a check, not a selection rule`.

Import `arm_of` from `scripts.score_runs`; import floors and metrics from `her2patch`.

**Verify** (only if `runs/` exists on this machine; otherwise skip to the done criteria and say so in your report): `uv run python -m scripts.summarize_runs runs/*/*` → exit 0 and:

- three runs are listed as skipped: `A-resnet50-448-sample-s0-20261109-205208` (1 epoch), `B-resnet50-448-sample-s0-20261109-225519` (9 epochs), `C-uni2h-448-sample-s0-20261111-010246` (1 epoch);
- the per-arm table at the best epoch shows `A-resnet50-448-sample` val MSE `0.0199 ± 0.0023` (3 runs), `B-resnet50-448-sample` `0.0281 ± 0.0014` (3 runs), `C-uni2h-448-sample` `0.0183 ± 0.0004` (2 runs);
- the per-arm table for epochs 3 to 10 shows val MSE `0.0358 ± 0.0008`, `0.0342 ± 0.0010`, `0.0296 ± 0.0010` for the same three arms, and arm A's `strong share` as `0.0535 ± 0.0020`;
- the floor rows show val MSE `0.0435`, `0.0342`, `0.0430` in the order listed in item 4.

Numbers may differ in the last printed digit from rounding.

### Step 4: Run everything

**Verify**: `uv run python -m unittest` → `OK`, at least 135 tests.

## Test plan

- New file `tests/test_summarize.py` with the six cases in step 2, modelled on `tests/test_correlation.py`.
- No test reads `runs/` or `data/`; every test builds its rows in memory.
- Verification: `uv run python -m unittest` → all pass.

## Done criteria

ALL must hold:

- [ ] `uv run python -m unittest` exits 0 with at least 135 tests
- [ ] `uv run python -m scripts.summarize_runs --help` exits 0
- [ ] If `runs/` exists: the step 3 numbers match
- [ ] `git status --porcelain` lists only `scripts/summarize_runs.py`, `tests/test_summarize.py` and `plans/README.md`
- [ ] `git diff 6d7bed5 -- her2patch scripts/train.py scripts/score_runs.py scripts/score_floors.py` is empty
- [ ] `plans/README.md` status row for 001 updated

## STOP conditions

Stop and report back (do not improvise) if:

- `scripts/score_runs.py` no longer has `arm_of`, or `her2patch/floors.py` no longer has `fit_floors`, `floor_predictions` and `case_mse`.
- The step 3 numbers differ from the expected ones by more than 0.0005. That means either the best-epoch rule or the window is wrong, or the runs on disk differ from the 14 kept runs; report which numbers differ.
- You find you need to edit any out-of-scope file.
- You are tempted to load or score a test case for any reason.

## Maintenance notes

- If Suraj approves the epochs 3 to 10 readout for the report, add a dated line to `docs/project-brief.md` then; this plan deliberately leaves the brief alone.
- Arm D runs share a run name across ablations (window, spread, warm-up are not in the name). Until plan 003 lands and `config.json` exists, group arm D runs by hand. A follow-up could group by `config.json` contents.
- A per-case breakdown of the patchiness metrics needs saved predictions, not logs; that is plan 002's scoring script.
