# Plan 002: Predict and score any split from a saved checkpoint

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving to the
> next step. If anything in the "STOP conditions" section occurs, stop and
> report — do not improvise. When done, update the status row for this plan
> in `plans/README.md`.
>
> **Drift check (run first)**: `git diff --stat 6d7bed5..HEAD -- scripts/train.py scripts/score_runs.py her2patch/models.py her2patch/data.py her2patch/floors.py her2patch/metrics.py`
> If any of these changed since this plan was written, compare the
> "Current state" excerpts against the live code before proceeding; on a
> mismatch, treat it as a STOP condition.

## Status

- **Priority**: P1
- **Effort**: M
- **Risk**: MED (it builds the path that will one day touch the held-back test split; the guard in step 1 is the safeguard)
- **Depends on**: none
- **Category**: direction
- **Planned at**: commit `6d7bed5`, 2026-11-16

## Why this matters

The final report's headline is held-out patchiness error on the test split, and today nothing in the repo can produce it. `scripts/train.py` saves predictions only for val, only at the best epoch, and only while training. No script loads a `best.pt` and predicts another split, and no script prints a per-case table of every metric for a model next to the floors. This plan adds both: `scripts/predict.py` (checkpoint in, predictions out, for train, val or test) and `scripts/score_predictions.py` (predictions in, per-case MSE, patchiness error and within-case correlation out, next to the floors). You build and verify them on **val only**. Test is run once, later, by Suraj.

## Current state

The project predicts a 14 by 14 HER2 stain (DAB) map from an H&E tile. Splits are by case: 6 train, 6 val, 5 test. Models are "arms": A is a fine-tuned ResNet-50, B a frozen ResNet-50, C a frozen UNI2-h ViT; D retrains one of those (its "base") with an extra loss.

Files and roles:

- `scripts/train.py` — training. Has `predict`, `pick_device`, `resolve_encoder`, `ARMS`, `SIZES`, `weights_to_save`, `score_val`. Import from it; do not edit it.
- `her2patch/models.py` — `ResNetEncoder`, `UNI2Encoder`, `StainMapModel`, `UNI2H`.
- `her2patch/data.py` — `make_loader`.
- `her2patch/cases.py` — `load_cases`; a `Case` has `slide`, `split`, `score`, `dab`, `hema`, `tissue`, `name`.
- `her2patch/floors.py` — `fit_floors`, `floor_predictions`, `case_mse`.
- `her2patch/metrics.py` — `tile_metrics`, `patchiness_errors`, `within_case_correlation`.
- `scripts/score_runs.py` — has `align` and `arm_of`, which you reuse.

**What a checkpoint holds** (`scripts/train.py:110-112` and `:273`):

```python
def weights_to_save(model, arm):
    """What best.pt holds: arm C keeps only the decoder, so UNI2-h's weights are never copied."""
    return model.decoder.state_dict() if arm == "C" else model.state_dict()
...
            torch.save(weights_to_save(model, base), out / "best.pt")
```

`base` is the baseline arm (for arm D, its `--base`). So a base A or B checkpoint is the whole model's `state_dict` (364 keys, starting `encoder.mean`, `encoder.std`), and a base C checkpoint is the decoder's `state_dict` only.

**How the model is built in training** (`scripts/train.py:55-56, 222`):

```python
ARMS = {"A": False, "B": True, "C": True}  # baseline arm: encoder frozen
SIZES = {448: 2, 224: 4}  # input px: reduction of the central 896 px
...
    model = StainMapModel(build_encoder(args.encoder), frozen=ARMS[base]).to(device)
```

`build_encoder` downloads pretrained weights. For arms A and B you do not need that download, because the checkpoint holds the encoder: use `ResNetEncoder(name, pretrained=False)`. For arm C you do need the real UNI2-h weights: `UNI2Encoder()` (gated on Hugging Face; needs `HF_TOKEN` in the environment and a GPU to be practical).

**How predictions are made and saved in training** (`scripts/train.py:123-127, 274-276`):

```python
def predict(model, loader, device):
    """Predicted DAB maps, clipped at 0 since real DAB never is below 0. Training uses the raw output."""
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(batch["image"].to(device)).clamp(min=0).cpu().numpy() for batch in loader])
...
            names = [Path(p).name for p in val_loader.dataset.paths]
            np.savez_compressed(out / "val_predictions.npz", pred=predictions,
                                slide=val_loader.dataset.slides, name=np.array(names))
```

and the loader (`scripts/train.py:217-220`): `make_loader(val_cases, args.tiles, "val", args.batch_size, reduce=SIZES[args.size], num_workers=args.workers, seed=args.seed)`. With no `case_balance` it does not shuffle, so predictions come back in the order of the cases passed in.

**The alignment helper** (`scripts/score_runs.py:27-30`):

```python
def align(case, saved):
    """The saved predictions for this case's tiles, in the case's order."""
    index = {(int(s), str(n)): i for i, (s, n) in enumerate(zip(saved["slide"], saved["name"]))}
    return saved["pred"][[index[(case.slide, Path(str(n)).name)] for n in case.name]]
```

**Where runs live**: `runs/<job>/<run name>/` holds `log.jsonl`, `best.pt`, `val_predictions.npz`, e.g. `runs/A-resnet50-448-sample-s1-20261110-021638/A-resnet50-448-sample-s1/`. `runs/` and `data/` are in `.gitignore`; they exist on Suraj's Mac.

**A fact measured on 2026-11-16** that sets the tolerance in step 3: loading the arm A seed 1 and arm B seed 0 checkpoints on a Mac and predicting the 180 val tiles of wsi015 gave a mean absolute difference from the saved `val_predictions.npz` of 5.6e-5 (arm A) and 1.9e-4 (arm B), and a largest difference of 6.5e-3 and 6.8e-3. CPU and Apple GPU agreed with each other, so the small gap is between the Mac and the AWS GPU that wrote the file. 180 tiles took 6 s on the Apple GPU and 68 s on CPU.

**Conventions to match** (exemplar: `scripts/score_runs.py`):

- Module docstring: first line says what the script does, then "Run from the repo root" and an example.
- `argparse` with `description=__doc__.split("\n")[0]`; defaults `data/her2match/labels`, `data/her2match/HER2match_scores.csv`, `data/her2match/tiles`.
- Plain-text tables with f-strings. No new dependencies.
- Tests: `unittest`, `tests/test_<topic>.py`, classes `<Thing>Test`, methods named as sentences. Tests never download weights and never read `data/` or `runs/`; `tests/test_models.py:15-18` shows the small model to use:

```python
def small_model(frozen=False):
    """ResNet-18 without pretrained weights, so tests never download anything."""
    torch.manual_seed(0)
    return StainMapModel(ResNetEncoder("resnet18", pretrained=False), frozen=frozen, width=16)
```

**Project rules** (from `docs/project-brief.md`):

- **The test split is held back.** You must not predict or score test in this plan, not even "to check it works".
- Predictions are clipped at 0 before scoring. Metric and floor definitions are fixed: call the existing functions.
- The floors are fit on train cases only.

## Commands you will need

| Purpose | Command | Expected on success |
|---|---|---|
| Install | `uv sync` | exit 0 |
| All tests | `uv run python -m unittest` | `OK`, 129 tests before this plan |
| New tests | `uv run python -m unittest tests.test_predict` | `OK` |

## Scope

**In scope**:

- `scripts/predict.py` (create)
- `scripts/score_predictions.py` (create)
- `tests/test_predict.py` (create)
- `plans/README.md` (status row only)

**Out of scope** (do NOT touch):

- `scripts/train.py`, `scripts/score_runs.py`, everything under `her2patch/`.
- `scripts/sagemaker_launch.py`, `scripts/sagemaker_entry.py` — running arm C's test predictions on AWS is a later, separate step.
- Bootstrap confidence intervals — how to resample is Suraj's undecided call.
- `docs/project-brief.md`.

## Git workflow

- Branch: `plan-002-predict-and-score`, cut from `main`.
- One commit per script is fine. Message style: one plain imperative sentence, e.g. `Add predict: a saved checkpoint's predictions for any split, test behind --final`.
- Do NOT push or open a PR unless the operator tells you to.

## Steps

### Step 1: `scripts/predict.py`

Usage it must support:

```
uv run python -m scripts.predict runs/<job>/<name> --arm A --split val
```

Arguments: positional `run` (folder holding `best.pt`); `--arm` (choices A, B, C; the **base** arm, so an arm D run on A passes `--arm A`); `--encoder` (default None, resolved with `resolve_encoder(arm, encoder)` from `scripts.train`); `--size` (choices 448, 224, default 448); `--split` (choices train, val, test; default val); `--final` (flag); `--batch-size` (16); `--workers` (8); `--labels`, `--scores`, `--tiles` with the usual defaults; `--out` (default `<run>/predictions_<split>.npz`).

Functions:

- `check_split(split, final)` — raises `SystemExit` with the message `test is held back: pass --final only when Suraj has said every model is frozen` when `split == "test" and not final`. Otherwise returns None. Call it first in `main`, before anything is loaded.
- `build_model(arm, encoder)` — `StainMapModel(UNI2Encoder() if encoder == UNI2H else ResNetEncoder(encoder, pretrained=False), frozen=ARMS[arm])`.
- `load_weights(model, arm, path)` — `state = torch.load(path, map_location="cpu", weights_only=True)`; load into `model.decoder` when `arm == "C"`, else into `model`; return the model.
- `main()` — check the split, load cases, keep the split's cases, build the loader exactly as training does for val (`make_loader(cases, tiles, split, batch_size, reduce=SIZES[size], num_workers=workers)`), build and load the model, move it to `pick_device()`, call `predict` from `scripts.train`, and save with `np.savez_compressed(out, pred=..., slide=loader.dataset.slides, name=np.array([Path(p).name for p in loader.dataset.paths]))`. Print the device, the number of tiles and the output path. If the output is for test, also print `TEST predictions written: do not use them to change any model or setting`.

The default output name is `predictions_<split>.npz`, never `val_predictions.npz`, so training's own file is never overwritten.

**Verify**: `uv run python -m scripts.predict --help` → exit 0. `uv run python -m scripts.predict nowhere --arm A --split test` → exits non-zero with the "test is held back" message and without reading any file.

### Step 2: Tests for `predict.py`

Create `tests/test_predict.py`. Cases:

1. `check_split("test", False)` raises `SystemExit`; `check_split("test", True)` and `check_split("val", False)` return None.
2. A base A checkpoint round-trips: build `small_model()` (copy the helper from `tests/test_models.py`), save `weights_to_save(model, "A")` to a temp file, build a second `small_model()` with a different seed, `load_weights(second, "A", path)`, and assert both give the same output on a random `(2, 3, 224, 224)` input (`torch.testing.assert_close`). Put both models in `eval()` first.
3. A base C checkpoint loads into the decoder only: save `weights_to_save(model, "C")` (the decoder's `state_dict`), then `load_weights(other, "C", path)` leaves `other.encoder`'s parameters unchanged and makes `other.decoder`'s equal to `model.decoder`'s.
4. Loading a base C file as arm A fails loudly: `load_weights(other, "A", path)` raises `RuntimeError` (missing encoder keys).

Use `tempfile.TemporaryDirectory()` as `tests/test_sagemaker.py` does.

**Verify**: `uv run python -m unittest tests.test_predict` → `OK`.

### Step 3: Check that a checkpoint reproduces its saved val predictions

Skip this step, and say so in your report, if `runs/` or `data/her2match/tiles` is missing on this machine.

Run (about 2 to 3 minutes on an Apple GPU, far longer on CPU):

```
uv run python -m scripts.predict runs/A-resnet50-448-sample-s1-20261110-021638/A-resnet50-448-sample-s1 --arm A --split val
```

Then compare with the file training saved:

```
uv run python -c "
import numpy as np
d='runs/A-resnet50-448-sample-s1-20261110-021638/A-resnet50-448-sample-s1/'
a=np.load(d+'predictions_val.npz'); b=np.load(d+'val_predictions.npz')
assert (a['name']==b['name']).all() and (a['slide']==b['slide']).all()
diff=np.abs(a['pred']-b['pred']); print('mean', diff.mean(), 'max', diff.max(), 'tiles', len(diff))"
```

**Verify**: prints `tiles 3573`, a mean below `5e-4` and a max below `3e-2`. (The Mac and the AWS GPU differ slightly; see "Current state".)

### Step 4: `scripts/score_predictions.py`

Usage:

```
uv run python -m scripts.score_predictions --split val runs/*/*/val_predictions.npz
```

Arguments: positional `predictions` (one or more `.npz` files with `pred`, `slide`, `name`); `--split` (train, val, test; default val); `--final` (same guard: import and call `check_split` from `scripts.predict`); `--labels`, `--scores`.

It loads cases, fits the floors on train cases, takes the split's cases, and builds one "entry" per floor (`"train mean per score"`, `"true case mean"`, `"hematoxylin x score"`; skip names starting with `check:`) and one per prediction file (predictions lined up with `align` from `scripts.score_runs`). Entry labels for files: the file's parent folder name.

Write one pure function, `score_cases(cases, predict_case)`, where `predict_case(case)` returns that case's `(n, 14, 14)` maps. It returns a list with one dict per case: `{"case": "wsi013", "score": "3+", "MSE": case_mse(...), "within-case r": within_case_correlation(...)["within-case r"], **patchiness_errors(case, pred, real)}` with `real = tile_metrics(case.dab, case.tissue)`. A second pure function, `mean_over_cases(rows)`, returns the `np.nanmean` of every numeric column.

Print, for each entry, a per-case table with columns `MSE`, `strong share`, `island count`, `island size`, `Moran's I`, `proximity r2`, `within-case r`, then a `mean over cases` row, then a row `share from <case>` for the case with the highest real mean DAB in the split, giving that case's value divided by the sum over cases for each of the five patchiness columns. After all entries, print one compact table: one row per entry with its mean-over-cases values, and for prediction files grouped by `arm_of(<parent folder>)`, `mean ± SD (n)` rows as in `scripts/score_runs.py:66-73`.

**Verify** (skip if `runs/` or `data/her2match/labels` is missing):

```
uv run python -m scripts.score_predictions --split val runs/A-resnet50-448-sample-s1-20261110-021638/A-resnet50-448-sample-s1/val_predictions.npz
```

→ exit 0, and:

- the `true case mean` floor's mean-over-cases row shows MSE `0.0342`, strong share `0.0884`, island count `0.2890`, island size `23.38`, Moran's I `0.4247`, proximity r2 `0.0342`;
- the run's wsi013 row shows MSE `0.1050` and within-case r `0.750`;
- the run's mean-over-cases row shows MSE `0.0183`, strong share `0.0273`, island count `0.3330`, island size `4.65`, Moran's I `0.1766`, proximity r2 `0.0603`;
- the run's `share from wsi013` row shows about `0.86`, `0.73`, `0.91`, `0.15`, `0.73`.

### Step 5: Tests for the scoring functions

Add to `tests/test_predict.py`, modelled on `tests/test_models.py`'s `ScoreValTest` (lines 182–212) and using `Case` from `her2patch.cases`:

1. `score_cases` with perfect predictions gives MSE 0 and every patchiness error 0 for each case.
2. `mean_over_cases` ignores NaN (a case whose Moran's I is NaN does not make the mean NaN).
3. `score_predictions`'s guard: calling its `main` path with `--split test` and no `--final` exits before loading (test `check_split` is called; you may test by asserting the script imports `check_split` from `scripts.predict` and that `check_split("test", False)` raises).

**Verify**: `uv run python -m unittest` → `OK`, at least 136 tests.

## Test plan

- `tests/test_predict.py`: the four cases of step 2 and the three of step 5.
- Pattern files: `tests/test_models.py` (small model, `ScoreValTest`), `tests/test_sagemaker.py` (temp folders).
- No test downloads weights, reads `data/` or `runs/`, or mentions test tiles.

## Done criteria

ALL must hold:

- [ ] `uv run python -m unittest` exits 0 with at least 136 tests
- [ ] `uv run python -m scripts.predict x --arm A --split test` exits non-zero with the held-back message
- [ ] `uv run python -m scripts.score_predictions --split test x.npz` exits non-zero with the held-back message
- [ ] If `runs/` and `data/` exist: steps 3 and 4 match their expected numbers
- [ ] `ls runs/*/*/predictions_test.npz` finds nothing (no test predictions were made)
- [ ] `git diff 6d7bed5 -- her2patch scripts/train.py scripts/score_runs.py` is empty
- [ ] `git status --porcelain` lists only the three new files and `plans/README.md`
- [ ] `plans/README.md` status row for 002 updated

## STOP conditions

Stop and report back (do not improvise) if:

- Step 3's mean difference is above `5e-4` or its max above `3e-2`. That would mean the checkpoint and the saved predictions are from different epochs, or the model is built differently from training; report the two numbers.
- `load_state_dict` reports missing or unexpected keys for a base A or B checkpoint.
- Any step seems to need a change to `scripts/train.py` or `her2patch/`.
- Anything would cause test tiles to be read: stop before running it.
- You need UNI2-h weights to proceed. Arm C is not verified in this plan; say so in the report.

## Maintenance notes

- **Arm C** needs a GPU and the Hugging Face token. Options when the time comes: run `scripts.predict` on an EC2 instance (plan 006), or extend the SageMaker entry to run it. Neither is built here.
- **Same machine for every arm at test time.** Predictions differ by about 1e-4 between the Mac and the AWS GPU. That is far below any reported difference, but the report should say where test predictions were made.
- Bootstrap intervals (the brief: "test-case resampling can be added later from saved predictions") can be built on `score_cases` once Suraj decides how to resample; with five test cases, resampling tiles within a case is the workable choice.
- The three promised controls (strong-cutoff sensitivity, pathologist-score order, shuffled labels) would also read these prediction files.
- A reviewer should check that nothing in the diff can reach test without `--final`.
