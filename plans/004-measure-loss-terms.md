# Plan 004: A script measures each loss term's value and gradient size

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving to the
> next step. If anything in the "STOP conditions" section occurs, stop and
> report — do not improvise. When done, update the status row for this plan
> in `plans/README.md`.
>
> **Drift check (run first)**: `git diff --stat 6d7bed5..HEAD -- her2patch/losses.py scripts/score_runs.py scripts/train.py`
> If any of these changed since this plan was written, compare the
> "Current state" excerpts against the live code before proceeding; on a
> mismatch, treat it as a STOP condition.

## Status

- **Priority**: P2
- **Effort**: S
- **Risk**: LOW (adds one script and one test file; changes no existing code)
- **Depends on**: none (plan 002 later lets it run on train predictions too)
- **Category**: direction
- **Planned at**: commit `6d7bed5`, 2026-11-16

## Why this matters

Arm D trains with `L = MSE + a·(Moran term) + b·(stats term)`, and the weights a and b are not set yet. The team's stated next step is to "scale each term to MSE's size", meaning match the loss *values*. A read-only check on 2026-11-16 found that this is not enough: on arm A's val predictions the Moran term's gradient is about 130 times MSE's on average (29 times on the one HER2 3+ case, 125 to 711 times on the five low cases). Matching values gives a ≈ 0.09 and b ≈ 0.30; matching gradient sizes gives a ≈ 0.008 and b ≈ 0.11. That check was a scratch script. This plan commits it, so the numbers behind the choice of a and b can be regenerated for any run. The script only reports; it sets nothing, and how a and b are chosen stays Suraj's decision.

## Current state

- `her2patch/losses.py` — the loss. It exposes one function per term, each returning **one value per tile**:

```python
def moran_term(prediction, dab, tissue, moran_variance="own"):
    """Per tile: mean |local I(pred) - local I(real)| over squares with neighbours; 0 where the real map is flat."""

def stats_term(prediction, dab, tissue, window=WINDOW, spread="sd", min_window=MIN_WINDOW):
    """Per tile: mean of |local mean diff| + |local spread diff| over scored squares."""

def mse_term(prediction, dab, tissue):
    """Per tile: squared error over tissue squares, as in models.masked_mse."""
```

  (`her2patch/losses.py:106, 118, 125`; `WINDOW = 5`, `MIN_WINDOW = 3` at lines 38–39.) All take torch tensors of shape `(n, 14, 14)`: predicted maps, real DAB maps, and a bool tissue mask.

- `scripts/train.py:157-166` — how the loss is evaluated per case on saved predictions (float64 tensors from numpy arrays):

```python
def val_loss(cases, predictions, a, b, **options):
    """The patchiness loss and its terms on the (clipped) val predictions, per case, then averaged over cases."""
    per_case, start = [], 0
    for case in cases:
        pred = torch.as_tensor(predictions[start : start + len(case.name)], dtype=torch.float64)
        ...
```

- `scripts/score_runs.py:27-30` — `align(case, saved)` lines a saved predictions file up with a case's tiles. Reuse it.
- Saved predictions: `runs/<job>/<run name>/val_predictions.npz` with arrays `pred (n, 14, 14)`, `slide`, `name`. These are clipped at 0. `runs/` and `data/` are in `.gitignore`; they exist on Suraj's Mac.
- `her2patch/cases.py` — `load_cases(labels_dir, scores_path)` gives `Case` objects with `slide`, `split`, `score`, `dab`, `tissue`, `name`.

**Conventions** (exemplar: `scripts/score_runs.py`): module docstring with a first-line summary and a "Run from the repo root" example; `argparse` with `description=__doc__.split("\n")[0]`; defaults `data/her2match/labels` and `data/her2match/HER2match_scores.csv`; plain-text tables; no new dependencies. Tests: `unittest`, classes `<Thing>Test`, methods named as sentences; see `tests/test_losses.py` for the `random_maps` helper:

```python
def random_maps(n=4, seed=0, glass=True):
    """Random DAB maps in [0, 0.5] and a tissue mask with a glass corner."""
    g = torch.Generator().manual_seed(seed)
    dab = torch.rand(n, 14, 14, generator=g, dtype=torch.float64) * 0.5
    tissue = torch.ones(n, 14, 14, dtype=torch.bool)
    if glass:
        tissue[:, :4, :5] = False
    return dab, tissue
```

**Project rules**: the loss definitions are fixed; call the three functions, do not copy or change them. The test split is held back: the script accepts `--split train` or `val` only.

## Commands you will need

| Purpose | Command | Expected on success |
|---|---|---|
| Install | `uv sync` | exit 0 |
| All tests | `uv run python -m unittest` | `OK`, 129 tests before this plan |
| New tests | `uv run python -m unittest tests.test_measure` | `OK` |

## Scope

**In scope**:

- `scripts/measure_loss_terms.py` (create)
- `tests/test_measure.py` (create)
- `plans/README.md` (status row only)

**Out of scope** (do NOT touch):

- `her2patch/losses.py` and everything else under `her2patch/`.
- `scripts/train.py` — no default for a or b changes here.
- `docs/project-brief.md` — the rule for setting a and b is an open definition there; this plan does not close it.

## Git workflow

- Branch: `plan-004-measure-loss-terms`, cut from `main`.
- One commit, e.g. `Add measure_loss_terms: each loss term's value and gradient size on saved predictions`.
- Do NOT push or open a PR unless the operator tells you to.

## Steps

### Step 1: The pure function

Create `scripts/measure_loss_terms.py` with:

```python
def term_sizes(prediction, dab, tissue, **options):
    """Each term's mean value over tiles and the mean over tiles of its gradient's L2 norm.

    The gradient is of the tile's own term with respect to that tile's predicted map.
    Returns {"mse": (value, gradient), "moran": (...), "stats": (...)}.
    """
```

Implementation: make `prediction` a float64 leaf tensor with `requires_grad_()`. For each of the three terms, compute `per_tile = fn(...)`, then `(g,) = torch.autograd.grad(per_tile.sum(), prediction)`; the value is `per_tile.mean().item()` and the gradient size is `g.flatten(1).norm(dim=1).mean().item()`. Because each tile's term depends only on that tile's map, the gradient of the sum gives every tile's own gradient at once.

`options` are `window`, `spread`, `min_window` (passed to `stats_term`) and `moran_variance` (passed to `moran_term`).

**Verify**: `uv run python -c "import scripts.measure_loss_terms"` → exit 0.

### Step 2: Tests

Create `tests/test_measure.py` (copy `random_maps` from `tests/test_losses.py`):

1. **MSE has a known gradient.** With an all-tissue mask (`glass=False`) and `prediction = dab + 0.1`, the MSE value is `0.01` and its gradient size is `2 * 0.1 / 14` (each of the 196 squares has gradient `2·0.1/196`, and the L2 norm over 196 squares is that times 14). Assert both with `assertAlmostEqual(..., places=10)`.
2. **A flat real map gives a zero Moran term.** With `dab` constant at 0.3 and a random prediction, the Moran value and gradient size are both exactly 0.
3. **Tiles do not leak into each other.** `term_sizes` on tiles 0–1 alone and on tiles 2–3 alone, each from the same 4-tile `random_maps` batch, average to the value from all four tiles together (`assertAlmostEqual`, places 10), for all three terms and for both value and gradient.
4. **Options are passed through.** `term_sizes(..., window=3)` gives a different `stats` value from the default window, and the same `mse` value.

**Verify**: `uv run python -m unittest tests.test_measure` → `OK`, 4 tests.

### Step 3: `main`

Arguments: positional `predictions` (one `.npz` file); `--split` (choices `train`, `val`; default `val`); `--window` (5), `--spread` (`sd`/`var`, default `sd`), `--moran-variance` (`own`/`real`, default `own`), `--min-window` (3); `--labels`, `--scores`.

It loads the split's cases, lines predictions up with `align`, and for each case calls `term_sizes`. It prints:

1. One row per case: case, HER2 score, the three values, the three gradient sizes, and the ratios `moran/mse` and `stats/mse` for gradient sizes.
2. A `mean over cases` row for the six numbers (plain mean of the per-case numbers, as the project averages cases equally).
3. Two lines computed from the mean-over-cases row:
   - `weights that match loss values:    a = mse_value / moran_value, b = mse_value / stats_value`
   - `weights that match gradient sizes: a = mse_grad / moran_grad,  b = mse_grad / stats_grad`
4. A closing note: `measured on clipped predictions with respect to the predicted map, not through the network; nothing here sets a or b`.

**Verify** (skip if `runs/` or `data/her2match/labels` is missing, and say so):

```
uv run python -m scripts.measure_loss_terms runs/A-resnet50-448-sample-s1-20261110-021638/A-resnet50-448-sample-s1/val_predictions.npz
```

→ exit 0, and:

- the wsi013 row shows values `0.10536`, `0.5259`, `0.2826` and gradient sizes `0.04362`, `1.283`, `0.0856`;
- the mean-over-cases row shows values `0.01839`, `0.2126`, `0.0618` and gradient sizes `0.00988`, `1.329`, `0.0923`;
- value-matched weights `a = 0.086`, `b = 0.298`; gradient-matched weights `a = 0.0074`, `b = 0.107`.

### Step 4: Run everything

**Verify**: `uv run python -m unittest` → `OK`, at least 133 tests.

## Test plan

- `tests/test_measure.py`, four tests (step 2), modelled on `tests/test_losses.py`.
- No test reads `runs/` or `data/`.

## Done criteria

ALL must hold:

- [ ] `uv run python -m unittest` exits 0 with at least 133 tests
- [ ] `uv run python -m scripts.measure_loss_terms --help` exits 0 and offers only `train` and `val` for `--split`
- [ ] If `runs/` and `data/` exist: the step 3 numbers match to the printed digits (last digit may differ)
- [ ] `git diff 6d7bed5 -- her2patch scripts/train.py` is empty
- [ ] `git status --porcelain` lists only the two new files and `plans/README.md`
- [ ] `plans/README.md` status row for 004 updated

## STOP conditions

Stop and report back (do not improvise) if:

- `her2patch/losses.py` no longer has `mse_term`, `moran_term` and `stats_term` with the signatures above.
- Step 3's numbers differ from the expected ones by more than 2% — report the table you got.
- Test 3 fails: that would mean a tile's term depends on other tiles in the batch, which contradicts the loss's design; report it rather than changing the loss.

## Maintenance notes

- These numbers are on **val predictions clipped at 0**. Training sees unclipped output on **train** tiles, where the model fits better and MSE gradients are smaller, so the ratios in training are likely larger still. Once plan 002's `scripts.predict` can write `predictions_train.npz`, run this script with `--split train` on it.
- With the Adam optimizer the relative size of the terms' gradients matters more than their absolute size, which is why gradient-matched weights are worth showing next to value-matched ones.
- If Suraj adopts a rule for a and b, record it in `docs/project-brief.md` under "Loss" and remove it from "Open definitions".
