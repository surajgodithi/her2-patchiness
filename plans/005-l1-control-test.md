# Plan 005: Tests pin the plain L1 control for arm D

> **Executor instructions**: Follow this plan step by step. Run every
> verification command and confirm the expected result before moving to the
> next step. If anything in the "STOP conditions" section occurs, stop and
> report — do not improvise. When done, update the status row for this plan
> in `plans/README.md`.
>
> **Drift check (run first)**: `git diff --stat 6d7bed5..HEAD -- her2patch/losses.py tests/test_losses.py scripts/train.py scripts/sagemaker_launch.py`
> If any of these changed since this plan was written, compare the
> "Current state" excerpts against the live code before proceeding; on a
> mismatch, treat it as a STOP condition.

## Status

- **Priority**: P2
- **Effort**: S
- **Risk**: LOW (tests only)
- **Depends on**: none
- **Category**: tests
- **Planned at**: commit `6d7bed5`, 2026-11-16

## Why this matters

The project's question is whether a *spatial* loss helps a model keep the pattern of HER2 staining. Arm D's loss is `MSE + a·(Moran term) + b·(stats term)`, where the stats term is an L1 difference in the local mean and local spread over a 5-square window. Part of that term is simply "L1 instead of squared error on a blurred map", so if arm D beats the MSE baseline, the gain could come from L1 alone and not from anything spatial. A control separates the two: with `--window 1 --min-window 1` the stats term collapses to plain per-square L1, with no neighbourhood at all (checked on real predictions on 2026-11-16: the difference is exactly 0.0). No new code is needed to run that control, but nothing in the test suite guarantees the equivalence, and a later change to `local_stats` could silently break it. This plan adds the tests that pin it. Whether the control is run is Suraj's decision; this plan launches nothing.

## Current state

- `her2patch/losses.py:83-97` — the local statistics:

```python
def local_stats(dab, tissue, window=WINDOW, spread="sd", min_window=MIN_WINDOW, eps=MORAN_EPS):
    ...
    t = tissue.to(dab.dtype)
    count = box_sum(t, window)
    n = count.clamp(min=1)
    mean = box_sum(dab * t, window) / n
    var = (box_sum(dab**2 * t, window) / n - mean**2).clamp(min=0)
    scored = tissue & (count >= min_window)
    return mean, torch.sqrt(var + eps) if spread == "sd" else var, scored
```

  With `window=1` each window is the square itself: `mean` is the square's own value, `var` is 0, and the spread is the same constant (`sqrt(eps)`) for the real and the predicted map, so the spread difference is 0. With `min_window=1` every tissue square is scored. (With the default `min_window=3` a 1-square window holds only 1 tissue square, so nothing is scored; that is why the control needs both flags.)

- `her2patch/losses.py:118-122` — the term:

```python
def stats_term(prediction, dab, tissue, window=WINDOW, spread="sd", min_window=MIN_WINDOW):
    """Per tile: mean of |local mean diff| + |local spread diff| over scored squares."""
    real_mean, real_spread, scored = local_stats(dab, tissue, window, spread, min_window)
    pred_mean, pred_spread, _ = local_stats(prediction, tissue, window, spread, min_window)
    return tile_average((pred_mean - real_mean).abs() + (pred_spread - real_spread).abs(), scored)
```

- `her2patch/losses.py:130-148` — `patchiness_loss(prediction, dab, tissue, weight, a, b, window=WINDOW, spread="sd", moran_variance="own", min_window=MIN_WINDOW)` returns a dict with `"total"`, `"mse"`, `"moran"`, `"stats"`; each is a weighted mean over tiles.

- `tests/test_losses.py` — existing loss tests. Its helper and the class you add to:

```python
def random_maps(n=4, seed=0, glass=True):
    """Random DAB maps in [0, 0.5] and a tissue mask with a glass corner."""
    ...

class LocalStatsTest(unittest.TestCase):
    def test_interior_window_matches_numpy(self):
    def test_corner_window_uses_only_squares_inside_the_tile(self):
    def test_windows_with_too_little_tissue_are_not_scored(self):
    def test_window_of_3_is_supported_and_bad_spread_is_rejected(self):

class PatchinessLossTest(unittest.TestCase):
    ...
    def test_total_is_mse_plus_weighted_terms(self):
```

- The command-line flags already exist and already reach AWS jobs for arm D: `--window` and `--min-window` in `scripts/train.py:177, 181-182`, and `scripts/sagemaker_launch.py:146-148` passes `"window": args.window` and `"min-window": args.min_window`.

**Conventions**: `unittest`; test methods named as sentences; float64 tensors in loss tests; `np.testing.assert_allclose` or `torch.testing.assert_close` for comparisons.

## Commands you will need

| Purpose | Command | Expected on success |
|---|---|---|
| Install | `uv sync` | exit 0 |
| Loss tests | `uv run python -m unittest tests.test_losses` | `OK`, 17 tests before this plan |
| All tests | `uv run python -m unittest` | `OK`, 129 tests before this plan |

## Scope

**In scope**:

- `tests/test_losses.py`
- `plans/README.md` (status row only)

**Out of scope** (do NOT touch):

- `her2patch/losses.py` — the loss is fixed. If a test below fails, that is a finding to report, not something to fix here.
- `scripts/train.py`, `scripts/sagemaker_launch.py` — the flags already exist.
- Launching any run.

## Git workflow

- Branch: `plan-005-l1-control-test`, cut from `main`.
- One commit, e.g. `Test that the stats term with a 1-square window is plain per-square L1`.
- Do NOT push or open a PR unless the operator tells you to.

## Steps

### Step 1: Add three tests

In `tests/test_losses.py`, add to `LocalStatsTest`:

```python
    def test_window_of_1_is_plain_per_square_l1(self):
        dab, tissue = random_maps()
        pred = random_maps(seed=1)[0]
        term = losses.stats_term(pred, dab, tissue, window=1, min_window=1)
        t = tissue.to(dab.dtype)
        l1 = ((pred - dab).abs() * t).sum(dim=(1, 2)) / t.sum(dim=(1, 2))
        torch.testing.assert_close(term, l1, rtol=0, atol=1e-12)

    def test_window_of_1_with_the_default_minimum_scores_nothing(self):
        dab, tissue = random_maps()
        pred = random_maps(seed=1)[0]
        self.assertEqual(losses.stats_term(pred, dab, tissue, window=1).abs().max().item(), 0)
```

and to `PatchinessLossTest`:

```python
    def test_l1_control_total_is_mse_plus_b_times_per_square_l1(self):
        dab, tissue = random_maps()
        pred = random_maps(seed=1)[0]
        weight = torch.ones(4, dtype=torch.float64)
        terms = losses.patchiness_loss(pred, dab, tissue, weight, a=0, b=0.3, window=1, min_window=1)
        t = tissue.to(dab.dtype)
        l1 = (((pred - dab).abs() * t).sum(dim=(1, 2)) / t.sum(dim=(1, 2))).mean()
        torch.testing.assert_close(terms["total"], terms["mse"] + 0.3 * l1, rtol=0, atol=1e-12)
```

**Verify**: `uv run python -m unittest tests.test_losses` → `OK`, 20 tests.

### Step 2: Run everything

**Verify**: `uv run python -m unittest` → `OK`, 132 tests.

## Test plan

- Three new tests in `tests/test_losses.py` (step 1), following the existing tests in the same classes.

## Done criteria

ALL must hold:

- [ ] `uv run python -m unittest` exits 0 with 132 tests
- [ ] `git diff 6d7bed5 -- her2patch scripts` is empty
- [ ] `git status --porcelain` lists only `tests/test_losses.py` and `plans/README.md`
- [ ] `plans/README.md` status row for 005 updated

## STOP conditions

Stop and report back (do not improvise) if:

- `test_window_of_1_is_plain_per_square_l1` fails. The equivalence held at commit `6d7bed5`; a failure means `local_stats` changed. Report the largest difference; do not edit the loss.
- `test_window_of_1_with_the_default_minimum_scores_nothing` fails: then the control's flags need rethinking, which is a human decision.

## Maintenance notes

**For whoever runs arm D** (not part of this plan, and each line needs Suraj's go):

- The control run is arm D with the Moran weight at 0 and a 1-square window, for example
  `uv run python -m scripts.sagemaker_launch --arm D --base A --moran-weight 0 --stats-weight <b> --window 1 --min-window 1 --seed 0`.
- Its run name is the same as the stats-only ablation with the same b (`DA-resnet50-448-sample-a0-b…-s0`), because the window is not in the name. Tell the two apart by the `config.json` that plan 003 adds, or by the AWS job's hyperparameters. Land plan 003 first.
- The value of b for the control is a choice: the same b as the chosen arm D run keeps the comparison simple, but per-square L1 is larger than the windowed term (on arm A's val predictions the windowed stats term averaged 0.062; the per-square L1 was not measured). Plan 004's script can measure both.
- A full ablation set would be: Moran only (b = 0), stats only (a = 0), the L1 control, and the full loss, three seeds each, at about $1 to $2 and 1 hour a run on arm A.
