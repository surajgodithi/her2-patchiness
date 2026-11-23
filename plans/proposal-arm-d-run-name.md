# Proposal: arm D run names

Tuhin, 2026-11-23, for Suraj to decide. This is the open definition "Run name for arm D" in `docs/project-brief.md`. Nothing here is decided, and no code has changed for it.

## The problem

Today `scripts/train.py` names an arm D run by its base, encoder, size, balance, the two weights and the seed, for example `DA-resnet50-448-sample-a1-b0p5-s0`. This was Tuhin's proposal of 2026-11-10. It works for the grid, but not for the ablations, because their other options are not in the name:

- **Collision:** the stats-only run (a = 0) and the plain L1 control (a = 0, `--window 1 --min-window 1`) with the same b get the same name.
- **Other options:** the window-3 check, `--spread var`, `--moran-variance real`, `--warmup-epochs` and `--select val_loss` aren't in the name either.

Plan 003 (PR #2) records every option in `config.json` and stops a second run in the same folder, so nothing is lost or overwritten. Two gaps remain:

- **Grouping:** `arm_of` in `scripts/score_runs.py`, and plan 001's summary, group runs by name up to the seed. Runs that differ in an option would be averaged together as one arm.
- **Reading:** S3 folders, job names and report tables would need a lookup to tell the runs apart.

## Limits any name must fit

- **Length:** SageMaker job names are the run name plus `-YYYYMMDD-HHMMSS`, allow only letters, digits and hyphens, and stop at 63 characters. So a run name can be at most 47 characters. `job_name` already refuses anything longer before launch, so a name that is too long fails loudly rather than being cut.
- **Seed last:** the seed must stay the last part (`-sN`), because `arm_of` strips it to group seeds.
- **Weights:** they print with `:g` and `p` for the decimal point (0.0074 → `0p0074`). Below 1e-4 they would print as `1e-05`, with a hyphen. No proposed weight is that small.

## Options

**A. Keep the name as it is, and group by `config.json` instead.**
- No change to `run_name`.
- `arm_of` and plan 001 read `config.json` and group runs whose options are equal apart from the seed.
- For: nothing to rename.
- Against: names stay ambiguous to a person, and runs made before plan 003 have no `config.json`.

**B. Add short tags only for options that differ from the decided defaults (suggested).**
- Runs with the decided settings keep exactly today's names, so the grid and the final seeds look as before.
- A non-default option adds a tag before the seed, in this fixed order:

| Option | Default (decided 2026-11-10) | Tag when it differs |
|---|---|---|
| `--window`, `--min-window` | 5, 3 | `w<window>m<min>`, e.g. `w1m1`, `w3m3` |
| `--spread` | `sd` | `var` |
| `--moran-variance` | `own` | `mreal` |
| `--warmup-epochs` | 2 | `wu<n>`, e.g. `wu0` |
| `--select` | `val_mse` | `selloss` |

Examples:

| Run | Name | Characters |
|---|---|---|
| A grid run | `DA-resnet50-448-sample-a0p01-b0p1-s0` | 36 |
| Gradient-matched weights | `DA-resnet50-448-sample-a0p0074-b0p107-s0` | 40 |
| L1 control | `DA-resnet50-448-sample-a0-b0p3-w1m1-s0` | 38 |
| Window-3 check | `DA-resnet50-448-sample-a0p01-b0p1-w3m3-s0` | 41 |
| Arm D on arm C | `DC-uni2h-448-sample-a0p01-b0p1-s0` | 33 |

- For: every planned run gets a distinct, readable name, and `arm_of` keeps working unchanged.
- Against: a run that changes three or more options at once can pass 47 characters. `DA-resnet50-448-sample-a0p003-b0p03-w3m1-var-s0` is exactly 47. The launcher would then refuse it, and the fix is to drop a tag or shorten a weight. No planned run changes more than one option.

**C. A free-text tag chosen at launch**, e.g. `--tag l1ctrl` gives `DA-resnet50-448-sample-a0-b0p3-l1ctrl-s0`.
- For: short and flexible.
- Against: the name no longer says what the settings are, and nothing stops two runs from getting the same tag with different settings.

## Suggestion

Use B, and have plan 001 also check `config.json`, so it warns if two runs share a name but not their options.

The code change is small:
- `run_name` in `scripts/train.py` appends the tags.
- Two or three tests are added beside `test_run_names` in `tests/test_models.py`.
- The launcher needs no change, since it calls the same `run_name`.

It should land after PR #2 and before the first arm D run.

## What we need from you

1. A, B, C or another scheme.
2. If B: the tags and their order as above, or changes to them.
3. Whether the tags apply to the baselines too. No baseline run so far changes these options, so this matters only if one ever does.

Once decided, the scheme goes into `docs/project-brief.md` under "Training", next to the baseline run names, and comes out of "Open definitions".
