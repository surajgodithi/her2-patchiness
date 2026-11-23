# Tuhin's next steps

Written 2026-11-16 from `plans/README.md` at commit `77cb2e5`. This is a personal working list, not a record of decisions. The plan does not assign owners, so the split below is a suggestion to confirm with Suraj before starting. `docs/project-brief.md` and `plans/README.md` win where they differ from this file.

## Dates

- Wed 2026-11-25: proposed freeze; test is scored once, for every arm.
- Fri 2026-12-04: final report due.
- Wed 2026-12-09: poster session.

## First, with Suraj

- [ ] Agree who takes which code plan, so we don't both pick up the same one.
- [ ] Ask which of the nine decisions in `plans/README.md` he has made. Decision 1 (arm D's base) and decision 2 (how a and b are chosen) block the arm D work.

## This week (starting Wed 11/18)

- [x] **Plan 003, save run settings** (small). Done 2026-11-23 on branch `plan-003-save-run-settings`, not merged. First, because it must land before any arm D run: ablations would otherwise share a run name.
- [x] **Plan 005, tests for the plain L1 control** (small). Done 2026-11-23 on branch `plan-005-l1-control-test`, not merged. Tests only, on the loss code.
- [ ] **Plan 004, measure each loss term's value and gradient size** (small). Gives the numbers for setting a and b. Needs a run's `val_predictions.npz`; the 14 kept runs are in S3, and which ones are on this Mac is not checked.
- [ ] **Proposals for Suraj** on the open loss items:
  - [x] The rule for choosing a and b: drafted 2026-11-23 in `plans/proposal-loss-weights.md` (PR #5), not decided.
  - The rule for choosing a and b (kept for reference): The audit's starting points: matching loss values gives a ≈ 0.09, b ≈ 0.30; matching gradient sizes gives a ≈ 0.008, b ≈ 0.11.
  - The arm D run name.
  - Definitions for the three controls the proposal promised (shuffled-label, strong-cutoff, pathologist-order). Nobody has proposed these yet.
- [ ] **Short arm D check**, once 003 is in and the base is decided.

## Next week (Fri 11/20 to Tue 11/24)

- [ ] Help pick a and b from the arm A grid.
- [ ] Run the Moran-only and stats-only ablations and the L1 control (if decision 4 is yes).
- [ ] Build the three controls once they are defined.

## After the freeze (from Fri 11/27)

- [ ] Write the method and loss sections of the report.
- [ ] Make the ablation figures.

## Left to Suraj, unless he says otherwise

- Plan 001 (one script for every results table) and plan 002 (predict and score any split, including test): he has the run files. Proposed to him on 2026-11-16 in `plans/README.md` and the session note; not yet confirmed.
- Plan 006 (EC2 run queue): only if decision 8 is yes.

## Things to keep in mind from the audit

- Best-epoch val numbers flatter every arm. Over epochs 3 to 10, arms A and B are level with the case-mean floor on val MSE; only arm C is clearly under it.
- wsi013 gives 73 to 91% of arm A's error on four of the five patchiness metrics.
- The Moran term's gradient is about 130 times MSE's, so matching loss values alone will over-weight it.
- The stats term with `--window 1 --min-window 1` is exactly per-square L1.
