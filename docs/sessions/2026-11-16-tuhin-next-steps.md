# 2026-11-16: Tuhin reads the plan and proposes who does what

## Goal

Tuhin: pull the latest repo, see what Suraj's plan changed, and write down what Tuhin works on next. Planning only; no code was changed.

**For Suraj, in short:**
- Tuhin has read `plans/README.md` and the 2026-11-16 audit note.
- Tuhin proposes to take plans 003, 005 and 004, in that order, starting Wed 2026-11-18. Nothing is started yet.
- Tuhin proposes that you take plans 001 and 002, since you have the run files. Please confirm or say otherwise.
- After the three plans, Tuhin will send you proposals for decision 2 (how a and b are chosen), the arm D run name and decision 9 (the three controls).
- The short arm D check waits on plan 003 and on your decision 1 (arm D's base).

## What changed (files and why)

- `plans/README.md`: a "Who does what" section under the code plans, marked as Tuhin's proposal.
- `plans/tuhin-next-steps.md` (new): Tuhin's own checklist by week.
- This note.

## Commands run and results

- `git pull --ff-only` on `main`: fast-forwarded 14 commits to `77cb2e5`. `uni2h-arm` and `patchiness-loss` are both merged in `main`.
- Not run: tests, any training, any AWS job, anything on test.

## Decisions made

Tuhin, 2026-11-16: start on Wed 2026-11-18 with plans 003, 005 and 004.

## Open questions

- Suraj has not confirmed the split of plans.
- The nine decisions in `plans/README.md` are all still open.

## Next steps

1. Suraj confirms the split, and decides items 1 to 4 in `plans/README.md`.
2. Wed 2026-11-18, Tuhin: plan 003, then 005, then 004, each on a branch from `main`.
3. Tuhin sends the proposals listed above.
