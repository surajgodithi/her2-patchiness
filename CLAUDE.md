# H&E-to-HER2 patchiness (CS 230)

Project brief, covering reading order, fixed design, open decisions and working rules: @docs/project-brief.md

Current plan to the final report (dates, open decisions, schedule, code plans): @plans/README.md

- It is a plan, not a record of decisions; the brief wins where they differ.
- When a plan is finished, a decision is made or a date slips, update `plans/README.md` in the same session.

## Session notes

- At the end of every session, and before the context gets long, write one markdown file to `docs/sessions/YYYY-MM-DD-short-topic.md`.
- Keep it under one page. Use these headings: Goal, What changed (files and why), Commands run and results, Decisions made, Open questions, Next steps.
- Record decisions the user approved and decisions not yet made separately. Never write an open question as if it were decided.
- Don't invent results. If something wasn't run, say so.
- No data, patient info or credentials in the notes.
- At the start of every session, read the latest two files in `docs/sessions/` before doing anything.

## Agent skills

### Issue tracker

Issues live in GitHub Issues for this repo (via `gh`). See `docs/agents/issue-tracker.md`.

### Triage labels

Default five: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.
