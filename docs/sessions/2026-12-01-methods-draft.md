# 2026-12-01: Report template and Methods draft (Tuhin)

## Goal

Catch up on the repo, then start the final report: draft the Dataset, Methods and experimental-setup sections in the course template, and trim them to fit the page limit. No runs, no AWS, no test data.

## What changed (files and why)

- `report/main.tex`, `report/neurips_2026.sty`, `report/references.bib`: the CS 230 template, copied in unchanged, then edited:
  - `main.tex`: title and authors from the proposal, `amsmath`, and full-length drafts of section 3 (Dataset), section 4 (Methods) and the start of section 5 (Experimental setup). The other sections still hold the template's guidance. Notes for the authors are `%` comments above section 3.
  - `references.bib`: 11 new entries. Kapil, Klemmer, both HER2match entries and UNI2-h follow the proposal's reference list; Ruifrok, U-Net, UNI (Chen 2024), AdamW, Moran and Anselin were written from memory and need checking.
- `report/methods.md`: the same three sections trimmed from about 1,540 words to about 1,000, with a list of what was cut (appendix candidates) and what the brief requires to stay.
- Every fact comes from `docs/report-material.md` section 1, `docs/project-brief.md`, `her2patch/metrics.py` and `her2patch/losses.py` (for the Moran's I formula), and the proposal.
- Earlier in the session: closed Tuhin's PRs #5 and #6 (proposals already adopted) and deleted the two proposal branches and the six merged branches; only `main` is left on GitHub.

## Commands run and results

- `git pull`: main at `9bb760d`.
- LaTeX is not installed on Tuhin's Mac, so `main.tex` was **not compiled**. Checked only that every `\cite` key exists in `references.bib` and that braces and `\begin`/`\end` pairs balance.
- The page count was not measured; the 1½-page figure for the trimmed text is an estimate.

## Decisions made

None on the project design. Tuhin asked Suraj (by message) to sync and score test; Suraj is doing it.

## Open questions

- Whether `report/methods.md` (trimmed) or the long version in `main.tex` goes into the report, and what moves to the appendix.
- The sentence that the coarse 16 µm grid tolerates registration error is Claude's framing, not in the brief.
- "Test was scored once" in the setup is true only after Suraj scores test.
- The three questions in the 12-01 note (ablations' test scores in the report, arm D finals in the figures, wording of arm C's within-case r) are still open.

## Next steps

1. Suraj: sync and score test, fill in `docs/report-material.md`.
2. Move the trimmed Methods into `main.tex` and compile on Overleaf to check pages.
3. Draft Results from `docs/report-material.md` once test numbers are in; then introduction, related work, conclusion, contributions and AI disclosure.
