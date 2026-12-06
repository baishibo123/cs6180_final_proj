# Progress (2026-12-06, return analysis)

Brief: continue along the agreed route until the project is ready for the report, the slides and
the poster. The user's words: "你可以一直往下做, 后面应该没有什么大的分歧了, 做到可以出报告, ppt
和 poster 的程度. 就按目前的路线走就可以."

## Checklist

- [x] `pipeline/lm_baseline.py`: end-2013 lists with the SHA256 pin, and headline tone (ADR-007)
- [x] `pipeline/analysis.py` per DESIGN.md, with tests
- [x] Returns joined per firm-session, usable returns only (ADR-019, ADR-021)
- [x] Core figure: Panel A, the decile means of y−1, y and 2024, and Panel B, the daily spread and
      its cumulative sum (ADR-006)
- [x] The six tests, with block-bootstrap intervals (ADR-006)
- [x] Panel C by year and Panel D by calendar month, read by the rules fixed in advance (ADR-006)
- [x] Large sets: the six tests and Panel A for `no_price_move`, `no_list` and `no_tails`
      (ADR-006)
- [x] Small sets: half-spreads for `price_move_only` and `list_only` (ADR-006)
- [x] Price-move kinds in deciles 1 and 10 against overall (ADR-006)
- [x] Context figure: Panels A and B for the three arms, with tests 4–6 (ADR-006)
- [x] LM baseline table: groups, spread, matched y−1, difference (ADR-007)
- [x] Figures (`docs/figures/`)
- [x] Results document for the report, the slides and the poster (`docs/results.md`)

## Not staged (from before tonight; see OPEN-QUESTIONS Q2)

- Modified: `docs/colab.md`, `docs/decisions.md`, `docs/verified-facts.md`,
  `pipeline/scoring.py`, `tests/test_scoring.py`.
- Untracked: `colab/`, `pipeline/exposure.py`, `tests/test_exposure.py`.

## Log

- 16:24 UTC · branch `overnight/2026-12-06-analysis` from `feature/news-filter` (ce0eb75) ·
  `git switch -c` → clean switch, with the changes above carried along unstaged
- 16:31 UTC · `pipeline/lm_baseline.py` (`load_lists`, `headline_tone`) + `tests/test_lm_baseline.py` · `pytest tests/test_lm_baseline.py` → 4 passed, including the real dictionary giving 354 / 2,329 words
- 16:44 UTC · walking skeleton `pipeline/analysis.py` (headline_table → firm_sessions → decile_means → block_weights → summarize) + `tests/test_analysis.py` · `python -m pipeline.analysis` → 1,224,856 headlines, 734,998 firm-sessions, 2,507 sessions, test 1 = 9.06 bp [4.26, 13.87]; independent recomputation with the same decile rule → 9.057 bp; `pytest tests/test_analysis.py` → 6 passed
- 17:05 UTC · all layers in `pipeline/analysis.py`: six sets, all six LLM contrasts, tests 1–6, half-spreads, LM layout, kind shares, panels B–D, CSV outputs · `python -m pipeline.analysis` → 300 statistics over 2,507 sessions in 9 s, tables in `data/results/`; `pytest tests` → all pass (14 in the two new files)
- 17:40 UTC · `pipeline/figures.py`, 11 SVG figures (`docs/figures/`) with 2x PNG copies rasterized by `sips` (Quick Look cropped the drawing, so it was dropped) + `tests/test_figures.py` · `python -m pipeline.figures` → 11 SVG + 11 PNG; each PNG opened and checked by eye (tick decimals fixed after fig8 showed −12 for −12.5); `pytest tests` → all pass
- 18:05 UTC · `docs/results.md`: summary, design table, every table of ADR-006/ADR-007 with intervals, the reading rules applied, exposure, limits, and figure and slide material · tables generated from `data/results/*.csv` by script, not typed; each claim rechecked against the CSVs (four wording or number fixes, one wrong denominator 283 → 279)
- 18:12 UTC · reproducibility: analysis and figures rerun from scratch into the scratchpad · every result CSV and all 11 SVGs byte-identical to the committed ones; `pytest tests` → 148 passed
- after review · committed the pre-tonight work in four commits (scoring, exposure, Colab runbook, docs) after a scan for emails, Drive links and IDs, and secrets (none) · `pytest tests colab/tests` → 217 passed, 1 skipped
- after review · matplotlib figures (`pipeline/figures.py`), 11 × SVG/PDF/PNG · each PNG opened and checked by eye; heading placement and the year-panel legends fixed; `pytest tests` → 148 passed
