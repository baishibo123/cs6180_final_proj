# Progress (2026-12-06, return analysis)

Brief: continue along the agreed route until the project is ready for the report, the slides and
the poster. The user's words: "你可以一直往下做, 后面应该没有什么大的分歧了, 做到可以出报告, ppt
和 poster 的程度. 就按目前的路线走就可以."

## Checklist

- [ ] `pipeline/lm_baseline.py`: end-2013 lists with the SHA256 pin, and headline tone (ADR-007)
- [ ] `pipeline/analysis.py` per DESIGN.md, with tests
- [ ] Returns joined per firm-session, usable returns only (ADR-019, ADR-021)
- [ ] Core figure: Panel A, the decile means of y−1, y and 2024, and Panel B, the daily spread and
      its cumulative sum (ADR-006)
- [ ] The six tests, with block-bootstrap intervals (ADR-006)
- [ ] Panel C by year and Panel D by calendar month, read by the rules fixed in advance (ADR-006)
- [ ] Large sets: the six tests and Panel A for `no_price_move`, `no_list` and `no_tails`
      (ADR-006)
- [ ] Small sets: half-spreads for `price_move_only` and `list_only` (ADR-006)
- [ ] Price-move kinds in deciles 1 and 10 against overall (ADR-006)
- [ ] Context figure: Panels A and B for the three arms, with tests 4–6 (ADR-006)
- [ ] LM baseline table: groups, spread, matched y−1, difference (ADR-007)
- [ ] Figures (`docs/figures/`)
- [ ] Results document for the report, the slides and the poster (`docs/results.md`)

## Not staged (from before tonight; see OPEN-QUESTIONS Q2)

- Modified: `docs/colab.md`, `docs/decisions.md`, `docs/verified-facts.md`,
  `pipeline/scoring.py`, `tests/test_scoring.py`.
- Untracked: `colab/`, `pipeline/exposure.py`, `tests/test_exposure.py`.

## Log

- 16:24 UTC · branch `overnight/2026-12-06-analysis` from `feature/news-filter` (ce0eb75) ·
  `git switch -c` → clean switch, with the changes above carried along unstaged
- 16:31 UTC · `pipeline/lm_baseline.py` (`load_lists`, `headline_tone`) + `tests/test_lm_baseline.py` · `pytest tests/test_lm_baseline.py` → 4 passed, including the real dictionary giving 354 / 2,329 words
