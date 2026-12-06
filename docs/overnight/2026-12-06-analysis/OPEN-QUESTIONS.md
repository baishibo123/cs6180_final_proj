# Open questions (2026-12-06, return analysis)

Sorted by revert cost × failure cost, highest first.

### Q0: What form do the report, the slides and the poster take?
- **Chose for now:** I stopped at the material: `docs/results.md` holds every number, the figure list,
  the poster numbers and a slide order. `docs/figures/` holds SVG and 2x PNG figures.
- **Alternatives:**
  - Drafting the deliverables now: a Word or LaTeX report, a .pptx deck, and a poster. This needs the
    course's template, length limits and due dates, which I do not have.
- **If wrong:** a draft in the wrong template is rework. This surfaces when you start the report.
- **Revert cost:** none, since nothing was drafted.

### Q1: Figures without matplotlib (resolved 2026-12-06: you chose matplotlib)
- **Chose for now:** dependency-free SVG written by `pipeline/figures.py`, with PNG copies rasterized by
  macOS `sips` at twice the size (Quick Look cropped wide SVGs). matplotlib is not installed in `.venv` or in any Python on this
  machine outside WiseTrade. Installing it needs your permission (it is a download).
- **Alternatives:** `.venv/bin/pip install matplotlib` (blocked on you), then port the figures.
- **If wrong:** the figures look plainer than matplotlib's. This surfaces when you open
  `docs/figures/`.
- **Revert cost:** low. The figures read only `data/results/*.csv`, so a matplotlib version is a
  new script over the same tables.

### Q2: Work from before tonight is not committed
- **Chose for now:** left unstaged, as the overnight rule requires. Tonight's commits hold only
  new files. Not staged:
  - `docs/colab.md`, `docs/decisions.md`, `docs/verified-facts.md`, `pipeline/scoring.py` and
    `tests/test_scoring.py` (modified);
  - `colab/`, `pipeline/exposure.py` and `tests/test_exposure.py` (untracked).

  This includes the ADR amendments approved today (ADR-003, ADR-007).
- **Alternatives:** commit them first, via `/ship` or by hand.
- **If wrong:** the overnight branch alone does not hold the ADRs its code follows. This surfaces
  at review or merge.
- **Revert cost:** none. Committing them later is one step.

### Q3: Results live in `docs/results.md`, not in `verified-facts.md`
- **Chose for now:** a new file. `verified-facts.md` has uncommitted edits from before tonight (Q2),
  and editing it would mix tonight's work into your unstaged changes.
- **Alternatives:** copy the result tables into `verified-facts.md` as §14 once Q2 is committed.
- **Revert cost:** low: a copy.

### FUTURE: described extras the proposal listed but the ADRs do not
- The Sharpe ratio of the daily spread, and the score–return regression with clustered errors, would
  ease comparison with Lopez-Lira & Tang. ADR-006 keeps both out of the main presentation.
- They could be added as described numbers, not tests, if the report needs them. Nothing depends on
  them.
