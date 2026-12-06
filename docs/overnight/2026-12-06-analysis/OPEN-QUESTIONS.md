# Open questions (2026-12-06, return analysis)

Sorted by revert cost × failure cost, highest first.

### Q1: Figures without matplotlib
- **Chose for now:** dependency-free SVG written by `pipeline/figures.py`, with PNG copies made by
  macOS Quick Look (`qlmanage`). matplotlib is not installed in `.venv` or in any Python on this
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
