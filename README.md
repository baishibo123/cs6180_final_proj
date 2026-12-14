# Did the LLM read the news or remember the future?

CS6180 (Generative AI) final project: measuring look-ahead bias in LLM stock-return prediction with
dated model vintages. The final report is [`report/main.pdf`](report/main.pdf).

**Question.** How much of an LLM's ability to predict next-day stock returns from news headlines is
explained by look-ahead bias?

**Design.** DatedGPT-instruct has twelve yearly vintages (2013–2024) of one 1.3B model, each trained
only on text up to its year. Every FNSPID headline of year y (2014–2023, 1,224,863 headlines) is
scored by three vintages: y−1 (cannot know year y), y (has read it) and 2024 (has read every year).
Firms are ranked into deciles within each trading day, and the same firms on the same days are
compared across vintages. Six tests were fixed before any return was joined.

**Findings** (bp per day, 95% block-bootstrap intervals, 2,507 trading days):

| Test | Result |
|---|---|
| Spread of the look-ahead-free vintage (H1) | 9.1 [4.3, 13.9]: holds |
| Vintage y − vintage y−1 (H2) | −1.2 [−4.2, 1.9]: no premium |
| Vintage 2024 − vintage y−1 (H2) | −0.1 [−2.6, 2.4]: no premium |
| Retrieved context − placebo / none / placebo − none | −1.0, −2.1, −1.1: no help |
| LLM − 2013 Loughran–McDonald word list | 1.0 [−3.1, 5.2]: no measurable edge |

## Repository layout

```
pipeline/          Python package: every step from raw news to figures
  news_filter.py     FNSPID news -> cleaned headline table (universe, firm link, duplicates, price-move tags)
  pit_directory.py   point-in-time security master from archived Nasdaq Trader directories
  return_join.py     next-session open-to-close returns (FNSPID prices, IBKR bars fill gaps)
  context_pool.py    BM25 ranking of earlier headlines for the context arm, and placebo draws
  bundle.py          packs scoring requests into a content-addressed bundle for Colab
  scoring.py         prompts, label log-probabilities, and collection of Colab run outputs
  exposure.py        input-side exposure test (title log-likelihood per vintage)
  lm_baseline.py     Loughran–McDonald word lists as of the end of 2013
  analysis.py        firm-sessions, deciles, spreads, the six tests, block bootstrap
  figures.py         report-size figures (docs/figures)
  paper_figures.py   figures sized for the NeurIPS report (report/figures)
  slides.py          M2 slide deck and timed narration script
  poster.py          M2 poster (40 x 27 in, PDF and 250 PPI PNG)
colab/             Colab scoring job (job.py), launcher (launch.py), local rehearsal (stage0.py), tests
scripts/           one-off data checks, IBKR price fetch, dry runs
tests/             unit tests for pipeline/
report/            final report: main.tex, references.bib, neurips_2026.sty, figures/, main.pdf
docs/              decisions (ADRs), verified facts, results, cleaning standard, Colab runbook, figures
```

`docs/decisions.md` records every design choice with its alternatives, and `docs/results.md` holds
every number in the report.

## Setup

Python 3.13.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests colab/tests
```

## Data (not in the repository)

- **FNSPID** news and prices (Dong et al., 2024), under `data/fnspid/`.
- **Nasdaq Trader** symbol directories, current and archived, under `data/reference/`.
- **Interactive Brokers** daily bars for tickers without FNSPID prices (`scripts/ibkr_fetch_daily.py`),
  under `data/ibkr/`.
- **Loughran–McDonald** Master Dictionary 1993–2025 from SRAF, under `data/lm/`.
- **DatedGPT-instruct** weights from Hugging Face (`datedgpt/datedgpt-{2013..2024}-instruct`), under
  `models/`.

## Reproduce

Each module's docstring gives its full command. In order:

```bash
.venv/bin/python -m pipeline.news_filter ...      # headline table, data/processed/
.venv/bin/python -m pipeline.return_join ...      # returns, data/processed/
.venv/bin/python -m pipeline.context_pool rank ...  && .venv/bin/python -m pipeline.context_pool contexts ...
.venv/bin/python -m pipeline.bundle pack ...      # bundle for Colab
# scoring: colab/launch.py starts colab/job.py on a Colab GPU (docs/colab.md); fp16, one session
.venv/bin/python -m pipeline.exposure sample ... && .venv/bin/python -m pipeline.exposure score ...
.venv/bin/python -m pipeline.analysis --out data/results              # all tables, about 10 s
.venv/bin/python -m pipeline.paper_figures --results data/results --out report/figures
cd report && tectonic -X compile main.tex                             # report/main.pdf
```

Settings that fix the results: moving-block bootstrap with 21-session blocks, 2,000 draws, seed 0;
sessions with at least 50 firm-sessions; deciles `ceil(10 * rank / n)` with ties ordered by ticker;
model revisions pinned in the bundle.
