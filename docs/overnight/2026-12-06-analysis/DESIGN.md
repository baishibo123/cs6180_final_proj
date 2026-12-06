# Design: return analysis (2026-12-06)

Scope tonight: score every headline (LLM routes and arms, LM tone), join returns per firm-session,
lay out the results of ADR-006, ADR-007 and ADR-021, attach block-bootstrap intervals, and draw the
figures. Everything here was fixed before any return was joined. The decisions are ADR-003 (s),
ADR-006 (layout, tests, splits, sets), ADR-007 (LM lists and layout) and ADR-021 (unit). The six
choices below were proposed on 2026-12-06. The user then said to follow the current route.

## Signatures

```python
# pipeline/lm_baseline.py: no returns
LM_SHA256 = "e2d1328682bab7d2187684fb9f5420bb730401c9eefc00daf835edd203f4859d"
def load_lists(path: Path, as_of: int = 2013) -> tuple[frozenset[str], frozenset[str]]:
    # dictionary CSV -> (positive, negative). Raises unless sha256 == LM_SHA256.
    # A word is listed when its flag is in 1..as_of or below -as_of (ADR-007).
def headline_tone(headline: pd.Series, pos: frozenset[str], neg: frozenset[str]) -> pd.DataFrame:
    # headlines -> P, N, tone. tone = (P - N) / (P + N), and 0 when P + N == 0.
    # Words are runs of A-Z after upper-casing.

# pipeline/analysis.py
def label_score(t: pd.DataFrame) -> np.ndarray:
    # signal table -> s = q_good - q_bad, with the three labels renormalized (ADR-003).
def headline_table(paths: Paths) -> pd.DataFrame:
    # files -> one row per 2014-2023 headline that has a session:
    #   row_id, ticker, session, is_list, kind, and one score column per contrast
    #   (y-1, y, 2024, ctx_none, ctx_top5, ctx_placebo, lm).
def firm_returns(returns: pd.DataFrame) -> pd.DataFrame:
    # (ticker, date) returns -> one row per (ticker, session): excess = ret_oc - market_ret_oc,
    #   usable, low_price, extreme_move.
def firm_sessions(h: pd.DataFrame, fr: pd.DataFrame, keep: pd.Series) -> pd.DataFrame:
    # headlines kept by a set -> one row per (session, ticker) with a usable return:
    #   mean score per contrast (ADR-021), n_headlines, excess, tags.
def ranks(fs: pd.DataFrame, contrast: str, min_n: int) -> pd.DataFrame:
    # firm-sessions -> session, ticker, rank, n.
    #   Ordered by score, then ticker. Sessions below min_n are left out.
def decile_means(fs, contrast, min_n=50) -> pd.DataFrame:
    # -> session x D1..D10 mean excess return. Decile = ceil(10 * rank / n).
def half_spread(fs, contrast, min_n=10) -> pd.Series:
    # -> per session: mean of the upper floor(n/2) minus mean of the lower floor(n/2).
    #   The middle firm-session of an odd n is left out.
def lm_layout(fs) -> pd.DataFrame:
    # -> per session: LM negative / none / positive means, LM spread,
    #   y-1 spread at matched breadth, and their difference.
def kind_shares(h, fs, contrast) -> pd.DataFrame:
    # -> pooled shares of each price-move kind and of list headlines among the headlines of
    #   decile 1, decile 10 and all ranked firm-sessions.
def session_matrix(h, fr) -> tuple[pd.DataFrame, dict]:
    # -> one row per core session, one column per statistic (paired contrasts differenced here),
    #   plus the kind tables.
def block_weights(n_sessions: int, block=21, draws=2000, seed=0) -> np.ndarray:
    # -> (draws, n_sessions) counts. Moving blocks: starts uniform over the n - block + 1
    #   positions, ceil(n / block) blocks concatenated and cut to n.
def summarize(m: pd.DataFrame, w: np.ndarray, groups: pd.Series | None = None) -> pd.DataFrame:
    # -> per column and group: mean over sessions, and the 2.5% and 97.5% points of the
    #   resampled means. NaN sessions are skipped, and resampled sessions keep their dates.
def run(paths: Paths, out: Path) -> None:
    # -> data/results/: sessions.parquet, tests.csv, panel_a.csv, panel_b.csv, panel_c.csv,
    #    panel_d.csv, sets.csv, small_sets.csv, kinds.csv, lm.csv, context.csv

# pipeline/figures.py: dependency-free SVG, since matplotlib is not installed (OPEN-QUESTIONS Q1)
def line_panel(...) -> str: ...      # decile curves with 95% intervals
def cumulative_panel(...) -> str: ...
def interval_rows(...) -> str: ...   # point and interval per row, for tests and splits
def main() -> None: ...              # data/results/*.csv -> docs/figures/*.svg
```

## Flow

```
signals/e263 (y-1, y, 2024) ─┐
signals/c1da (ctx_*)         ├─► [ headline_table ] ──────────────┐
headlines ── lm_baseline ────┘                                     │
returns ──────────────────────► [ firm_returns ] ──► [ firm_sessions(set) ]
                                                                   │
                     ┌───────────────────┬─────────────────────────┼──────────────┐
                     ▼                   ▼                         ▼              ▼
          [ decile_means (≥50) ] [ half_spread (≥10) ] [ lm_layout ] [ kind_shares ]
                     └───────────────────┴──────► [ session_matrix ] ◄────────────┘
                                                             │
                              [ block_weights ] ──► [ summarize ] ──► data/results/*.csv
                                                                          │
                                                                [ figures ] ──► docs/figures/*.svg
                                                                          │
                                                                  docs/results.md
```

## Choices fixed with the design

1. **Bootstrap.** Moving blocks of 21 sessions; 2,000 draws with seed 0; percentile interval. One
   weight matrix serves every statistic, so the splits use the same resamples as the tests.
2. **Ties.** Order by score, then ticker.
3. **Ranked firm-sessions.** Only those with a usable return (`price_status` ok). The ≥50 and ≥10
   thresholds count these.
4. **Small sets with an odd n.** The middle firm-session is left out.
5. **Price-move kinds.** Pooled shares, with no interval.
6. **Figures.** Tables first. Figures are hand-written SVG (Q1).

## Sets

- **Large sets (≥50 per session; deciles and tests):**
  - `all`;
  - `no_price_move`: headlines with kind `none`;
  - `no_list`: headlines that are not list headlines;
  - `no_tails`: firm-sessions without `low_price` or `extreme_move`.
- **Small sets (≥10 per session; half-spreads of y−1, y and 2024):**
  - `price_move_only`: kinds other than `none`;
  - `list_only`.

A set averages only its own headlines. A firm-session with none of them drops out of that set
(ADR-021).

## Changes during the night

- 17:40 UTC · `to_png` rasterizes with `sips` (CoreSVG) at twice the size instead of Quick Look, whose thumbnail renderer cropped and shifted wide SVGs. `figures.py` also gained `fig_tests` (core and all sets), `fig_sets`, `fig_lm` and `fig_small_sets`, all over the same CSVs.
- after the morning review · `figures.py` rewritten with matplotlib 3.11.2, installed into `.venv` with `uv pip` at your request. The same 11 figures and names, each as SVG, PDF and 200-dpi PNG; the hand-written SVG toolkit is gone.
