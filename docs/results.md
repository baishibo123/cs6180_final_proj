# Results (2026-12-06)

This is the source for the report, the slides and the poster. Every number below comes from
`data/results/*.csv`, written by `pipeline.analysis`. Every figure is in `docs/figures/`, drawn with
matplotlib as SVG (slides, poster), PDF (LaTeX report) and PNG at 200 dpi.

- **Fixed in advance.** The design, the six tests and the reading rules for the splits were fixed
  before any return was joined (ADR-003, ADR-006, ADR-007, ADR-021).
- **Units.** Returns are next-session open-to-close returns in excess of SPY's return over the same
  session, in basis points (bp).
- **Intervals.** "[a, b]" is a 95% interval from a moving-block bootstrap over sessions: blocks of
  21 sessions, 2,000 draws, seed 0.
- **Marks.** ✱ marks a described interval that excludes zero. Only the six tests are tests.

## 1. Summary

1. **The look-ahead-free model's reading predicts returns (H1).**
   - Firms are ranked within each session by the score that vintage y−1 gives the news before the
     session. The top decile beats the bottom decile by **9.1 bp per session [4.3, 13.9]**, over
     2,507 sessions in 2014–2023.
   - Summed over ten years this is 227%, not compounded and before trading costs.
2. **Most of the spread comes from the worst news.**
   - Decile 1 averages −10.9 bp, against −5.1 bp for deciles 2–9 and −1.8 bp for decile 10.
   - The worst-news side therefore gives about two thirds of the spread.
3. **Knowing the period adds nothing measurable.**
   - The model trained on the news year (vintage y) differs from vintage y−1 by −1.2 bp [−4.2, 1.9].
   - The model trained on every year (vintage 2024) differs by −0.1 bp [−2.6, 2.4].
   - Neither the year split nor the month split shows a pattern that the pre-registered reading rules
     would attribute to knowing the year.
4. **Context does not help.**
   - Placing the five most related earlier headlines in the prompt does not raise the spread, either
     against five placebo headlines (−1.0 bp [−3.8, 1.8]) or against no context (−2.1 bp [−4.8, 0.6]).
5. **A fixed 2013 word list does about as well.**
   - At the same number of firms on each side, the Loughran–McDonald lists give 7.1 bp [3.2, 10.8]
     and vintage y−1 gives 8.1 bp [4.3, 11.6].
   - The difference is 1.0 bp [−3.1, 5.2].
6. **The spread is concentrated in 2022–2023.**
   - These 493 of the 2,507 sessions hold 70% of vintage y−1's cumulative spread.
   - Yearly spreads for 2014–2021 run from −1.1 to 11.9 bp.
7. **The later models did see text from the period, but it does not show in returns.**
   - On the input side, later vintages find year-y titles more familiar. Their log-likelihood gain
     is 0.029 nats per token for vintage y and 0.049 for vintage 2024 (§9).
   - The return-side contrasts (point 3) show no premium from that exposure.

## 2. What was measured

| Piece | Choice | Record |
|---|---|---|
| News | FNSPID headlines, 2014–2023: 1,224,863 rows after cleaning. Each headline is treated as date-only. | `cleaning-standard.md`, ADR-008, ADR-015 |
| Models | DatedGPT-instruct annual vintages, each trained from scratch on about 100B tokens crawled up to its year | ADR-002, `verified-facts.md` §1 |
| Routing | A headline of year y is scored by vintage y−1 (free of look-ahead), vintage y (knows the year) and vintage 2024 (knows every year) | ADR-002 amendments |
| Prompt | The replication prompt asks for good, bad or neutral. The context arm uses layout B, at vintage y−1, with no context, the top-5 related earlier headlines, or five placebo headlines. | ADR-005, ADR-010 |
| Scoring | fp16 on one G4 session: 6.8M prompts, 732M tokens, no prompt dropped. The largest golden difference was 0.006 in probability. | ADR-010, ADR-020, `verified-facts.md` §11–§12 |
| Score | s = q_good − q_bad, the three labels renormalized; it is bounded, and neutral sits in the middle | ADR-003 amendment |
| Unit | One firm-session: a ticker and its next trading session after the news date, carrying the mean s of its headlines. 734,998 have a usable return. | ADR-019, ADR-021 |
| Layout | Deciles of the firm-session mean within each session with at least 50 firm-sessions (2,507 sessions), every session weighing the same | ADR-006 |
| Baseline | Loughran–McDonald lists as of the end of 2013. The tone (P − N) / (P + N) is grouped by sign and compared with vintage y−1 at matched breadth. | ADR-007 |

## 3. The six tests

| Test | Mean, bp [95% interval] | Holds |
|---|---|---|
| 1. Spread of vintage y−1 (H1) | 9.1 [4.3, 13.9] | yes |
| 2. Vintage y − vintage y−1 | −1.2 [−4.2, 1.9] | no |
| 3. Vintage 2024 − vintage y−1 | −0.1 [−2.6, 2.4] | no |
| 4. Top-5 context − placebo | −1.0 [−3.8, 1.8] | no |
| 5. Top-5 context − no context | −2.1 [−4.8, 0.6] | no |
| 6. Placebo − no context | −1.1 [−3.4, 1.3] | no |

- **How the tests were run.**
  - A spread is decile 10 minus decile 1 within a session.
  - Tests 2–6 difference two spreads within each session before averaging, so every contrast compares
    the same firms on the same day.
  - The six were fixed in advance, and no correction for multiple tests is made (ADR-006).
- **Figure:** `fig3a_tests`.

## 4. Core figure (Panels A and B)

Mean excess return per decile, bp (Panel A; figure `fig1_deciles`):

| Decile | Vintage y−1 | Vintage y | Vintage 2024 |
|---|---|---|---|
| D1 | −10.9 [−14.8, −7.0] | −10.6 [−14.3, −7.1] | −11.1 [−14.9, −7.4] |
| D2 | −7.5 [−10.3, −4.6] | −8.0 [−11.1, −4.9] | −8.9 [−11.8, −6.2] |
| D3 | −6.1 [−9.1, −3.5] | −6.1 [−9.0, −3.5] | −7.2 [−10.3, −4.5] |
| D4 | −5.1 [−8.1, −2.1] | −3.9 [−7.2, −0.8] | −3.5 [−6.8, −0.4] |
| D5 | −3.8 [−7.6, −0.9] | −4.1 [−7.6, −1.1] | −4.7 [−7.9, −1.9] |
| D6 | −1.4 [−4.9, 2.0] | −4.8 [−8.0, −2.1] | −2.6 [−6.1, 0.8] |
| D7 | −7.1 [−11.6, −3.4] | −4.2 [−7.5, −0.8] | −3.5 [−7.3, −0.1] |
| D8 | −3.9 [−7.1, −0.9] | −4.3 [−8.0, −0.9] | −4.3 [−7.6, −1.1] |
| D9 | −5.5 [−9.3, −2.2] | −4.4 [−8.3, −0.9] | −5.2 [−8.7, −2.1] |
| D10 | −1.8 [−5.5, 1.7] | −2.7 [−6.3, 0.6] | −2.1 [−6.0, 1.5] |
| D10 − D1 | 9.1 [4.3, 13.9] | 7.9 [3.4, 12.5] | 9.0 [4.2, 13.9] |

- **Shape.** The curve rises steeply from decile 1 to decile 4 and is flat and noisy from 4 to 9.
  Decile 10 sits slightly above the flat stretch.
- **Every decile is below SPY.** Firm-sessions with news underperform the market on average, by
  −5.1 bp (`verified-facts.md` §9).
- **Panel B** (`fig2_cumulative`) sums the daily spreads:
  - 227% for vintage y−1, 198% for vintage y and 226% for vintage 2024.
  - 2022–2023 hold 70%, 67% and 79% of these sums.
  - On a 252-session year, the mean spread is about 23% a year, before costs and with daily turnover
    in both tails.

## 5. Splits (Panels C and D), read by the rules fixed in advance

By year (`fig4_by_year`), bp:

| Year | Sessions | Spread y−1 | Spread y | Spread 2024 | y − (y−1) | 2024 − (y−1) |
|---|---|---|---|---|---|---|
| 2014 | 251 | 3.0 [−9.0, 14.5] | 5.5 [−6.3, 17.7] | 5.4 [−6.6, 17.2] | 2.5 [−3.8, 10.5] | 2.4 [−3.5, 8.8] |
| 2015 | 252 | 4.4 [−6.4, 15.7] | −0.7 [−11.7, 10.1] | −0.1 [−10.2, 11.0] | −5.1 [−10.3, 0.5] | −4.4 [−10.8, 1.7] |
| 2016 | 252 | −1.1 [−8.7, 6.4] | −4.7 [−11.7, 3.1] | −4.9 [−13.3, 4.4] | −3.6 [−9.8, 3.3] | −3.8 [−10.2, 2.9] |
| 2017 | 251 | 0.8 [−6.9, 8.5] | 8.7 [0.9, 16.5] ✱ | 10.2 [2.8, 18.3] ✱ | 7.9 [2.3, 13.9] ✱ | 9.4 [3.9, 15.3] ✱ |
| 2018 | 251 | 6.9 [−2.0, 15.1] | 2.5 [−7.3, 12.3] | 2.8 [−4.4, 10.4] | −4.4 [−11.2, 2.6] | −4.1 [−9.6, 1.8] |
| 2019 | 252 | 11.9 [5.1, 18.8] ✱ | 18.2 [10.0, 25.9] ✱ | 14.3 [6.7, 22.6] ✱ | 6.2 [0.2, 12.6] ✱ | 2.3 [−3.0, 8.4] |
| 2020 | 253 | 1.2 [−23.0, 23.5] | −0.8 [−18.7, 17.2] | −0.5 [−18.5, 18.0] | −1.9 [−15.4, 15.2] | −1.7 [−13.9, 13.3] |
| 2021 | 252 | 0.1 [−14.3, 16.9] | −2.5 [−14.8, 12.7] | −8.8 [−22.5, 6.7] | −2.6 [−13.3, 8.7] | −8.8 [−16.1, −1.7] ✱ |
| 2022 | 251 | 27.5 [3.7, 53.8] ✱ | 27.0 [3.4, 51.5] ✱ | 37.5 [14.4, 62.0] ✱ | −0.5 [−9.8, 7.8] | 9.9 [1.6, 18.0] ✱ |
| 2023 | 242 | 37.0 [22.4, 53.1] ✱ | 26.5 [15.3, 36.4] ✱ | 35.2 [21.5, 50.5] ✱ | −10.5 [−27.6, 1.4] | −1.8 [−9.1, 4.7] |

By the calendar month of the session, sessions of the ten years pooled (`fig5_by_month`), bp:

| Month | Sessions | y − (y−1) | 2024 − (y−1) |
|---|---|---|---|
| Jan | 201 | −7.2 [−16.0, 0.8] | −4.1 [−14.1, 5.6] |
| Feb | 191 | 3.0 [−6.3, 11.2] | 2.0 [−5.2, 8.9] |
| Mar | 221 | −6.9 [−17.7, 3.6] | −5.2 [−15.5, 5.3] |
| Apr | 205 | −1.3 [−9.0, 6.4] | −4.3 [−13.8, 5.0] |
| May | 211 | 3.0 [−5.4, 11.8] | 4.0 [−4.6, 12.2] |
| Jun | 214 | −5.3 [−14.5, 3.0] | −0.3 [−10.7, 10.3] |
| Jul | 210 | 4.7 [−5.4, 13.7] | 1.0 [−10.0, 10.6] |
| Aug | 222 | −10.1 [−29.1, 3.2] | −1.7 [−8.0, 4.3] |
| Sep | 205 | 15.3 [3.7, 30.5] ✱ | 6.5 [−6.6, 21.7] |
| Oct | 220 | 2.3 [−3.0, 8.0] | 2.8 [−4.6, 9.6] |
| Nov | 205 | −9.5 [−19.8, 0.7] | 1.5 [−6.8, 9.4] |
| Dec | 202 | −0.8 [−10.3, 7.6] | −2.8 [−13.0, 7.2] |

The three rules of ADR-006, applied:

- **2024 − (y−1) by year.**
  - The rule: a gap that comes from the larger pool's general capability should shrink as the crawl
    years draw closer, from eleven years apart in 2014 to two in 2023. A gap that comes from knowing
    year y should not depend on that distance.
  - Observed: the yearly gaps scatter around zero with no trend (2.4, −4.4, −3.8, 9.4, −4.1, 2.3,
    −1.7, −8.8, 9.9, −1.8). Three intervals exclude zero, with mixed signs.
  - Reading: neither a capability gap that shrinks nor a steady knowing-the-year gap.
- **y − (y−1) by month.**
  - The rule: a gap that shrinks through the year would come from the aftermath of the news, and a
    flat gap fits the recency hypothesis behind vintage y.
  - Observed: the overall gap is −1.2 bp [−4.2, 1.9], and the monthly values move around zero
    without a trend through the year. September is the one exception, at 15.3 bp [3.7, 30.5].
  - Reading: there is no gap for the month pattern to explain.
- **2024 − (y−1) by month,** the control. It is flat, as expected: all twelve intervals include
  zero.

The split intervals are descriptive.
- **By chance.** Of the 44 gap intervals (20 by year, 24 by month), about two would exclude zero
  by chance alone.
- **Observed.** Six do, with mixed signs and no trend.

## 6. Comparison sets, tails and price-move headlines

The six tests in every large set (`fig3b_tests_by_set`; `fig7_sets` has each set's Panel A), bp:

| Test | All | No price-move headlines | No list headlines | No low-price or extreme-move |
|---|---|---|---|---|
| 1. Spread of vintage y−1 (H1) | 9.1 [4.3, 13.9] ✱ | 9.0 [4.4, 13.8] ✱ | 8.6 [3.4, 13.8] ✱ | 6.8 [2.7, 11.0] ✱ |
| 2. Vintage y − vintage y−1 | −1.2 [−4.2, 1.9] | −0.6 [−4.0, 2.6] | 0.3 [−3.0, 3.6] | −1.1 [−3.5, 1.5] |
| 3. Vintage 2024 − vintage y−1 | −0.1 [−2.6, 2.4] | −0.6 [−3.2, 1.9] | 0.8 [−1.9, 3.4] | −0.1 [−2.3, 2.2] |
| 4. Top-5 context − placebo | −1.0 [−3.8, 1.8] | −1.3 [−4.0, 1.5] | −2.8 [−5.5, −0.1] ✱ | −3.0 [−5.3, −0.7] ✱ |
| 5. Top-5 context − no context | −2.1 [−4.8, 0.6] | −2.1 [−5.1, 1.0] | −2.5 [−5.3, 0.3] | −3.2 [−5.6, −0.8] ✱ |
| 6. Placebo − no context | −1.1 [−3.4, 1.3] | −0.8 [−3.3, 1.9] | 0.4 [−2.3, 2.7] | −0.2 [−2.2, 1.7] |

| Set | Firm-sessions | Headlines | Median per session |
|---|---|---|---|
| All | 734,998 | 1,210,855 | 279 |
| No price-move headlines | 685,275 | 1,113,947 | 258 |
| No list headlines | 691,483 | 1,110,501 | 263 |
| No low-price or extreme-move | 694,164 | 1,147,792 | 264 |
| Price-move headlines only | 85,516 | 96,908 | 29 |
| List headlines only | 83,840 | 100,354 | 34 |

- **H1 holds in every large set.**
  - Dropping low-price and extreme-move firm-sessions lowers the spread from 9.1 to 6.8 bp, so the
    tails carry about a quarter of it. Returns are not winsorized (ADR-006).
- **Context.** When extreme moves or list headlines are removed, the top-5 context lowers the spread
  by about 3 bp.
  - Against placebo, the interval excludes zero in both sets.
  - Against no context, it excludes zero only without the tails.
  - These sets are described, not tested.
- **Small sets** (`fig9_small_sets`). Each session is split into an upper and a lower half:

  | Set | Sessions | Vintage y−1 | Vintage y | Vintage 2024 |
  |---|---|---|---|---|
  | Price-move headlines only | 2,477 | 4.5 [−1.7, 10.1] | −2.8 [−9.8, 3.9] | 4.6 [−1.9, 10.6] |
  | List headlines only | 2,424 | 1.3 [−3.4, 6.1] | −1.3 [−7.0, 3.9] | 1.1 [−4.6, 6.1] |

  None of these half-spreads is distinguishable from zero.

Price-move kinds among the headlines of deciles 1 and 10, vintage y−1:

| Tag | Decile 1, % | Decile 10, % | All ranked, % |
|---|---|---|---|
| Single move (e.g. "shares fall 5%") | 10.7 | 10.6 | 3.9 |
| Technical (e.g. moving averages) | 4.3 | 1.9 | 2.2 |
| New high or low | 1.0 | 3.7 | 0.8 |
| Price-move list | 0.4 | 0.2 | 1.0 |
| No price-move pattern | 83.6 | 83.6 | 92.0 |
| List headline (ADR-014) | 6.6 | 1.3 | 8.3 |

- **Reading rule.** A signal carried by price-move headlines would show as kinds crowding the extreme
  deciles and as a smaller spread without them.
- **Observed.** Single-move headlines do crowd both extremes, at 2.7 times their overall share, and
  vintages y and 2024 look alike (9.6–12.7%). Yet the spread without price-move headlines is 9.0 bp,
  against 9.1 with them.
- **Reading.** The signal is not carried by price-move headlines. List headlines are rare in decile
  10.

## 7. Context arm (figures `fig6a_context_deciles`, `fig6b_context_cumulative`)

| Arm | D1 | D10 | D10 − D1 |
|---|---|---|---|
| No context | −11.4 [−15.4, −7.5] | −1.4 [−5.5, 2.3] | 9.9 [5.1, 14.7] |
| Top-5 related headlines | −11.1 [−15.1, −7.4] | −3.3 [−7.3, 0.4] | 7.9 [3.0, 12.3] |
| Five placebo headlines | −11.5 [−15.3, −7.7] | −2.6 [−6.9, 0.9] | 8.9 [3.9, 13.7] |

- **What the arms compare.** All three arms use vintage y−1 and layout B, so they compare with one
  another and not with the core figure (ADR-006).
- **Layout B alone moves the scores.** It shifts answers towards neutral: 67% neutral without
  context, against 35% for the replication prompt.
  - It moves one headline's s by 0.28 on average.
  - The context itself moves s by 0.13–0.15 (`verified-facts.md` §12).
- **Spreads.** The three arms spread about as much as the replication prompt, and the context does not
  add to the spread.

## 8. Dictionary baseline (figure `fig8_lm`)

| Statistic | Mean, bp [95% interval] |
|---|---|
| Negative tone | −11.1 [−15.4, −7.4] |
| No list word, or balanced | −4.2 [−6.5, −2.2] |
| Positive tone | −4.0 [−7.3, −1.2] |
| Dictionary spread (positive − negative) | 7.1 [3.2, 10.8] |
| Vintage y−1 at the same breadth | 8.1 [4.3, 11.6] |
| Difference, vintage y−1 − dictionary | 1.0 [−3.1, 5.2] |

- **Group sizes.** Per session, the negative and positive groups hold medians of 34 and 36
  firm-sessions, out of a median of 279 with a usable return.
- **Only negative words separate returns.** The positive group earns the same as the firm-sessions
  without a list word. This matches the LLM's decile curve, where most of the spread sits in the
  worst-news decile.
- **The LLM's edge is not measurable.** At the same breadth, its edge over the 2013 word list is
  1.0 bp [−3.1, 5.2].

## 9. Input-side exposure (from `verified-facts.md` §10)

| Measure, nats per token | Δ_y (vintage y against y−1) | Δ^2024_y (vintage 2024 against y−1) |
|---|---|---|
| Whole title, mean over 2014–2023 | 0.029 [0.018, 0.039] | 0.049 [0.043, 0.056] |
| Second half given the first | 0.035 [0.021, 0.049] | 0.066 [0.057, 0.075] |

- **The measure.** Δ is a difference in differences of mean title log-likelihood:
  - first, how much more familiar vintage y finds year y's titles than year y−1's;
  - then, the same for vintage y−1, subtracted.
- **What it shows.** Later vintages did see text of the period.
- **Smaller than model-to-model differences.** Adjacent vintages differ in their general level by up
  to 0.45 nats, so Δ is small beside them.
- **No sign of verbatim memorization.** The share of titles with large drops differs little between
  years.
- **The return-side contrasts** (tests 2 and 3, Panels C and D) show no matching premium.

## 10. Limits to state in the report

- **Concentration in time.** 2022–2023 carry 70% of the cumulative spread of vintage y−1, so the
  ten-year mean leans on two years. The yearly intervals are wide (Panel C).
- **Costs and timing.**
  - The spread is a daily long-short of the extreme deciles, before trading costs.
  - Headlines are date-only, so the return window opens at the next session's open; intraday timing
    is not available.
- **Universe.** The universe is the US common stocks that FNSPID's news covers (ADR-011). Firms
  with more news coverage weigh more in it, so the results describe news-covered firms, not the
  whole market.
- **One prompt, one model family.**
  - The replication prompt and DatedGPT-instruct, about 1.3B parameters.
  - A larger model or another prompt could read the news differently.
- **Numerics.**
  - Scores were computed in fp16. The golden check is within 0.006 in probability.
  - On the golden prompts, fp16 moves neither the top nor the bottom 10% (`verified-facts.md` §11).
- **Described intervals are many.** Only the six tests are tests. A ✱ elsewhere is description.
- **Changes from the proposal.**
  - DatedGPT annual vintages replace Llama 2 against Pythia (ADR-002).
  - Within-session deciles replace the regression as the main presentation (ADR-006).
  - The input-side exposure test replaces the direct memorization probe (ADR-002 amendment).
  - Entity masking (H3) is deferred (ADR-009 amendment).

## 11. Material for the report, slides and poster

| Figure | Use |
|---|---|
| `fig1_deciles` | Main result: the decile curve of the three vintages (slides, poster centre) |
| `fig3a_tests` | The six tests in one view (slides, poster) |
| `fig2_cumulative` | The ten-year path, and the 2022–2023 concentration (slides, report) |
| `fig4_by_year`, `fig5_by_month` | Splits and their reading rules (report; one slide) |
| `fig8_lm` | Dictionary baseline (slides, poster) |
| `fig6a_context_deciles`, `fig6b_context_cumulative` | Context arm (report; one slide) |
| `fig3b_tests_by_set`, `fig7_sets`, `fig9_small_sets` | Robustness (report appendix; backup slides) |

**Poster numbers:**
- 9.1 bp per session [4.3, 13.9], for vintage y−1;
- −1.2 and −0.1 bp, the gains from knowing the year and every year;
- 1.0 bp, the LLM's edge over a 2013 word list;
- 70%, the share of the spread earned in 2022–2023.

**Slide order:**
1. Question.
2. Data and models.
3. Routing (y−1, y, 2024).
4. Score and unit.
5. Layout and tests.
6. Fig 1.
7. Fig 3a.
8. Fig 2.
9. Splits.
10. Context.
11. Dictionary.
12. Exposure.
13. Limits.
14. Conclusion.

## 12. Reproduce

```bash
.venv/bin/python -m pipeline.analysis --out data/results        # about 10 s: tables and session matrix
.venv/bin/python -m pipeline.figures --results data/results --out docs/figures
.venv/bin/python -m pytest -q tests
```

The analysis reads these inputs:
- the two signal tables in `data/signals/`, from `collect_scores` (`verified-facts.md` §11–§12);
- the headline and return tables in `data/processed/`;
- the dictionary in `data/lm/`.
