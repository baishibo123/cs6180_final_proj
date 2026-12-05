# Verified Facts for the Replication Design

Checked on 2026-11-26 against primary sources: papers, Hugging Face model cards and APIs,
and the FNSPID files. This file holds facts only. Design decisions go to `decisions.md`.

## 1. Point-in-time model families

| | DatedGPT | PIT (Kelly et al., 2026) | ChronoGPT-Instruct |
|---|---|---|---|
| Paper | arXiv:2603.11838 (v2, 2026-07-23) | arXiv:2607.11889; NBER WP 35247 | arXiv:2510.11677 |
| Weights | `datedgpt/datedgpt-{2013..2024}-{base,instruct}` | `Diamegs/PIT-{1B,4B,4B-FT}-YYYYMM` (account linked from the paper) | `manelalab/chrono-gpt-instruct-v1-YYYY1231`, base `chrono-gpt-v1-*` |
| Vintages | Annual 2013–2024, by Common Crawl crawl year | Year-end 2013-12 to 2024-12 (2015-11 replaces 2015-12). Monthly checkpoints were trained but not released. | Annual 1999–2024 |
| Size / context | 1.3B / 2,048 tokens | PIT-4B: 4.2B / 2,048 tokens | 1.55B / 1,792 tokens |
| Loading | `LlamaForCausalLM`, plain transformers; card reports a vLLM 0.27.1 smoke test | Custom code, `trust_remote_code=True` | Custom PyTorch module `ChronoGPT_instruct.py`; no transformers or vLLM class |
| Checkpoint file | 2.69 GB (bf16) | 17.75 GB (fp32) | 7.43 GB (fp32) |
| License on card | None stated | Apache-2.0 | MIT |
| Pretraining data | FineWeb-Edu filtered by crawl date, ~100B tokens per vintage, each vintage trained from scratch | FineWeb as one temporally ordered stream (continual), 1T tokens | Historical web, archived news, scientific text |
| Instruction data | DatedInstruct: QA pairs built from that year's documents under a lexical constraint | Tulu-3 and IFEval-like data, kept only if gpt-5-nano labels it "timeless"; LoRA | Tulu-3 and others, kept only if GPT-4.1 labels it pre-2000 knowledge |
| Training cost (paper) | ~2,000 A100 GPU-hours per vintage | ~28,000 GPU-hours for the PIT-4B stream | — |

- The `datedgpt-2022-instruct` card says the checkpoint was replaced on 2026-10-14 with new SFT
  hyperparameters, so the weights may differ from those behind the paper's tables. Pin a revision.

## 2. Headline-return evidence

### DatedGPT paper, Tables 3 and 4

The sample is 61,290 firm-day headlines, 2014–2024. Prompt: "Classify this news headline as either
good, or bad, or neutral for the stock price of company." The paper regresses the next-day return
with firm and date fixed effects and standard errors clustered by date, and also reports a
daily equal-weighted long-short portfolio. Values below are as printed.

| Model | Lookahead-free (vintage y−1 scores year y): β·SD bp, Sharpe | v2024 scores all years: β·SD bp, Sharpe | Lookahead premium β2·SD bp (t) |
|---|---|---|---|
| DatedGPT-instruct | 28.3, 3.20 | 33.0, 3.65 | 26.4 (10.65) |
| DatedGPT-base | 4.9, 0.78 | 5.9, 1.27 | 7.7 (3.13) |
| PIT-4B | 29.6, 3.37 | 32.7, 3.52 | 40.1 (10.98) |
| PIT-4B-FT | 5.9, 0.86 | 9.7, 1.46 | 12.2 (3.99) |
| ChronoGPT-Instruct | 5.8, 0.59 | 0.0, 1.22 | 0.0 (1.51) |
| ChronoGPT-base | 0.0, 0.18 | 0.0, 0.18 | 0.0 (0.90) |
| Llama-2-7B-chat (off the shelf) | 13.4, 1.63 | — | — |

The premium decomposition is `r = α_i + δ_t + β1·s_free + β2·(s_biased − s_free) + ε`.

### ChronoGPT-Instruct paper, own evaluation

- Data: Dow Jones Newswire, 2007-01 to 2023-07, with CRSP close-to-close returns on t+1.
- H−L Sharpe for the realtime model (vintage y−1) is 0.95. Comparison models: Qwen-1.5-1.8B-Chat
  1.53, Llama-3.2-3B-Instruct 1.76, Llama-3.2-1B-Instruct 0.38.

### Lopez-Lira & Tang (arXiv:2304.07619, version of 2025-10-28)

- Sample: October 2021 to May 2024, 4,123 U.S. common stocks, `gpt-4-0314`.
- Prompt: YES / NO / UNKNOWN, mapped to +1 / −1 / 0.
- Filters:
  - RavenPack relevance score of 100.
  - Full articles and press releases only.
  - "stock-gain" and "stock-loss" headlines dropped.
  - Same-company, same-day headlines dropped if their Optimal String Alignment similarity to an
    earlier one is above 0.6.
- Table 5 reports the drift long-short Sharpe on overnight news. The legs give the average number
  of stocks per day.

  | Model | Drift Sharpe | Note |
  |---|---|---|
  | GPT-4 | 2.97 | |
  | GPT-3.5 | 1.66 | Short leg averages 6 stocks |
  | Llama2-70b | 0.97 | t(α) 1.58 |
  | Llama2-13b | 0.78 | t(α) 1.27 |
  | Llama2-7b | −0.43 | Short leg averages 0 stocks |
  | GPT-2 | −0.11 | |
  | GPT-1 | −0.64 | |

## 3. FNSPID

### News: `Stock_news/nasdaq_exteral_data.csv`

The file is 23,232,979,597 bytes, and its SHA256 matches the Hugging Face etag.

- **Ticker-tagged rows by year:**

  | Year | Rows | Year | Rows |
  |---|---|---|---|
  | 2010 | 104,508 | 2017 | 456,731 |
  | 2011 | 193,742 | 2018 | 654,639 |
  | 2012 | 269,671 | 2019 | 640,422 |
  | 2013 | 279,092 | 2020 | 351,832 |
  | 2014 | 335,415 | 2021 | 181,623 |
  | 2015 | 523,560 | 2022 | 280,354 |
  | 2016 | 506,555 | 2023 | 954,117 |

  No row before 2009 has a ticker.
- **End of coverage:** the data effectively ends on 2023-12-16. Later days have single-digit
  counts.
- **Timestamps:** `Date` carries no time of day. It is `00:00:00 UTC` for 100% of rows in
  2023-07..11 and 93% in 2023-12, so publication can be placed on a day but not before or after
  the open or close.
- **Source fields:** `Publisher` is empty, and every URL is on `www.nasdaq.com` (checked for
  2023H2).
- **Source mix by year:** the file is single-source only from 2021 on. Share of ticker-tagged rows
  by URL host (%):

  | Year | nasdaq.com | benzinga.com | seekingalpha.com | zacks.com | gurufocus.com | other |
  |---|---|---|---|---|---|---|
  | 2014 | 26.9 | 40.5 | 1.1 | 21.9 | 3.0 | 6.6 |
  | 2015 | 20.3 | 26.2 | 33.0 | 12.3 | 2.5 | 5.6 |
  | 2016 | 26.0 | 28.5 | 37.9 | 0.2 | 2.3 | 5.2 |
  | 2017 | 37.4 | 27.5 | 17.2 | 7.6 | 6.3 | 4.0 |
  | 2018 | 26.7 | 22.8 | 35.1 | 10.0 | 3.7 | 1.6 |
  | 2019 | 19.0 | 28.6 | 34.4 | 12.1 | 3.7 | 2.2 |
  | 2020 | 42.7 | 29.9 | 0.0 | 8.6 | 14.6 | 4.2 |
  | 2021–2023 | 100.0 | 0 | 0 | 0 | 0 | 0 |
- **Multi-ticker tagging (checked for 2023H2 only):**
  - In 2023-08..11, 63–71% of ticker-rows come from URLs tagged to more than 10 tickers. In
    2023-12 the share is 97.9%.
  - Keeping only URLs tagged to 10 or fewer tickers, Aug 1–Dec 16 2023 has 119,309 rows over
    3,424 tickers, with a median of 10 rows per ticker.
- **Types:** `Stock_symbol` has mixed dtypes, so read it as `str`.

### News: `Stock_news/All_external.csv`

Checked 2026-11-30 by `scripts/fnspid_all_external_check.py`, plus an independent spot check.

- **File:** 5,731,397,037 bytes; SHA256 matches the Hugging Face etag. It has 13,057,514 rows,
  none malformed. The last `Date` is 2020-06-11.
- **It adds nothing for ticker news.**
  - 100% of its 2014–2020 (ticker, date, title) triples appear verbatim in
    `nasdaq_exteral_data.csv`. An independent sample of 400 from 2016 and 2019 found 400 of 400.
  - Its 2007 and 2008 row counts equal the nasdaq file's (464,439 and 1,056,009).
  - So the nasdaq file is the union of nasdaq.com articles and this "external" file.
- **Ticker-rows:** 3,252,887.
  - 55,987 of them (1.7%) carry a clock time. All are Benzinga, at most 10 per ticker, and
    28,392 fall in January–June 2020.
- **Rows without tickers:** these are the ones with most clock times — Reuters (8.56M), lenta.ru
  (0.80M, Russian), and Bloomberg (0.45M).
- **Mislabeled clocks.** Every timestamp is labeled UTC, but:
  - **Benzinga:** the clock is a fixed UTC−8 with no DST, i.e. ET = recorded + 4 h on EDT dates
    and + 3 h on EST dates. Evidence: of 607 articles whose publication window is fixed by their
    title, 99.8% fall inside the window under UTC−8, versus 11.5% taking the UTC label at face
    value. The same values appear in the nasdaq file.
  - **Reuters:** true UTC in 2007–2009, US Eastern wall time in 2010–2016.
- **Day-level dates hold up.** Titles that name a weekday match the recorded date for 99.7% of
  date-only rows.

### Point-in-time symbol directories (Wayback Machine)

Checked 2026-11-30 by `scripts/fnspid_pit_directory_check.py`.

- **Source:** 79 archived snapshots of Nasdaq Trader `nasdaqlisted.txt` (53) and
  `otherlisted.txt` (26), 2013–2023, at most one per month. They total 20 MB and are stored in
  `data/reference/wayback/` with `manifest.tsv`. Two files came back gzip-compressed and were
  decompressed.
- **Gaps and format:** `otherlisted.txt` (NYSE and other exchanges) has no snapshot in 2014–2016,
  2021, or 2023. Early `nasdaqlisted.txt` snapshots have no ETF column.
- **OpenFIGI does not help:** its ticker mapping resolves only currently trading symbols. Of 10
  tested, only SNDK resolved, and it returned the 2025 Sandisk.
- **Coverage:** 2014–2023 ticker-rows matched to the snapshot entry nearest to mid-year.

  | Year | Within 1 year | 1–3 years | Unresolved |
  |---|---|---|---|
  | 2014 | 97.8% | 1.9% | 0.2% |
  | 2015 | 37.5% | 62.0% | 0.3% |
  | 2016 | 96.0% | 3.5% | 0.4% |
  | 2017–2023 | 96.3–99.5% | 0.0–3.4% | 0.0–0.9% |

  The 2015 shift comes from the missing NYSE snapshots. Of the 1,304,210 rows whose ticker is
  absent from today's directory, 98.7% resolve within 3 years.
- **Point-in-time security types,** as a share of all 2014–2023 ticker-rows (matches within 3
  years; same regex rules):

  | Type | Share of rows |
  |---|---|
  | Common | 67.6% (vs 49.6% with today's directory alone) |
  | ETF or fund | 15.8% |
  | ADR | 3.9% |
  | Unclassified names | 2.8% |
  | Ordinary shares | 2.6% |
  | Notes | 2.2% |
  | Preferred | 2.0% |
  | MLP units | 1.2% |
  | Warrants | 0.8% |

- **Renames and recycled tickers:** 343,318 rows over 880 tickers have a point-in-time name whose
  first word differs from today's. Examples:

  | Ticker | Then | Today |
  |---|---|---|
  | GE | General Electric | GE Aerospace |
  | SLB | Schlumberger | SLB |
  | XOM | Exxon Mobil Corporation | ExxonMobil Holdings Corporation |
  | SNDK | SanDisk (old) | Sandisk (2025) |

- **Unclassified names** include:
  - typos ("Commmon Stock", "Common Stcok");
  - singular forms ("Common Share", "Ordinary Share");
  - the spelling "Depository";
  - "Subordinate Voting Shares" and "Registered Shares";
  - business development companies;
  - Nasdaq test symbols.

### Does the headline name the tagged firm? (sample of 30,000 rows, 2014–2023)

Checked 2026-12-01 by `scripts/fnspid_link_check.py`.

- **Universe:** 67.2% of the sampled ticker-rows resolve to a point-in-time common stock.
- **Pass rates among those common-stock rows:**

  | Rule | Pass rate |
  |---|---|
  | Explicit ticker, e.g. "(XOM)", "(NYSE: XOM)", "$AAPL" | 10.7% |
  | Full point-in-time name without legal suffixes | 31.1% |
  | Distinctive first word of the name | 22.0% |
  | Bare upper-case ticker of 3+ letters | 16.4% |
  | Any of the first three | 36.4% |
  | Any of the four | 41.8% (35.1–48.9% by year) |

- **What the bare-ticker rule adds:** mostly list-style headlines ("Notable Thursday Option
  Activity: SONO, SPCE, RNG", "VO, DXCM, LULU, DOCU: ETF Inflow Alert"). Titles listing three
  or more tickers make up 4.2% of rows overall and 6.5–11.2% in 2021–2023.
- **Rows that fail every rule** are mostly roundups or stories about another firm: "5 Best Stocks
  to Buy on Powell Testimony" tagged PGR; a FedEx earnings preview tagged CSX; "Stocks That Hit
  52-Week Highs On Thursday" tagged GABC.
- **A known false negative:** a case mismatch between the directory name and the headline
  ("Ringcentral" vs "RingCentral").

### Duplicates and price-move headlines

Checked 2026-12-01 by `scripts/fnspid_duplicate_check.py` (full file) and
`scripts/fnspid_link_check.py` (the same 30,000-row sample).

- **Exact duplicates** (same ticker, calendar date and URL): 0.03–0.86% of ticker-rows per year,
  13K rows over 2014–2023. Almost all also repeat the title, so they are one document stored
  twice.
- **Reprints** (same ticker, date and title, different URL): 0.6–7.4% of rows per year. These are
  kept (ADR-004).
- **Same (ticker, URL) on different dates:** 390 pairs out of 4.87M (0.01%).
- **Price-move headlines:** 7.6% of rows passing `check_link` match the candidate patterns
  (5.4–14.7% by year, highest in 2022). By kind:

  | Kind | Share of rows passing `check_link` |
  |---|---|
  | Single-stock move ("Stock Jumps 5.3%", "Down 1.2% Since Last Earnings Report") | 4.1% |
  | Technical ("Oversold Conditions", "Cross Above … Moving Average") | 2.0% |
  | Price lists ("Pre-Market Most Active", "Mid-Afternoon Market Update") | 1.0% |
  | New highs or lows ("Hits 52-Week High") | 0.8% |

  All 20 of 20 randomly drawn tagged headlines were price-move headlines. Some also give a reason
  ("Shares Up 22.5% … After Q4 Earnings Beat").

### `news_filter` output, 2013-10-01 to 2023 (third full run, 2026-12-05)

Command: `.venv/bin/python -m pipeline.news_filter … --start 2013-10-01 --end 2023-12-31 --out
data/processed` (75 s). Outputs: `data/processed/headlines_20131001_20231231.parquet` and
`funnel_20131001_20231231.csv`. The names in quotes in the table header are the funnel's column
names.

How the kept count changed across runs (2014–2023):

| Run | Change | Headlines |
|---|---|---|
| First (2026-12-01) | ADR-011 to ADR-015 | 1,244,193 |
| Second (2026-12-05) | Bare names typed (ADR-017); 2013 Q4 context rows added | 1,271,504 |
| Third (2026-12-05) | Foreign, REIT and L.P. markers applied to all names (ADR-017 amendment) | 1,208,784 |

| Year | Raw | After universe ("universe") | After check_link ("check_link") | After dedup ("dedup") | Kept % |
|---|---|---|---|---|---|
| 2013 (Q4, context only) | 68,314 | 38,179 | 15,423 | 15,416 | 22.6 |
| 2014 | 335,415 | 185,315 | 77,824 | 77,800 | 23.2 |
| 2015 | 523,560 | 271,203 | 119,137 | 118,313 | 22.6 |
| 2016 | 506,555 | 273,969 | 121,212 | 121,184 | 23.9 |
| 2017 | 456,731 | 282,899 | 119,086 | 119,023 | 26.1 |
| 2018 | 654,639 | 395,773 | 171,819 | 171,725 | 26.2 |
| 2019 | 640,422 | 405,035 | 190,684 | 189,671 | 29.6 |
| 2020 | 351,832 | 258,108 | 108,534 | 108,259 | 30.8 |
| 2021 | 181,623 | 135,881 | 69,169 | 69,167 | 38.1 |
| 2022 | 280,354 | 217,178 | 98,757 | 98,756 | 35.2 |
| 2023 | 954,117 | 348,078 | 134,890 | 134,886 | 14.1 |
| **Total 2014–2023** | **4,885,248** | **2,773,439** | **1,211,112** | **1,208,784** | **24.7** |

All counts below are for 2014–2023.

- **The output** has 1,208,784 headlines over 3,312 tickers. The 2013 Q4 rows add 15,416
  context-only headlines.
- **Sources:** nasdaq.com 593,073 rows; benzinga.com 300,649; seekingalpha.com 160,192;
  zacks.com 82,538; gurufocus.com 41,617; investors.com 17,711.
- **`resolve_universe` exclusions (rows):**

  | Reason | Rows |
  |---|---|
  | Fund or ETF | 773,218 |
  | No price file | 391,690 |
  | Foreign by name (rules 10 and 11) | 200,903 |
  | ADR | 181,709 |
  | Foreign ordinary shares | 143,550 |
  | Notes | 108,227 |
  | Preferred | 100,892 |
  | MLP units | 57,004 |
  | Warrants | 40,482 |
  | Unresolved | 37,984 |
  | REIT, L.P. or Trust by name | 37,764 |
  | Units | 19,430 |
  | Trust shares | 15,441 |
  | Unclassified name (rule 11.2) | 2,595 |
  | Non-kept exchange | 888 |
  | Rights | 32 |

- **How kept rows matched (`link_by`):**

  | Matcher | Rows | Share |
  |---|---|---|
  | name | 591,205 | 48.9% |
  | ticker | 320,349 | 26.5% |
  | bare_ticker | 218,050 | 18.0% |
  | first_word | 79,180 | 6.6% |

- **Tags:**
  - list-style headlines: 100,497 (8.3%);
  - price-move headlines: 96,847 (8.0%) — single_move 47,671, technical 26,951, list 12,416,
    new_high_low 9,809.
- **No price file.** In the first run, 1,422 common-stock tickers with news had no FNSPID price
  file (400,853 rows). They include:
  - firms no longer listed (YHOO, TWX, AET, WFM, BHI);
  - large firms still listed: NVDA, META, BRK-B, VZ, SNAP, SPG, WMB.

  Only 14.8% of these tickers appear in today's directory. In the third run the gap is 391,690
  rows. These firms are dropped (ADR-018).
- **Bare names (rule 11, ADR-017).** Before ADR-017, 118,448 resolved rows (2013 Q4 to 2023)
  carried a name that rules 1–10 could not type. Rule 11 types them as follows:

  | Type | Rows | On a kept exchange with a price file |
  |---|---|---|
  | common | 69,258 | 61,318 |
  | foreign | 28,243 | 21,821 |
  | REIT, L.P. or Trust | 13,618 | 12,040 |
  | fund | 4,382 | 2,652 |
  | other | 2,620 | 560 |
  | ordinary shares or ADR (rule-9 and rule-4 fixes) | 327 | 278 |

  Common examples: AT&T, Visa, Foot Locker, Advance Auto Parts, AMETEK, XPO Logistics.
- **Markers on "Common Stock" names (ADR-017 amendment).** Applying the foreign, REIT and L.P.
  markers to names typed common by rule 10 removes 62,720 headlines. About 56,400 of them carry
  a foreign marker and about 6,300 carry REIT or L.P.
  - Most are ADRs listed as "Common Stock" (Novartis AG, GlaxoSmithKline PLC, Petrobras S.A.)
    and foreign-incorporated issuers (Schlumberger N.V., Marvell Technology Group Ltd.).
  - The REIT and L.P. rows include American Tower (REIT) and Enterprise Products Partners L.P.
  - About 3,000 of the removed rows belong to US issuers whose legal name ends in "Ltd.": G-III
    Apparel Group, Steven Madden, Vector Group, Trimble Navigation, Marten Transport.

### Prices: `Stock_price/full_history.zip`

The file was downloaded on 2026-12-05 to `data/fnspid/prices/`:
- size 589,525,596 bytes;
- SHA-256 `03da4fce7ebea90d5715ba3501773d410ae663b617027b338ef000a9955dab91`, equal to Hugging
  Face's `x-linked-etag`;
- dataset commit `bf9189c4`.

- **Layout.** 7,693 per-ticker CSVs sit under `full_history/`. The zip also holds macOS
  `__MACOSX/._*` metadata entries, which are not data.
  - The columns are `date, open, high, low, close, adj close, volume`, in an order that differs
    between files.
  - Rows run newest first.
- **Split basis.** `open` and `close` are split-adjusted on one basis. For example, the closes
  just before these splits are the adjusted values:

  | Ticker | Date | Close in the file | Raw close | Splits |
  |---|---|---|---|---|
  | AAPL | 2020-08-28 | 124.81 | 499.23 | 4:1 on 2020-08-31 |
  | TSLA | 2020-08-28 | 147.56 | 2,213.40 | 5:1 in 2020, 3:1 in 2022 |
  | AMZN | 2022-06-03 | 122.35 | 2,447.00 | 20:1 on 2022-06-06 |

  `adj close` also adjusts for dividends. A session's open-to-close return is therefore not
  affected by splits.
- **Calendar.** SPY has 252, 252, 252, 251, 251, 252, 253, 252, 251 and 249 sessions in 2014–2023;
  the 2023 count runs through 12-28. These match the NYSE calendar, and no session has zero
  volume.
- **Files that stop early.** Many files end before 2023-12-28 although the firm kept trading:

  | Last date | Files |
  |---|---|
  | 2023-12-28 (end of data) | 4,429 |
  | 2020-07-02 | 2,351 |
  | 2020-06-19 | 425 |
  | 2020-04-01 | 301 |

  639 of the 3,312 tickers in the headline table have a file ending on 2020-07-02 (SBUX, MMM,
  PM, MCK). GOOGL's file ends on 2020-04-01.
- **Delisted names.** Some delisted names have files (BBBY, FRC, TWTR, ATVI, CTXS), but SIVB does
  not.
- **Other securities.** The files include ETFs, warrants and preferreds (e.g. BROGW, BPYPO).

### `return_join` output (2026-12-05)

Command: `.venv/bin/python -m pipeline.return_join --headlines
data/processed/headlines_20131001_20231231.parquet --prices data/fnspid/prices/full_history.zip
--out data/processed` (6 s). Output: `data/processed/returns_20131001_20231231.parquet`, one row
per (ticker, news date). In the table, low_price and extreme_move count only `ok` rows.

| Year | (ticker, date) pairs | ok | no_price | no_trade | low_price | extreme_move |
|---|---|---|---|---|---|---|
| 2013 (Q4) | 10,119 | 9,356 | 754 | 9 | 265 | 1 |
| 2014 | 50,686 | 47,040 | 3,538 | 108 | 1,553 | 3 |
| 2015 | 70,532 | 69,041 | 1,344 | 147 | 3,406 | 1 |
| 2016 | 72,713 | 71,910 | 650 | 153 | 4,477 | 11 |
| 2017 | 75,094 | 74,570 | 431 | 93 | 4,041 | 5 |
| 2018 | 95,877 | 95,418 | 377 | 82 | 5,892 | 11 |
| 2019 | 106,322 | 105,951 | 334 | 37 | 8,372 | 6 |
| 2020 | 68,280 | 66,284 | 1,977 | 19 | 5,342 | 27 |
| 2021 | 51,711 | 48,519 | 3,172 | 20 | 1,185 | 10 |
| 2022 | 70,358 | 66,154 | 4,192 | 12 | 2,446 | 8 |
| 2023 | 86,726 | 81,485 | 5,226 | 15 | 3,759 | 4 |
| **Total 2014–2023** | **748,299** | **726,372** | **21,241** | **686** | **40,473** | **86** |

- **Why `no_price` (2014–2023):**
  - the file ended before the session: 14,193;
  - the file starts after the session, because it covers a later listing (DOW, BTU): 6,604;
  - a gap inside the file: 441;
  - the news date is after the last session: 3.
- **`bad_price`:** none.
- **Returns of `ok` rows:**

  | Quantile | 0.1% | 1% | 50% | 99% | 99.9% |
  |---|---|---|---|---|---|
  | Open-to-close return | −20.6% | −9.4% | 0.0% | +9.5% | +22.5% |

  86 rows move more than 50% within the session. The largest are ADTX (+468%, 2023-08-30) and
  SAEX (+300%, 2016-08-03).

## 4. Local inference dry run (2026-11-30)

Scripts: `scripts/make_dryrun_sample.py`, `scripts/dryrun_datedgpt.py`.

### Setup

- **Machine:** MacBook Air, Apple M5 (10-core GPU), 32 GB.
- **Software:** torch 2.15.0 (MPS), transformers 5.24.1, mlx 0.32.5, mlx-lm 0.32.2.
- **Model:** `datedgpt/datedgpt-2013-instruct` at revision
  `c4288c4680c3d82b0aa14ebe95c91d92c8a6668e`.
  - The `model.safetensors` SHA256 `09bc26a6…7ee7` matches the Hugging Face LFS oid.
  - 1.35B parameters; it loads in about 6 s and uses 2.5 GiB on MPS.
- **Sample:** 1,000 random 2014 headlines whose ticker maps to a "Common Stock" entry in today's
  directory. 2014 has 154,873 such rows over 1,871 tickers.

### Results

- **Tokenization.** `YES` → `▁YES`, `NO` → `▁NO`, and `UNKNOWN` → `▁UN K NO WN` (4 tokens).
  `good`, `bad`, and `neutral` are one token each.
- **Label following:**

  | Prompt | Median next-token probability on the label tokens | Most common top-1 next tokens |
  |---|---|---|
  | Lopez-Lira & Tang (YES / NO / UNKNOWN) | 0.001 | `▁Good` 73.6% |
  | DatedGPT paper (good / bad / neutral) | 0.999 | good 43.5%, neutral 40.9%, bad 15.6% |

  With the Lopez-Lira prompt, greedy generations answer "Good.", echo the headline, or repeat
  "Good." The DatedGPT prompt yields "good." or "bad.".
- **First-token vs full-label scoring.** On 64 headlines, score correlation is 0.9935 for the
  Lopez-Lira labels (UNKNOWN is multi-token) and 1.0000 for the DatedGPT labels.
- **Batching noise.** The same headline scored alone vs in a batch of 32: maximum absolute
  difference in normalized label probability, DatedGPT prompt, 256 headlines.

  | Backend and dtype | Max difference |
  |---|---|
  | torch MPS bf16 | 0.031 |
  | torch MPS fp16 | 0.006 |
  | torch MPS fp32 | 0.000 |
  | MLX bf16 | 0.025 |

  Scores from different dtypes correlate at 0.9999. MLX bf16 vs torch bf16: correlation
  0.99982, argmax agreement 99.6%, largest score difference 0.14.
- **Throughput.** Prompt prefill only, length-sorted batches; batch sizes 8–64 change little.

  | Backend | Tokens/s | Headlines/s |
  |---|---|---|
  | torch MPS bf16 | ~1,650 | 13 (Lopez-Lira prompt, 127 tokens); 27 (DatedGPT prompt, ~60 tokens) |
  | torch MPS fp32 | — | 8.5 (DatedGPT prompt) |
  | MLX bf16 | ~1,970 | 33 (DatedGPT prompt) |

## 5. Scoring requests and the first bundle (2026-12-05)

Code: `pipeline/scoring.py`, `pipeline/bundle.py`. Input: the third-run headline table
(`data/processed/headlines_20131001_20231231.parquet`). Its 1,208,784 rows dated 2014–2023 are
scored; the 15,416 rows of 2013 Q4 are context only.

### Rendering

- **The batched path matches the spike.** The batched path joins the chat prefix, the filled
  template and the chat suffix, and tokenizes in chunks. It gives exactly the token ids that the
  dry-run spike's `apply_chat_template` gives, one prompt at a time. All 5,000 headlines checked
  match:
  - 4,000 random rows from 2014–2023;
  - 1,000 rows with non-ASCII characters, tabs, newlines or double spaces.
- **Prompt shape.** Every sequence starts with BOS (id 1) and ends with ` [/INST]` (ids 518,
  29914, 25580, 29962).
- **Titles are used verbatim.** Of the 1,224,200 titles:
  - 23,249 contain non-ASCII characters;
  - 5 contain a tab or a newline;
  - 8 contain a double space.

### Requests per vintage

Each row goes to vintage y−1 and to vintage 2024. A request is one distinct token sequence per
vintage. Lengths are in tokens.

| Vintage | News year | Rows | Requests | Tokens | Mean length | 99th percentile | Max | Units |
|---|---|---|---|---|---|---|---|---|
| 2013 | 2014 | 77,800 | 71,654 | 4,462,433 | 62.3 | 96 | 163 | 1 |
| 2014 | 2015 | 118,313 | 109,171 | 6,571,031 | 60.2 | 97 | 163 | 1 |
| 2015 | 2016 | 121,184 | 116,102 | 7,086,495 | 61.0 | 101 | 159 | 1 |
| 2016 | 2017 | 119,023 | 111,085 | 6,919,595 | 62.3 | 105 | 167 | 1 |
| 2017 | 2018 | 171,725 | 157,535 | 9,631,121 | 61.1 | 107 | 184 | 2 |
| 2018 | 2019 | 189,671 | 177,523 | 10,674,606 | 60.1 | 101 | 183 | 2 |
| 2019 | 2020 | 108,259 | 104,996 | 6,311,226 | 60.1 | 98 | 154 | 1 |
| 2020 | 2021 | 69,167 | 67,036 | 3,917,885 | 58.4 | 94 | 104 | 1 |
| 2021 | 2022 | 98,756 | 90,817 | 5,268,135 | 58.0 | 94 | 105 | 1 |
| 2022 | 2023 | 134,886 | 112,399 | 6,422,901 | 57.1 | 93 | 107 | 1 |
| **2013–2022** | 2014–2023 | **1,208,784** | **1,118,318** | **67,265,428** | 60.1 | | | **12** |
| 2024 | 2014–2023 | 1,208,784 | 1,079,002 | 65,211,914 | 60.4 | 99 | 184 | 9 |
| **Total** | | **2,417,568** | **2,197,320** | **132,477,342** | 60.3 | | | **21** |

- **Repeated prompts.** The 1,208,784 scored rows hold 1,079,002 distinct prompts (89.3%). A
  prompt repeats when the same company name and title appear at another URL, or under another
  ticker with the same company name.
- **Prompts that recur in later years.** These add 39,316 requests. Each year's vintage y−1
  scores them again, so the y−1 vintages hold 1,118,318 requests, against 1,079,002 for vintage
  2024.

### Bundle `22d829ac9c9d4c1c`

- **Command:** `.venv/bin/python -m pipeline.bundle pack --headlines
  data/processed/headlines_20131001_20231231.parquet --model models/datedgpt-2013-instruct
  --golden data/golden/51b93600c28b3493 --unit-tokens 8000000 --out data/bundles`. It took 55 s,
  including `check_bundle`, with a peak memory footprint of 4.7 GB.
- **Size:** 21 units of up to 8M tokens each (`colab.md` §5). The units take 125.7 MB; the whole
  folder takes 126.2 MB.
- **`check_bundle`:** every check passed:
  - checks 1–7 of `colab.md` §2;
  - the golden folder;
  - 1,000 sampled rows, rendered and tokenized again.
- **The bundle id changes** whenever the headline table changes.

### Golden reference `data/golden/51b93600c28b3493/`

The folder is named after the prompt spec's hash.

- **Command:** `.venv/bin/python -m pipeline.bundle golden` with `--n 2000`. It took 298 s,
  including building the requests, with a peak resident set of 7.1 GB.
- **Prompts:** 2,000 vintage-2013 requests, spread evenly over the length ranking. They run from
  36 to 163 tokens, median 60.
- **Numerics:** fp32, torch 2.15.0 on MPS, transformers 5.24.1, one prompt per forward pass, so
  no padding.
- **Results:**
  - Label mass: minimum 0.9666; 1st percentile 0.9904; 10th percentile 0.9976; median 0.9994.
  - The top-1 next token is always one of the three labels: good 42.2%, neutral 41.4%, bad 16.4%.
    The dry run's 1,000 random 2014 headlines in bf16 gave 43.5%, 40.9% and 15.6% (§4).
  - `▁Good` and `▁Bad` together hold at most 0.0011.
  - The lowest label masses go to list and quote titles. For example, "Technology Sector Update
    for 12/29/2014: GOOG, CSIQ, TRP, SONS" gets 0.9666, and its next candidate after the labels is
    `▁GO`.

## Sources

- DatedGPT: https://arxiv.org/abs/2603.11838 ; https://huggingface.co/datedgpt
- PIT: https://arxiv.org/abs/2607.11889 ; https://www.nber.org/papers/w35247 ; https://huggingface.co/Diamegs ; https://github.com/DjoFE2021/Point-In-Time-LLM
- ChronoGPT-Instruct: https://arxiv.org/abs/2510.11677 ; https://huggingface.co/manelalab
- Lopez-Lira & Tang: https://arxiv.org/abs/2304.07619
- FNSPID: https://huggingface.co/datasets/Zihan1004/FNSPID
- DatedGPT-2013-instruct: https://huggingface.co/datedgpt/datedgpt-2013-instruct
