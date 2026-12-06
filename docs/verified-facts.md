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

### `news_filter` output, 2013-10-01 to 2023 (fourth full run, 2026-12-05)

Command: `.venv/bin/python -m pipeline.news_filter … --price-tickers data/fnspid/price_tickers.txt
data/ibkr/price_tickers.txt --start 2013-10-01 --end 2023-12-31 --out data/processed` (75 s).
Outputs: `data/processed/headlines_20131001_20231231.parquet` and
`funnel_20131001_20231231.csv`. The names in quotes in the table header are the funnel's column
names.

How the kept count changed across runs (2014–2023):

| Run | Change | Headlines |
|---|---|---|
| First (2026-12-01) | ADR-011 to ADR-015 | 1,244,193 |
| Second (2026-12-05) | Bare names typed (ADR-017); 2013 Q4 context rows added | 1,271,504 |
| Third (2026-12-05) | Foreign, REIT and L.P. markers applied to all names (ADR-017 amendment) | 1,208,784 |
| Fourth (2026-12-05) | IBKR price fill, exchange-listed contracts only (ADR-018 amendment) | 1,224,863 |

| Year | Raw | After universe ("universe") | After check_link ("check_link") | After dedup ("dedup") | Kept % |
|---|---|---|---|---|---|
| 2013 (Q4, context only) | 68,314 | 38,826 | 15,733 | 15,726 | 23.0 |
| 2014 | 335,415 | 187,955 | 79,109 | 79,084 | 23.6 |
| 2015 | 523,560 | 275,657 | 121,204 | 120,371 | 23.0 |
| 2016 | 506,555 | 278,112 | 122,994 | 122,965 | 24.3 |
| 2017 | 456,731 | 288,005 | 121,218 | 121,153 | 26.5 |
| 2018 | 654,639 | 403,197 | 174,842 | 174,746 | 26.7 |
| 2019 | 640,422 | 412,640 | 194,005 | 192,970 | 30.1 |
| 2020 | 351,832 | 261,526 | 109,872 | 109,593 | 31.1 |
| 2021 | 181,623 | 136,547 | 69,433 | 69,431 | 38.2 |
| 2022 | 280,354 | 218,168 | 99,182 | 99,181 | 35.4 |
| 2023 | 954,117 | 348,988 | 135,373 | 135,369 | 14.2 |
| **Total 2014–2023** | **4,885,248** | **2,810,795** | **1,227,232** | **1,224,863** | **25.1** |

All counts below are for 2014–2023.

- **The output** has 1,224,863 headlines over 3,380 tickers. The 2013 Q4 rows add 15,726
  context-only headlines.
- **Sources:** nasdaq.com 595,958 rows; benzinga.com 307,401; seekingalpha.com 163,425;
  zacks.com 84,366; gurufocus.com 42,345; investors.com 18,076.
- **`resolve_universe` exclusions (rows):**

  | Reason | Rows |
  |---|---|
  | Fund or ETF | 773,218 |
  | No price (no FNSPID file, no accepted IBKR fill) | 354,334 |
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
  | name | 600,896 | 49.1% |
  | ticker | 323,253 | 26.4% |
  | bare_ticker | 219,487 | 17.9% |
  | first_word | 81,227 | 6.6% |

- **Tags:**
  - list-style headlines: 101,008 (8.2%);
  - price-move headlines: 97,904 (8.0%) — single_move 48,331, technical 27,043, list 12,630,
    new_high_low 9,900.
- **No price file.** In the first run, 1,422 common-stock tickers with news had no FNSPID price
  file (400,853 rows). They include:
  - firms no longer listed (YHOO, TWX, AET, WFM, BHI);
  - large firms still listed: BRK-B, VZ, SNAP, SPG, WMB. The IBKR fill (below) now prices all
    five.

  NVDA and META are not among them, although earlier versions of this list named both:
  - NVDA's file is `full_history/nvda.csv`: 259 files have lower-case names, and the pipeline
    matches symbols case-insensitively;
  - the news file has no rows tagged META from 2013-10 to 2023.

  Only 14.8% of these tickers appear in today's directory. In the third run the gap was 391,690
  rows. The IBKR fill (below) gives prices to 68 tickers without a file that keep headlines. In
  the fourth run 354,334 rows still have no price, and they are dropped (ADR-018 and its
  amendment).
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

  639 of the 3,312 headline tickers that have a FNSPID file have one ending on 2020-07-02 (SBUX,
  MMM, PM, MCK). GOOGL's file ends on 2020-04-01.
- **Delisted names.** Some delisted names have files (BBBY, FRC, TWTR, ATVI, CTXS), but SIVB does
  not.
- **Other securities.** The files include ETFs, warrants and preferreds (e.g. BROGW, BPYPO).

### IBKR price fill (2026-12-05, ADR-018 amendment)

Daily bars from the IBKR API fill prices that FNSPID lacks. Files: `data/ibkr/` (`candidates.csv`,
`manifest.csv`, `daily/<ticker>.csv`, `price_tickers.txt`).

- **Candidates** (`scripts/ibkr_fill_candidates.py`). 2,057 common-stock tickers whose news
  (2013-10-01 to 2023-12-31, kept by `resolve_universe` apart from prices) lacks FNSPID prices:
  - 1,376 have no FNSPID file;
  - 681 have a file that misses some of their news dates.
- **Fetch** (`scripts/ibkr_fetch_daily.py`). TRADES bars, regular hours, through 2023-12-31, from
  the contract that holds the symbol today:
  - 1,406 tickers cannot be resolved;
  - 84 resolve but return no bars;
  - 567 return bars.
- **Acceptance** (`scripts/ibkr_accept.py`). A ticker is used only if IBKR's long name matches our
  point-in-time name and the contract's primary exchange is a US stock exchange. Of the 567:
  - 106 fail the name check, because the symbol now belongs to another firm (ABX returns Abacus,
    not Barrick Gold);
  - 48 more are OTC (PINK) contracts;
  - 413 are accepted: Nasdaq 240, NYSE 159, NYSE American 12, NYSE Arca 2. 69 of them have no
    FNSPID file, and 344 fill gaps in a file.
- **Why OTC contracts are excluded.** For a firm that left its exchange, the contract that holds
  the symbol today is its OTC listing, and its bars run on into OTC trading after the delisting.
  Example: SBNY (Signature Bank), news of 2023-07-28. The next session's bar opens at $0.0003 and
  closes at $0.05, a return of +16,567%.

  A fill run that also accepted the 48 OTC contracts kept 1,226,675 headlines over 3,408 tickers
  in 2014–2023. The OTC contracts supplied 1,464 of its 23,733 IBKR returns.
- **Effect (2014–2023):**

  | | Third run (FNSPID only) | Fourth run (with the fill) |
  |---|---|---|
  | Headlines | 1,208,784 | 1,224,863 |
  | Tickers | 3,312 | 3,380 |
  | (ticker, date) pairs | 748,299 | 758,420 |
  | Pairs without a price | 21,241 | 9,036 |

  The fill supplies 22,269 returns. 12,622 of them fill gaps in FNSPID files; the other 9,647
  belong to the 68 kept tickers that have no FNSPID file.

### `return_join` output (2026-12-05, with the IBKR fill)

Command: `.venv/bin/python -m pipeline.return_join --headlines
data/processed/headlines_20131001_20231231.parquet --prices data/fnspid/prices/full_history.zip
--fill data/ibkr --out data/processed` (7 s). Output:
`data/processed/returns_20131001_20231231.parquet`, one row per (ticker, news date).

- FNSPID rows win. IBKR rows only add sessions that FNSPID lacks.
- `price_source` is `fnspid` or `ibkr` on `ok` rows and empty on the others.
- In the table, "from IBKR", low_price and extreme_move count only `ok` rows.

| Year | (ticker, date) pairs | ok | from IBKR | no_price | no_trade | low_price | extreme_move |
|---|---|---|---|---|---|---|---|
| 2013 (Q4) | 10,331 | 9,754 | 398 | 567 | 10 | 274 | 1 |
| 2014 | 51,606 | 48,866 | 1,826 | 2,619 | 121 | 1,604 | 3 |
| 2015 | 71,883 | 70,333 | 1,292 | 1,395 | 155 | 3,486 | 1 |
| 2016 | 73,850 | 73,053 | 1,143 | 635 | 162 | 4,538 | 12 |
| 2017 | 76,404 | 75,853 | 1,283 | 451 | 100 | 4,083 | 5 |
| 2018 | 97,685 | 97,242 | 1,824 | 356 | 87 | 5,967 | 11 |
| 2019 | 108,297 | 107,956 | 2,005 | 301 | 40 | 8,424 | 6 |
| 2020 | 69,184 | 68,516 | 2,232 | 647 | 21 | 5,402 | 27 |
| 2021 | 51,897 | 51,022 | 2,503 | 851 | 24 | 1,251 | 10 |
| 2022 | 70,591 | 69,750 | 3,596 | 827 | 14 | 2,545 | 9 |
| 2023 | 87,023 | 86,050 | 4,565 | 954 | 19 | 3,855 | 4 |
| **Total 2014–2023** | **758,420** | **748,641** | **22,269** | **9,036** | **743** | **41,155** | **88** |

- **Why `no_price` (2014–2023), on FNSPID and IBKR prices together:**
  - the prices start after the session, e.g. the file covers a later listing under the same
    symbol (DOW, BTU): 5,660;
  - the prices end before the session: 2,924;
  - a gap inside the prices: 449;
  - the news date is after the last session: 3.

  452 of the 3,380 kept tickers (13.4%) miss a price on at least one news date.
- **Before the fill (third run, FNSPID only):** 21,241 of 748,299 pairs had no price. The file
  ended before the session for 14,193 of them, started after it for 6,604, and had a gap for 441;
  3 news dates fell after the last session.
- **`bad_price`:** none.
- **Returns of `ok` rows:**

  | Quantile | 0.1% | 1% | 50% | 99% | 99.9% |
  |---|---|---|---|---|---|
  | Open-to-close return | −20.5% | −9.4% | 0.0% | +9.5% | +22.4% |

  88 rows move more than 50% within the session, 86 of them priced from FNSPID and 2 from IBKR.
  The largest are ADTX (+468%, 2023-08-30) and SAEX (+300%, 2016-08-03).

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

## 5. Scoring requests and the bundle (2026-12-05)

Code: `pipeline/scoring.py`, `pipeline/bundle.py`. Input: the fourth-run headline table
(`data/processed/headlines_20131001_20231231.parquet`). Its 1,224,863 rows dated 2014–2023 are
scored; the 15,726 rows of 2013 Q4 are context only.

### Rendering

- **The batched path matches the spike.** The batched path joins the chat prefix, the filled
  template and the chat suffix, and tokenizes in chunks. It gives exactly the token ids that the
  dry-run spike's `apply_chat_template` gives, one prompt at a time. All 5,000 headlines checked
  match (checked on the third-run table):
  - 4,000 random rows from 2014–2023;
  - 1,000 rows with non-ASCII characters, tabs, newlines or double spaces.
- **Prompt shape.** Every sequence starts with BOS (id 1) and ends with ` [/INST]` (ids 518,
  29914, 25580, 29962).
- **Titles are used verbatim.** Of the 1,240,589 titles:
  - 23,661 contain non-ASCII characters;
  - 5 contain a tab or a newline;
  - 8 contain a double space.

### Requests per vintage

Each row goes to vintage y−1 and to vintage 2024. A request is one distinct token sequence per
vintage. Lengths are in tokens.

| Vintage | News year | Rows | Requests | Tokens | Mean length | 99th percentile | Max | Units |
|---|---|---|---|---|---|---|---|---|
| 2013 | 2014 | 79,084 | 72,915 | 4,540,223 | 62.3 | 96 | 163 | 1 |
| 2014 | 2015 | 120,371 | 111,163 | 6,689,120 | 60.2 | 97 | 163 | 1 |
| 2015 | 2016 | 122,965 | 117,792 | 7,190,602 | 61.0 | 101 | 159 | 1 |
| 2016 | 2017 | 121,153 | 113,160 | 7,049,795 | 62.3 | 105 | 167 | 1 |
| 2017 | 2018 | 174,746 | 160,457 | 9,811,533 | 61.1 | 107 | 184 | 2 |
| 2018 | 2019 | 192,970 | 180,588 | 10,857,375 | 60.1 | 101 | 183 | 2 |
| 2019 | 2020 | 109,593 | 106,305 | 6,390,788 | 60.1 | 98 | 154 | 1 |
| 2020 | 2021 | 69,431 | 67,293 | 3,932,229 | 58.4 | 94 | 104 | 1 |
| 2021 | 2022 | 99,181 | 91,221 | 5,291,071 | 58.0 | 94 | 105 | 1 |
| 2022 | 2023 | 135,369 | 112,820 | 6,446,611 | 57.1 | 93 | 107 | 1 |
| **2013–2022** | 2014–2023 | **1,224,863** | **1,133,714** | **68,199,347** | 60.2 | | | **12** |
| 2024 | 2014–2023 | 1,224,863 | 1,094,092 | 66,130,362 | 60.4 | 99 | 184 | 9 |
| **Total** | | **2,449,726** | **2,227,806** | **134,329,709** | 60.3 | | | **21** |

- **Repeated prompts.** The 1,224,863 scored rows hold 1,094,092 distinct prompts (89.3%). A
  prompt repeats when the same company name and title appear at another URL, or under another
  ticker with the same company name.
- **Prompts that recur in later years.** These add 39,622 requests. Each year's vintage y−1
  scores them again, so the y−1 vintages hold 1,133,714 requests, against 1,094,092 for vintage
  2024.

### Bundle `53423332cdb8e09d`

- **Command:** `.venv/bin/python -m pipeline.bundle pack --headlines
  data/processed/headlines_20131001_20231231.parquet --model models/datedgpt-2013-instruct
  --golden data/golden/51b93600c28b3493 --unit-tokens 8000000 --out data/bundles`. It took 52 s,
  including `check_bundle`, with a peak memory footprint of 4.1 GB.
- **Size:** 21 units of up to 8M tokens each (`colab.md` §5). The units take 127.7 MB; the whole
  folder takes 128.1 MB.
- **`check_bundle`:** every check passed:
  - checks 1–7 of `colab.md` §2;
  - the golden folder;
  - 1,000 sampled rows, rendered and tokenized again.
- **The bundle id changes** whenever the headline table changes. Two earlier bundles are
  superseded: `22d829ac9c9d4c1c` (third-run table) and `518d611225116b8c` (the fill run that
  still accepted OTC contracts).
- **Superseded** by `e263bf28b39afbd4` below, which adds vintage y (ADR-002 amendment of
  2026-12-05).

### Golden reference `data/golden/51b93600c28b3493/`

The folder is named after the prompt spec's hash. Its prompts were drawn from the third-run
table; they test numerics only, so they need not be requests of the current bundle.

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

### Bundle `e263bf28b39afbd4`: three vintages per row (ADR-002 amendment of 2026-12-05)

- **Command:** the same `pack` command as for `53423332cdb8e09d`. It took 55 s, including
  `check_bundle`, with a peak memory footprint of 6.2 GB.
- **Routing.** Every row of 2014–2023 goes to vintages y−1, y and 2024: 3,674,589 rowmap entries
  for 1,224,863 rows, every row once per route in every year. Every route of `53423332cdb8e09d`
  is in it with the same `prompt_key`.
- **Requests.** A vintage v from 2014 to 2022 scores news of year v (as y) and of year v+1 (as
  y−1). A prompt that appears in both years is one request, which saves 24,277 requests against
  scoring the two routes apart.

| Vintage | Scores news of | Units | Requests | Tokens | Max length |
|---|---|---|---|---|---|
| 2013 | 2014 (y−1) | 1 | 72,915 | 4,540,223 | 163 |
| 2014 | 2014 (y), 2015 (y−1) | 2 | 183,450 | 11,196,179 | 163 |
| 2015 | 2015 (y), 2016 (y−1) | 2 | 226,650 | 13,761,833 | 163 |
| 2016 | 2016 (y), 2017 (y−1) | 2 | 228,771 | 14,128,594 | 167 |
| 2017 | 2017 (y), 2018 (y−1) | 3 | 271,172 | 16,736,134 | 184 |
| 2018 | 2018 (y), 2019 (y−1) | 3 | 336,240 | 20,421,794 | 184 |
| 2019 | 2019 (y), 2020 (y−1) | 3 | 283,969 | 17,091,632 | 183 |
| 2020 | 2020 (y), 2021 (y−1) | 2 | 171,888 | 10,238,253 | 154 |
| 2021 | 2021 (y), 2022 (y−1) | 2 | 156,985 | 9,144,820 | 105 |
| 2022 | 2022 (y), 2023 (y−1) | 2 | 198,291 | 11,423,359 | 107 |
| 2023 | 2023 (y) | 1 | 112,820 | 6,446,611 | 107 |
| 2024 | 2014–2023 | 9 | 1,094,092 | 66,130,362 | 184 |
| **Total** | | **32** | **3,337,243** | **201,259,794** | |

- **Size:** 183 MB, of which the units take 182 MB. The rowmap,
  `data/bundles/e263bf28b39afbd4.rowmap.parquet`, takes 66 MB and is never uploaded.
- **Golden:** unchanged, `data/golden/51b93600c28b3493/`, since the prompt spec did not change.
- **`check_bundle`:** every check passed.

## 6. Context candidates (2026-12-05)

Code: `pipeline/context_pool.py` (ADR-005 and ADR-016 amendments). Input: the fourth-run headline
table. Settings: a 92-day pool across all firms, k1 1.2, b 0.75, 20 candidates kept per item.

### The run

- **Output:** `data/processed/context_candidates_20131001_20231231.parquet`, 24,495,165 rows,
  175 MB. It took 360 s on the M5, with a peak memory footprint of 5.5 GB. The corpus holds
  1,021,867 distinct normalized texts and 85,771 terms.
- **Coverage:** 1,224,632 of the 1,224,863 items have 20 candidates, and 230 have 1–19. One has
  none: ZEN on 2014-06-09, whose headline is just "Zendesk".
- **Scores by rank** (median, 10th–90th percentile): rank 1 27.5 (17.7–41.6); rank 5 21.8
  (13.7–33.7); rank 20 17.8 (10.4–28.9).
- **Age:** the median candidate is 43–49 days old at every rank, so the ranking does not favour
  recent items.
- **Near copies** (token-set Jaccard ≥ 0.8 with the item): 4.6% at rank 1, about 1% at ranks 2–20.

### What the top 5 are (50,000 random items, 249,998 candidates)

| Kind | Share | Rank 1 | Rank 5 |
|---|---|---|---|
| Same firm | 29.4% | 42.1% | 22.6% |
| Same template, other firm | 19.8% | 18.0% | 19.9% |
| List headline, other firm | 6.6% | 5.7% | 7.3% |
| Other | 44.2% | 34.1% | 50.2% |

- **Same firm:** a copy of the candidate is tagged to the item's ticker, or the candidate names
  the item's ticker or full company name (the `check_link` matchers, first-word rule off). The tag
  alone gives 28.6%.
- **Same template:** the two headlines are identical once each firm's name and ticker words are
  removed and digits masked. Example: "ABM Industries Enters Oversold Territory" → "Hasbro Enters
  Oversold Territory".
- **List headline:** either side lists three or more tickers ("Consumer Sector Update for …",
  "Daily Dividend Report: …").
- **Other:** mostly the same kind of event at another firm. Examples: "Plug Power Acquires
  EnergyOr; Terms Not Disclosed" → "TriMas Acquires Taplast, Terms Not Disclosed"; "Enbridge
  Appoints Patrick Murray … As EVP And CFO" → "TreeHouse Foods Appoints Patrick O'Donnell As CFO".
  It also holds the cross-firm matches on topic, such as Novavax's Ebola vaccine trial for
  Merck's Ebola vaccine headline.
- **Per item:** 21,155 items (42.3%) have no same-firm candidate in their top 5, and 5,181
  (10.4%) have five.
- **Scores do not separate the kinds.** Template matches score 22–35 in the examples above. The
  related Ebola candidate scores 29.4.

### The contexts table (ADR-005 amendments: `ctx_top5` and `ctx_placebo`)

- **Output:** `data/processed/contexts_20131001_20231231.parquet`, 12,248,532 rows, built in 24 s by
  `python -m pipeline.context_pool contexts`.
- **Per item:** 1,224,844 items get five headlines in each arm and 18 get one to four. The placebo
  count equals the top-5 count for every item. ZEN's "Zendesk" gets none, so its context prompts
  have no block.
- **Audit of 3,000 random items** (15,000 placebo rows):
  - placebo headlines are 1–92 days old (median 46), against 1–92 days (median 45) in the top 5;
  - none shares the item's ticker, none has the item's text, none is among its 20 candidates, and
    no item has the same text twice;
  - 27.4% of the top-5 rows share the item's ticker, against 0% of the placebo rows.

### The firm's own news in the window

These counts are of distinct (text, date) pairs tagged to the item's ticker in the 92 days before
it:
- none: 1.1% of items;
- at least 5: 89.6%;
- at least 10: 75.6%;
- median: 21.

## 7. Context precondition (2026-12-05)

Code: `scripts/context_precondition.py` (the ADR-005 precondition). No return was looked at.

### Setup

- **Sample:** 300 random 2014 headlines that have five candidates each.
- **Model:** vintage 2013, fp32 on MPS, one prompt per forward pass. The 2,400 prompts took 1,125 s.
- **Layouts:**
  - A puts the context block ("Earlier news:" and one "- " line per item) in front of the
    unchanged baseline prompt.
  - B puts the context block first, then "Headline: …", then the question.
- **Conditions:**
  - none: no context block;
  - top5: the item's five context items, oldest first;
  - top5_reversed: the same five, newest first;
  - unrelated5: five headlines from the same 92-day pool, from other tickers, none of them among
    the item's 20 candidates.
- **Prompt length** (median tokens): 61 without context, 195 with top5, 205 with unrelated5.

### Results

Each row is compared with the same layout's none. Abbreviations used in the table:
- TV: the total variation distance between the three-label distributions.
- Flips: the share of headlines whose most likely label changes.
- Spearman and |Δs|: both use s = q_good − q_bad, the labels renormalized to sum to 1. Spearman
  is the rank correlation of s with none; |Δs| is the mean absolute change in s.

| Layout | Condition | Label mass, median (p10) | TV median (p90) | Flips | Spearman | Mean \|Δs\| |
|---|---|---|---|---|---|---|
| A | top5 | 0.999 (0.992) | 0.108 (0.381) | 20.0% | 0.910 | 0.164 |
| A | top5_reversed | 0.999 (0.989) | 0.102 (0.375) | 21.0% | 0.918 | 0.158 |
| A | unrelated5 | 0.998 (0.993) | 0.072 (0.310) | 14.7% | 0.949 | 0.128 |
| B | top5 | 0.999 (0.996) | 0.099 (0.311) | 17.7% | 0.909 | 0.142 |
| B | top5_reversed | 0.999 (0.996) | 0.096 (0.314) | 17.0% | 0.910 | 0.139 |
| B | unrelated5 | 0.999 (0.996) | 0.073 (0.239) | 13.0% | 0.944 | 0.108 |
| B none vs A none | none | 0.999 (0.998) | 0.106 (0.355) | 16.7% | 0.927 | — |

- **Order.** top5 against top5_reversed: TV median 0.028 (A) and 0.032 (B); flips 8.7% and 6.7%.
- **Relevant against unrelated.** TV median between top5 and unrelated5: 0.069 (A), 0.096 (B).
- **Label shares**, good / neutral / bad:

  | Layout | none | top5 | unrelated5 |
  |---|---|---|---|
  | A | 42.7 / 43.0 / 14.3 | 38.3 / 51.7 / 10.0 | 42.3 / 48.0 / 9.7 |
  | B | 39.0 / 52.0 / 9.0 | 31.3 / 61.3 / 7.3 | 39.0 / 53.0 / 8.0 |
- **Examples.**
  - Strong headlines do not move. "Xcel Energy Hits 52-Week High on Rising Sales - Analyst Blog"
    keeps q_good ≥ 0.976 in all eight prompts.
  - Weak ones move both ways. "Lithia Motors, Inc. Sees Q3 EPS $1.36-1.38; Sees Sales
    $1.20B-1.30B vs $1.25B Est" has q_good 0.623 with A none, 0.358 with A top5 (other firms'
    guidance headlines) and 0.883 with A unrelated5.

## 8. Context-arm bundle `c1da43eabac2b74c` (2026-12-05)

Built by `python -m pipeline.bundle pack --contexts data/processed/contexts_20131001_20231231.parquet`,
from the fourth-run headline table, with 8M-token units.
- **Spec:** `datedgpt-paper-context-b` (layout B). Its candidates and top k are those of the main
  bundle.
- **Vintages:** 2013–2022 only, since the context arm uses the lookahead-free vintage.
- **Size:** 71 units holding 3,505,726 requests and 530,407,136 tokens, 585 MB on disk. The
  longest sequence has 682 tokens.
- **RowMap:** 3,674,589 rows, 1,224,863 per arm.
- **Build time:** packing and checking took 378 s, with a peak memory footprint of 14.3 GB.

| Arm | Requests | Tokens | Mean length | Longest |
|---|---|---|---|---|
| `ctx_none` | 1,133,714 | 70,466,775 | 62.2 | 186 |
| `ctx_top5` | 1,181,277 | 228,037,502 | 193.0 | 682 |
| `ctx_placebo` | 1,190,737 | 231,902,939 | 194.8 | 429 |

- **One request is shared by all three arms:** ZEN's "Zendesk" row, which has no context.
- **Why `ctx_top5` has fewer requests than `ctx_placebo`.** A headline repeated on later days often
  keeps the same top 5, so its prompts merge. Placebo draws are seeded per date, so they do not.
- **Projected cost** by `colab.md`'s G4 rates (68M tokens ≈ 1.6 CU and 12 min in bf16, 6.7 CU and
  45 min in fp32): about 12.5 CU and 1.6 h in bf16, or 52 CU and 5.9 h in fp32. Fixed costs come
  on top.

### Golden reference `data/golden/ce4046b8ed6b8c2c/`

- **Prompts:** 2,000 vintage-2013 requests of the context bundle, spread evenly over the length
  ranking. They are 38–589 tokens long, median 180.
- **Numerics:** fp32 on MPS, one prompt per forward pass. The run took 1,383 s including building
  the requests.
- **Label mass:** minimum 0.7628; 1st percentile 0.9860; 10th percentile 0.9967; median 0.9990.
- **Top next token:** always one of the three labels (neutral 55.0%, good 35.2%, bad 9.8%).

## 9. Headlines per firm and return session (2026-12-06)

Input: the fourth-run headline table, rows dated 2014–2023, joined on (ticker, date) to
`data/processed/returns_20131001_20231231.parquet`. The session is the first trading session after
the news date (ADR-019). Used by ADR-021.

- **Coverage.** 1,224,856 headlines fall in 744,661 (ticker, session) pairs, and 98.7% of the pairs
  have a usable return (`price_status` ok). Seven headlines, dated 2023-12-28 to 2023-12-31, have
  no next session in the price data.

| Headlines per firm-session | Share of firm-sessions | Share of headlines |
|---|---|---|
| 1 | 68.8% | 41.9% |
| 2 | 18.1% | 22.0% |
| 3–5 | 10.4% | 22.5% |
| 6–10 | 2.2% | 9.7% |
| more than 10 | 0.5% | 4.0% |

- **Largest.** NVDA's session of 2023-05-26, after its earnings report, holds 64 headlines with 60
  distinct titles. Next come WBA 2019-04-03 (58), NVDA 2023-08-25 (58), LL 2015-03-13 (46) and
  MSFT 2023-04-27 (45).
- **Repeats.** 2.8% of headlines repeat a title already in their firm-session (compared as
  lower-case words). 14.0% of firm-sessions with two or more headlines contain such a repeat.
- **Price-move headlines.** 11.6% of firm-sessions contain one, and 6.8% contain nothing else.
- **Shared sessions.** 3.5% of (ticker, date) pairs share their session with another date of the
  same ticker, since news from Friday to Sunday, or before a holiday, meets the same next session.
  1.7% of firm-sessions are fed by two or more news dates.

### Firm-sessions per trading session

Firm-sessions with a usable return, per session:

| Year | Sessions | Mean | 5th percentile | Minimum |
|---|---|---|---|---|
| 2014 | 251 | 193 | 136 | 100 |
| 2015 | 252 | 275 | 195 | 146 |
| 2016 | 252 | 285 | 207 | 155 |
| 2017 | 251 | 298 | 214 | 156 |
| 2018 | 251 | 381 | 270 | 203 |
| 2019 | 252 | 421 | 295 | 173 |
| 2020 | 253 | 266 | 71 | 58 |
| 2021 | 252 | 198 | 122 | 101 |
| 2022 | 251 | 272 | 188 | 148 |
| 2023 | 249 | 334 | 223 | 1 |

- **Thin sessions.** Seven sessions, 2023-12-19 to 2023-12-28, hold one firm-session each; every
  other session holds at least 58.
- **Returns of the 734,998 usable firm-sessions** (open to close): standard deviation 3.38%;
  quantiles 0.1% −20.5%, 1% −9.4%, 5% −4.5%, median 0.0%, 95% +4.25%, 99% +9.5%, 99.9% +22.3%.
  1.73% move more than 10%, 0.012% are tagged `extreme_move` and 5.55% `low_price`. Against SPY's
  same-session return they average −5.1 bp.
- **Resolution of a per-session decile layout,** measured with random deciles (20 draws, seed 0)
  over the 2,507 sessions that hold at least 50 firm-sessions: a decile's average excess return
  over SPY has a standard error of 1.65 bp, and the top-minus-bottom spread 1.82 bp. The 20 random
  spreads ranged from −3.2 to +3.1 bp.

### Firm-sessions per session in each comparison set

A firm-session belongs to a set when at least one of its headlines does (ADR-021); the tail set
removes firm-sessions by their return tags. Headlines: price-move kind none 92.0%, single_move
3.94%, technical 2.22%, list 1.03%, new_high_low 0.81%; list headlines 8.29%.

| Set | Firm-sessions | Mean per session | 5th percentile | Sessions with ≥ 50 | Sessions with ≥ 10 |
|---|---|---|---|---|---|
| All | 734,998 | 292 | 132 | 100% | 100% |
| Without price-move headlines | 685,275 | 273 | 117 | 100% | 100% |
| Without list headlines | 691,483 | 275 | 110 | 100% | 100% |
| Without `low_price` or `extreme_move` | 694,164 | 276 | 127 | 100% | 100% |
| Price-move headlines only | 85,516 | 34 | 13 | 17% | 99% |
| List headlines only | 83,840 | 33 | 12 | 11% | 96% |
| Price-move kind single_move | 42,200 | 17 | 4 | 3% | 71% |
| Price-move kind technical | 26,179 | 10 | 1 | 1% | 41% |
| Price-move kind list | 11,480 | 5 | 1 | 0% | 3% |
| Price-move kind new_high_low | 8,984 | 4 | 0 | 0% | 10% |

## 10. Exposure test: title log-likelihoods (2026-12-06)

Code: `pipeline/exposure.py` (ADR-002 amendment of 2026-12-06). Output: `data/exposure/` (`titles.parquet`,
`nll/<vintage>.parquet`, `cells.csv`, `dind.csv`).

### The run

- **Weights.** Vintages 2014–2024 were downloaded on 2026-12-06 at the `VINTAGE_PINS` revisions, about
  31 s each. Every `model.safetensors` matched its pinned SHA256.
- **Titles.** 2,000 per year, 2013 (October to December) to 2023, each in the year it first appears,
  seed 0. They run to a median of 22 tokens (5th percentile 11, 95th 45), and none has fewer than 2.
- **Scoring.** fp32 on MPS, in batches of 64 sorted by length. For every vintage, batched and single
  passes agreed within 1e-4 on 200 titles. The 84,000 title scores took 5,416 s (90 min), 169–858 s
  per vintage.

### Mean title NLL per cell (nats per token)

| Vintage | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2013 | 4.787 | 4.836 | | | | | | | | | |
| 2014 | 4.740 | 4.784 | 5.003 | | | | | | | | |
| 2015 | | 4.790 | 5.024 | 4.979 | | | | | | | |
| 2016 | | | 5.177 | 5.109 | 5.042 | | | | | | |
| 2017 | | | | 4.877 | 4.780 | 4.823 | | | | | |
| 2018 | | | | | 5.050 | 5.072 | 5.176 | | | | |
| 2019 | | | | | | 4.663 | 4.722 | 4.680 | | | |
| 2020 | | | | | | | 4.845 | 4.729 | 4.684 | | |
| 2021 | | | | | | | | 4.656 | 4.524 | 4.653 | |
| 2022 | | | | | | | | | 4.486 | 4.628 | 4.827 |
| 2023 | | | | | | | | | | 4.640 | 4.807 |
| 2024 | 4.855 | 4.870 | 4.986 | 4.902 | 4.819 | 4.828 | 4.878 | 4.765 | 4.624 | 4.720 | 4.901 |

On the same titles, adjacent vintages differ by up to 0.45 nats: on 2018 titles, vintage 2018 gives
5.072 and vintage 2019 4.663. The level does not fall steadily with the vintage year; each vintage is
trained from scratch (§1).

### The two brackets and Δ, whole title

A is the drop in mean NLL on year y's titles when vintage y−1 is replaced, and B the same drop on
year y−1's titles; Δ = A − B, computed before rounding, with 95% intervals from 2,000 bootstrap
draws over titles.

| y | A, y−1 → y | B, y−1 → y | Δ_y | A, y−1 → 2024 | B, y−1 → 2024 | Δ^2024_y |
|---|---|---|---|---|---|---|
| 2014 | 0.052 | 0.046 | 0.005 [−0.021, 0.032] | −0.034 | −0.069 | 0.034 [0.005, 0.066] |
| 2015 | −0.021 | −0.006 | −0.015 [−0.043, 0.012] | 0.017 | −0.086 | 0.102 [0.072, 0.131] |
| 2016 | −0.131 | −0.153 | 0.022 [−0.006, 0.048] | 0.077 | 0.038 | 0.039 [0.010, 0.070] |
| 2017 | 0.262 | 0.232 | 0.029 [0.003, 0.055] | 0.223 | 0.208 | 0.015 [−0.016, 0.044] |
| 2018 | −0.249 | −0.270 | 0.020 [−0.006, 0.046] | −0.005 | −0.039 | 0.034 [0.007, 0.062] |
| 2019 | 0.453 | 0.410 | 0.044 [0.015, 0.072] | 0.298 | 0.245 | 0.053 [0.024, 0.081] |
| 2020 | −0.049 | −0.123 | 0.074 [0.046, 0.102] | −0.085 | −0.156 | 0.071 [0.042, 0.102] |
| 2021 | 0.160 | 0.073 | 0.087 [0.061, 0.114] | 0.060 | −0.035 | 0.095 [0.066, 0.124] |
| 2022 | 0.025 | 0.038 | −0.013 [−0.040, 0.013] | −0.067 | −0.100 | 0.033 [0.006, 0.062] |
| 2023 | 0.020 | −0.012 | 0.031 [0.004, 0.058] | −0.075 | −0.093 | 0.018 [−0.011, 0.045] |
| **Mean** | | | **0.029 [0.018, 0.039]** | | | **0.049 [0.043, 0.056]** |

- **Second half given the first half.** Δ_y averages 0.035 [0.021, 0.049] and Δ^2024_y 0.066
  [0.057, 0.075]. By year, Δ_y runs −0.013, −0.038, −0.006, 0.061, 0.078, 0.069, 0.136, 0.104, −0.034,
  −0.006 (2014–2023), and Δ^2024_y 0.026, 0.124, 0.046, 0.037, 0.096, 0.091, 0.133, 0.069, 0.049, −0.015.
- **Large drops.** The share of titles whose NLL drops by more than 1 nat from vintage y−1 to y differs
  between year y's and year y−1's titles by at most 2.4 points (2019: 11.0% against 8.6%; 2021: 3.1%
  against 1.7%). The 99th-percentile drop is 0.7–1.8 nats in both groups.
- **Pandemic words.** 4.2% of the 2020 titles contain covid, coronavirus, pandemic, vaccin…, lockdown or
  stimulus. With such titles removed from both years, Δ_2020 falls from 0.074 to 0.037. In 2021 they are
  0.9% of titles, and removing them leaves Δ_2021 at 0.084, against 0.087.

## 11. Main run `e263bf28b39afbd4`: label distributions (2026-12-06)

Run `e263bf28b39afbd4/main-fp16-20261206T122459Z`, collected on the Mac into
`data/signals/e263bf28b39afbd4-main-fp16-20261206T122459Z.parquet`. No return value was read for this
section. Only the (ticker, date) → session map of `returns_20131001_20231231.parquet` was used (ADR-021, order
of work).

### The run

- **Outcome.** The run ended `complete` on a G4 in fp16, with batches of 8,192 tokens. It covered
  32 of 32 units, 3,337,243 prompts and 201,259,794 tokens in 0.616 h, about 7.6 CU. No prompt was
  dropped (ADR-010).
- **Golden.** Recomputed on the Mac against the fp32 reference, the largest label-probability
  difference is 0.0061, the 99th percentile 0.0041, and top-1 agreement 0.9995, against a limit of 0.1.
  These match the dry step.
- **`collect_scores`.** It accepted every unit and returned all 3,674,589 routes, which are
  1,224,863 rows × 3. Tolerated: the first read through Drive for desktop failed with a parquet
  "Couldn't deserialize thrift" error while files were still being fetched, and the rerun passed
  every check.

### Labels

- **The three labels take almost all the mass.** In every (route, news year) cell:
  - `label_mass` is at least 0.990 for 90% of rows, with a median of 0.998–1.000.
  - Good and Bad, capitalized, hold a median of 0.000 and a 90th percentile of at most 0.001.
  - In every vintage, the top-1 token is a lower-case label for all but under 0.05% of prompts,
    and the median top-1 probability is 0.87–0.95.

Answer shares (the label with the largest probability), good / neutral / bad, in %:

| News year | Route y−1 | Route y | Route 2024 |
|---|---|---|---|
| 2014 | 43.8 / 39.7 / 16.5 | 54.5 / 31.5 / 14.0 | 52.1 / 35.2 / 12.7 |
| 2015 | 52.7 / 33.1 / 14.2 | 49.5 / 33.4 / 17.1 | 50.4 / 35.9 / 13.7 |
| 2016 | 50.9 / 31.5 / 17.5 | 51.7 / 26.1 / 22.2 | 51.8 / 34.5 / 13.7 |
| 2017 | 51.1 / 29.7 / 19.2 | 55.4 / 32.5 / 12.1 | 51.5 / 37.2 / 11.3 |
| 2018 | 57.4 / 30.7 / 11.9 | 51.3 / 32.8 / 16.0 | 54.9 / 34.1 / 11.0 |
| 2019 | 52.2 / 29.6 / 18.3 | 53.8 / 30.4 / 15.8 | 55.7 / 30.7 / 13.6 |
| 2020 | 46.9 / 37.5 / 15.6 | 46.4 / 36.6 / 17.0 | 49.1 / 37.2 / 13.7 |
| 2021 | 37.8 / 48.7 / 13.5 | 41.2 / 48.5 / 10.3 | 40.9 / 49.8 / 9.4 |
| 2022 | 45.6 / 39.3 / 15.1 | 42.8 / 41.7 / 15.4 | 44.9 / 40.7 / 14.4 |
| 2023 | 43.0 / 45.3 / 11.7 | 46.4 / 41.2 / 12.4 | 42.0 / 47.8 / 10.1 |
| All | 49.4 / 35.3 / 15.4 | 49.9 / 34.6 / 15.5 | 50.2 / 37.4 / 12.4 |

- **Both the vintage and the news year move the mix.**
  - Vintage v scores year v's news as route y and year v+1's as route y−1. Its two cells are often
    alike: vintage 2016 answers bad for 22.2% and 19.2%, and vintage 2017 for 12.1% and 11.9%.
  - 2021's news gets the most neutral answers under all three routes, 48.5–49.8%.
- **s = q_good − q_bad**, with the three labels renormalized to sum to 1.
  - Its mean is 0.33 under routes y−1 and y and 0.37 under 2024, and its standard deviation
    0.63–0.64.
  - Its 10th percentile is −0.79 to −0.90, its median 0.41–0.48, and its 90th percentile
    0.995–0.999.
  - The three s values of one row correlate 0.83–0.85 across routes (Spearman 0.83–0.86).
- **lo = lp_good − lp_bad**, the log-odds of good against bad, is unbounded. Its 1st and 99th
  percentiles are −11.0 to −9.4 and 12.3 to 13.3.

### What the formula changes: s against lo

Setup:
- Each route's firm-session means (ADR-021) are ranked into deciles within each session (ADR-006).
- The count is all 744,654 firm-sessions in the 2,507 sessions that hold at least 50, whether or not
  their return is usable.
- "All-neutral" firm-sessions are those where neutral is the largest label in every headline:
  32–35% of firm-sessions.

| | Route y−1 | Route y | Route 2024 |
|---|---|---|---|
| Spearman of s and lo within a session, mean over sessions | 0.90 | 0.90 | 0.90 |
| Firm-sessions in another decile | 57.7% | 57.7% | 59.3% |
| … two or more deciles away | 23.0% | 23.2% | 24.4% |
| Decile 10 under s, not in decile 10 under lo | 32.2% | 31.9% | 31.1% |
| Decile 1 under s, not in decile 1 under lo | 11.6% | 11.7% | 14.1% |
| All-neutral firm-sessions in decile 1 or 10, s | 1.1% | 1.2% | 3.0% |
| All-neutral firm-sessions in decile 1 or 10, lo | 2.6% | 2.6% | 5.9% |

- **Who moves (route y−1).** The table gives medians over firm-sessions.

  | Firm-sessions | q_good | q_neutral | q_neutral, 90th percentile | q_bad |
  |---|---|---|---|---|
  | Decile 10 under both | 0.998 | 0.002 | 0.013 | 0.0000 |
  | Decile 10 under s only | 0.993 | 0.006 | 0.022 | 0.0004 |
  | Decile 10 under lo only | 0.938 | 0.062 | 0.279 | 0.0001 |
  | Decile 1 under both | 0.002 | 0.022 | 0.331 | 0.972 |
  | Decile 1 under s only | 0.036 | 0.143 | 0.527 | 0.777 |
  | Decile 1 under lo only | 0.007 | 0.401 | 0.902 | 0.512 |

  The two formulas fill the top decile differently:
  - Under lo, a firm-session reaches decile 10 when bad is nearly ruled out, even if the model leans
    partly to neutral. An example is "Consolidated Edison Breaks Above 200-Day Moving Average - Bullish
    for ED": good 0.725, neutral 0.275, bad 0.0002, decile 10 under lo and 9 under s.
  - Under s, the top decile is where the model puts the least mass off good.
- **Mixed firm-sessions.** 44,629 firm-sessions hold both a headline answered good and one answered
  bad. In 12.7% of them, the mean over the headlines has opposite signs under s and lo.
- **fp16 does not separate the two.** On the 2,000 golden prompts, fp16 against the Mac fp32
  reference keeps:
  - every prompt of the top and bottom 10% in place, under both formulas;
  - 99.6% (s) and 99.4% (lo) of prompts in the same decile;
  - a Spearman correlation of 0.99999 or more.

## 12. Context-arm run `c1da43eabac2b74c`: label distributions (2026-12-06)

Run `c1da43eabac2b74c/main-fp16-20261206T122459Z`, in the same G4 session as §11. It was collected
on the Mac into `data/signals/c1da43eabac2b74c-main-fp16-20261206T122459Z.parquet`. As in §11, no
return value was read.

### The run

- **Main step.** The step ran from 13:07 to 14:41 UTC by `log.txt`, in fp16 with batches of 8,192
  tokens. It scored 71 of 71 units, 3,505,726 prompts and 530,407,136 tokens, and dropped no prompt.
- **Golden.** The bundle's own golden holds 2,000 vintage-2013 context prompts. Recomputed on the
  Mac against its fp32 reference, the largest label-probability difference is 0.0060, the 99th
  percentile 0.0037, and top-1 agreement 0.9965, against a limit of 0.1. The layout check in
  `log.txt` gives 0.0077 and 0.9980.
- **`collect_scores`.** It accepted every unit. That is 3,674,589 routes: 1,224,863 rows × 3 arms,
  all at vintage y−1.
- **Tolerated.**
  - At 14:45 the step that released the runtime rewrote `outcome.json`. It found all 71 units done,
    so the file reports 0.032 h, 0.4 CU and no preflight. The main step's figures are in `log.txt`.
  - As in §11, the first read through Drive for desktop failed, and the rerun passed every check.

### Labels per arm

The main bundle's replication prompt (§11, route y−1) is shown as `base`. The three context arms
use layout B, which puts the headline before the question (ADR-005).

| Arm | Good / neutral / bad, % | s mean | s sd | s 10th / 50th / 90th percentile |
|---|---|---|---|---|
| `base` | 49.4 / 35.3 / 15.4 | 0.33 | 0.64 | −0.89 / 0.41 / 0.995 |
| `ctx_none` | 24.4 / 67.2 / 8.3 | 0.20 | 0.44 | −0.27 / 0.12 / 0.87 |
| `ctx_top5` | 21.3 / 72.0 / 6.7 | 0.19 | 0.39 | −0.17 / 0.13 / 0.77 |
| `ctx_placebo` | 29.1 / 62.5 / 8.5 | 0.24 | 0.44 | −0.28 / 0.20 / 0.86 |

- **Label mass.** The three labels still take almost all the probability.
  - The 10th percentile of `label_mass` is at least 0.995 in every arm, and the median is
    0.999–1.000.
  - Good and Bad, capitalized, have a 90th percentile of at most 0.001.

Answer shares by news year, good / neutral / bad, in %:

| News year | `base` | `ctx_none` | `ctx_top5` | `ctx_placebo` |
|---|---|---|---|---|
| 2014 | 43.8 / 39.7 / 16.5 | 36.2 / 52.6 / 11.1 | 29.8 / 61.8 / 8.4 | 37.6 / 51.9 / 10.5 |
| 2015 | 52.7 / 33.1 / 14.2 | 25.1 / 67.7 / 7.2 | 24.9 / 70.2 / 4.8 | 32.1 / 59.8 / 8.0 |
| 2016 | 50.9 / 31.5 / 17.5 | 19.7 / 72.5 / 7.8 | 19.7 / 71.6 / 8.7 | 25.9 / 62.7 / 11.4 |
| 2017 | 51.1 / 29.7 / 19.2 | 26.6 / 65.1 / 8.3 | 28.4 / 62.4 / 9.2 | 44.1 / 44.0 / 11.9 |
| 2018 | 57.4 / 30.7 / 11.9 | 31.5 / 61.5 / 7.0 | 23.5 / 71.4 / 5.1 | 32.9 / 61.5 / 5.6 |
| 2019 | 52.2 / 29.6 / 18.3 | 22.9 / 65.5 / 11.6 | 21.2 / 70.2 / 8.6 | 27.3 / 62.6 / 10.1 |
| 2020 | 46.9 / 37.5 / 15.6 | 20.9 / 69.8 / 9.3 | 14.9 / 78.5 / 6.6 | 17.9 / 74.2 / 8.0 |
| 2021 | 37.8 / 48.7 / 13.5 | 23.4 / 70.8 / 5.7 | 21.5 / 73.8 / 4.6 | 30.3 / 64.0 / 5.7 |
| 2022 | 45.6 / 39.3 / 15.1 | 12.9 / 80.5 / 6.5 | 10.7 / 83.6 / 5.7 | 15.1 / 78.5 / 6.4 |
| 2023 | 43.0 / 45.3 / 11.7 | 24.0 / 68.9 / 7.1 | 18.5 / 76.8 / 4.7 | 26.9 / 66.4 / 6.8 |

### One row across arms

| Pair | Mean Δs | Mean \|Δs\| | \|Δs\| above 0.5 |
|---|---|---|---|
| `ctx_top5` − `ctx_none` | −0.001 | 0.139 | 4.2% |
| `ctx_placebo` − `ctx_none` | +0.046 | 0.134 | 3.4% |
| `ctx_top5` − `ctx_placebo` | −0.047 | 0.150 | 4.6% |
| `ctx_none` − `base` (layout B against the replication prompt) | −0.131 | 0.282 | 22.2% |

- **The layout moves scores more than the context does.** The s of one row correlates 0.87–0.90
  between context arms, and 0.76–0.83 between a context arm and `base`.

### s against lo per arm

Setup as in §11: firm-session means are ranked into deciles within each session, over 744,654
firm-sessions per arm.

| | `base` | `ctx_none` | `ctx_top5` | `ctx_placebo` |
|---|---|---|---|---|
| All-neutral firm-sessions | 32.4% | 62.8% | 67.3% | 57.7% |
| Firm-sessions in another decile | 57.7% | 59.9% | 59.7% | 57.2% |
| Decile 10 under s, not in decile 10 under lo | 32.2% | 30.3% | 30.7% | 29.1% |
| Decile 1 under s, not in decile 1 under lo | 11.6% | 15.4% | 14.2% | 13.3% |
| All-neutral firm-sessions in decile 1 or 10, s | 1.1% | 4.4% | 6.0% | 5.0% |
| All-neutral firm-sessions in decile 1 or 10, lo | 2.6% | 8.0% | 9.4% | 7.8% |

## 13. Loughran–McDonald dictionary (2026-12-06)

### The file

Source: https://sraf.nd.edu/loughranmcdonald-master-dictionary/ (read 2026-12-06).
- **Version.** The page says "Updated: March, 2026" and links `Loughran-McDonald_MasterDictionary_1993-2025.csv`, hosted on Google Drive.
- **Download.** Downloaded on 2026-12-06 to `data/lm/`: 9,093,460 bytes, SHA256
  `e2d1328682bab7d2187684fb9f5420bb730401c9eefc00daf835edd203f4859d`.
- **Terms.** "free for use in academic research". Redistribution is not addressed.
- **Encoding.**
  - Sentiment words are "flagged with a number indicating the year in which they were added".
  - "A year preceded by a negative sign" marks the year the word was removed.
  - The documentation PDF on Google Drive did not load without a sign-in, so it was not read.
- **Contents.** 86,553 words, all upper-case letters A–Z.

| List | 2009 | 2011 | 2012 | 2014 | Removed in 2020 | End-2013 list |
|---|---|---|---|---|---|---|
| Positive | 345 | 1 | 1 | 0 | 7 | 354 |
| Negative | 2,305 | 13 | 1 | 26 | 10 | 2,329 |

- **Added in 2014:** cyber- and mis- words such as CYBERATTACK, CYBERCRIME, MISPRICING and REDEFAULT.
- **Removed in 2020:**
  - positive: BENEFICIAL, BENEFIT, EFFECTIVE, GREAT, GREATER, HONORABLE, REWARDS;
  - negative: BREAKING, BRIDGE, BROKEN, CLOSED, CLOSING, CRITICAL, FORCE, FUGITIVE, LATE, SECRECY.
- **Overlap.** The end-2013 positive and negative lists share no word.

### Coverage of the 2014–2023 headlines

A headline's words are its runs of letters A–Z after upper-casing. P and N count the words on the
end-2013 positive and negative lists.

- **Headlines.** There are 1,224,863, with a median of 10 words.
  - 11.5% hold a positive word and 12.6% a negative word: 23.0% hold either, and 1.1% both.
  - P > N for 10.5%, P < N for 11.6%, and P = N for 77.9%.

| News year | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|---|---|---|---|---|---|
| P > N, % | 10.2 | 9.4 | 8.3 | 9.8 | 11.0 | 11.8 | 10.3 | 7.4 | 12.5 | 12.2 |
| P < N, % | 12.5 | 14.5 | 14.5 | 11.1 | 11.5 | 13.5 | 11.7 | 6.9 | 9.7 | 7.4 |

- **Most frequent matches**, as shares of the 151,163 positive and 177,392 negative matches:
  - positive: GAINS 9.5%, BETTER 9.1%, OUTPERFORM 8.4%, STRONG 7.6%, STRENGTH 7.5%, GREAT 5.4%,
    POSITIVE 3.4%, GOOD 3.1%, DESPITE 2.7%, BEST 2.7%;
  - negative: MISSES 13.0%, DOWNGRADES 9.1%, MISS 7.1%, LOSS 5.1%, DECLINE 3.1%, DOWNGRADED 2.9%,
    LAGS 2.6%, DISCLOSED 2.5%, BREAKS 2.3%, CRITICAL 2.0%.
- **Words removed in 2020** make up 5.7% of all matches: GREAT 8,094, CRITICAL 3,564, LATE 2,135,
  BENEFIT 1,157, CLOSING 866.
- **Negation.** 0.56% of positive matches have NO, NOT, NEVER or a similar word among the three
  words before them.

### Per firm-session

Setup:
- tone = (P − N) / (P + N) for a headline with a list word, and 0 for one without.
- A firm-session's tone is the mean over its headlines (ADR-021).
- The count covers the 744,654 firm-sessions in the 2,507 sessions that hold at least 50.

- **Sign of tone.** It is positive for 13.8% of firm-sessions, negative for 13.6% and zero for 72.7%.
- **Within one session** (10th / 50th / 90th percentile over sessions):
  - positive: 8.1% / 13.0% / 19.3%;
  - negative: 6.6% / 12.5% / 19.9%;
  - zero: 66.3% / 73.2% / 82.4%.
- **Sessions small on one side.** Negative firm-sessions are under a tenth of the session in 30.4%
  of sessions, and positive ones in 21.9%.
- **Group sizes.** Every session holds at least 2 positive and 2 negative firm-sessions; the medians
  are 36 and 35, out of 283. 19 sessions hold fewer than 5 on one side, and 149 fewer than 10.
- **Ties.** Nonzero tones take 407 distinct values, and 58.5% of them are exactly +1 or −1.

## Sources

- DatedGPT: https://arxiv.org/abs/2603.11838 ; https://huggingface.co/datedgpt
- PIT: https://arxiv.org/abs/2607.11889 ; https://www.nber.org/papers/w35247 ; https://huggingface.co/Diamegs ; https://github.com/DjoFE2021/Point-In-Time-LLM
- ChronoGPT-Instruct: https://arxiv.org/abs/2510.11677 ; https://huggingface.co/manelalab
- Lopez-Lira & Tang: https://arxiv.org/abs/2304.07619
- FNSPID: https://huggingface.co/datasets/Zihan1004/FNSPID
- DatedGPT-2013-instruct: https://huggingface.co/datedgpt/datedgpt-2013-instruct
- Loughran–McDonald Master Dictionary: https://sraf.nd.edu/loughranmcdonald-master-dictionary/
