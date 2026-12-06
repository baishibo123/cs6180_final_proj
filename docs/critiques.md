# Critiques and Rejected Practices

This file collects the critiques raised while designing the project. The targets are:

- the reference paper (Lopez-Lira & Tang),
- the point-in-time model papers,
- common practice in this literature,
- the data,
- methods proposed during the design and rejected.

The material comes from the design discussion, the two working notes
(`lookahead_bias_critique.md`, `price-data-for-drift-replication.md`), and checks against
primary sources (`verified-facts.md`). It is source material for the final report's discussion
section.

Each item carries a tag:

| Tag | Meaning |
|---|---|
| **[argued]** | Reasoning, not yet tested on our data |
| **[checked]** | Verified against a paper, a model card, or the FNSPID files |
| **[position]** | A stance this project takes |
| **[verify]** | A number or quote to recheck before it goes into the report |

---

## 1. Lopez-Lira & Tang: the evidence against lookahead bias

The paper controls lookahead bias in two ways:

- **Sample design.** It scores news from October 2021 to May 2024 with `gpt-4-0314`, whose
  training cutoff is September 2021.
- **Online Appendix C.** It computes the yearly mean difference in per-headline
  `Score × Return` between GPT-4 and GPT-3.5 (`gpt-3.5-turbo-0301`). A shrinking GPT-4
  advantage would point to lookahead bias, and the paper reads the observed pattern as evidence
  against it.

**1.1 Appendix C rests on three premises the paper does not argue for.** [argued]

- P1: GPT-4 leaked more than GPT-3.5. Otherwise the leakage cancels in the difference.
- P2: leakage is concentrated shortly after the cutoff.
- P3: leakage raises `Score × Return` in the measured window.

**1.2 P1 is not supported.** [argued] The two snapshots were released two weeks apart (1 and
14 March 2023), and GPT-3.5's stated cutoff (June 2021) is only three months before GPT-4's.
Without a reason to expect one model to leak more, the difference mostly measures a capability
gap.

**1.3 P2 is not supported.** [argued] The paper says nothing about which post-cutoff data
entered training, or when.

**1.4 P3 fails in principle.** [argued; verify the Glasserman & Lin wording]

- A model is more likely to retain event outcomes, ex-post narratives, and firm background
  than the overnight return of a specific small cap.
- Such knowledge can push a next-session prediction in either direction, or degrade it.
- Glasserman & Lin (2023) find that anonymizing firm names *raises* GPT-3.5's in-sample
  long-short returns, most of all for large firms. They explain this as distraction, an
  explanation that holds only if look-ahead bias can only help. That in turn follows from their
  narrow definition of the bias as knowledge of the short-term return itself.
- Under the broader notion used here (event outcomes, narratives), the sign of leakage's effect
  on returns is indeterminate. No value of the early-sample difference, high or low,
  identifies leakage.

**1.5 The data do not show the claimed pattern.** [argued, from Figures OA5–OA6 as read in the
note]

- Initial reaction: all four yearly confidence intervals overlap.
- Drift: only 2021 and 2023 separate, and 2021 covers just three months.
- The 2024 drift difference falls back to 3.7 bp, so the "rising advantage" does not hold over
  the full sample.

**1.6 The test is uncalibrated.** [argued] There is no positive control, such as the same test
run on pre-cutoff data the model certainly saw. Without one, any curve shape can be
rationalized: declining, flat, or rise-then-fall.

**1.7 Appendix C does not test the headline strategy.** [argued]

- Its windows (release → close, and close → next open) differ from the main strategy
  (open → close).
- They are also defined the other way round from the main text, probably a typo.

**1.8 Knowledge staleness is an unexamined confound.** [argued] A model frozen in 2021 grows
more outdated over the sample. The paper discusses only the opposite worry, that the model
knows too much. Staleness can affect GPT-4 and GPT-3.5 differently, and it also competes as an
explanation for the decline in Sharpe ratios over time.

**1.9 What survives is the sample design alone.** [argued] The only evidence leakage cannot
touch is performance after the model was frozen (March 2023 onward). The 2024 Sharpe ratio is
1.22, but its confidence interval includes zero.

## 2. Lopez-Lira & Tang: design of the main test

**2.1 Headlines are scored one at a time.** [position] News items do not stand alone: earlier
events shape how later news should be read. Scoring every headline in isolation therefore
limits what the result says about the real world.

**2.2 The novelty filters remove the setting the paper claims to describe.** [filters checked;
critique is a position] The sample:

- keeps RavenPack relevance 100,
- requires RavenPack "event similarity days" above 90,
- drops same-company, same-day headlines whose OSA similarity to an earlier one exceeds 0.6.

Together these remove repeated and follow-up coverage. A human reader, or a model reading each
day's news flow, cannot avoid repeats and follow-ups. Filtering them out works against the
real-world relevance the study is after.

**2.3 The usual remedies are rejected as well.** [position] Treating repeats as stale news
(Tetlock, 2011), or giving the model the firm's most recent headlines, both treat news as a
linear chain. This project instead selects context by relevance (ADR-005).

**2.4 Discrete answers confound model ability with output format.** [numbers checked;
interpretation argued] In the paper's Table 5:

- Llama2-7b's short leg averages 0 stocks per day.
- GPT-3.5's short leg averages 6 stocks per day.

The long-short results for weaker models therefore rest on one-sided portfolios.

**2.5 The paper's own caveats limit the economic reading.** [verify against the paper; from the
price-data note]

- **Costs.** The drift Sharpe falls from 2.97 at zero cost to 2.13, 1.29, and −0.39 at 5, 10,
  and 20 bp round trip.
- **Weighting.** The value-weighted version has a Sharpe of 0.56 and turns negative after 5 bp.
- **Short leg.** The large-cap short leg has a Sharpe of −0.61, so profits come mainly from
  small-cap shorts.
- **Not modeled.** Short-borrow fees, auction price impact, and missing `OPENPRC`. Daily
  turnover is about 190%.

**2.6 Cutoffs contaminate the cross-family comparisons.** [checked] The paper itself notes that
Llama-2's September 2022 cutoff overlaps the sample, so its model-ladder results may be
overstated.

**2.7 Used verbatim, the paper's prompt is not a neutral choice for small models.** [checked on
1,000 headlines, DatedGPT-2013-instruct]

- `YES`, `NO`, and `UNKNOWN` receive a median next-token probability of 0.001.
- The model answers "Good" (top-1 for 73.6% of headlines), echoes the headline, or repeats
  itself.
- Parsing its output for YES/NO, as the paper does, would silently mis-score almost every
  headline.

Low scores from smaller models may therefore reflect instruction following as much as
understanding of news.

The prompt itself was re-checked verbatim against arXiv:2304.07619 (version of 2025-10-28). Its
only output constraint is to answer YES / NO / UNKNOWN "in the first line". It has no hard
restriction to those three tokens, and it pulls the model away from them in three ways:

- It asks for a follow-up sentence, which invites free text.
- Its final question asks "good or bad", and that is the wording the model echoes.
- It opens with role-play ("Forget all your previous instructions…"), which means little to a
  1.3B instruct model.

The prompt was written for GPT-4 and GPT-3.5. The paper itself does not use it for weak models.
Appendix C gives them other formats:

| Model | Format | Scoring |
|---|---|---|
| GPT-1 / GPT-2 | Complete "…This will make firm's stock price go " | Count positive vs negative words |
| BERT | Fill "This is [MASK] news for firm's stock price in the short-term" | good / bad |
| BART | Zero-shot classification | good / bad / not news |

The prompt used for Llama2 is not stated. A faithful replication with a small model therefore
follows the paper's practice of adapting the format to what the model can reliably output. It
does not copy the GPT-4 prompt. [checked]

## 3. Point-in-time model papers (DatedGPT, ChronoGPT-Instruct)

**3.1 A regression coefficient is a poor headline result.** [position]

- DatedGPT reports β·SD in bp from `r = α_i + δ_t + β·s + ε`.
- It also reports a lookahead premium β2 from
  `r = α_i + δ_t + β1·s_free + β2·(s_biased − s_free) + ε`.
- bp per SD is not an intuitive unit.
- A linear slope hides nonlinear patterns, for example only extreme negative news predicting
  returns.

**3.2 β2 mixes two effects.** [argued] It combines having seen the future with the capability
gained from more training data. Separating them needs a placebo difference-in-differences,
e.g. `[edge(v_y) − edge(v_{y−1})] − [edge(v_{y−1}) − edge(v_{y−2})]`.

**3.3 The premium's sign proves nothing on its own.** [argued] A positive, zero, or negative
premium cannot by itself show whether leakage happened (P3, §1.4). It has to be read together
with exposure tests such as perplexity or completion probes.

**3.4 ChronoGPT-Instruct's "envelope" argument relies on the same premise.** [argued] The paper
concludes that lookahead bias is modest because the latest vintage is not the best performer on
past data. That conclusion assumes leakage would raise performance.

**3.5 The "share of predictability that survives without leakage" compares different
families.** [checked] ChronoGPT-Instruct's 54–62% figure sets its Sharpe ratio against
Qwen-1.5-1.8B-Chat and Llama-3.2-3B-Instruct, so capacity and leakage are not separated. The
authors present the figure only as a lower bound.

**3.6 DatedGPT's return definition is unclear.** [argued; open] DatedGPT regresses on the
next-day return. Suppose firm-days are assigned by date only. Then the close-to-close return
after a story published after the close contains the overnight reaction, which cannot be traded.
The paper does not say whether its data separate after-close news.

**3.7 The ChronoGPT numbers in DatedGPT's table are third-party.** [checked] They come from a
competing family, run with one generic prompt. ChronoGPT-Instruct's own paper reports a Sharpe
of 0.95 using its own prompt format and data.

**3.8 Published tables may not match the downloadable weights.** [checked] The
`datedgpt-2022-instruct` card says the checkpoint was replaced on 2026-10-14 with new SFT
hyperparameters. That is after the paper's last revision on 2026-07-23.

**3.9 The lookahead-exposed vintage may have seen little firm news.** [argued] DatedGPT
pretrains on FineWeb-Edu, an educational filter of Common Crawl. Exposure to nasdaq.com-style
articles therefore has to be measured on our headlines, not assumed.

**3.10 Dependence and fat tails apply to any evaluation, ours included.** [argued]

- Same-day returns are strongly correlated. Significance must be judged at the trading-day
  level or by within-day permutation, never by treating hundreds of thousands of firm-days as
  independent.
- Small-cap extremes dominate means, so they need to be flagged or winsorized.

**3.11 Batch layout changes LLM scores.** [checked] In bf16, the same headline scored alone vs
inside a batch differs by up to 0.03 in label probability (torch MPS; MLX: 0.025). Only fp32 is
exact. Papers reporting LLM signals rarely state dtype or batching, so their scores cannot be
reproduced bit for bit.

## 4. Data

**4.1 Ticker tags are not relevance.** [checked]

- One FNSPID article can be tagged to as many as 91 tickers.
- In Aug–Nov 2023, 63–71% of ticker-rows come from URLs tagged to more than 10 tickers. In
  Dec 2023 the share is 97.9%.
- Raw counts overstate the Aug–Dec 2023 sample about sixfold.

**4.2 The nasdaq news file carries dates only.** [checked] 93–100% of 2023H2 rows show
`00:00:00 UTC`, so a story cannot be placed before the open or after the close.

**4.3 The nasdaq news file has one host and no publisher in 2021–2023 (see 4.10 for earlier years).** [checked] Every URL is on
`www.nasdaq.com`, and `Publisher` is empty (checked for 2023H2).

**4.4 Most tagged symbols are not common stocks.** [checked; type labels come from
security-name regexes and are approximate] Of 4.89M ticker-tagged rows in 2014–2023:

| Group | Share of rows |
|---|---|
| Common stocks listed today | 49.6% |
| ETFs | 13.5% |
| ADRs | 2.9% |
| Funds, preferreds, notes, units (combined) | smaller shares |
| Symbols absent from today's listings | 26.7% |

The absent symbols are delisted or renamed names, plus many warrants and preferreds. In 2023,
common stocks make up only 34.6% of rows.

**4.5 FNSPID's own description is inaccurate, and our M1 proposal repeated it.** [checked]
FNSPID describes itself as covering S&P 500 companies. Its price files actually cover 7,693
tickers, including ETFs, warrants, and preferreds.

**4.6 The December 2023 spike is tagging, not news.** [checked] Coverage ends on 2023-12-16.
Unique URLs fell from 18,755 in November to 14,773 in December, so the spike reflects mass
tagging rather than more articles.

**4.7 Price survivorship is partial.** [checked] Some delisted names (BBBY, FRC, TWTR) have
price files; SIVB does not.

**4.8 `All_external.csv` mixes sources.** [checked on a 5,124-row sample] They include a
non-English one (lenta.ru), so the file needs source filtering before use.

**4.9 Open prices are undocumented.** [argued; from the price-data note] The paper treats CRSP
`OPENPRC` as the opening-auction price.

- IBKR's daily open is the first regular-hours trade.
- FNSPID's price files do not say what their `open` is.
- In illiquid small caps, the gap can be large relative to a 34 bp daily effect.

**4.10 The "nasdaq" news file is not single-source.** [checked] In 2014–2020 only 19–43% of its
ticker-rows are nasdaq.com URLs; the rest come from Benzinga, Seeking Alpha, Zacks, and
GuruFocus. From 2021 on the share is 100% nasdaq.com. The source mix breaks at 2021, so any
comparison across years also compares sources.

**4.11 Today's listings mislabel recycled tickers.** [checked, example] 2014 headlines tagged
`SNDK` concern SanDisk, acquired in 2016. Today's directory maps `SNDK` to the Sandisk spun off
in 2025. A current symbol directory cannot by itself identify the firm behind a past ticker.

**4.12 Many headlines are about a different firm than the one tagged.** [checked, examples from a
1,000-row 2014 sample]

- A Wyndham earnings preview is tagged to Choice Hotels.
- A Goldman Sachs earnings preview is tagged to Capital One.
- An ETF-flow note listing four tickers is tagged to Vertex.

**4.12b Most tags attach headlines that never name the firm.** [checked, sample of 30,000]
Among common-stock rows, only 36–42% of headlines name the tagged firm by ticker or name. The
rest are mostly market roundups, stock lists, and stories about other companies. Treating FNSPID
tags as firm-specific news therefore puts mostly unrelated headlines into each firm's signal.

**4.12c FNSPID's price files miss many firms that have news.** [checked] 1,422 common-stock
tickers carry 400,853 news rows but have no price file. Only 14.8% of these tickers are still
listed today; examples are YHOO, TWX and AET. Some of the largest current firms are missing too,
among them BRK-B, VZ, SNAP and SPG. Earlier versions of this list also named two firms wrongly:

- NVDA: its file exists under the lower-case name `nvda.csv`, and the pipeline matches symbols
  case-insensitively;
- META: the news file has no rows tagged META from 2013-10 to 2023.

Using only the bundled prices therefore drops delisted firms (survivorship) and leaves arbitrary
gaps.

*Decision (2026-12-05, ADR-018).* At first we used only the bundled prices: these tickers were
dropped, and no other price source was added.

*Fill (2026-12-05, ADR-018 amendment).* Later the same day, IBKR daily bars were added for
tickers whose IBKR name matches ours and whose contract is listed on a US exchange. The fill now
prices BRK-B, VZ, SNAP, SPG and WMB. IBKR resolves only symbols that trade today, so it recovers
few delisted firms: of the 1,376 tickers without a file in the fill's candidate list, 69 are
accepted. The rest stay dropped, and the report states the bias as a limitation:

- most dropped tickers are delisted, so the sample leans toward survivors;
- the gap also removes some firms that still trade, for no economic reason.

The dropped rows are a minority of the news (354,334 universe rows in 2014–2023, before
`check_link`), and the sample keeps about 1.22 million headlines.

**4.13 FNSPID's "UTC" timestamps are not UTC.** [checked]

- **Benzinga** timestamps are a fixed UTC−8 clock. Of 607 articles whose publication window is
  fixed by the title (e.g. "Pre-Market Session"), 99.8% fit under UTC−8, against 11.5% under the
  UTC label.
- **Reuters** switches convention: true UTC in 2007–2009, US Eastern wall time in 2010–2016.

Anyone using FNSPID clock times at face value misplaces news relative to the open and the close.

**4.14 FNSPID cannot support the paper's overnight/intraday split.** [checked] Only 1.7% of
ticker-rows carry a time of day. All of them are Benzinga, capped at 10 per ticker, and half fall
in January–June 2020, which looks like a collection artifact. Every headline therefore has to be
treated as date-only.

**4.15 The second news file duplicates the first.** [checked] Every 2014–2020 ticker-row of
`All_external.csv` is already in `nasdaq_exteral_data.csv`. The file names and the dataset card
do not say that the larger file contains the smaller.

**4.16 Defining a historical universe from today's listings biases it toward survivors.**
[checked]

- Matched against today's Nasdaq Trader directories, only 49.6% of 2014–2023 ticker-rows are
  common stocks, and 26.7% cannot be typed at all.
- Matched against archived point-in-time directories, 67.6% are common stocks, and fewer than 1%
  per year stay unresolved.
- Ticker-mapping services such as OpenFIGI resolve only symbols trading today.

A universe built from current lists silently drops delisted firms. Those are disproportionately
the small caps that drive the paper's short leg.

**4.17 Our common-stock filter is wider than CRSP share codes 10/11.** [position; known
limitation] Exchange listings name a security "Common Stock" whether or not the issuer is a REIT
(CRSP 18) or incorporated abroad (CRSP 12). Our universe therefore includes some securities the
paper's filter would drop.

*Bare names (ADR-017).* Some NYSE common stocks appear in every snapshot under a bare company
name ("AT&T Inc.", "Visa Inc."). They are now typed common unless the name carries:

- a foreign legal form or a country tag ("Total S.A.", "(Canada)");
- "REIT", "L.P." or "Trust".

The name still cannot reveal everything. Among the 61,318 universe rows typed common this way
(before `check_link`), the misses include:

- foreign issuers without a legal form, about 7,900 rows: Canadian miners such as Franco-Nevada
  and Novagold, and ADRs listed under a bare name such as Orange, Buenaventura and KB Financial;
- REITs without "REIT" in the name, about 3,200 rows: Two Harbors, MFA Financial;
- closed-end funds and BDCs, about 400 rows: Saratoga Investment, Adams Express.

*Rule 10 and rule 11 now treat these markers the same way (ADR-017 amendment, 2026-12-05).*
Until then, rule 10 kept any name that said "Common Stock", even one that also carried a foreign
legal form. Among the rows kept by the first full run, those included:

- 54,940 rows (189 names) with a foreign legal form: Schlumberger N.V., Novartis AG, GlaxoSmithKline
  PLC;
- 3,057 rows with "REIT";
- 2,431 rows with "L.P.".

The foreign, REIT and L.P. markers now apply to every name. This removes 62,720 headlines from
2014–2023. Two residual errors remain:

- **US issuers named "Ltd.".** About 3,000 of the removed rows belong to US issuers whose legal
  name ends in "Ltd." (G-III Apparel Group, Steven Madden, Vector Group, Trimble Navigation).
- **REITs named "… Trust".** REITs whose listing says "Common Stock" stay in the sample, about
  12,000 rows (Medical Properties Trust, Vornado Realty Trust). "Trust" cannot be applied to
  those names, because the same word marks banks such as Northern Trust.

**4.18 Security identity is resolved point in time, not tracked across time.** [position; known
limitation, caused by data access]

*The limitation.* Without CRSP (permanent PERMNO identifiers and historical tickers), we cannot
link a ticker to one firm across its whole history. We resolve each news date's ticker to the
nearest archived Nasdaq Trader directory snapshot (79 snapshots, 2013–2023). This leaves four
known residual errors:

- **Recycling inside a gap.** A symbol delisted and reissued between two snapshots can be matched
  to the wrong holder. The largest gap is NYSE in 2014–2016, where the nearest snapshot is up to
  about 3 years away.
- **Names that cannot be typed.** Before ADR-017, about 2.8% of rows carried security names the
  type rules could not classify. With the bare-name rule the share is 0.05% (2,595 rows in
  2014–2023).
- **Unresolved symbols.** Fewer than 1% of rows per year match no snapshot. They are dropped.
- **Merged cross-time aggregates.** Per-ticker statistics that span years (articles per ticker,
  firm-level grouping) can merge two firms that shared a recycled symbol.

*Why the core results are not affected.* Each observation pairs news on day d with the same
ticker's open(d+1) → close(d+1) return. A symbol does not change holder overnight, so within one
observation the news and the price refer to the same security. Daily hit rates and long-short
returns do not depend on cross-time identity.

*What we did to contain it.*
- Names and security types come from point-in-time listings, not today's. This removes the
  survivorship bias of current lists (4.16) and the rename errors (e.g. General Electric vs GE
  Aerospace).
- The match distance is recorded on every row, so results can be checked by distance.
- `check_link` requires the headline to name the point-in-time firm. A wrong mapping therefore
  drops the row rather than mislabeling it.
- Unresolved symbols are counted in the filter funnel, not hidden.

**4.19 Many FNSPID price files stop in mid-2020 although the firm kept trading.** [checked]

- **The files.** Of 7,693 price files, 4,429 run to the end of the data (2023-12-28). 2,351 end
  on 2020-07-02, 425 on 2020-06-19 and 301 on 2020-04-01.
- **The headline table.** 639 of its 3,312 tickers have a file that ends on 2020-07-02, among
  them SBUX, MMM, PM and MCK. GOOGL's file ends on 2020-04-01.
- **The effect.** News about these firms after the file ends gets no return. In 2014–2023 that
  is 14,193 (ticker, date) pairs, 1.9% of all pairs, concentrated in 2021–2023 (about 6% of
  those years' pairs).
- **How much is missing (2014–2023, before any fill).** Every missing pair has news but no
  next-session price.
  - 623 of the 3,312 kept tickers (18.8%) miss the price on at least one news date.
  - 21,241 of 748,299 (ticker, date) pairs (2.8%) have no price:

    | Cause | Pairs |
    |---|---|
    | The file ended | 14,193 |
    | The file starts later, e.g. it covers a different firm under the same symbol | 6,604 |
    | A gap inside the file | 441 |
    | The news date is after the last session | 3 |

  - Another 686 pairs have a price row with zero volume.

*Fill (2026-12-05, ADR-018 amendment).* Daily bars from IBKR now fill sessions FNSPID lacks, for 413
tickers whose IBKR name matches ours and whose contract is listed on a US exchange. After the
fill:

- 452 of 3,380 kept tickers (13.4%) still miss a price on at least one news date;
- 9,036 of 758,420 pairs (1.2%) still have no price; 12,622 of the 21,241 earlier gaps now have
  an IBKR return.

IBKR resolves only symbols that trade today, and OTC contracts are excluded, so the survivorship
gap of 4.12c remains.

The gap follows from when FNSPID collected each file, not from the firm. Like 4.12c, it removes
news for no economic reason (ADR-018 amendment).

## 5. Methods proposed during the design and rejected

| Proposal | Proposed by | Outcome | Reason |
|---|---|---|---|
| Treat per-headline label probabilities as confidence; study calibration | Claude | Rejected for now (ADR-003) | Quantify first; what the number means should come from the data |
| Remove or down-weight repeated and follow-up news as stale | Claude (citing Tetlock, 2011); the paper's ESD and OSA filters | Rejected (ADR-004) | Repeats are part of the real reading environment |
| Give the model the firm's latest k headlines | Claude | Rejected (ADR-005) | Treats news as a linear chain; replaced by relevance-selected context |
| Pretrained sentence-embedding model as the context arm's relevance measure | Context-arm side chat | Rejected (ADR-005 amendment, 2026-12-02) | Its similarity is learned from text after year y−1, so context selection would use knowledge of how events turned out |
| β·SD and β2 premium as the headline result | DatedGPT, Tables 3–4 | Not the main presentation (ADR-006) | §3.1–3.3 |
| Retrain a model every month | Initial idea in this project | Infeasible | About 2,000 A100 GPU-hours per DatedGPT vintage; no family releases monthly checkpoints |
| Llama-2 before vs after its cutoff, differenced against Pythia (M1 H2) | M1 proposal | Superseded (ADR-002) | Capability confound across families; relies on premise P3 |

## References

- Dong, Z., Fan, X., & Peng, Z. (2024). FNSPID: A Comprehensive Financial News Dataset in Time Series. arXiv:2402.06698.
- DatedGPT: Preventing Lookahead Bias in Large Language Models with Time-Aware Pretraining (2026). arXiv:2603.11838.
- Glasserman, P., & Lin, C. (2023). Assessing Look-Ahead Bias in Stock Return Predictions Generated by GPT Sentiment Analysis. arXiv:2309.17322.
- He, S., Lv, L., Manela, A., & Wu, J. (2025). Instruction Tuning Chronologically Consistent Language Models. arXiv:2510.11677.
- Kelly, B. T., Malamud, S., Schwab, J., & Xu, T. A. (2026). Scaling Point-in-Time Language Models. arXiv:2607.11889; NBER WP 35247.
- Lopez-Lira, A., & Tang, Y. (2023; revised 2025). Can ChatGPT Forecast Stock Price Movements? Return Predictability and Large Language Models. arXiv:2304.07619.
- Tetlock, P. C. (2011). All the News That's Fit to Reprint: Do Investors React to Stale Information? *Review of Financial Studies*, 24(5). [verify]
