# Architectural Decisions

One paragraph per decision: **what** was decided, **alternatives** considered, **why** this one. Append-only; if a decision is overturned, add a new entry that supersedes it rather than editing the old one.

**Status flags.** An entry with no flag is a settled decision. Whether it has been implemented yet is a question about the code, not about the decision — where the gap matters, the entry says so. Entries that are *not* settled are marked in the title and carry an explicit `**Status:**` line, so a reader can never mistake an intention for an established fact:

- `· OPEN` — a decision we know we have to make and have deliberately not made. A provisional default may be in place; the entry says what would trigger revisiting it.
- `· FUTURE` — recorded inspiration. Not scheduled, nothing depends on it, and no current code is shaped by it.

Rules that must always hold live in `CLAUDE.md`; what the system does right now lives in the code and git history, never here.

Critiques of the literature and of rejected methods are collected in `critiques.md`; checked facts with sources are in `verified-facts.md`.

---

## ADR-001: Replicate with DatedGPT-instruct only

**Decided:** The replication uses a single model family, DatedGPT-instruct: 1.3B parameters, annual vintages 2013–2024, `datedgpt/datedgpt-YYYY-instruct`. The M1 proposal's Llama-2-7B/13B-chat and Pythia are dropped, and neither PIT-4B nor ChronoGPT-Instruct is added. Cross-family comparison is suspended until the DatedGPT pipeline works end to end.

**Alternatives:**
- The M1 proposal: Llama-2-chat, with Pythia as an earlier-cutoff reference.
- PIT-4B as a scale check.
- ChronoGPT-Instruct.
- API models such as GPT-4 (no budget).

**Why:** Limited time and compute. DatedGPT has a standard `LlamaForCausalLM` architecture; its model card reports a vLLM smoke test. Each vintage is only 2.69 GB. In the DatedGPT paper's Table 3 it gives the strongest lookahead-free headline signal among small point-in-time models: 28.3 bp per SD, Sharpe 3.20. Its vintages also let the lookahead contrast stay inside one family (ADR-002). This supersedes the model choice in the M1 proposal.

---

## ADR-002: Lookahead contrast within DatedGPT vintages, read together with exposure tests

**Decided:**
- News in year y is scored twice:
  - by vintage y−1, which is lookahead-free;
  - by a later vintage covering the outcome period (default v2024), which is lookahead-exposed.
- Only the vintage changes between the two runs.
- Whether a vintage actually saw the sample period is tested directly on the input side, with perplexity and completion probes on the same headlines.
- The return comparison is never read as evidence of leakage on its own.

Accepted pipeline shape: `fnspid_news → news_filter → [vintage_router → scorer] → signal_table → return_join → presentation`, where the presentation follows ADR-006.

**Alternatives:**
- H2 of the M1 proposal: Llama-2 before vs after its cutoff, differenced against Pythia.
- The paper's Online Appendix C: GPT-4 minus GPT-3.5, by year.

**Why:** Both alternatives compare different model families, so a capability gap is confounded with leakage. Both also assume that leakage shows up as higher returns (premise P3 in `critiques.md`), which need not hold. Vintages of one family share architecture, data pipeline, and training recipe.

---

## ADR-003: Score headlines from label log-probabilities; their meaning is deferred

**Decided:** Every run scores a headline from the model's log-probabilities over the answer labels, giving a continuous score; generated text is not parsed. The project first quantifies this score. What it represents (confidence, calibration, uncertainty) is deliberately left undefined.

**Alternatives:**
- Parse the generated YES / NO / UNKNOWN answer, as the paper does.
- Treat per-headline probabilities as confidence and study their calibration (proposed during design; rejected for now).

**Why:** Discrete answers from small models collapse to one side. In the paper's Table 5, the short leg averages 0 stocks for Llama2-7b and 6 for GPT-3.5. Local inference exposes the full next-token distribution. The user wants the quantity first. What it can be used for, and what it stands for, should become clear from the data rather than be assumed up front.

---

## ADR-004: Keep repeated and follow-up news

**Decided:** No filter removes a headline because it repeats or follows up earlier coverage. There is no analog of RavenPack's novelty or event-similarity filters, and no same-day similarity de-duplication.

**Alternatives:**
- The paper's filters: RavenPack "event similarity days" > 90, and dropping same-company, same-day headlines whose OSA similarity exceeds 0.6.
- Treating repeats as stale news and removing or down-weighting them (proposed with Tetlock, 2011, as support; rejected).

**Why:** A human reader, or a model reading each day's news flow, cannot avoid repeated and follow-up reports. Removing them moves the study away from the real-world setting it is meant to describe. Some filters ask a different question, such as whether a headline is about the tagged firm at all, or whether a row is a data-integrity duplicate. Those are decided separately (ADR-008).

---

## ADR-005: Context arm uses relevance-selected earlier news, not the latest headlines

**Decided:** Besides the no-context baseline, a separate arm adds context to the prompt.
- News item n of year y is scored with vintage y−1.
- A simple relevance score is computed between item n and the n−1 earlier items of year y.
- Only the top 5 by relevance, or the first 5 relevant items to emerge, go into the prompt.

**Alternatives:**
- The firm's most recent k headlines before the news day. This was proposed and rejected because it treats news as a linear sequence.
- Retraining the model every month so that its knowledge stays current. This is infeasible: about 2,000 A100 GPU-hours per DatedGPT vintage, and no point-in-time family releases monthly checkpoints.

**Why:** Earlier events shape how later news is read. The model cannot be updated in time, and people do not digest all current information immediately either. Selecting by relevance keeps the prompt focused on what bears on the current item. That matches both how a reader works and how the model is used.

**Still open:**
- The relevance measure. It must not carry knowledge from after year y−1.
- How "first 5 to emerge" is defined. It needs a relevance threshold.
- Whether same-day items may enter the pool. FNSPID's nasdaq file has no time of day, so their order within a day is unknown.
- **Precondition: show that context does not derail the 1.3B model.**
  - *Background.* Length is not the issue: context is 2,048 tokens, and the arm needs about 250–300. The risk is distraction. DatedInstruct trains on short single-document QA, so the model has little practice picking the relevant item out of several. The dry run also showed that it follows the wording of the final question.
  - *Experiments before the arm runs at scale:*
    - an irrelevant-distractor test: 5 unrelated headlines are prepended, and we measure the score drift;
    - a position and order test;
    - several prompt layouts.
  - *Working hypothesis (user):* the most reliable layout puts the context items first, the headline under evaluation last, and ends with the good / bad / neutral question.
  - *How:* a dedicated subagent runs the comparison on a few hundred headlines and reports score stability per layout.

**Amendment (2026-12-02): relevance measure and candidate pool.** Three of the "Still open" items are settled; the threshold remains open.

- **Relevance measure: BM25 over headline text.** It is lexical: the score depends only on the words in the headlines being compared, so it carries no knowledge from a trained model. A pretrained sentence-embedding model was rejected because its notion of similarity is learned from text after year y−1. Such a model would choose which earlier headlines enter the prompt using knowledge of how events later turned out, even though every selected headline is itself in the past. Hidden states of vintage y−1 would be point-in-time consistent, but they were set aside: untested, and they need an extra GPU pass.
- **Candidate pool: a rolling 92-calendar-day window, across all firms, excluding the news day.** For an item dated d, the pool is every kept headline dated in [d − 92 days, d), whatever its ticker.
  - The window drops old items, so a highly relevant story cannot stay in the top 5 for months. It also removes the cold start at each year boundary, which replaces "earlier items of year y".
  - Same-day items are excluded because FNSPID has no time of day. Their order within a day is arbitrary, and selection must not depend on row order. Excluding them is not needed to protect the open(d+1) → close(d+1) return window, since every day-d headline precedes it.
- **BM25 statistics come from the same window.** Document frequencies (IDF) are computed only over the current pool. The index is updated day by day: expire items older than 92 days, select context for all of day d, then add day d. No statistic uses an item dated d or later.
- **First sample year.** Headlines from 2013-10-01 to 2013-12-31 pass through `news_filter` so they can serve as context for early 2014. They are not scored.

**Fixed before any return is examined:** the window length (92 days, about one quarterly reporting cycle) and the top-k (5). Tuning either on return outcomes would leak in-sample information.

**Still open:** the BM25 score threshold that defines "the first 5 relevant items". It must be set from text-level checks, such as hand-inspecting whether selected context is related, before returns are examined.

*Note (main session, 2026-12-02):* Two more points stay open; the amendment above does not address them. One is the precondition above: context must not derail the 1.3B model. The other is de-duplication of the candidate pool (ADR-016).

*Note (2026-12-05):* ADR-016 settles de-duplication and the rule: the top 5 by score, with no threshold. Only the precondition stays open.

**Amendment (2026-12-05, user): the precondition is met, and the arm uses layout B.** Measured on 300 random 2014 headlines with vintage 2013 (`verified-facts.md` §7):
- **Not derailed.** Label mass stays at 0.99 or above, and scores keep the no-context ranking (Spearman ≥ 0.91). Reversing the order of the five items changes little: 6.7–8.7% of labels flip.
- **Sensitive to added text.** Five unrelated headlines move scores by about three quarters as much as the item's own context (mean |Δs| 0.108 against 0.142 in layout B). Most of the movement in a single score is therefore a reaction to added text. This shapes what the arm is compared against, which is decided together with the context-arm requests.
- **Layout B.** The prompt opens with "Earlier news:" and one line per context item, oldest first, then "Headline: …", and ends with the question.
  - The alternative was layout A: the same context block placed in front of the unchanged replication prompt.
  - Under unrelated context, B moves less than A: 13.0% against 14.7% of labels flip, and mean |Δs| is 0.108 against 0.128.
  - B also separates the item's own context from unrelated context more: TV 0.096 against 0.069.
  - B's no-context version differs from the replication prompt (TV 0.106, 16.7% of labels flip), so the arm is not compared directly with the main run's scores.

**Amendment (2026-12-05, user): the arm scores three conditions, in one bundle and one session.** Every condition uses layout B and vintage y−1, and every row of 2014–2023 is scored in each:
- **`ctx_none`**: no context block.
- **`ctx_top5`**: the row's five context items (ADR-016).
- **`ctx_placebo`**: unrelated headlines, as many as the row's `ctx_top5` has.
  - They come from the same pool [d − 92, d), so nothing is from after d.
  - They are other tickers' headlines, none of them among the row's 20 candidates, oldest first.
  - They are drawn with a seed per (date, text, ticker), so the draw is reproducible and equal prompts stay equal.

What each comparison answers:
- `ctx_top5` against `ctx_placebo`: whether relevant content matters once the amount of added text is held equal.
- `ctx_top5` against `ctx_none`: the total effect of adding context.
- `ctx_placebo` against `ctx_none`: the effect of added text alone.

Scale: about 570M tokens (73M + 250M + 248M), 4.3 times the main bundle. Projected cost on G4 (`colab.md`): about 13 CU and 1.7 h in bf16, or 56 CU and 6.3 h in fp32.

Alternative: drop the placebo and score about 323M tokens. Rejected, because the precondition shows that added text alone moves scores by about three quarters as much as context does, so without a placebo a context effect could not be told apart from a reaction to added text.

---

## ADR-006: Lay the results out instead of collapsing them into a regression coefficient

**Decided:** The panel regression `r = α_i + δ_t + β1·s_free + β2·(s_biased − s_free)` is not the main presentation. Results are first laid out in full, so a reader sees the whole picture. The exact arrangement is decided later. Candidates:
- mean next-day return by score group, one curve per vintage;
- daily long-short returns and their cumulative curve;
- splits by year;
- exposure-test results side by side.

**Alternatives:** DatedGPT's Tables 3–4: β·SD in bp, plus a lookahead premium β2.

**Why:**
- bp per SD is not an intuitive unit.
- A linear slope hides nonlinear patterns, such as only extreme negative news predicting returns.
- β2 mixes having seen the future with the capability gained from more training data. Separating them would need a placebo difference-in-differences.
- A premium of any sign cannot establish leakage without exposure tests.

**Constraints carried forward (not yet final):**
- Use the same headlines, filters, and return window (open(d+1) → close(d+1)) across vintages.
- Judge significance at the trading-day level or by within-day permutation, never by treating firm-days as independent.
- Flag or winsorize fat tails.

---

## ADR-007: Keep the Loughran–McDonald dictionary baseline

**Decided:** The Loughran–McDonald dictionary score stays as a non-LLM baseline.

**Alternatives:** No non-LLM baseline.

**Why:** A fixed word list carries no knowledge of sample-period outcomes, so it costs almost nothing and gives a reference point for the LLM scores. Pin the dictionary version used.

---

## ADR-008 · OPEN: Data scope — news source, security universe, filters, sample years

**Status:** OPEN. The provisional default is FNSPID `nasdaq_exteral_data.csv`, news years 2014–2023 (scored by vintages 2013–2022 as y−1), with no filters applied yet.

**Problem:** The sample window should grow beyond the M1 windows. Before it can, we have to fix which data we use and how it is cleaned.

**Options:**
- **Source:**
  - The nasdaq file alone: date only, one host.
  - Add `All_external.csv`: timestamps on most sampled rows, several hosts, mostly up to 2020, not yet downloaded.
- **Universe:**
  - Common stocks only. The paper uses CRSP share codes 10 and 11.
  - A wider "mainstream" set, adding ADRs and foreign ordinary shares.
  - Either way, we must decide how to classify symbols that are no longer listed today. They carry 26.7% of the 2014–2023 ticker-tagged rows.
- **Filters:** Look at what RavenPack does and keep only what is essential and reasonable. Candidates:
  - relevance of the headline to the tagged firm;
  - data-integrity duplicates;
  - price-movement headlines.

  Novelty filtering is ruled out (ADR-004).

**Revisit when:** `All_external.csv` has been evaluated and the security-type classification is settled.

**Amendment (2026-11-30):** `All_external.csv` has been evaluated (`verified-facts.md` §3). It adds no ticker-rows and no timestamps beyond `nasdaq_exteral_data.csv`, which already contains 100% of its 2014–2020 ticker triples. The source option therefore reduces to the nasdaq file. Clock times exist for only 1.7% of ticker-rows (Benzinga, fixed UTC−8 but labeled UTC), so the paper's overnight/intraday timing cannot be reproduced. Every headline is treated as date-only, which supports the open(d+1) → close(d+1) window in ADR-006. Still open: the universe and the filters.

**Amendment (2026-11-30, later):** ADR-011 settles the universe and the filters as principles. Only the per-step rules remain open, and they are tracked there.

---

## ADR-009 · FUTURE: Instructor's suggestions, to decide after the replication works

**Status:** FUTURE. Recorded, not scheduled; nothing depends on it.

**Proposed:**
1. Compare ticker-only masking with full-context masking (product names, CEOs, sector clues). This shows how much predictive power comes from re-identifying the firm versus general sentiment.
2. Report the exact headline count per window, especially for the strict August–December 2023 split, so the power of each test is clear.

**Why it might matter:** Suggestion 1 separates firm re-identification from content. Suggestion 2 gives the report a sample size for every test.

**Blocked on / open questions:** The window structure has changed since the proposal (ADR-002, ADR-008). "Per window" will therefore mean per year or per vintage contrast.

---

## ADR-010 · OPEN: Prompt, label set and numerics for scoring

**Status:** OPEN. The provisional default is the DatedGPT paper's prompt with labels good / bad / neutral, scored from first-token probabilities in bf16, with a fixed length-sorted batch layout.

**Problem:** The dry run (`verified-facts.md` §4) shows that DatedGPT-2013-instruct does not follow Lopez-Lira & Tang's YES / NO / UNKNOWN instruction. The label tokens get a median probability of 0.001, and the model answers "Good". The paper's prompt verbatim is therefore not a usable replication choice for this model. The DatedGPT paper's own prompt puts 0.999 of the next-token mass on its labels. Separately, bf16 batching changes label probabilities by up to 0.03; fp32 removes this but runs about 3× slower on this Mac.

**Amendment:** The paper's prompt was re-checked verbatim. It only asks for YES / NO / UNKNOWN "in the first line", adds a follow-up sentence, and phrases the question as "good or bad". It was designed for GPT-4 and GPT-3.5. For weak models (GPT-1/2, BERT, BART), the paper's Appendix C switches to formats those models can reliably output, so changing the prompt for DatedGPT follows the paper's own practice rather than departing from it. Details: `critiques.md` §2.7. The DatedGPT prompt is the leading option.

**Options:**
- Prompt:
  - The DatedGPT prompt (good / bad / neutral).
  - The paper's wording, scored on the tokens the model actually uses (Good / Bad / ...).
  - A reworded paper prompt.
- Numerics:
  - bf16 with a frozen batch layout.
  - fp16.
  - fp32.

**Revisit when:** we design the scorer, after the cleaning standard (ADR-008).

**Amendment (2026-12-05, user): prompt and labels decided; numerics still open.**
- **Prompt.** The DatedGPT paper's prompt, inside the model's chat template (`<s>[INST] … [/INST]`). It takes the point-in-time company name (`cleaning-standard.md` §3.2) and the FNSPID title verbatim.
- **Labels.** good / bad / neutral. Each is one token (`▁good` 1781, `▁bad` 4319, `▁neutral` 21104), read at the position after `[/INST]` from the log-softmax over the full vocabulary.
- **Stored per prompt.** Colab stores raw log-probabilities only:
  - five candidate tokens: the three labels plus `▁Good` and `▁Bad`;
  - the top 10 next tokens.

  On the Mac, `collect_scores` adds `label_mass`, the probability the three labels hold together. No score is derived yet (ADR-003).
- **Numerics: still open.** They are decided from the Colab measurement session (`colab.md` §4), which measures fp32, fp16 and bf16 on the target GPU:
  - the golden comparison;
  - the batch-layout difference;
  - throughput and the projected compute-unit cost.

**Why:**
- **Prompt.** DatedGPT follows it: 0.999 of the next-token mass falls on its labels, against 0.001 with the paper's prompt (amendment above).
- **Labels.** Each label is one token, so its first-token log-probability is the full label's log-probability. On 64 headlines, the two scorings correlated at 1.0000 (`verified-facts.md` §4).
- **Numerics.** The spike measured batching noise in label probability (bf16 0.031, fp16 0.006, fp32 0). That noise has to be weighed against cost on the GPU that runs the job, which has not been measured yet.

---

## ADR-011: Cleaning standard — drop only three kinds of rows, tag price-move headlines

**Decided:** `news_filter` runs four steps in order. After each step it records the row count by year.

1. `resolve_universe` keeps a row only if all of the following hold, and attaches the company name:
   - its ticker is an ordinary common stock, aligned with CRSP share codes 10/11 (ETFs, funds, ADRs, foreign ordinary shares, preferreds, notes, units, warrants and rights are excluded);
   - the stock is listed on NYSE, NYSE American or Nasdaq;
   - it has a FNSPID price file.
2. `check_link` keeps a row only if the headline names the tagged firm, by company name or ticker.
3. `drop_row_duplicates` drops exact repeats of (ticker, date, URL). The same story at a different URL is kept as genuine repeated coverage.
4. `tag_price_move` flags headlines that only report the stock's own price move (e.g. "Shares Spike", "52-Week High"). These rows are kept, and results are shown with and without them.

Nothing else is removed. Repeated and follow-up coverage stays (ADR-004). This settles the universe and filter parts of ADR-008 at the level of principle.

**Alternatives:**
- RavenPack-style filters: relevance 100, novelty, news type, and dropping stock-gain/stock-loss headlines. They are unavailable, and the novelty filter conflicts with ADR-004.
- A cap on how many tickers one URL may carry. The headline-mention test subsumes it, and it also catches single-tag mismatches such as a Wyndham preview tagged to Choice Hotels.
- Dropping price-move headlines, as the paper does.

**Why:** Keep everything a reader would see. Remove only three kinds of rows:
- rows whose ticker–headline link is wrong;
- rows that are artifacts of data collection;
- securities outside the paper's universe.

Price-move headlines restate the price rather than report news. They are tagged so that they stay separable without being discarded.

**Still open:** the rules inside each step:
- how symbols that are no longer listed, or whose ticker was recycled, get a type and a name;
- the name-matching rule;
- the price-move patterns.

---

## ADR-012: `resolve_universe` uses a point-in-time security master from archived Nasdaq Trader directories

**Decided:**
- **Security master.** It combines the 79 Wayback snapshots of `nasdaqlisted.txt` and `otherlisted.txt` for 2013–2023 (`data/reference/wayback/`, with `manifest.tsv`) with today's two files in `data/reference/`.
- **Resolution.** Each (ticker, news date) resolves to the snapshot entry nearest in time, within at most 3 years. The gap is stored on every row as `listing_gap_years`. Unresolved rows are dropped and counted in the funnel.
- **Typing.** The security type comes from rules on the security name plus the ETF flag where a snapshot has one. The rules are extended as follows:
  - typos ("Commmon", "Commn", "Stcok") and "Common Share" count as common;
  - "Ordinary Share(s)", "Registered Shares" and "Subordinate Voting Shares" count as foreign ordinary shares;
  - "American Depository Shares" counts as an ADR, while other "Depository Shares" count as preferred;
  - Nasdaq test symbols are removed;
  - business development companies are treated as funds.
- **Kept.** Common stocks listed on NYSE, NYSE American or Nasdaq that have a FNSPID price file. Each kept row carries its point-in-time company name `company`, which is used later by `check_link` and the prompt.

**Alternatives:**
- Today's directories only: 49.6% of 2014–2023 ticker-rows type as common, 26.7% cannot be typed, and delisted firms drop out (survivorship).
- OpenFIGI: it resolves only tickers trading today; of 10 tested, only SNDK, and that returned the 2025 Sandisk.
- A 1-year maximum gap: it drops 62% of 2015 rows, because NYSE snapshots are missing for 2014–2016.
- CRSP share codes: no access.

**Why:** A ticker has to mean what it meant on the news date. Point-in-time snapshots resolve more than 99% of rows in every year. They also type 67.6% of rows as common, and they catch renames and recycled tickers (GE, SLB, XOM, SNDK) that today's list gets wrong.

**Known limitation:** Names cannot separate REITs (CRSP 18) from foreign-incorporated issuers whose listing reads "Common Stock" (CRSP 12). The universe is therefore somewhat wider than share codes 10/11 (`critiques.md` 4.17).

---

## ADR-013: Full runs on Google Colab A100; development on the Mac

**Decided:**
- Full scoring runs use Google Colab A100 runtimes.
- Compute credits are scarce, so every run is prepared before the session:
  - data is uploaded in advance;
  - a fast dry run comes first;
  - all outputs are saved by script, to Drive or as downloads;
  - the runtime shuts itself down once the saves are verified.
- Development, spikes and small samples run on the MacBook Air (M5).
- The Colab runbook is designed in a separate session and lives in `docs/colab.md`, with scripts under `colab/`.

**Alternatives:**
- The local RTX 4090: its location and access are not settled.
- The Mac only: about 30 headlines/s, so roughly 18–21 h per million headlines × 2 vintages, and 2–3× more for the context arm.
- API models: no budget.

**Why:** A100 throughput, and CUDA, which enables vLLM (the reason for choosing DatedGPT, ADR-001). Credits must not be spent finding bugs.

---

## ADR-014: `check_link` keeps a row only if its headline names the tagged firm

**Decided:** A row passes if either matcher succeeds.

- `match_ticker` accepts the ticker written as "(XOM)", "(NYSE: XOM)", "NASDAQ:AAPL" or "$AAPL", in any share-class spelling (BRK.B or BRK-B). A bare upper-case ticker also counts if it has 3 or more letters and the title is not all caps.
- `match_name` accepts the point-in-time company name, with legal suffixes removed, anywhere in the title. It also accepts the name's first word alone if that word:
  - has 4 or more letters,
  - starts fewer than 3 company names in the directory, and
  - is not on the generic-word list.

  A single-word name matches case-insensitively but must appear capitalized, so "Ringcentral" matches "RingCentral".

Each kept row records `link_by`: ticker, name, first_word, or bare_ticker. Titles that list 3 or more tickers are tagged `is_list_headline` but kept; results are shown with and without them.

**Alternatives:**
- Explicit tickers and full names only. This keeps 33.3% of common-stock rows instead of 41.8%, and misses headlines such as "Korn/Ferry beats …".
- Dropping list-style headlines.
- Trusting the ticker tag with no check.

**Why:** In a sample of 30,000 rows (`verified-facts.md` §3), 58% of common-stock rows carry headlines that never name the firm: roundups, stock lists, and stories about other firms. On inspection, first-word matches are almost always right. Bare-ticker matches are mostly list-style headlines; they are kept but tagged, following ADR-011's rule of tagging rather than dropping ambiguous categories.

---

## ADR-015: `drop_row_duplicates` removes only stored-twice rows; `tag_price_move` labels by kind

**Decided:**
- `drop_row_duplicates` keeps the first row of each (ticker, calendar date, URL). It removes 0.03–0.86% of ticker-rows per year.
- Reprints are kept:
  - the same title at a different URL (0.6–7.4% per year);
  - the same (ticker, URL) seen on two dates (0.01%).
- `tag_price_move` adds `price_move_kind`, one of `list`, `new_high_low`, `technical`, `single_move` or `none`. Patterns are tried in that order. Rows are never dropped for it.
- Results are reported on at least these comparison sets:
  - all kept rows;
  - kept rows without price-move headlines;
  - the price-move rows split by `price_move_kind`;
  - the same three sets for `is_list_headline` (ADR-014).
- `funnel_report` records the rows left after every step, by year, together with the tag counts.

**Alternatives:**
- De-duplicating on (ticker, date, title). This would delete genuine reprints, which ADR-004 forbids.
- A yes/no price-move flag.
- Dropping price-move headlines, as the paper does with RavenPack's stock-gain / stock-loss categories.

**Why:** Only a row that stores the same document twice is a data artifact. Price-move headlines restate the price rather than report news; keeping them tagged by kind lets the report show how much of any result they carry. In the 30,000-row sample they make up 7.6% of rows that pass `check_link`, and all 20 of 20 sampled tags were correct. With this entry the `news_filter` design is complete (ADR-011, ADR-012, ADR-014, ADR-015).

---

## ADR-016: Context-arm mechanics: relevance measure, candidate pool, duplicates, "first 5"

**Status:** Settled on 2026-12-05 by the amendments below; OPEN until then.

**Problem:** ADR-005 fixes the principle: relevance-selected earlier news of the same year, top 5 or first 5, scored with vintage y−1. The mechanics are still open.

**Options and open points:**
- **Relevance measure.** It can be lexical (TF-IDF or BM25 fitted only on the pool) or use DatedGPT y−1's own representations. Either way it must not carry knowledge from after year y−1.
- **Same-day items.** FNSPID has dates only, so the order within a day is unknown. The default is a pool of items dated before the news day.
- **"First 5 to emerge."** This needs a relevance threshold that decides which items count as relevant.
- **Duplicates in the pool.** Suggested from the Colab-design side chat, 2026-12-01, and passed on at the user's request.
  - Reprints kept as rows under ADR-004 can fill several of the five slots with the same story.
  - A reader would recognise the later copies as already seen.
  - The suggestion is to de-duplicate the candidate pool by content (normalized headline, and URL) before ranking.
  - Rows in the headline table stay intact, so ADR-004 is unaffected.
  - Claude agrees with this in principle. The Colab seam already scores each unique prompt once (`prompt_key`).

**Revisit when:** ADR-010 is settled and the context arm is designed.

**Amendment (2026-12-02):** The ADR-005 amendment of the same day settles three points listed here:
- the relevance measure: BM25 over headline text, with statistics from the pool only;
- the candidate pool: a rolling 92-day window across all firms, which replaces "earlier news of the same year";
- same-day items: excluded.

Still open here: the "first 5" threshold and de-duplication of the pool.

**Amendment (2026-12-05, user): the pool is de-duplicated, the item's own text is excluded, and 20 candidates are kept.**
- **One pool entry per normalized text.** Headlines are compared as lower-case letter/digit tokens, so case and punctuation do not matter. The pool keeps the earliest copy of each text in the window (by date, then `row_id`). IDF and the average headline length come from this de-duplicated pool.
  - Measured on the pools of the 1st of each month, 2014–2023: 30,639 items on average, of which 11.9% (6.6–20.5% by month) repeat an earlier text. About 1,541 texts per pool appear under two or more tickers.
  - Without it, one reprinted story could take several of the five slots.
  - URLs add nothing: rows that share a URL always share the normalized headline.
  - Rows in the headline table are untouched (ADR-004).
- **A candidate with the item's own text is excluded.** 3.7% of items have an identical earlier copy in their pool. It would always rank first and adds nothing beyond the headline itself, so the arm would measure repetition rather than context.
- **The top 20 candidates per item are kept, with date and score,** so the "first 5" rule can be chosen from text checks without ranking again.
- **BM25 details.** k1 = 1.2 and b = 0.75 are the usual defaults; headlines are short and of similar length, so they barely move the ranking. IDF is ln(1 + (N − n + 0.5)/(n + 0.5)), which is never negative, so a shared word never lowers a score. Each query word counts once. Equal scores go to the earlier candidate.

Still open here: the rule, top 5 by score or the first 5 above a threshold, and that threshold.

**Amendment (2026-12-05, user): the pool stays across all firms.** The first full run (`verified-facts.md` §6) found that only 29.4% of top-5 candidates concern the item's firm. Another 19.8% are other firms' headlines of the same template ("ABM Industries Enters Oversold Territory" → "Hasbro Enters Oversold Territory"), and BM25 scores do not separate them from related candidates. Restricting candidates to the item's own firm, by ticker tag, was proposed and rejected. It would also drop related news of other firms, such as Novavax's Ebola vaccine trial as context for Merck's Ebola vaccine headline.
**Amendment (2026-12-05, user): the five context items are the top 5 by score, with no threshold.** "The first 5 relevant items to emerge" needs a threshold that separates related candidates from unrelated ones, and BM25 scores do not separate them (`verified-facts.md` §6):
- template matches score 22–35 in the examples there;
- the related Ebola candidate scores 29.4;
- the median scores at ranks 1 and 5 are 27.5 and 21.8.

1,224,844 items get five context items, 18 get one to four, and one gets none. Template matches stay in. The precondition in ADR-005 tests whether they derail the model, using each item's actual five.

---

## ADR-017: Bare directory names count as common stock unless they look foreign or name a REIT, partnership or trust

**Decided (2026-12-05):** This refines ADR-012's last typing rule, which sent every name without a share description to "other" (`cleaning-standard.md` §3.1, rule 11).
- **The problem.** Some NYSE common stocks appear in every snapshot under a bare company name ("AT&T Inc.", "Visa Inc.", "Foot Locker, Inc."). Under ADR-012 they were excluded.
- **Not a bare name.** A name that still describes a security or a fund keeps a non-common type:
  - ETN families, "Portfolio", "Index", "Tracking Stock" → fund;
  - "%", "due", "Series", "Securities", "Certificates", "Shares", "Pfd", "Nt", "ZONES", "Authority" → other.
- **REIT, partnership or trust.** A bare name with "REIT", "L.P."/"LP" or "Trust" is excluded.
- **Looks foreign.** A bare name with a foreign legal form after its first word (Ltd., Limited, plc, S.A., N.V., AG, ASA, S.p.A., PJSC, Tbk …) or a country tag ("(Canada)") is excluded as foreign.
- **Otherwise common.** Every other bare name is common stock.
- **Small fixes made at the same time:**
  - "ETNs" in the plural counts as a fund;
  - "GDR" counts as an ADR;
  - "Registered Share" in the singular counts as foreign ordinary shares.
- **Name cleaning.** Bare names carry tags after the company name ("New", "W/I", "Common", "Cmn Stk", "(DE)", "(REIT)"), and some repeat the name ("Rosetta Stone Rosetta Stone, Inc."). `core_name` strips the tags and the repeat, so `check_link` can match the name.

**Alternatives:**
- Keep ADR-012's rule. It drops AT&T, Visa and about 90 other firms with news, for no economic reason.
- Type every bare name as common, foreign ones included. That would add ADRs listed under a bare name (Taiwan Semiconductor, Total, Equinor).

**Why:** A listing with only a company name is, in most cases, the issuer's ordinary common stock. The markers excluded here are the ones a name can still show: the issuer is foreign, or it is a REIT, partnership or trust.

**Known limitation:**
- A name cannot reveal every foreign issuer, REIT or closed-end fund. Examples are Franco-Nevada, Orange (an ADR), Two Harbors and Saratoga Investment (`critiques.md` 4.17).
- Rule 10 still keeps "Common Stock" names that carry a foreign legal form or "REIT" (Schlumberger N.V., Novartis AG). Rule 11 excludes the same markers. Whether to apply them to all names is open.

**Amendment (2026-12-05, user): the markers apply to every name.**
- **The rule.** Every name typed common is now checked for the foreign marker (a legal form or a country tag) and for the REIT and L.P. markers, including names that say "Common Stock".
- **Exceptions.**
  - "Trust" stays bare-only, because in "Common Stock" names it also marks banks such as Northern Trust.
  - A "(DE)" tag marks a Delaware issuer and overrides the foreign marker.
  - "Limited Liability" and "Limited Voting" are not legal forms.
- **Effect.** 62,720 fewer headlines in 2014–2023, leaving 1,208,784.
  - Most are ADRs listed as "Common Stock" (Novartis AG, GlaxoSmithKline PLC) and foreign-incorporated issuers (Schlumberger N.V., Marvell Technology Group Ltd.).
  - The rest are REITs and partnerships that name themselves (American Tower (REIT), Enterprise Products Partners L.P.).
- **Why.** The paper's universe is CRSP share codes 10/11, which leave out ADRs, foreign-incorporated issuers, REITs and partnerships. With the markers applied everywhere, our universe is closer to that, and a name gets the same type whether or not it says "Common Stock".
- **Known limitation.**
  - About 3,000 excluded rows belong to US issuers whose legal name ends in "Ltd." (G-III Apparel Group, Steven Madden, Vector Group, Trimble Navigation).
  - REITs named "… Trust" whose listing says "Common Stock" stay in the sample.

---

## ADR-018: Firms without a FNSPID price file are dropped, and the bias is reported

**Decided (2026-12-05, user):**
- **The gap.** 1,422 common-stock tickers with news have no FNSPID price file. That is about 400,000 universe rows. Most of these firms are delisted (YHOO, TWX, AET), but some large firms are still listed (VZ, SNAP, SPG).
- **The decision.** These firms are dropped. No other price source is added.
- **Reporting.** The report states the bias openly as a limitation.

**Alternatives:**
- IBKR: it has no delisted stocks.
- Stooq or Tiingo: coverage of delisted names would have to be tested first.
- WRDS/CRSP through the university library: access is uncertain.

**Why:** The bias is real: the sample leans toward survivors, and the gap also removes some firms for no economic reason. It is acceptable next to the size of the remaining sample (`verified-facts.md` §3).

**Amendment (2026-12-05): files that end early.**
- **What happens.** Many price files stop before the end of the data although the firm kept trading. 2,351 files end on 2020-07-02, among them those of 639 headline tickers (SBUX, MMM, PM).
- **The rule.** The same policy applies: a headline whose next session has no price gets no return. It is counted, never filled (ADR-019).
- **Size.** In 2014–2023 this affects 14,193 (ticker, date) pairs, 1.9% of all pairs (`verified-facts.md` §3).

**Amendment (2026-12-05, user): fill missing prices from IBKR.** This replaces "no other price source is added".
- **Why.** The gaps had grown large enough to affect the experiments (`critiques.md` 4.19).
- **What.** For 2,057 common-stock tickers whose news lacks FNSPID prices, daily bars came from the IBKR API (TRADES, regular hours, 2013–2023; `scripts/ibkr_fetch_daily.py`, `data/ibkr/`).
  - Adjustment does not matter: a return uses one session's open and close.
  - A ticker is used only if IBKR's company name matches our point-in-time name. IBKR resolves today's holder of a symbol; for example, ABX now returns Abacus, not Barrick Gold.
  - **Tolerated (user):** matching only first words accepts five other firms, of which only AMBR overlaps its news (34 returns priced from Amber International), and rejects some renamed or differently punctuated ones (WEC, VOYA, Macy's, J.M. Smucker).
  - **OTC contracts are excluded (user, after a first run that accepted them).** The contract's primary exchange must be a US stock exchange (`scripts/ibkr_accept.py`). For a firm that left its exchange, today's contract is its OTC (PINK) listing, and the bars run on into OTC trading after the delisting. For example, SBNY's bar of 2023-07-31 opens at $0.0003 and closes at $0.05. OTC trading is outside the universe of exchange-listed common stock (ADR-011). The rule drops 48 tickers and 1,464 returns, 0.2% of all pairs. The alternative, cutting each OTC history at its delisting date, would need a delisting date for every contract.
- **How.** FNSPID rows win, and IBKR only adds the sessions FNSPID lacks. Each return row records its `price_source` (ADR-019 amendment).
- **Result.** 413 tickers were accepted. Kept headlines in 2014–2023 rise from 1,208,784 to 1,224,863, and tickers from 3,312 to 3,380. Pairs without a price fall from 21,241 to 9,036 (`verified-facts.md` §3).
- **Still missing.** IBKR resolves only symbols that trade today. 1,406 tickers could not be resolved at all, and delisted firms that still trade OTC are excluded by the rule above. That survivorship gap stays (`critiques.md` 4.12c).

---

## ADR-019: `return_join` takes the next session's open-to-close return from FNSPID prices, with tags instead of drops

**Decided (2026-12-05, user):**
- **Window.** A headline dated d gets the return from the open to the close of the first trading session strictly after d (ADR-006). News from weekends and holidays rolls to the next session.
- **Calendar.** Trading sessions are the dates in SPY's price file. For 2014–2023 they match the NYSE calendar.
- **Prices.** The return uses the session's `open` and `close`. Both are split-adjusted on one basis, so a split cannot distort a session's return. `adj close` is never used: paired with `open`, it would count dividends as losses.
- **Market.** SPY's open-to-close return in the same session is stored on every row. Whether to market-adjust is decided at presentation (ADR-006).
- **Tags, not drops.**
  - `price_status` records whether the session has a usable price:
    - `no_price`: no row for that session (halted, delisted, or a gap in the file);
    - `no_trade`: zero volume;
    - `bad_price`: open or close ≤ 0.
  - Only `ok` rows carry a return.
  - `low_price` (open below $5) and `extreme_move` (|return| above 50%) are tagged on `ok` rows.
- **Output.** One row per (ticker, news date), `returns_<span>.parquet`, joined to scores on (ticker, date).

**Alternatives:**
- An exchange-calendar package instead of SPY's dates. That adds a dependency, and SPY's dates already match the calendar.
- Dropping low-price or extreme-move rows. They are tagged instead, as ADR-011 does for headlines.
- Filling missing prices from another source. ADR-018 rules this out.

**Why:** The window is fixed by ADR-006, and this is the most direct way to measure it with the data we have. Tags keep every row visible, so results can be shown with and without each group.

**Amendment (2026-12-05): IBKR prices fill the gaps (ADR-018 amendment).** With `--fill data/ibkr`, `return_join` adds IBKR bars for the sessions FNSPID lacks. FNSPID rows win, and every `ok` row records `price_source` (`fnspid` or `ibkr`). The alternative above, "ADR-018 rules this out", no longer holds.
