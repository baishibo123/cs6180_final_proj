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

**Amendment (2026-12-05, user): a third vintage, y, for each news year.**
- **Decided.** News of year y is scored by three vintages: y−1 (lookahead-free), y (knows year y) and 2024 (knows every year). Only the vintage changes between the three. The main bundle is `e263bf28b39afbd4` (`verified-facts.md` §5), which replaces `53423332cdb8e09d`. The context arm keeps vintage y−1 only.
- **Why.** Vintage y stands for one explicit hypothesis: a model whose training data ends with year y gives that most recent year the most weight. Against y−1 it adds only that year. Vintage 2024 adds up to eleven years, and a different number for every news year: eleven for 2014 news, two for 2023.
- **Cost.** 201.3M tokens against 134.3M: about 0.85 h and 11 CU in fp16 against 0.6 h and 8 CU, at the measured speed (ADR-010).
- **Alternatives.**
  - Every vintage for every year: 120 cells and 793.6M tokens, laid out by v − y. Rejected as harder to interpret.
  - Keep two vintages.
- **Known limitation (tolerated).** The step from y−1 to y also adds a year of training data, which this design does not separate from knowing year y.

**Amendment (2026-12-06, user): the input-side test is a difference in differences of title log-likelihoods, run on the Mac.**
- **Measure.** The mean per-token negative log-likelihood (NLL) of a raw FNSPID title under a vintage, after BOS and without the chat template; lower means more familiar. Computed in fp32 on the Mac.
- **Sample.** 2,000 distinct titles per year, drawn with a fixed seed from the kept rows of 2013 (October to December) to 2023. Every vintage scores the same titles, so the comparisons are paired.
- **Cells.** Vintage v from 2013 to 2023 scores the samples of years v−1, v and v+1 that exist, and vintage 2024 scores every year: 84,000 passes.
- **Statistic.** With NLL_v(Y) the mean NLL of year Y's sample under vintage v, for each news year y:

  Δ_y = [NLL_{y−1}(y) − NLL_y(y)] − [NLL_{y−1}(y−1) − NLL_y(y−1)]

  The first bracket is how much more familiar year y's titles become from vintage y−1 to vintage y. The second is the same step on year y−1's titles, which both vintages could see, so it carries only the general change. Δ_y is the familiarity specific to year y; Δ^2024_y puts vintage 2024 in place of y. Both are reported per year and on average, with 95% intervals from a bootstrap over titles. The same passes give the NLL of each title's second half given its first half: verbatim memory of titles would show as a larger drop there.
- **Dropped from the plan above.**
  - The completion probe, a greedy completion of a title's second half. It is slow, and its exact-match rate stays near zero unless whole titles were memorized; the second-half NLL measures the same thing continuously.
  - The M1 proposal's direct probe, asking whether a stock rose on a date. It tests recall of outcomes apart from any headline, while the three-vintage return contrast already tests whether knowing year y helps prediction.
- **Why.** The return side cannot separate knowing year y from the general change between vintages (the limitation above); the input side can, because both vintages could see year y−1's titles. On the Mac it needs no change to the Colab job and no second G4 queue; it does need vintages 2014–2024 downloaded, about 30 GB, pinned in `VINTAGE_PINS` and checked by SHA256.

---

## ADR-003: Score headlines from label log-probabilities; their meaning is deferred

**Decided:** Every run scores a headline from the model's log-probabilities over the answer labels, giving a continuous score; generated text is not parsed. The project first quantifies this score. What it represents (confidence, calibration, uncertainty) is deliberately left undefined.

**Alternatives:**
- Parse the generated YES / NO / UNKNOWN answer, as the paper does.
- Treat per-headline probabilities as confidence and study their calibration (proposed during design; rejected for now).

**Why:** Discrete answers from small models collapse to one side. In the paper's Table 5, the short leg averages 0 stocks for Llama2-7b and 6 for GPT-3.5. Local inference exposes the full next-token distribution. The user wants the quantity first. What it can be used for, and what it stands for, should become clear from the data rather than be assumed up front.

**Amendment (2026-12-06, user): the score is s = q_good − q_bad.** Fixed from the label distributions of both runs, before any return was joined (ADR-021, `verified-facts.md` §11–§12).
- **Decided.**
  - A headline's score is s = q_good − q_bad, where q are the probabilities of good, bad and neutral, renormalized to sum to 1.
  - A firm-session's signal is the mean of s over its headlines (ADR-021).
  - Good and Bad, capitalized, stay diagnostics.
  - The same score serves the main bundle and the context arm.
- **Alternatives.**
  - The log-odds lp_good − lp_bad.
  - p_good − p_bad, without renormalizing. It orders rows almost as s does, since in every (route, news year) cell the three labels hold at least 0.990 of the probability for 90% of rows.
  - The answer label as −1, 0 or +1. It is not continuous.
  - s, with the log-odds as a described second view. The log-odds ignores neutral, so it is not an equally valid reading of the model's answer, and two scores would leave the reader unsure which one to believe.
- **Why.**
  - **Neutral belongs in the middle.** The prompt offers neutral for news with no direction. s keeps an answer that leans to neutral near the middle, since |s| ≤ 1 − q_neutral; the log-odds ignores neutral. This matters most where the model answers neutral most:
    - Under the log-odds, decile 1 of route y−1 gains firm-sessions with a median q_neutral of 0.40, which s leaves out of it.
    - Firm-sessions answered neutral in every headline land in decile 1 or 10 about twice as often under the log-odds: 2.6% against 1.1% on route y−1, and 7.8–9.4% against 4.4–6.0% in the context arms, where such firm-sessions are 58–67% of the total.
  - **No headline outweighs another in the mean.** s is bounded. The log-odds runs from about −11 to +13 (1st to 99th percentile), and it reverses the sign of the mean in 12.7% of the firm-sessions that hold both a good and a bad answer.
  - **Numerics do not decide.** fp16 moves neither ordering on the golden prompts: the top and bottom 10% stay in place under both formulas.
- **Recorded.** The choice matters:
  - In every route and arm, it moves 57–60% of firm-sessions to another decile, and 29–32% of decile 10 under s is not in decile 10 under the log-odds.
  - On the main bundle's three routes, the two formulas have a mean within-session rank correlation of 0.90.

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

**Amendment (2026-12-06, user): the core figure ranks firms within each session.**
- **Decided.** For each vintage (y−1, y and 2024) and each session that holds at least 50 firm-sessions with a usable return:
  - the session's firm-sessions are ranked by their mean score (ADR-021) and split into deciles, 1 for the worst news and 10 for the best;
  - each decile's mean excess return over SPY's same-session return is taken.

  Each decile is then averaged over sessions, every session weighing the same.
  - Panel A: the ten decile averages, one curve per vintage.
  - Panel B: the daily spread, decile 10 minus decile 1, as its mean and as its cumulative sum over 2014–2023, one line per vintage.
- **Why.**
  - Ranking within a session compares firms on the same trading day, so the day's market swing stays out of the differences between deciles. Across sessions, the mean excess return of all firm-sessions moves with a standard deviation of 56 bp (`verified-facts.md` §9).
  - Each vintage is ranked on its own scores, so the figure compares ordering, not calibration. A monotone change of the score leaves the deciles as they are, so the formula of ADR-003 matters only where it reorders firms.
  - Ten groups show the shape, such as a signal carried only by the worst news. In 95% of sessions each decile holds at least 13 firm-sessions. Random deciles place a decile's average within a standard error of 1.65 bp, and the spread within 1.82 bp (`verified-facts.md` §9).
  - Each session weighs the same, because a session is one cross-section, the level at which significance is judged.
  - Subtracting SPY moves every decile of a session by the same amount. It changes levels only and leaves the spread untouched, and it shows whether good-news firms beat the market, not only each other.
- **Alternatives.**
  - Fixed score thresholds, or the argmax label (good, neutral, bad). Both depend on calibration, which can differ between vintages, and group sizes change from day to day.
  - Ranking within a year. Market swings then enter the groups, and busy days weigh more.
  - Quintiles. They are steadier but hide the shape.
- **Left out.** The seven sessions with fewer than 50 firm-sessions, 2023-12-19 to 2023-12-28, hold one firm-session each.
- **Still to decide:** significance, views without `low_price` and `extreme_move` firm-sessions, splits by year and month, the comparison sets (ADR-015), and the context arm's figure.

**Amendment (2026-12-06, user): six contrasts are tests; everything else is described with intervals.**
- **The tests,** fixed before any return is joined. Each is the mean over sessions of the daily spread, decile 10 minus decile 1, or of a difference of two spreads taken within each session:
  1. the spread of vintage y−1 (H1);
  2. the spread of vintage y minus that of y−1;
  3. the spread of vintage 2024 minus that of y−1;
  4. ctx_top5 minus ctx_placebo;
  5. ctx_top5 minus ctx_none;
  6. ctx_placebo minus ctx_none.

  Each answers its own question, so no correction for multiple tests is made; the report says that six were fixed in advance. Decile curves, splits, comparison sets and tail views are described with intervals and are not counted as tests.
- **Intervals.** Every average in the figures gets a 95% interval from a bootstrap over sessions that resamples blocks of 21 consecutive sessions, 2,000 times, with a fixed seed. A paired contrast is differenced within each session first, so the bootstrap keeps the pairing. A test holds when its interval excludes zero.
- **Why.**
  - The session is the unit throughout (the constraints above, ADR-021); no firm-session is treated as independent.
  - Blocks keep short-run persistence between neighbouring sessions, such as news about one firm over several days, which a formula for independent sessions would ignore.
  - The bootstrap gives an interval for any statistic without assuming a distribution, and returns have fat tails (`verified-facts.md` §9).
  - The block length is fixed now, so it is not tuned on results.
  - Scale: random spreads have a standard error of 1.82 bp, so an interval's half-width is about 3.6 bp.
- **Alternatives.**
  - A t-statistic over sessions. It assumes independent sessions, and it agrees with the bootstrap when there is no persistence.
  - A within-session permutation of the scores. It is exact for "no relation within sessions" but answers only test 1.
  - A regression with clustered errors, which this ADR does not make the presentation.

**Amendment (2026-12-06, user): splits by year and by calendar month, with their reading fixed in advance.**
- **Decided.** Both splits group sessions, so every session keeps all its firm-sessions and its deciles.
  - Panel C, by year (2014–2023): the spread of each vintage, and the two gaps y − (y−1) and 2024 − (y−1).
  - Panel D, by the session's calendar month (January to December, ten years pooled): the same two gaps.
  - Their intervals come from the same 2,000 resamples as the tests, since every resampled session keeps its date. The splits are described and are not tests.
  - Precision: a year holds about 250 sessions and a calendar month about 210, so a spread has a standard error of about 5.8 bp by year and 6.3 bp by month. Only large patterns can show.
- **Reading, fixed before any return is joined.**
  - *2024 − (y−1) by year.* Vintages 2024 and y−1 each train from scratch on about 100B tokens, from crawls up to their own year (`verified-facts.md` §1). The difference in crawl years shrinks from eleven (2014 news) to two (2023 news). A gap that comes mainly from the general capability of the larger pool should shrink over the years; a gap that comes from knowing year y should not depend on how many years apart the vintages are.
  - *y − (y−1) by month.* Vintage y holds only pages crawled in year y, so the later a story appears in the year, the less of its aftermath can have entered vintage y. A gap that shrinks through the year comes from what followed the news. A flat gap fits the hypothesis behind vintage y (ADR-002 amendment): the model weighs the most recent year as a whole, not the aftermath of particular events.
  - *2024 − (y−1) by month* is the control. Vintage 2024 holds the aftermath of every month's news (of 2023 news, most of it), so this gap should be flat across months.
- **Alternatives.**
  - No splits. Changes over time and both readings would stay hidden.
  - Splitting by the news month instead of the session month. The session is mostly the next day, so the two nearly agree, and the session is the unit (ADR-021).
  - Making the month pattern a seventh test. Its reading depends on when pages were crawled, which is not known precisely, so it stays descriptive.

**Amendment (2026-12-06, user): comparison sets, tails and the context arm's figure.** Each set takes the layout its size allows (`verified-facts.md` §9):
- **Large sets:** without price-move headlines, without list headlines, and without `low_price` or `extreme_move` firm-sessions. Each keeps at least 50 firm-sessions in every session, so it uses the deciles of the core figure. A table gives the six tests for every set, and small multiples give each set's Panel A.
- **Small sets:** price-move headlines only, and list headlines only, about 33 firm-sessions per session. Each session is split at its median score into two halves, in the sessions with at least 10 firm-sessions (96–99% of them), and the half-spread of each vintage is described. It is coarser than the decile spread, so it is compared only between vintages within its set.
- **Price-move kinds:** 4 to 17 firm-sessions per session, too few to split any session. Instead, the share of each kind, and of list headlines, among the headlines of deciles 1 and 10 of the core figure is set against its share overall. A signal carried by price-move headlines would show as kinds crowding the extreme deciles and as a smaller spread without them.
- **Tails** are handled by the `low_price` and `extreme_move` tags of ADR-019, as the large set above. Returns are not winsorized: winsorizing changes real returns, and at 0.012% of firm-sessions a single move of ±60% adds about 0.08 bp to an average over 2,500 sessions.
- **The context arm's figure** repeats Panels A and B at vintage y−1, with ctx_none, ctx_top5 and ctx_placebo as the curves, and carries tests 4–6; the large sets give tests 4–6 as well. Its ctx_none uses layout B, so it is not compared with the core figure's y−1 curve (ADR-005).
- **Alternatives.**
  - Deciles in the small sets with at least 10 firm-sessions per session: one to three firms per decile, mostly noise.
  - Pooling sessions into weeks before ranking: market swings of different days would enter the groups.
  - Spreads for each price-move kind: most sessions cannot form two groups.

---

## ADR-007: Keep the Loughran–McDonald dictionary baseline

**Decided:** The Loughran–McDonald dictionary score stays as a non-LLM baseline.

**Alternatives:** No non-LLM baseline.

**Why:** A fixed word list carries no knowledge of sample-period outcomes, so it costs almost nothing and gives a reference point for the LLM scores. Pin the dictionary version used.

**Amendment (2026-12-06, user): the word lists as they stood at the end of 2013.**
- **Decided.**
  - **Source.** `Loughran-McDonald_MasterDictionary_1993-2025.csv` from SRAF (University of Notre Dame), updated March 2026 and downloaded on 2026-12-06. It is 9,093,460 bytes, with SHA256 `e2d1328682bab7d2187684fb9f5420bb730401c9eefc00daf835edd203f4859d`. The file stays under `data/lm/` and is never committed: the lists are free for academic research, and redistribution is not addressed.
  - **Rule.** A word is on a list when its flag is a year of 2013 or earlier, or a removal year after 2013. Words added after 2013 are left out.
- **Alternatives.**
  - The current lists, with every word added up to 2025.
  - For each news year y, the lists as of year y−1, mirroring vintage y−1.
- **Why.**
  - The baseline is the study's reference that cannot suffer from look-ahead bias (proposal §3). Words added after 2013 entered the lists in updates made during or after the sample period, so the current lists are not free of it by construction. Leaving those words out costs nothing.
  - One fixed list is one rule for every year. Lists that change by year would let a difference between years come from the list rather than the news.
- **What the rule changes** (`verified-facts.md` §13).
  - It leaves out 26 negative words added in 2014, such as CYBERATTACK and MISPRICING.
  - It keeps 17 words removed in 2020, such as GREAT, CRITICAL and LATE.
  - The end-2013 lists hold 354 positive and 2,329 negative words.
- **Known limitation, tolerated.** A removed word shows only its removal year. The 17 words removed in 2020 are assumed to have been on the lists by 2013. Every other flagged word was added in 2009, 2011, 2012 or 2014.

**Amendment (2026-12-06, user): tone per headline, three groups per session, and the LLM compared at matched breadth.** Fixed before any return is joined, from the coverage in `verified-facts.md` §13.
- **Decided.**
  - **Headline score.** tone = (P − N) / (P + N), where P and N count the headline's words on the end-2013 positive and negative lists. Words are runs of letters A–Z after upper-casing. A headline with neither scores 0. There is no negation handling, and no word is added to or removed from the lists.
  - **Firm-session signal.** The mean tone over its headlines (ADR-021).
  - **Groups.** In each session of the core figure, firm-sessions are split by the sign of their tone: negative, none and positive.
  - **LM spread.** In each session, the mean excess return over SPY of the positive group minus that of the negative group. It is averaged over sessions, every session weighing the same.
  - **LLM at matched breadth.** In each session, take n_neg and n_pos, the session's LM group sizes. The LLM side is the n_neg lowest and the n_pos highest firm-sessions by the vintage y−1 score s.
    - Its spread is taken the same way.
    - LLM − LM is differenced within each session.
  - **Intervals.** The block bootstrap of ADR-006, with the pairing kept within sessions. These are described views, not tests.
  - **Scope.** The full set and the full period. One table gives, each with a 95% interval:
    - the three LM group means;
    - the LM spread;
    - the matched LLM spread;
    - their difference.
- **Alternatives.**
  - **Deciles with ties broken at random.** In a median session 73% of firm-sessions score 0, and in 30% of sessions the negative group is under a tenth. Deciles 1 and 10 would fill with zero-tone firm-sessions picked by the tie-break.
  - **(P − N) / words.** A word in a long headline would count for less than one in a short headline, a length effect unrelated to direction.
  - **P − N.** It is unbounded, so in the mean one headline with several list words outweighs the others.
  - **The LLM's decile spread against the LM's group spread.** The groups differ in size, with LM's median at 13% against 10%, and they vary by session, so the two would not compare like with like.
  - **Negation handling.** It would touch 0.56% of positive matches.
  - **Editing the lists for headline language**, such as BREAKS, DISCLOSED or DESPITE. A list tuned on this sample would be neither fixed nor free of look-ahead.
- **Why.**
  - **What the baseline asks.** It asks how much of the LLM's spread a fixed word list delivers. For most firm-sessions the list can say only negative, nothing or positive, so its spread is positive minus negative.
  - **Equal breadth.** The same number of firm-sessions on each side in each session makes LLM − LM a comparison of which firms each method picks, not of how many.
  - **Vintage y−1.** The dictionary is free of look-ahead. Comparing it with a model that may know the year would mix two questions.
- **Tolerated.** Every session holds at least 2 firm-sessions on each side, but 19 sessions hold fewer than 5 on one side. They keep their equal weight.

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

**Amendment (2026-12-05, user): masking stays out of the first G4 run.** The run scores the main bundle `e263bf28b39afbd4` and the context arm only. A later masked run must also score its unmasked baseline in the same session (ADR-020). In fp16 each of the two costs about 0.85 h and 11 CU at the three vintages of ADR-002.

---

## ADR-010: Prompt, label set and numerics for scoring

**Status:** Settled on 2026-12-05 by the amendments below; OPEN until then. The provisional default was the DatedGPT paper's prompt with labels good / bad / neutral, scored from first-token probabilities in bf16, with a fixed length-sorted batch layout.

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

**Amendment (2026-12-05, user): numerics are fp16, decided from the G4 measurements.** The first measurement session (`colab.md` §4) scored the 2,000-prompt golden unit on G4 in each dtype, against the Mac fp32 reference, before it stopped at the upload test:

| dtype | golden, max difference | layout, max difference | tokens/s at 8,192-token batches |
|---|---|---|---|
| fp32 | 5.3e-05 in log-probability | 5.0e-05 | 21,772 |
| bf16 | 0.050 in probability | 0.061 | 100,911 |
| fp16 | 0.0061 in probability | 0.0081 | 100,356 |

- **Decided.** Both bundles, the main bundle and the context arm's, are scored in fp16. They run in the same G4 session, which also runs the checks the separate measurement session would have run (`colab.md`).
- **Alternatives.**
  - fp32: exact to 5e-05, but 4.6 times slower. Both bundles in one session would take about 9.1 h and 112 CU, against 2.4 h and 30 CU in fp16 (measured speed, the fixed costs in `colab.md`, 12.35 CU/h).
  - bf16, the provisional default: no faster than fp16, with about eight times its noise.
- **Why.**
  - The smallest effect the study reads is the context arm's. Added text moves the precondition's s = q_good − q_bad by 0.108 on average, and the item's own context by 0.142 (layout B, `verified-facts.md` §7). At its worst, fp16 moves a label probability by 0.008, so s by at most about 0.016: a seventh of the smaller effect. The score itself stays open (ADR-003).
  - bf16's worst case, 0.061 in a label probability and up to about 0.12 in s, is as large as that effect.
  - fp32's extra precision would change no contrast. It would cost almost four times as much and keep the session almost four times as long, and a lost session restarts from zero (ADR-020).
- **Known limitation (tolerated).** The golden unit holds vintage-2013 prompts only; on the other vintages fp16 is guarded only by the check that every output is finite.

**Amendment (2026-12-05, user): prompts with a non-finite fp16 value are dropped.**
- **Decided.** If fp16 gives a value that is not finite for a prompt, the job leaves that prompt out and records it. On the Mac, every row that has a dropped prompt in any of its routes is dropped from all routes of its bundle, every vintage and every arm, so each contrast still compares the same rows. Dropped prompts and rows are counted and reported.
- **Guard.** If the dropped prompts exceed 0.1% of a bundle's requests, the bundle stops instead and the choice returns to the user. That many drops would point to a systematic failure, and dropping would then remove a systematic part of the sample.
- **Alternatives.**
  - Rescore the whole bundle from the start in fp32, as a new run: about 2.9 h and 35 CU for the main bundle, and 7.1 h and 88 CU for the context arm, which might not fit the rest of the session.
  - Rescore only the affected prompts in fp32, which would mix numerics inside a contrast.
- **Why.** fp16 gave only finite values on the 2,000 golden prompts and on the sweep units (`colab.md` §4), so drops should be rare. Dropping them keeps the run in one session at no extra cost.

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

**Amendment (2026-12-05, user): G4, driven by the Colab CLI; Drive through its API; HF transformers.** Designed in `colab.md` §1–§7.
- **GPU: G4** (RTX PRO 6000 Blackwell Server Edition, 96 GB), one session at a time. Throughput comes from larger batches, not parallel sessions. What to do when no G4 can be had is decided with the numerics (ADR-010).
- **Control: the Colab CLI** (`google-colab-cli`, version pinned), with the web UI as a fallback that runs the same job file. Success is read from the outputs on Drive: release 0.8.0 exits 0 even when the job raises.
- **Storage: the Drive API; Drive is never mounted.** Each output is confirmed by the checksum Drive reports before its local copy is deleted.
- **Engine: HF transformers from the Colab image; no vLLM.**
- **Unattended by default.** After the Drive sign-in at the start, a run needs nobody. The job releases the runtime itself, after a failure too, with no grace period; a reaper process on the VM and a backstop on the Mac release a hung or dead one.
- **One held session for the measurement and every bundle (2026-12-06, user).** One allocation and one sign-in serve every step; each step attaches to the held runtime, and a finished or failed step waits in its cell for the next one. When someone watches, a failed step keeps the runtime for a fix and a rerun in the same session (`colab.md` §6).

**Why:**
- **G4.** By projection from datasheet peaks and a third-party rate table (`colab.md` Appendix A), it costs about as much per token as L4 and the A100 in bf16, and in fp32 about 1.3× L4 and a quarter of the A100 or less. It is about four times faster than L4 or more, so a run fits in one session (ADR-020) in every dtype, and its 96 GB holds large batches. With ADR-010 then open between fp32, bf16 and fp16, G4 kept all three affordable. The measurement (`colab.md` §4) replaced these projections: about 21,800 tokens/s in fp32 and 100,000 in bf16 and fp16. The rate itself was 12.35 CU/h on 2026-12-05, 42 % above the table's (`colab.md` A38).
- **One held session.** Getting a G4 took from half an hour to hours on 2026-12-05 and 2026-12-06, and each allocation needs someone for the sign-in; a held runtime costs its idle minutes, which is less than another queue.
- **CLI.** It runs a versioned local file on the runtime's kernel and reads the compute-unit balance and rate; the browser is needed only to sign in. `colab auth` hangs in releases 0.8.0 and 0.8.1, so launch signs the runtime in with a cell of its own (`colab.md` §6, A36).
- **Drive API.** The mount cannot confirm one file: only a flush of everything confirms, and the flush ends the mount. Inside `colab exec`, `drive.mount()` cannot get its consent answered.
- **HF, not vLLM.** The workload is prefill only, where vLLM's strengths (continuous batching, a paged KV cache, CUDA graphs for decoding) do not apply. Installing vLLM would replace the image's torch in every session, and the provisional bf16 default needs a frozen batch layout (ADR-010), which vLLM's scheduler does not give. vLLM can score label tokens directly, so this is about environment and numerics, not capability; it is reconsidered only if the measured cost exceeds the budget. The reason given above, "CUDA, which enables vLLM", no longer applies; ADR-001's choice of DatedGPT stands on its other reasons.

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

---

## ADR-020: Scores compared in one contrast come from one Colab session

**Decided (2026-12-05, user):**
- A scoring run finishes within one Colab session. Before it starts, a preflight on the GPU shows that it fits in the session's remaining time and in the compute-unit balance, with a 1.2 margin.
- A run whose runtime is lost starts again from zero in a new session, in every dtype. The unfinished run never enters the study; it only measures the difference between sessions, an input to ADR-010.
- Every contrast (ADR-002, ADR-005) compares scores from one session, in every dtype, so a bundle holds every arm its contrasts compare. The context-arm bundle holds ctx_none, ctx_top5 and ctx_placebo and is scored in one session (ADR-005 amendments of 2026-12-05).

**Alternatives:**
- Resume a lost run in a new session. It saves up to one run, but vintages scored in different sessions, possibly on a changed Colab image, would carry that difference into the contrast.
- In fp32, compare against scores from an earlier session. It saves scoring an arm again, since batching did not move fp32 scores at all; but the contrast then joins two sessions, and cuBLAS does not promise bit-identical results across toolkit versions (`colab.md` A34).

**Why:** In bf16, and less in fp16, scores depend on the GPU type, the batch layout and possibly library versions: batching alone moved label probabilities by up to 0.031 in bf16 and 0.006 in fp16, and not at all in fp32 (`verified-facts.md` §4). The Colab image changes about weekly (`colab.md` A11), so two sessions can differ in environment. Within one session the environment is fixed and the batch layout frozen, so a difference between vintages comes from the vintages. One rule for every dtype also keeps one run folder per contrast, which is what `collect_scores` reads. The rule costs at most one more run when a runtime is lost: in fp16 (ADR-010), at the measured speed and the G4 rate of 2026-12-05 (`colab.md` A38), about 11 CU for the main bundle and 22 CU for the context-arm bundle.

---

## ADR-021: Returns are read per firm and session, from the mean score of the news before it

**Decided (2026-12-06, user):**
- **Unit.** One observation per (ticker, return session), where the session is the first trading session after the news date (ADR-019). News dated Friday, Saturday and Sunday therefore meets Monday's return once.
- **Signal.** The mean of the headline scores in that firm-session, taken over rows, so a reprinted story counts as often as it appears (ADR-004). Each comparison set (ADR-015) averages its own headlines only; a firm-session with none of them drops out of that set.
- **Order of work.** Scores are collected and their label distributions examined per vintage and arm before any return is joined. The score (ADR-003) and the grouping are fixed then, and returns are joined last.

**Alternatives:**
- One observation per headline, each carrying its firm's return. 58.1% of headlines share their firm-session with another headline, and NVDA's session of 2023-05-26 would count one return 64 times (`verified-facts.md` §9).
- Averaging over distinct titles. It differs on 2.8% of rows, and ADR-004 keeps repeats as coverage.

**Why:** A return is one draw per firm and session. The question is whether the model's reading of the news before a session predicts that session's return. Counting the return once per headline weights each event by its coverage and makes one draw look like many.
