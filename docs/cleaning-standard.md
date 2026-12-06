# News Cleaning Standard

The standard that turns FNSPID's ticker-tagged news into the headline table the scorer reads.
It specifies what `pipeline/news_filter.py` must do and is the source for the report's data
section. The reasons for each choice live in `decisions.md` (ADR numbers below); measured
numbers and their sources live in `verified-facts.md` §3.

## 1. Principle

- **Keep everything a reader would have seen.** Repeated coverage and follow-up stories stay,
  and there is no novelty filter (ADR-004).
- **Remove only three kinds of rows** (ADR-011):
  1. securities outside the universe;
  2. rows whose headline is not about the tagged firm;
  3. rows that store the same document twice.
- **Tag, do not drop, categories that are real but special.** Price-move headlines and
  list-style headlines are kept with a tag, and results are shown with and without them
  (ADR-014, ADR-015).

## 2. Input

- **News.** FNSPID `Stock_news/nasdaq_exteral_data.csv`, ticker-tagged rows dated 2013-10-01 to
  2023-12-31.
  - Rows from 2013-10-01 to 2013-12-31 serve only as context for the early-2014 context arm. They
    are never scored (ADR-005 amendment of 2026-12-02). Scoring starts in 2014, the first year
    that has a vintage y−1.
  - The file is the union of nasdaq.com articles and FNSPID's "external" news. The separate
    `All_external.csv` adds nothing (ADR-008 amendment).
  - All dates are treated as dates only. FNSPID clock times exist for only 1.7% of rows and are
    mislabeled.
- **Security master.** 79 Wayback snapshots of Nasdaq Trader `nasdaqlisted.txt` and
  `otherlisted.txt` (2013–2023, `data/reference/wayback/`), plus today's two files (ADR-012).
- **Prices.** The ticker list of FNSPID `Stock_price/full_history.zip`
  (`data/fnspid/price_tickers.txt`), plus the tickers the IBKR fill accepts
  (`data/ibkr/price_tickers.txt`, ADR-018 amendment).

## 3. Steps

```
fnspid_news → resolve_universe → check_link → drop_row_duplicates → tag_price_move → headline table
                                                                                   └→ funnel_report
```

| Step | Rule | Effect measured so far | ADR |
|---|---|---|---|
| `resolve_universe` | Resolve each (ticker, news date) to the nearest snapshot entry within 3 years. Keep ordinary common stocks on NYSE, NYSE American or Nasdaq that have prices: a FNSPID file or an accepted IBKR fill. Attach the point-in-time company name. | Unresolved: under 1% of rows per year. Typed as common: 64.8% of 2014–2023 rows. | 011, 012, 017, 018 |
| `check_link` | Keep a row only if the headline names the firm. Ticker matches: "(XOM)", "(NYSE: XOM)", "$AAPL", or a bare ticker of 3+ letters in a title that is not all caps. Name matches: the point-in-time name without legal suffixes, or its distinctive first word. | Keeps 43.7% of universe rows in 2014–2023 (38.8–50.8% by year). | 014 |
| `drop_row_duplicates` | Keep the first row of each (ticker, date, URL). | Removes at most 0.7% of rows per year. | 015 |
| `tag_price_move` | Set `price_move_kind` ∈ {`list`, `new_high_low`, `technical`, `single_move`, `none`}. | Tags 8.0% of rows passing `check_link`. | 015 |

The rest of this section gives the detailed rules for each step.

### 3.1 Security types (`resolve_universe`)

The type comes from the snapshot's ETF flag, where the snapshot has one, and from the security
name. Rules are tried in order:

1. The ETF flag is set → fund.
2. Nasdaq test symbols → test (removed).
3. Warrant, rights, preferred or preference → excluded.
4. "Depositary/Depository Shares":
   - with "American" → ADR;
   - otherwise → preferred.

   A GDR also counts as an ADR.
5. Notes, debentures, bonds → excluded.
6. ETF(s), ETN(s), index fund, fund, business development company → fund.
7. Common units or limited partner → MLP; other units → unit.
8. Beneficial interest → trust shares.
9. "Ordinary Share(s)", "Registered Share(s)", "Subordinate Voting Shares" → foreign ordinary
   shares (excluded).
10. "Common Stock", including the typos "Commmon", "Commn" and "Stcok", "Common Share(s)",
    "Class X", or "Capital Stock" → **common (kept)**.
11. A name with none of the above (ADR-017). Its sub-rules are tried in this order:
    1. It still describes a fund → fund: ETN families, "Portfolio", "Index", "Tracking Stock".
    2. It still describes a security → other: "%", "due", "Series", "Securities", "Certificates",
       "Shares", "Pfd", "Nt", "ZONES", "Authority".
    3. "REIT", "L.P."/"LP" or "Trust" → excluded.
    4. A foreign legal form after the first word (Ltd., Limited, plc, S.A., N.V., AG, ASA,
       S.p.A., PJSC, Tbk …) or a country tag ("(Canada)") → excluded as foreign.
    5. Otherwise it is a bare company name ("AT&T Inc.", "Visa Inc.") → **common (kept)**.

    The markers of 11.3 and 11.4 also apply to names typed common by rule 10, with two
    exceptions (ADR-017 amendment):
    - "Trust" applies only to bare names, because "Common Stock" names with "Trust" include
      banks such as Northern Trust;
    - a "(DE)" tag marks a Delaware issuer and overrides 11.4.

Rule 4 matches both spellings, "Depositary" and "Depository". Rule 9 also covers "NY Registry
Shares". In the first implementation, rule 4 matched only "Depository", so ADRs whose names also
mentioned common shares were kept by mistake. That bug was fixed and covered by tests before the
first full run.

### 3.2 Company name (`resolve_universe`, used by `check_link` and the prompt)

The point-in-time security name is cleaned in this order:

1. Cut everything after " - ".
2. Remove the share description ("Class A Common Stock", "New Common Stock", "Capital
   Stock").
3. Remove the tags that bare names carry after the company name ("New", "W/I", "Common", "Cmn
   Stk", "(DE)", "(Holding Company)", "(REIT)").
4. Keep one copy of a repeated name ("Rosetta Stone Rosetta Stone, Inc." → "Rosetta Stone").
5. Remove "(The)", a leading "The", and legal suffixes (Inc., Corporation, Co., Ltd., plc, N.V.,
   S.A., L.P., LLC, Holdings, Group).
6. Remove a trailing "&".

Examples: "Merck & Co., Inc." → "Merck"; "Exxon Mobil Corporation" → "Exxon Mobil".

### 3.3 Name matching (`check_link`)

- **Multi-word names** match case-insensitively, with flexible spacing.
- **Single-word names** match case-insensitively but must appear capitalized, and words on the
  generic list never count.
- **The first word alone** counts only if all three hold:
  - it has 4+ letters;
  - fewer than 3 company names in the directory start with it;
  - it is not generic ("General", "American", "Target", …).

### 3.4 Tags

| Tag | Meaning |
|---|---|
| `link_by` | Which matcher kept the row: `ticker`, `bare_ticker`, `name` or `first_word`. |
| `is_list_headline` | The title lists 3 or more tickers ("TAP, JPM, MRK"). |
| `price_move_kind` | The kind of price-move headline: `list`, `new_high_low`, `technical` or `single_move`, or `none` for every other row. |

## 4. Not filtered, on purpose

- **Repeats and follow-ups.** This includes the same title at other URLs (ADR-004).
- **News type and publisher.** FNSPID has no news-type field, and `Publisher` is mostly empty.
- **URL fan-out.** `check_link` replaces any cap on how many tickers one article carries.

## 5. Output

The headline table, one row per kept (ticker, date, URL):

| Column | Meaning |
|---|---|
| `date` | News date. Returns are taken over open(d+1) → close(d+1) (ADR-006). |
| `year` | News year. It picks the lookahead-free vintage y−1 (ADR-002). |
| `ticker` | FNSPID ticker, upper case. |
| `company` | Point-in-time company name (§3.2). |
| `security_name` | The matched directory entry's full name. |
| `listing_gap_years` | Distance to the snapshot used. |
| `headline` | FNSPID `Article_title`. |
| `url`, `host` | Source URL and its host. Sources change in 2021 (`verified-facts.md` §3). |
| `link_by` | See §3.4. |
| `is_list_headline` | See §3.4. |
| `price_move_kind` | See §3.4. |

The funnel report has one row per year. Its columns are:

- the raw rows;
- the rows left after each step;
- the `resolve_universe` exclusions by reason (unresolved, type, exchange, no price file);
- the counts for each tag.

## 6. Comparison sets for the results

Every result is shown on:

- all kept rows;
- kept rows without price-move headlines;
- price-move rows by `price_move_kind`;
- the same three sets for list-style headlines.

(ADR-015.)

## 7. Known limitations

- **Wider universe.** The common-stock filter is wider than CRSP share codes 10/11, because
  names cannot reveal REITs or foreign incorporation (`critiques.md` 4.17).
- **Missing prices.** Firms with neither a FNSPID price file nor an accepted IBKR fill are
  dropped. IBKR resolves only symbols that trade today, and OTC contracts are excluded, so most
  dropped firms are delisted and the sample leans toward survivors. The report states this bias
  (ADR-018 and its amendment, `critiques.md` 4.12c).
- **No cross-time identity.** Identity is resolved point in time and not tracked across time.
  Two firms that shared a recycled symbol within a snapshot gap can be confused (4.18).
- **Name-matching recall.** Name matching misses aliases ("Google" for Alphabet) and other short
  forms the rules do not cover. A miss drops the row; it never mislabels one.
