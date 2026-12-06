"""news_filter: FNSPID ticker-tagged news -> the headline table the scorer reads.

Implements docs/cleaning-standard.md (ADR-011, ADR-012, ADR-014, ADR-015):
    resolve_universe -> check_link -> drop_row_duplicates -> tag_price_move, plus funnel_report.

Usage (from the project root, so that the `pipeline` package is importable):
  .venv/bin/python -m pipeline.news_filter --news data/fnspid/nasdaq_exteral_data.csv \
      --directories data/reference data/reference/wayback --price-tickers data/fnspid/price_tickers.txt data/ibkr/price_tickers.txt \
      --start 2013-10-01 --end 2023-12-31 --out data/processed

Rows dated 2013-10-01 to 2013-12-31 are context for the early-2014 context arm only and are never scored
(ADR-005 amendment of 2026-12-02); scoring starts in 2014, the first year with a vintage y-1.
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from pipeline.pit_directory import KEEP_EXCHANGES, PitDirectory, classify_security, core_name, symbol_key

GENERIC_WORDS = frozenset(
    "general american united first national international global southern western eastern northern central "
    "pacific atlantic capital financial energy health bank royal great best target advanced applied digital smart "
    "home life star power data cloud open fresh natural golden gold silver real standard select premier liberty "
    "republic universal community citizens security service services industries technologies systems solutions "
    "resources partners realty".split())
EXCHANGE_PREFIX = r"(?:NYSE American|NYSEMKT|NYSE|NASDAQ|Nasdaq|AMEX)"
LIST_HEADLINE = re.compile(r"(?:\b[A-Z]{1,5}\b,\s*){2,}\b[A-Z]{1,5}\b")
_MOVE_VERB = (r"(?:spik|jump|surg|soar|rise|rising|rose|climb|rall|gain|fall|fell|drop|plung|sink|sank|slid|slump|tumbl"
              r"|crater|trad(?:e|es|ing) (?:higher|lower|up|down)|(?:are |is )?(?:up|down|higher|lower) \d)")
# Tried in this order; the first match sets price_move_kind (patterns run on the lower-cased title).
PRICE_MOVE_RULES = [
    ("list", r"\bstocks? (?:moving|that hit|to watch today)\b|\bbiggest (?:movers|mid-day|gainers|losers)\b"
             r"|\bmid-day (?:gainers|losers)\b|\bmarket update\b"
             r"|\b(?:pre-market|premarket|after-hours|after hours) (?:movers|session|most active)\b|\bmost active\b"
             r"|\btop (?:gainers|losers)\b"),
    ("new_high_low", r"\b52-week (?:high|low)s?\b|\b(?:12|twelve)-month (?:high|low)\b|\ball-time high\b"
                     r"|\b(?:new|record) (?:high|low)\b"),
    ("technical", r"\bcross(?:es|ed)? (?:above|below)\b|\b(?:oversold|overbought)\b|\b\d+-day moving average\b"
                  r"|\bgolden cross\b|\bdeath cross\b"),
    ("single_move", rf"\b(?:shares?|stock)\s+(?:of\s+\S+\s+)?{_MOVE_VERB}\w*|\bstock moves\b|\b(?:up|down) \d+(?:\.\d+)?%"
                    r"|\bwhy (?:is |are )?.{1,40}\b(?:stock|shares) (?:up|down|higher|lower|soaring|sinking|falling"
                    r"|rising|jumping|plunging)\b"),
]
_PRICE_MOVE_RE = [(kind, re.compile(pat)) for kind, pat in PRICE_MOVE_RULES]


def _ticker_spellings(ticker: str) -> list[str]:
    """'BRK-B' is written BRK-B, BRK.B or BRK/B in headlines."""
    return sorted({ticker, ticker.replace("-", "."), ticker.replace("-", "/")}, key=len, reverse=True)


def match_ticker(title: str, ticker: str) -> str | None:
    """'ticker' for an explicit mention, 'bare_ticker' for a bare 3+-letter one, else None (cleaning-standard §3)."""
    alts = "|".join(re.escape(t) for t in _ticker_spellings(ticker))
    explicit = (rf"\(\s*(?:{EXCHANGE_PREFIX}\s*:\s*)?(?:{alts})\s*\)"
                rf"|\b{EXCHANGE_PREFIX}\s*:\s*(?:{alts})\b|\$(?:{alts})\b")
    if re.search(explicit, title):
        return "ticker"
    if len(ticker) >= 3 and title.upper() != title and re.search(rf"(?<![A-Za-z$])(?:{alts})(?![A-Za-z])", title):
        return "bare_ticker"
    return None


def _capitalized_hit(word: str, title: str) -> bool:
    """Case-insensitive whole-word hit whose first letter is upper case in the title."""
    for m in re.finditer(rf"(?<![A-Za-z]){re.escape(word)}(?![A-Za-z])", title, flags=re.I):
        if m.group(0)[0].isupper() or not m.group(0)[0].isalpha():
            return True
    return False


def match_name(title: str, company: str, first_word_counts: Counter) -> str | None:
    """'name' if the company name appears, 'first_word' if only its distinctive first word does, else None."""
    words = company.split()
    if not words:
        return None
    if len(words) == 1:
        if words[0].lower() not in GENERIC_WORDS and _capitalized_hit(words[0], title):
            return "name"
    elif re.search(r"(?<![A-Za-z])" + r"\s*".join(re.escape(w) for w in words) + r"(?![A-Za-z])", title, flags=re.I):
        return "name"
    first = words[0].strip(".,")
    if (len(words) > 1 and len(first) >= 4 and first.lower() not in GENERIC_WORDS
            and first_word_counts[first.lower()] < 3 and _capitalized_hit(first, title)):
        return "first_word"
    return None


def is_list_headline(title: str) -> bool:
    """The title lists three or more tickers, e.g. 'Notable Thursday Option Activity: TAP, JPM, MRK'."""
    return LIST_HEADLINE.search(title) is not None


def price_move_kind(title: str) -> str:
    """Kind of price-move headline (ADR-015), or 'none'."""
    low = title.lower()
    return next((kind for kind, rx in _PRICE_MOVE_RE if rx.search(low)), "none")


def load_news(path: Path, start: str, end: str) -> pd.DataFrame:
    """Ticker-tagged rows dated start..end (ISO dates, inclusive), with a date and a normalized ticker key."""
    parts = []
    for chunk in pd.read_csv(path, usecols=["Date", "Article_title", "Stock_symbol", "Url"], dtype=str,
                             chunksize=1_000_000):
        chunk = chunk.dropna(subset=["Date", "Stock_symbol", "Article_title"])
        day = chunk["Date"].str[:10]
        chunk = chunk[(day >= start) & (day <= end)]
        parts.append(chunk)
    df = pd.concat(parts, ignore_index=True)
    out = pd.DataFrame({
        "date": pd.to_datetime(df["Date"].str[:10], format="%Y-%m-%d"),
        "ticker": df["Stock_symbol"].map(symbol_key),
        "headline": df["Article_title"].str.strip(),
        "url": df["Url"].fillna(""),
    })
    out["key"] = out["ticker"]
    out["year"] = out["date"].dt.year
    out["host"] = out["url"].str.extract(r"https?://([^/]+)", expand=False).fillna("")
    return out


def resolve_universe(rows: pd.DataFrame, pit: PitDirectory, price_tickers: set[str],
                     max_gap_years: float = 3.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep common stocks on NYSE / NYSE American / Nasdaq with a price file (ADR-012).

    Returns (kept rows with company and listing columns, per-row exclusion reasons for the funnel).
    """
    r = pit.resolve(rows, max_gap_years=max_gap_years)
    sec_type = pd.Series("unresolved", index=r.index)
    matched = r["security_name"].notna()
    sec_type[matched] = [classify_security(n, bool(e)) for n, e in zip(r.loc[matched, "security_name"],
                                                                      r.loc[matched, "is_etf"])]
    reason = pd.Series("kept", index=r.index)
    reason[sec_type.ne("common")] = "type:" + sec_type[sec_type.ne("common")]
    reason[reason.eq("kept") & ~r["exchange"].isin(KEEP_EXCHANGES)] = "exchange"
    reason[reason.eq("kept") & ~r["ticker"].isin(price_tickers)] = "no_price_file"
    kept = r[reason.eq("kept")].copy()
    kept["company"] = kept["security_name"].map(core_name)
    return kept, pd.DataFrame({"year": r["year"], "reason": reason})


def check_link(rows: pd.DataFrame, first_word_counts: Counter) -> pd.DataFrame:
    """Keep rows whose headline names the firm; add link_by and is_list_headline (ADR-014)."""
    link = []
    for title, ticker, company in zip(rows["headline"], rows["ticker"], rows["company"]):
        link.append(match_ticker(title, ticker) or match_name(title, company, first_word_counts))
    out = rows.assign(link_by=link)
    out = out[out["link_by"].notna()].copy()
    out["is_list_headline"] = out["headline"].map(is_list_headline)
    return out


def drop_row_duplicates(rows: pd.DataFrame) -> pd.DataFrame:
    """Keep the first row of each (ticker, date, URL): the same document stored twice (ADR-015)."""
    return rows.drop_duplicates(["ticker", "date", "url"], keep="first")


def tag_price_move(rows: pd.DataFrame) -> pd.DataFrame:
    """Add price_move_kind (ADR-015); never drops rows."""
    return rows.assign(price_move_kind=rows["headline"].map(price_move_kind))


def funnel_report(raw: pd.DataFrame, reasons: pd.DataFrame, universe: pd.DataFrame, linked: pd.DataFrame,
                  final: pd.DataFrame) -> pd.DataFrame:
    """Rows left after each step, exclusion reasons and tag counts, by year."""
    by = lambda df: df.groupby("year").size()
    rep = pd.DataFrame({"raw": by(raw), "universe": by(universe), "check_link": by(linked),
                        "dedup": by(final)})
    excl = reasons[reasons["reason"].ne("kept")].pivot_table(index="year", columns="reason", aggfunc="size",
                                                             fill_value=0)
    tags = pd.DataFrame({
        "list_headline": final.groupby("year")["is_list_headline"].sum(),
        **{f"price_move_{k}": final.assign(x=final["price_move_kind"].eq(k)).groupby("year")["x"].sum()
           for k, _ in PRICE_MOVE_RULES},
    })
    link_by = final.pivot_table(index="year", columns="link_by", aggfunc="size", fill_value=0).add_prefix("link_by_")
    rep = rep.join(excl.add_prefix("excluded_")).join(link_by).join(tags).fillna(0).astype(int)
    rep.loc["total"] = rep.sum()
    return rep


def run(news: Path, directories: list[Path], price_ticker_paths: list[Path], start: str, end: str,
        out_dir: Path) -> pd.DataFrame:
    pit = PitDirectory.from_dirs(*directories)
    price_tickers = {symbol_key(line) for path in price_ticker_paths for line in path.read_text().splitlines()
                     if line.strip() and not line.startswith("#")}
    raw = load_news(news, start, end)
    universe, reasons = resolve_universe(raw, pit, price_tickers)
    linked = check_link(universe, pit.first_word_counts())
    final = tag_price_move(drop_row_duplicates(linked))
    report = funnel_report(raw, reasons, universe, linked, final)

    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["date", "year", "ticker", "company", "security_name", "listing_gap_years", "headline", "url", "host",
            "link_by", "is_list_headline", "price_move_kind"]
    span = f"{start.replace('-', '')}_{end.replace('-', '')}"
    final[cols].sort_values(["date", "ticker"]).to_parquet(out_dir / f"headlines_{span}.parquet", index=False)
    report.to_csv(out_dir / f"funnel_{span}.csv")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--news", type=Path, required=True)
    p.add_argument("--directories", type=Path, nargs="+", required=True)
    p.add_argument("--price-tickers", type=Path, nargs="+", required=True,
                   help="ticker lists with prices: FNSPID files, then the IBKR fill (ADR-018 amendment)")
    p.add_argument("--start", default="2013-10-01", help="first news date, YYYY-MM-DD")
    p.add_argument("--end", default="2023-12-31", help="last news date, YYYY-MM-DD")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report = run(a.news, a.directories, a.price_tickers, a.start, a.end, a.out)
    pd.set_option("display.width", 250)
    print(report.to_string())


if __name__ == "__main__":
    main()
