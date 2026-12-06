"""Check how far archived Nasdaq Trader symbol directories resolve FNSPID tickers point in time.

Each Wayback snapshot of nasdaqlisted.txt / otherlisted.txt says which securities traded on that
day, with their names. For every (ticker, year) in the news file this script looks for the
snapshot entry closest in time to the middle of that year, and reports:
  - the share of 2014-2023 ticker-rows resolved within one year, further away, or not at all;
  - the security types of resolved rows (same regex rules as fnspid_universe_check.py, plus
    older ETF naming, since early nasdaqlisted snapshots have no ETF column);
  - rows whose point-in-time name differs from today's name (renamed or recycled tickers).
Diagnostic only: the universe rules themselves are designed in ADR-011.

Usage:
  python -I scripts/fnspid_pit_directory_check.py data/fnspid/nasdaq_exteral_data.csv \
      data/reference/wayback data/reference/nasdaqlisted_20261127.txt data/reference/otherlisted_20261127.txt
"""
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import date

import pandas as pd

YEARS = [str(y) for y in range(2014, 2024)]
RULES = [
    ("warrant", r"\bwarrants?\b"),
    ("right", r"\brights?\b"),
    ("preferred", r"\bpreferred\b|\bpreference\b"),
    ("note_or_bond", r"\bnotes?\b|\bdebentures?\b|\bbonds?\b"),
    ("etf_or_fund", r"\betf\b|\betn\b|index fund|\bfund\b|ishares|powershares|proshares|spdr|exchange.traded"),
    ("mlp_units", r"common units|limited partner"),
    ("unit", r"\bunits?\b"),
    ("adr", r"depositary|\bads\b|\badr\b"),
    ("trust_shares", r"beneficial interest"),
    ("ordinary_shares", r"ordinary shares"),
    ("common", r"common stock|common shares|\bclass [a-z]\b|\bcapital stock\b"),
]
STOP = {"inc", "corp", "corporation", "co", "company", "ltd", "the", "plc", "group", "holdings", "nv", "sa", "lp"}


def classify(name, is_etf):
    if is_etf:
        return "etf_or_fund"
    low = name.lower()
    return next((label for label, pat in RULES if re.search(pat, low)), "other")


def core(name):
    """First significant word of a security name, for spotting renamed or recycled tickers."""
    words = [w for w in re.sub(r"[^a-z0-9 ]", " ", name.lower()).split() if w not in STOP]
    return words[0] if words else ""


def read_snapshot(path, kind):
    """Yield (symbol, name, is_etf, exchange) from one directory file; formats changed over time."""
    df = pd.read_csv(path, sep="|", dtype=str, keep_default_na=False, on_bad_lines="skip")
    first = df.columns[0]
    df = df[~df[first].str.startswith("File Creation")]
    has_etf = "ETF" in df.columns
    for r in df.to_dict("records"):
        etf = has_etf and r.get("ETF") == "Y"
        if kind == "nasdaqlisted":
            yield r["Symbol"], r["Security Name"], etf, "NASDAQ"
        else:
            for key in {r.get("ACT Symbol", ""), r.get("NASDAQ Symbol", ""), r.get("CQS Symbol", "")}:
                if key:
                    yield key, r["Security Name"], etf, r.get("Exchange", "")


def spellings(sym):
    cands = [sym, sym.replace("-", "."), sym.replace(".", "-")]
    m = re.fullmatch(r"([A-Z]+)-P([A-Z])", sym)
    if m:
        cands.append(f"{m.group(1)}${m.group(2)}")
    return cands


news_path, wayback_dir, today_nq, today_ot = sys.argv[1:5]

entries = defaultdict(list)  # symbol -> [(date, name, is_etf, exchange)]
n_snap = 0
for fname in sorted(os.listdir(wayback_dir)):
    m = re.fullmatch(r"(nasdaqlisted|otherlisted)_(\d{8})\d*\.txt", fname)
    if not m or os.path.getsize(os.path.join(wayback_dir, fname)) < 10_000:
        continue
    d = date(int(m.group(2)[:4]), int(m.group(2)[4:6]), int(m.group(2)[6:8]))
    n_snap += 1
    for sym, name, etf, exch in read_snapshot(os.path.join(wayback_dir, fname), m.group(1)):
        entries[sym].append((d, name, etf, exch))
today = {}
for path, kind in ((today_nq, "nasdaqlisted"), (today_ot, "otherlisted")):
    for sym, name, etf, exch in read_snapshot(path, kind):
        today.setdefault(sym, (name, etf))
print(f"snapshots used: {n_snap}; symbols seen in any snapshot: {len(entries):,}")

rows = Counter()
for chunk in pd.read_csv(news_path, usecols=["Date", "Stock_symbol"], dtype=str, chunksize=1_000_000):
    chunk = chunk.dropna()
    year = chunk["Date"].str[:4]
    keep = year.isin(YEARS)
    rows.update(zip(chunk["Stock_symbol"].str.strip().str.upper()[keep], year[keep]))

out = []
for (sym, y), n in rows.items():
    mid = date(int(y), 7, 1)
    cands = [e for c in spellings(sym) for e in entries.get(c, [])]
    now = next((today[c] for c in spellings(sym) if c in today), None)
    if not cands:
        out.append((sym, y, n, "unresolved", None, now is not None, False))
        continue
    d, name, etf, exch = min(cands, key=lambda e: abs((e[0] - mid).days))
    gap = abs((d - mid).days) / 365.25
    renamed = now is not None and core(now[0]) != core(name)
    out.append((sym, y, n, classify(name, etf), gap, now is not None, renamed))
res = pd.DataFrame(out, columns=["symbol", "year", "rows", "type", "gap_years", "in_today", "renamed"])
total = res["rows"].sum()

res["match"] = pd.cut(res["gap_years"].fillna(99), [-1, 1, 3, 98, 100], labels=["<=1y", "1-3y", ">3y", "unresolved"])
pd.set_option("display.width", 200)
print(f"\nticker-tagged rows {YEARS[0]}-{YEARS[-1]}: {total:,}")
print("\n== share of rows by nearest-snapshot distance (%) ==")
print((100 * res.pivot_table(index="year", columns="match", values="rows", aggfunc="sum", fill_value=0, observed=False)
       .pipe(lambda t: t.div(t.sum(axis=1), axis=0))).round(1).to_string())
print("\n== rows by point-in-time type, matches within 3 years ==")
near = res[res["gap_years"] <= 3]
tt = near.groupby("type")["rows"].agg(["sum", "size"]).rename(columns={"sum": "rows", "size": "symbol_years"})
tt["pct_rows"] = (100 * tt["rows"] / total).round(1)
print(tt.sort_values("rows", ascending=False).to_string())
gone = res[~res["in_today"]]
print(f"\nrows whose ticker is absent today: {gone['rows'].sum():,}; of these resolved within 3 years: "
      f"{gone.loc[gone['gap_years'] <= 3, 'rows'].sum():,} "
      f"({100 * gone.loc[gone['gap_years'] <= 3, 'rows'].sum() / gone['rows'].sum():.1f}%)")
ren = res[res["renamed"] & (res["gap_years"] <= 3)]
print(f"rows whose point-in-time name differs from today's (renamed or recycled): {ren['rows'].sum():,} "
      f"over {ren['symbol'].nunique():,} tickers; largest: "
      f"{ren.groupby('symbol')['rows'].sum().nlargest(8).to_dict()}")
