"""Break FNSPID news rows down by security type, using Nasdaq Trader symbol directories.

The directories list what trades on the snapshot date, so symbols that were delisted or
renamed earlier show up as "not_in_directory". Type labels come from regexes on the
security name and are approximate; they are meant to size each group, not to define the
final universe.

Usage:
  python -I scripts/fnspid_universe_check.py data/fnspid/nasdaq_exteral_data.csv \
      data/reference/nasdaqlisted_20261127.txt data/reference/otherlisted_20261127.txt \
      data/fnspid/price_tickers.txt
"""
import re
import sys
from collections import Counter

import pandas as pd

YEARS = [str(y) for y in range(2014, 2024)]

# Order matters: the first matching rule wins.
RULES = [
    ("warrant", r"\bwarrants?\b"),
    ("right", r"\brights?\b"),
    ("preferred", r"\bpreferred\b|\bpreference\b"),
    ("note_or_bond", r"\bnotes?\b|\bdebentures?\b|\bbonds?\b"),
    ("fund", r"\bfund\b"),
    ("mlp_units", r"common units|limited partner"),
    ("unit", r"\bunits?\b"),
    ("adr", r"depositary|\bads\b|\badr\b"),
    ("trust_shares", r"beneficial interest"),
    ("ordinary_shares", r"ordinary shares"),
    ("common", r"common stock|common shares|\bclass [a-z]\b|\bcapital stock\b"),
]


def load_directory(nasdaq_path, other_path):
    """Map every spelling of a listed symbol to (security_name, is_etf, exchange)."""
    out = {}
    nq = pd.read_csv(nasdaq_path, sep="|", dtype=str, keep_default_na=False)
    for r in nq[~nq["Symbol"].str.startswith("File Creation")].to_dict("records"):
        out[r["Symbol"]] = (r["Security Name"], r["ETF"] == "Y", "NASDAQ")
    ot = pd.read_csv(other_path, sep="|", dtype=str, keep_default_na=False)
    exch = {"N": "NYSE", "A": "NYSE American", "P": "NYSE Arca", "Z": "Cboe BZX", "V": "IEX"}
    for r in ot[~ot["ACT Symbol"].str.startswith("File Creation")].to_dict("records"):
        val = (r["Security Name"], r["ETF"] == "Y", exch.get(r["Exchange"], r["Exchange"]))
        for key in (r["ACT Symbol"], r["NASDAQ Symbol"], r["CQS Symbol"]):
            if key:
                out.setdefault(key, val)
    return out


def spellings(sym):
    """Candidate directory spellings for an FNSPID symbol (e.g. GTN-A -> GTN.A, ABR-PD -> ABR$D)."""
    cands = [sym, sym.replace("-", "."), sym.replace(".", "-")]
    m = re.fullmatch(r"([A-Z]+)-P([A-Z])", sym)
    if m:
        cands.append(f"{m.group(1)}${m.group(2)}")
    return cands


def classify(name, is_etf):
    if is_etf:
        return "etf"
    low = name.lower()
    for label, pattern in RULES:
        if re.search(pattern, low):
            return label
    return "other"


news_path, nasdaq_path, other_path, price_path = sys.argv[1:5]
directory = load_directory(nasdaq_path, other_path)
price_syms = {line.strip().upper() for line in open(price_path) if line.strip() and not line.startswith("#")}

rows = Counter()  # (symbol, year) -> rows
for chunk in pd.read_csv(news_path, usecols=["Date", "Stock_symbol"], dtype=str, chunksize=1_000_000):
    chunk = chunk.dropna()
    year = chunk["Date"].str[:4]
    sym = chunk["Stock_symbol"].str.strip().str.upper()
    keep = year.isin(YEARS)
    rows.update(zip(sym[keep], year[keep]))

per_sym = Counter()
for (sym, _), n in rows.items():
    per_sym[sym] += n

label_of, exch_of = {}, {}
for sym in per_sym:
    hit = next((directory[c] for c in spellings(sym) if c in directory), None)
    if hit is None:
        label_of[sym], exch_of[sym] = "not_in_directory", ""
    else:
        label_of[sym], exch_of[sym] = classify(hit[0], hit[1]), hit[2]

total = sum(per_sym.values())
summary = pd.DataFrame([
    {"type": label_of[s], "symbol": s, "rows": n, "has_price_file": s in price_syms}
    for s, n in per_sym.items()
])
by_type = summary.groupby("type").agg(
    tickers=("symbol", "size"),
    rows=("rows", "sum"),
    tickers_with_price=("has_price_file", "sum"),
).sort_values("rows", ascending=False)
by_type["pct_rows"] = (100 * by_type["rows"] / total).round(1)
pd.set_option("display.width", 200)
print(f"ticker-tagged rows {YEARS[0]}-{YEARS[-1]}: {total:,} over {len(per_sym):,} symbols\n")
print(by_type.to_string())

year_tab = pd.DataFrame([(label_of[s], y, n) for (s, y), n in rows.items()], columns=["type", "year", "rows"])
pivot = year_tab.pivot_table(index="year", columns="type", values="rows", aggfunc="sum", fill_value=0)
print("\n== share of rows by year (%) ==")
print((100 * pivot.div(pivot.sum(axis=1), axis=0)).round(1).to_string())

common = summary[summary["type"] == "common"]
print(f"\ncommon: {len(common):,} tickers, {common['rows'].sum():,} rows; "
      f"exchange split (tickers): {dict(Counter(exch_of[s] for s in common['symbol']))}")

missing = summary[summary["type"] == "not_in_directory"].sort_values("rows", ascending=False)
print("\n== not_in_directory: top 15 by rows ==")
print(missing.head(15)[["symbol", "rows", "has_price_file"]].to_string(index=False))
five = missing[missing["symbol"].str.fullmatch(r"[A-Z]{5}")]
print("\nnot_in_directory 5-letter symbols by last letter (rows):",
      dict(Counter({k: int(v) for k, v in five.groupby(five["symbol"].str[-1])["rows"].sum().items()}).most_common(8)))
