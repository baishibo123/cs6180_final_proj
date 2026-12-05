"""Count duplicate rows in the FNSPID news file, 2014-2023 ticker-rows.

Separates three things that `drop_row_duplicates` (ADR-011) must not confuse:
  exact    same ticker, same calendar date, same URL: one document stored twice (a data artifact)
  retitled same ticker and date, same URL, different title text
  reprint  same ticker and date, same title, different URL: real repeated coverage (kept, ADR-004)
It also counts URLs that carry different dates for the same ticker.

Usage: python -I scripts/fnspid_duplicate_check.py data/fnspid/nasdaq_exteral_data.csv
"""
import sys

import pandas as pd

YEARS = [str(y) for y in range(2014, 2024)]
parts = []
for chunk in pd.read_csv(sys.argv[1], usecols=["Date", "Article_title", "Stock_symbol", "Url"], dtype=str,
                         chunksize=1_000_000):
    chunk = chunk.dropna(subset=["Stock_symbol", "Date"])
    chunk = chunk[chunk["Date"].str[:4].isin(YEARS)]
    parts.append(chunk.assign(day=chunk["Date"].str[:10], year=chunk["Date"].str[:4],
                              ticker=chunk["Stock_symbol"].str.strip().str.upper()))
df = pd.concat(parts, ignore_index=True)
print(f"ticker-rows {YEARS[0]}-{YEARS[-1]}: {len(df):,}")

df["exact"] = df.duplicated(["ticker", "day", "Url"])
df["exact_full"] = df.duplicated(["ticker", "day", "Url", "Article_title"])
df["reprint"] = df.duplicated(["ticker", "day", "Article_title"]) & ~df["exact"]
by = df.groupby("year")
pd.set_option("display.width", 200)
print(pd.DataFrame({
    "rows": by.size(),
    "exact_dups": by["exact"].sum(),
    "pct_exact": (100 * by["exact"].mean()).round(2),
    "of_which_same_title": by["exact_full"].sum(),
    "reprints_other_url": by["reprint"].sum(),
    "pct_reprint": (100 * by["reprint"].mean()).round(2),
}).to_string())

multi_date = df.groupby(["ticker", "Url"])["day"].nunique()
print(f"\n(ticker, URL) pairs seen on more than one date: {(multi_date > 1).sum():,} "
      f"of {len(multi_date):,} ({100 * (multi_date > 1).mean():.2f}%)")
ex = df[df["exact"]].sample(min(5, int(df["exact"].sum())), random_state=0)
pd.set_option("display.max_colwidth", 80)
print("\nexamples of exact duplicates:")
print(ex[["day", "ticker", "Article_title", "Url"]].to_string(index=False))
