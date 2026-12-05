"""Diagnose the Dec 2023 spike in FNSPID: daily counts, ticker/publisher spread, duplicates.

Also caches every row dated 2023-07-01 or later, so follow-up checks
(e.g. fnspid_url_fanout_check.py) do not rescan the 23 GB CSV.

Usage: python -I scripts/fnspid_dec2023_check.py data/fnspid/nasdaq_exteral_data.csv data/cache/fnspid_2023h2.pkl
"""
import sys

import pandas as pd

path, cache = sys.argv[1], sys.argv[2]
cols = ["Date", "Stock_symbol", "Publisher", "Article_title", "Url"]
parts = []
for chunk in pd.read_csv(path, usecols=cols, dtype=str, chunksize=1_000_000):
    d = pd.to_datetime(chunk["Date"], errors="coerce", utc=True)
    keep = d >= pd.Timestamp("2023-07-01", tz="UTC")
    if keep.any():
        part = chunk[keep].copy()
        part["ts"] = d[keep]
        parts.append(part)
df = pd.concat(parts, ignore_index=True)
df.to_pickle(cache)
df["month"] = df["ts"].dt.strftime("%Y-%m")
print(f"rows since 2023-07: {len(df):,}\nraw Date samples: {df['Date'].sample(5, random_state=0).tolist()}")

pd.set_option("display.width", 200)
g = df.groupby("month")
summary = pd.DataFrame({
    "records": g.size(),
    "tickers": g["Stock_symbol"].nunique(),
    "median_per_ticker": g["Stock_symbol"].apply(lambda s: s.value_counts().median()),
    "publishers": g["Publisher"].nunique(),
    "pct_midnight": g["ts"].apply(lambda s: (s.dt.strftime("%H:%M:%S") == "00:00:00").mean() * 100).round(1),
    "dup_ticker_url": g.apply(lambda x: x.duplicated(["Stock_symbol", "Url"]).sum(), include_groups=False),
    "dup_ticker_title": g.apply(lambda x: x.duplicated(["Stock_symbol", "Article_title"]).sum(), include_groups=False),
})
print("\n== per month ==\n" + summary.to_string())

for m in ("2023-11", "2023-12"):
    sub = df[df["month"] == m]
    print(f"\n== {m} daily counts ==")
    print(sub["ts"].dt.strftime("%m-%d").value_counts().sort_index().to_string())
    print(f"\n== {m} top publishers ==\n{sub['Publisher'].fillna('<NA>').value_counts().head(8).to_string()}")
    print(f"\n== {m} top tickers ==\n{sub['Stock_symbol'].value_counts().head(8).to_string()}")
    print(f"\n== {m} top URL hosts ==\n{sub['Url'].str.extract(r'https?://([^/]+)')[0].value_counts().head(8).to_string()}")

nov = set(df.loc[df["month"] == "2023-11", "Stock_symbol"].dropna())
dec = set(df.loc[df["month"] == "2023-12", "Stock_symbol"].dropna())
print(f"\ntickers: nov={len(nov)}, dec={len(dec)}, dec-only={len(dec - nov)}, nov-only={len(nov - dec)}")
