"""Measure multi-ticker tagging ("fan-out") in FNSPID 2023H2 and the sample left after removing it.

Fan-out of a URL = number of distinct tickers the same article is tagged with.
Reads the cache written by fnspid_dec2023_check.py.

Usage: python -I scripts/fnspid_url_fanout_check.py data/cache/fnspid_2023h2.pkl [max_fanout=10]
"""
import sys

import pandas as pd

df = pd.read_pickle(sys.argv[1])
max_fan = int(sys.argv[2]) if len(sys.argv) > 2 else 10
df["month"] = df["ts"].dt.strftime("%Y-%m")
df = df[df["month"] < "2024-01"]
fan = df.groupby("Url")["Stock_symbol"].nunique().rename("fan")
df = df.join(fan, on="Url")

g = df.groupby("month")
print(pd.DataFrame({
    "rows": g.size(),
    "unique_urls": g["Url"].nunique(),
    f"pct_rows_url_fan>{max_fan}": g["fan"].apply(lambda s: (s > max_fan).mean() * 100).round(1),
    f"rows_fan<={max_fan}": g["fan"].apply(lambda s: (s <= max_fan).sum()),
}).to_string())

dec = df[df["month"] == "2023-12"]
top = dec.drop_duplicates("Url").nlargest(5, "fan")[["Url", "Article_title", "fan"]]
pd.set_option("display.max_colwidth", 70)
pd.set_option("display.width", 220)
print(top.to_string(index=False))

# FNSPID effectively ends on 2023-12-16; later days have single-digit counts.
lo, hi = pd.Timestamp("2023-08-01", tz="UTC"), pd.Timestamp("2023-12-17", tz="UTC")
x = df[(df["fan"] <= max_fan) & (df["ts"] >= lo) & (df["ts"] < hi)]
vc = x["Stock_symbol"].value_counts()
print(f"\nAug1-Dec16, fan<={max_fan}: rows={len(x):,} tickers={len(vc):,} "
      f"tickers>=20 articles={(vc >= 20).sum():,} >=50={(vc >= 50).sum():,} >=100={(vc >= 100).sum():,} "
      f"median/ticker={vc.median():.0f}")
