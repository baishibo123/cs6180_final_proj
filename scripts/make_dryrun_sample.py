"""Draw a small random sample of FNSPID headlines for the DatedGPT dry run.

Keeps rows from one year whose ticker maps to a "Common Stock" entry in today's Nasdaq
Trader directories, and attaches a cleaned company name for the prompt. Dry-run helper
only: this is not the project's universe or cleaning standard (ADR-008 is still open).

Usage:
  python -I scripts/make_dryrun_sample.py data/fnspid/nasdaq_exteral_data.csv \
      data/reference/nasdaqlisted_20261127.txt data/reference/otherlisted_20261127.txt \
      2014 1000 data/cache/dryrun_2014_sample.csv
"""
import re
import sys

import pandas as pd

news_path, nasdaq_path, other_path, year, n, out_path = sys.argv[1:7]


def clean_name(name):
    """'Apple Inc. - Common Stock' -> 'Apple Inc.'"""
    name = re.split(r"\s+-\s+|\s+(?:Class [A-Z] )?(?:New )?Common Stock", name)[0]
    return name.strip(" ,")


names = {}
nq = pd.read_csv(nasdaq_path, sep="|", dtype=str, keep_default_na=False)
for r in nq.to_dict("records"):
    if r["ETF"] == "N" and "Common Stock" in r["Security Name"]:
        names[r["Symbol"]] = clean_name(r["Security Name"])
ot = pd.read_csv(other_path, sep="|", dtype=str, keep_default_na=False)
for r in ot.to_dict("records"):
    if r["ETF"] == "N" and "Common Stock" in r["Security Name"]:
        names.setdefault(r["ACT Symbol"].replace(".", "-"), clean_name(r["Security Name"]))

parts = []
for chunk in pd.read_csv(news_path, usecols=["Date", "Article_title", "Stock_symbol", "Url"],
                         dtype=str, chunksize=1_000_000):
    chunk = chunk.dropna()
    chunk = chunk[chunk["Date"].str.startswith(year)]
    chunk["Stock_symbol"] = chunk["Stock_symbol"].str.strip().str.upper()
    chunk = chunk[chunk["Stock_symbol"].isin(names.keys())]
    if len(chunk):
        parts.append(chunk)
df = pd.concat(parts, ignore_index=True)
print(f"{year}: {len(df):,} common-stock rows over {df['Stock_symbol'].nunique():,} tickers")
sample = df.sample(int(n), random_state=0).reset_index(drop=True)
sample["date"] = sample["Date"].str[:10]
sample["company"] = sample["Stock_symbol"].map(names)
sample = sample.rename(columns={"Article_title": "headline", "Stock_symbol": "ticker", "Url": "url"})
sample[["date", "ticker", "company", "headline", "url"]].to_csv(out_path, index=False)
print(f"wrote {len(sample):,} rows to {out_path}")
