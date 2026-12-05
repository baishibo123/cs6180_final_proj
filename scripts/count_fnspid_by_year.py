"""Count FNSPID news records per year and per month (2021-2023), with and without a ticker.

Usage: python -I scripts/count_fnspid_by_year.py data/fnspid/nasdaq_exteral_data.csv
"""
import sys
from collections import Counter

import pandas as pd

path = sys.argv[1]
header = pd.read_csv(path, nrows=0).columns
date_col = next(c for c in header if c.lower() == "date")
ticker_col = next((c for c in header if c.lower() in ("stock_symbol", "ticker", "symbol")), None)
print(f"columns: {list(header)}\nusing date={date_col!r}, ticker={ticker_col!r}")

by_year, by_month, by_year_ticker, by_month_ticker = Counter(), Counter(), Counter(), Counter()
usecols = [date_col] + ([ticker_col] if ticker_col else [])
for chunk in pd.read_csv(path, usecols=usecols, chunksize=1_000_000):
    dates = pd.to_datetime(chunk[date_col], errors="coerce", utc=True)
    by_year.update(dates.dt.year.dropna().astype(int))
    is_recent = dates.dt.year >= 2021
    by_month.update(dates[is_recent].dt.strftime("%Y-%m"))
    if ticker_col:
        has_ticker = chunk[ticker_col].notna()
        by_year_ticker.update(dates[has_ticker].dt.year.dropna().astype(int))
        by_month_ticker.update(dates[is_recent & has_ticker].dt.strftime("%Y-%m"))

print("\nyear  all_records  with_ticker")
for y in sorted(by_year):
    print(f"{y}  {by_year[y]:>11,}  {by_year_ticker.get(y, 0):>11,}")
print("\nmonth    all_records  with_ticker")
for m in sorted(by_month):
    print(f"{m}  {by_month[m]:>11,}  {by_month_ticker.get(m, 0):>11,}")
print(f"\nmax date: check last month above (expected ~2023-12)")
