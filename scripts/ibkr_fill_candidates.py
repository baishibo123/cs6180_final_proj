"""List the common-stock tickers whose news lacks FNSPID prices, as candidates for an IBKR fill (ADR-018 amendment).

Two groups, both over news dated 2013-10-01 .. 2023-12-31 and kept by resolve_universe except for prices:
  no_file  - the ticker has no FNSPID price file at all;
  partial  - it has a file, but the file does not cover every news date (ended early, starts late, gaps).
Output: a CSV with ticker, group, first and last news date, rows, and the point-in-time company name.

Usage: .venv/bin/python -m scripts.ibkr_fill_candidates OUT.csv
"""
import sys
import zipfile
from pathlib import Path

import pandas as pd

from pipeline.news_filter import load_news, resolve_universe
from pipeline.pit_directory import PitDirectory
from pipeline.return_join import price_members

root = Path(__file__).resolve().parents[1]
pit = PitDirectory.from_dirs(root / "data/reference", root / "data/reference/wayback")
raw = load_news(root / "data/fnspid/nasdaq_exteral_data.csv", "2013-10-01", "2023-12-31")
everything = set(raw["ticker"])
kept, _ = resolve_universe(raw, pit, everything)  # prices ignored here: every ticker "has" a file

zf = zipfile.ZipFile(root / "data/fnspid/prices/full_history.zip")
members = price_members(zf.namelist())
span = {}
for t in set(kept["ticker"]) & members.keys():
    d = pd.read_csv(zf.open(members[t]), usecols=lambda c: c.strip().lower() == "date")["date"]
    span[t] = (d.min(), d.max())

g = kept.groupby("ticker").agg(first=("date", "min"), last=("date", "max"), rows=("date", "size"),
                               company=("company", "last"))
g["group"] = "complete"
g.loc[~g.index.isin(members.keys()), "group"] = "no_file"
has = g.index.isin(members.keys())
starts = g.index.map(lambda t: span.get(t, ("", ""))[0])
ends = g.index.map(lambda t: span.get(t, ("", ""))[1])
late = has & ((g["first"].dt.strftime("%Y-%m-%d") < starts) | (g["last"].dt.strftime("%Y-%m-%d") >= ends))
g.loc[late, "group"] = "partial"
out = g[g["group"].ne("complete")].reset_index()
out.to_csv(sys.argv[1], index=False)
print(out["group"].value_counts().to_string(), "\nrows:", out.groupby("group")["rows"].sum().to_dict())
