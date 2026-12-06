"""Fetch IBKR daily bars (TRADES, regular hours, 2013-2023) for the fill candidates (ADR-018 amendment).

Reads the candidate CSV from scripts/ibkr_fill_candidates.py and writes one CSV per resolved ticker
(date, open, close, volume) plus manifest.csv with the IBKR contract and a name check against our
point-in-time company name. Tickers IBKR cannot resolve (mostly delisted) are recorded and skipped.
scripts/ibkr_accept.py then writes the tickers the fill uses (it drops OTC contracts and name mismatches).
Resumable: tickers already in the manifest are skipped. Read-only API session.

Usage: .venv/bin/python -m scripts.ibkr_fetch_daily data/ibkr/candidates.csv data/ibkr
"""
import re
import sys
from pathlib import Path

import pandas as pd
from ib_async import IB, Stock

from scripts.ibkr_accept import US_EXCHANGES


def words(s: str) -> list[str]:
    return [w for w in re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split() if w not in {"the", "inc", "corp", "co"}]


def name_match(company: str, long_name: str) -> bool:
    """Our first name word appears among IBKR's long-name words (or vice versa)."""
    a, b = words(company), words(long_name)
    return bool(a and b) and (a[0] in b or b[0] in a)


def main() -> None:
    cand = pd.read_csv(sys.argv[1])
    out = Path(sys.argv[2])
    (out / "daily").mkdir(parents=True, exist_ok=True)
    man_path = out / "manifest.csv"
    done = set(pd.read_csv(man_path)["ticker"]) if man_path.exists() else set()
    ib = IB()
    ib.connect("127.0.0.1", 7496, clientId=62, readonly=True, timeout=20)
    rows = []
    for i, r in enumerate(cand.itertuples(), 1):
        if r.ticker in done:
            continue
        rec = {"ticker": r.ticker, "group": r.group, "company": r.company, "status": "unresolved",
               "con_id": None, "primary_exchange": None, "long_name": None, "name_match": False,
               "bars": 0, "first_bar": None, "last_bar": None}
        try:
            cds = ib.reqContractDetails(Stock(r.ticker.replace("-", " "), "SMART", "USD"))
            cds = [d for d in cds if d.contract.primaryExchange in US_EXCHANGES] or cds
            if cds:
                d = cds[0]
                rec.update(con_id=d.contract.conId, primary_exchange=d.contract.primaryExchange,
                           long_name=d.longName, name_match=name_match(r.company, d.longName))
                bars = ib.reqHistoricalData(d.contract, endDateTime="20231231 23:59:59 US/Eastern",
                                            durationStr="11 Y", barSizeSetting="1 day", whatToShow="TRADES",
                                            useRTH=True, formatDate=1, timeout=90)
                if bars:
                    df = pd.DataFrame([{"date": str(b.date), "open": b.open, "close": b.close,
                                        "volume": b.volume} for b in bars])
                    df.to_csv(out / "daily" / f"{r.ticker}.csv", index=False)
                    rec.update(status="ok", bars=len(df), first_bar=df["date"].min(), last_bar=df["date"].max())
                else:
                    rec["status"] = "no_bars"
        except Exception as e:  # keep going; the manifest records the failure
            rec["status"] = f"error: {type(e).__name__}"
        rows.append(rec)
        if len(rows) >= 25 or i == len(cand):
            pd.DataFrame(rows).to_csv(man_path, mode="a", header=not man_path.exists(), index=False)
            rows = []
            print(i, "of", len(cand), flush=True)
    if rows:
        pd.DataFrame(rows).to_csv(man_path, mode="a", header=not man_path.exists(), index=False)
    ib.disconnect()


if __name__ == "__main__":
    main()
