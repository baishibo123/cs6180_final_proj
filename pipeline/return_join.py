"""return_join: the next-session open-to-close return for each (ticker, news date) (ADR-006, ADR-019).

A headline dated d is matched to the first trading session strictly after d, so news from weekends and
holidays rolls to the next session. The return is close / open - 1 of that session. FNSPID's open and close
are split-adjusted on one basis, and the dividend-adjusted `adj close` is never mixed in.
Rows are tagged, never dropped.

Usage (from the project root):
  .venv/bin/python -m pipeline.return_join --headlines data/processed/headlines_20131001_20231231.parquet \
      --prices data/fnspid/prices/full_history.zip --fill data/ibkr --out data/processed
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from pipeline.pit_directory import symbol_key

MARKET = "SPY"        # its sessions are the trading calendar; its open-to-close return is stored per row
LOW_PRICE = 5.0       # tag: session open below $5
EXTREME_MOVE = 0.5    # tag: |open-to-close return| above 50%
PRICE_COLUMNS = ["date", "open", "close", "volume"]


def price_members(names: list[str]) -> dict[str, str]:
    """Ticker key -> zip member, e.g. 'BRK-B' -> 'full_history/BRK.B.csv'; skips macOS metadata entries."""
    out = {}
    for name in names:
        p = PurePosixPath(name)
        if p.parts[0] == "full_history" and p.suffix == ".csv" and not p.name.startswith("._"):
            out[symbol_key(p.stem)] = name
    return out


def load_prices(zip_path: Path, tickers: set[str], start: str, end: str) -> pd.DataFrame:
    """Daily rows (ticker, session, open, close, volume) between start and end for tickers that have a file."""
    parts = []
    with zipfile.ZipFile(zip_path) as zf:
        members = price_members(zf.namelist())
        for t in sorted(tickers & members.keys()):
            df = pd.read_csv(zf.open(members[t]), usecols=lambda c: c.strip().lower() in PRICE_COLUMNS)
            df.columns = [c.strip().lower() for c in df.columns]
            df = df[(df["date"] >= start) & (df["date"] <= end)]
            parts.append(df.assign(ticker=t))
    p = pd.concat(parts, ignore_index=True)
    p["session"] = pd.to_datetime(p["date"], format="%Y-%m-%d").astype("datetime64[ns]")
    return p[["ticker", "session", "open", "close", "volume"]].drop_duplicates(["ticker", "session"])


def load_fill_prices(fill_dir: Path, tickers: set[str], start: str, end: str) -> pd.DataFrame:
    """IBKR daily rows (ADR-018 amendment) for tickers in fill_dir/price_tickers.txt, from fill_dir/daily/<T>.csv."""
    accepted = {symbol_key(s) for s in (fill_dir / "price_tickers.txt").read_text().splitlines()
                if s.strip() and not s.startswith("#")}
    parts = []
    for t in sorted(tickers & accepted):
        f = fill_dir / "daily" / f"{t}.csv"
        if f.exists():
            df = pd.read_csv(f, dtype={"date": str})
            parts.append(df[(df["date"] >= start) & (df["date"] <= end)].assign(ticker=t))
    if not parts:
        return pd.DataFrame(columns=["ticker", "session", "open", "close", "volume"])
    p = pd.concat(parts, ignore_index=True)
    p["session"] = pd.to_datetime(p["date"], format="%Y-%m-%d").astype("datetime64[ns]")
    return p[["ticker", "session", "open", "close", "volume"]]


def combine_prices(primary: pd.DataFrame, fill: pd.DataFrame) -> pd.DataFrame:
    """FNSPID rows win; fill rows only add (ticker, session) pairs FNSPID lacks. Adds price_source."""
    a = primary.assign(price_source="fnspid")
    b = fill.assign(price_source="ibkr")
    return pd.concat([a, b], ignore_index=True).drop_duplicates(["ticker", "session"], keep="first")


def session_calendar(prices: pd.DataFrame) -> pd.DatetimeIndex:
    """Trading sessions: the dates in the market ETF's file."""
    return pd.DatetimeIndex(np.sort(prices.loc[prices["ticker"].eq(MARKET), "session"].unique()))


def next_session(dates: pd.Series, sessions: pd.DatetimeIndex) -> pd.Series:
    """First session strictly after each date; NaT after the last session."""
    s = sessions.to_numpy(dtype="datetime64[ns]")
    idx = np.searchsorted(s, dates.to_numpy(dtype="datetime64[ns]"), side="right")
    ok = idx < len(s)
    out = np.full(len(dates), np.datetime64("NaT", "ns"))
    out[ok] = s[idx[ok]]
    return pd.Series(out, index=dates.index)


def next_session_return(headlines: pd.DataFrame, prices: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per (ticker, date) of `headlines` with the next session's open-to-close return and its tags.

    price_status: ok; no_price (no row for that session: halted, delisted, or a gap in the file);
    no_trade (zero volume); bad_price (open or close <= 0). Only 'ok' rows carry ret_oc.
    """
    out = headlines[["ticker", "date"]].drop_duplicates().reset_index(drop=True)
    out["session"] = next_session(out["date"], sessions)
    out = out.merge(prices, on=["ticker", "session"], how="left")
    mkt = prices[prices["ticker"].eq(MARKET)].set_index("session")
    out["market_ret_oc"] = out["session"].map(mkt["close"] / mkt["open"] - 1)
    out["price_status"] = np.select(
        [out["open"].isna() | out["close"].isna(), out["volume"].eq(0), out["open"].le(0) | out["close"].le(0)],
        ["no_price", "no_trade", "bad_price"], default="ok")
    ok = out["price_status"].eq("ok")
    out["ret_oc"] = np.where(ok, out["close"] / out["open"] - 1, np.nan)
    if "price_source" in out:
        out.loc[~ok, "price_source"] = None
    out["low_price"] = ok & out["open"].lt(LOW_PRICE)
    out["extreme_move"] = ok & out["ret_oc"].abs().gt(EXTREME_MOVE)
    return out


def summary(returns: pd.DataFrame) -> pd.DataFrame:
    """Counts by news year: (ticker, date) pairs, price_status, and tags among 'ok' rows."""
    r = returns.assign(year=returns["date"].dt.year)
    rep = r.groupby(["year", "price_status"]).size().unstack(fill_value=0)
    rep.insert(0, "pairs", r.groupby("year").size())
    rep["low_price"] = r.groupby("year")["low_price"].sum()
    rep["extreme_move"] = r.groupby("year")["extreme_move"].sum()
    rep.loc["total"] = rep.sum()
    return rep.astype(int)


def run(headlines_path: Path, zip_path: Path, out_dir: Path, fill_dir: Path | None = None) -> pd.DataFrame:
    headlines = pd.read_parquet(headlines_path, columns=["ticker", "date"])
    first, last = headlines["date"].min(), headlines["date"].max()
    start, end = first.strftime("%Y-%m-%d"), (last + pd.Timedelta(days=14)).strftime("%Y-%m-%d")  # room for d+1
    tickers = set(headlines["ticker"]) | {MARKET}
    prices = load_prices(zip_path, tickers, start, end)
    if fill_dir is not None:
        prices = combine_prices(prices, load_fill_prices(fill_dir, tickers - {MARKET}, start, end))
    returns = next_session_return(headlines, prices, session_calendar(prices))
    out_dir.mkdir(parents=True, exist_ok=True)
    name = headlines_path.name.replace("headlines_", "returns_")
    returns.sort_values(["date", "ticker"]).to_parquet(out_dir / name, index=False)
    return summary(returns)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--headlines", type=Path, required=True)
    p.add_argument("--prices", type=Path, required=True)
    p.add_argument("--fill", type=Path, default=None,
                   help="IBKR fill folder with price_tickers.txt and daily/ (ADR-018 amendment)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(run(a.headlines, a.prices, a.out, a.fill).to_string())


if __name__ == "__main__":
    main()
