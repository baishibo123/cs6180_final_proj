"""Unit tests for pipeline.return_join (ADR-019).

Run: .venv/bin/python -m pytest -q tests
"""
import numpy as np
import pandas as pd
import pytest

from pipeline.return_join import next_session, next_session_return, price_members

# 2020-09-03 is left out on purpose, as if it were a holiday.
SESSIONS = pd.DatetimeIndex(pd.to_datetime(["2020-08-28", "2020-08-31", "2020-09-01", "2020-09-02", "2020-09-04"]))


def test_price_members_skips_macos_metadata():
    names = ["full_history/", "__MACOSX/._full_history", "full_history/BRK.B.csv", "full_history/AAPL.csv",
             "__MACOSX/full_history/._AAPL.csv"]
    assert price_members(names) == {"BRK-B": "full_history/BRK.B.csv", "AAPL": "full_history/AAPL.csv"}


def test_next_session_is_strictly_after_the_news_date():
    # Friday, Saturday, Sunday -> Monday; the day before a holiday skips it; the last session has no next one
    dates = pd.Series(pd.to_datetime(["2020-08-28", "2020-08-29", "2020-08-30", "2020-09-02", "2020-09-04"]))
    out = next_session(dates, SESSIONS).dt.strftime("%Y-%m-%d").fillna("NaT")
    assert list(out) == ["2020-08-31", "2020-08-31", "2020-08-31", "2020-09-04", "NaT"]


def test_next_session_return_statuses_and_tags():
    s = pd.Timestamp("2020-08-31")
    prices = pd.DataFrame({
        "ticker": ["SPY", "AAA", "BBB", "CCC", "DDD"],
        "session": [s] * 5,
        "open": [100.0, 10.0, 3.0, 0.0, 20.0],
        "close": [101.0, 11.0, 6.0, 1.0, 20.0],
        "volume": [1e6, 1e5, 1e5, 1e5, 0.0],
    })
    sessions = pd.DatetimeIndex([pd.Timestamp("2020-08-28"), s])
    headlines = pd.DataFrame({"ticker": ["AAA", "AAA", "BBB", "CCC", "DDD", "EEE"],
                              "date": pd.to_datetime(["2020-08-28"] * 6)})
    out = next_session_return(headlines, prices, sessions).set_index("ticker")
    assert len(out) == 5  # one row per (ticker, date)
    assert out["price_status"].to_dict() == {"AAA": "ok", "BBB": "ok", "CCC": "bad_price", "DDD": "no_trade",
                                             "EEE": "no_price"}
    assert out.loc["AAA", "ret_oc"] == pytest.approx(0.1)
    assert out.loc["AAA", "market_ret_oc"] == pytest.approx(0.01)
    assert not out.loc["AAA", "low_price"] and not out.loc["AAA", "extreme_move"]
    assert out.loc["BBB", "low_price"] and out.loc["BBB", "extreme_move"]  # open $3, +100%
    assert np.isnan(out.loc["CCC", "ret_oc"]) and np.isnan(out.loc["EEE", "ret_oc"])


def test_combine_prices_keeps_fnspid_and_fills_gaps():
    from pipeline.return_join import combine_prices
    d1, d2 = pd.Timestamp("2021-03-01"), pd.Timestamp("2021-03-02")
    cols = ["ticker", "session", "open", "close", "volume"]
    fnspid = pd.DataFrame([["AAA", d1, 10.0, 11.0, 1.0]], columns=cols)
    ibkr = pd.DataFrame([["AAA", d1, 99.0, 99.0, 1.0], ["AAA", d2, 20.0, 21.0, 1.0]], columns=cols)
    out = combine_prices(fnspid, ibkr).set_index("session")
    assert out.loc[d1, "open"] == 10.0 and out.loc[d1, "price_source"] == "fnspid"
    assert out.loc[d2, "open"] == 20.0 and out.loc[d2, "price_source"] == "ibkr"
