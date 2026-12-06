"""Unit test for scripts.ibkr_accept (ADR-018 amendment).

Run: .venv/bin/python -m pytest -q tests
"""
import pandas as pd

from scripts.ibkr_accept import accepted


def test_accepted_needs_bars_a_name_match_and_a_us_exchange():
    m = pd.DataFrame({
        "ticker": ["A", "B", "C", "D", "E"],
        "status": ["ok", "ok", "ok", "no_bars", "unresolved"],
        "name_match": [True, True, False, True, False],
        "primary_exchange": ["NASDAQ", "PINK", "NYSE", "NYSE", None],
    })
    assert m.loc[accepted(m), "ticker"].tolist() == ["A"]
