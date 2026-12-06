"""Unit tests for pipeline.pit_directory and pipeline.news_filter (docs/cleaning-standard.md).

Cases come from headlines and directory entries seen in FNSPID and the Nasdaq Trader snapshots.
Run: .venv/bin/python -m pytest -q tests
"""
from collections import Counter

import pandas as pd
import pytest

from pipeline.news_filter import (drop_row_duplicates, is_list_headline, match_name, match_ticker,
                                  price_move_kind)
from pipeline.pit_directory import PitDirectory, classify_security, core_name, symbol_key


@pytest.mark.parametrize("name, expected", [
    ("Merck & Company, Inc. Common Stock", "Merck"),
    ("Exxon Mobil Corporation Common Stock", "Exxon Mobil"),
    ("Apple Inc. - Common Stock", "Apple"),
    ("Men's Wearhouse, Inc. (The) Common Stock", "Men's Wearhouse"),
    ("Alphabet Inc. - Class C Capital Stock", "Alphabet"),
    ("Berkshire Hathaway Inc. New Common Stock", "Berkshire Hathaway"),
    ("Gray Media, Inc. Class A Common Stock", "Gray Media"),
    ("The Goldman Sachs Group, Inc. Common Stock", "Goldman Sachs"),
    ("Coca-Cola Company (The) Common Stock", "Coca-Cola"),
    ("Procter & Gamble Company (The) Common Stock", "Procter & Gamble"),
    # Bare directory names (rule 11): trailing tags and repeated names
    ("AT&T Inc.", "AT&T"),
    ("Advance Auto Parts Inc Advance Auto Parts Inc W/I", "Advance Auto Parts"),
    ("Rosetta Stone Rosetta Stone, Inc.", "Rosetta Stone"),
    ("Eastman Kodak Company Common New", "Eastman Kodak"),
    ("Ovintiv Inc. (DE)", "Ovintiv"),
    ("Acuity Brands Inc (Holding Company)", "Acuity Brands"),
    ("American Tower Corporation (REIT) Common Stock", "American Tower"),
])
def test_core_name(name, expected):
    assert core_name(name) == expected


@pytest.mark.parametrize("name, is_etf, expected", [
    ("Brooge Energy Limited - Warrant", False, "warrant"),
    ("Arch Capital Group Ltd. - Depositary Shares, each Representing a 1/1,000th Interest in a 4.550% "
     "Non-Cumulative Preferred Share, Series G", False, "preferred"),
    ("Brighthouse Financial, Inc. - Junior Subordinated Debentures due 2058", False, "note_or_bond"),
    ("Sify Technologies Limited - American Depository Shares, each represented by one", False, "adr"),
    ("Northern Trust Corporation - Depository Shares", False, "preferred"),
    ("Nokia Corporation Sponsored American Depositary Shares", False, "adr"),
    ("Petroleo Brasileiro S.A.- Petrobras American Depositary Shares", False, "adr"),
    ("OceanFirst Financial Corp. - Depositary Shares", False, "preferred"),
    ("Arcelor Mittal NY Registry Shares NEW", False, "ordinary_shares"),
    ("Diamondback Energy, Inc. - Commmon Stock", False, "common"),
    ("MagneGas Corporation - Common Stcok", False, "common"),
    ("Cronos Group Inc. - Common Share", False, "common"),
    ("Logitech International S.A. - Registered Shares", False, "ordinary_shares"),
    ("Iterum Therapeutics plc - Ordinary Share", False, "ordinary_shares"),
    ("Gladstone Investment Corporation - Business Development Company", False, "fund"),
    ("NASDAQ TEST STOCK", False, "test"),
    ("SPDR S&P 500 ETF Trust", True, "fund"),
    ("Agilent Technologies, Inc. Common Stock", False, "common"),
    ("Pentair, Ltd. Registered Share", False, "ordinary_shares"),
    ("Corpbanca Sponsored Reg S GDR representing Common (Chile)", False, "adr"),
    # Rule 11: bare names (ADR-017)
    ("AT&T Inc.", False, "common"),
    ("Visa Inc.", False, "common"),
    ("Janus Capital Group, Inc. Cmn Stk", False, "common"),
    ("Ovintiv Inc. (DE)", False, "common"),
    ("Limited Brands, Inc.", False, "common"),
    ("Taiwan Semiconductor Manufacturing Company Ltd.", False, "foreign_name"),
    ("Total S.A.", False, "foreign_name"),
    ("Natuzzi, S.p.A.", False, "foreign_name"),
    ("Equinor ASA", False, "foreign_name"),
    ("Mobile TeleSystems PJSC", False, "foreign_name"),
    ("Allied World Assurance Company Holdings, AG (Switzerland)", False, "foreign_name"),
    ("Vermilion Energy Inc. Common (Canada)", False, "foreign_name"),
    ("ARMOUR Residential REIT, Inc.", False, "reit_lp_trust"),
    ("Brookfield Renewable Partners L.P.", False, "reit_lp_trust"),
    ("Crestwood Equity Partners LP", False, "reit_lp_trust"),
    ("BlackRock Municipal Income Trust", False, "reit_lp_trust"),
    ("PowerShares S&P SmallCap Financials Portfolio", False, "fund"),
    ("ProShares UltraPro QQQ", False, "fund"),
    ("Credit Suisse X-Links Gold Shares Covered Call ETNs due February 2, 2033", False, "fund"),
    ("Extended Stay America, Inc. - Paired Shares", False, "other"),
    ("Comcast Holdings ZONES", False, "other"),
    ("Telephone and Data Systems, Inc. Sr Nt", False, "other"),
    ("Tennessee Valley Authority", False, "other"),
    # The foreign, REIT and L.P. markers apply to "Common Stock" names too; "Trust" does not (ADR-017 amendment)
    ("Schlumberger N.V. Common Stock", False, "foreign_name"),
    ("Novartis AG Common Stock", False, "foreign_name"),
    ("Marvell Technology Group Ltd. - Common Stock", False, "foreign_name"),
    ("Garmin Ltd. Common Stock (Switzerland)", False, "foreign_name"),
    ("American Tower Corporation (REIT) Common Stock", False, "reit_lp_trust"),
    ("Wheeler Real Estate Investment Trust, Inc. - Common Stock", False, "reit_lp_trust"),
    ("Enterprise Products Partners L.P. Common Stock", False, "reit_lp_trust"),
    ("Northern Trust Corporation - Common Stock", False, "common"),
    ("Cronos Group Inc. - Common Share", False, "common"),
    ("Kosmos Energy Ltd. Common Shares (DE)", False, "common"),
    ("New Fortress Energy LLC - Class A Shares Representing Limited Liability Company Interests", False, "common"),
])
def test_classify_security(name, is_etf, expected):
    assert classify_security(name, is_etf) == expected


def test_symbol_key():
    assert symbol_key(" brk.b ") == "BRK-B"
    assert symbol_key("GTN-A") == "GTN-A"


@pytest.mark.parametrize("title, ticker, expected", [
    ("Will Wyndham Worldwide (WYN) Keep the Earnings Streak Alive? - Analyst Blog", "CHH", None),
    ("Will Wyndham Worldwide (WYN) Keep the Earnings Streak Alive? - Analyst Blog", "WYN", "ticker"),
    ("Have NorthWestern Corporation (NASDAQ:NWE) Insiders Been Selling Their Stock?", "NWE", "ticker"),
    ("Exxon Mobil (NYSE: XOM) Raises Dividend", "XOM", "ticker"),
    ("The Vetr community has upgraded $BRKR to 3-Stars.", "BRKR", "ticker"),
    ("Berkshire (BRK.B) Adds to Apple Stake", "BRK-B", "ticker"),
    ("AMC Bites the MoviePass Bullet", "AMC", "bare_ticker"),
    ("AMC BITES THE MOVIEPASS BULLET", "AMC", None),
    ("GE Shares Fall", "GE", None),
])
def test_match_ticker(title, ticker, expected):
    assert match_ticker(title, ticker) == expected


FWC = Counter({"korn/ferry": 1, "ringcentral": 1, "monster": 2, "general": 40, "goldman": 2, "the": 9})


@pytest.mark.parametrize("title, company, expected", [
    ("Korn/Ferry beats by $0.05, beats on revenue", "Korn/Ferry International", "first_word"),
    ("RingCentral Sees Q3 Adj. EPS $0.18-$0.20 vs $0.18 Est.", "Ringcentral", "name"),
    ("UBS Downgrades Monster Beverage Corporation to Neutral, Lowers PT to $73.00", "Monster Beverage", "name"),
    ("5 Best Stocks to Buy on Powell Testimony", "Progressive", None),
    ("Here's What To Expect From FedEx Stock As It Reports Q4 Results", "CSX", None),
    ("General Motors Recalls 1 Million Cars", "General Electric", None),
    ("progressive policies weigh on insurers", "Progressive", None),
    ("Goldman Sachs Beats on Trading Revenue", "Goldman Sachs", "name"),
    ("Goldman Raises Price Target on Apple", "Goldman Sachs", "first_word"),
    ("Coca-Cola Earnings Top Estimates", "Coca-Cola", "name"),
])
def test_match_name(title, company, expected):
    assert match_name(title, company, FWC) == expected


def test_list_headline():
    assert is_list_headline("Notable Thursday Option Activity: SONO, SPCE, RNG")
    assert is_list_headline("VO, DXCM, LULU, DOCU: ETF Inflow Alert")
    assert not is_list_headline("Apple, Google Rise on AI Hopes")


@pytest.mark.parametrize("title, expected", [
    ("Avery Dennison Corporation (AVY) in Focus: Stock Jumps 5.3% - Tale of the Tape", "single_move"),
    ("Why Is MKS Instruments (MKSI) Down 1.2% Since Last Earnings Report?", "single_move"),
    ("Oversold Conditions For Integra LifeSciences Holdings (IART)", "technical"),
    ("UNFI Makes Bullish Cross Above Critical Moving Average", "technical"),
    ("CME Group Hits 52-Week High: Can the Bull Run Continue?", "new_high_low"),
    ("Pre-Market Most Active for Nov 16, 2023 : BABA, SQQQ, M, WMT, TSLA", "list"),
    ("Steven Madden Raises Quarterly Dividend From $0.13 To $0.14/Share", "none"),
    ("Pfenex Shares Halted News Pending", "none"),
])
def test_price_move_kind(title, expected):
    assert price_move_kind(title) == expected


def test_drop_row_duplicates_keeps_reprints():
    d = pd.Timestamp("2015-11-19")
    rows = pd.DataFrame({
        "ticker": ["BRKR", "BRKR", "BRKR"], "date": [d, d, d],
        "url": ["https://a/1", "https://a/1", "https://b/2"],
        "headline": ["Same story", "Same story", "Same story"],
    })
    out = drop_row_duplicates(rows)
    assert list(out["url"]) == ["https://a/1", "https://b/2"]


def test_pit_resolve_nearest_within_gap():
    entries = pd.DataFrame({
        "key": ["SNDK", "SNDK"], "name": ["SanDisk Corporation - Common Stock", "Sandisk Corporation - Common Stock"],
        "is_etf": [False, False], "exchange": ["Q", "Q"],
        "snapshot": [pd.Timestamp("2015-01-20"), pd.Timestamp("2026-11-27")],
    })
    pit = PitDirectory(entries)
    rows = pd.DataFrame({"key": ["SNDK", "SNDK", "XXXX"],
                         "date": pd.to_datetime(["2014-09-09", "2020-06-01", "2014-09-09"])})
    out = pit.resolve(rows, max_gap_years=3)
    assert out.loc[0, "security_name"].startswith("SanDisk")
    assert pd.isna(out.loc[1, "security_name"])  # 5+ years from either snapshot
    assert pd.isna(out.loc[2, "security_name"])  # unknown symbol
    assert out.loc[0, "listing_gap_years"] == pytest.approx(0.36, abs=0.01)
