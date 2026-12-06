"""Unit tests for pipeline.lm_baseline (ADR-007). Run: .venv/bin/python -m pytest -q tests"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.lm_baseline import LM_FILE, headline_tone, listed, load_lists

REAL = Path(__file__).resolve().parents[1] / "data" / "lm" / LM_FILE


def test_listed_keeps_words_added_by_the_year_and_words_removed_after_it():
    flags = pd.Series([2009, 2013, 2014, -2020, -2013, -2012, 0])
    assert listed(flags, 2013).tolist() == [True, True, False, True, False, False, False]


def test_load_lists_filters_by_year_keeps_na_words_and_checks_the_pin(tmp_path):
    csv = tmp_path / "dict.csv"
    pd.DataFrame({"Word": ["GAIN", "NA", "LOSS", "CYBERATTACK", "LATE", "NULL", "TABLE"],
                  "Positive": [2009, 2011, 0, 0, 0, 0, 0],
                  "Negative": [0, 0, 2009, 2014, -2020, 2012, 0],
                  "Uncertainty": [0] * 7}).to_csv(csv, index=False)
    pos, neg = load_lists(csv, as_of=2013, sha256=None)
    assert pos == {"GAIN", "NA"}                    # NA is a word, not a missing value
    assert neg == {"LOSS", "LATE", "NULL"}          # added 2014: out; removed 2020: in
    with pytest.raises(ValueError, match="sha256"):
        load_lists(csv, sha256="0" * 64)


def test_headline_tone_counts_words_case_free_and_scores_zero_without_list_words():
    pos, neg = frozenset({"GAINS", "STRONG"}), frozenset({"MISSES", "LOSS"})
    h = pd.Series(["Acme gains on strong sales", "Acme misses; loss widens", "Acme Gains, Misses",
                   "Acme names a new CEO", "GAINS gains loss", "strongly"])
    t = headline_tone(h, pos, neg)
    assert t["P"].tolist() == [2, 0, 1, 0, 2, 0]
    assert t["N"].tolist() == [0, 2, 1, 0, 1, 0]
    assert np.allclose(t["tone"], [1, -1, 0, 0, 1 / 3, 0])  # "strongly" is not "STRONG"


@pytest.mark.skipif(not REAL.exists(), reason="dictionary not on disk")
def test_the_pinned_dictionary_gives_the_recorded_end_2013_lists():
    pos, neg = load_lists(REAL)
    assert (len(pos), len(neg)) == (354, 2329)                 # verified-facts §13
    assert {"GREAT", "BENEFIT"} <= pos and {"LATE", "CRITICAL"} <= neg
    assert "CYBERATTACK" not in neg
