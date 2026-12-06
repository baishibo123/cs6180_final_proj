"""Unit tests for pipeline.analysis (ADR-006, ADR-007, ADR-021), on synthetic data.

Run: .venv/bin/python -m pytest -q tests
"""
import numpy as np
import pandas as pd

from pipeline.analysis import (CONTRASTS, block_indices, block_weights, decile_means, firm_sessions, label_score,
                               ranks, summarize)


def _fs(n: int, session: str = "2020-01-02", score=None, excess=None) -> pd.DataFrame:
    """n firm-sessions of one session; every contrast gets the same score unless given."""
    score = np.arange(n, dtype=float) if score is None else np.asarray(score, dtype=float)
    excess = score / 100 if excess is None else np.asarray(excess, dtype=float)
    d = pd.DataFrame({"session": pd.Timestamp(session), "ticker": [f"T{i:03d}" for i in range(n)], "excess": excess})
    for c in CONTRASTS:
        d[c] = score
    return d


def test_label_score_renormalizes_the_three_labels():
    t = pd.DataFrame({"lp_good": np.log([0.6, 0.1]), "lp_bad": np.log([0.2, 0.1]), "label_mass": [0.8, 1.0]})
    assert np.allclose(label_score(t), [0.5, 0.0])


def test_firm_sessions_average_the_kept_headlines_and_keep_usable_returns_only():
    h = pd.DataFrame({"session": pd.to_datetime(["2020-01-02"] * 4), "ticker": ["A", "A", "B", "C"]})
    for c in CONTRASTS:
        h[c] = [1.0, 0.0, -1.0, 0.5]
    fr = pd.DataFrame({"ticker": ["A", "B", "C"], "session": pd.to_datetime(["2020-01-02"] * 3),
                       "excess": [0.01, -0.02, 0.0], "usable": [True, True, False],
                       "low_price": False, "extreme_move": False})
    fs = firm_sessions(h, fr)
    assert fs["ticker"].tolist() == ["A", "B"]                  # C has no usable return
    assert fs.set_index("ticker").loc["A", "y-1"] == 0.5         # mean over A's two headlines
    assert fs.set_index("ticker").loc["A", "n_headlines"] == 2
    kept = firm_sessions(h, fr, keep=pd.Series([True, False, False, True]))
    assert kept["ticker"].tolist() == ["A"] and kept["y-1"].tolist() == [1.0]   # B has no kept headline


def test_ranks_break_ties_by_ticker_and_drop_small_sessions():
    d = pd.concat([_fs(5, score=[1, 1, 0, 2, 1]), _fs(3, session="2020-01-03")])
    r = ranks(d, "y-1", min_n=4)
    assert r["session"].nunique() == 1
    assert r["ticker"].tolist() == ["T002", "T000", "T001", "T004", "T003"]
    assert r["rank"].tolist() == [1, 2, 3, 4, 5]


def test_decile_means_split_sorted_firms_into_ten_equal_groups():
    m = decile_means(_fs(50), "y-1", min_n=50)
    assert list(m.columns) == [f"D{i}" for i in range(1, 11)]
    # scores 0..49, excess = score / 100: decile k holds scores 5(k-1)..5k-1, mean 5k - 3
    assert np.allclose(m.iloc[0].to_numpy(), (5 * np.arange(1, 11) - 3) / 100)


def test_block_indices_are_runs_of_consecutive_sessions_and_reproducible():
    idx = block_indices(100, block=21, draws=50, seed=0)
    assert idx.shape == (50, 100) and idx.min() >= 0 and idx.max() <= 99
    runs = idx[:, :84].reshape(50, 4, 21)
    assert (np.diff(runs, axis=2) == 1).all()                    # each block is consecutive
    assert np.array_equal(idx, block_indices(100, block=21, draws=50, seed=0))
    w = block_weights(100, block=21, draws=50, seed=0)
    assert np.allclose(w.sum(axis=1), 100)


def test_summarize_skips_missing_sessions_and_keeps_dates_in_groups():
    m = pd.DataFrame({"a": [1.0, 3.0, np.nan, 5.0], "b": [0.0, 0.0, 1.0, 1.0]},
                     index=pd.to_datetime(["2019-01-02", "2019-06-03", "2020-01-02", "2020-06-01"]))
    one = np.ones((3, 4))                                        # every resample equal to the sample
    s = summarize(m, one).set_index("stat")
    assert np.isclose(s.loc["a", "mean"], 3.0) and s.loc["a", "sessions"] == 3
    assert np.isclose(s.loc["a", "lo"], 3.0) and np.isclose(s.loc["a", "hi"], 3.0)
    by = summarize(m, one, groups=pd.Series(m.index.year, index=m.index)).set_index(["group", "stat"])
    assert np.isclose(by.loc[(2019, "a"), "mean"], 2.0) and np.isclose(by.loc[(2020, "a"), "mean"], 5.0)
    assert np.isclose(by.loc[(2020, "b"), "mean"], 1.0)
    w = np.array([[2.0, 0.0, 0.0, 2.0]])                         # a resample holding sessions 1 and 4 twice
    assert np.isclose(summarize(m, w).set_index("stat").loc["a", "lo"], 3.0)
