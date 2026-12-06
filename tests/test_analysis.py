"""Unit tests for pipeline.analysis (ADR-006, ADR-007, ADR-021), on synthetic data.

Run: .venv/bin/python -m pytest -q tests
"""
import numpy as np
import pandas as pd

from pipeline.analysis import (CONTRASTS, TESTS, _split, block_indices, block_weights, decile_means, firm_sessions,
                               half_spread, kind_shares, label_score, lm_layout, ranks, session_matrix, summarize)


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


def test_half_spread_leaves_the_middle_of_an_odd_session_out():
    d = _fs(11, excess=[0, 0, 0, 0, 0, 99, 1, 1, 1, 1, 1])     # the middle firm (rank 6) carries 99
    assert np.isclose(half_spread(d, "y-1", min_n=10).iloc[0], 1.0)
    assert half_spread(d, "y-1", min_n=12).empty


def test_lm_layout_groups_by_tone_sign_and_matches_breadth_on_s():
    d = _fs(10, excess=[-5, -4, 0, 0, 0, 0, 0, 0, 3, 4])
    d["lm"] = [-1, 0, 0, 0, 0.5, 0, 0, 0, 0, -0.2]              # 2 negative, 1 positive, 7 none
    out = lm_layout(d, min_n=10).iloc[0]
    assert (out["n_neg"], out["n_pos"]) == (2, 1)
    assert np.isclose(out["neg"], (-5 + 4) / 2) and np.isclose(out["pos"], 0.0)
    assert np.isclose(out["spread"], 0.5)
    # s ranks firms 0..9 by index: the 2 lowest hold -5, -4, the 1 highest holds 4
    assert np.isclose(out["matched"], 4 - (-4.5)) and np.isclose(out["diff"], 8.5 - 0.5)


def test_kind_shares_compare_the_extreme_deciles_with_all_ranked_headlines():
    fs = _fs(50)
    h = fs[["session", "ticker"]].assign(kind=["single_move"] * 5 + ["none"] * 45, is_list=[False] * 45 + [True] * 5)
    k = kind_shares(h, fs, "y-1").set_index(["group", "tag"])["share"]
    assert k[("D1", "kind:single_move")] == 1.0 and k[("all", "kind:single_move")] == 0.1
    assert k[("D10", "list_headline")] == 1.0 and k[("D1", "list_headline")] == 0.0


def test_session_matrix_differences_the_tests_within_sessions():
    days = pd.bdate_range("2020-01-02", periods=3)
    parts = []
    for i, day in enumerate(days):
        d = _fs(60, session=str(day.date()), excess=np.arange(60) / 100 * (i + 1))
        d["y"] = -d["y-1"]                                       # vintage y ranks the other way round
        d["lm"] = np.sign(np.arange(60) - 30.0)
        d["kind"], d["is_list"] = "none", False
        parts.append(d)
    fs = pd.concat(parts, ignore_index=True).assign(n_headlines=1, low_price=False, extreme_move=False)
    sets = {k: fs for k in ("all", "no_price_move", "no_list", "no_tails", "price_move_only", "list_only")}
    m, sizes = session_matrix(sets)
    assert len(m) == 3 and set(TESTS) <= {c.split("|")[1] for c in m.columns if c.startswith("all|t")}
    assert np.allclose(m["all|t2"], m["all|y|spread"] - m["all|y-1|spread"])
    assert np.allclose(m["all|t2"], -2 * m["all|y-1|spread"])
    assert (sizes["n_neg"] == 30).all() and (sizes["n_pos"] == 29).all()
    parsed = _split(summarize(m[["all|y-1|D1", "all|t1"]], np.ones((2, 3)))).set_index("stat")
    assert parsed.loc["D1", "contrast"] == "y-1" and pd.isna(parsed.loc["t1", "contrast"])
