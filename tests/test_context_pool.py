"""Unit tests for pipeline.context_pool (ADR-005, ADR-016).

Run: .venv/bin/python -m pytest -q tests
"""
import math
import re
from collections import Counter

import numpy as np
import pandas as pd

from pipeline.context_pool import PoolSpec, placebo_context, rank_pool


def frame(rows):
    """rows: (row_id, date, headline) tuples -> the input rank_pool reads."""
    return pd.DataFrame({"row_id": [r[0] for r in rows], "date": pd.to_datetime([r[1] for r in rows]),
                         "headline": [r[2] for r in rows]})


def candidates(out, row_id):
    return out[out["row_id"] == row_id].sort_values("rank")["ctx_row_id"].tolist()


def test_pool_is_the_92_days_before_the_news_day():
    out = rank_pool(frame([
        (1, "2013-09-30", "acme widget recall"),   # 93 days before 2014-01-01: expired
        (2, "2013-10-01", "acme widget sales"),    # 92 days before: in the pool
        (3, "2013-12-31", "acme widget lawsuit"),
        (4, "2014-01-01", "acme widget probe"),    # same day: not in the pool
        (5, "2014-01-01", "acme widget news"),
    ]))
    assert sorted(candidates(out, 5)) == [2, 3]
    assert sorted(candidates(out, 4)) == [2, 3]
    assert set(out["row_id"]) == {4, 5}  # rows before 2014 are pool only


def test_pool_keeps_the_earliest_copy_and_drops_the_items_own_text():
    out = rank_pool(frame([
        (10, "2014-03-01", "Beta Corp wins contract"),
        (11, "2014-03-05", "BETA CORP WINS CONTRACT!"),  # the same text, later
        (12, "2014-03-03", "Beta Corp stock falls"),
        (13, "2014-03-10", "beta corp wins contract"),
        (14, "2014-03-10", "Beta Corp contract details"),
    ]))
    assert candidates(out, 13) == [12]
    assert sorted(candidates(out, 14)) == [10, 12]


def test_bm25_uses_statistics_of_the_pool_only():
    out = rank_pool(frame([
        (20, "2014-01-01", "alpha beta"),          # outside the window of row 23: does not count in IDF
        (21, "2014-05-01", "alpha gamma"),
        (22, "2014-05-02", "delta gamma epsilon"),
        (23, "2014-06-01", "alpha"),
    ]))
    got = out[out["row_id"] == 23]
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))   # N = 2 pool texts, alpha in 1
    tf = 1 * 2.2 / (1 + 1.2 * (0.25 + 0.75 * 2 / 2.5))  # f = 1, |D| = 2, avgdl = 2.5
    assert got["ctx_row_id"].tolist() == [21]
    assert math.isclose(got["bm25"].iloc[0], idf * tf, rel_tol=1e-6)


def test_equal_scores_go_to_the_earlier_candidate_and_keep_caps_the_list():
    rows = [
        (30, "2013-06-01", "sharply rises omega"),  # outside the window; its text returns on 2014-02-05
        (31, "2014-02-01", "omega rises sharply"),  # the same words as row 32, so the same score
        (32, "2014-02-05", "sharply rises omega"),
        (33, "2014-02-10", "omega"),
    ]
    assert candidates(rank_pool(frame(rows)), 33) == [31, 32]
    assert candidates(rank_pool(frame(rows), PoolSpec(keep=1)), 33) == [31]


def brute_force(rows: pd.DataFrame, spec: PoolSpec) -> list[tuple]:
    """The same ranking written as plainly as possible: (row_id, rank, ctx_row_id, bm25) per candidate."""
    rows = rows.sort_values(["date", "row_id"]).assign(toks=lambda d: [re.findall(r"[^\W_]+", s.lower())
                                                                       for s in d["headline"]])
    rows["norm"] = rows["toks"].map(" ".join)
    out = []
    for item in rows[rows["date"].dt.year >= 2014].itertuples():
        pool = rows[(rows["date"] >= item.date - pd.Timedelta(days=spec.window_days)) & (rows["date"] < item.date)]
        pool = pool.drop_duplicates("norm")  # rows are sorted, so the earliest copy stays
        n, avgdl = len(pool), pool["toks"].map(len).mean()
        df = Counter(t for toks in pool["toks"] for t in set(toks))
        scored = []
        for p in pool.itertuples():
            if p.norm == item.norm:
                continue
            tf = Counter(p.toks)
            s = sum(math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) * tf[t] * (spec.k1 + 1)
                    / (tf[t] + spec.k1 * (1 - spec.b + spec.b * len(p.toks) / avgdl))
                    for t in sorted(set(item.toks)) if tf[t])
            if s > 0:
                scored.append((-s, p.date, p.row_id))
        out += [(item.row_id, rank, rid, -s) for rank, (s, _, rid) in enumerate(sorted(scored)[:spec.keep], 1)]
    return out


def test_matches_a_brute_force_ranking():
    rng = np.random.default_rng(0)
    words = "acme beta corp shares rise fall q1 sales beat miss deal fda".split()
    dates = pd.date_range("2013-11-01", "2014-04-30")
    heads = [" ".join(rng.choice(words, rng.integers(1, 7))) for _ in range(300)]
    heads = [heads[rng.integers(i)].upper() + "!" if i and rng.random() < 0.2 else h for i, h in enumerate(heads)]
    rows = pd.DataFrame({"row_id": rng.permutation(10_000)[:300], "date": rng.choice(dates, 300), "headline": heads})
    spec = PoolSpec(window_days=30, keep=5)
    got = rank_pool(rows, spec).sort_values(["row_id", "rank"])
    want = sorted(brute_force(rows, spec))
    assert list(zip(got["row_id"], got["rank"], got["ctx_row_id"])) == [w[:3] for w in want]
    assert np.allclose(got["bm25"], [w[3] for w in want], rtol=1e-6)


def test_placebo_draws_unrelated_headlines_from_the_pool():
    rows = [(i, f"2013-12-{1 + i % 28:02d}", f"T{i % 5}", f"word{i} common") for i in range(120)]  # pool only
    rows += [(500 + i, f"2014-01-{3 + i % 10:02d}", f"T{2 + i % 3}", f"item{i} common") for i in range(30)]
    rows += [(1000, "2014-01-10", "T0", "acme wins common"), (1001, "2014-01-10", "T0", "acme wins common")]
    h = frame([r[:2] + r[3:] for r in rows]).assign(ticker=[r[2] for r in rows])
    spec = PoolSpec(window_days=30)
    cands = rank_pool(h[["row_id", "date", "headline"]], spec)
    pl = placebo_context(h, cands, spec)
    top = cands[cands["rank"] <= 5].groupby("row_id").size()
    assert pl.groupby("row_id").size().reindex(top.index).tolist() == top.tolist()  # as many as the top 5
    look = h.set_index("row_id")
    for rid, g in pl.groupby("row_id"):
        it = look.loc[rid]
        got = look.loc[g.sort_values("slot")["ctx_row_id"]]
        assert (got["date"] < it["date"]).all() and (got["date"] >= it["date"] - pd.Timedelta(days=30)).all()
        assert (got["ticker"] != it["ticker"]).all()
        assert got["date"].is_monotonic_increasing and not got["headline"].duplicated().any()
        banned = set(look.loc[cands.loc[cands["row_id"] == rid, "ctx_row_id"], "headline"]) | {it["headline"]}
        assert not set(got["headline"]) & banned
    # rows 1000 and 1001 render the same prompt (same date, text and ticker), so they get the same placebo
    a, b = (pl[pl["row_id"] == r].sort_values("slot")["ctx_row_id"].tolist() for r in (1000, 1001))
    assert a == b and len(a) == 5
    assert pl.equals(placebo_context(h, cands, spec))  # reproducible


def test_placebo_takes_only_the_earliest_copy_of_a_text():
    h = frame([(1, "2014-02-01", "acme contract news"), (2, "2014-02-02", "ACME contract news!"),
               (3, "2014-02-05", "zzz other"), (4, "2014-02-10", "zzz qqq")])
    h["ticker"] = ["T1", "T1", "T2", "T9"]
    cands = rank_pool(h[["row_id", "date", "headline"]])
    assert candidates(cands, 4) == [3]  # row 4's one candidate is banned, so its one placebo comes from rows 1-2
    assert placebo_context(h, cands).query("row_id == 4")["ctx_row_id"].tolist() == [1]
