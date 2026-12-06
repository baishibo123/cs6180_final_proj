"""context_pool: rank earlier headlines as context candidates for each scored headline (ADR-005, ADR-016).

For an item dated d, the pool is every kept headline dated in [d - 92 days, d), whatever its ticker, with one
entry per normalized text: its earliest copy. Items are ranked against the pool by BM25, with IDF and the
average length taken from that pool only, so no statistic uses an item dated d or later. A candidate with the
item's own text is excluded. The top `keep` candidates per item are written.

Each day's pool is a slice of the rows sorted by date, so days are ranked independently, in any order.

context_table then gives the context arm's two context conditions (ADR-005 amendments): ctx_top5, the top 5
candidates (ADR-016), and ctx_placebo, as many unrelated headlines from the same pool (placebo_context).

Usage (from the project root):
  .venv/bin/python -m pipeline.context_pool rank --headlines data/processed/headlines_20131001_20231231.parquet \
      --out data/processed/context_candidates_20131001_20231231.parquet
  .venv/bin/python -m pipeline.context_pool contexts --headlines data/processed/headlines_20131001_20231231.parquet \
      --candidates data/processed/context_candidates_20131001_20231231.parquet \
      --out data/processed/contexts_20131001_20231231.parquet
"""
from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.scoring import FIRST_SCORED_YEAR, _hash64, row_ids

TOKEN = re.compile(r"[^\W_]+")  # a run of letters and digits
QUERY_CHUNK = 256               # items scored at once; the dense score block is QUERY_CHUNK x pool size


@dataclass(frozen=True)
class PoolSpec:
    window_days: int = 92  # ADR-005 amendment; fixed before any return is examined
    k1: float = 1.2        # BM25 defaults; short headlines of similar length barely move the ranking
    b: float = 0.75
    keep: int = 20         # candidates kept per item (ADR-016 amendment of 2026-12-05)


def bm25_terms(text: pd.Series) -> list[list[str]]:
    """Each headline's lower-case letter/digit tokens. No stemming and no stop list: pool IDF down-weights common words."""
    return [TOKEN.findall(s.lower()) for s in text]


@dataclass(frozen=True)
class Corpus:
    """Rows sorted by (date, row_id), each pointing at its normalized text; texts as sparse term counts (CSR)."""
    day: np.ndarray     # datetime64[D] per row
    text: np.ndarray    # text id per row
    indptr: np.ndarray  # text t's entries are [indptr[t], indptr[t + 1])
    term: np.ndarray    # term id of each entry
    count: np.ndarray   # occurrences of that term in the text
    length: np.ndarray  # tokens per text
    n_terms: int


def build_corpus(day: np.ndarray, headline: pd.Series) -> Corpus:
    """Rows (already sorted by date, row_id) -> Corpus. Two rows share a text when their tokens are equal."""
    toks = bm25_terms(headline)
    text, _ = pd.factorize(pd.Series([" ".join(t) for t in toks], dtype=object))
    first = np.unique(text, return_index=True)[1]  # factorize numbers texts in order of first appearance
    utoks = [toks[i] for i in first]
    length = np.fromiter((len(t) for t in utoks), dtype=np.int64, count=len(utoks))
    term, vocab = pd.factorize(pd.Series(list(chain.from_iterable(utoks)), dtype=object))
    key = np.repeat(np.arange(len(utoks), dtype=np.int64), length) * len(vocab) + term
    key, count = np.unique(key, return_counts=True)
    indptr = np.zeros(len(utoks) + 1, dtype=np.int64)
    np.cumsum(np.bincount(key // len(vocab), minlength=len(utoks)), out=indptr[1:])
    return Corpus(day, text, indptr, key % len(vocab), count, length, len(vocab))


def _gather(indptr: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Entries of the CSR rows idx, concatenated -> (entry position, index into idx of its row)."""
    start = indptr[idx]
    n = indptr[idx + 1] - start
    owner = np.repeat(np.arange(len(idx)), n)
    return np.arange(n.sum()) + np.repeat(start - (np.cumsum(n) - n), n), owner


def _rank_day(c: Corpus, pool: slice, items: np.ndarray, spec: PoolSpec) -> tuple[np.ndarray, ...]:
    """Distinct texts `items` vs the rows c[pool] -> (item index, rank, candidate row, bm25), by item then rank.

    The pool keeps each text's earliest row. Equal scores go to the earlier candidate.
    """
    pool_text, first = np.unique(c.text[pool], return_index=True)
    rep = pool.start + first
    n = len(pool_text)
    if n == 0:
        return tuple(np.zeros(0, dtype=t) for t in ("int64", "int64", "int64", "float64"))
    pos, doc = _gather(c.indptr, pool_text)
    term, f = c.term[pos], c.count[pos].astype(np.float64)
    df = np.bincount(term, minlength=c.n_terms)
    idf = np.log1p((n - df + 0.5) / (df + 0.5))
    dl = c.length[pool_text].astype(np.float64)
    w = f * (spec.k1 + 1) / (f + spec.k1 * (1 - spec.b + spec.b * dl[doc] / dl.mean()))
    order = np.argsort(term, kind="stable")  # the pool's inverted index: entries grouped by term
    post_doc, post_w = doc[order], w[order]
    post_ptr = np.zeros(c.n_terms + 1, dtype=np.int64)
    np.cumsum(df, out=post_ptr[1:])
    own = np.minimum(np.searchsorted(pool_text, items), n - 1)
    has_own = pool_text[own] == items
    k = min(spec.keep, n)
    out = []
    for s in range(0, len(items), QUERY_CHUNK):
        q = items[s:s + QUERY_CHUNK]
        qpos, qrow = _gather(c.indptr, q)
        qterm = c.term[qpos]  # each query word once
        ppos, entry = _gather(post_ptr, qterm)
        score = np.bincount(qrow[entry] * n + post_doc[ppos], weights=idf[qterm[entry]] * post_w[ppos],
                            minlength=len(q) * n).reshape(len(q), n)
        mine = np.flatnonzero(has_own[s:s + QUERY_CHUNK])
        score[mine, own[s:s + QUERY_CHUNK][mine]] = 0.0  # the item's own text is no candidate
        kth = np.partition(score, n - k, axis=1)[:, n - k]
        r, j = np.nonzero((score >= kth[:, None]) & (score > 0))
        sc = score[r, j]
        o = np.lexsort((rep[j], -sc, r))
        r, j, sc = r[o], j[o], sc[o]
        rank = np.arange(len(r)) - np.searchsorted(r, r)
        top = rank < k
        out.append((s + r[top], rank[top] + 1, rep[j[top]], sc[top]))
    return tuple(np.concatenate(a) for a in zip(*out))


def rank_pool(headlines: pd.DataFrame, spec: PoolSpec = PoolSpec()) -> pd.DataFrame:
    """headlines(row_id, date, headline) -> candidates(row_id, rank, ctx_row_id, ctx_date, bm25).

    One row per (item, candidate), the top spec.keep per item dated FIRST_SCORED_YEAR or later; rank 1 scores highest.
    Earlier rows only serve as pool.
    """
    if headlines["row_id"].duplicated().any():
        raise ValueError("row_id is not unique")
    h = headlines.sort_values(["date", "row_id"], kind="stable").reset_index(drop=True)
    day = h["date"].to_numpy().astype("datetime64[D]")
    c = build_corpus(day, h["headline"])
    window = np.timedelta64(spec.window_days, "D")
    parts = []
    for d in np.unique(day[day >= np.datetime64(f"{FIRST_SCORED_YEAR}-01-01")]):
        a, z = np.searchsorted(day, d, "left"), np.searchsorted(day, d, "right")
        items, inv = np.unique(c.text[a:z], return_inverse=True)
        q, rank, ctx, bm25 = _rank_day(c, slice(np.searchsorted(day, d - window, "left"), a), items, spec)
        q_ptr = np.zeros(len(items) + 1, dtype=np.int64)
        np.cumsum(np.bincount(q, minlength=len(items)), out=q_ptr[1:])
        pos, item = _gather(q_ptr, inv)  # every row of the day gets its text's candidates
        parts.append((a + item, rank[pos], ctx[pos], bm25[pos]))
    row, rank, ctx, bm25 = (np.concatenate(a) for a in zip(*parts))
    rid = h["row_id"].to_numpy()
    return pd.DataFrame({"row_id": rid[row], "rank": rank.astype(np.int8), "ctx_row_id": rid[ctx],
                         "ctx_date": day[ctx].astype("datetime64[ns]"), "bm25": bm25.astype(np.float32)})


def _uniform(key: np.ndarray, j: int) -> np.ndarray:
    """Uniform [0, 1) for each key's draw number j, whatever else is drawn (the SplitMix64 finalizer)."""
    with np.errstate(over="ignore"):
        z = key + np.uint64(j + 1) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / 2.0 ** 53


def placebo_context(headlines: pd.DataFrame, cands: pd.DataFrame, spec: PoolSpec = PoolSpec(), seed: int = 0,
                    draws: int = 32) -> pd.DataFrame:
    """headlines(row_id, date, ticker, headline), candidates -> placebo(row_id, slot, ctx_row_id), slot 1 the oldest.

    Each item with candidates gets as many headlines as its top 5 holds. They come from its pool [d - 92 days, d):
    rows that are the earliest copy of their text there, of another ticker, whose text is neither the item's own
    nor one of its candidates'. Draws are uniform over those texts and seeded per (seed, date, text, ticker), so
    rows that render the same prompt get the same placebo.
    """
    h = headlines.sort_values(["date", "row_id"], kind="stable").reset_index(drop=True)
    day = h["date"].to_numpy().astype("datetime64[D]").astype(np.int64)
    norm = np.array([" ".join(t) for t in bm25_terms(h["headline"])], dtype=object)
    text, uniq = pd.factorize(norm)
    tick = pd.factorize(h["ticker"])[0]
    prev = pd.Series(day).groupby(text).shift(1).fillna(-10**9).to_numpy(np.int64)  # day of the text's previous row
    pos_of = pd.Series(np.arange(len(h)), index=h["row_id"].to_numpy())
    k = cands[cands["rank"] <= 5].groupby("row_id").size()
    item = pos_of.loc[k.index].to_numpy()
    k = k.to_numpy()
    start = day[item] - spec.window_days
    lo, n = np.searchsorted(day, start, "left"), np.searchsorted(day, day[item], "left")
    n = n - lo
    m = np.int64(len(uniq))
    idx = pd.Series(np.arange(len(item)), index=h["row_id"].to_numpy()[item])
    forbid = np.unique(np.concatenate([
        idx.loc[cands["row_id"]].to_numpy() * m + text[pos_of.loc[cands["ctx_row_id"]].to_numpy()],
        np.arange(len(item)) * m + text[item]]))
    key = np.array([_hash64(f"{seed}|{d}|{t}|{c}".encode()) for d, t, c in
                    zip(day[item], norm[item], h["ticker"].to_numpy()[item])], dtype=np.int64).view(np.uint64)

    def pick(sel: np.ndarray, ndraw: int) -> tuple[np.ndarray, np.ndarray]:
        """The first k distinct acceptable rows among each selected item's first ndraw draws -> (item index, row)."""
        u = np.stack([_uniform(key[sel], j) for j in range(ndraw)], axis=1)
        pos = lo[sel, None] + (u * n[sel, None]).astype(np.int64)
        ok = (tick[pos] != tick[item[sel], None]) & (prev[pos] < start[sel, None])
        pair = sel[:, None] * m + text[pos]
        ok &= forbid[np.minimum(np.searchsorted(forbid, pair), len(forbid) - 1)] != pair
        r, c = np.nonzero(ok)
        it, row = sel[r], pos[r, c]
        first = ~pd.DataFrame({"i": it, "p": row}).duplicated().to_numpy()
        it, row = it[first], row[first]
        rank = np.arange(len(it)) - np.searchsorted(it, it)
        keep = rank < k[it]
        return it[keep], row[keep]

    parts, todo, ndraw = [], np.arange(len(item)), draws
    while len(todo):
        got = [pick(todo[i:i + 100_000], ndraw) for i in range(0, len(todo), 100_000)]
        it, row = (np.concatenate(a) for a in zip(*got))
        full = np.bincount(it, minlength=len(item))[todo] == k[todo]
        done = np.isin(it, todo[full])
        parts.append((it[done], row[done]))
        todo, ndraw = todo[~full], ndraw * 4
        if ndraw > 4096 and len(todo):
            raise ValueError(f"{len(todo)} items have fewer acceptable pool texts than their top 5")
    it, row = (np.concatenate(a) for a in zip(*parts))
    o = np.lexsort((row, it))
    it, row = it[o], row[o]
    rid = h["row_id"].to_numpy()
    return pd.DataFrame({"row_id": rid[item[it]], "slot": (np.arange(len(it)) - np.searchsorted(it, it) + 1)
                         .astype(np.int8), "ctx_row_id": rid[row]})


def context_table(cands: pd.DataFrame, placebo: pd.DataFrame) -> pd.DataFrame:
    """-> contexts(row_id, arm, slot, ctx_row_id): ctx_top5, the top 5 candidates, and ctx_placebo; slot 1 is the oldest."""
    top = cands[cands["rank"] <= 5].sort_values(["row_id", "ctx_date", "rank"])
    top = top.assign(arm="ctx_top5", slot=(top.groupby("row_id").cumcount() + 1).astype(np.int8))
    cols = ["row_id", "arm", "slot", "ctx_row_id"]
    return pd.concat([top[cols], placebo.assign(arm="ctx_placebo")[cols]], ignore_index=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("rank", "contexts"):
        s = sub.add_parser(name)
        s.add_argument("--headlines", type=Path, required=True)
        s.add_argument("--out", type=Path, required=True)
    sub.choices["contexts"].add_argument("--candidates", type=Path, required=True)
    a = p.parse_args()
    h = pd.read_parquet(a.headlines, columns=["ticker", "date", "url", "headline"])
    h["row_id"] = row_ids(h)
    t0 = time.time()
    if a.cmd == "rank":
        cands = rank_pool(h[["row_id", "date", "headline"]])
        cands.to_parquet(a.out, index=False)
        per_item = cands.groupby("row_id").size()
        print(f"{len(cands):,} candidates for {len(per_item):,} items in {time.time() - t0:.0f} s -> {a.out}")
        print(per_item.value_counts().sort_index().to_string())
        return
    cands = pd.read_parquet(a.candidates)
    ctx = context_table(cands, placebo_context(h[["row_id", "date", "ticker", "headline"]], cands))
    ctx.to_parquet(a.out, index=False)
    print(f"{len(ctx):,} context rows in {time.time() - t0:.0f} s -> {a.out}")
    print(ctx.groupby(["arm", "row_id"]).size().groupby("arm").value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
