"""Return analysis (ADR-006, ADR-007, ADR-021): firm-session signals, per-session layouts, block-bootstrap intervals.

headline_table  one row per 2014-2023 headline with a session: its tags and one score per contrast
                (s = q_good - q_bad for the LLM routes and arms, ADR-003; LM tone, ADR-007).
firm_returns    one row per (ticker, session): the excess open-to-close return over SPY and its tags (ADR-019).
firm_sessions   the mean score per contrast over a set's headlines in each firm-session with a usable return (ADR-021).
decile_means    per session, the mean excess return of each decile of a contrast's ranking (ADR-006).
block_weights   moving-block bootstrap over sessions, as resample counts: blocks of 21, 2,000 draws, seed 0.
summarize       the mean over sessions of every statistic, with the 2.5% and 97.5% points of its resampled means.

Usage (from the project root): .venv/bin/python -m pipeline.analysis --out data/results
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.lm_baseline import LM_FILE, headline_tone, load_lists
from pipeline.scoring import row_ids

ROUTES = ["y-1", "y", "2024"]                       # vintage y-1, vintage y and vintage 2024 (ADR-002)
ARMS = ["ctx_none", "ctx_top5", "ctx_placebo"]      # context arm, all at vintage y-1 (ADR-005)
LLM = ROUTES + ARMS
CONTRASTS = LLM + ["lm"]
FIRST_YEAR, LAST_YEAR = 2014, 2023
MIN_LARGE, MIN_SMALL = 50, 10                       # firm-sessions with a usable return per session (ADR-006)
BLOCK, DRAWS, SEED = 21, 2000, 0                    # ADR-006 intervals
TESTS = {"t1": ("y-1", None), "t2": ("y", "y-1"), "t3": ("2024", "y-1"),
         "t4": ("ctx_top5", "ctx_placebo"), "t5": ("ctx_top5", "ctx_none"), "t6": ("ctx_placebo", "ctx_none")}


@dataclass(frozen=True)
class Paths:
    main: Path = Path("data/signals/e263bf28b39afbd4-main-fp16-20261206T122459Z.parquet")
    ctx: Path = Path("data/signals/c1da43eabac2b74c-main-fp16-20261206T122459Z.parquet")
    headlines: Path = Path("data/processed/headlines_20131001_20231231.parquet")
    returns: Path = Path("data/processed/returns_20131001_20231231.parquet")
    lm: Path = Path("data/lm") / LM_FILE


def label_score(t: pd.DataFrame) -> np.ndarray:
    """Signal table (lp_good, lp_bad, label_mass) -> s = q_good - q_bad, the labels renormalized to sum to 1 (ADR-003)."""
    return ((np.exp(t["lp_good"]) - np.exp(t["lp_bad"])) / t["label_mass"]).to_numpy()


def _wide(t: pd.DataFrame, key: str) -> pd.DataFrame:
    return t.assign(score=label_score(t)).pivot(index="row_id", columns=key, values="score")


def headline_table(paths: Paths) -> pd.DataFrame:
    """Files -> one row per 2014-2023 headline with a next session: row_id, ticker, date, session, is_list, kind and
    one score column per contrast. Raises if a headline lacks an LLM score."""
    h = pd.read_parquet(paths.headlines, columns=["date", "ticker", "url", "headline", "is_list_headline",
                                                  "price_move_kind"])
    h = h[h["date"].dt.year.between(FIRST_YEAR, LAST_YEAR)].reset_index(drop=True)
    h["row_id"] = row_ids(h).to_numpy()
    main = pd.read_parquet(paths.main)
    year, v = main["date"].dt.year.to_numpy(), main["vintage"].to_numpy()
    main["route"] = np.select([v == year - 1, v == year, v == 2024], ROUTES, "")
    if (main["route"] == "").any():
        raise ValueError("a main-run route is neither y-1, y nor 2024")
    scores = _wide(main, "route").join(_wide(pd.read_parquet(paths.ctx), "arm"), how="outer")[LLM]
    h = h.merge(scores, left_on="row_id", right_index=True, how="left", validate="one_to_one")
    if h[LLM].isna().any().any():
        raise ValueError(f"{int(h[LLM].isna().any(axis=1).sum())} headlines lack an LLM score")
    pos, neg = load_lists(paths.lm)
    h["lm"] = headline_tone(h["headline"], pos, neg)["tone"].to_numpy()
    sess = pd.read_parquet(paths.returns, columns=["ticker", "date", "session"])
    h = h.merge(sess, on=["ticker", "date"], how="left", validate="many_to_one")
    h = h.dropna(subset=["session"])
    return h.rename(columns={"is_list_headline": "is_list", "price_move_kind": "kind"})[
        ["row_id", "ticker", "date", "session", "is_list", "kind", *CONTRASTS]].reset_index(drop=True)


def firm_returns(returns: pd.DataFrame) -> pd.DataFrame:
    """(ticker, date) returns -> one row per (ticker, session): excess = ret_oc - market_ret_oc, usable, tags."""
    r = returns.dropna(subset=["session"]).drop_duplicates(["ticker", "session"])
    return pd.DataFrame({"ticker": r["ticker"], "session": r["session"],
                         "excess": r["ret_oc"] - r["market_ret_oc"], "usable": r["price_status"].eq("ok"),
                         "low_price": r["low_price"], "extreme_move": r["extreme_move"]}).reset_index(drop=True)


def firm_sessions(h: pd.DataFrame, fr: pd.DataFrame, keep: pd.Series | None = None) -> pd.DataFrame:
    """Headlines a set keeps -> one row per (session, ticker) with a usable return: the mean score per contrast over
    those headlines (ADR-021), n_headlines, excess and tags. A firm-session with none of the headlines drops out."""
    hk = h if keep is None else h[keep.to_numpy()]
    fs = hk.groupby(["session", "ticker"], sort=True)[CONTRASTS].mean()
    fs["n_headlines"] = hk.groupby(["session", "ticker"]).size()
    fs = fs.reset_index().merge(fr, on=["ticker", "session"], how="inner", validate="one_to_one")
    return fs[fs["usable"]].drop(columns="usable").reset_index(drop=True)


def ranks(fs: pd.DataFrame, contrast: str, min_n: int) -> pd.DataFrame:
    """Firm-sessions -> session, ticker, excess, rank (1 = lowest score; ties ordered by ticker) and n, in the
    sessions holding at least min_n firm-sessions."""
    d = fs[["session", "ticker", contrast, "excess"]].rename(columns={contrast: "score"})
    d = d[d.groupby("session")["score"].transform("size") >= min_n]
    d = d.sort_values(["session", "score", "ticker"], kind="mergesort")
    d["rank"] = d.groupby("session").cumcount() + 1
    d["n"] = d.groupby("session")["rank"].transform("size")
    return d


def decile_means(fs: pd.DataFrame, contrast: str, min_n: int = MIN_LARGE) -> pd.DataFrame:
    """-> session x D1..D10: mean excess return per decile, decile = ceil(10 * rank / n) (ADR-006)."""
    d = ranks(fs, contrast, min_n)
    d["decile"] = np.ceil(10 * d["rank"] / d["n"]).astype(int)
    m = d.groupby(["session", "decile"])["excess"].mean().unstack()
    m.columns = [f"D{c}" for c in m.columns]
    return m


def half_spread(fs: pd.DataFrame, contrast: str, min_n: int = MIN_SMALL) -> pd.Series:
    """-> per session: mean excess of the upper floor(n/2) minus that of the lower floor(n/2) by score; the middle
    firm-session of an odd n is left out (small sets, ADR-006)."""
    d = ranks(fs, contrast, min_n)
    half = d["n"] // 2
    upper = d[d["rank"] > d["n"] - half].groupby("session")["excess"].mean()
    lower = d[d["rank"] <= half].groupby("session")["excess"].mean()
    return upper - lower


def lm_layout(fs: pd.DataFrame, min_n: int = MIN_LARGE) -> pd.DataFrame:
    """-> per session: mean excess of the LM negative, none and positive groups (sign of the firm-session tone),
    the LM spread (positive - negative), the vintage y-1 spread at matched breadth (its n_pos highest minus its
    n_neg lowest firm-sessions by s), their difference, and the group sizes (ADR-007)."""
    d = fs[fs.groupby("session")["lm"].transform("size") >= min_n]
    sign = np.sign(d["lm"])
    g = d.assign(sign=sign).groupby(["session", "sign"])["excess"].mean().unstack()
    out = pd.DataFrame({k: g[v] if v in g else np.nan for k, v in (("neg", -1.0), ("none", 0.0), ("pos", 1.0))})
    out["spread"] = out["pos"] - out["neg"]
    n_neg = (sign < 0).groupby(d["session"]).sum().rename("n_neg")
    n_pos = (sign > 0).groupby(d["session"]).sum().rename("n_pos")
    r = ranks(d, "y-1", min_n).join(n_neg, on="session").join(n_pos, on="session")
    top = r[r["rank"] > r["n"] - r["n_pos"]].groupby("session")["excess"].mean()
    bottom = r[r["rank"] <= r["n_neg"]].groupby("session")["excess"].mean()
    out["matched"] = top - bottom
    out["diff"] = out["matched"] - out["spread"]
    return out.join(n_neg).join(n_pos)


KINDS = ["none", "single_move", "technical", "list", "new_high_low"]


def kind_shares(h: pd.DataFrame, fs: pd.DataFrame, contrast: str) -> pd.DataFrame:
    """-> pooled shares of each price-move kind and of list headlines among the headlines of decile 1, decile 10
    and all ranked firm-sessions of a contrast's core ranking (ADR-006; no interval)."""
    r = ranks(fs, contrast, MIN_LARGE)
    r["decile"] = np.ceil(10 * r["rank"] / r["n"]).astype(int)
    hh = h[["session", "ticker", "kind", "is_list"]].merge(r[["session", "ticker", "decile"]], on=["session", "ticker"])
    rows = []
    for group, x in (("D1", hh[hh["decile"] == 1]), ("D10", hh[hh["decile"] == 10]), ("all", hh)):
        shares = x["kind"].value_counts(normalize=True)
        rows += [{"contrast": contrast, "group": group, "tag": f"kind:{k}", "share": float(shares.get(k, 0.0)),
                  "headlines": len(x)} for k in KINDS]
        rows.append({"contrast": contrast, "group": group, "tag": "list_headline", "share": float(x["is_list"].mean()),
                     "headlines": len(x)})
    return pd.DataFrame(rows)


LARGE_SETS = ["all", "no_price_move", "no_list", "no_tails"]
SMALL_SETS = ["price_move_only", "list_only"]


def set_firm_sessions(h: pd.DataFrame, fr: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The comparison sets of ADR-006: four large and two small. A set averages only its own headlines (ADR-021);
    no_tails drops firm-sessions tagged low_price or extreme_move (ADR-019)."""
    fs = firm_sessions(h, fr)
    return {"all": fs,
            "no_price_move": firm_sessions(h, fr, h["kind"].eq("none")),
            "no_list": firm_sessions(h, fr, ~h["is_list"]),
            "no_tails": fs[~(fs["low_price"] | fs["extreme_move"])].reset_index(drop=True),
            "price_move_only": firm_sessions(h, fr, h["kind"].ne("none")),
            "list_only": firm_sessions(h, fr, h["is_list"])}


def session_matrix(sets: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (matrix, lm sizes). The matrix has one row per core session (at least 50 usable firm-sessions in the full
    set) and one column per statistic, named set|contrast|stat or set|test: decile means, spreads (D10 - D1), the
    six tests differenced within sessions, half-spreads of the small sets, and the LM layout."""
    cols: dict[str, pd.Series] = {}
    for name in LARGE_SETS:
        spreads = {}
        for c in LLM:
            d = decile_means(sets[name], c)
            for k in d.columns:
                cols[f"{name}|{c}|{k}"] = d[k]
            spreads[c] = cols[f"{name}|{c}|spread"] = d["D10"] - d["D1"]
        for t, (a, b) in TESTS.items():
            cols[f"{name}|{t}"] = spreads[a] if b is None else spreads[a] - spreads[b]
    for name in SMALL_SETS:
        for c in ROUTES:
            cols[f"{name}|{c}|half"] = half_spread(sets[name], c)
    lm = lm_layout(sets["all"])
    for k in ("neg", "none", "pos", "spread", "matched", "diff"):
        cols[f"lm|{k}"] = lm[k]
    core = cols["all|y-1|spread"].index.sort_values()
    m = pd.DataFrame(cols)
    if not m.index.isin(core).all():
        raise ValueError("a statistic has sessions outside the core sessions")
    return m.reindex(core), lm[["n_neg", "n_pos"]].reindex(core)


def block_indices(n: int, block: int = BLOCK, draws: int = DRAWS, seed: int = SEED) -> np.ndarray:
    """-> (draws, n) session positions: moving blocks of `block` consecutive sessions, starts uniform over the
    n - block + 1 positions, ceil(n / block) blocks concatenated and cut to n."""
    rng = np.random.default_rng(seed)
    k = -(-n // block)
    starts = rng.integers(0, n - block + 1, size=(draws, k))
    return (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]


def block_weights(n: int, block: int = BLOCK, draws: int = DRAWS, seed: int = SEED) -> np.ndarray:
    """-> (draws, n) counts: how often each session enters each resample."""
    idx = block_indices(n, block, draws, seed)
    return np.stack([np.bincount(row, minlength=n) for row in idx]).astype(float)


def summarize(m: pd.DataFrame, w: np.ndarray, groups: pd.Series | None = None) -> pd.DataFrame:
    """Session matrix (sessions x statistics, NaN where a session lacks one) and resample weights -> per group and
    statistic: mean over sessions, 2.5% and 97.5% points of the resampled means, and sessions counted. Resampled
    sessions keep their group (date), so splits use the same resamples as the totals."""
    x = m.to_numpy(float)
    ok = ~np.isnan(x)
    x0 = np.where(ok, x, 0.0)
    g = pd.Series("all", index=m.index) if groups is None else groups.reindex(m.index)
    out = []
    for key in pd.unique(g):
        sel = (g == key).to_numpy()
        ws = w * sel
        with np.errstate(invalid="ignore", divide="ignore"):
            boot = (ws @ x0) / (ws @ ok)
            point = x0[sel].sum(0) / ok[sel].sum(0)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
        out.append(pd.DataFrame({"group": key, "stat": m.columns, "mean": point, "lo": lo, "hi": hi,
                                 "sessions": ok[sel].sum(0)}))
    return pd.concat(out, ignore_index=True)


BP = 1e4


def _split(s: pd.DataFrame) -> pd.DataFrame:
    """Summary rows -> set, contrast, stat columns parsed from 'set|contrast|stat' or 'set|test', returns in bp."""
    parts = s["stat"].str.split("|", expand=True).reindex(columns=[0, 1, 2])
    three = parts[2].notna()
    out = s.assign(set=parts[0], contrast=parts[1].where(three), stat=parts[2].where(three, parts[1]))
    for c in ("mean", "lo", "hi"):
        out[c] = out[c] * BP
    return out[["group", "set", "contrast", "stat", "mean", "lo", "hi", "sessions"]]


def run(paths: Paths, out: Path) -> None:
    """Every table of ADR-006 and ADR-007 -> out/: sessions.parquet (the session matrix), tests.csv, panel_a.csv,
    panel_b.csv (daily spreads and their cumulative sums), panel_c.csv (by year), panel_d.csv (by calendar month),
    small_sets.csv, lm.csv, kinds.csv and sets.csv. Returns are in bp; intervals are 95%."""
    t0 = time.time()
    h = headline_table(paths)
    fr = firm_returns(pd.read_parquet(paths.returns))
    sets = set_firm_sessions(h, fr)
    m, lm_sizes = session_matrix(sets)
    w = block_weights(len(m))
    out.mkdir(parents=True, exist_ok=True)
    m.to_parquet(out / "sessions.parquet")

    tot = _split(summarize(m, w)).drop(columns="group")
    tot[tot["contrast"].isna() & tot["set"].isin(LARGE_SETS)].drop(columns="contrast").to_csv(out / "tests.csv", index=False)
    tot[tot["stat"].str.fullmatch(r"D\d+|spread")].to_csv(out / "panel_a.csv", index=False)
    tot[tot["stat"].eq("half")].to_csv(out / "small_sets.csv", index=False)
    tot[tot["set"].eq("lm")].drop(columns="contrast").to_csv(out / "lm.csv", index=False)

    spreads = m[[f"all|{c}|spread" for c in LLM]].rename(columns=lambda c: c.split("|")[1]) * BP
    daily = spreads.join(spreads.cumsum().add_prefix("cum_"))
    daily.index.name = "session"
    daily.to_csv(out / "panel_b.csv")

    c_cols = [f"all|{c}|spread" for c in ROUTES] + ["all|t2", "all|t3"]
    by_year = summarize(m[c_cols], w, groups=pd.Series(m.index.year, index=m.index))
    _split(by_year).rename(columns={"group": "year"}).to_csv(out / "panel_c.csv", index=False)
    by_month = summarize(m[c_cols], w, groups=pd.Series(m.index.month, index=m.index))
    _split(by_month).rename(columns={"group": "month"}).sort_values(["stat", "contrast", "month"]).to_csv(
        out / "panel_d.csv", index=False)

    pd.concat([kind_shares(h, sets["all"], c) for c in ROUTES]).to_csv(out / "kinds.csv", index=False)
    lm_sizes.describe().T.to_csv(out / "lm_sizes.csv")
    pd.DataFrame([{"set": k, "firm_sessions": len(v), "headlines": int(v["n_headlines"].sum()),
                   "sessions_ge_50": int((v.groupby("session").size() >= MIN_LARGE).sum()),
                   "sessions_ge_10": int((v.groupby("session").size() >= MIN_SMALL).sum()),
                   "median_per_session": float(v.groupby("session").size().median())}
                  for k, v in sets.items()]).to_csv(out / "sets.csv", index=False)
    print(f"{len(h):,} headlines, {len(sets['all']):,} firm-sessions, {len(m):,} sessions, {m.shape[1]} statistics, "
          f"{time.time() - t0:.0f} s -> {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("data/results"))
    a = p.parse_args()
    run(Paths(), a.out)


if __name__ == "__main__":
    main()
