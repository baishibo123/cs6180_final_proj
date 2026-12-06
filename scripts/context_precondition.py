"""Context-arm precondition (ADR-005): does context derail the 1.3B model?

300 random 2014 headlines are scored by vintage 2013 under two prompt layouts and four context conditions,
and each condition is compared with the same layout's "none" prompt. No return is looked at.

Conditions: none (no context block), top5 (the item's five context items, oldest first), top5_reversed, and
unrelated5 (five headlines from the same 92-day pool, other tickers, none among the item's 20 candidates).

Usage (from the project root):
  .venv/bin/python -m scripts.context_precondition --headlines data/processed/headlines_20131001_20231231.parquet \
      --candidates data/processed/context_candidates_20131001_20231231.parquet \
      --model models/datedgpt-2013-instruct --out data/precondition
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.context_pool import bm25_terms
from pipeline.scoring import DATEDGPT_PROMPT, VINTAGE_PINS, chat_wrapper, resolve_spec, row_ids, sha256_file

VINTAGE = 2013  # the only vintage on the Mac; lookahead-free for 2014 news
WINDOW = pd.Timedelta(days=92)
CONTEXT_BLOCK = "Earlier news:\n{context}\n\n"
LAYOUTS = {
    # A: the context block in front of the unchanged baseline prompt (question, then headline)
    "ctx_then_base": DATEDGPT_PROMPT.template,
    # B: the user's working hypothesis (ADR-005): context, then the headline, the question last
    "ctx_headline_question": ("Headline: {headline}\n\n"
                              "Classify this news headline as either good, or bad, or neutral for the stock price of "
                              "{company}."),
}
CONDITIONS = ("none", "top5", "top5_reversed", "unrelated5")
Q = ["q_good", "q_bad", "q_neutral"]


def sample_items(h: pd.DataFrame, cands: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """h(row_id, date, ticker, company, headline, norm) sorted by date, cands(rank <= 20) of some 2014 rows
    -> items(row_id, date, ticker, company, headline, top5, unrelated5), n rows with five candidates each."""
    rng = np.random.default_rng(seed)
    by_id = h.set_index("row_id")
    have5 = cands.groupby("row_id")["rank"].count().loc[lambda s: s >= 5].index
    pick = rng.permutation(np.asarray(have5))[:n]
    dates = h["date"].to_numpy()
    out = []
    for rid in pick:
        it = by_id.loc[rid]
        mine = cands[cands["row_id"] == rid].join(by_id[["headline", "norm"]], on="ctx_row_id")
        top5 = mine[mine["rank"] <= 5].sort_values(["ctx_date", "rank"])["headline"].tolist()
        day = it["date"].to_datetime64()
        lo, hi = np.searchsorted(dates, day - WINDOW.to_timedelta64(), "left"), np.searchsorted(dates, day, "left")
        pool = h.iloc[lo:hi]
        pool = pool[(pool["ticker"] != it["ticker"]) & ~pool["norm"].isin(set(mine["norm"]) | {it["norm"]})]
        pool = pool.drop_duplicates("norm")
        far = pool.iloc[np.sort(rng.choice(len(pool), 5, replace=False))]["headline"].tolist()
        out.append({"row_id": rid, "date": it["date"], "ticker": it["ticker"], "company": it["company"],
                    "headline": it["headline"], "top5": top5, "unrelated5": far})
    return pd.DataFrame(out)


def render(item, layout: str, condition: str) -> str:
    """The user message for one (item, layout, condition); "none" has no context block."""
    body = LAYOUTS[layout].format(company=item.company, headline=item.headline)
    if condition == "none":
        return body
    ctx = {"top5": item.top5, "top5_reversed": item.top5[::-1], "unrelated5": item.unrelated5}[condition]
    return CONTEXT_BLOCK.format(context="\n".join(f"- {t}" for t in ctx)) + body


def label_logprobs(ids: list[list[int]], model_dir: Path, label_ids: list[int]) -> np.ndarray:
    """Token sequences -> log-probabilities of the labels at the next position: fp32, one sequence per forward pass."""
    import torch
    from transformers import AutoModelForCausalLM

    if sha256_file(model_dir / "model.safetensors") != VINTAGE_PINS[VINTAGE][1]:
        raise ValueError(f"{model_dir}/model.safetensors is not the pinned vintage-{VINTAGE} file")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).to(device).eval()
    lab = torch.tensor(label_ids, device=device)
    out = np.zeros((len(ids), len(label_ids)))
    with torch.inference_mode():
        for i, seq in enumerate(ids):
            hidden = model.model(input_ids=torch.tensor([seq], device=device)).last_hidden_state[0, -1]
            out[i] = torch.log_softmax(model.lm_head(hidden).float(), dim=-1)[lab].cpu().numpy()
    return out


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


def drift_table(lp: pd.DataFrame) -> pd.DataFrame:
    """lp(row_id, layout, condition, lp_good, lp_bad, lp_neutral) -> one row per (layout, condition), each against
    the same layout's "none"; a last row compares layout B's "none" with layout A's."""
    p = np.exp(lp[["lp_good", "lp_bad", "lp_neutral"]].to_numpy())
    lp = lp.assign(mass=p.sum(1), **dict(zip(Q, (p / p.sum(1, keepdims=True)).T)))
    lp["s"] = lp["q_good"] - lp["q_bad"]
    lp["label"] = lp[Q].to_numpy().argmax(1)
    key = lp.set_index(["layout", "condition", "row_id"]).sort_index()

    def compare(name, a, b):
        tv = 0.5 * np.abs(a[Q].to_numpy() - b[Q].to_numpy()).sum(1)
        return {"layout": name[0], "condition": name[1], "mass_median": a["mass"].median(),
                "mass_p10": a["mass"].quantile(0.1), "tv_median": np.median(tv), "tv_p90": np.quantile(tv, 0.9),
                "flips": (a["label"].to_numpy() != b["label"].to_numpy()).mean(),
                "spearman_s": _spearman(a["s"].to_numpy(), b["s"].to_numpy())}

    rows = [compare((lay, cond), key.loc[(lay, cond)], key.loc[(lay, "none")])
            for lay in LAYOUTS for cond in CONDITIONS]
    a, b = list(LAYOUTS)
    rows.append(compare((f"{b} vs {a}", "none"), key.loc[(b, "none")], key.loc[(a, "none")]))
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--headlines", type=Path, required=True)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    from transformers import AutoTokenizer

    h = pd.read_parquet(a.headlines, columns=["ticker", "date", "url", "headline", "company"])
    h["row_id"] = row_ids(h)
    h = h.sort_values(["date", "row_id"], kind="stable").reset_index(drop=True)
    h["norm"] = [" ".join(t) for t in bm25_terms(h["headline"])]
    pre = np.random.default_rng(a.seed).choice(h.loc[h["date"].dt.year == 2014, "row_id"].to_numpy(), 2 * a.n,
                                               replace=False)
    cands = pd.read_parquet(a.candidates, filters=[("row_id", "in", pre.tolist())])
    items = sample_items(h, cands, a.n, a.seed)

    tok = AutoTokenizer.from_pretrained(a.model)
    prefix, suffix = chat_wrapper(tok)
    label_ids = [c["id"] for c in resolve_spec(DATEDGPT_PROMPT, tok)["candidates"] if c["label"]]
    grid = [(it, lay, cond) for it in items.itertuples() for lay in LAYOUTS for cond in CONDITIONS]
    ids = [tok(prefix + render(it, lay, cond) + suffix, add_special_tokens=False)["input_ids"] for it, lay, cond in grid]
    t0 = time.time()
    lps = label_logprobs(ids, a.model, label_ids)
    lp = pd.DataFrame({"row_id": [g[0].row_id for g in grid], "layout": [g[1] for g in grid],
                       "condition": [g[2] for g in grid], "n_tokens": [len(x) for x in ids]})
    lp[["lp_good", "lp_bad", "lp_neutral"]] = lps
    a.out.mkdir(parents=True, exist_ok=True)
    items.to_parquet(a.out / "items.parquet", index=False)
    lp.to_parquet(a.out / "logprobs.parquet", index=False)
    table = drift_table(lp)
    table.to_csv(a.out / "drift.csv", index=False)
    print(f"{len(ids):,} prompts in {time.time() - t0:.0f} s; tokens per prompt by condition:")
    print(lp.groupby("condition")["n_tokens"].median().to_string())
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
