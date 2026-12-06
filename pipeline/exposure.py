"""Input-side exposure test (ADR-002 amendment of 2026-12-06): how familiar each vintage finds each year's titles.

sample_titles  draws distinct FNSPID titles per year, each title in the year it first appears (2013 Q4 to 2023).
cells          says which title years a vintage scores: v scores v-1, v and v+1; the exposed vintage scores all.
title_nll      scores titles under one vintage: the mean per-token NLL of BOS + title in fp32, and of each half.
diff_in_diff   Δ_y = [NLL_{y-1}(y) − NLL_y(y)] − [NLL_{y-1}(y-1) − NLL_y(y-1)], and the same with the exposed
               vintage in place of y, with 95% intervals from a bootstrap over titles.

Usage (from the project root):
  .venv/bin/python -m pipeline.exposure sample --headlines data/processed/headlines_20131001_20231231.parquet \
      --out data/exposure/titles.parquet
  .venv/bin/python -m pipeline.exposure score --titles data/exposure/titles.parquet --models models \
      --out data/exposure/nll
  .venv/bin/python -m pipeline.exposure stats --nll data/exposure/nll --out data/exposure
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.scoring import EXPOSED_VINTAGE, VINTAGE_PINS, sha256_file

FIRST_TITLE_YEAR, LAST_TITLE_YEAR = 2013, 2023
PER_YEAR = 2000
BATCH = 64
CHECK_TITLES, CHECK_TOL = 200, 1e-4  # batched against one title per pass, before a vintage is scored
PARTS = {"title": "nll", "second_half": "nll_second"}
NLL_COLUMNS = ["vintage", "year", "title_id", "n_tokens", "nll", "nll_first", "nll_second"]


def sample_titles(headlines: pd.DataFrame, per_year: int = PER_YEAR, seed: int = 0,
                  first: int = FIRST_TITLE_YEAR, last: int = LAST_TITLE_YEAR) -> pd.DataFrame:
    """kept rows (date, headline) -> titles(year, title_id, title). Each title belongs to the year it first appears
    in (the table starts in October 2013), and per_year distinct titles are drawn within each year, or all of them
    if the year has fewer. The draw of a year depends only on the seed, the year and that year's titles."""
    seen = (headlines.assign(year=headlines["date"].dt.year).groupby("headline")["year"].min()
            .rename("year").reset_index())
    parts = []
    for year in range(first, last + 1):
        pool = np.sort(seen.loc[seen["year"].eq(year), "headline"].to_numpy(dtype=object))
        take = pool if len(pool) <= per_year else \
            pool[np.sort(np.random.default_rng([seed, year]).choice(len(pool), per_year, replace=False))]
        parts.append(pd.DataFrame({"year": np.int16(year), "title": take}))
    out = pd.concat(parts, ignore_index=True)
    out.insert(1, "title_id", np.arange(len(out), dtype=np.int32))
    return out


def cells(first: int = FIRST_TITLE_YEAR, last: int = LAST_TITLE_YEAR, exposed: int = EXPOSED_VINTAGE) -> dict:
    """vintage -> the title years it scores: v in first..last scores v-1, v and v+1 inside first..last, which Δ_v and
    Δ_{v+1} need; the exposed vintage scores every year."""
    out = {v: [y for y in (v - 1, v, v + 1) if first <= y <= last] for v in range(first, last + 1)}
    out[exposed] = list(range(first, last + 1))
    return out


def title_nll(model, tok, titles: list[str], batch: int = BATCH) -> pd.DataFrame:
    """BOS + title, no chat template -> (n_tokens, nll, nll_first, nll_second): the mean per-token negative
    log-likelihood of the title's tokens, and of its two halves split at n_tokens // 2 (NaN below 2 tokens).
    Titles are batched by length with right padding, which the causal mask keeps from every real token."""
    import torch

    device = next(model.parameters()).device
    enc = [[tok.bos_token_id] + ids for ids in tok(list(titles), add_special_tokens=False)["input_ids"]]
    n_tokens = np.array([len(e) - 1 for e in enc], dtype=np.int32)
    nll, first, second = (np.full(len(enc), np.nan) for _ in range(3))
    order = np.argsort([len(e) for e in enc], kind="stable")
    with torch.inference_mode():
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            width = max(len(enc[i]) for i in idx)
            ids = torch.zeros((len(idx), width), dtype=torch.long)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            for r, i in enumerate(idx):
                ids[r, :len(enc[i])] = torch.tensor(enc[i])
                mask[r, :len(enc[i])] = 1
            ids, mask = ids.to(device), mask.to(device)
            logp = torch.log_softmax(model(input_ids=ids, attention_mask=mask).logits[:, :-1].float(), dim=-1)
            token_nll = (-logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)).cpu().numpy()
            for r, i in enumerate(idx):
                n, k = n_tokens[i], n_tokens[i] // 2
                if n == 0:
                    continue
                nll[i] = token_nll[r, :n].mean()
                if n >= 2:
                    first[i], second[i] = token_nll[r, :k].mean(), token_nll[r, k:n].mean()
    return pd.DataFrame({"n_tokens": n_tokens, "nll": nll, "nll_first": first, "nll_second": second})


def load_vintage(model_dir: Path, vintage: int):
    """-> (model, tokenizer) in fp32 on mps or cpu, after checking model.safetensors against VINTAGE_PINS."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if sha256_file(model_dir / "model.safetensors") != VINTAGE_PINS[vintage][1]:
        raise ValueError(f"{model_dir}/model.safetensors is not the pinned vintage-{vintage} file")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).to(device).eval()
    return model, AutoTokenizer.from_pretrained(model_dir)


def score_vintage(model, tok, vintage: int, titles: pd.DataFrame, years: list[int], batch: int = BATCH) -> pd.DataFrame:
    """Score the given years' titles under one loaded vintage -> nll rows (NLL_COLUMNS). First compares a batched
    pass with one title per pass on CHECK_TITLES titles and refuses if they differ by more than CHECK_TOL."""
    sel = titles[titles["year"].isin(years)].reset_index(drop=True)
    probe = sel["title"].iloc[:CHECK_TITLES].tolist()
    gap = (title_nll(model, tok, probe, batch)["nll"] - title_nll(model, tok, probe, 1)["nll"]).abs().max()
    if not gap <= CHECK_TOL:
        raise ValueError(f"vintage {vintage}: batched and single passes differ by {gap:.2e} in mean NLL")
    res = title_nll(model, tok, sel["title"].tolist(), batch)
    return pd.concat([sel[["year", "title_id"]].assign(vintage=np.int16(vintage)), res], axis=1)[NLL_COLUMNS]


def _resampled_means(values: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """values (n,) and multinomial counts (n_boot, n) -> the mean of each resample (n_boot,)."""
    return counts @ values / values.size


def diff_in_diff(nll: pd.DataFrame, exposed: int = EXPOSED_VINTAGE, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """nll rows -> (year, contrast, part, delta, lo, hi, n_titles_y, n_titles_prev).

    For news year y and contrast c (vintage y, or the exposed vintage), with d(Y) the per-title difference
    NLL_{y-1} − NLL_c over year Y's titles: Δ = mean d(y) − mean d(y−1). Year y−1's titles were open to both
    vintages, so their difference carries only the general change between vintages. year "mean" averages Δ over y.
    Each year's titles are resampled once per bootstrap draw and shared by every Δ that uses them; 95% intervals."""
    rng = np.random.default_rng(seed)
    years = sorted(int(y) for y in nll["year"].unique())
    rows = []
    for part, col in PARTS.items():
        src = nll if part == "title" else nll[nll["n_tokens"] >= 2]  # under 2 tokens a title has no halves
        wide = src.pivot_table(index=["year", "title_id"], columns="vintage", values=col)
        by_year = {y: wide.loc[y] for y in years}  # a year's columns are NaN only for vintages that skip it
        counts = {y: rng.multinomial(len(by_year[y]), np.full(len(by_year[y]), 1 / len(by_year[y])), size=n_boot)
                  for y in years}
        for contrast in ("y", "exposed"):
            deltas, boots = {}, {}
            for y in years[1:]:
                c = y if contrast == "y" else exposed
                d_now = (by_year[y][y - 1] - by_year[y][c]).to_numpy()
                d_prev = (by_year[y - 1][y - 1] - by_year[y - 1][c]).to_numpy()
                deltas[y] = d_now.mean() - d_prev.mean()
                boots[y] = _resampled_means(d_now, counts[y]) - _resampled_means(d_prev, counts[y - 1])
                lo, hi = np.quantile(boots[y], [0.025, 0.975])
                rows.append({"year": str(y), "contrast": str(c) if contrast == "exposed" else "y", "part": part,
                             "delta": deltas[y], "lo": lo, "hi": hi,
                             "n_titles_y": len(d_now), "n_titles_prev": len(d_prev)})
            mean_boot = np.mean(list(boots.values()), axis=0)
            lo, hi = np.quantile(mean_boot, [0.025, 0.975])
            rows.append({"year": "mean", "contrast": str(exposed) if contrast == "exposed" else "y", "part": part,
                         "delta": float(np.mean(list(deltas.values()))), "lo": lo, "hi": hi,
                         "n_titles_y": None, "n_titles_prev": None})
    return pd.DataFrame(rows)


def cell_means(nll: pd.DataFrame) -> pd.DataFrame:
    """nll rows -> (vintage, year, titles, nll, nll_second): the mean NLL of each scored (vintage, year) cell."""
    g = nll.groupby(["vintage", "year"])
    return g.agg(titles=("title_id", "size"), nll=("nll", "mean"), nll_second=("nll_second", "mean")).reset_index()


def _free_device_memory() -> None:
    import torch

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--headlines", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--titles", type=Path, required=True)
    s.add_argument("--models", type=Path, required=True, help="folder holding datedgpt-YYYY-instruct/")
    s.add_argument("--out", type=Path, required=True, help="folder for one <vintage>.parquet per vintage")
    s.add_argument("--batch", type=int, default=BATCH)
    s = sub.add_parser("stats")
    s.add_argument("--nll", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    t0 = time.time()
    if a.cmd == "sample":
        titles = sample_titles(pd.read_parquet(a.headlines, columns=["date", "headline"]))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        titles.to_parquet(a.out, index=False)
        print(f"{len(titles):,} titles -> {a.out}")
        print(titles.groupby("year").size().to_string())
    elif a.cmd == "score":
        titles = pd.read_parquet(a.titles)
        a.out.mkdir(parents=True, exist_ok=True)
        for vintage, years in sorted(cells().items()):
            out = a.out / f"{vintage}.parquet"
            if out.exists():
                print(f"{vintage}: {out} exists, skipped")
                continue
            t1 = time.time()
            model, tok = load_vintage(a.models / f"datedgpt-{vintage}-instruct", vintage)
            res = score_vintage(model, tok, vintage, titles, years, a.batch)
            res.to_parquet(out.with_suffix(".tmp"), index=False)
            out.with_suffix(".tmp").rename(out)
            print(f"{vintage}: years {years}, {len(res):,} titles in {time.time() - t1:.0f} s -> {out}", flush=True)
            del model
            _free_device_memory()
    else:
        nll = pd.concat([pd.read_parquet(f) for f in sorted(a.nll.glob("*.parquet"))], ignore_index=True)
        a.out.mkdir(parents=True, exist_ok=True)
        dind, means = diff_in_diff(nll), cell_means(nll)
        dind.to_csv(a.out / "dind.csv", index=False)
        means.to_csv(a.out / "cells.csv", index=False)
        print(means.to_string(index=False))
        print(dind.to_string(index=False))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
