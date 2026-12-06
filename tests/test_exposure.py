"""Unit tests for pipeline.exposure (ADR-002 amendment of 2026-12-06).

Tests marked needs_tokenizer build a tiny random Llama on the DatedGPT tokenizer in models/datedgpt-2013-instruct
and skip without it. Run: .venv/bin/python -m pytest -q tests
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.exposure import cell_means, cells, diff_in_diff, sample_titles, title_nll

MODEL = Path(__file__).resolve().parents[1] / "models" / "datedgpt-2013-instruct"
needs_tokenizer = pytest.mark.skipif(not (MODEL / "tokenizer.json").exists(), reason="DatedGPT tokenizer not on disk")


def test_sample_titles_puts_a_title_in_its_first_year_and_draws_per_year():
    rows = [("2013-11-04", "Alpha beats"), ("2014-02-03", "Alpha beats"),  # first seen in 2013
            ("2014-03-03", "Beta cuts"), ("2014-04-01", "Gamma rises"), ("2014-05-01", "Delta falls"),
            ("2014-05-02", "Delta falls"),  # a repeat within the year is one title
            ("2015-01-05", "Eps opens")]
    h = pd.DataFrame(rows, columns=["date", "headline"]).assign(date=lambda d: pd.to_datetime(d["date"]))
    t = sample_titles(h, per_year=2, first=2013, last=2015)
    assert t.groupby("year").size().to_dict() == {2013: 1, 2014: 2, 2015: 1}
    assert t.loc[t["year"] == 2013, "title"].tolist() == ["Alpha beats"]
    assert set(t.loc[t["year"] == 2014, "title"]) <= {"Beta cuts", "Gamma rises", "Delta falls"}
    assert t["title"].is_unique and t["title_id"].tolist() == list(range(len(t)))
    shuffled = h.sample(frac=1, random_state=1)  # the draw does not depend on row order
    pd.testing.assert_frame_equal(t, sample_titles(shuffled, per_year=2, first=2013, last=2015))


def test_cells_give_each_vintage_the_years_its_deltas_need():
    c = cells(2013, 2023, 2024)
    assert c[2013] == [2013, 2014] and c[2014] == [2013, 2014, 2015] and c[2023] == [2022, 2023]
    assert c[2024] == list(range(2013, 2024))
    assert sum(len(v) for v in c.values()) * 2000 == 84_000


@pytest.fixture(scope="module")
def tiny():
    import torch
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

    tok = AutoTokenizer.from_pretrained(MODEL)
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256)
    return LlamaForCausalLM(cfg).eval(), tok


TITLES = ["A", "Alpha beats estimates",
          "Beta cuts guidance sharply after a weak quarter in its largest market and names a new chief executive",
          "Gamma rises"]


@needs_tokenizer
def test_title_nll_matches_the_model_loss_and_is_the_same_batched(tiny):
    import torch

    model, tok = tiny
    alone = title_nll(model, tok, TITLES, batch=1)
    batched = title_nll(model, tok, TITLES, batch=4)
    cols = ["nll", "nll_first", "nll_second"]
    np.testing.assert_allclose(batched[cols].to_numpy(), alone[cols].to_numpy(), atol=1e-5)  # NaN equals NaN
    ids = torch.tensor([[tok.bos_token_id] + tok(TITLES[1], add_special_tokens=False)["input_ids"]])
    with torch.no_grad():
        loss = model(input_ids=ids, labels=ids).loss.item()  # transformers' own shifted mean NLL
    assert alone.loc[1, "nll"] == pytest.approx(loss, abs=1e-5)
    n = alone["n_tokens"].to_numpy()
    assert n[0] == 1 and np.isnan(alone.loc[0, "nll_first"]) and not np.isnan(alone.loc[0, "nll"])
    k = n // 2
    whole = (alone["nll_first"] * k + alone["nll_second"] * (n - k)) / n
    np.testing.assert_allclose(whole[1:], alone["nll"][1:], rtol=1e-6)
    pair = title_nll(model, tok, [TITLES[3], TITLES[2]], batch=2)  # a long title in the batch changes nothing
    assert pair.loc[0, "nll"] == pytest.approx(alone.loc[3, "nll"], abs=1e-5)


def _planted(f: float, g: float = 0.02, n: int = 300, seed: int = 0) -> pd.DataFrame:
    """NLL = title effect − f where the vintage could see the title's year − g per vintage year, plus noise."""
    rng = np.random.default_rng(seed)
    rows, tid = [], 0
    for y in (2013, 2014, 2015):
        effect = rng.normal(3.0, 0.5, n)
        for v, ys in cells(2013, 2015, 2024).items():
            if y in ys:
                val = effect - f * (v >= y) - g * (v - 2013) + rng.normal(0, 0.05, n)
                rows.append(pd.DataFrame({"vintage": np.int16(v), "year": np.int16(y),
                                          "title_id": np.arange(tid, tid + n), "n_tokens": 10,
                                          "nll": val, "nll_first": val, "nll_second": val}))
        tid += n
    return pd.concat(rows, ignore_index=True)


def test_diff_in_diff_recovers_a_planted_familiarity_and_nothing_without_one():
    d = diff_in_diff(_planted(0.1), n_boot=500)
    assert set(d["contrast"]) == {"y", "2024"} and set(d["year"]) == {"2014", "2015", "mean"}
    assert ((d["lo"] <= 0.1) & (d["hi"] >= 0.1)).all() and np.allclose(d["delta"], 0.1, atol=0.02)
    assert diff_in_diff(_planted(0.0), n_boot=500)["delta"].abs().max() < 0.03
    means = cell_means(_planted(0.1))
    assert len(means) == 2 + 3 + 2 + 3 and (means["titles"] == 300).all()
