"""Unit tests for pipeline.scoring and pipeline.bundle (docs/colab.md §1-2).

Tests marked needs_tokenizer use the DatedGPT tokenizer in models/datedgpt-2013-instruct and skip without it.
Run: .venv/bin/python -m pytest -q tests
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline.bundle import BundleError, check_bundle, pack_bundle, score_table, unit_table
from pipeline.scoring import (CONTEXT_PROMPT, DATEDGPT_PROMPT, build_context_requests, build_requests, collect_scores,
                              context_block, prompt_key, resolve_spec, row_ids, sha256_file, spec_sha256,
                              vintage_router)

MODEL = Path(__file__).resolve().parents[1] / "models" / "datedgpt-2013-instruct"
needs_tokenizer = pytest.mark.skipif(not (MODEL / "tokenizer.json").exists(), reason="DatedGPT tokenizer not on disk")


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


def headlines() -> pd.DataFrame:
    rows = [  # date, ticker, company, headline, url
        ("2013-12-30", "AAA", "Alpha", "Alpha beats estimates", "u0"),       # context only: no vintage
        ("2014-03-03", "AAA", "Alpha", "Alpha beats estimates", "u1"),
        ("2014-03-03", "AAA", "Alpha", "Alpha beats estimates", "u2"),       # same prompt, another URL
        ("2015-06-01", "AAA", "Alpha", "Alpha beats estimates", "u3"),       # same prompt, next year
        ("2015-06-01", "BBB", "Beta", "Beta cuts guidance {sharply}", "u4"),  # braces stay literal
    ]
    h = pd.DataFrame(rows, columns=["date", "ticker", "company", "headline", "url"])
    h["date"] = pd.to_datetime(h["date"])
    h["year"] = h["date"].dt.year.astype("int32")
    return h


def test_vintage_router_sends_year_y_to_y_minus_1_y_and_2024():
    out = vintage_router(pd.Series([2013, 2014, 2023]))
    assert sorted(map(tuple, out.to_numpy().tolist())) == [
        (1, 2013), (1, 2014), (1, 2024), (2, 2022), (2, 2023), (2, 2024)]


def test_vintage_router_refuses_a_year_without_vintage():
    for year in (2025, 2024):  # 2024 news would make vintage y the exposed vintage itself
        with pytest.raises(ValueError):
            vintage_router(pd.Series([year]))


def test_prompt_key_is_a_content_hash():
    k = prompt_key([1, 2, 3])
    assert k == prompt_key(np.array([1, 2, 3], dtype=np.int64)) and k != prompt_key([1, 2, 4])
    assert -2**63 <= k < 2**63


def test_row_ids_key_on_ticker_date_and_url():
    h = headlines()
    ids = row_ids(h)
    assert ids.is_unique and ids.iloc[1] != ids.iloc[2]  # rows 1 and 2 differ only by URL
    assert row_ids(h.iloc[[1]]).iloc[0] == ids.iloc[1]


@needs_tokenizer
def test_resolve_spec_reads_label_ids_and_chat_ends(tok):
    s = resolve_spec(DATEDGPT_PROMPT, tok)
    assert [(c["string"], c["id"], c["label"]) for c in s["candidates"]] == [
        ("good", 1781, True), ("bad", 4319, True), ("neutral", 21104, True), ("Good", 7197, False),
        ("Bad", 9178, False)]
    assert (s["chat_prefix"], s["chat_suffix"], s["bos_id"]) == ("<s>[INST] ", " [/INST]", 1)
    assert s["suffix_ids"] == [518, 29914, 25580, 29962]


@needs_tokenizer
def test_build_requests_dedups_per_vintage_and_maps_every_row(tok):
    spec = resolve_spec(DATEDGPT_PROMPT, tok)
    req, rowmap = build_requests(headlines(), spec, tok)
    assert len(rowmap) == 3 * 4  # four scored rows, three vintages each
    assert rowmap.groupby("vintage").size().to_dict() == {2013: 2, 2014: 4, 2015: 2, 2024: 4}
    # the Alpha prompt is one sequence, scored by vintages 2013, 2014, 2015 and 2024; Beta by 2014, 2015 and 2024.
    # Vintage 2014 scores Alpha once, although it reaches it both as y (2014 rows) and as y-1 (the 2015 row).
    assert len(req.store) == 2 and len(req.table) == 7
    assert not req.table.duplicated(["vintage", "prompt_key"]).any()
    assert set(map(tuple, rowmap[["vintage", "prompt_key"]].to_numpy().tolist())) == \
        set(map(tuple, req.table[["vintage", "prompt_key"]].to_numpy().tolist()))
    # the fast path (prefix + text + suffix, tokenized in batches) equals apply_chat_template, one prompt at a time
    stored = [s.as_py() for s in req.store]
    for company, headline in [("Alpha", "Alpha beats estimates"), ("Beta", "Beta cuts guidance {sharply}")]:
        text = DATEDGPT_PROMPT.template.format(company=company, headline=headline)
        rendered = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False)
        assert tok(rendered, add_special_tokens=False)["input_ids"] in stored
    assert any("{sharply}" in tok.decode(s) for s in stored)


def _golden(tmp_path: Path, req, spec: dict) -> Path:
    """A golden folder with made-up reference scores (no model run)."""
    g = req.table[req.table["vintage"].eq(2013)]
    d = tmp_path / "golden"
    d.mkdir()
    pq.write_table(unit_table(g["prompt_key"], req.store.take(pa.array(g["seq"].to_numpy())), g["n_tokens"]),
                   d / "inputs.parquet")
    n, c, k = len(g), len(spec["candidates"]), spec["top_k"]
    pq.write_table(score_table(g["prompt_key"], np.full((n, c), -1.0, np.float32), np.zeros((n, k), np.int32),
                               np.full((n, k), -1.0, np.float32)), d / "reference.parquet")
    meta ={"vintage": 2013, "rows": n, "spec_sha256": spec_sha256(spec), "numerics": {"dtype": "float32"},
            "inputs_sha256": sha256_file(d / "inputs.parquet"), "reference_sha256": sha256_file(d / "reference.parquet")}
    (d / "golden.json").write_text(json.dumps(meta))
    return d


@pytest.fixture
def packed(tmp_path, tok):
    spec = resolve_spec(DATEDGPT_PROMPT, tok)
    h = headlines()
    req, rowmap = build_requests(h, spec, tok)
    bundle = pack_bundle(req, rowmap, spec, _golden(tmp_path, req, spec), tmp_path / "bundles", unit_tokens=10,
                         tokenizer_dir=MODEL)
    return bundle, rowmap, h, req


@needs_tokenizer
def test_pack_bundle_is_content_addressed_and_passes_its_checks(packed, tok, tmp_path):
    bundle, rowmap, h, req = packed
    sizes = check_bundle(bundle, rowmap, h, tok, MODEL)
    assert sizes["rows"].to_dict() == {2013: 1, 2014: 2, 2015: 2, 2024: 2}
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert all(u["rows"] == 1 for u in manifest["units"].values())  # unit_tokens=10 puts each prompt in its own unit
    spec = manifest["spec"]
    again = pack_bundle(req, rowmap, spec, bundle / "golden", tmp_path / "bundles", 10, MODEL)
    assert again == bundle  # the same requests give the same folder


@needs_tokenizer
def test_check_bundle_catches_a_changed_unit_and_a_missing_row(packed, tok):
    bundle, rowmap, h, _ = packed
    with pytest.raises(BundleError, match="resolves to no unit row"):
        extra = rowmap.iloc[[0]].assign(prompt_key=123)
        check_bundle(bundle, pd.concat([rowmap, extra]), h, tok, MODEL)
    unit = sorted((bundle / "units").iterdir())[0]
    pq.write_table(pq.read_table(unit).slice(0, 0), unit)  # the unit loses its row
    with pytest.raises(BundleError, match="sha256"):
        check_bundle(bundle, rowmap, h, tok, MODEL)


def _fake_run(run: Path, bundle: Path, probs: np.ndarray) -> list[str]:
    """A run folder as colab.md §5 lays it out: scores/<unit_id>.parquet plus done/<unit_id>.json."""
    (run / "scores").mkdir(parents=True)
    (run / "done").mkdir()
    units = sorted(json.loads((bundle / "manifest.json").read_text())["units"])
    for unit_id in units:
        keys = pq.read_table(bundle / "units" / f"{unit_id}.parquet")["prompt_key"].to_numpy()
        n = len(keys)
        top = np.tile(np.linspace(-1, -3, 10, dtype=np.float32), (n, 1))
        out = run / "scores" / f"{unit_id}.parquet"
        pq.write_table(score_table(keys, np.tile(probs, (n, 1)), np.zeros((n, 10), np.int32), top), out)
        (run / "done" / f"{unit_id}.json").write_text(json.dumps({"rows": n, "sha256": sha256_file(out)}))
    return units


@needs_tokenizer
def test_collect_scores_joins_raw_outputs_back_to_rows(packed, tmp_path):
    bundle, rowmap, _, _ = packed
    run = tmp_path / "run"
    units = _fake_run(run, bundle, np.log(np.array([0.5, 0.3, 0.1, 0.05, 0.02], dtype=np.float32)))
    sig = collect_scores(run, bundle, rowmap)
    assert len(sig) == len(rowmap) and sig["row_id"].nunique() == 4
    assert sig["lp_good"].iloc[0] == pytest.approx(np.log(0.5)) and sig["label_mass"].iloc[0] == pytest.approx(0.9)
    (run / "done" / f"{units[0]}.json").unlink()  # an output without its marker is not accepted
    with pytest.raises(FileNotFoundError):
        collect_scores(run, bundle, rowmap)
    assert len(collect_scores(run, bundle, rowmap, allow_missing=True)) < len(rowmap)


@needs_tokenizer
def test_collect_scores_rejects_an_output_that_differs_from_its_marker(packed, tmp_path):
    bundle, rowmap, _, _ = packed
    run = tmp_path / "run"
    units = _fake_run(run, bundle, np.log(np.array([0.5, 0.3, 0.1, 0.05, 0.02], dtype=np.float32)))
    marker = run / "done" / f"{units[0]}.json"
    marker.write_text(json.dumps({"rows": 1, "sha256": "0" * 64}))
    with pytest.raises(ValueError, match="sha256"):
        collect_scores(run, bundle, rowmap)


def _drop(run: Path, bundle: Path, unit_id: str, key: int, listed: bool = True) -> None:
    """Rewrite one unit of a fake run as the job writes a unit that dropped `key` (ADR-010 amendment)."""
    out = run / "scores" / f"{unit_id}.parquet"
    t = pq.read_table(out)
    pq.write_table(t.filter(pa.array(t["prompt_key"].to_numpy() != key)), out)
    rows = pq.read_metadata(bundle / "units" / f"{unit_id}.parquet").num_rows  # "rows" stays the unit's input rows
    marker = {"rows": rows, "sha256": sha256_file(out), "dropped": [int(key)] if listed else []}
    (run / "done" / f"{unit_id}.json").write_text(json.dumps(marker))


@needs_tokenizer
def test_collect_scores_leaves_out_every_route_of_a_row_with_a_dropped_prompt(packed, tmp_path):
    bundle, rowmap, _, _ = packed
    run = tmp_path / "run"
    _fake_run(run, bundle, np.log(np.array([0.5, 0.3, 0.1, 0.05, 0.02], dtype=np.float32)))
    beta = int(rowmap.loc[rowmap["ticker"].eq("BBB"), "prompt_key"].iloc[0])
    units = json.loads((bundle / "manifest.json").read_text())["units"]
    uid = next(u for u, v in units.items() if v["vintage"] == 2015
               and beta in pq.read_table(bundle / "units" / f"{u}.parquet")["prompt_key"].to_numpy())
    _drop(run, bundle, uid, beta)
    sig = collect_scores(run, bundle, rowmap)
    # only vintage 2015 dropped Beta's prompt, yet its row also leaves vintages 2014 and 2024
    assert set(sig["ticker"]) == {"AAA"} and len(sig) == len(rowmap) - 3
    assert (sig.attrs["dropped_prompts"], sig.attrs["dropped_rows"]) == (1, 1)
    marker = run / "done" / f"{uid}.json"
    marker.write_text(json.dumps({**json.loads(marker.read_text()), "dropped": [beta, 123]}))
    with pytest.raises(ValueError, match="not keys of the input unit"):
        collect_scores(run, bundle, rowmap)
    _drop(run, bundle, uid, beta, listed=False)  # a key that is missing without being listed is refused
    with pytest.raises(ValueError, match="less its dropped keys"):
        collect_scores(run, bundle, rowmap)


def context_headlines() -> pd.DataFrame:
    """headlines() with another title for u0, the context-only row."""
    h = headlines()
    h.loc[h["url"] == "u0", "headline"] = "Alpha opens a plant"
    return h


def contexts(h: pd.DataFrame) -> pd.DataFrame:
    """u1 and u2 (one prompt) see u0 as top 5 and u4 as placebo; u3 has no top 5; u4 sees u1, then u0."""
    rid = dict(zip(h["url"], row_ids(h)))
    rows = [("u1", "ctx_top5", 1, "u0"), ("u2", "ctx_top5", 1, "u0"), ("u1", "ctx_placebo", 1, "u4"),
            ("u2", "ctx_placebo", 1, "u4"), ("u3", "ctx_placebo", 1, "u4"),
            ("u4", "ctx_top5", 2, "u0"), ("u4", "ctx_top5", 1, "u1"), ("u4", "ctx_placebo", 1, "u0")]
    return pd.DataFrame({"row_id": [rid[r[0]] for r in rows], "arm": [r[1] for r in rows],
                         "slot": np.array([r[2] for r in rows], np.int8), "ctx_row_id": [rid[r[3]] for r in rows]})


@needs_tokenizer
def test_build_context_requests_renders_three_arms_for_vintage_y_minus_1(tok):
    h, spec = context_headlines(), resolve_spec(CONTEXT_PROMPT, tok)
    req, rowmap = build_context_requests(h, contexts(h), spec, tok)
    assert len(rowmap) == 4 * 3 and rowmap.groupby("vintage").size().to_dict() == {2013: 6, 2014: 6}
    key = rowmap.assign(url=rowmap["row_id"].map(dict(zip(row_ids(h), h["url"])))).set_index(["url", "arm"])["prompt_key"]
    assert all(key[("u1", a)] == key[("u2", a)] for a in ("ctx_none", "ctx_top5", "ctx_placebo"))  # one prompt
    assert key[("u3", "ctx_top5")] == key[("u3", "ctx_none")]  # no top 5: the prompt has no block
    assert key[("u1", "ctx_top5")] != key[("u1", "ctx_placebo")]
    stored = [x.as_py() for x in req.store]
    for lines in ([], ["Alpha beats estimates", "Alpha opens a plant"]):  # u4's top 5 is u1 (slot 1), then u0
        text = CONTEXT_PROMPT.template.format(context=context_block(lines), company="Beta",
                                              headline="Beta cuts guidance {sharply}")
        rendered = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False)
        assert tok(rendered, add_special_tokens=False)["input_ids"] in stored
    assert text.startswith("Earlier news:\n- Alpha beats estimates\n- Alpha opens a plant\n\nHeadline: Beta")


@needs_tokenizer
def test_context_bundle_passes_its_checks_only_with_its_contexts(tmp_path, tok):
    h, spec = context_headlines(), resolve_spec(CONTEXT_PROMPT, tok)
    ctx = contexts(h)
    req, rowmap = build_context_requests(h, ctx, spec, tok)
    bundle = pack_bundle(req, rowmap, spec, _golden(tmp_path, req, spec), tmp_path / "bundles", 10, MODEL)
    assert check_bundle(bundle, rowmap, h, tok, MODEL, contexts=ctx)["rows"].sum() == len(req.table)
    with pytest.raises(BundleError, match="contexts table"):
        check_bundle(bundle, rowmap, h, tok, MODEL)
    with pytest.raises(BundleError, match="re-rendered prompt differs"):
        check_bundle(bundle, rowmap, h, tok, MODEL, contexts=ctx.assign(slot=-ctx["slot"]))  # u4's order flips
