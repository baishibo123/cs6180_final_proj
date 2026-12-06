"""Pack scoring requests into a content-addressed bundle for Colab and check it before upload (docs/colab.md §2).

  golden  ~N vintage-2013 prompts with reference ScoreRows computed here in fp32, one prompt per forward pass.
          The Colab dry run compares its own outputs with them (colab.md §4).
  pack    build_requests -> units/<unit_id>.parquet per vintage, sorted by length, plus the golden folder and
          manifest.json; the folder is named sha256(manifest.json)[:16]. The RowMap is written next to it and
          never uploaded. check_bundle then re-reads everything from disk.

With --contexts, both commands build the context arm's requests instead (scoring.build_context_requests); its
prompt spec differs, so it has its own golden folder.

Usage (from the project root):
  .venv/bin/python -m pipeline.bundle golden --headlines data/processed/headlines_20131001_20231231.parquet \
      --model models/datedgpt-2013-instruct --n 2000 --out data/golden
  .venv/bin/python -m pipeline.bundle pack --headlines data/processed/headlines_20131001_20231231.parquet \
      --model models/datedgpt-2013-instruct --golden data/golden/<spec> --unit-tokens 8000000 --out data/bundles
  (context arm: add --contexts data/processed/contexts_20131001_20231231.parquet to both)

Units of 8M tokens are colab.md §5's choice.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.scoring import (CONTEXT_PROMPT, DATEDGPT_PROMPT, PROMPTS, REPOSITORY, SCORE_SCHEMA, UNIT_SCHEMA,
                              VINTAGE_PINS, Requests, _list_matrix, build_context_requests, build_requests, encode,
                              prompt_key, render_context_prompts, render_prompts, resolve_spec, row_ids, sha256_file,
                              spec_sha256)

GOLDEN_VINTAGE = 2013  # its weights are on the Mac (colab.md §2)
GOLDEN_FILES = ("inputs.parquet", "reference.parquet", "golden.json")
BUILDER_FILES = ("pipeline/scoring.py", "pipeline/bundle.py")
ROOT = Path(__file__).resolve().parents[1]


class BundleError(ValueError):
    pass


def _require(ok: bool, what: str) -> None:
    if not ok:
        raise BundleError(what)


def unit_table(keys, ids: pa.ListArray, n_tokens) -> pa.Table:
    return pa.Table.from_arrays([pa.array(np.asarray(keys), pa.int64()), ids.cast(pa.list_(pa.int32())),
                                 pa.array(np.asarray(n_tokens), pa.int32())], schema=UNIT_SCHEMA)


def score_table(keys, cand_logprob: np.ndarray, top_id: np.ndarray, top_logprob: np.ndarray) -> pa.Table:
    def lists(m: np.ndarray, typ) -> pa.ListArray:
        offsets = np.arange(0, m.size + 1, m.shape[1], dtype=np.int32)
        return pa.ListArray.from_arrays(pa.array(offsets), pa.array(m.ravel(), typ))
    return pa.Table.from_arrays([pa.array(np.asarray(keys), pa.int64()), lists(cand_logprob, pa.float32()),
                                 lists(top_id, pa.int32()), lists(top_logprob, pa.float32())], schema=SCORE_SCHEMA)


def select_golden(requests: Requests, n: int) -> pd.DataFrame:
    """n vintage-2013 requests spread evenly over the length ranking; the shortest and the longest are included."""
    g = requests.table[requests.table["vintage"].eq(GOLDEN_VINTAGE)].sort_values(["n_tokens", "prompt_key"])
    g = g.reset_index(drop=True)
    return g.iloc[np.unique(np.linspace(0, len(g) - 1, n).round().astype(int))]


def make_golden(requests: Requests, spec_info: dict, model_dir: Path, n: int, out_root: Path) -> Path:
    """Reference ScoreRows for the golden prompts: the dry-run spike's math in fp32, one prompt per forward pass."""
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    _require(sha256_file(model_dir / "model.safetensors") == VINTAGE_PINS[GOLDEN_VINTAGE][1],
             f"{model_dir}/model.safetensors is not the pinned vintage-{GOLDEN_VINTAGE} file")
    pick = select_golden(requests, n)
    ids = requests.store.take(pa.array(pick["seq"].to_numpy()))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).to(device).eval()
    cand = torch.tensor([c["id"] for c in spec_info["candidates"]], device=device)
    k = spec_info["top_k"]
    cl, ti, tl = [], [], []
    with torch.inference_mode():
        for seq in ids.to_pylist():
            hidden = model.model(input_ids=torch.tensor([seq], device=device)).last_hidden_state[0, -1]
            lp = torch.log_softmax(model.lm_head(hidden).float(), dim=-1)
            top = torch.topk(lp, k)
            cl.append(lp[cand].cpu().numpy())
            ti.append(top.indices.cpu().numpy().astype(np.int32))
            tl.append(top.values.cpu().numpy())
    out = out_root / spec_sha256(spec_info)[:16]
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(unit_table(pick["prompt_key"], ids, pick["n_tokens"]), out / "inputs.parquet")
    pq.write_table(score_table(pick["prompt_key"], np.stack(cl), np.stack(ti), np.stack(tl)), out / "reference.parquet")
    meta = {"vintage": GOLDEN_VINTAGE, "rows": len(pick), "spec_sha256": spec_sha256(spec_info),
            "numerics": {"dtype": "float32", "device": device, "prompts_per_forward": 1,
                         "torch": torch.__version__, "transformers": transformers.__version__},
            "inputs_sha256": sha256_file(out / "inputs.parquet"),
            "reference_sha256": sha256_file(out / "reference.parquet")}
    (out / "golden.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    return out


def pack_bundle(requests: Requests, rowmap: pd.DataFrame, spec_info: dict, golden_dir: Path, out_root: Path,
                unit_tokens: int, tokenizer_dir: Path) -> Path:
    """-> out_root/<bundle id>/ with manifest.json, units/ and golden/, and out_root/<bundle id>.rowmap.parquet."""
    golden = json.loads((golden_dir / "golden.json").read_text())
    _require(golden["spec_sha256"] == spec_sha256(spec_info), "the golden folder was made with another prompt spec")
    staging = out_root / ".staging"
    shutil.rmtree(staging, ignore_errors=True)
    (staging / "units").mkdir(parents=True)
    units, totals = {}, {}
    for vintage, g in requests.table.groupby("vintage", sort=True):
        g = g.sort_values(["n_tokens", "prompt_key"])
        cut = ((g["n_tokens"].cumsum() - g["n_tokens"]) // unit_tokens).to_numpy()
        for i, c in enumerate(np.unique(cut)):
            u = g[cut == c]
            unit_id = f"v{vintage}-{i:03d}"
            path = staging / "units" / f"{unit_id}.parquet"
            pq.write_table(unit_table(u["prompt_key"], requests.store.take(pa.array(u["seq"].to_numpy())),
                                      u["n_tokens"]), path)
            units[unit_id] = {"vintage": int(vintage), "rows": len(u), "tokens": int(u["n_tokens"].sum()),
                              "max_len": int(u["n_tokens"].max()), "sha256": sha256_file(path)}
        totals[str(vintage)] = {"rows": len(g), "tokens": int(g["n_tokens"].sum())}
    (staging / "golden").mkdir()
    for f in GOLDEN_FILES:
        shutil.copyfile(golden_dir / f, staging / "golden" / f)
    vintages = sorted({u["vintage"] for u in units.values()} | {GOLDEN_VINTAGE})
    manifest = {
        "format": 1,
        "spec": spec_info,
        "tokenizer": {f: sha256_file(tokenizer_dir / f) for f in ("tokenizer.json", "tokenizer.model")},
        "vintages": {str(v): {"repository": REPOSITORY.format(v), "revision": VINTAGE_PINS[v][0],
                              "model_safetensors_sha256": VINTAGE_PINS[v][1]} for v in vintages},
        "units": units,
        "golden": golden,
        "totals": totals,
        "builder": {f: sha256_file(ROOT / f) for f in BUILDER_FILES},
    }
    data = json.dumps(manifest, indent=1, sort_keys=True).encode()
    (staging / "manifest.json").write_bytes(data)
    final = out_root / hashlib.sha256(data).hexdigest()[:16]
    if final.exists():  # the same requests packed before: the same bytes
        shutil.rmtree(staging)
    else:
        staging.rename(final)
    rowmap.to_parquet(out_root / f"{final.name}.rowmap.parquet", index=False)
    return final


def _check_sequences(where: str, t: pa.Table, spec: dict) -> tuple[np.ndarray, list[bytes]]:
    """Checks 2, 3 and 5 on one table of unit rows. -> its prompt keys and a 128-bit hash of each sequence."""
    _require(t.schema.equals(UNIT_SCHEMA), f"{where}: schema {t.schema}")
    n = t["n_tokens"].to_numpy()
    ids = t["input_ids"].combine_chunks()
    offs, vals = ids.offsets.to_numpy(), ids.values.to_numpy()
    _require(bool(np.all(np.diff(n) >= 0)), f"{where}: rows not sorted by n_tokens")
    _require(np.array_equal(np.diff(offs), n), f"{where}: n_tokens differs from len(input_ids)")
    _require(int(vals.min()) >= 0 and int(vals.max()) < spec["vocab_size"], f"{where}: token id out of range")
    tail = np.asarray(spec["suffix_ids"])
    _require(bool(np.all(n > len(tail))), f"{where}: a sequence is too short")
    _require(bool(np.all(vals[offs[:-1]] == spec["bos_id"])), f"{where}: a sequence does not start with BOS")
    ends = vals[offs[1:, None] - len(tail) + np.arange(len(tail))]
    _require(bool(np.all(ends == tail)), f"{where}: a sequence does not end with the chat suffix")
    keys = t["prompt_key"].to_numpy()
    seqs = [vals[offs[i]:offs[i + 1]] for i in range(len(t))]
    _require(np.array_equal(keys, np.fromiter((prompt_key(s) for s in seqs), np.int64, len(seqs))),
             f"{where}: prompt_key does not match input_ids")
    return keys, [hashlib.blake2b(s.astype("<i4").tobytes(), digest_size=16).digest() for s in seqs]


def check_bundle(bundle: Path, rowmap: pd.DataFrame, headlines: pd.DataFrame, tok, tokenizer_dir: Path,
                 sample: int = 1000, contexts: pd.DataFrame | None = None) -> pd.DataFrame:
    """colab.md §2 checks 1-7 plus the golden folder; raises BundleError at the first failure. -> sizes per vintage.

    A context-arm bundle needs the contexts table its prompts were rendered from.
    """
    data = (bundle / "manifest.json").read_bytes()
    m = json.loads(data)
    spec = m["spec"]
    # 1. identity
    _require(bundle.name == hashlib.sha256(data).hexdigest()[:16], "folder name is not the manifest hash")
    # 6. pins: the spec as this code and tokenizer give it, the tokenizer files, the vintage revisions and weights
    prompt = PROMPTS.get(spec.get("template_id"))
    _require(prompt is not None and spec == resolve_spec(prompt, tok),
             "manifest spec differs from resolve_spec on this tokenizer")
    _require(prompt is not CONTEXT_PROMPT or contexts is not None, "a context-arm bundle needs its contexts table")
    for c in spec["candidates"]:
        _require(tok.convert_ids_to_tokens(c["id"]) == c["piece"] and c["piece"].lstrip("▁") == c["string"],
                 f"candidate {c} does not decode to its string")
    for f, h in m["tokenizer"].items():
        _require(sha256_file(tokenizer_dir / f) == h, f"{f} differs from the manifest")
    for v, pin in m["vintages"].items():
        _require((pin["revision"], pin["model_safetensors_sha256"]) == VINTAGE_PINS[int(v)]
                 and pin["repository"] == REPOSITORY.format(v), f"vintage {v} pin differs from colab.md A19")
    # 2, 3, 5 per unit; 1 for each unit file
    where_keys, full = [], {}
    for unit_id, u in sorted(m["units"].items()):
        path = bundle / "units" / f"{unit_id}.parquet"
        _require(sha256_file(path) == u["sha256"], f"{unit_id}: sha256 differs from the manifest")
        t = pq.read_table(path)
        n = t["n_tokens"].to_numpy()
        _require(len(t) == u["rows"] and int(n.sum()) == u["tokens"] and int(n.max()) == u["max_len"],
                 f"{unit_id}: rows, tokens or maximum length differ from the manifest")
        keys, hashes = _check_sequences(unit_id, t, spec)
        for k, h in zip(keys.tolist(), hashes):
            _require(full.setdefault(k, h) == h, f"prompt_key {k} maps to two sequences")
        where_keys.append(pd.DataFrame({"vintage": np.int16(u["vintage"]), "prompt_key": keys, "unit_id": unit_id,
                                        "row": np.arange(len(t)), "bytes": path.stat().st_size / len(t)}))
    placed = pd.concat(where_keys, ignore_index=True)
    _require(not placed.duplicated(["vintage", "prompt_key"]).any(), "a (vintage, prompt_key) sits in two units")
    # 4. coverage
    wanted = rowmap[["vintage", "prompt_key"]].drop_duplicates()
    joined = wanted.merge(placed, on=["vintage", "prompt_key"], how="outer", indicator=True)
    _require(not joined["_merge"].eq("left_only").any(), "a RowMap entry resolves to no unit row")
    _require(not joined["_merge"].eq("right_only").any(), "a unit row is referenced by no RowMap entry")
    # 5. a sample of rows rendered and tokenized again gives exactly the unit's token ids
    rows = rowmap.sample(min(sample, len(rowmap)), random_state=0)
    h = headlines.assign(row_id=row_ids(headlines)).set_index("row_id")
    if prompt is CONTEXT_PROMPT:
        texts = render_context_prompts(rows, h, contexts[contexts["row_id"].isin(rows["row_id"])], spec)
    else:
        texts = render_prompts(h.loc[rows["row_id"], "company"], h.loc[rows["row_id"], "headline"], spec)
    again = encode(texts, tok)
    at = rows.merge(placed, on=["vintage", "prompt_key"], how="left")
    tables = {}
    for i, r in enumerate(at.itertuples()):
        t = tables.setdefault(r.unit_id, pq.read_table(bundle / "units" / f"{r.unit_id}.parquet"))
        _require(t["input_ids"][r.row].as_py() == again[i].as_py(), f"row {r.row_id}: re-rendered prompt differs")
    # golden folder: files, keys, list widths, and the same sequence checks
    g = m["golden"]
    for f, key in (("inputs.parquet", "inputs_sha256"), ("reference.parquet", "reference_sha256")):
        _require(sha256_file(bundle / "golden" / f) == g[key], f"golden/{f}: sha256 differs from the manifest")
    gin, gref = pq.read_table(bundle / "golden" / "inputs.parquet"), pq.read_table(bundle / "golden" / "reference.parquet")
    _check_sequences("golden", gin, spec)
    _require(gref.schema.equals(SCORE_SCHEMA) and len(gin) == g["rows"]
             and np.array_equal(gin["prompt_key"].to_numpy(), gref["prompt_key"].to_numpy()),
             "golden reference does not match its inputs")
    _list_matrix(gref["cand_logprob"], len(spec["candidates"]), "golden cand_logprob")
    _list_matrix(gref["top_id"], spec["top_k"], "golden top_id")
    # 7. size, for colab.md §4's projection
    return placed.groupby("vintage").agg(units=("unit_id", "nunique"), rows=("row", "size"),
                                         MB=("bytes", lambda b: round(b.sum() / 1e6, 1)))


def _requests(headlines_path: Path, model_dir: Path, contexts_path: Path | None):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    headlines = pd.read_parquet(headlines_path, columns=["date", "year", "ticker", "company", "headline", "url"])
    if contexts_path is None:
        spec_info = resolve_spec(DATEDGPT_PROMPT, tok)
        return (tok, spec_info, headlines, None) + build_requests(headlines, spec_info, tok)
    spec_info, contexts = resolve_spec(CONTEXT_PROMPT, tok), pd.read_parquet(contexts_path)
    return (tok, spec_info, headlines, contexts) + build_context_requests(headlines, contexts, spec_info, tok)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("golden", "pack"):
        s = sub.add_parser(name)
        s.add_argument("--headlines", type=Path, required=True)
        s.add_argument("--model", type=Path, required=True, help="vintage-2013 folder: tokenizer, and weights for golden")
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--contexts", type=Path, default=None, help="context arm: the contexts table (context_pool)")
    sub.choices["golden"].add_argument("--n", type=int, default=2000)
    sub.choices["pack"].add_argument("--golden", type=Path, required=True)
    sub.choices["pack"].add_argument("--unit-tokens", type=int, required=True)
    a = p.parse_args()
    tok, spec_info, headlines, contexts, requests, rowmap = _requests(a.headlines, a.model, a.contexts)
    if a.cmd == "golden":
        print(make_golden(requests, spec_info, a.model, a.n, a.out))
        return
    bundle = pack_bundle(requests, rowmap, spec_info, a.golden, a.out, a.unit_tokens, a.model)
    sizes = check_bundle(bundle, rowmap, headlines, tok, a.model, contexts=contexts)
    totals = pd.DataFrame(json.loads((bundle / "manifest.json").read_text())["totals"]).T
    print(f"bundle {bundle}: all checks passed")
    print(sizes.join(totals.set_index(totals.index.astype("int16"))[["tokens"]]).to_string())


if __name__ == "__main__":
    main()
