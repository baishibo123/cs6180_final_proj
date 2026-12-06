"""Scoring requests and raw scores on the Mac side of the Colab seam (docs/colab.md §1-2).

build_requests  routes each headline row to vintages y-1, y and 2024 (ADR-002), renders the DatedGPT prompt (ADR-010),
                tokenizes it once, since one tokenizer serves every vintage (colab.md A18), and keeps one
                request per (vintage, token sequence).
build_context_requests  does the same for the context arm (ADR-005 amendments): every row rendered once per
                CONTEXT_ARMS condition in layout B, scored by vintage y-1 only.
collect_scores  joins Colab's raw outputs back to the rows. It derives no score (ADR-003).

pipeline/bundle.py packs the requests into the bundle that goes to Colab and checks it.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

FIRST_SCORED_YEAR = 2014  # earlier rows are context only (ADR-005 amendment of 2026-12-02)
EXPOSED_VINTAGE = 2024    # the lookahead-exposed vintage (ADR-002)
REPOSITORY = "datedgpt/datedgpt-{}-instruct"
# colab.md A19: the revision (`main` on 2026-12-01) and the SHA256 of model.safetensors, per vintage
VINTAGE_PINS = {
    2013: ("c4288c4680c3d82b0aa14ebe95c91d92c8a6668e", "09bc26a68acefd3ee01cc89423996e750ce09c3679ab3a0101048880111f7ee7"),
    2014: ("b94000747ef97dd9ab71a66c7ef6f7e2d29e853c", "37f407cc7b6e913ab94807ab75b18b29343893327e236b4dbcb4842675c6984a"),
    2015: ("09dcadf9e2c091ec5b9ab5edf58c284cd3250469", "878785b86c00222caee9077cedda7ddcd3a02ef5da3eca065cdda4584dc4b560"),
    2016: ("8d66e16b20f44fa6c0fb6083f91789af1523a989", "dd5770063bb783ae16f55700975f8929fe14a10277be5a1d5f1d17884663b59f"),
    2017: ("aa95ea00fca700811f3d14e9991ef59101182376", "252f6be0db1887f4ca00fb5071d1962277d46feaab659060d80b448ecae001f3"),
    2018: ("05ad5bb33bb859ee5f979cca96812eb5a14384a7", "9f94803ef83de951f889258a7a0fb8b101e42e5317e85c340c68eb095cc12c59"),
    2019: ("a1d6689fd350fff2b969860762b89f25df899f57", "04a00f5b9d4cd4a8d7b28ded6050fa824fccecda354236b9e058e74ee2e9c84d"),
    2020: ("407cf0c746be710a268e0ed54c012d43d0453b6c", "6e85582d5f8e83c2924dc6ddb928c8ab6c389676e3eb9441347626cfd9e668c3"),
    2021: ("ac1b847bf836e2168af1a468f487b1f39e8c75c5", "9975ff7c7e7d190bbba4aba1c3a3ef61a951ab7c6ab141d24920c56fbe0a2512"),
    2022: ("3fde1bcb0e69c363a786c93320e76b32d34ea5cc", "539d8c2e40fe7ff8e35ba310fcad8d55ce77d74df4221c2f872f92ce260eb211"),
    2023: ("7314fa3e58a921c9b0cd3e320cf3f44145b94e5c", "a2791d552d8f5085bf4cd2ced80a5eff748c89841a57eae1cf2292185d6a3e1c"),
    2024: ("c69bde89c808adfa97d9ee5830e0b135c58450a1", "9386ac1eba5a0eeb642e54a87ec41a1ba107301a6cb58f79d88b4bd8d16f4b6c"),
}

# Unit rows go to Colab; score rows come back, one per unit row (colab.md §1 ScoreRow).
UNIT_SCHEMA = pa.schema([("prompt_key", pa.int64()), ("input_ids", pa.list_(pa.int32())), ("n_tokens", pa.int32())])
SCORE_SCHEMA = pa.schema([("prompt_key", pa.int64()), ("cand_logprob", pa.list_(pa.float32())),
                          ("top_id", pa.list_(pa.int32())), ("top_logprob", pa.list_(pa.float32()))])


@dataclass(frozen=True)
class PromptSpec:
    template_id: str
    template: str                  # str.format with {company} and {headline}; the chat template wraps it
    labels: tuple[str, ...]        # the label set; each label is one token
    candidates: tuple[str, ...]    # labels first; Colab stores the log-probability of each one's token
    top_k: int                     # Colab also stores the k most likely next tokens


# The DatedGPT paper's prompt (ADR-010 amendment). "Neutral" is three tokens, so only top_k can show it.
DATEDGPT_PROMPT = PromptSpec(
    template_id="datedgpt-paper",
    template=("Classify this news headline as either good, or bad, or neutral for the stock price of {company}. "
              "Headline: {headline}"),
    labels=("good", "bad", "neutral"),
    candidates=("good", "bad", "neutral", "Good", "Bad"),
    top_k=10,
)

# The context arm's prompt, layout B (ADR-005 amendment): context block, headline, the question last. {context}
# is context_block(...): empty for ctx_none, so that condition is layout B without a block.
CONTEXT_PROMPT = PromptSpec(
    template_id="datedgpt-paper-context-b",
    template=("{context}Headline: {headline}\n\n"
              "Classify this news headline as either good, or bad, or neutral for the stock price of {company}."),
    labels=DATEDGPT_PROMPT.labels,
    candidates=DATEDGPT_PROMPT.candidates,
    top_k=DATEDGPT_PROMPT.top_k,
)
PROMPTS = {p.template_id: p for p in (DATEDGPT_PROMPT, CONTEXT_PROMPT)}
CONTEXT_ARMS = ("ctx_none", "ctx_top5", "ctx_placebo")  # ADR-005 amendment: one bundle, one session


@dataclass
class Requests:
    table: pd.DataFrame  # vintage, prompt_key, n_tokens, seq: the row of `store` holding the token ids
    store: pa.ListArray  # list<int32>, one token sequence per distinct prompt


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _token_ids(tok, text: str) -> list[int]:
    return list(tok(text, add_special_tokens=False)["input_ids"])


def chat_wrapper(tok) -> tuple[str, str]:
    """The text the chat template puts before and after a single user message."""
    mark = "\x00"
    prefix, suffix = tok.apply_chat_template([{"role": "user", "content": mark}], tokenize=False).split(mark)
    return prefix, suffix


def resolve_spec(spec: PromptSpec, tok) -> dict:
    """The spec as the manifest records it, with the token ids the bundle checks rely on."""
    prefix, suffix = chat_wrapper(tok)
    a, b = _token_ids(tok, prefix + "alpha" + suffix), _token_ids(tok, prefix + "Beta 7" + suffix)
    n = 0
    while n < min(len(a), len(b)) and a[-1 - n] == b[-1 - n]:
        n += 1
    if a[0] != tok.bos_token_id or n == 0:
        raise ValueError("the chat template does not start with BOS or has no fixed ending")
    if tuple(spec.candidates[:len(spec.labels)]) != spec.labels:
        raise ValueError("the candidates must start with the labels, in order")
    candidates = []
    for s in spec.candidates:
        ids = _token_ids(tok, s)
        if len(ids) != 1:
            raise ValueError(f"candidate {s!r} is {len(ids)} tokens; each candidate must be one token")
        candidates.append({"string": s, "id": ids[0], "piece": tok.convert_ids_to_tokens(ids[0]),
                           "label": s in spec.labels})
    return {"template_id": spec.template_id, "template": spec.template, "chat_prefix": prefix,
            "chat_suffix": suffix, "bos_id": a[0], "suffix_ids": a[len(a) - n:], "candidates": candidates,
            "top_k": spec.top_k, "vocab_size": len(tok)}


def spec_sha256(spec_info: dict) -> str:
    return hashlib.sha256(json.dumps(spec_info, sort_keys=True).encode()).hexdigest()


def _hash64(data: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little", signed=True)


def prompt_key(ids) -> int:
    """64-bit content hash of a token-id sequence (as little-endian int32), as a signed int64."""
    return _hash64(np.ascontiguousarray(ids, dtype="<i4").tobytes())


def row_ids(headlines: pd.DataFrame) -> pd.Series:
    """64-bit hash of (ticker, date, url), the key that drop_row_duplicates leaves unique."""
    text = headlines["ticker"] + "|" + headlines["date"].dt.strftime("%Y-%m-%d") + "|" + headlines["url"]
    return pd.Series([_hash64(s.encode()) for s in text], index=headlines.index, dtype="int64")


def vintage_router(year: pd.Series) -> pd.DataFrame:
    """(pos, vintage) pairs: news of year y goes to vintage y-1 (lookahead-free), to vintage y (knows year y)
    and to EXPOSED_VINTAGE (knows every year), as the ADR-002 amendment of 2026-12-05 sets out.

    pos is the row's position in `year`. Rows before FIRST_SCORED_YEAR are context only and go nowhere.
    """
    y = year.to_numpy()
    pos = np.flatnonzero(y >= FIRST_SCORED_YEAR)
    free, own = y[pos] - 1, y[pos]
    bad = sorted({int(v) for v in own if v - 1 not in VINTAGE_PINS or v not in VINTAGE_PINS or v >= EXPOSED_VINTAGE})
    if bad:
        raise ValueError(f"news years {bad} lack vintage y-1 or y below the exposed vintage {EXPOSED_VINTAGE}")
    return pd.DataFrame({"pos": np.concatenate([pos, pos, pos]),
                         "vintage": np.concatenate([free, own, np.full(len(pos), EXPOSED_VINTAGE)]).astype("int16")})


def render_prompts(company, headline, spec_info: dict) -> list[str]:
    """Chat-wrapped prompts, as apply_chat_template would render them one at a time."""
    t, p, s = spec_info["template"], spec_info["chat_prefix"], spec_info["chat_suffix"]
    return [p + t.format(company=c, headline=h) + s for c, h in zip(company, headline)]


def context_block(lines) -> str:
    """'Earlier news:' and one '- ' line per context headline, then a blank line; empty without context."""
    return "Earlier news:\n" + "".join(f"- {t}\n" for t in lines) + "\n" if len(lines) else ""


def render_context_prompts(rows: pd.DataFrame, by_id: pd.DataFrame, contexts: pd.DataFrame, spec_info: dict) -> list[str]:
    """rows(row_id, arm) -> chat-wrapped context-arm prompts.

    by_id: headline rows indexed by row_id (company, headline). contexts(row_id, arm, slot, ctx_row_id) lists each
    (row, arm)'s context headlines; slot 1 comes first. A (row, arm) without contexts rows gets no block.
    """
    t, p, s = spec_info["template"], spec_info["chat_prefix"], spec_info["chat_suffix"]
    c = contexts.sort_values(["row_id", "arm", "slot"])
    c = c.assign(text=by_id.loc[c["ctx_row_id"], "headline"].to_numpy())
    lines = c.groupby(["row_id", "arm"], sort=False)["text"].agg(list).to_dict()
    company, headline = by_id.loc[rows["row_id"], "company"].to_numpy(), by_id.loc[rows["row_id"], "headline"].to_numpy()
    return [p + t.format(context=context_block(lines.get((r, a), ())), company=co, headline=hl) + s
            for r, a, co, hl in zip(rows["row_id"], rows["arm"], company, headline)]


def encode(texts: list[str], tok, chunk: int = 100_000) -> pa.ListArray:
    """Token ids of each text, as an Arrow list<int32> array."""
    lengths, parts = [], []
    for i in range(0, len(texts), chunk):
        ids = tok(texts[i:i + chunk], add_special_tokens=False)["input_ids"]
        lengths.extend(len(x) for x in ids)
        parts.append(np.fromiter(itertools.chain.from_iterable(ids), dtype=np.int32))
    offsets = np.zeros(len(texts) + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(lengths)
    values = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int32)
    return pa.ListArray.from_arrays(pa.array(offsets), pa.array(values))


def _dedup_requests(texts: list[str], code: np.ndarray, vintage: np.ndarray, tok) -> tuple[Requests, np.ndarray]:
    """Distinct prompt texts, and each route's text code and vintage -> Requests, one per (vintage, prompt_key),
    and each route's prompt_key. Tokenizes every text once; two texts with one key must be one token sequence."""
    seqs = encode(texts, tok)
    offs, vals = seqs.offsets.to_numpy(), seqs.values.to_numpy()
    keys = np.fromiter((prompt_key(vals[offs[i]:offs[i + 1]]) for i in range(len(texts))), dtype=np.int64,
                       count=len(texts))
    ukeys, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    for i in np.flatnonzero(first[inverse] != np.arange(len(keys))):  # a text whose key an earlier text has
        j = first[inverse[i]]
        if not np.array_equal(vals[offs[i]:offs[i + 1]], vals[offs[j]:offs[j + 1]]):
            raise ValueError(f"prompt_key collision: {texts[i]!r} vs {texts[j]!r}")
    seq = inverse[code]
    table = pd.DataFrame({"vintage": vintage, "seq": seq}).drop_duplicates()
    table["prompt_key"] = ukeys[table["seq"].to_numpy()]
    table["n_tokens"] = np.diff(offs)[first][table["seq"].to_numpy()].astype("int32")
    table = table.sort_values(["vintage", "n_tokens", "prompt_key"]).reset_index(drop=True)
    return Requests(table[["vintage", "prompt_key", "n_tokens", "seq"]], seqs.take(pa.array(first))), ukeys[seq]


def _unique_row_ids(h: pd.DataFrame) -> pd.Series:
    rid = row_ids(h)
    if rid.duplicated().any():
        raise ValueError("row_id is not unique: (ticker, date, url) repeats, or a 64-bit hash collided")
    return rid


def build_requests(headlines: pd.DataFrame, spec_info: dict, tok) -> tuple[Requests, pd.DataFrame]:
    """-> Requests, one per (vintage, prompt_key), and rowmap(row_id, ticker, date, arm, vintage, prompt_key).

    Identical prompts are tokenized and scored once; the rows stay separate (colab.md §1).
    """
    h = headlines.reset_index(drop=True)
    rid = _unique_row_ids(h)
    routes = vintage_router(h["year"])
    pos = routes["pos"].to_numpy()
    scored = np.unique(pos)
    codes, pairs = pd.MultiIndex.from_arrays([h["company"].to_numpy()[scored],
                                              h["headline"].to_numpy()[scored]]).factorize()
    texts = render_prompts(pairs.get_level_values(0), pairs.get_level_values(1), spec_info)
    code_of_pos = np.full(len(h), -1)
    code_of_pos[scored] = codes
    requests, keys = _dedup_requests(texts, code_of_pos[pos], routes["vintage"].to_numpy(), tok)
    rowmap = pd.DataFrame({"row_id": rid.to_numpy()[pos], "ticker": h["ticker"].to_numpy()[pos],
                           "date": h["date"].to_numpy()[pos], "arm": "base", "vintage": routes["vintage"].to_numpy(),
                           "prompt_key": keys})
    return requests, rowmap


def build_context_requests(headlines: pd.DataFrame, contexts: pd.DataFrame, spec_info: dict,
                           tok) -> tuple[Requests, pd.DataFrame]:
    """-> Requests, one per (vintage, prompt_key), and rowmap(row_id, ticker, date, arm, vintage, prompt_key).

    Every row dated FIRST_SCORED_YEAR or later is rendered once per CONTEXT_ARMS arm, with its context headlines
    from contexts(row_id, arm, slot, ctx_row_id), and scored by vintage y-1 only (ADR-005).
    """
    h = headlines.reset_index(drop=True)
    rid = _unique_row_ids(h)
    free = vintage_router(h["year"])
    free = free[free["vintage"].to_numpy() == h["year"].to_numpy()[free["pos"].to_numpy()] - 1]  # vintage y-1 only
    pos, n = free["pos"].to_numpy(), len(CONTEXT_ARMS)
    routes = pd.DataFrame({"row_id": np.tile(rid.to_numpy()[pos], n), "arm": np.repeat(CONTEXT_ARMS, len(pos)),
                           "pos": np.tile(pos, n), "vintage": np.tile(free["vintage"].to_numpy(), n)})
    texts = render_context_prompts(routes, h.set_index(rid), contexts, spec_info)
    code, uniq = pd.factorize(pd.Series(texts, dtype=object))
    requests, keys = _dedup_requests(list(uniq), code, routes["vintage"].to_numpy(), tok)
    p = routes["pos"].to_numpy()
    rowmap = pd.DataFrame({"row_id": routes["row_id"].to_numpy(), "ticker": h["ticker"].to_numpy()[p],
                           "date": h["date"].to_numpy()[p], "arm": routes["arm"].to_numpy(),
                           "vintage": routes["vintage"].to_numpy(), "prompt_key": keys})
    return requests, rowmap


def _list_matrix(col: pa.ChunkedArray, width: int, what: str) -> np.ndarray:
    arr = col.combine_chunks()
    if not np.all(np.diff(arr.offsets.to_numpy()) == width):
        raise ValueError(f"{what}: every row must hold {width} values")
    return arr.values.to_numpy().reshape(-1, width)


def collect_scores(run_dir: Path, bundle_dir: Path, rowmap: pd.DataFrame, allow_missing: bool = False) -> pd.DataFrame:
    """Join a run's outputs to the rows -> signal table (row_id, ticker, date, arm, vintage, lp_<candidate>…, label_mass).

    run_dir is a run folder as colab.md §5 lays it out: scores/<unit_id>.parquet, accepted only with its
    done/<unit_id>.json marker. Each accepted output must match its marker's sha256 and hold its input unit's
    prompt keys in the same order, less the keys the marker lists as "dropped" (prompts whose fp16 output was not
    finite, ADR-010), with finite log-probabilities ≤ 0 and the top k in descending order. A row with a dropped
    prompt in any route is left out of all its routes, so every contrast compares the same rows;
    attrs["dropped_prompts"] and attrs["dropped_rows"] count what was left out.
    lp_<candidate> is the log-probability of that candidate's token over the full vocabulary, as Colab wrote it;
    label_mass is the probability the labels hold together. With allow_missing, units without a marker are
    skipped and their rows left out.
    """
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    cands = [c["string"] for c in manifest["spec"]["candidates"]]
    labels = [c["string"] for c in manifest["spec"]["candidates"] if c["label"]]
    k = manifest["spec"]["top_k"]
    parts, drops = [], []
    for unit_id, unit in sorted(manifest["units"].items()):
        marker, path = run_dir / "done" / f"{unit_id}.json", run_dir / "scores" / f"{unit_id}.parquet"
        if not marker.exists():
            if allow_missing:
                continue
            raise FileNotFoundError(f"unit {unit_id} has no done marker in {run_dir}")
        meta = json.loads(marker.read_text())
        if sha256_file(path) != meta["sha256"]:
            raise ValueError(f"{unit_id}: output sha256 differs from its done marker")
        got = pq.read_table(path)
        if not got.schema.equals(SCORE_SCHEMA):
            raise ValueError(f"{unit_id}: output schema {got.schema} is not the ScoreRow schema")
        want = pq.read_table(bundle_dir / "units" / f"{unit_id}.parquet", columns=["prompt_key"])["prompt_key"]
        want = want.to_numpy()
        dropped = np.asarray(meta.get("dropped", []), dtype=np.int64)  # a marker without the field dropped nothing
        if len(np.unique(dropped)) != len(dropped) or not np.isin(dropped, want).all():
            raise ValueError(f"{unit_id}: the marker's dropped keys repeat, or are not keys of the input unit")
        keys = got["prompt_key"].to_numpy()
        if not np.array_equal(keys, want[~np.isin(want, dropped)]):
            raise ValueError(f"{unit_id}: output prompt keys differ from the input unit's less its dropped keys, "
                             "or their order does")
        drops.append(pd.DataFrame({"vintage": np.full(len(dropped), unit["vintage"], dtype=np.int16),
                                   "prompt_key": dropped}))
        lp = _list_matrix(got["cand_logprob"], len(cands), f"{unit_id} cand_logprob")
        top = _list_matrix(got["top_logprob"], k, f"{unit_id} top_logprob")
        _list_matrix(got["top_id"], k, f"{unit_id} top_id")
        if not (np.isfinite(lp).all() and (lp <= 0).all() and np.isfinite(top).all() and (top <= 0).all()):
            raise ValueError(f"{unit_id}: a log-probability is not finite or is above 0")
        if not (np.diff(top, axis=1) <= 0).all():
            raise ValueError(f"{unit_id}: the top {k} are not in descending order")
        part = pd.DataFrame(lp.astype("float64"), columns=[f"lp_{c}" for c in cands])
        part.insert(0, "prompt_key", keys)
        part.insert(0, "vintage", np.int16(unit["vintage"]))
        parts.append(part)
    if not parts:
        raise FileNotFoundError(f"no unit with a done marker in {run_dir}")
    scores = pd.concat(parts, ignore_index=True)
    gone = pd.concat(drops, ignore_index=True)
    hit = rowmap.merge(gone, on=["vintage", "prompt_key"])["row_id"].unique()
    kept = rowmap[~rowmap["row_id"].isin(hit)]
    out = kept.merge(scores, on=["vintage", "prompt_key"], how="inner", validate="many_to_one")
    if not allow_missing and len(out) != len(kept):
        raise ValueError(f"{len(kept) - len(out)} rows found no score")
    out["label_mass"] = np.exp(out[[f"lp_{c}" for c in labels]]).sum(axis=1)
    out.attrs.update(dropped_prompts=len(gone), dropped_rows=len(hit))
    return out
