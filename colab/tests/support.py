"""Test helpers for colab/job.py: a tiny random Llama, synthetic prompts, a mini bundle, a fake Drive transport."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

import job
from pipeline.bundle import score_table  # the Mac's own writer, so the reference is not written by the job's code
from pipeline.scoring import prompt_key

# The prompt spec of the real bundles (manifest.json "spec").
SPEC = {
    "bos_id": 1,
    "candidates": [{"id": 1781, "label": True, "piece": "▁good", "string": "good"},
                   {"id": 4319, "label": True, "piece": "▁bad", "string": "bad"},
                   {"id": 21104, "label": True, "piece": "▁neutral", "string": "neutral"},
                   {"id": 7197, "label": False, "piece": "▁Good", "string": "Good"},
                   {"id": 9178, "label": False, "piece": "▁Bad", "string": "Bad"}],
    "chat_prefix": "<s>[INST] ", "chat_suffix": " [/INST]", "suffix_ids": [518, 29914, 25580, 29962],
    "template": "Classify this news headline as either good, or bad, or neutral for the stock price of {company}. "
                "Headline: {headline}",
    "template_id": "datedgpt-paper", "top_k": 10, "vocab_size": 32000,
}
CAND_IDS = [c["id"] for c in SPEC["candidates"]]


def tiny_llama(dst: Path, seed: int) -> None:
    """A 2-layer LlamaForCausalLM with DatedGPT's vocabulary, saved as config.json + model.safetensors."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    config = LlamaConfig(vocab_size=32000, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=4, head_dim=16, max_position_embeddings=256,
                         rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=False, use_cache=False,
                         bos_token_id=1, eos_token_id=2)
    LlamaForCausalLM(config).save_pretrained(dst)


def make_seqs(rng: np.random.Generator, lengths) -> list[np.ndarray]:
    """Prompts shaped like the real ones: BOS, body, the ` [/INST]` suffix; sorted by length, as units are."""
    return [np.array([1, *rng.integers(3, 32000, int(n) - 5), *SPEC["suffix_ids"]], np.int32)
            for n in sorted(int(x) for x in lengths)]


def unit_table(seqs: list[np.ndarray]) -> pa.Table:
    return pa.Table.from_arrays([pa.array([prompt_key(s) for s in seqs], pa.int64()),
                                 pa.array([s.tolist() for s in seqs], pa.list_(pa.int32())),
                                 pa.array([len(s) for s in seqs], pa.int32())], schema=job.UNIT_SCHEMA)


def naive_scores(model_dir: Path, seqs: list[np.ndarray], k: int = 10) -> tuple[np.ndarray, ...]:
    """One prompt per forward pass in fp32 on the CPU, as pipeline.bundle.make_golden computes the reference."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
    cand = torch.tensor(CAND_IDS)
    cl, ti, tl = [], [], []
    with torch.inference_mode():
        for s in seqs:
            hidden = model.model(input_ids=torch.tensor([s.tolist()])).last_hidden_state[0, -1]
            lp = torch.log_softmax(model.lm_head(hidden).float(), dim=-1)
            top = torch.topk(lp, k)
            cl.append(lp[cand].numpy())
            ti.append(top.indices.numpy().astype(np.int32))
            tl.append(top.values.numpy())
    return np.stack(cl), np.stack(ti), np.stack(tl)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_bundle(root: Path, weights: Path) -> tuple[Path, str]:
    """A bundle laid out like pack_bundle's: 3 units over vintages 2013 and 2024, a 16-prompt golden unit with its
    fp32 reference, and a manifest whose sha256 names the folder (colab.md §2)."""
    rng = np.random.default_rng(7)
    staging = root / "staging"
    (staging / "units").mkdir(parents=True)
    (staging / "golden").mkdir()
    units = {}
    for uid, vintage, lengths in (("v2013-000", 2013, rng.integers(10, 30, 12)),
                                  ("v2013-001", 2013, rng.integers(30, 60, 8)),
                                  ("v2024-000", 2024, rng.integers(10, 50, 10))):
        seqs = make_seqs(rng, lengths)
        path = staging / "units" / f"{uid}.parquet"
        pq.write_table(unit_table(seqs), path)
        units[uid] = {"vintage": vintage, "rows": len(seqs), "tokens": int(sum(map(len, seqs))),
                      "max_len": int(max(map(len, seqs))), "sha256": sha256(path)}
    golden_seqs = make_seqs(rng, rng.integers(8, 70, 16))
    pq.write_table(unit_table(golden_seqs), staging / "golden" / "inputs.parquet")
    keys = [prompt_key(s) for s in golden_seqs]
    pq.write_table(score_table(keys, *naive_scores(weights / "datedgpt-2013-instruct", golden_seqs)),
                   staging / "golden" / "reference.parquet")
    golden = {"vintage": 2013, "rows": len(golden_seqs), "spec_sha256": "test",
              "numerics": {"device": "cpu", "dtype": "float32", "prompts_per_forward": 1},
              "inputs_sha256": sha256(staging / "golden" / "inputs.parquet"),
              "reference_sha256": sha256(staging / "golden" / "reference.parquet")}
    (staging / "golden" / "golden.json").write_text(json.dumps(golden))
    vintages = {str(v): {"repository": f"datedgpt/datedgpt-{v}-instruct", "revision": "0" * 40,
                         "model_safetensors_sha256": sha256(weights / f"datedgpt-{v}-instruct" / "model.safetensors")}
                for v in (2013, 2024)}
    manifest = {"format": 1, "spec": SPEC, "tokenizer": {}, "vintages": vintages, "units": units, "golden": golden,
                "totals": {}, "builder": {}}
    data = json.dumps(manifest, indent=1, sort_keys=True).encode()
    (staging / "manifest.json").write_bytes(data)
    bundle_id = hashlib.sha256(data).hexdigest()[:16]
    final = root / bundle_id
    staging.rename(final)
    return final, bundle_id


def rowmap_for(bundle: Path) -> pd.DataFrame:
    """One row per request, in the RowMap's columns (pipeline/scoring.py build_requests)."""
    m = json.loads((bundle / "manifest.json").read_text())
    parts = []
    for uid, u in sorted(m["units"].items()):
        keys = pq.read_table(bundle / "units" / f"{uid}.parquet", columns=["prompt_key"])["prompt_key"].to_numpy()
        parts.append(pd.DataFrame({"vintage": np.full(len(keys), u["vintage"], np.int16), "prompt_key": keys}))
    rm = pd.concat(parts, ignore_index=True)
    rm.insert(0, "row_id", np.arange(len(rm), dtype=np.int64))
    rm.insert(1, "ticker", "T")
    rm.insert(2, "date", pd.Timestamp("2014-01-02"))
    rm.insert(3, "arm", "no_context")
    return rm


def run_dirs(env: dict) -> list[Path]:
    root = Path(env["DRIVE_ROOT"]) / "runs" / env["BUNDLE_ID"]
    return sorted(root.iterdir()) if root.exists() else []


class FakeTransport:
    """In-memory Drive with the calls ApiDrive makes. Names need not be unique, as on Drive (A33); bad_uploads
    makes the next uploads store other bytes than were sent."""

    def __init__(self, root_name: str = "datedgpt-scoring") -> None:
        self.files: dict[str, dict] = {}
        self.bad_uploads = 0
        self.create_folder("root", root_name)

    def _new(self, **f) -> dict:
        n = len(self.files) + 1
        f.update(id=f"id{n}", createdTime=f"2026-12-05T00:{n // 60:02d}:{n % 60:02d}Z",
                 modifiedTime="2026-12-05T00:00:00Z", trashed=False)
        self.files[f["id"]] = f
        return f

    @staticmethod
    def _public(f: dict) -> dict:
        return {k: v for k, v in f.items() if k not in ("data", "parents", "trashed")}

    def children(self, parent: str, name: str | None = None) -> list[dict]:
        return [self._public(f) for f in self.files.values()
                if parent in f["parents"] and not f["trashed"] and (name is None or f["name"] == name)]

    def create_folder(self, parent: str, name: str) -> str:
        return self._new(name=name, mimeType=job.FOLDER_MIME, parents=[parent])["id"]

    def upload(self, parent: str, name: str, src: Path) -> dict:
        stored = src.read_bytes()
        if self.bad_uploads:
            self.bad_uploads -= 1
            stored += b"!"
        f = self._new(name=name, mimeType="application/octet-stream", parents=[parent], data=stored,
                      size=str(len(stored)), md5Checksum=hashlib.md5(stored).hexdigest())
        return self._public(f)

    def download(self, file_id: str, dst: Path) -> None:
        dst.write_bytes(self.files[file_id]["data"])

    def set_trashed(self, file_id: str) -> None:
        self.files[file_id]["trashed"] = True
