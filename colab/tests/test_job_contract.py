"""The seam with the Mac (colab.md §1–§2): the job reads what pack_bundle writes, and collect_scores reads what
the job writes."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

import job
from pipeline import scoring as mac
from support import rowmap_for, run_dirs

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "data" / "bundles" / "53423332cdb8e09d"
MODEL_2013 = ROOT / "models" / "datedgpt-2013-instruct"


def test_schemas_equal_the_mac_side():
    assert job.SCORE_SCHEMA.equals(mac.SCORE_SCHEMA)
    assert job.UNIT_SCHEMA.equals(mac.UNIT_SCHEMA)


@pytest.mark.skipif(not FINAL.is_dir(), reason="the final bundle is not on this machine")
def test_stage_reads_the_final_bundle(tmp_path):
    (tmp_path / "drive" / "bundles").mkdir(parents=True)
    (tmp_path / "drive" / "bundles" / FINAL.name).symlink_to(FINAL)
    cfg = job.Config.from_env({"TARGET": "local", "BUNDLE_ID": FINAL.name, "DTYPE": "fp32",
                               "DRIVE_ROOT": str(tmp_path / "drive"), "STATE_DIR": str(tmp_path / "vm"),
                               "WEIGHTS_DIR": str(tmp_path)})
    m = job.stage(cfg, job.make_drive(cfg), job.Log())
    assert len(m.units()) == 21 and m.golden_vintage == 2013
    assert m.vintages() == [2013, *range(2014, 2023), 2024]
    assert m.cand_ids == [1781, 4319, 21104, 7197, 9178] and m.top_k == 10 and m.vocab == 32000


@pytest.mark.skipif(os.environ.get("REAL_MODEL") != "1" or not (FINAL.is_dir() and MODEL_2013.is_dir()),
                    reason="opt in with REAL_MODEL=1; needs the final bundle and the vintage-2013 weights")
def test_real_model_batched_matches_the_mac_reference():
    """32 golden prompts across the length range, scored in one padded batch, against reference.parquet (Mac fp32,
    one prompt per forward). The full golden comparison is stage 0's (§4)."""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    rows = job.read_unit(FINAL / "golden" / "inputs.parquet")
    ref = job.read_scores(FINAL / "golden" / "reference.parquet")
    pick = np.linspace(0, len(rows) - 1, 32).round().astype(int)
    model = job.load_model(MODEL_2013, "fp32", device)
    cand, top_id, _ = job.score_batch(model, [rows.seq(i) for i in pick],
                                      torch.tensor([1781, 4319, 21104, 7197, 9178], device=device), 10, device)
    assert np.abs(cand - ref.cand[pick]).max() < 1e-3
    assert (top_id[:, 0] == ref.top_id[pick, 0]).mean() > 0.9


def test_collect_scores_accepts_a_local_run(env):
    out = job.main(env)
    assert out["status"] == "complete", out
    [run] = run_dirs(env)
    bundle = Path(env["DRIVE_ROOT"]) / "bundles" / env["BUNDLE_ID"]
    rowmap = rowmap_for(bundle)
    table = mac.collect_scores(run, bundle, rowmap)
    lp = table[[c for c in table.columns if c.startswith("lp_")]].to_numpy()
    assert len(table) == len(rowmap) and np.isfinite(lp).all() and (lp <= 0).all()
