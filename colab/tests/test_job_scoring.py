"""The engine (colab.md §3): frozen batches, the batched math against one prompt at a time, the output checks."""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

import job
from support import CAND_IDS, make_seqs, naive_scores


def test_cut_batches_keeps_order_and_the_token_budget():
    n = np.array([3, 4, 4, 5, 9, 9, 20])
    batches = job.cut_batches(n, 12)
    assert batches[0][0] == 0 and batches[-1][1] == len(n)
    assert all(end == start for (_, end), (start, _) in zip(batches, batches[1:]))
    assert all(e - s == 1 or (e - s) * n[s:e].max() <= 12 for s, e in batches)
    assert job.cut_batches(n, 1) == [(i, i + 1) for i in range(len(n))]
    assert job.cut_batches(np.array([50]), 12) == [(0, 1)]


def test_batched_scores_equal_one_prompt_at_a_time(tiny_weights):
    model_dir = tiny_weights / "datedgpt-2013-instruct"
    model = job.load_model(model_dir, "fp32", "cpu")
    seqs = make_seqs(np.random.default_rng(3), [7, 12, 30, 31, 45])  # padded to 45 in one batch
    cand, top_id, top_lp = job.score_batch(model, seqs, torch.tensor(CAND_IDS), 10, "cpu")
    ref_cand, ref_id, ref_lp = naive_scores(model_dir, seqs)
    assert np.abs(cand - ref_cand).max() < 1e-5 and np.abs(top_lp - ref_lp).max() < 1e-5
    assert (top_id == ref_id).all()


def test_check_scores_rejects_what_must_not_reach_drive():
    good = job.Scores(np.arange(2), np.full((2, 5), -3.0, np.float32),
                      np.tile(np.arange(10, dtype=np.int32), (2, 1)),
                      np.tile(-np.arange(1, 11, dtype=np.float32), (2, 1)))
    job.check_scores(good, 32000)
    breaks = [lambda s: s.cand.__setitem__((0, 0), np.nan),
              lambda s: s.cand.__setitem__((1, 2), 0.5),
              lambda s: s.top_lp.__setitem__(0, np.arange(10, dtype=np.float32) - 20),
              lambda s: s.top_id.__setitem__((1, 0), 32000)]
    for change in breaks:
        bad = copy.deepcopy(good)
        change(bad)
        with pytest.raises(job.ScoreError):
            job.check_scores(bad, 32000)


def test_a_non_finite_score_names_its_prompts():
    s = job.Scores(np.array([11, 22, 33]), np.full((3, 5), -3.0, np.float32),
                   np.tile(np.arange(10, dtype=np.int32), (3, 1)),
                   np.tile(-np.arange(1, 11, dtype=np.float32), (3, 1)))
    s.cand[1, 0] = np.inf
    s.top_lp[2, 3] = np.nan
    with pytest.raises(job.ScoreError, match=r"not finite in 2 of 3 rows; prompt_key 22, 33$"):
        job.check_scores(s, 32000)


def test_drop_non_finite_keeps_the_finite_rows_in_order():
    s = job.Scores(np.array([5, 6, 7, 8]), np.full((4, 5), -3.0, np.float32),
                   np.tile(np.arange(10, dtype=np.int32), (4, 1)),
                   np.tile(-np.arange(1, 11, dtype=np.float32), (4, 1)))
    s.cand[1, 4] = -np.inf
    s.top_lp[3, 0] = np.nan
    kept, dropped = job.drop_non_finite(s)
    assert dropped == [6, 8] and kept.keys.tolist() == [5, 7] and kept.cand.shape == (2, 5)
    job.check_scores(kept, 32000)
    same, none = job.drop_non_finite(kept)
    assert same is kept and none == []
