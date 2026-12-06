"""The measurement session and the gate (colab.md §4): MODE=dry end to end on the CPU, dry.json feeding MODE=main."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

import job
from support import run_dirs

# A fast sweep for the tiny model: 64, 128, 256, 512 tokens per batch, 0.2 s per point.
FAST = {"MODE": "dry", "SWEEP_START": "64", "SWEEP_MAX": "512", "SWEEP_MIN_S": "0.2"}


def _dry(env: dict) -> tuple[Path, dict]:
    """Run a measurement session; -> its folder and dry.json."""
    out = job.main({**env, **FAST})
    assert out["status"] == "complete", out
    [run] = [p for p in run_dirs(env) if p.name.startswith("dry-")]
    return run, json.loads((run / "dry.json").read_text())


def _limits(hours_left: float, balance: float = 100.0) -> dict:
    return {"SESSION_START": str(time.time()), "SESSION_HOURS": str(hours_left), "CU_BALANCE": str(balance),
            "CU_RATE": "8.71"}


def test_a_measurement_session_writes_dry_json_and_summary(env):
    run, dry = _dry(env)
    assert list(dry["dtypes"]) == ["fp32", "bf16", "fp16"]
    for dtype, entry in dry["dtypes"].items():
        assert "error" not in entry, (dtype, entry)
        assert entry["golden_pass"] and len(entry["golden"]["per_prompt"]) == dry["golden_rows"] == 16
        assert entry["sweep"]["chosen"] in [p["batch_tokens"] for p in entry["sweep"]["points"]]
        assert isinstance(entry["repeat_bit_identical"], bool) and (run / f"golden-{dtype}.parquet").exists()
    assert dry["dtypes"]["fp32"]["layout_pass"] and dry["dtypes"]["bf16"]["layout_pass"] is None
    assert set(dry["projection"]) == {"fp32", "bf16", "fp16"} and dry["io"]["upload_s"] >= 0
    assert [d["step"] for d in dry["disk"]][:2] == ["start", "weights fetched"]
    summary = (run / "summary.md").read_text()
    for heading in ("## Golden unit", "## Batch layout", "## Repeatability", "## Batch-size sweep", "## IO",
                    "## Free disk", "## Projection"):
        assert heading in summary
    assert job.summarize(dry) == summary  # the Mac can rebuild it from dry.json
    outcome = json.loads((run / "outcome.json").read_text())
    assert outcome["status"] == "complete" and outcome["reaper_test"].startswith("not run")


def test_main_takes_its_batch_size_from_dry_json_and_passes_the_gate(env):
    run, dry = _dry(env)
    settings = {k: v for k, v in env.items() if k != "BATCH_TOKENS"}
    out = job.main({**settings, "DRY": f"{env['BUNDLE_ID']}/{run.name}", **_limits(12)})
    assert out["status"] == "complete", out
    [main] = [p for p in run_dirs(env) if p.name.startswith("main-")]
    assert json.loads((main / "run.json").read_text())["batch_tokens"] == dry["dtypes"]["fp32"]["sweep"]["chosen"]
    assert "gate:" in (main / "log.txt").read_text()


def test_the_gate_stops_a_run_that_does_not_fit(env):
    run, _ = _dry(env)
    late = {**_limits(0.5), "SESSION_START": str(time.time() - 3600)}  # the session ended half an hour ago
    out = job.main({**env, "DRY": f"{env['BUNDLE_ID']}/{run.name}", **late})
    assert out["status"] == "stopped" and out["reason"].startswith("gate")
    [main] = [p for p in run_dirs(env) if p.name.startswith("main-")]
    assert not (main / "done").exists()


def test_no_same_session_resume_where_the_golden_did_not_repeat(env, monkeypatch):
    run, dry = _dry(env)
    dry["dtypes"]["fp32"]["repeat_bit_identical"] = False
    (run / "dry.json").write_text(json.dumps(dry))
    real = job.score_unit

    def crash(r, m, model, uid, cand, drive):
        if uid == "v2013-001":
            raise RuntimeError("simulated crash")
        return real(r, m, model, uid, cand, drive)

    settings = {**env, "DRY": f"{env['BUNDLE_ID']}/{run.name}", **_limits(12)}
    monkeypatch.setattr(job, "score_unit", crash)
    assert job.main(settings)["status"] == "failed"
    monkeypatch.setattr(job, "score_unit", real)
    out = job.main(settings)
    assert out["status"] == "stopped" and "resume is off" in out["reason"]


def test_choose_batch_takes_the_smallest_size_near_the_best():
    points = [{"batch_tokens": 8192, "tokens_per_s": 100.0, "mem_frac": 0.1},
              {"batch_tokens": 16384, "tokens_per_s": 150.0, "mem_frac": 0.2},
              {"batch_tokens": 32768, "tokens_per_s": 154.0, "mem_frac": 0.4},
              {"batch_tokens": 65536, "tokens_per_s": 160.0, "mem_frac": 0.85}]  # over 80 % of memory
    assert job.choose_batch(points)["batch_tokens"] == 16384  # within 5 % of 154
    assert job.choose_batch([{"batch_tokens": 8192, "oom": True}]) is None


def test_check_fits_applies_the_margin_to_time_and_compute_units():
    lim = job.Limits(session_start=time.time(), session_hours=10.0, cu_balance=100.0, cu_rate=10.0)
    job.check_fits(lim, 8.0, "gate")  # 9.6 h ≤ 10 h; 96 CU ≤ 100 CU
    with pytest.raises(job.StopRun, match="h left"):
        job.check_fits(lim, 8.5, "gate")  # 10.2 h
    with pytest.raises(job.StopRun, match="CU left"):
        job.check_fits(job.Limits(time.time(), 24.0, 100.0, 10.0), 8.5, "gate")  # 102 CU
    job.check_fits(None, 1e9, "gate")  # no limits: the Mac


def test_bit_reversed_spreads_every_prefix():
    order = job.bit_reversed(8)
    assert sorted(order) == list(range(8)) and order[:4] == [0, 4, 2, 6]
    assert job.bit_reversed(1) == [0]


def test_keep_after_waits_for_the_next_step_and_hands_the_runtime_over(env):
    """KEEP_AFTER_MIN (§6): a complete step writes its outcome, then waits in the cell for the go file."""
    import threading

    go = Path(env["STATE_DIR"]) / job.GO_FILE
    threading.Timer(1.0, go.write_text, args=("go",)).start()  # the next step arrives after 1 s
    t0 = time.time()
    run, _ = _dry({**env, "KEEP_AFTER_MIN": "1"})
    assert 1.0 <= time.time() - t0 < 60 and not go.exists()
    outcome = json.loads((run / "outcome.json").read_text())
    assert outcome["status"] == "complete" and outcome["kept_for_next_min"] == 1 and "reaper_test" not in outcome
    heartbeat = json.loads((Path(env["STATE_DIR"]) / ".heartbeat").read_text())
    assert heartbeat["keep_until"] > t0 and not heartbeat["release"]  # the reaper holds off meanwhile
