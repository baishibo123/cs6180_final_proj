"""Whole local runs (colab.md §5–§6): layout, resume, the checks that stop a run, verify and finish."""
from __future__ import annotations

import hashlib
import json
import sys
import time
import types
from pathlib import Path

import pytest

import job
from support import SPEC, FakeTransport, run_dirs


def _manifest(env: dict) -> dict:
    return json.loads((Path(env["DRIVE_ROOT"]) / "bundles" / env["BUNDLE_ID"] / "manifest.json").read_text())


def _shift(delta: float, real=job.score_batch):
    """score_batch with every candidate log-probability moved by `delta`."""
    def shifted(*args):
        cand, top_id, top_lp = real(*args)
        return cand + delta, top_id, top_lp
    return shifted


def test_a_complete_run_leaves_the_run_layout(env):
    out = job.main(env)
    assert out["status"] == "complete", out
    [run] = run_dirs(env)
    assert run.name.startswith("main-fp32-")
    assert {"run.json", "golden.parquet", "log.txt", "outcome.json", "scores", "done"} <= {p.name for p in run.iterdir()}
    units = _manifest(env)["units"]
    assert sorted(p.stem for p in (run / "done").iterdir()) == sorted(units)
    for uid, unit in units.items():
        marker = json.loads((run / "done" / f"{uid}.json").read_text())
        assert marker["sha256"] == job.sha256_file(run / "scores" / f"{uid}.parquet")
        assert (marker["rows"], marker["tokens"]) == (unit["rows"], unit["tokens"])
    outcome = json.loads((run / "outcome.json").read_text())
    assert outcome["status"] == "complete" and outcome["preflight"]["golden"]["max"] < 1e-3
    local = Path(env["STATE_DIR"]) / "runs" / env["BUNDLE_ID"] / run.name
    assert not list((local / "scores").iterdir()) and not list((local / "inputs").iterdir())  # R6, R7
    assert not (Path(env["STATE_DIR"]) / "weights" / "2013").exists()


def test_a_crash_resumes_in_the_same_folder(env, monkeypatch):
    real, calls = job.score_unit, []

    def flaky(run, m, model, uid, cand, drive):
        calls.append(uid)
        if uid == "v2013-001" and calls.count(uid) == 1:
            raise RuntimeError("simulated crash")
        return real(run, m, model, uid, cand, drive)

    monkeypatch.setattr(job, "score_unit", flaky)
    first = job.main(env)
    assert first["status"] == "failed" and "simulated crash" in first["reason"]
    assert job.main(env)["status"] == "complete"
    [run] = run_dirs(env)
    assert [calls.count(u) for u in ("v2013-000", "v2013-001", "v2024-000")] == [1, 2, 1]
    assert len(list((run / "done").iterdir())) == 3 and len(list((run / "scores").iterdir())) == 3
    assert "bit-identical" in (run / "log.txt").read_text()


def test_a_finished_local_output_is_committed_without_scoring_it_again(env, monkeypatch):
    real_submit, real_score, scored, lost = job.Committer.submit, job.score_unit, [], []

    def submit(self, uid, path, info):
        if uid == "v2013-001" and not lost:
            lost.append(uid)
            raise RuntimeError("lost before the commit")
        return real_submit(self, uid, path, info)

    def score(run, m, model, uid, cand, drive):
        scored.append(uid)
        return real_score(run, m, model, uid, cand, drive)

    monkeypatch.setattr(job.Committer, "submit", submit)
    monkeypatch.setattr(job, "score_unit", score)
    assert job.main(env)["status"] == "failed"
    assert job.main(env)["status"] == "complete"
    assert scored.count("v2013-001") == 1


def test_changed_numerics_stop_a_resume(env, monkeypatch):
    real = job.score_unit

    def crash(run, m, model, uid, cand, drive):
        if uid == "v2013-001":
            raise RuntimeError("simulated crash")
        return real(run, m, model, uid, cand, drive)

    monkeypatch.setattr(job, "score_unit", crash)
    assert job.main(env)["status"] == "failed"
    monkeypatch.setattr(job, "score_unit", real)
    monkeypatch.setattr(job, "score_batch", _shift(-1e-6))  # within the golden bound, but not the same bits
    out = job.main(env)
    assert out["status"] == "stopped" and "bit for bit" in out["reason"]


def test_a_wrong_golden_stops_before_any_unit(env, monkeypatch):
    monkeypatch.setattr(job, "score_batch", _shift(-0.01))
    out = job.main(env)
    assert out["status"] == "stopped" and out["reason"].startswith("golden")
    [run] = run_dirs(env)
    assert not (run / "done").exists()


def test_a_complete_run_is_not_repeated_without_rerun(env):
    assert job.main(env)["status"] == "complete"
    session = Path(env["STATE_DIR"]) / ".session_id"
    held = json.loads(session.read_text())
    session.write_text(json.dumps({**held, "boot_id": "another-vm"}))  # a new VM: a new session
    out = job.main(env)
    assert out["status"] == "stopped" and "complete run" in out["reason"]
    assert job.main({**env, "RERUN": "1"})["status"] == "complete"
    assert len(run_dirs(env)) == 3  # complete, refused, scored again


def test_the_watchdog_stops_a_stalled_job(env, monkeypatch):
    real = job.score_unit

    def slow(run, m, model, uid, cand, drive):
        if uid == "v2013-000":
            time.sleep(3)
        return real(run, m, model, uid, cand, drive)

    monkeypatch.setattr(job, "score_unit", slow)
    out = job.main({**env, "STALL_MIN": "0.02"})  # 1.2 s
    assert out["status"] == "stopped" and out["reason"].startswith("stall")
    [run] = run_dirs(env)
    assert json.loads((run / "outcome.json").read_text())["status"] == "stopped"


def test_log_txt_reaches_drive_while_the_job_makes_progress(env, monkeypatch):
    """The Mac backstop reads log.txt's age (§6), so a working job must keep refreshing it."""
    real = job.score_unit

    def slow(run, m, model, uid, cand, drive):
        time.sleep(0.6)
        return real(run, m, model, uid, cand, drive)

    monkeypatch.setattr(job, "score_unit", slow)
    assert job.main({**env, "LOG_EVERY_S": "0.2"})["status"] == "complete"
    trashed = list((Path(env["DRIVE_ROOT"]) / ".trash").rglob("log.txt"))
    assert len(trashed) >= 3  # every upload replaces the one before: open_run, during the units, finish


def test_verify_keeps_the_marked_file_and_trashes_a_second_copy(tmp_path):
    t = FakeTransport()
    d = job.ApiDrive(t, "datedgpt-scoring", tmp_path / "tmp")
    m = job.Manifest({"units": {"v2013-000": {"vintage": 2013, "rows": 2, "tokens": 9}},
                      "golden": {"vintage": 2013}, "spec": SPEC}, "b")
    good, stray = tmp_path / "good", tmp_path / "stray"
    good.write_bytes(b"scores")
    stray.write_bytes(b"stale")
    d.put(good, "runs/b/r/scores/v2013-000.parquet")
    t.upload(d._folder(("runs", "b", "r", "scores"), create=False), "v2013-000.parquet", stray)
    md5 = hashlib.md5(b"scores").hexdigest()
    d.put_bytes(json.dumps({"rows": 2, "tokens": 9, "md5": md5}).encode(), "runs/b/r/done/v2013-000.json")
    assert job.verify("runs/b/r", m, d, job.Log())["status"] == "complete"
    assert [f.md5 for f in d.find("runs/b/r/scores/v2013-000.parquet")] == [md5]
    d.put_bytes(json.dumps({"rows": 3, "tokens": 9, "md5": md5}).encode(), "runs/b/r/done/v2013-000.json")
    assert job.verify("runs/b/r", m, d, job.Log())["status"] == "incomplete"


@pytest.fixture
def fake_colab(monkeypatch) -> list[str]:
    """google.colab.runtime with an unassign() that only records the call."""
    calls: list[str] = []
    google, colab, runtime = (types.ModuleType(n) for n in ("google", "google.colab", "google.colab.runtime"))
    runtime.unassign = lambda: calls.append("unassign")
    colab.runtime, google.colab = runtime, colab
    for name, module in (("google", google), ("google.colab", colab), ("google.colab.runtime", runtime)):
        monkeypatch.setitem(sys.modules, name, module)
    return calls


COLAB_MAIN = {"BUNDLE_ID": "b", "DTYPE": "bf16", "DRY": "b/dry-x", "SESSION_START": "0", "SESSION_HOURS": "12",
              "CU_BALANCE": "100", "CU_RATE": "8.71"}


def test_finish_on_colab_releases_the_runtime_unless_kept(tmp_path, fake_colab):
    base = {**COLAB_MAIN, "STATE_DIR": str(tmp_path)}
    job.finish(job.Config.from_env(base), None, {"status": "failed"}, None, job.Log())
    assert fake_colab == ["unassign"]
    kept = job.Config.from_env({**base, "KEEP_ON_FAIL_MIN": "5"})
    job.finish(kept, None, {"status": "failed"}, None, job.Log())
    assert fake_colab == ["unassign"]
    assert json.loads((tmp_path / ".heartbeat").read_text())["keep_until"] > time.time() + 290
    job.finish(kept, None, {"status": "complete"}, None, job.Log())
    assert fake_colab == ["unassign", "unassign"]  # a complete run always releases it


def test_bad_settings_on_colab_release_the_runtime(tmp_path, fake_colab):
    with pytest.raises(ValueError):
        job.main({"BUNDLE_ID": "b", "STATE_DIR": str(tmp_path)})  # no DTYPE
    assert fake_colab == ["unassign"]
    with pytest.raises(ValueError, match="DRY"):
        job.main({**COLAB_MAIN, "DRY": "", "STATE_DIR": str(tmp_path)})  # MODE=main on Colab without dry.json
    assert fake_colab == ["unassign", "unassign"]
    with pytest.raises(ValueError):
        job.main({"TARGET": "local", "BUNDLE_ID": "b"})
    assert fake_colab == ["unassign", "unassign"]


def _poison(real=job.score_rows):
    """score_rows with the first prompt of every score unit made not finite (the golden unit is left alone)."""
    def poisoned(run, model, rows, batch_tokens, cand, top_k, label):
        s = real(run, model, rows, batch_tokens, cand, top_k, label)
        if label.startswith("v"):
            s.cand[0, 0] = float("nan")
        return s
    return poisoned


def _keys(path: Path) -> list[int]:
    import pyarrow.parquet as pq
    return pq.read_table(path).column("prompt_key").to_pylist()


def test_fp16_leaves_out_prompts_that_are_not_finite_and_records_them(env, monkeypatch):
    monkeypatch.setattr(job, "score_rows", _poison())
    out = job.main({**env, "DTYPE": "fp16", "DROP_MAX_FRACTION": "0.5"})
    assert out["status"] == "complete", out
    [run] = run_dirs(env)
    units = _manifest(env)["units"]
    assert out["dropped"] == len(units) and set(out["dropped_keys"]) == set(units)
    bundle = Path(env["DRIVE_ROOT"]) / "bundles" / env["BUNDLE_ID"] / "units"
    for uid, unit in units.items():
        marker = json.loads((run / "done" / f"{uid}.json").read_text())
        inputs = _keys(bundle / f"{uid}.parquet")
        assert marker["rows"] == unit["rows"] and marker["dropped"] == [inputs[0]] == out["dropped_keys"][uid]
        assert _keys(run / "scores" / f"{uid}.parquet") == inputs[1:]  # the rest, in input order


def test_too_many_dropped_prompts_stop_the_run_and_count_across_a_resume(env, monkeypatch):
    monkeypatch.setattr(job, "score_rows", _poison())
    units = _manifest(env)["units"]
    requests = sum(u["rows"] for u in units.values())
    first = job.main({**env, "DTYPE": "fp16", "DROP_MAX_FRACTION": "1e-9"})
    assert first["status"] == "stopped" and "DROP_MAX_FRACTION" in first["reason"], first
    [run] = run_dirs(env)
    assert len(list((run / "done").iterdir())) == 1  # the unit that crossed the line is still committed
    # One prompt per unit: the limit below lets n − 1 through, so only a count that includes the first unit's
    # drop, read back from its marker, stops the resumed run at its last unit.
    again = job.main({**env, "DTYPE": "fp16", "DROP_MAX_FRACTION": str((len(units) - 0.5) / requests)})
    assert again["status"] == "stopped" and f"{len(units)} prompts left out" in again["reason"], again


def test_outside_fp16_a_value_that_is_not_finite_stops_the_run(env, monkeypatch):
    monkeypatch.setattr(job, "score_rows", _poison())
    out = job.main(env)  # fp32
    assert out["status"] == "failed" and "not finite" in out["reason"] and "v2013-000" in out["reason"], out
