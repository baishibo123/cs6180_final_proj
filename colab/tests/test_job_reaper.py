"""The reaper (colab.md §7), as a real process against a local stand-in for the runtime-management address."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import job
from support import run_dirs


@pytest.fixture
def stand_in():
    """An HTTP server that answers POST /unassign with 200 and records every request."""
    hits: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            hits.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"127.0.0.1:{server.server_address[1]}", hits
    server.shutdown()


def _cfg(tmp_path, addr: str, stale_s: float) -> job.Config:
    (tmp_path / "vm").mkdir(exist_ok=True)
    return job.Config.from_env({"TARGET": "local", "MODE": "dry", "BUNDLE_ID": "b", "DRIVE_ROOT": str(tmp_path),
                                "STATE_DIR": str(tmp_path / "vm"), "WEIGHTS_DIR": str(tmp_path),
                                "TBE_RUNTIME_ADDR": addr, "REAPER_STALE_MIN": str(stale_s / 60),
                                "REAPER_EVERY_S": "0.1"})


def _wait(hits: list[str], seconds: float) -> None:
    deadline = time.time() + seconds
    while not hits and time.time() < deadline:
        time.sleep(0.05)


def test_the_reaper_waits_while_the_heartbeat_moves_then_releases(tmp_path, stand_in):
    addr, hits = stand_in
    cfg = _cfg(tmp_path, addr, stale_s=1.0)
    try:
        pid = job.start_reaper(cfg, "b/dry-x", job.Log())
        assert job.start_reaper(cfg, "b/dry-x", job.Log()) == pid  # one reaper per VM
        for _ in range(12):  # 2.4 s of a live job, longer than the 1 s staleness limit
            job.heartbeat(cfg.state_dir, "b/dry-x")
            time.sleep(0.2)
        assert hits == []
        _wait(hits, 5)
        assert hits == ["/unassign"]
        assert "released" in (cfg.state_dir / "reaper.log").read_text()
    finally:
        job.stop_reaper(cfg.state_dir)


def test_the_reaper_honours_keep_until_and_a_release_request(tmp_path, stand_in):
    addr, hits = stand_in
    cfg = _cfg(tmp_path, addr, stale_s=0.3)
    try:
        job.start_reaper(cfg, "b/main-x", job.Log())
        job.heartbeat(cfg.state_dir, "b/main-x", keep_until=time.time() + 2.0)  # KEEP_ON_FAIL_MIN
        time.sleep(1.2)
        assert hits == []
        _wait(hits, 5)
        assert hits == ["/unassign"]
        job.stop_reaper(cfg.state_dir)
        job.start_reaper(cfg, "b/dry-y", job.Log())  # writes a fresh heartbeat
        job.heartbeat(cfg.state_dir, "b/dry-y", release=True)  # the measurement session's test
        _wait(hits[1:], 3)
        assert hits == ["/unassign", "/unassign"]
    finally:
        job.stop_reaper(cfg.state_dir)


def test_no_reaper_without_an_address(tmp_path):
    cfg = _cfg(tmp_path, "", stale_s=1.0)
    assert job.start_reaper(cfg, "b/dry-x", job.Log()) is None


def test_a_measurement_session_ends_with_the_reaper_test(env, stand_in):
    addr, hits = stand_in
    settings = {**env, "MODE": "dry", "SWEEP_START": "64", "SWEEP_MAX": "128", "SWEEP_MIN_S": "0.1",
                "DTYPES_DRY": "fp32", "TBE_RUNTIME_ADDR": addr, "REAPER_EVERY_S": "0.1"}
    assert job.main(settings)["status"] == "complete"
    assert hits == ["/unassign"]
    [run] = run_dirs(env)
    assert json.loads((run / "outcome.json").read_text())["reaper_test"] == "passed"
