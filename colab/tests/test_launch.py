"""launch.py (colab.md §6, §7) against a fake Colab CLI and a folder standing in for Drive for desktop."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import launch

FAKE = Path(__file__).resolve().parent / "fake_colab.py"
FAST = launch.Timing(poll_s=0.05, outcome_grace_s=0.4, log_stale_s=1.0, no_folder_s=1.0, gone_grace_s=0.5,
                     new_first_s=0.05, new_cap_s=0.1, auth_tries=2, auth_prompt_s=3.0, auth_done_s=1.0,
                     dry_sync_tries=2, rehold_min=0.01, hold_settle_s=0.5)
MANIFEST = {"golden": {"vintage": 2013}, "spec": {"candidates": [], "top_k": 10, "vocab_size": 32000},
            "units": {"v2013-000": {"vintage": 2013, "rows": 1000, "tokens": 1_000_000},
                      "v2024-000": {"vintage": 2024, "rows": 1000, "tokens": 1_000_000}}}
DRY = {"setup_s": 60.0, "rate_cu_per_h": 8.71, "env": {"gpu": {"name": "NVIDIA RTX PRO 6000"}},
       "io": {"weights_s": 30.0, "load_s": {"bf16": 10.0}, "upload_s": 2.0},
       "dtypes": {"bf16": {"golden_s": 30.0, "sweep": {"chosen": 8192, "tokens_per_s": 100000.0,
                                                       "points": [{"batch_tokens": 8192, "tokens_per_s": 100000.0}]}}}}


@pytest.fixture
def fake(tmp_path, monkeypatch) -> SimpleNamespace:
    """A fake `colab` executable, its scenario file, and a Drive folder holding a bundle and a dry.json."""
    drive = tmp_path / "drive"
    data = json.dumps(MANIFEST, sort_keys=True).encode()
    bundle = hashlib.sha256(data).hexdigest()[:16]
    (drive / "bundles" / bundle).mkdir(parents=True)
    (drive / "bundles" / bundle / "manifest.json").write_bytes(data)
    (drive / "runs" / bundle / "dry-20261205T120000Z").mkdir(parents=True)
    (drive / "runs" / bundle / "dry-20261205T120000Z" / "dry.json").write_text(json.dumps(DRY))
    state = tmp_path / "colab.json"
    state.write_text(json.dumps({"calls": [], "listed": [], "balance": 100.0, "rate": 8.71, "job": "complete",
                                 "drive": str(drive)}))
    exe = tmp_path / "colab"
    exe.write_text(f"#!{sys.executable}\nimport runpy\nrunpy.run_path({str(FAKE)!r}, run_name='__main__')\n")
    exe.chmod(0o755)
    monkeypatch.setenv("FAKE_COLAB_STATE", str(state))
    asked: list[str] = []
    monkeypatch.setattr("builtins.input", lambda prompt="": asked.append(prompt) or "4/fake-code")  # the pasted code
    alerts: list[str | None] = []
    monkeypatch.setattr(launch, "HELD", tmp_path / "held.json")
    monkeypatch.setattr(launch, "DRIVE_CREDENTIALS", tmp_path / "no-drive-credential.json")  # the sign-in path
    monkeypatch.setenv("DATEDGPT_HELD", str(tmp_path / "held.json"))  # the same, for a chain's hold process
    monkeypatch.setenv("DATEDGPT_DRIVE_CREDENTIALS", str(tmp_path / "no-drive-credential.json"))
    monkeypatch.setattr(launch, "alert", lambda url, say: alerts.append(url))  # no real browser or notification

    def scenario(**changes) -> None:
        state.write_text(json.dumps({**json.loads(state.read_text()), **changes}))

    def calls(command: str | None = None) -> list[list[str]]:
        return [c for c in json.loads(state.read_text())["calls"] if command is None or c[0] == command]

    def codes_read() -> list[str]:  # the codes the runtime's cell received, each file deleted once read
        s = json.loads(state.read_text())
        assert not s.get("uploads"), "a code file was left on the runtime"
        return s.get("codes_read", [])

    return SimpleNamespace(exe=str(exe), drive=drive, bundle=bundle, scenario=scenario, calls=calls, said=[],
                           asked=asked, codes_read=codes_read, alerts=alerts)


def _run(fake, mode: str = "main", *extra: str) -> int:
    common = ["--bundle", fake.bundle, "--drive", str(fake.drive), "--colab", fake.exe, "--no-caffeinate",
              "--wait-gpu", "0.0001"]
    if mode == "main":
        common += ["--dtype", "bf16", "--dry", f"{fake.bundle}/dry-20261205T120000Z"]
    args = launch.parse_args([mode, *common, *extra])
    return launch.run_launch(args, cli=launch.Cli(fake.exe), timing=FAST, say=fake.said.append)


def test_parsers_read_the_cli_output_and_skip_the_rest():
    text = ("\n[colab] A new version of Colab CLI is available: 9.9.9\n[colab] Pruned 1 stale local session(s).\n"
            "[datedgpt-main-1] gpu-g4-s-abc | Hardware: G4 | Shape: Standard | Variant: GPU\n"
            "[?] cpu-s-def | Hardware: CPU | Shape: Standard | Variant: DEFAULT\n")
    assert [s["name"] for s in launch.parse_sessions(text)] == ["datedgpt-main-1", "?"]
    assert launch.parse_sessions("[colab] No active sessions found on server.\n") == []
    assert launch.parse_usage("Current balance: 1,234.50 compute units\nUsage rate: 8.71/hr\n") == (1234.5, 8.71)
    assert launch.parse_usage("[colab] Warning: failed") is None
    assert launch.parse_version("Version: 0.8.0\n") == "0.8.0"


def test_decide_follows_the_backstop_rules():
    t = FAST

    def d(**kw):
        base = dict(now=100.0, started=0.0, listed=True, outcome=None, outcome_seen=None, log_mtime=99.5,
                    exec_ended=None, keep=False, timing=t)
        return launch.decide(**{**base, **kw})[0]

    assert d() == "wait"  # log.txt moved half a second ago
    assert d(log_mtime=98.0) == "stop"  # unchanged for 2 s > 1 s
    assert d(listed=None, log_mtime=0.0) == "wait"  # no evidence, no action
    assert d(outcome={"status": "complete"}, outcome_seen=99.9) == "wait"
    assert d(outcome={"status": "complete"}, outcome_seen=99.0) == "stop"  # listed 1 s after its outcome
    assert d(outcome={"status": "complete"}, outcome_seen=99.9, listed=False) == "done"
    assert d(outcome={"status": "failed"}, outcome_seen=10.0, keep=True) == "kept"
    assert d(listed=False, unlisted_since=99.8) == "wait"  # outcome.json may still be syncing
    assert d(listed=False, unlisted_since=99.0) == "gone"
    assert d(log_mtime=None, started=99.8, exec_ended=98.0) == "stop"  # exec ended, no run folder


def test_refused_while_any_runtime_is_assigned(fake):
    fake.scenario(listed=["someone-else"])
    assert _run(fake) == 2
    assert fake.calls("new") == [] and "one session at a time" in fake.said[-1]


def test_refused_with_another_cli_version(fake):
    fake.scenario(version="0.9.1")
    assert _run(fake) == 2
    assert fake.calls("new") == [] and "0.8.0" in fake.said[-1]


def test_refused_when_dry_json_says_the_run_cannot_fit(fake):
    huge = {**MANIFEST, "units": {"v2013-000": {"vintage": 2013, "rows": 1, "tokens": 10**13}}}
    data = json.dumps(huge, sort_keys=True).encode()
    bundle = hashlib.sha256(data).hexdigest()[:16]
    (fake.drive / "bundles" / bundle).mkdir(parents=True)
    (fake.drive / "bundles" / bundle / "manifest.json").write_bytes(data)
    args = launch.parse_args(["main", "--bundle", bundle, "--drive", str(fake.drive), "--colab", fake.exe,
                              "--no-caffeinate", "--dtype", "bf16", "--dry", f"{fake.bundle}/dry-20261205T120000Z"])
    assert launch.run_launch(args, cli=launch.Cli(fake.exe), timing=FAST, say=fake.said.append) == 2
    assert fake.calls("new") == [] and "exceeds" in fake.said[-1]


def test_no_g4_within_the_wait_allocates_nothing(fake):
    fake.scenario(new_failures=99)
    assert _run(fake) == 1
    assert len(fake.calls("new")) >= 1 and fake.calls("exec") == [] and "no G4" in fake.said[-1]


def test_a_complete_run_passes_the_settings_and_needs_no_stop(fake):
    assert _run(fake, "main", "--hours", "24") == 0
    [job_call] = [c for c in fake.calls("exec") if "-f" in c]
    env = dict(job_call[i + 1].split("=", 1) for i, a in enumerate(job_call) if a == "--env")
    assert env["MODE"] == "main" and env["DTYPE"] == "bf16" and env["DRY"].endswith("dry-20261205T120000Z")
    assert env["SESSION_HOURS"] == "24" and env["CU_BALANCE"] == "100.00" and env["CU_RATE"] == "8.71"
    assert job_call[job_call.index("--timeout") + 1] == "0"
    assert fake.calls("auth") == []  # `colab auth` hangs in 0.8.0 and 0.8.1 (A36): never called
    assert len(fake.asked) == 1 and fake.codes_read() == ["4/fake-code"]
    assert fake.alerts == ["https://accounts.google.com/o/oauth2/auth?fake"]  # the URL alone, without the text after it
    assert fake.calls("stop") == []


def test_the_backstop_stops_a_runtime_left_after_its_outcome(fake):
    fake.scenario(job="complete_listed")
    assert _run(fake) == 0  # the run itself is complete
    assert len(fake.calls("stop")) == 1 and any("backstop" in s for s in fake.said)


def test_the_backstop_stops_a_hung_job(fake):
    fake.scenario(job="hang")
    assert _run(fake) == 1
    assert len(fake.calls("stop")) == 1 and any("log.txt unchanged" in s for s in fake.said)


def test_a_job_whose_log_moves_is_never_stopped(fake):
    fake.scenario(job="slow", beats=15)  # 3 s of a moving log.txt, three times the staleness limit
    assert _run(fake) == 0
    assert fake.calls("stop") == []


def test_a_kept_runtime_is_left_with_the_command_to_resume(fake):
    fake.scenario(job="failed_kept")
    assert _run(fake, "main", "--keep", "30") == 1
    assert fake.calls("stop") == [] and "KEEP_ON_FAIL_MIN" in fake.said[-1] and "--attach" in fake.said[-1]


def test_a_failed_drive_check_releases_the_runtime(fake):
    fake.scenario(auth_ok=False)
    assert _run(fake) == 1
    assert len(fake.asked) == 2 and len(fake.calls("restart-kernel")) == 2 and len(fake.calls("stop")) == 1
    assert not [c for c in fake.calls("exec") if "-f" in c]


def test_a_sign_in_that_never_finishes_releases_the_runtime(fake):
    fake.scenario(auth="hang")  # what `colab auth` does in 0.8.0: the code goes in, nothing comes back
    assert _run(fake) == 1
    assert len(fake.calls("restart-kernel")) == 2 and len(fake.calls("stop")) == 1
    assert any("did not confirm the sign-in" in s for s in fake.said)
    assert not [c for c in fake.calls("exec") if "-f" in c]


def _adopt_in_fake(self, name, endpoint):  # stands in for writing the CLI's session record (Cli.adopt)
    state = Path(launch.os.environ["FAKE_COLAB_STATE"])
    data = json.loads(state.read_text())
    data["listed"] = [name if n == "?" else n for n in data["listed"]]
    state.write_text(json.dumps(data))
    return True


def test_a_g4_granted_after_the_cli_gave_up_is_adopted_and_used(fake, monkeypatch):
    adopted = []
    monkeypatch.setattr(launch.Cli, "adopt", lambda self, name, endpoint: adopted.append(endpoint)
                        or _adopt_in_fake(self, name, endpoint))
    monkeypatch.setattr(launch.Cli, "release_endpoint", lambda self, endpoint: pytest.fail("released a G4"))
    fake.scenario(late_strays=1)
    assert _run(fake, "main", "--wait-gpu", "1") == 0
    assert adopted == ["gpu-g4-s-1a2b3c"] and len(fake.calls("new")) == 1  # no second request: the G4 is used
    assert json.loads(Path(launch.os.environ["FAKE_COLAB_STATE"]).read_text())["new_timeout"] == "900"
    assert any("adopted as" in s for s in fake.said) and fake.calls("exec")


def test_a_hold_adopts_a_g4_taken_in_the_web_ui(fake, monkeypatch):
    monkeypatch.setattr(launch.Cli, "adopt", _adopt_in_fake)
    fake.scenario(listed=["?"])  # a G4 the user connected in the web UI, on the same account
    assert _hold(fake, "--hold-min", "0.01") == 1  # the hold then expires: no later step in this test
    assert fake.calls("new") == [] and any("taken in the web UI" in str(x) for x in fake.said)
    assert json.loads(launch.HELD.read_text())["name"].startswith("datedgpt-")


def test_a_stray_that_can_be_neither_adopted_nor_released_stops_launch_with_the_web_ui_hint(fake, monkeypatch):
    monkeypatch.setattr(launch.Cli, "adopt", lambda self, name, endpoint: False)
    monkeypatch.setattr(launch.Cli, "release_endpoint", lambda self, endpoint: False)
    fake.scenario(late_strays=1)
    assert _run(fake) == 1
    assert "Manage sessions" in fake.said[-1] and fake.calls("exec") == []


def test_existing_credentials_need_no_code(fake):
    fake.scenario(auth="already")
    assert _run(fake) == 0
    assert fake.asked == [] and fake.codes_read() == [] and fake.alerts == []


def test_a_measurement_session_reports_the_reaper_test(fake):
    fake.scenario(job="dry_reaper")
    assert _run(fake, "dry") == 0
    assert any(s.startswith("reaper test (§7): passed") for s in fake.said) and fake.calls("stop") == []


def test_the_sign_in_url_is_cut_at_whitespace_and_colour_codes():
    text = "Go to:\n\n    https://accounts.google.com/o/oauth2/auth?a=1&b=2\x1b[0m\n\nOnce finished"
    assert launch.SIGN_IN_URL.search(text).group(0) == "https://accounts.google.com/o/oauth2/auth?a=1&b=2"


def _hold(fake, *extra: str) -> int:
    args = launch.parse_args(["hold", "--colab", fake.exe, "--no-caffeinate", "--wait-gpu", "0.0001", *extra])
    return launch.run_hold(args, cli=launch.Cli(fake.exe), timing=FAST, say=fake.said.append)


def test_a_hold_signs_in_and_releases_the_runtime_at_its_deadline(fake):
    assert _hold(fake, "--hold-min", "0.01") == 1  # 0.6 s and no later step
    held = json.loads(launch.HELD.read_text())
    assert held["name"].startswith("datedgpt-") and held["ready"] > 0
    assert fake.codes_read() == ["4/fake-code"] and fake.alerts == ["https://accounts.google.com/o/oauth2/auth?fake"]
    assert json.loads(Path(fake.exe).with_name("colab.json").read_text())["listed"] == []  # released by the cell
    assert any("holding" in line for line in fake.said) and "without a later step" in fake.said[-1]


def test_a_hold_is_refused_while_a_runtime_is_assigned(fake):
    fake.scenario(listed=["other"])
    assert _hold(fake) == 2 and fake.calls("new") == []


def test_renewing_a_hold_needs_the_runtime_listed_and_named_in_held_json(fake):
    assert _hold(fake, "--attach", "datedgpt-x") == 2 and "not assigned" in fake.said[-1]
    fake.scenario(listed=["datedgpt-x"])
    launch.HELD.write_text(json.dumps({"name": "datedgpt-y", "ready": 1.0}))
    assert _hold(fake, "--attach", "datedgpt-x") == 2 and "does not name" in fake.said[-1]
    assert fake.calls("upload") == []


def test_steps_attached_to_a_held_runtime_run_in_one_session(fake):
    """hold → dry --attach --keep-after → main --attach: one allocation, one sign-in, and the runtime goes only after
    the last step (§6)."""
    import threading

    holder = threading.Thread(target=lambda: fake.said.append(("hold", _hold(fake, "--hold-min", "5"))))
    holder.start()
    deadline = time.time() + 20
    while not launch.HELD.exists() or not any("holding" in str(x) for x in fake.said):
        assert time.time() < deadline, fake.said
        time.sleep(0.05)
    name = json.loads(launch.HELD.read_text())["name"]
    fake.scenario(auth="already")  # the hold's sign-in lives on in the kernel
    assert _run(fake, "dry", "--attach", name, "--keep-after", "1") == 0
    holder.join(timeout=20)
    assert ("hold", 0) in fake.said  # the dry step's go file ended the hold
    assert any("stays for the next step" in str(x) for x in fake.said)
    assert json.loads(Path(fake.exe).with_name("colab.json").read_text())["listed"] == [name]
    assert _run(fake, "main", "--attach", name) == 0  # its go file ends the dry step's wait
    assert json.loads(Path(fake.exe).with_name("colab.json").read_text())["listed"] == []
    assert len(fake.calls("new")) == 1 and fake.codes_read() == ["4/fake-code"] and fake.calls("stop") == []


def test_an_attached_step_needs_its_runtime_and_no_other(fake):
    launch.HELD.write_text(json.dumps({"name": "datedgpt-x", "ready": time.time()}))
    assert _run(fake, "dry", "--attach", "datedgpt-x") == 2 and "not assigned" in fake.said[-1]
    fake.scenario(listed=["datedgpt-x", "other"])
    assert _run(fake, "dry", "--attach", "datedgpt-x") == 2 and "one session at a time" in fake.said[-1]
    assert fake.calls("exec") == [] and fake.calls("new") == []


def test_an_outcome_left_by_an_earlier_attempt_is_not_this_steps():
    started = time.time()
    old = {"status": "failed", "ended": datetime.fromtimestamp(started - 600, timezone.utc).isoformat()}
    new = {"status": "complete", "ended": datetime.fromtimestamp(started + 5, timezone.utc).isoformat()}
    assert launch.fresh(old, started) is None and launch.fresh(new, started) == new
    assert launch.fresh({"status": "complete"}, started) == {"status": "complete"} and launch.fresh(None, started) is None


def test_a_drive_credential_file_signs_the_runtime_in_with_nobody_at_the_mac(fake, monkeypatch, tmp_path):
    credential = tmp_path / "drive_adc.json"
    credential.write_text('{"type": "authorized_user"}')
    monkeypatch.setattr(launch, "DRIVE_CREDENTIALS", credential)
    assert _run(fake, "main") == 0
    assert fake.asked == [] and fake.alerts == []  # no code, no browser page
    state = json.loads(Path(launch.os.environ["FAKE_COLAB_STATE"]).read_text())
    assert state["uploads"] == {launch.REMOTE_CREDENTIALS: '{"type": "authorized_user"}'}
    [job_call] = [c for c in fake.calls("exec") if "-f" in c]
    assert f"GOOGLE_APPLICATION_CREDENTIALS={launch.REMOTE_CREDENTIALS}" in job_call  # a path, never the secret


def test_a_chain_holds_measures_and_scores_in_one_session_unattended(fake, monkeypatch, tmp_path):
    """`launch.py chain`: one allocation, the credential file for the sign-in, the measurement, then the main run,
    which ends the session; nobody types anything."""
    credential = tmp_path / "drive_adc.json"
    credential.write_text('{"type": "authorized_user"}')
    monkeypatch.setattr(launch, "DRIVE_CREDENTIALS", credential)
    monkeypatch.setenv("DATEDGPT_DRIVE_CREDENTIALS", str(credential))
    fake.scenario(dry_json=DRY)
    args = launch.parse_args(["chain", "--bundles", fake.bundle, "--dtype", "bf16", "--drive", str(fake.drive),
                              "--colab", fake.exe, "--no-caffeinate", "--keep-after", "1", "--keep", "1"])
    assert launch.run_chain(args, cli=launch.Cli(fake.exe), timing=FAST, say=fake.said.append) == 0, fake.said
    assert len(fake.calls("new")) == 1 and fake.asked == [] and fake.alerts == []
    assert json.loads(Path(launch.os.environ["FAKE_COLAB_STATE"]).read_text())["listed"] == []  # released at the end
    [main_call] = [c for c in fake.calls("exec") if "-f" in c and "MODE=main" in c]
    assert any(a.startswith(f"DRY={fake.bundle}/dry-2") and "20261205T120000Z" not in a for a in main_call)
    assert "complete in one session" in fake.said[-1]
    assert fake.calls("stop") == []  # the last step released the runtime itself: nothing kept it (A41)


def test_every_step_sends_every_setting_since_the_steps_share_a_kernel():
    """A41: the kernel keeps what an earlier step set, so a step sends its defaults too, never leaves one out."""
    dry = launch.job_env(launch.parse_args(["dry", "--bundle", "b"]), 0.0, None, None)
    main = launch.job_env(launch.parse_args(["main", "--bundle", "b", "--dtype", "fp16", "--dry", "b/dry-x"]),
                          0.0, None, None)
    assert dry["KEEP_AFTER_MIN"] == main["KEEP_AFTER_MIN"] == "0" and dry["KEEP_ON_FAIL_MIN"] == "0"
    assert dry["DTYPES_DRY"] == "fp32,bf16,fp16" and main["DROP_MAX_FRACTION"] == "0.001"
    assert launch.job_env(launch.parse_args(["main", "--bundle", "b", "--dtype", "fp16", "--dry", "b/dry-x",
                                             "--drop-max-fraction", "0.01"]), 0.0, None, None)["DROP_MAX_FRACTION"] == "0.01"
