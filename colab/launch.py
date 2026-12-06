"""Start one Colab run from the Mac and watch it to the end (docs/colab.md §6, §7).

  .venv/bin/python colab/launch.py dry  --bundle <id> [--dtypes fp32,bf16,fp16] [--hours 12]
  .venv/bin/python colab/launch.py main --bundle <id> --dtype bf16 --dry <bundle_id>/dry-<session> [--hours 12]
  either: [--keep MIN] [--wait-gpu HOURS] [--drive PATH] [--colab EXE] [--no-caffeinate]

Before anything is allocated (0 CU): the pinned CLI (0.8.0, R8); no runtime assigned anywhere on the account (one
session at a time, §1); the bundle on Drive with a manifest that hashes to its id; for MODE=main, dry.json and the
projection the gate will make (§4). Then `colab new --gpu g4`, retried with backoff for up to --wait-gpu hours and
never with another GPU type (§7); Drive access for the runtime, the one minute that needs a person: the sign-in page
opens in the default browser with a macOS notification, and the code is pasted back here (A30). `colab auth` itself
is not used, since in 0.8.0 and 0.8.1 the pasted code never reaches the runtime (A36). Then a check that lists the
Drive folder from the runtime; `colab usage` for the balance and the G4 rate; `colab exec -f job.py --timeout 0`
with the settings as --env, never a secret, since the CLI records them (A27). Its exit status means nothing (A27):
the run is judged from Drive. Every minute: outcome.json and log.txt in the run folder, read through Drive for
desktop, and `colab sessions`. The backstop (§6): an outcome with the runtime still listed 2 min later, or no outcome
and log.txt unchanged for 20 min, ends in `colab stop`. On macOS `caffeinate` keeps the Mac awake while this runs;
the reaper (§7) covers a Mac that sleeps anyway.

The Drive folder, My Drive/datedgpt-scoring as Drive for desktop shows it, comes from --drive, DATEDGPT_DRIVE_ROOT or
colab/.local.json ({"drive_root": "..."}), which git ignores: the path holds the account name (R9).
"""
from __future__ import annotations

import argparse
import codecs
import dataclasses
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
JOB = HERE / "job.py"
LOCAL_CONFIG = HERE / ".local.json"
HELD = Path(os.environ.get("DATEDGPT_HELD", HERE / ".held.json"))  # the runtime `launch.py hold` keeps for later
# steps: its name and when it became ready
# A Drive credential the user made once on the Mac (§6), outside the repository (R9). When it exists, a runtime is
# signed in from it, with nobody at the Mac; otherwise the sign-in asks for a pasted code (A30).
DRIVE_CREDENTIALS = Path(os.environ.get("DATEDGPT_DRIVE_CREDENTIALS",
                                        Path.home() / ".config" / "datedgpt" / "drive_adc.json"))
REMOTE_CREDENTIALS = "/content/.datedgpt_adc.json"
USE_CREDENTIALS = f'''
import os
os.chmod("{REMOTE_CREDENTIALS}", 0o600)
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "{REMOTE_CREDENTIALS}"
print("AUTH_OK", flush=True)
'''
CLI_VERSION = "0.8.0"  # pinned (R8); the output formats parsed below are read from its source
ALLOCATION_TIMEOUT_S = 900  # COLAB_CLI_REQUEST_TIMEOUT for `colab new` (A37)

sys.path.insert(0, str(HERE))
import job  # noqa: E402  the projection and dry.json helpers, so the Mac checks exactly what the job's gate checks

# Drive access on the runtime without `colab auth`, which never completes in 0.8.0 or 0.8.1: the CLI never sends the
# pasted code to the kernel (A36). This cell runs colabtools' own authenticate_user() with USE_AUTH_EPHEM=0, whose
# gcloud login reads the code through input() (A30). For this cell only, input() shows gcloud's prompt with the
# sign-in link and waits for the code, which launch uploads through the Contents API; the file is deleted once read.
AUTH_CODE_PATH = "/content/.datedgpt_auth_code"
AUTH_SNIPPET = f'''
import builtins, os, time
from google.colab import auth

def _code_from_file(prompt=""):
    print(prompt, flush=True)
    print("AUTH_WAITING", flush=True)
    deadline = time.time() + 600
    while time.time() < deadline:
        if os.path.exists("{AUTH_CODE_PATH}"):
            with open("{AUTH_CODE_PATH}") as f:
                code = f.read().strip()
            if code:  # not caught halfway through the upload
                os.remove("{AUTH_CODE_PATH}")
                return code
        time.sleep(1)
    raise TimeoutError("no verification code within 10 min")

os.environ["USE_AUTH_EPHEM"] = "0"
builtins.input = _code_from_file  # ipykernel restores input() after the cell
auth.authenticate_user(clear_output=False)
print("AUTH_OK", flush=True)
'''

# `launch.py hold`: the kernel stays busy in this cell, so the backend keeps the runtime (A22), until a later step
# uploads the go file. Without one, the cell releases the runtime at its deadline, so a forgotten hold costs at most
# that long. An interrupt, such as a kernel restart, ends the cell without a release.
HOLD_GO_PATH = f"/content/{job.GO_FILE}"  # also ends a finished job's KEEP_AFTER_MIN wait (job.wait_for_next)


def hold_snippet(minutes: float) -> str:
    return f'''
import os, time
if os.path.exists("{HOLD_GO_PATH}"):  # left over: the kernel runs cells in turn, so no step is waiting on it
    os.remove("{HOLD_GO_PATH}")
deadline = time.time() + {60 * minutes:.0f}
print("HOLD_WAITING", flush=True)
while time.time() < deadline and not os.path.exists("{HOLD_GO_PATH}"):
    time.sleep(5)
if os.path.exists("{HOLD_GO_PATH}"):
    os.remove("{HOLD_GO_PATH}")
    print("HOLD_DONE", flush=True)
else:
    print("HOLD_EXPIRED: releasing the runtime", flush=True)
    from google.colab import runtime
    runtime.unassign()
'''


# Then: can the runtime list My Drive/datedgpt-scoring through the Drive API, as the job will?
DRIVE_CHECK = f'''
import google.auth, google_auth_httplib2
from googleapiclient.discovery import build
from googleapiclient.http import build_http
creds, _ = google.auth.default(scopes=["{job.DRIVE_SCOPE}"])
svc = build("drive", "v3", http=google_auth_httplib2.AuthorizedHttp(creds, http=build_http()), cache_discovery=False)
q = "'root' in parents and trashed = false and name = 'datedgpt-scoring' and mimeType = '{job.FOLDER_MIME}'"
print("DRIVE_CHECK", "ok" if svc.files().list(q=q, fields="files(id)").execute()["files"] else "no-folder")
'''


@dataclass(frozen=True)
class Timing:
    poll_s: float = 60.0  # how often Drive and `colab sessions` are read
    outcome_grace_s: float = 120.0  # §6: an outcome, and the runtime still listed this long after it → colab stop
    log_stale_s: float = 1200.0  # §6: no outcome and log.txt unchanged this long → the job is dead → colab stop
    no_folder_s: float = 300.0  # colab exec has ended and no run folder appeared in this long → nothing runs
    gone_grace_s: float = 300.0  # the runtime is gone: wait this long for outcome.json to sync before "gone"
    new_first_s: float = 300.0  # §7: the first wait between `colab new` attempts; it doubles
    new_cap_s: float = 1800.0
    auth_tries: int = 2
    auth_prompt_s: float = 180.0  # the sign-in prompt must appear within this long, else the attempt fails
    auth_done_s: float = 180.0  # after the code is uploaded, AUTH_OK must follow within this long
    dry_sync_tries: int = 10  # an attached main step waits this many polls for the dry step's dry.json to sync
    rehold_min: float = 120.0  # an attached step that fails before its job runs holds the runtime this long
    hold_settle_s: float = 15.0  # chain: from .held.json to the hold cell waiting


class Refused(Exception):
    """Stopped before anything was allocated: 0 CU spent."""


# ------------------------------------------------------------------------------------------------- the CLI

@dataclass
class Result:
    code: int
    out: str
    err: str


def _pump(src, sink, keep: list[bytes]) -> None:
    """Copy a pipe as it arrives, so a prompt without a newline is shown at once; keep everything for parsing."""
    decode = codecs.getincrementaldecoder("utf-8")(errors="replace")
    while chunk := os.read(src.fileno(), 4096):
        keep.append(chunk)
        if sink is not None:
            sink.write(decode.decode(chunk))
            sink.flush()


class Cli:
    """The pinned Colab CLI; nothing else in launch shells out but caffeinate. Output is captured and, with echo,
    shown as it comes; stdin stays the terminal's, so the CLI's own sign-in prompt can be answered."""

    def __init__(self, exe: str = "colab") -> None:
        self.exe = exe

    def start(self, *args: str, echo: bool = True, stdin=None,
              env: dict[str, str] | None = None) -> tuple[subprocess.Popen, list[bytes], list[bytes], list[threading.Thread]]:
        proc = subprocess.Popen([self.exe, *args], stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env={**os.environ, **env} if env else None)
        out: list[bytes] = []
        err: list[bytes] = []
        pumps = [threading.Thread(target=_pump, args=(pipe, sink if echo else None, keep), daemon=True)
                 for pipe, sink, keep in ((proc.stdout, sys.stdout, out), (proc.stderr, sys.stderr, err))]
        for pump in pumps:
            pump.start()
        return proc, out, err, pumps

    def run(self, *args: str, echo: bool = False, input: str | None = None, timeout: float | None = None,
            env: dict[str, str] | None = None) -> Result:
        proc, out, err, pumps = self.start(*args, echo=echo, stdin=subprocess.PIPE if input is not None else None,
                                           env=env)
        if input is not None:
            proc.stdin.write(input.encode())
            proc.stdin.close()
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            code = proc.wait()
        for pump in pumps:
            pump.join(timeout=10)
        return Result(code, b"".join(out).decode(errors="replace"), b"".join(err).decode(errors="replace"))

    def version(self) -> str | None:
        try:
            return parse_version(self.run("version", timeout=60).out)
        except FileNotFoundError:
            return None

    def sessions(self, echo: bool = False) -> list[dict] | None:
        """Every runtime assigned to the account, CLI-made or not; None when the CLI fails. The first call of a
        launch echoes, so the CLI's one-time sign-in prompt can be seen and answered."""
        r = self.run("sessions", echo=echo, timeout=600 if echo else 120)
        return parse_sessions(r.out + "\n" + r.err) if r.code == 0 else None

    def usage(self) -> tuple[float, float] | None:
        r = self.run("usage", timeout=120)
        return parse_usage(r.out) if r.code == 0 else None

    def new(self, name: str) -> Result:
        """The allocation request may take minutes when Colab is busy; the CLI's own read timeout of 120 s then
        gives up while Colab goes on to assign the runtime (A37), so it gets 15 min."""
        return self.run("new", "-s", name, "--gpu", "g4", echo=True, timeout=3600,
                        env={"COLAB_CLI_REQUEST_TIMEOUT": str(ALLOCATION_TIMEOUT_S)})

    def release_endpoint(self, endpoint: str) -> bool:
        """Release a runtime the CLI has no record of, which `colab stop -s NAME` cannot name (A37): the call
        `colab stop` itself makes, `client.unassign(endpoint)`, run with the CLI's own interpreter and sign-in."""
        return self._cli_python("from colab_cli.common import State\n"
                                f"State().client.unassign({endpoint!r})\n"
                                "print('DONE')\n")

    def _cli_python(self, code: str) -> bool:
        """Run `code` with the CLI's own interpreter and sign-in; True when it printed DONE."""
        exe = shutil.which(self.exe)
        try:
            interpreter = Path(exe).read_text(errors="replace").splitlines()[0].removeprefix("#!").strip()
        except (TypeError, OSError, IndexError):
            return False
        try:
            r = subprocess.run([interpreter, "-c", code], capture_output=True, text=True, timeout=300)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return r.returncode == 0 and "DONE" in r.stdout

    def adopt(self, name: str, endpoint: str) -> bool:
        """Give a runtime the CLI has no record of, one taken in the web UI or granted after `colab new` gave up
        (A37), the local record `colab new` would have written, so that `colab exec -s NAME` reaches it."""
        return self._cli_python(
            "from colab_cli.common import State\n"
            "from colab_cli.state import SessionState\n"
            "st = State()\n"
            f"a = next(a for a in st.client.list_assignments() if a.endpoint == {endpoint!r})\n"
            "info = a.runtime_proxy_info\n"
            "shape = 'HIGH_RAM' if getattr(a.machine_shape, 'name', '') == 'HIGH_RAM' else 'STANDARD'\n"
            f"st.store.add(SessionState(name={name!r}, token=info.token, url=info.url, endpoint=a.endpoint,\n"
            "    token_expires_at=info.expires_at(), variant=a.variant.name, accelerator=a.accelerator.value,\n"
            "    machine_shape=shape))\n"
            "print('DONE')\n")

    def exec_code(self, name: str, code: str) -> Result:
        return self.run("exec", "-s", name, "--timeout", "120", input=code, timeout=600)

    def start_code(self, name: str, code: str) -> tuple[subprocess.Popen, list[bytes], list[bytes]]:
        """`colab exec` of code from stdin, running in the background, its output shown and kept."""
        proc, out, err, _ = self.start("exec", "-s", name, "--timeout", "0", echo=True, stdin=subprocess.PIPE)
        proc.stdin.write(code.encode())
        proc.stdin.close()
        return proc, out, err

    def upload(self, name: str, local: Path, remote: str) -> Result:
        return self.run("upload", "-s", name, str(local), remote, timeout=120)  # the Contents API (A24)

    def restart_kernel(self, name: str) -> Result:
        return self.run("restart-kernel", "-s", name, echo=True, timeout=300)

    def exec_job(self, name: str, env: dict[str, str]) -> subprocess.Popen:
        proc, _, _, _ = self.start(*job_command(name, env)[1:], echo=True, stdin=subprocess.DEVNULL)
        return proc

    def stop(self, name: str) -> Result:
        return self.run("stop", "-s", name, echo=True, timeout=300)


SESSION_LINE = re.compile(r"^\[(?P<name>[^\]]*)\]\s+(?P<endpoint>\S+)\s+\|\s*Hardware:\s*(?P<hardware>[^|]*?)\s*(\||$)")


def parse_sessions(text: str) -> list[dict]:
    """`colab sessions` prints "[name] endpoint | Hardware: X | Shape: Y | Variant: Z" per runtime ("?" for one
    with no local record). Every other line (an update notice, a pruning note, "No active sessions found on
    server.") is ignored."""
    return [m.groupdict() for m in map(SESSION_LINE.match, text.splitlines()) if m]


def parse_usage(text: str) -> tuple[float, float] | None:
    """`colab usage`: "Current balance: 123.45 compute units" and "Usage rate: 8.71/hr"."""
    balance = re.search(r"Current balance:\s*([\d.,]+)\s*compute units", text)
    rate = re.search(r"Usage rate:\s*([\d.,]+)\s*/hr", text)
    if not (balance and rate):
        return None
    return float(balance.group(1).replace(",", "")), float(rate.group(1).replace(",", ""))


def parse_version(text: str) -> str | None:
    m = re.search(r"Version:\s*(\S+)", text)  # `colab version`; 0.8.0 has no --version
    return m.group(1) if m else None


def job_command(name: str, env: dict[str, str]) -> list[str]:
    args = ["colab", "exec", "-s", name, "-f", str(JOB), "--timeout", "0"]
    for key, value in env.items():
        args += ["--env", f"{key}={value}"]
    return args


# ------------------------------------------------------------------------------- checks before allocation

def drive_folder(explicit: str | None) -> Path:
    raw = explicit or os.environ.get("DATEDGPT_DRIVE_ROOT")
    if not raw and LOCAL_CONFIG.is_file():
        raw = json.loads(LOCAL_CONFIG.read_text()).get("drive_root")
    if not raw:
        raise Refused('the Drive folder is unknown: pass --drive, set DATEDGPT_DRIVE_ROOT, or write '
                      '{"drive_root": ".../My Drive/datedgpt-scoring"} to colab/.local.json (git ignores it)')
    folder = Path(raw).expanduser()
    if not folder.is_dir():
        if folder.parent.is_dir():  # My Drive is there; the project folder is not, until a bundle is uploaded
            raise Refused(f"{folder.name} does not exist in My Drive yet: copy data/bundles/<id>/ into "
                          f"{folder.name}/bundles/ with Drive for desktop first (§2)")
        raise Refused(f"{folder} is not a folder: is Drive for desktop running and signed in?")
    return folder


def check_bundle(drive: Path, bundle_id: str) -> job.Manifest:
    path = drive / "bundles" / bundle_id / "manifest.json"
    if not path.is_file():
        raise Refused(f"bundles/{bundle_id}/manifest.json is not on Drive: upload the bundle first (§2)")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest()[:16] != bundle_id:
        raise Refused(f"bundles/{bundle_id}/manifest.json does not hash to its folder's name")
    return job.Manifest(json.loads(data), bundle_id)


def read_dry(drive: Path, run_id: str, dtype: str) -> dict:
    path = drive / "runs" / run_id / "dry.json"
    if not path.is_file():
        raise Refused(f"runs/{run_id}/dry.json is not on Drive: run `launch.py dry` first (§4)")
    dry = json.loads(path.read_text())
    if not (dry.get("dtypes", {}).get(dtype, {}).get("sweep") or {}).get("chosen"):
        raise Refused(f"runs/{run_id}/dry.json holds no measured batch size for {dtype}")
    return dry


def projected_hours(m: job.Manifest, dry: dict, dtype: str) -> float:
    """The job's own gate formula (§4) for the whole bundle, plus the setup and golden check that precede it."""
    entry = dry["dtypes"][dtype]
    rate = job.dry_rate(dry, dtype, entry["sweep"]["chosen"])
    return (job.remaining_hours(m, m.units(), None, rate, job.dry_io(dry, dtype))
            + (dry.get("setup_s", 0.0) + entry.get("golden_s", 0.0)) / 3600)


def pre_gate(m: job.Manifest, dry: dict, dtype: str, hours_plan: float, balance: float | None) -> float:
    """§4's gate, before anything is allocated: hours × 1.2 within a fresh session, CU × 1.2 within the balance."""
    hours, rate = projected_hours(m, dry, dtype), dry["rate_cu_per_h"]
    if hours * 1.2 > hours_plan:
        raise Refused(f"by dry.json the run needs {hours:.2f} h; × 1.2 that exceeds a {hours_plan:g} h session (§4)")
    if balance is not None and hours * rate * 1.2 > balance:
        raise Refused(f"by dry.json the run needs {hours * rate:.1f} CU; × 1.2 that exceeds the balance of "
                      f"{balance:.1f} CU (§4)")
    return hours


# --------------------------------------------------------------------------------- allocation and auth

def release_extras(cli: Cli, sessions: list[dict] | None, say: Callable[[str], None]) -> None:
    """Once this launch has its runtime, any runtime without the CLI's record is a second one billing: a late grant
    of an earlier request (A37), or one taken in the web UI after all. One session at a time (§1): release it."""
    for s in (sessions or []):
        if s["name"] == "?":
            ok = cli.release_endpoint(s["endpoint"])
            say(f"a second runtime appeared ({s['endpoint']}, {s['hardware']}): "
                + ("released" if ok else "could not release it: terminate it in the Colab web UI (Runtime → Manage "
                                         "sessions)"))


def allocate(cli: Cli, name: str, timing: Timing, wait_hours: float, say: Callable[[str], None]) -> float | None:
    """§7: `colab new --gpu g4` until it works or --wait-gpu hours pass, the wait doubling; never another GPU type.
    -> when the runtime became ready, or None."""
    deadline, delay = time.time() + wait_hours * 3600, timing.new_first_s
    while True:
        r = cli.new(name)
        if r.code == 0:
            return time.time()
        listed = cli.sessions() or []
        others = [s["name"] for s in listed if s["name"] != "?"]
        if others:
            raise RuntimeError(f"`colab new` failed, yet runtimes are listed now ({', '.join(others)}); check them "
                               f"and stop what is not wanted with `colab stop -s NAME`")
        for stray in (s for s in listed if s["name"] == "?"):  # nothing was listed when launch began
            if stray["hardware"] == "G4" and cli.adopt(name, stray["endpoint"]):
                say(f"a G4 came without the CLI's record ({stray['endpoint']}): granted after `colab new` gave up "
                    f"(A37), or taken in the web UI; adopted as {name}")
                return time.time()
            say(f"a runtime without the CLI's record ({stray['endpoint']}, {stray['hardware']}) that cannot be "
                f"adopted: releasing it (A37)")
            if not cli.release_endpoint(stray["endpoint"]):
                raise RuntimeError(f"could not release {stray['endpoint']}: terminate it in the Colab web UI "
                                   f"(Runtime → Manage sessions), since `colab stop` cannot name it")
        if "precondition failed" in r.err.lower():
            raise RuntimeError("Colab refused the allocation (HTTP 412, too many assignments)")
        if time.time() + delay > deadline:
            say(f"no G4 within {wait_hours:g} h; nothing was allocated (§7)")
            return None
        say(f"no G4 yet; trying again in {delay / 60:.1f} min")
        time.sleep(delay)
        delay = min(delay * 2, timing.new_cap_s)


SIGN_IN_URL = re.compile(r"https://accounts\.google\.com/[^\s\x1b]+")  # stops at a colour code too


def alert(url: str | None, say: Callable[[str], None]) -> None:
    """The sign-in needs a person: open Google's consent page in the default browser, where the user is likely
    signed in already, and post a macOS notification with a sound, so nobody has to watch the terminal."""
    if url:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    if sys.platform == "darwin":
        message = "A G4 is ready: allow access in the browser, then paste the code into the launch terminal"
        try:
            subprocess.run(["osascript", "-e", f'display notification "{message}" with title "DatedGPT on Colab" '
                                               f'sound name "Glass"'], capture_output=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass
    print("\a", end="", flush=True)
    say("the sign-in page is open in your browser" if url else "open the sign-in link above in your browser")


def _wait_until(done: Callable[[], bool], proc: subprocess.Popen, seconds: float) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if done():
            return True
        if proc.poll() is not None:
            return done()
        time.sleep(0.2)
    return done()


def authorize_from_file(cli: Cli, name: str, path: Path, say: Callable[[str], None]) -> bool:
    """Sign the runtime in from the user's Drive credential (§6): upload it (the Contents API, A24), point
    GOOGLE_APPLICATION_CREDENTIALS at it in the kernel, and run the Drive check. -> whether the runtime sees Drive."""
    sent = cli.upload(name, path, REMOTE_CREDENTIALS)
    if sent.code != 0:
        say(f"the Drive credential could not be uploaded: {(sent.out + sent.err).strip()[-200:]}")
        return False
    if "AUTH_OK" not in cli.exec_code(name, USE_CREDENTIALS).out:
        say("the runtime did not take the Drive credential")
        return False
    r = cli.exec_code(name, DRIVE_CHECK)
    if "DRIVE_CHECK ok" in r.out:
        say("Drive API from the credential file: the runtime sees My Drive/datedgpt-scoring")
        return True
    say("Drive check with the credential file: " + (" | ".join((r.out + r.err).strip().splitlines()[-2:]) or "no output"))
    return False


def authorize(cli: Cli, name: str, timing: Timing, say: Callable[[str], None],
              read_code: Callable[[str], str] | None = None) -> None:
    """Drive access on the runtime (A30, A36): from the user's Drive credential when there is one (§6); otherwise
    AUTH_SNIPPET shows the sign-in link, the code typed here reaches it through `colab upload`, then the Drive
    check. Up to timing.auth_tries attempts; raises RuntimeError after."""
    if DRIVE_CREDENTIALS.is_file() and authorize_from_file(cli, name, DRIVE_CREDENTIALS, say):
        return
    for attempt in range(1, timing.auth_tries + 1):
        proc, out, err = cli.start_code(name, AUTH_SNIPPET)

        def seen(marker: bytes) -> bool:
            return marker in b"".join(out)

        why = ""
        if not _wait_until(lambda: seen(b"AUTH_WAITING") or seen(b"AUTH_OK"), proc, timing.auth_prompt_s):
            why = "no sign-in prompt from the runtime"
        elif not seen(b"AUTH_OK"):  # credentials are not there yet: a code is needed
            found = SIGN_IN_URL.search(b"".join(out).decode(errors="replace"))
            alert(found.group(0) if found else None, say)
            code = (read_code or input)("Choose the Google account of Drive for desktop, allow, and paste the "
                                        "verification code here: ").strip()
            local = Path.home() / ".config" / "colab-cli" / f"auth-code-{os.getpid()}"
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_text(code)
            local.chmod(0o600)
            try:
                sent = cli.upload(name, local, AUTH_CODE_PATH)
            finally:
                local.unlink(missing_ok=True)
            if sent.code != 0:
                why = f"the code could not be uploaded: {(sent.out + sent.err).strip()[-200:]}"
            elif not _wait_until(lambda: seen(b"AUTH_OK"), proc, timing.auth_done_s):
                why = "the runtime did not confirm the sign-in"
        if proc.poll() is None:
            proc.terminate()
        if not why:
            r = cli.exec_code(name, DRIVE_CHECK)
            if "DRIVE_CHECK ok" in r.out:
                say("Drive API: the runtime sees My Drive/datedgpt-scoring")
                return
            why = "Drive check: " + (" | ".join((r.out + r.err).strip().splitlines()[-2:]) or "no output")
        say(f"authorization failed, attempt {attempt}: {why}")
        cli.restart_kernel(name)  # the cell may still wait for a code, and would block every later exec
    raise RuntimeError("the runtime could not be given Drive access")


def job_env(args: argparse.Namespace, ready: float, usage: tuple[float, float] | None,
            dry: dict | None) -> dict[str, str]:
    # Every setting is sent, defaults too: the steps of one session share a kernel, whose environment keeps what an
    # earlier step gave it (A41), so a setting left out would take the earlier step's value.
    env = {"BUNDLE_ID": args.bundle, "MODE": args.mode, "KEEP_ON_FAIL_MIN": f"{args.keep:g}",
           "KEEP_AFTER_MIN": f"{args.keep_after:g}"}
    if DRIVE_CREDENTIALS.is_file():  # a path, not a secret: the CLI records --env (A27)
        env["GOOGLE_APPLICATION_CREDENTIALS"] = REMOTE_CREDENTIALS
    if args.mode == "main":
        fraction = job.DROP_MAX_FRACTION if args.drop_max_fraction is None else args.drop_max_fraction
        env.update(DTYPE=args.dtype, DRY=args.dry, DROP_MAX_FRACTION=f"{fraction:g}")
    else:
        env["DTYPES_DRY"] = args.dtypes or ",".join(job.DTYPES_DRY)
    if usage is not None:
        balance, rate = usage
        if rate <= 0:  # nothing consumed yet: dry.json's G4 rate, else the third-party figure (A3)
            rate = dry["rate_cu_per_h"] if dry else job.RATE_A3
        env.update(SESSION_START=f"{ready:.0f}", SESSION_HOURS=f"{args.hours:g}", CU_BALANCE=f"{balance:.2f}",
                   CU_RATE=f"{rate:.2f}")
    return env


# ------------------------------------------------------------------------------------- watching: §6 backstop

def find_run_dir(drive: Path, bundle_id: str, prefix: str, since: float) -> Path | None:
    """The newest run folder of this kind whose session started after `since` (5 min for clock skew)."""
    best: tuple[float, Path] | None = None
    folder = drive / "runs" / bundle_id
    for p in (folder.iterdir() if folder.is_dir() else []):
        if not (p.is_dir() and p.name.startswith(prefix)):
            continue
        try:
            t = datetime.strptime(p.name[len(prefix):], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
        if t >= since - 300 and (best is None or t > best[0]):
            best = (t, p)
    return best[1] if best else None


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):  # absent, or caught halfway through a sync
        return None


def mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def decide(now: float, started: float, listed: bool | None, outcome: dict | None, outcome_seen: float | None,
           log_mtime: float | None, exec_ended: float | None, keep: bool, timing: Timing,
           unlisted_since: float | None = None, keep_after: bool = False) -> tuple[str, str]:
    """§6, from what the Mac can see. -> (wait | stop | done | kept | gone, why). A job whose log.txt still moves is
    never stopped, and nothing is decided while `colab sessions` fails. A runtime that went before its outcome.json
    reached the Mac gets GONE_GRACE for Drive for desktop to sync it."""
    if listed is None:
        return "wait", "colab sessions failed"
    if outcome is not None:
        if not listed:
            return "done", "outcome written and the runtime released"
        if outcome.get("status") != "complete" and keep:
            return "kept", "kept after a failure (KEEP_ON_FAIL_MIN)"
        if outcome.get("status") == "complete" and keep_after:
            return "kept", "kept for the next step (KEEP_AFTER_MIN)"
        if now - outcome_seen >= timing.outcome_grace_s:
            return "stop", f"outcome written {now - outcome_seen:.0f} s ago and the runtime still listed"
        return "wait", "outcome written; waiting for the runtime to go"
    if not listed:
        if unlisted_since is not None and now - unlisted_since < timing.gone_grace_s:
            return "wait", "the runtime went; waiting for outcome.json to sync"
        return "gone", "the runtime went away without an outcome"
    if log_mtime is None and exec_ended is not None and now - exec_ended >= timing.no_folder_s:
        return "stop", "colab exec ended and no run folder appeared"
    idle = now - max(log_mtime or 0.0, started)
    if idle >= timing.log_stale_s:
        return "stop", f"no outcome and log.txt unchanged for {idle / 60:.0f} min"
    return "wait", "running"


def fresh(outcome: dict | None, started: float) -> dict | None:
    """An outcome.json written by this step, not one left in the same run folder by an earlier attempt of it in the
    same session (§5): `ended` no earlier than the step's start, with 2 min for clock skew."""
    if outcome is None:
        return None
    try:
        ended = datetime.fromisoformat(str(outcome.get("ended"))).timestamp()
    except ValueError:
        return outcome  # no `ended`: written before finish could stamp it, so by this step
    return outcome if ended >= started - 120 else None


def watch(cli: Cli, name: str, drive: Path, args: argparse.Namespace, proc: subprocess.Popen, started: float,
          timing: Timing, say: Callable[[str], None], since: float | None = None) -> dict:
    """Every POLL_S until decide() settles it. `since`: the earliest session start a run folder may carry, which for
    an attached step is when the runtime became ready, since the session id is the first job's start (§5)."""
    prefix = f"main-{args.dtype}-" if args.mode == "main" else "dry-"
    run_dir, outcome_seen, exec_ended, unlisted_since, failures = None, None, None, None, 0
    while True:
        now = time.time()
        if exec_ended is None and proc.poll() is not None:
            exec_ended = now
            say(f"colab exec ended (exit {proc.returncode}, which means nothing, A27); watching Drive")
        sessions = cli.sessions()  # before Drive: the job writes its outcome before it releases the runtime
        release_extras(cli, sessions, say)
        failures = failures + 1 if sessions is None else 0
        if failures == 5:
            say("warning: `colab sessions` failed 5 times in a row, so the backstop cannot see the runtime; the "
                "reaper (§7) still guards it")
        listed = None if sessions is None else any(s["name"] == name for s in sessions)
        if listed is False and unlisted_since is None:
            unlisted_since = now
        elif listed:
            unlisted_since = None
        run_dir = run_dir or find_run_dir(drive, args.bundle, prefix, started if since is None else since)
        outcome = fresh(read_json(run_dir / "outcome.json"), started) if run_dir else None
        if outcome is not None and outcome_seen is None:
            outcome_seen = now
            say(f"outcome.json: {outcome.get('status')}" + (f" ({outcome['reason']})" if outcome.get("reason") else ""))
        log_mtime = mtime(run_dir / "log.txt") if run_dir else None
        verdict, why = decide(now, started, listed, outcome, outcome_seen, log_mtime, exec_ended, args.keep > 0,
                              timing, unlisted_since, keep_after=args.keep_after > 0)
        if verdict != "wait":
            if verdict == "stop":
                say(f"backstop: {why}; stopping {name} (§6)")
                cli.stop(name)
            if proc.poll() is None:
                proc.terminate()
            return {"verdict": verdict, "why": why, "outcome": outcome, "run_dir": run_dir}
        time.sleep(timing.poll_s)


def report(cli: Cli, name: str, result: dict, args: argparse.Namespace, env: dict[str, str],
           say: Callable[[str], None]) -> int:
    run_dir, verdict = result["run_dir"], result["verdict"]
    outcome = (read_json(run_dir / "outcome.json") if run_dir else None) or result["outcome"]  # its last version
    status = (outcome or {}).get("status", "none")
    say(f"run folder: runs/{args.bundle}/{run_dir.name}" if run_dir else "no run folder appeared on Drive")
    say(f"outcome: {status}" + (f" ({outcome['reason']})" if outcome and outcome.get("reason") else "")
        + f"; {result['why']}")
    if outcome and "reaper_test" in outcome:
        test = outcome["reaper_test"]
        if test == "requested":  # the runtime went before the job could write more
            test = "passed: the runtime went after the request" if verdict == "done" else "failed: launch stopped it"
        say(f"reaper test (§7): {test}")
    if verdict == "kept" and status == "complete":
        say(f"{name} stays for the next step, up to {args.keep_after:g} min (KEEP_AFTER_MIN): run it with "
            f"--attach {name}")
        return 0
    if verdict == "kept":
        say(f"the runtime stays for {args.keep:g} min (KEEP_ON_FAIL_MIN), then the reaper releases it (§7). "
            f"To resume in it after a fix: the same launch command with --attach {name}")
        return 1
    sessions = cli.sessions() or []
    if any(s["name"] == name for s in sessions):
        say(f"{name} is still listed; stopping it")
        cli.stop(name)
    others = [s["name"] for s in sessions if s["name"] != name]
    if others:
        say(f"note: other runtimes are assigned on the account: {', '.join(others)}")
    return 0 if status == "complete" else 1


# ------------------------------------------------------------------------------------------------------ main

def keep_awake() -> None:
    """macOS: no idle sleep while this process lives (lid-closed sleep is the reaper's case, §7)."""
    if sys.platform == "darwin":
        try:
            subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        except OSError:
            pass


def end_hold(cli: Cli, name: str) -> None:
    """Upload the go file: the hold cell ends within 5 s, and the next `colab exec` runs after it."""
    local = Path.home() / ".config" / "colab-cli" / f"go-{os.getpid()}"
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text("go")
    try:
        sent = cli.upload(name, local, HOLD_GO_PATH)
    finally:
        local.unlink(missing_ok=True)
    if sent.code != 0:
        raise RuntimeError(f"the go file could not be uploaded: {(sent.out + sent.err).strip()[-200:]}")


def read_held(name: str) -> float:
    """When the held runtime NAME became ready, from .held.json: the session start the gate counts from (§4)."""
    held = read_json(HELD) or {}
    if held.get("name") != name:
        raise Refused(f"{HELD.name} does not name {name}; it holds {held.get('name')!r}")
    return float(held["ready"])


def run_hold(args: argparse.Namespace, cli: Cli | None = None, timing: Timing = Timing(),
             say: Callable[[str], None] = print) -> int:
    """`launch.py hold`: a G4 allocated and signed in now and kept by the hold cell, so that later steps run in the
    same session with --attach NAME. With --attach, a hold already running is renewed.
    -> 0 when a step took the runtime over, 1 when the hold ended otherwise, 2 when refused."""
    cli = cli or Cli(args.colab)
    timing = dataclasses.replace(timing, new_cap_s=min(timing.new_cap_s, 60 * args.retry_cap_min))
    try:
        version = cli.version()
        if version != CLI_VERSION:
            raise Refused(f"colab CLI {version or 'not found'}; this launcher is written for {CLI_VERSION}: "
                          f"uv tool install google-colab-cli=={CLI_VERSION} (R8)")
        listed = cli.sessions(echo=True)
        if listed is None:
            raise Refused("`colab sessions` failed; run it once in a terminal to sign the CLI in")
        names = [s["name"] for s in listed]
        if args.attach and args.attach not in names:
            raise Refused(f"{args.attach} is not assigned; listed: {', '.join(names) or 'nothing'}")
        taken = [s for s in listed if s["name"] == "?" and s["hardware"] == "G4"]  # e.g. from the web UI
        if not args.attach and (len(listed) > 1 or (listed and not taken)):
            raise Refused(f"a runtime is already assigned ({', '.join(names)}): one session at a time (§1)")
        if args.attach:
            read_held(args.attach)
    except Refused as e:
        say(f"refused, nothing allocated: {e}")
        return 2
    if not args.no_caffeinate:
        keep_awake()
    name = args.attach or f"datedgpt-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    try:
        if args.attach:
            end_hold(cli, name)
        else:
            if taken and cli.adopt(name, taken[0]["endpoint"]):
                say(f"a G4 is already assigned without the CLI's record ({taken[0]['endpoint']}), as one taken in "
                    f"the web UI is: adopted as {name}")
                ready = time.time()
            elif taken:
                raise RuntimeError(f"could not adopt {taken[0]['endpoint']}")
            else:
                ready = allocate(cli, name, timing, args.wait_gpu, say)
            if ready is None:
                return 1
            authorize(cli, name, timing, say)
            HELD.write_text(json.dumps({"name": name, "ready": ready}))
        proc, out, _ = cli.start_code(name, hold_snippet(args.hold_min))
        if not _wait_until(lambda: b"HOLD_WAITING" in b"".join(out), proc, timing.auth_prompt_s):
            raise RuntimeError("the hold cell did not start")
    except RuntimeError as e:
        say(f"{e}; stopping {name}")
        cli.stop(name)
        return 1
    except KeyboardInterrupt:
        say(f"interrupted: run `colab sessions`, and `colab stop -s {name}` if it is listed")
        return 130
    say(f"holding {name} for up to {args.hold_min:g} min; the next step attaches with --attach {name} (§6)")
    try:
        while proc.poll() is None:
            release_extras(cli, cli.sessions(), say)
            _wait_until(lambda: False, proc, timing.poll_s)
    except KeyboardInterrupt:
        say(f"interrupted; the hold cell goes on on the runtime (A22). To release it: colab stop -s {name}")
        return 130
    if b"HOLD_DONE" in b"".join(out):
        say("a later step took the runtime over")
        return 0
    say("the hold ended without a later step (expired, or the kernel was interrupted)")
    return 1


def run_launch(args: argparse.Namespace, cli: Cli | None = None, timing: Timing = Timing(),
               say: Callable[[str], None] = print) -> int:
    """-> 0 when the run is complete, 1 otherwise, 2 when refused before anything was allocated. With --attach NAME
    the step runs on the runtime `launch.py hold` or an earlier step kept (§6), in the same session."""
    cli = cli or Cli(args.colab)
    timing = dataclasses.replace(timing, new_cap_s=min(timing.new_cap_s, 60 * args.retry_cap_min))
    ready: float | None = None
    try:
        drive = drive_folder(args.drive)
        m = check_bundle(drive, args.bundle)
        dry = None
        if args.mode == "main":
            for _ in range(timing.dry_sync_tries):  # the dry step just wrote it: Drive for desktop may lag
                try:
                    dry = read_dry(drive, args.dry, args.dtype)
                    break
                except Refused:
                    if not args.attach:
                        raise
                    say("dry.json not synced yet; looking again in a minute")
                    time.sleep(timing.poll_s)
            else:
                dry = read_dry(drive, args.dry, args.dtype)
        version = cli.version()
        if version != CLI_VERSION:
            raise Refused(f"colab CLI {version or 'not found'}; this launcher is written for {CLI_VERSION}: "
                          f"uv tool install google-colab-cli=={CLI_VERSION} (R8)")
        listed = cli.sessions(echo=True)
        if listed is None:
            raise Refused("`colab sessions` failed; run it once in a terminal to sign the CLI in")
        names = [s["name"] for s in listed]
        if args.attach:
            if args.attach not in names:
                raise Refused(f"{args.attach} is not assigned; listed: {', '.join(names) or 'nothing'}")
            if len(names) > 1:
                raise Refused(f"other runtimes are assigned too ({', '.join(n for n in names if n != args.attach)}): "
                              f"one session at a time (§1)")
            ready = read_held(args.attach)
        elif listed:
            raise Refused(f"a runtime is already assigned ({', '.join(names)}): one session at a time (§1); stop it "
                          f"with `colab stop -s NAME`")
        if dry is not None:
            usage = cli.usage()
            left = args.hours - (0.0 if ready is None else (time.time() - ready) / 3600)
            hours = pre_gate(m, dry, args.dtype, left, usage[0] if usage else None)
            say(f"dry.json projects {hours:.2f} h and {hours * dry['rate_cu_per_h']:.1f} CU; with the 1.2 margin "
                f"it fits (§4)")
    except Refused as e:
        say(f"refused, nothing allocated: {e}")
        return 2
    if not args.no_caffeinate:
        keep_awake()
    name = args.attach or f"datedgpt-{args.mode}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    if ready is None:
        try:
            ready = allocate(cli, name, timing, args.wait_gpu, say)
        except RuntimeError as e:
            say(str(e))
            return 1
        except KeyboardInterrupt:
            say(f"interrupted while allocating: run `colab sessions`, and `colab stop -s {name}` if it is listed")
            return 130
        if ready is None:
            return 1
    try:
        if args.attach:
            end_hold(cli, name)  # the hold cell, or the earlier step's KEEP_AFTER_MIN wait, ends within 5 s
        authorize(cli, name, timing, say)
        usage = cli.usage()
        if usage is None and args.mode == "main":
            raise RuntimeError("`colab usage` failed, and the gate needs the balance and the rate (§4)")
        env = job_env(args, ready, usage, dry)
        started = time.time()
        proc = cli.exec_job(name, env)
        result = watch(cli, name, drive, args, proc, started, timing, say, since=ready if args.attach else None)
    except KeyboardInterrupt:
        say(f"interrupted; the job keeps running on the runtime (A22). To stop it: colab stop -s {name}")
        return 130
    except Exception as e:
        if args.attach:  # the session is worth more than the minutes: keep it, guarded by the hold's deadline
            say(f"failed: {e}; {name} is held again for {timing.rehold_min:g} min, so a fix can run in the same "
                f"session with --attach {name}")
            cli.start_code(name, hold_snippet(timing.rehold_min))
            return 1
        say(f"failed after allocation: {e}; stopping {name}")
        cli.stop(name)
        return 1
    return report(cli, name, result, args, env, say)


def run_chain(args: argparse.Namespace, cli: Cli | None = None, timing: Timing = Timing(),
              say: Callable[[str], None] = print) -> int:
    """`launch.py chain`: the whole session in one command (§6): a hold, the measurement on the first bundle, then
    the main run of every bundle in order, each step attached to the held runtime and the last one releasing it.
    --attach NAME starts from a runtime already held or kept; --dry RUN_ID skips the measurement. Stops at the
    first step that fails, whose runtime then waits --keep minutes for a fix. -> 0 when every step is complete."""
    common = ["--colab", args.colab, "--hours", f"{args.hours:g}", "--keep", f"{args.keep:g}"]
    common += ["--drive", args.drive] if args.drive else []
    common += ["--no-caffeinate"] if args.no_caffeinate else []
    name, started = args.attach, time.time()
    if name is None:  # a hold of its own, in a process of its own: it runs until the first step ends its cell
        hold = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "hold", "--hold-min",
                                 f"{args.hold_min:g}", "--wait-gpu", f"{args.wait_gpu:g}", "--retry-cap-min",
                                 f"{args.retry_cap_min:g}", "--colab", args.colab]
                                + (["--no-caffeinate"] if args.no_caffeinate else []))
        while name is None:
            held = read_json(HELD) if HELD.exists() and HELD.stat().st_mtime >= started else None
            if held and hold.poll() is None:
                time.sleep(timing.hold_settle_s)  # the hold cell starts right after .held.json is written
                name = held["name"]
            elif hold.poll() is not None:
                say(f"the hold ended (exit {hold.returncode}) before a runtime was held; nothing was run")
                return 1
            else:
                time.sleep(timing.poll_s)
    bundles = [b.strip() for b in args.bundles.split(",") if b.strip()]
    dry = args.dry
    if dry is None:
        code = run_launch(parse_args(["dry", "--bundle", bundles[0], "--attach", name, "--keep-after",
                                      f"{args.keep_after:g}", *common]), cli=cli, timing=timing, say=say)
        found = find_run_dir(drive_folder(args.drive), bundles[0], "dry-", read_held(name))
        if code != 0 or found is None:
            say(f"chain: the measurement did not complete; resume with `launch.py chain --attach {name} ...`")
            return 1
        dry = f"{bundles[0]}/{found.name}"
    for i, bundle in enumerate(bundles):
        last = i == len(bundles) - 1
        step = ["main", "--bundle", bundle, "--dtype", args.dtype, "--dry", dry, "--attach", name, *common]
        step += [] if last else ["--keep-after", f"{args.keep_after:g}"]
        step += ["--drop-max-fraction", f"{args.drop_max_fraction:g}"] if args.drop_max_fraction is not None else []
        if run_launch(parse_args(step), cli=cli, timing=timing, say=say) != 0:
            rest = ",".join(bundles[i:])
            say(f"chain: {bundle} did not complete; after a fix: launch.py chain --attach {name} --dry {dry} "
                f"--bundles {rest} --dtype {args.dtype}")
            return 1
    say(f"chain: the measurement and {len(bundles)} bundles are complete in one session")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Start one Colab run and watch it (docs/colab.md §6, §7).")
    sub = p.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("chain", help="hold, measure, then score every bundle, in one session (§6)")
    c.add_argument("--bundles", required=True, help="bundle ids in order; the first one is measured")
    c.add_argument("--dtype", required=True, choices=list(job.DTYPES))
    c.add_argument("--dry", help="skip the measurement and use this run: <bundle_id>/dry-<session>")
    c.add_argument("--attach", help="start from this runtime, already held or kept, instead of a new hold")
    c.add_argument("--hours", type=float, default=12.0, help="the plan's session limit: 12, or 24 on Pro+ (A2)")
    c.add_argument("--keep", type=float, default=120.0, help="KEEP_ON_FAIL_MIN for every step")
    c.add_argument("--keep-after", type=float, default=60.0, help="KEEP_AFTER_MIN for every step but the last")
    c.add_argument("--drop-max-fraction", type=float, help="DROP_MAX_FRACTION for the main runs (ADR-010)")
    c.add_argument("--hold-min", type=float, default=60.0, help="the hold's deadline")
    c.add_argument("--wait-gpu", type=float, default=12.0, help="hours to keep trying for a G4 (§7)")
    c.add_argument("--retry-cap-min", type=float, default=5.0, help="longest wait between `colab new` attempts")
    c.add_argument("--drive", help="My Drive/datedgpt-scoring as Drive for desktop shows it")
    c.add_argument("--colab", default="colab", help="the Colab CLI executable")
    c.add_argument("--no-caffeinate", action="store_true", help="let the Mac sleep while this runs")
    h = sub.add_parser("hold", help="allocate and sign in a G4 now, kept for later steps (--attach NAME)")
    h.add_argument("--hold-min", type=float, default=180.0, help="release the runtime after this long without a step")
    h.add_argument("--attach", help="renew the hold on this runtime instead of allocating one")
    h.add_argument("--wait-gpu", type=float, default=2.0, help="hours to keep trying for a G4 (§7)")
    h.add_argument("--retry-cap-min", type=float, default=30.0, help="longest wait between `colab new` attempts")
    h.add_argument("--colab", default="colab", help="the Colab CLI executable")
    h.add_argument("--no-caffeinate", action="store_true", help="let the Mac sleep while this runs")
    for mode, text in (("dry", "the measurement session (§4)"), ("main", "a scoring run (§5)")):
        s = sub.add_parser(mode, help=text)
        s.add_argument("--bundle", required=True, help="the bundle id (§2)")
        s.add_argument("--hours", type=float, default=12.0, help="the plan's session limit: 12, or 24 on Pro+ (A2)")
        s.add_argument("--keep", type=float, default=0.0, help="KEEP_ON_FAIL_MIN: minutes to keep the runtime after "
                                                               "a failure, when someone watches (§6)")
        s.add_argument("--wait-gpu", type=float, default=2.0, help="hours to keep trying for a G4 (§7)")
        s.add_argument("--retry-cap-min", type=float, default=30.0, help="longest wait between `colab new` attempts")
        s.add_argument("--drive", help="My Drive/datedgpt-scoring as Drive for desktop shows it")
        s.add_argument("--colab", default="colab", help="the Colab CLI executable")
        s.add_argument("--no-caffeinate", action="store_true", help="let the Mac sleep while this runs")
        s.add_argument("--attach", help="run on this runtime, held by `launch.py hold` or kept by an earlier step")
        s.add_argument("--keep-after", type=float, default=0.0, help="KEEP_AFTER_MIN: after success, keep the runtime "
                                                                     "this long for the next step (§6)")
        if mode == "dry":
            s.add_argument("--dtypes", help="the dtypes to measure, default fp32,bf16,fp16")
        else:
            s.add_argument("--dtype", required=True, choices=list(job.DTYPES))
            s.add_argument("--dry", required=True, help="the measurement run: <bundle_id>/dry-<session>")
            s.add_argument("--drop-max-fraction", type=float, help="DROP_MAX_FRACTION: in fp16, the share of the "
                                                                   "bundle's requests that may be left out (ADR-010)")
    args = p.parse_args(argv)
    if args.mode in ("hold", "chain"):
        return args
    if args.mode == "dry":
        args.dtype = args.dry = None
    else:
        args.dtypes = None
    return args


if __name__ == "__main__":
    _args = parse_args()
    if _args.mode == "chain" and not _args.no_caffeinate:
        keep_awake()
    sys.exit({"hold": run_hold, "chain": run_chain}.get(_args.mode, run_launch)(_args))
