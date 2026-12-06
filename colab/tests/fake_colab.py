"""A stand-in for the Colab CLI 0.8.0 in tests of launch.py. It prints what the real commands print, as read from
the v0.8.0 source (commands/session.py, commands/usage.py, commands/utility.py), and acts on a scenario kept in
the JSON file named by FAKE_COLAB_STATE. Standard library only."""
from __future__ import annotations

import fcntl
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

STATE = Path(os.environ["FAKE_COLAB_STATE"])


def update(change):
    """Read, change and write the scenario under a lock: launch polls while the fake job runs."""
    with open(STATE.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(STATE.read_text())
        result = change(state)
        STATE.write_text(json.dumps(state))
        return result


def option(args: list[str], flag: str) -> str | None:
    return args[args.index(flag) + 1] if flag in args else None


def release(name: str):
    return update(lambda s: s["listed"].remove(name) if name in s["listed"] else None)


def run_job(state: dict, name: str, env: dict[str, str]) -> int:
    """What the job would leave in the Drive folder, by scenario."""
    prefix = f"main-{env['DTYPE']}-" if env["MODE"] == "main" else "dry-"
    folder = Path(state["drive"]) / "runs" / env["BUNDLE_ID"] / f"{prefix}{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "log.txt"
    log.write_text("run opened\n")

    def outcome(status: str, **extra) -> None:
        (folder / "outcome.json").write_text(json.dumps({"status": status, **extra}))

    if env["MODE"] == "dry" and state.get("dry_json"):  # the measurement's report, for a chain's next step
        (folder / "dry.json").write_text(json.dumps(state["dry_json"]))
    job = state["job"]
    if job == "complete" and float(env.get("KEEP_AFTER_MIN", "0") or 0) > 0:  # waits for the next step's go file
        outcome("complete", ended=datetime.now(timezone.utc).isoformat(), kept_for_next_min=env["KEEP_AFTER_MIN"])
        if os.fork():  # the cell goes on when the client is stopped (A22): the wait runs in a process of its own
            return 0
        end = time.time() + 60 * float(env["KEEP_AFTER_MIN"])
        while time.time() < end:
            if update(lambda s: s.setdefault("uploads", {}).pop("/content/.datedgpt_go", None)) is not None:
                os._exit(0)
            time.sleep(0.05)
        release(name)
        os._exit(0)
    elif job == "complete":
        outcome("complete")
        release(name)
    elif job == "complete_listed":  # its unassign failed: the backstop must stop the runtime
        outcome("complete")
    elif job == "hang":  # a hung kernel: colab exec blocks, log.txt never moves again
        time.sleep(60)
    elif job == "slow":  # alive: log.txt keeps moving for longer than the staleness limit
        for _ in range(state.get("beats", 15)):
            time.sleep(0.2)
            log.write_text(log.read_text() + "unit\n")
        outcome("complete")
        release(name)
    elif job == "failed_kept":  # KEEP_ON_FAIL_MIN: the job waits for a go file in the cell, capped here at 5 s
        outcome("failed", reason="simulated failure", ended=datetime.now(timezone.utc).isoformat())
        if not os.fork():
            end = time.time() + min(5.0, 60 * float(env.get("KEEP_ON_FAIL_MIN", "0") or 0))
            while time.time() < end:
                if update(lambda s: s.setdefault("uploads", {}).pop("/content/.datedgpt_go", None)) is not None:
                    os._exit(0)
                time.sleep(0.05)
            os._exit(0)
    elif job == "dry_reaper":  # the measurement session's last step: the reaper releases the runtime
        outcome("complete", reaper_test="requested")
        time.sleep(0.2)
        release(name)
    return 0


def auth_cell(state: dict, code: str) -> int:
    """launch's authorization cell, by scenario: the sign-in prompt, then the code that arrives by upload."""
    path = code.split('os.path.exists("', 1)[1].split('"', 1)[0]
    mode = state.get("auth", "ok")
    if mode == "already":  # valid credentials exist: authenticate_user() returns at once
        print("AUTH_OK", flush=True)
        return 0
    if mode == "no_prompt":
        print("Traceback: ModuleNotFoundError: google.colab", file=sys.stderr)
        return 0
    print("Go to the following link in your browser, and complete the sign-in prompts:\n\n"
          "    https://accounts.google.com/o/oauth2/auth?fake\n\nOnce finished, enter the verification code:", flush=True)
    print("AUTH_WAITING", flush=True)
    def take(s: dict) -> str | None:  # read the code and delete the file, as the real cell does
        got = s.setdefault("uploads", {}).pop(path, None)
        if got is not None:
            s.setdefault("codes_read", []).append(got)
        return got

    for _ in range(100):
        got = update(take)
        if got is not None:
            if mode == "hang":  # the code arrives but sign-in never finishes
                time.sleep(30)
            elif got == state.get("expect_code", "4/fake-code"):
                print("AUTH_OK", flush=True)
            return 0
        time.sleep(0.05)
    return 0


def hold_cell(name: str, code: str) -> int:
    """launch's hold cell: wait for the go file until the deadline the cell names, else release the runtime."""
    seconds = float(code.split("time.time() + ", 1)[1].split("\n", 1)[0])
    path = code.split('os.path.exists("', 1)[1].split('"', 1)[0]
    print("HOLD_WAITING", flush=True)
    end = time.time() + seconds
    while time.time() < end:
        if update(lambda s: s.setdefault("uploads", {}).pop(path, None)) is not None:
            print("HOLD_DONE", flush=True)
            return 0
        time.sleep(0.05)
    print("HOLD_EXPIRED: releasing the runtime", flush=True)
    release(name)
    return 0


def main(argv: list[str]) -> int:
    command, args = argv[0], argv[1:]
    state = update(lambda s: (s["calls"].append([command, *args]), json.loads(json.dumps(s)))[1])
    if command == "version":
        print(f"Version: {state.get('version', '0.8.0')}")
    elif command == "sessions":
        print("\n[colab] A new version of Colab CLI is available: 9.9.9")  # the update notice parsers must skip
        if not state["listed"]:
            print("[colab] No active sessions found on server.")
        for name in state["listed"]:
            print(f"[{name}] gpu-g4-s-1a2b3c | Hardware: G4 | Shape: Standard | Variant: GPU")
    elif command == "usage":
        if state.get("usage_fails"):
            print("[colab] Warning: failed to fetch compute-unit info: boom", file=sys.stderr)
            return 1
        rate = state["rate"] if state["listed"] else 0.0
        print(f"Current balance: {state['balance']:.2f} compute units\nUsage rate: {rate:.2f}/hr\n"
              f"Active assignments: {len(state['listed'])}")
    elif command == "new":
        name = option(args, "-s")
        timeout = os.environ.get("COLAB_CLI_REQUEST_TIMEOUT")

        def allocate(s: dict) -> str:
            s["new_timeout"] = timeout
            if s.get("late_strays", 0) > 0:  # the CLI gives up; Colab assigns the runtime afterwards (A37)
                s["late_strays"] -= 1
                s["listed"].append("?")
                return "late"
            if s.get("new_failures", 0) > 0:
                s["new_failures"] -= 1
                return "failed"
            s["listed"].append(name)
            return "ok"

        result = update(allocate)
        if result == "late":
            print("ReadTimeout: HTTPSConnectionPool(host='colab.research.google.com', port=443): Read timed out. "
                  "(read timeout=120)", file=sys.stderr)
            return 1
        if result == "failed":
            print("[colab] Error: no accelerator available", file=sys.stderr)
            return 1
        print(f"[colab] Creating session '{name}'...\n[colab] Session READY.")
    elif command == "upload":  # -s NAME LOCAL REMOTE, through the Contents API
        local, remote = args[-2], args[-1]
        text = Path(local).read_text()
        update(lambda s: s.setdefault("uploads", {}).__setitem__(remote, text))
    elif command == "restart-kernel":
        print(f"[colab] Restarting kernel on '{option(args, '-s')}'...")
    elif command == "stop":
        name = option(args, "-s")
        release(name)
        print(f"[colab] Stopping session '{name}'...\n[colab] Session terminated.")
    elif command == "exec":
        if "-f" not in args:  # code on stdin: launch's authorization cell or its Drive check
            code = sys.stdin.read()
            if "AUTH_WAITING" in code:
                return auth_cell(state, code)
            if "HOLD_WAITING" in code:
                return hold_cell(option(args, "-s"), code)
            if "GOOGLE_APPLICATION_CREDENTIALS" in code:  # launch's cell that takes the uploaded Drive credential
                print("AUTH_OK")
                return 0
            if state.get("auth_ok", True):
                print("DRIVE_CHECK ok")
            else:
                print("google.auth.exceptions.DefaultCredentialsError: no credentials", file=sys.stderr)
            return 0
        given = dict(args[i + 1].split("=", 1) for i, a in enumerate(args) if a == "--env")
        name = option(args, "-s")

        def kernel_env(s: dict) -> dict:  # one kernel per runtime: a setting a step leaves out keeps its value (A41)
            kept = s.setdefault("kernel_env", {}).setdefault(name, {})
            kept.update(given)
            return dict(kept)

        return run_job(state, name, update(kernel_env))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
