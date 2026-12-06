"""Stage 0 (docs/colab.md §4): the job rehearsed on the Mac at 0 CU, with the real vintage-2013 weights.

  .venv/bin/python colab/stage0.py --work <empty folder> [--bundle data/bundles/<id>] [--weights models]

1. A stage-0 bundle: the bundle's golden unit (2,000 prompts and the Mac fp32 reference, unchanged) and two small
   units cut from vintage 2013 across its whole length range, since only those weights are on the Mac.
2. MODE=main on mps in fp32, killed with SIGKILL once its first unit is committed, then the same command again: it
   must resume in the same run folder, pass the bit-for-bit golden check (§6) and finish complete.
3. pipeline.scoring.collect_scores accepts the run, and its golden.parquet passes §4's threshold on the Mac.
4. MODE=dry on mps in fp32, bf16 and fp16 with a short sweep, the reaper posting to a local stand-in for the
   runtime-management address (§7): dry.json, summary.md and the reaper test.

Everything is written under --work; nothing here enters the study. -> stage0.json there, and exit 0 if all passed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
JOB = HERE / "job.py"
sys.path[:0] = [str(HERE), str(ROOT)]
import job  # noqa: E402
from pipeline.scoring import collect_scores  # noqa: E402


def make_bundle(src: Path, out: Path, rows: int = 3000, units: int = 2, golden_rows: int = 0) -> tuple[Path, str]:
    """`rows` prompts of the golden vintage, evenly spread over its length ranking, cut into `units` units. With
    golden_rows, the golden unit and its reference shrink to that many prompts, again spread over the lengths."""
    m = json.loads((src / "manifest.json").read_text())
    vintage = int(m["golden"]["vintage"])
    ids = [u for u in sorted(m["units"]) if m["units"][u]["vintage"] == vintage]
    table = pa.concat_tables([pq.read_table(src / "units" / f"{u}.parquet") for u in ids]).combine_chunks()
    pick = np.unique(np.linspace(0, len(table) - 1, rows).round().astype(int))
    table = table.take(pa.array(pick))  # still sorted by n_tokens, as its source is
    staging = out / "staging"
    (staging / "units").mkdir(parents=True)
    (staging / "golden").mkdir()
    new_units = {}
    for i, part in enumerate(np.array_split(np.arange(len(table)), units)):
        uid = f"v{vintage}-{i:03d}"
        path = staging / "units" / f"{uid}.parquet"
        piece = table.take(pa.array(part))
        pq.write_table(piece, path)
        n = piece["n_tokens"].to_numpy()
        new_units[uid] = {"vintage": vintage, "rows": len(piece), "tokens": int(n.sum()), "max_len": int(n.max()),
                          "sha256": job.sha256_file(path)}
    golden = m["golden"]
    if golden_rows:
        inputs, reference = (pq.read_table(src / "golden" / f"{n}.parquet") for n in ("inputs", "reference"))
        keep = pa.array(np.unique(np.linspace(0, len(inputs) - 1, golden_rows).round().astype(int)))
        pq.write_table(inputs.take(keep), staging / "golden" / "inputs.parquet")
        pq.write_table(reference.take(keep), staging / "golden" / "reference.parquet")
        golden = {**golden, "rows": len(keep), "inputs_sha256": job.sha256_file(staging / "golden" / "inputs.parquet"),
                  "reference_sha256": job.sha256_file(staging / "golden" / "reference.parquet")}
        (staging / "golden" / "golden.json").write_text(json.dumps(golden, indent=1, sort_keys=True))
    else:
        for name in ("inputs.parquet", "reference.parquet", "golden.json"):
            (staging / "golden" / name).write_bytes((src / "golden" / name).read_bytes())
    manifest = {**m, "units": new_units, "vintages": {str(vintage): m["vintages"][str(vintage)]}, "golden": golden,
                "totals": {str(vintage): {"rows": len(table), "tokens": int(sum(u["tokens"] for u in new_units.values()))}}}
    data = json.dumps(manifest, indent=1, sort_keys=True).encode()
    (staging / "manifest.json").write_bytes(data)
    bundle_id = hashlib.sha256(data).hexdigest()[:16]
    staging.rename(out / bundle_id)
    return out / bundle_id, bundle_id


def run(env: dict, log: Path, kill_when=None) -> tuple[int, float]:
    """job.py as its own process, as on Colab; optionally SIGKILLed once kill_when() holds. -> (exit code, s)."""
    t0 = time.time()
    with open(log, "a") as out:
        proc = subprocess.Popen([sys.executable, str(JOB)], env={**os.environ, **env}, stdout=out,
                                stderr=subprocess.STDOUT)
        while proc.poll() is None:
            if kill_when is not None and kill_when():
                proc.send_signal(signal.SIGKILL)
                proc.wait()
                return -9, time.time() - t0
            time.sleep(0.5)
    return proc.returncode, time.time() - t0


@contextmanager
def stand_in():
    """A local stand-in for $TBE_RUNTIME_ADDR/unassign (§7) that records every request."""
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
    try:
        yield f"127.0.0.1:{server.server_address[1]}", hits
    finally:
        server.shutdown()


def rowmap_for(bundle: Path) -> pd.DataFrame:
    m = json.loads((bundle / "manifest.json").read_text())
    parts = []
    for uid, u in sorted(m["units"].items()):
        keys = pq.read_table(bundle / "units" / f"{uid}.parquet", columns=["prompt_key"])["prompt_key"].to_numpy()
        parts.append(pd.DataFrame({"vintage": np.full(len(keys), u["vintage"], np.int16), "prompt_key": keys}))
    rm = pd.concat(parts, ignore_index=True)
    rm.insert(0, "row_id", np.arange(len(rm), dtype=np.int64))
    rm.insert(1, "ticker", "STAGE0")
    rm.insert(2, "date", pd.Timestamp("2014-01-02"))
    rm.insert(3, "arm", "no_context")
    return rm


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--work", type=Path, required=True, help="an empty folder for the stage-0 Drive and VM disk")
    p.add_argument("--bundle", type=Path, default=ROOT / "data" / "bundles" / "53423332cdb8e09d")
    p.add_argument("--weights", type=Path, default=ROOT / "models")
    p.add_argument("--device", default="mps")
    p.add_argument("--only", choices=["all", "main", "dry"], default="all", help="parts 2–3, part 4, or both")
    p.add_argument("--golden-rows", type=int, default=0, help="shrink the golden unit to this many prompts (0: all)")
    p.add_argument("--sweep-start", default="8192", help="first batch size of the sweep; 8192 on Colab (§4)")
    p.add_argument("--sweep-max", default="65536", help="largest batch size of the sweep")
    p.add_argument("--sweep-min-s", default="5", help="seconds per sweep point; 20 on Colab (§4)")
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    if any(a.work.iterdir()):
        sys.exit(f"{a.work} is not empty")
    drive = a.work / "drive"
    folder, bundle_id = make_bundle(a.bundle, drive / "bundles", golden_rows=a.golden_rows)
    base = {"TARGET": "local", "BUNDLE_ID": bundle_id, "DRIVE_ROOT": str(drive), "WEIGHTS_DIR": str(a.weights),
            "DEVICE": a.device}
    manifest = json.loads((folder / "manifest.json").read_text())
    report: dict = {"bundle": bundle_id, "golden_rows": manifest["golden"]["rows"], "units": manifest["units"],
                    "checks": {}}
    checks = report["checks"]
    print(f"stage-0 bundle {bundle_id}: {manifest['golden']['rows']} golden prompts, units {report['units']}",
          flush=True)
    if a.only in ("all", "main"):
        part_main(a, drive, folder, bundle_id, base, report)
    if a.only in ("all", "dry"):
        part_dry(a, drive, bundle_id, base, report)
    (a.work / "stage0.json").write_text(json.dumps(report, indent=1, default=str))
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}", flush=True)
    print(f"report: {a.work / 'stage0.json'}" + (f"; summary: {report['dry_summary']}" if "dry_summary" in report
                                                  else ""), flush=True)
    return 0 if all(checks.values()) else 1


def part_main(a: argparse.Namespace, drive: Path, folder: Path, bundle_id: str, base: dict, report: dict) -> None:
    checks = report["checks"]
    # 2. MODE=main, killed once its first unit is committed, then resumed with the same command
    main_env = {**base, "MODE": "main", "DTYPE": "fp32", "STATE_DIR": str(a.work / "vm-main")}
    done = lambda: len(list((drive / "runs" / bundle_id).glob("main-fp32-*/done/*.json"))) >= 1  # noqa: E731
    code, secs = run(main_env, a.work / "main.log", kill_when=done)
    report["main_killed"] = {"exit": code, "seconds": round(secs, 1)}
    code, secs = run(main_env, a.work / "main.log")
    report["main_resumed"] = {"exit": code, "seconds": round(secs, 1)}
    runs = sorted((drive / "runs" / bundle_id).glob("main-fp32-*"))
    checks["killed_midway"] = report["main_killed"]["exit"] == -9
    checks["resumed_in_the_same_folder"] = len(runs) == 1
    run_dir = runs[0]
    outcome = json.loads((run_dir / "outcome.json").read_text())
    log = (run_dir / "log.txt").read_text()
    report["main_outcome"] = {k: outcome.get(k) for k in ("status", "reason", "hours", "preflight")}
    checks["main_complete"] = outcome["status"] == "complete" and code == 0
    checks["resume_found_the_golden_bit_identical"] = "bit-identical" in log
    checks["resume_scored_only_what_was_left"] = "units: 1 done" in log

    # 3. the Mac side: collect_scores, and the golden against the reference with §4's threshold
    rowmap = rowmap_for(folder)
    table = collect_scores(run_dir, folder, rowmap)
    lp = table[[c for c in table.columns if c.startswith("lp_")]].to_numpy()
    checks["collect_scores_accepts_the_run"] = len(table) == len(rowmap) and bool(np.isfinite(lp).all())
    golden = job.compare(job.read_scores(run_dir / "golden.parquet"),
                         job.read_scores(folder / "golden" / "reference.parquet"), "fp32")
    report["golden_on_the_mac"] = golden
    checks["golden_within_1e-3"] = golden["max"] <= job.GOLDEN_LIMIT["fp32"]


def part_dry(a: argparse.Namespace, drive: Path, bundle_id: str, base: dict, report: dict) -> None:
    checks = report["checks"]
    # 4. MODE=dry in three dtypes, ending with the reaper test against the stand-in
    with stand_in() as (addr, hits):
        dry_env = {**base, "MODE": "dry", "STATE_DIR": str(a.work / "vm-dry"), "TBE_RUNTIME_ADDR": addr,
                   "REAPER_EVERY_S": "1", "SWEEP_START": a.sweep_start, "SWEEP_MAX": a.sweep_max,
                   "SWEEP_MIN_S": a.sweep_min_s}
        code, secs = run(dry_env, a.work / "dry.log")
        report["dry"] = {"exit": code, "seconds": round(secs, 1), "unassign_requests": list(hits)}
    [dry_dir] = sorted((drive / "runs" / bundle_id).glob("dry-*"))
    dry = json.loads((dry_dir / "dry.json").read_text())
    dry_outcome = json.loads((dry_dir / "outcome.json").read_text())
    report["dry_outcome"] = {k: dry_outcome.get(k) for k in ("status", "reaper_test", "dtype_errors", "checks_failed")}
    report["dry_summary"] = str(dry_dir / "summary.md")
    checks["dry_complete"] = dry_outcome["status"] == "complete" and not dry_outcome.get("dtype_errors")
    checks["dry_golden_passes_every_dtype"] = all(e.get("golden_pass") for e in dry["dtypes"].values())
    checks["reaper_released_through_the_stand_in"] = (dry_outcome.get("reaper_test") == "passed"
                                                      and hits == ["/unassign"])


if __name__ == "__main__":
    sys.exit(main())
