"""DatedGPT-instruct scoring job for Google Colab (docs/colab.md §3–§7).

One self-contained file: `colab exec -f job.py --env KEY=VALUE …` sends it as one cell (colab.md A27), and the
web-UI fallback runs the same file. It uses only the standard library and packages preinstalled on the Colab
image (§3). TARGET=local runs it on the Mac against a folder that stands in for Drive (stage 0, §4); pytest
imports it without running anything (colab/tests/).

Settings, through `--env` on Colab or the environment locally:
  BUNDLE_ID          required: the bundle folder under bundles/ (§2)
  MODE               main (default) | dry, the measurement session (§4)
  DTYPE              MODE=main, required: fp32 | bf16 | fp16 (§3)
  DTYPES_DRY         MODE=dry: the dtypes to measure, default fp32,bf16,fp16
  DRY                MODE=main: the measurement run to read dry.json from, as <bundle_id>/dry-<session>;
                     required on Colab, with the four limits below (§4)
  BATCH_TOKENS       batch size in tokens (rows × longest prompt); default dry.json's choice, else 8192; frozen
                     for a whole run (§5)
  RERUN=1            a new run folder from zero, even if a complete run exists (§5). Leave it out to resume.
  KEEP_ON_FAIL_MIN   minutes to keep the runtime after a failure, default 0 (§6, §7)
  DROP_MAX_FRACTION  fp16 only: prompts with a value that is not finite are left out (ADR-010); the run stops once
                     they exceed this share of the bundle's requests, default 0.001
  KEEP_AFTER_MIN     minutes to keep the runtime after success, for the next step in the same session, default 0:
                     the cell waits for the go file that launch's next step uploads, and releases the runtime
                     itself when none comes (§6)
  TARGET             colab (default) | local
  DRIVE_ROOT         colab: the folder in My Drive, default datedgpt-scoring; local: the folder standing in for it
  STATE_DIR          VM-disk folder for the session id, heartbeat, run files and weights; colab default /content
  WEIGHTS_DIR        local only: holds datedgpt-<year>-instruct/ with config.json and model.safetensors
  DEVICE             colab default cuda; local default mps if available, else cpu
  GPU                expected GPU name on Colab, default "RTX PRO 6000" (G4)
  SESSION_START, SESSION_HOURS, CU_BALANCE, CU_RATE   the gate's and guard's limits (§4, §5): all four or none
  STALL_MIN, DRAIN_MIN, MIN_FREE_GB                   defaults 15, 5, 5 (§6, R6)
  SWEEP_START, SWEEP_MAX, SWEEP_MIN_S                 the batch-size sweep: 8192, 1048576 tokens, 20 s (§4)
  TBE_RUNTIME_ADDR   the runtime-management address, set by Colab; locally a stand-in. Without it, no reaper.
  REAPER_STALE_MIN, REAPER_EVERY_S, REAPER_TEST_S     defaults 20 min, 10 s, 60 s (§7)
  LOG_EVERY_S        log.txt goes to Drive at most this often while the job makes progress, default 120 (§6)

Sections follow the doc: helpers · IO (DriveIO) · §3 environment and engine · §4 preflight, measurement session,
gate · §5 main run · §6 verification and shutdown · §7 the reaper · main.
"""
from __future__ import annotations

import os

# Read by huggingface_hub when it is imported and by cuBLAS when CUDA starts, so set before either (§3, §6).
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import gc
import hashlib
import json
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, TypeVar

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

T = TypeVar("T")

# ScoreRow and unit rows, as pipeline/scoring.py defines them on the Mac (colab/tests check that they are equal).
SCORE_SCHEMA = pa.schema([("prompt_key", pa.int64()), ("cand_logprob", pa.list_(pa.float32())),
                          ("top_id", pa.list_(pa.int32())), ("top_logprob", pa.list_(pa.float32()))])
UNIT_SCHEMA = pa.schema([("prompt_key", pa.int64()), ("input_ids", pa.list_(pa.int32())),
                         ("n_tokens", pa.int32())])
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
DTYPES_DRY = ("fp32", "bf16", "fp16")  # MODE=dry measures these unless DTYPES_DRY names others
DROP_MAX_FRACTION = 0.001  # ADR-010: the share of a bundle's requests fp16 may leave out
GOLDEN_LIMIT = {"fp32": 1e-3, "bf16": 0.1, "fp16": 0.1}  # §4: candidate log-prob in fp32, probability otherwise
LAYOUT_LIMIT = {"fp32": 1e-3}  # §4: in bf16 and fp16 the layout difference is recorded, not checked
WEIGHT_BYTES = 2_690_871_976  # model.safetensors of every vintage (A19)
WEIGHT_SWITCH_S = 120.0  # fetch and load per vintage, for the guard when there is no dry.json (§4)
RATE_A3 = 8.71  # G4 compute units per hour, third-party table (A3); used only when CU_RATE is not given
MEMORY_LIMIT = 0.8  # §4: the sweep stops once peak GPU memory passes 80 %
SWEEP_GAIN = 1.05  # §4: ... or once doubling the batch gains under 5 % in tokens/s
CHOOSE_WITHIN = 0.95  # §4: the smallest batch size within 5 % of the best is kept
REPO = "datedgpt/datedgpt-{}-instruct"
FOLDER_MIME = "application/vnd.google-apps.folder"
DRIVE_SCOPE = "https://www.googleapis.com/auth/drive"


class StopRun(Exception):
    """A planned stop (§6): the guard, a stall, a changed golden, a complete run that already exists."""


class BundleError(ValueError):
    """The bundle does not match its manifest (§2)."""


class DriveError(RuntimeError):
    """A Drive operation that could not be confirmed (R7)."""


class EnvError(RuntimeError):
    """The runtime is not the one asked for (§3)."""


class ScoreError(ValueError):
    """An output failed score_unit's checks, so it was not written (§6)."""


# ---------------------------------------------------------------------------------------------------- helpers

def utc_stamp(t: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if t is None else t, timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def utc_iso(t: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if t is None else t, timezone.utc).isoformat(timespec="seconds")


def _epoch(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return datetime.fromisoformat(text).timestamp()


def file_hashes(path: Path) -> tuple[str, str]:
    """-> (md5, sha256) of a file, in one pass."""
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            md5.update(block)
            sha.update(block)
    return md5.hexdigest(), sha.hexdigest()


def sha256_file(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            sha.update(block)
    return sha.hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    """Write under a temporary name, fsync, rename: a reader sees the old file or the whole new one (R6)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_table_atomic(table: pa.Table, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp)
    with open(tmp, "rb+") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


_NOT_TRANSIENT = (TypeError, AttributeError, NameError, KeyError, IndexError, AssertionError, ImportError,
                  NotImplementedError)


def _status(e: BaseException) -> int | None:
    status = getattr(getattr(e, "response", None), "status_code", None)
    if status is None:
        status = getattr(getattr(e, "resp", None), "status", None)
    return None if status is None else int(status)


def is_transient(e: BaseException) -> bool:
    """Worth retrying: anything but a programming error or an HTTP 4xx other than 429."""
    if isinstance(e, _NOT_TRANSIENT):
        return False
    status = _status(e)
    return status is None or status == 429 or status >= 500


def retry(fn: Callable[[], T], what: str, log: Callable[[str], None], tries: int = 5, first: float = 5.0,
          cap: float = 120.0) -> T:
    delay = first
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:
            if attempt == tries or not is_transient(e):
                raise
            log(f"{what}: {type(e).__name__}: {e}; retry {attempt}/{tries - 1} in {delay:.0f} s")
            time.sleep(delay)
            delay = min(delay * 2, cap)
    raise AssertionError("unreachable")


@dataclass(frozen=True)
class Limits:
    session_start: float  # epoch seconds: when `colab new` returned
    session_hours: float  # the plan's limit (A2)
    cu_balance: float  # compute units at session_start, from `colab usage` (A21)
    cu_rate: float  # compute units per hour, from `colab usage`


@dataclass(frozen=True)
class Config:
    bundle_id: str
    mode: str  # main | dry
    dtype: str | None  # MODE=main
    dtypes: tuple[str, ...]  # MODE=dry: the dtypes measured; MODE=main: (dtype,)
    dry: str | None  # MODE=main: the measurement run whose dry.json fixes the batch size and the gate's rates
    target: str
    drive_root: str
    state_dir: Path
    weights_dir: Path | None
    device: str
    gpu: str
    batch_tokens: int | None  # None: dry.json's choice, else 8192
    rerun: bool
    keep_min: float
    keep_after_min: float
    drop_max_fraction: float
    stall_s: float
    drain_s: float
    min_free_gb: float
    limits: Limits | None
    sweep_start: int
    sweep_max: int
    sweep_min_s: float
    reaper_addr: str | None
    reaper_stale_s: float
    reaper_every_s: float
    reaper_test_s: float
    log_every_s: float

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Config:
        def get(key: str, default: str | None = None) -> str:
            value = str(env.get(key, "")).strip()
            if value:
                return value
            if default is None:
                raise ValueError(f"{key} is required")
            return default

        target = get("TARGET", "colab")
        if target not in ("colab", "local"):
            raise ValueError(f"TARGET={target!r}: colab or local")
        local = target == "local"
        mode = get("MODE", "main")
        if mode not in ("main", "dry"):
            raise ValueError(f"MODE={mode!r}: main or dry")
        if mode == "main":
            dtype = get("DTYPE")
            dtypes: tuple[str, ...] = (dtype,)
        else:
            dtype = None
            dtypes = tuple(d.strip() for d in get("DTYPES_DRY", ",".join(DTYPES_DRY)).split(",") if d.strip())
        if not dtypes or any(d not in DTYPES for d in dtypes):
            raise ValueError(f"dtype {dtypes!r}: each one of {', '.join(DTYPES)}")
        names = ("SESSION_START", "SESSION_HOURS", "CU_BALANCE", "CU_RATE")
        given = [str(env.get(k, "")).strip() for k in names]
        if any(given) and not all(given):
            raise ValueError(f"set all of {', '.join(names)}, or none")
        limits = (Limits(_epoch(given[0]), float(given[1]), float(given[2]), float(given[3]))
                  if all(given) else None)
        dry = get("DRY", "") or None
        if mode == "main" and not local and (dry is None or limits is None):
            raise ValueError(f"MODE=main on Colab needs DRY=<bundle_id>/dry-<session> and {', '.join(names)} (§4)")
        batch = get("BATCH_TOKENS", "")
        device = "cuda" if not local else ("mps" if torch.backends.mps.is_available() else "cpu")
        return cls(bundle_id=get("BUNDLE_ID"), mode=mode, dtype=dtype, dtypes=dtypes, dry=dry, target=target,
                   drive_root=get("DRIVE_ROOT", None if local else "datedgpt-scoring"),
                   state_dir=Path(get("STATE_DIR", None if local else "/content")),
                   weights_dir=Path(get("WEIGHTS_DIR")) if local else None,
                   device=get("DEVICE", device), gpu=get("GPU", "RTX PRO 6000"),
                   batch_tokens=int(batch) if batch else None, rerun=get("RERUN", "0") == "1",
                   keep_min=float(get("KEEP_ON_FAIL_MIN", "0")), keep_after_min=float(get("KEEP_AFTER_MIN", "0")),
                   drop_max_fraction=float(get("DROP_MAX_FRACTION", f"{DROP_MAX_FRACTION:g}")),
                   stall_s=60 * float(get("STALL_MIN", "15")),
                   drain_s=60 * float(get("DRAIN_MIN", "5")), min_free_gb=float(get("MIN_FREE_GB", "5")),
                   limits=limits, sweep_start=int(get("SWEEP_START", "8192")),
                   sweep_max=int(get("SWEEP_MAX", str(2**20))), sweep_min_s=float(get("SWEEP_MIN_S", "20")),
                   reaper_addr=get("TBE_RUNTIME_ADDR", "") or None,
                   reaper_stale_s=60 * float(get("REAPER_STALE_MIN", "20")),
                   reaper_every_s=float(get("REAPER_EVERY_S", "10")), reaper_test_s=float(get("REAPER_TEST_S", "60")),
                   log_every_s=float(get("LOG_EVERY_S", "120")))


class Log:
    """Timestamped lines to stdout and, once a run is open, to its log.txt (uploaded after each unit, §5)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._path: Path | None = None
        self._held: list[str] = []

    def __call__(self, msg: str) -> None:
        line = f"{utc_iso()} {msg}"
        with self._lock:
            print(line, flush=True)
            if self._path is None:
                self._held.append(line)
            else:
                with open(self._path, "a") as f:
                    f.write(line + "\n")

    def attach(self, path: Path) -> None:
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a") as f:
                f.writelines(line + "\n" for line in self._held)
            self._held.clear()
            self._path = path


class Progress:
    """Counts of work done. The watchdog stops a job none of whose counts moved for STALL_MIN (§6); every bump
    also refreshes the heartbeat that the reaper reads (§7), at most every 10 s."""

    def __init__(self, beat: Callable[[], None]) -> None:
        self.counts: dict[str, int] = {}
        self._beat = beat
        self._last = time.monotonic()
        self._beat_at = 0.0
        self._lock = threading.Lock()

    def bump(self, what: str, n: int = 1) -> None:
        now = time.monotonic()
        with self._lock:
            self.counts[what] = self.counts.get(what, 0) + n
            self._last = now
            due = now - self._beat_at >= 10
            if due:
                self._beat_at = now
        if due:
            self._beat()

    def idle_s(self) -> float:
        with self._lock:
            return time.monotonic() - self._last

    def moved_at(self) -> float:
        with self._lock:
            return self._last


def heartbeat(state_dir: Path, run_id: str, keep_until: float = 0.0, release: bool = False) -> None:
    """state_dir/.heartbeat, for the reaper (§7): a job is alive while its heartbeat is under REAPER_STALE_MIN old.
    keep_until holds the runtime after a failure (KEEP_ON_FAIL_MIN); release asks the reaper to act now."""
    data = {"time": time.time(), "run_id": run_id, "keep_until": keep_until, "release": release}
    atomic_write(state_dir / ".heartbeat", json.dumps(data).encode())


class GrowthWatch:
    """While a step reports nothing itself (a weight download), bump progress whenever files under `path` grow."""

    def __init__(self, path: Path, progress: Progress, every: float = 20.0) -> None:
        self.path, self.progress, self.every = path, progress, every
        self._halt = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="growth-watch", daemon=True)

    def _size(self) -> int:
        total = 0
        for root, _, files in os.walk(self.path):
            for name in files:
                try:
                    total += os.lstat(os.path.join(root, name)).st_size
                except OSError:
                    pass
        return total

    def _loop(self) -> None:
        last = -1
        while not self._halt.wait(self.every):
            size = self._size()
            if size > last:
                self.progress.bump("download")
                last = size

    def __enter__(self) -> GrowthWatch:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._halt.set()


# --------------------------------------------------------------------------------------------- IO: DriveIO

@dataclass(frozen=True)
class FileMeta:
    name: str
    size: int
    md5: str | None
    sha256: str | None  # Drive reports it only "when available" (A29)
    modified: float
    is_dir: bool = False
    id: str | None = None  # ApiDrive's file id: kept in memory, never written out (R9)


def _parts(path: str) -> tuple[str, ...]:
    parts = tuple(p for p in path.split("/") if p)
    if any(p in (".", "..") or p.startswith(".") for p in parts):
        raise DriveError(f"bad Drive path {path!r}")
    return parts


class DriveIO:
    """Files under the Drive root (My Drive/datedgpt-scoring), found by path, never by an id in code (R9).
    put() returns only once the stored file's md5 equals the local file's (R7)."""

    tmp: Path

    def check(self) -> None:
        raise NotImplementedError

    def ls(self, folder: str) -> list[FileMeta]:
        """Live entries directly in `folder`; [] if it does not exist."""
        raise NotImplementedError

    def find(self, path: str) -> list[FileMeta]:
        """Live files at `path`: Drive allows several with one name (A33)."""
        raise NotImplementedError

    def get(self, path: str, dst: Path) -> FileMeta:
        """Download the one live file at `path`; its md5 must equal Drive's."""
        raise NotImplementedError

    def put(self, src: Path, path: str) -> FileMeta:
        """Trash live files at `path`, upload, and require Drive's md5 to equal the local one."""
        raise NotImplementedError

    def trash(self, path: str) -> int:
        """Move every live file at `path` to the trash (restorable for 30 days, A33). -> how many."""
        raise NotImplementedError

    def trash_file(self, folder: str, meta: FileMeta) -> None:
        raise NotImplementedError

    def get_bytes(self, path: str) -> bytes:
        self.tmp.mkdir(parents=True, exist_ok=True)
        dst = self.tmp / f"get-{uuid.uuid4().hex}"
        try:
            self.get(path, dst)
            return dst.read_bytes()
        finally:
            dst.unlink(missing_ok=True)

    def put_bytes(self, data: bytes, path: str) -> FileMeta:
        self.tmp.mkdir(parents=True, exist_ok=True)
        src = self.tmp / f"put-{uuid.uuid4().hex}"
        try:
            src.write_bytes(data)
            return self.put(src, path)
        finally:
            src.unlink(missing_ok=True)


class LocalDrive(DriveIO):
    """TARGET=local: a folder stands in for the Drive root. Checksums are computed here, as Drive reports them;
    trashed files go to <root>/.trash/."""

    def __init__(self, root: Path, tmp: Path) -> None:
        self.root, self.tmp = Path(root), Path(tmp)

    def _p(self, path: str) -> Path:
        return self.root.joinpath(*_parts(path))

    @staticmethod
    def _meta(p: Path) -> FileMeta:
        st = p.stat()
        if p.is_dir():
            return FileMeta(p.name, 0, None, None, st.st_mtime, is_dir=True)
        md5, sha = file_hashes(p)
        return FileMeta(p.name, st.st_size, md5, sha, st.st_mtime)

    def check(self) -> None:
        if not self.root.is_dir():
            raise DriveError(f"{self.root} does not exist")

    def ls(self, folder: str) -> list[FileMeta]:
        d = self.root.joinpath(*_parts(folder))
        if not d.is_dir():
            return []
        return [self._meta(c) for c in sorted(d.iterdir()) if not c.name.startswith(".")]

    def find(self, path: str) -> list[FileMeta]:
        p = self._p(path)
        return [self._meta(p)] if p.is_file() else []

    def get(self, path: str, dst: Path) -> FileMeta:
        src = self._p(path)
        if not src.is_file():
            raise DriveError(f"{path}: no such file")
        meta = self._meta(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        shutil.copyfile(src, part)
        if file_hashes(part)[0] != meta.md5:
            part.unlink(missing_ok=True)
            raise DriveError(f"{path}: md5 differs after download")
        os.replace(part, dst)
        return meta

    def put(self, src: Path, path: str) -> FileMeta:
        p = self._p(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.trash(path)
        part = p.with_name(f".{p.name}.{uuid.uuid4().hex[:8]}.part")
        shutil.copyfile(src, part)
        os.replace(part, p)
        meta = self._meta(p)
        if meta.md5 != file_hashes(src)[0]:
            raise DriveError(f"{path}: stored md5 differs from the local file")
        return meta

    def trash(self, path: str) -> int:
        p = self._p(path)
        if not p.is_file():
            return 0
        dest = self.root / ".trash" / f"{utc_stamp()}-{uuid.uuid4().hex[:8]}" / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(p, dest)
        return 1

    def trash_file(self, folder: str, meta: FileMeta) -> None:
        self.trash(f"{folder}/{meta.name}")


def _rfc3339(text: str | None) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp() if text else 0.0


class ApiDrive(DriveIO):
    """The Drive API (§1, R7), through a transport that makes the calls. Paths are resolved folder by folder
    under the root; folder ids are cached in memory only (R9). Of two folders with one name, the older is used,
    so every caller picks the same one."""

    def __init__(self, transport: GoogleTransport, root_name: str, tmp: Path) -> None:
        self.t, self.root_name, self.tmp = transport, root_name, Path(tmp)
        self._folders: dict[tuple[str, ...], str] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _meta(f: dict) -> FileMeta:
        return FileMeta(name=f["name"], size=int(f.get("size") or 0), md5=f.get("md5Checksum"),
                        sha256=f.get("sha256Checksum"), modified=_rfc3339(f.get("modifiedTime")),
                        is_dir=f.get("mimeType") == FOLDER_MIME, id=f["id"])

    @staticmethod
    def _oldest_folder(entries: list[dict]) -> str | None:
        folders = sorted((f for f in entries if f.get("mimeType") == FOLDER_MIME),
                         key=lambda f: (f.get("createdTime") or "", f["id"]))
        return folders[0]["id"] if folders else None

    def _folder(self, parts: tuple[str, ...], create: bool) -> str | None:
        with self._lock:
            if parts in self._folders:
                return self._folders[parts]
            if not parts:
                fid = self._oldest_folder(self.t.children("root", self.root_name))
                if fid is None:
                    raise DriveError(f"My Drive/{self.root_name} does not exist")
            else:
                parent = self._folder(parts[:-1], create)
                if parent is None:
                    return None
                fid = self._oldest_folder(self.t.children(parent, parts[-1]))
                if fid is None:
                    if not create:
                        return None
                    fid = self.t.create_folder(parent, parts[-1])
            self._folders[parts] = fid
            return fid

    def check(self) -> None:
        self._folder((), create=False)

    def ls(self, folder: str) -> list[FileMeta]:
        fid = self._folder(_parts(folder), create=False)
        return [] if fid is None else [self._meta(f) for f in self.t.children(fid)]

    def find(self, path: str) -> list[FileMeta]:
        parts = _parts(path)
        fid = self._folder(parts[:-1], create=False)
        if fid is None:
            return []
        return [self._meta(f) for f in self.t.children(fid, parts[-1]) if f.get("mimeType") != FOLDER_MIME]

    def get(self, path: str, dst: Path) -> FileMeta:
        files = self.find(path)
        if len(files) != 1:
            raise DriveError(f"{path}: {len(files)} live files, expected 1")
        meta = files[0]
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        self.t.download(meta.id, part)
        if file_hashes(part)[0] != meta.md5:
            part.unlink(missing_ok=True)
            raise DriveError(f"{path}: md5 differs after download")
        os.replace(part, dst)
        return meta

    def put(self, src: Path, path: str) -> FileMeta:
        parts = _parts(path)
        parent = self._folder(parts[:-1], create=True)
        md5 = file_hashes(src)[0]
        for _ in range(3):
            for f in self.t.children(parent, parts[-1]):
                if f.get("mimeType") != FOLDER_MIME:
                    self.t.set_trashed(f["id"])
            meta = self._meta(self.t.upload(parent, parts[-1], src))
            if meta.md5 == md5:
                return meta
            self.t.set_trashed(meta.id)
        raise DriveError(f"{path}: Drive's md5 differed from the local file in 3 uploads")

    def trash(self, path: str) -> int:
        files = self.find(path)
        for f in files:
            self.t.set_trashed(f.id)
        return len(files)

    def trash_file(self, folder: str, meta: FileMeta) -> None:
        self.t.set_trashed(meta.id)


class GoogleTransport:
    """The only code that calls the Drive API, with googleapiclient as preinstalled on Colab (A29) and the
    Application Default Credentials that `colab auth` sets up (A30). Every request has a socket timeout.
    googleapiclient retries HTTP 403 rate limits, 429 and 5xx with backoff (num_retries); dropped connections and
    timeouts are retried here. httplib2 is not thread-safe, and the committer uploads while the main thread
    downloads, so every request runs on its own thread's connection."""

    FIELDS = "id,name,mimeType,size,md5Checksum,sha256Checksum,modifiedTime,createdTime"

    def __init__(self, timeout_s: float = 60.0, retries: int = 6) -> None:
        import google.auth
        import httplib2
        from googleapiclient.discovery import build

        self._creds, _ = google.auth.default(scopes=[DRIVE_SCOPE])
        self._timeout, self._local, self.retries = timeout_s, threading.local(), retries
        self._errors: tuple[type[BaseException], ...] = (OSError, httplib2.HttpLib2Error)
        self.svc = build("drive", "v3", http=self._http(), cache_discovery=False)

    def _http(self):
        """This thread's authorized connection, built by googleapiclient's build_http(): a plain httplib2.Http
        treats HTTP 308 as a redirect, but Drive answers 308 between the chunks of a resumable upload (A39)."""
        http = getattr(self._local, "http", None)
        if http is None:
            import google_auth_httplib2
            from googleapiclient.http import build_http

            base = build_http()
            base.timeout = self._timeout
            http = google_auth_httplib2.AuthorizedHttp(self._creds, http=base)
            self._local.http = http
        return http

    def _on_this_thread(self, request):
        request.http = self._http()
        return request

    def _do(self, fn: Callable[[], T]) -> T:
        delay = 2.0
        for attempt in range(self.retries):
            try:
                return fn()
            except self._errors:
                if attempt == self.retries - 1:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 60.0)
        raise AssertionError("unreachable")

    def _execute(self, request) -> dict:
        request = self._on_this_thread(request)
        return self._do(lambda: request.execute(num_retries=self.retries))

    @staticmethod
    def _quote(name: str) -> str:
        return name.replace("\\", "\\\\").replace("'", "\\'")

    def children(self, parent: str, name: str | None = None) -> list[dict]:
        q = f"'{parent}' in parents and trashed = false"
        if name is not None:
            q += f" and name = '{self._quote(name)}'"
        out: list[dict] = []
        token = None
        while True:
            resp = self._execute(self.svc.files().list(q=q, spaces="drive", pageSize=1000, pageToken=token,
                                                       fields=f"nextPageToken, files({self.FIELDS})"))
            out += resp.get("files", [])
            token = resp.get("nextPageToken")
            if not token:
                return out

    def create_folder(self, parent: str, name: str) -> str:
        body = {"name": name, "mimeType": FOLDER_MIME, "parents": [parent]}
        return self._execute(self.svc.files().create(body=body, fields="id"))["id"]

    def upload(self, parent: str, name: str, src: Path) -> dict:
        from googleapiclient.http import MediaFileUpload

        resumable = src.stat().st_size > 5 * 2**20  # simple upload up to 5 MB, resumable above (A29)
        media = MediaFileUpload(str(src), mimetype="application/octet-stream", resumable=resumable,
                                chunksize=8 * 2**20)
        request = self.svc.files().create(body={"name": name, "parents": [parent]}, media_body=media,
                                          fields=self.FIELDS)
        if not resumable:
            resp = self._execute(request)
        else:
            request, resp = self._on_this_thread(request), None
            while resp is None:
                _, resp = self._do(lambda: request.next_chunk(num_retries=self.retries))
        if not resp.get("md5Checksum"):  # read the metadata again if the create reply lacks it
            resp = self._execute(self.svc.files().get(fileId=resp["id"], fields=self.FIELDS))
        return resp

    def download(self, file_id: str, dst: Path) -> None:
        from googleapiclient.http import MediaIoBaseDownload

        request = self._on_this_thread(self.svc.files().get_media(fileId=file_id))
        with open(dst, "wb") as fh:
            downloader = MediaIoBaseDownload(fh, request, chunksize=32 * 2**20)
            done = False
            while not done:
                _, done = self._do(lambda: downloader.next_chunk(num_retries=self.retries))

    def set_trashed(self, file_id: str) -> None:
        self._execute(self.svc.files().update(fileId=file_id, body={"trashed": True}, fields="id"))


def make_drive(cfg: Config) -> DriveIO:
    tmp = cfg.state_dir / "tmp"
    if cfg.target == "local":
        return LocalDrive(Path(cfg.drive_root), tmp)
    return ApiDrive(GoogleTransport(), cfg.drive_root, tmp)


# --------------------------------------------------------------------- §3 environment and inference engine

@dataclass(frozen=True)
class Manifest:
    data: dict
    bundle_id: str

    def path(self, rel: str) -> str:
        return f"bundles/{self.bundle_id}/{rel}"

    def unit(self, uid: str) -> dict:
        return self.data["units"][uid]

    def units(self) -> list[str]:
        return sorted(self.data["units"], key=lambda u: (self.unit(u)["vintage"], u))

    @property
    def golden_vintage(self) -> int:
        return int(self.data["golden"]["vintage"])

    def vintages(self) -> list[int]:
        """The golden vintage first, since the preflight needs its model (§4); then the rest, ascending."""
        rest = {int(u["vintage"]) for u in self.data["units"].values()} - {self.golden_vintage}
        return [self.golden_vintage, *sorted(rest)]

    @property
    def cand_ids(self) -> list[int]:
        return [int(c["id"]) for c in self.data["spec"]["candidates"]]

    @property
    def top_k(self) -> int:
        return int(self.data["spec"]["top_k"])

    @property
    def vocab(self) -> int:
        return int(self.data["spec"]["vocab_size"])


def versions() -> dict[str, str | None]:
    from importlib import metadata

    out: dict[str, str | None] = {}
    for name in ("torch", "transformers", "safetensors", "huggingface_hub", "hf-xet", "numpy", "pyarrow",
                 "google-api-python-client"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def numerics_flags() -> dict:
    matmul = torch.backends.cuda.matmul
    return {"float32_matmul_precision": torch.get_float32_matmul_precision(),
            "bf16_reduced_precision_reduction": getattr(matmul, "allow_bf16_reduced_precision_reduction", None),
            "fp16_reduced_precision_reduction": getattr(matmul, "allow_fp16_reduced_precision_reduction", None),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def env_check(cfg: Config, log: Log) -> dict:
    """Before any GPU work (§3). Raises on: no CUDA, a GPU other than the one asked for, free disk below what a
    vintage needs, Hugging Face unreachable. Drive credentials were checked by DriveIO.check() just before.
    -> run.json["env"]: GPU, SM count, CUDA, Python, package versions, numerics flags, free disk."""
    report: dict = {"python": sys.version.split()[0], "packages": versions(), "device": cfg.device,
                    "cuda_initialized_before_job": bool(torch.cuda.is_available() and torch.cuda.is_initialized())}
    if cfg.device == "cuda":
        if not torch.cuda.is_available():
            raise EnvError("no CUDA device")
        props = torch.cuda.get_device_properties(0)
        report["gpu"] = {"name": props.name, "capability": f"{props.major}.{props.minor}",
                         "sms": props.multi_processor_count, "memory_gb": round(props.total_memory / 1e9, 1),
                         "cuda": torch.version.cuda}
        if cfg.target == "colab" and cfg.gpu.lower() not in props.name.lower():
            raise EnvError(f"the GPU is {props.name}, not {cfg.gpu}")
    elif cfg.device == "mps" and not torch.backends.mps.is_available():
        raise EnvError("no MPS device")
    report["free_disk_gb"] = round(free_gb(cfg.state_dir), 1)
    need = WEIGHT_BYTES / 1e9 + cfg.min_free_gb
    if report["free_disk_gb"] < need:
        raise EnvError(f"{report['free_disk_gb']} GB free on the VM disk, {need:.1f} GB needed (R6)")
    if cfg.target == "colab":
        from huggingface_hub import HfApi

        try:
            retry(lambda: HfApi().model_info(REPO.format(2013), timeout=30), "Hugging Face", log, tries=3)
        except Exception as e:
            raise EnvError(f"Hugging Face is unreachable: {e}") from e
    report["numerics"] = numerics_flags()
    log(f"env: {report.get('gpu', {}).get('name', cfg.device)}, torch {report['packages']['torch']}, "
        f"transformers {report['packages']['transformers']}, {report['free_disk_gb']} GB free")
    return report


def stage(cfg: Config, drive: DriveIO, log: Log) -> Manifest:
    """The manifest's sha256 must start with BUNDLE_ID, and every unit and golden file must be on Drive, matching
    the manifest wherever Drive reports a sha256 (§2, §3). The sha256 is checked again after each download."""
    data = drive.get_bytes(f"bundles/{cfg.bundle_id}/manifest.json")
    if hashlib.sha256(data).hexdigest()[:16] != cfg.bundle_id:
        raise BundleError(f"manifest.json does not hash to BUNDLE_ID={cfg.bundle_id}")
    m = Manifest(json.loads(data), cfg.bundle_id)
    want = {f"units/{uid}.parquet": m.unit(uid)["sha256"] for uid in m.units()}
    want["golden/inputs.parquet"] = m.data["golden"]["inputs_sha256"]
    want["golden/reference.parquet"] = m.data["golden"]["reference_sha256"]
    for rel, sha in want.items():
        files = drive.find(m.path(rel))
        if len(files) != 1:
            raise BundleError(f"{rel}: {len(files)} files on Drive, expected 1 (upload not finished?)")
        if files[0].sha256 is not None and files[0].sha256 != sha:
            raise BundleError(f"{rel}: Drive's sha256 differs from the manifest")
    log(f"stage: bundle {cfg.bundle_id}, {len(m.data['units'])} units, all on Drive")
    return m


def fetch_weights(cfg: Config, m: Manifest, vintage: int, progress: Progress, log: Log) -> Path:
    """config.json and model.safetensors of one vintage at its pinned revision, into STATE_DIR/weights/<vintage>;
    the sha256 must equal the pin (A19). Locally the files are linked from WEIGHTS_DIR, so deleting the folder
    afterwards (R6) never touches the originals."""
    pin = m.data["vintages"][str(vintage)]
    dst = cfg.state_dir / "weights" / str(vintage)
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    free, need = free_gb(cfg.state_dir), WEIGHT_BYTES / 1e9 + cfg.min_free_gb
    if free < need:
        raise StopRun(f"disk: {free:.1f} GB free, {need:.1f} GB needed for vintage {vintage} (R6)")
    t0 = time.time()
    if cfg.target == "local":
        src = cfg.weights_dir / f"datedgpt-{vintage}-instruct"
        for name in ("config.json", "model.safetensors"):
            if not (src / name).is_file():
                raise EnvError(f"{src / name} does not exist")
            (dst / name).symlink_to((src / name).resolve())
    else:
        from huggingface_hub import hf_hub_download

        with GrowthWatch(dst, progress):
            for name in ("config.json", "model.safetensors"):
                retry(lambda: hf_hub_download(pin["repository"], name, revision=pin["revision"], local_dir=dst),
                      f"download {vintage}/{name}", log)
    if sha256_file(dst / "model.safetensors") != pin["model_safetensors_sha256"]:
        raise BundleError(f"vintage {vintage}: model.safetensors differs from its pinned sha256 (A19)")
    progress.bump("weights")
    log(f"weights {vintage}: ready in {time.time() - t0:.0f} s")
    return dst


def load_model(path: Path, dtype: str, device: str) -> torch.nn.Module:
    """No TF32 in fp32 (§3); in bf16 and fp16 the GEMM reduction settings stay at PyTorch's defaults and are
    recorded by numerics_flags()."""
    from transformers import AutoModelForCausalLM

    torch.set_float32_matmul_precision("highest")
    model = AutoModelForCausalLM.from_pretrained(str(path), dtype=DTYPES[dtype], attn_implementation="sdpa")
    return model.to(device).eval()


def score_batch(model: torch.nn.Module, seqs: list[np.ndarray], cand: torch.Tensor, k: int,
                device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The spike's math (§3, verified-facts.md §4): right-pad, run the decoder, take the hidden state at each
    row's last real position, apply lm_head, log-softmax in fp32 over the full vocabulary.
    -> cand_logprob [B, C], top ids [B, k], top log-probabilities [B, k]."""
    lens = np.fromiter((len(s) for s in seqs), np.int64, len(seqs))
    ids = np.zeros((len(seqs), int(lens.max())), np.int64)
    mask = np.zeros_like(ids)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = s
        mask[i, :len(s)] = 1
    with torch.inference_mode():
        out = model.model(input_ids=torch.from_numpy(ids).to(device),
                          attention_mask=torch.from_numpy(mask).to(device), use_cache=False)
        rows = torch.arange(len(seqs), device=device)
        hidden = out.last_hidden_state[rows, torch.from_numpy(lens - 1).to(device)]
        logprob = torch.log_softmax(model.lm_head(hidden).float(), dim=-1)
        top = torch.topk(logprob, k, dim=-1)
        return (logprob.index_select(1, cand).cpu().numpy(), top.indices.to(torch.int32).cpu().numpy(),
                top.values.cpu().numpy())


# ------------------------------------------------------------------------------------ rows and score arrays

@dataclass
class UnitRows:
    keys: np.ndarray
    offs: np.ndarray
    vals: np.ndarray
    n_tokens: np.ndarray

    def __len__(self) -> int:
        return len(self.keys)

    def seq(self, i: int) -> np.ndarray:
        return self.vals[self.offs[i]:self.offs[i + 1]]


def read_unit(path: Path) -> UnitRows:
    t = pq.read_table(path)
    if not t.schema.equals(UNIT_SCHEMA):
        raise BundleError(f"{path.name}: schema {t.schema}")
    ids = t["input_ids"].combine_chunks()
    return UnitRows(t["prompt_key"].to_numpy(), ids.offsets.to_numpy().astype(np.int64), ids.values.to_numpy(),
                    t["n_tokens"].to_numpy())


@dataclass
class Scores:
    keys: np.ndarray
    cand: np.ndarray  # [rows, C] float32
    top_id: np.ndarray  # [rows, k] int32
    top_lp: np.ndarray  # [rows, k] float32

    def table(self) -> pa.Table:
        def lists(m: np.ndarray, typ: pa.DataType) -> pa.ListArray:
            offsets = np.arange(0, m.size + 1, max(m.shape[1], 1), dtype=np.int32)
            return pa.ListArray.from_arrays(pa.array(offsets), pa.array(m.ravel(), typ))
        return pa.Table.from_arrays([pa.array(self.keys, pa.int64()), lists(self.cand, pa.float32()),
                                     lists(self.top_id, pa.int32()), lists(self.top_lp, pa.float32())],
                                    schema=SCORE_SCHEMA)

    def same_bits(self, other: Scores) -> bool:
        def bits(a: np.ndarray) -> np.ndarray:
            return np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
        return (np.array_equal(self.keys, other.keys) and np.array_equal(self.top_id, other.top_id)
                and np.array_equal(bits(self.cand), bits(other.cand))
                and np.array_equal(bits(self.top_lp), bits(other.top_lp)))


def _matrix(col: pa.ChunkedArray) -> np.ndarray:
    arr = col.combine_chunks()
    offs = arr.offsets.to_numpy()
    widths = np.diff(offs)
    if len(widths) and not (widths == widths[0]).all():
        raise ValueError("a list column has rows of different lengths")
    width = int(widths[0]) if len(widths) else 0
    return arr.values.to_numpy()[offs[0]:offs[-1]].reshape(len(widths), width)


def read_scores(path: Path) -> Scores:
    t = pq.read_table(path)
    if not t.schema.equals(SCORE_SCHEMA):
        raise ValueError(f"{path.name}: schema {t.schema} is not the ScoreRow schema")
    return Scores(t["prompt_key"].to_numpy(), _matrix(t["cand_logprob"]), _matrix(t["top_id"]),
                  _matrix(t["top_logprob"]))


def drop_non_finite(s: Scores) -> tuple[Scores, list[int]]:
    """ADR-010 (2026-12-06, user): in fp16, a prompt with a value that is not finite is left out and recorded, and
    the rest of its unit is written. Rows are independent in a batch, so the others are unaffected.
    -> (the finite rows in input order, the prompt_keys left out)."""
    bad = ~(np.isfinite(s.cand).all(axis=1) & np.isfinite(s.top_lp).all(axis=1))
    if not bad.any():
        return s, []
    keep = ~bad
    return Scores(s.keys[keep], s.cand[keep], s.top_id[keep], s.top_lp[keep]), [int(k) for k in s.keys[bad]]


def check_scores(s: Scores, vocab: int) -> None:
    """§6, before anything is written: every value finite, log-probabilities ≤ 0, the top k in descending order
    (ties allowed), ids inside the vocabulary."""
    bad = ~(np.isfinite(s.cand).all(axis=1) & np.isfinite(s.top_lp).all(axis=1))
    if bad.any():  # fp16 can overflow where bf16 cannot (§4): name the prompts, so the decision has its data
        raise ScoreError(f"a log-probability is not finite in {int(bad.sum())} of {len(bad)} rows; prompt_key "
                         f"{', '.join(str(int(k)) for k in s.keys[bad][:5])}{' …' if bad.sum() > 5 else ''}")
    if (s.cand > 0).any() or (s.top_lp > 0).any():
        raise ScoreError("a log-probability is above 0")
    if (np.diff(s.top_lp, axis=1) > 0).any():
        raise ScoreError("the top k are not in descending order")
    if (s.top_id < 0).any() or (s.top_id >= vocab).any():
        raise ScoreError("a top id is outside the vocabulary")


def cut_batches(n_tokens: np.ndarray, batch_tokens: int) -> list[tuple[int, int]]:
    """Frozen batches (§5): rows in file order; a new batch starts whenever rows × longest prompt would pass
    batch_tokens. A row longer than batch_tokens gets a batch of its own, so batch_tokens=1 means one prompt per
    batch. -> [(start, end)] row ranges."""
    out: list[tuple[int, int]] = []
    start, longest = 0, 0
    for i, n in enumerate(np.asarray(n_tokens).tolist()):
        wider = max(longest, n)
        if i > start and (i - start + 1) * wider > batch_tokens:
            out.append((start, i))
            start, longest = i, n
        else:
            longest = wider
    if len(n_tokens):
        out.append((start, len(n_tokens)))
    return out


def score_rows(run: Run, model: torch.nn.Module, rows: UnitRows, batch_tokens: int, cand: torch.Tensor,
               k: int, label: str) -> Scores:
    """Score every row in frozen batches; stops at the next batch once the stop flag is set (§6)."""
    n = len(rows)
    out = Scores(rows.keys, np.empty((n, len(cand)), np.float32), np.empty((n, k), np.int32),
                 np.empty((n, k), np.float32))
    batches = cut_batches(rows.n_tokens, batch_tokens)
    shown = time.monotonic()
    for b, (s, e) in enumerate(batches):
        if run.stop.is_set():
            raise StopRun(run.stop_reason or "stopped")
        c, i, lp = score_batch(model, [rows.seq(j) for j in range(s, e)], cand, k, run.cfg.device)
        out.cand[s:e], out.top_id[s:e], out.top_lp[s:e] = c, i, lp
        run.progress.bump("batches")
        if time.monotonic() - shown >= 20:  # within the CLI's idle-output limit (A23)
            print(f"{utc_iso()} {label}: batch {b + 1}/{len(batches)}", flush=True)
            shown = time.monotonic()
    return out


# -------------------------------------------------------- §4 preflight, measurement session (MODE=dry), gate

def compare(got: Scores, ref: Scores, dtype: str, per_prompt: bool = False) -> dict:
    """Per prompt, the largest difference in candidate log-probability (fp32) or probability (bf16, fp16), §4."""
    if not np.array_equal(got.keys, ref.keys):
        raise BundleError("the two score sets hold different rows")
    a, b = got.cand.astype(np.float64), ref.cand.astype(np.float64)
    diff = np.abs(a - b) if dtype == "fp32" else np.abs(np.exp(a) - np.exp(b))
    per = diff.max(axis=1) if len(diff) else np.zeros(0)
    q = np.quantile(per, [0.5, 0.9, 0.99]) if len(per) else np.zeros(3)
    out = {"metric": "logprob" if dtype == "fp32" else "prob", "rows": int(len(per)),
           "q50": float(q[0]), "q90": float(q[1]), "q99": float(q[2]),
           "max": float(per.max()) if len(per) else 0.0,
           "top1_agree": float(np.mean(got.top_id[:, 0] == ref.top_id[:, 0])) if len(per) else 1.0}
    if per_prompt:
        out["per_prompt"] = per.tolist()
    return out


def load_golden(run: Run, m: Manifest, drive: DriveIO) -> tuple[UnitRows, Scores]:
    """The golden unit's inputs and the Mac fp32 reference (§2), each checked against the manifest's sha256."""
    folder, paths = run.cfg.state_dir / "golden", {}
    for name, key in (("inputs", "inputs_sha256"), ("reference", "reference_sha256")):
        paths[name] = folder / f"{name}.parquet"
        drive.get(m.path(f"golden/{name}.parquet"), paths[name])
        if sha256_file(paths[name]) != m.data["golden"][key]:
            raise BundleError(f"golden/{name}.parquet differs from the manifest")
    rows, reference = read_unit(paths["inputs"]), read_scores(paths["reference"])
    if not np.array_equal(rows.keys, reference.keys):
        raise BundleError("golden/reference.parquet does not hold the inputs' rows in their order")
    return rows, reference


def concat_rows(parts: list[UnitRows]) -> UnitRows:
    n = np.concatenate([p.n_tokens for p in parts])
    vals = np.concatenate([p.vals[p.offs[0]:p.offs[-1]] for p in parts])
    return UnitRows(np.concatenate([p.keys for p in parts]), np.concatenate([[0], np.cumsum(n)]).astype(np.int64),
                    vals, n)


def load_vintage_rows(run: Run, m: Manifest, drive: DriveIO, vintage: int) -> UnitRows:
    """Every unit of one vintage, in order, so the longest prompts are included (§4's sweep)."""
    parts = []
    for uid in (u for u in m.units() if m.unit(u)["vintage"] == vintage):
        src = run.local / "inputs" / f"{uid}.parquet"
        drive.get(m.path(f"units/{uid}.parquet"), src)
        if sha256_file(src) != m.unit(uid)["sha256"]:
            raise BundleError(f"{uid}: downloaded file differs from the manifest's sha256")
        parts.append(read_unit(src))
        src.unlink()
    if not parts:
        raise BundleError(f"no unit of vintage {vintage} to measure on")
    return concat_rows(parts)


def preflight(run: Run, m: Manifest, model: torch.nn.Module, cand: torch.Tensor, drive: DriveIO) -> dict:
    """§4 for MODE=main: the golden unit at the run's batch size against the Mac fp32 reference, the same unit at
    one prompt per batch (layout), and, when the run already has a golden.parquet, a bit-for-bit match with it
    (§6). The first job of a run stores its golden as the run's golden.parquet. Raises StopRun."""
    cfg, log = run.cfg, run.log
    rows, reference = load_golden(run, m, drive)
    now = score_rows(run, model, rows, run.batch_tokens, cand, m.top_k, "golden")
    check_scores(now, m.vocab)
    one = score_rows(run, model, rows, 1, cand, m.top_k, "golden, one prompt per batch")
    result = {"golden": compare(now, reference, cfg.dtype), "layout": compare(now, one, cfg.dtype)}
    for what, r in result.items():
        log(f"{what}: max {r['max']:.3g} in candidate {r['metric']}, q99 {r['q99']:.3g}, "
            f"top-1 agreement {r['top1_agree']:.4f} over {r['rows']} prompts")
    if result["golden"]["max"] > GOLDEN_LIMIT[cfg.dtype]:
        raise StopRun(f"golden: max difference {result['golden']['max']:.3g} in candidate "
                      f"{result['golden']['metric']} exceeds {GOLDEN_LIMIT[cfg.dtype]} (§4)")
    if cfg.dtype in LAYOUT_LIMIT and result["layout"]["max"] > LAYOUT_LIMIT[cfg.dtype]:
        raise StopRun(f"layout: max difference {result['layout']['max']:.3g} exceeds {LAYOUT_LIMIT[cfg.dtype]} "
                      f"(§4)")
    local = run.local / "golden.parquet"
    write_table_atomic(now.table(), local)
    if drive.find(f"{run.remote}/golden.parquet"):
        before = run.local / "golden.before.parquet"
        drive.get(f"{run.remote}/golden.parquet", before)
        if not now.same_bits(read_scores(before)):
            raise StopRun("the golden unit no longer scores bit for bit as when this run began, so the numerics "
                          "changed; start a new run with RERUN=1 (§6)")
        result["resume"] = "golden bit-identical"
        log("golden: bit-identical to this run's golden.parquet, so the run resumes (§6)")
    else:
        drive.put(local, f"{run.remote}/golden.parquet")
    return result


def bit_reversed(n: int) -> list[int]:
    """0 … n-1 in bit-reversed order: every stretch of it spreads over the whole range."""
    width = max(1, (n - 1).bit_length())
    return sorted(range(n), key=lambda i: int(f"{i:0{width}b}"[::-1], 2))


def _is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def measure_point(run: Run, model: torch.nn.Module, rows: UnitRows, batch_tokens: int, cand: torch.Tensor,
                  k: int) -> dict:
    """One sweep point (§4): the batches of the measured rows in bit-reversed order, so every stretch mixes short
    and long prompts; a warm-up batch, then timed batches for at least SWEEP_MIN_S. -> tokens/s over real tokens
    (padding counts as cost) and peak GPU memory as a share of the total."""
    cfg = run.cfg
    batches = cut_batches(rows.n_tokens, batch_tokens)
    order = bit_reversed(len(batches))

    def one(i: int) -> int:
        s, e = batches[order[i % len(order)]]
        score_batch(model, [rows.seq(j) for j in range(s, e)], cand, k, cfg.device)
        run.progress.bump("sweep")
        if run.stop.is_set():
            raise StopRun(run.stop_reason or "stopped")
        return int(rows.n_tokens[s:e].sum())

    if cfg.device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    one(0)  # warm-up, not timed
    tokens, done, t0 = 0, 0, time.perf_counter()
    while time.perf_counter() - t0 < cfg.sweep_min_s:
        tokens += one(done)
        done += 1
    seconds = time.perf_counter() - t0
    mem = (torch.cuda.max_memory_allocated() / torch.cuda.get_device_properties(0).total_memory
           if cfg.device == "cuda" else None)
    return {"batch_tokens": batch_tokens, "tokens_per_s": tokens / seconds, "seconds": round(seconds, 2),
            "tokens": tokens, "batches": done, "mem_frac": None if mem is None else round(mem, 3)}


def choose_batch(points: list[dict]) -> dict | None:
    """§4: the smallest batch size within 5 % of the best tokens/s, among sizes under 80 % of GPU memory."""
    fits = [p for p in points if not p.get("oom") and (p.get("mem_frac") or 0.0) <= MEMORY_LIMIT]
    if not fits:
        return None
    best = max(p["tokens_per_s"] for p in fits)
    return min((p for p in fits if p["tokens_per_s"] >= CHOOSE_WITHIN * best), key=lambda p: p["batch_tokens"])


def sweep(run: Run, model: torch.nn.Module, rows: UnitRows, cand: torch.Tensor, k: int) -> dict:
    """§4: batch sizes from SWEEP_START, doubling up to SWEEP_MAX; stop once tokens/s gains under 5 % or peak
    memory passes 80 % (or memory runs out). -> the points and the chosen size with its tokens/s."""
    cfg, points, size = run.cfg, [], run.cfg.sweep_start
    while size <= cfg.sweep_max:
        try:
            point = measure_point(run, model, rows, size, cand, k)
        except StopRun:
            raise
        except Exception as e:
            if not _is_oom(e):
                raise
            points.append({"batch_tokens": size, "oom": True})
            free_device(cfg.device)
            break
        points.append(point)
        run.log(f"sweep: {size} tokens per batch, {point['tokens_per_s']:,.0f} tokens/s"
                + (f", {point['mem_frac']:.0%} of GPU memory" if point["mem_frac"] is not None else ""))
        earlier = [p for p in points[:-1] if not p.get("oom")]
        if (point["mem_frac"] or 0.0) > MEMORY_LIMIT or (
                earlier and point["tokens_per_s"] < earlier[-1]["tokens_per_s"] * SWEEP_GAIN):
            break
        size *= 2
    chosen = choose_batch(points)
    return {"points": points, "chosen": chosen["batch_tokens"] if chosen else None,
            "tokens_per_s": chosen["tokens_per_s"] if chosen else None}


def output_io(run: Run, m: Manifest, drive: DriveIO) -> dict:
    """§4: one output the size of the largest unit's, uploaded and checked by Drive's md5, then trashed."""
    rows = max(int(u["rows"]) for u in m.data["units"].values())
    rng = np.random.default_rng(0)
    fake = Scores(np.arange(rows, dtype=np.int64),
                  (-rng.exponential(10.0, (rows, len(m.cand_ids)))).astype(np.float32),
                  rng.integers(0, m.vocab, (rows, m.top_k), dtype=np.int32),
                  (-rng.exponential(5.0, (rows, m.top_k))).astype(np.float32))
    path = run.local / "io-test.parquet"
    write_table_atomic(fake.table(), path)
    t0 = time.time()
    drive.put(path, f"{run.remote}/io-test.parquet")
    upload_s = time.time() - t0
    drive.trash(f"{run.remote}/io-test.parquet")
    size = path.stat().st_size
    path.unlink()
    return {"upload_s": round(upload_s, 2), "upload_bytes": size, "upload_rows": rows}


def project(dry: dict, m: Manifest, dtype: str, now: float | None = None) -> dict:
    """§4: hours = tokens / tokens-per-second + setup + golden check + a download and load per vintage + an upload
    per unit; CU = hours × rate. With the gate's 1.2 margin, against a whole session and the balance left."""
    entry, io, lim = dry["dtypes"][dtype], dry["io"], dry["limits"]
    units = list(m.data["units"].values())
    tokens = sum(int(u["tokens"]) for u in units)
    vintages = len({int(u["vintage"]) for u in units} | {m.golden_vintage})
    scoring_h = tokens / entry["sweep"]["tokens_per_s"] / 3600
    fixed_h = (dry["setup_s"] + entry["golden_s"] + vintages * (io["weights_s"] + io["load_s"][dtype])
               + len(units) * io["upload_s"]) / 3600
    hours, rate = scoring_h + fixed_h, dry["rate_cu_per_h"]
    out = {"batch_tokens": entry["sweep"]["chosen"], "tokens": tokens, "scoring_h": round(scoring_h, 3),
           "fixed_h": round(fixed_h, 3), "hours": round(hours, 3), "cu": round(hours * rate, 2),
           "fits_session": hours * 1.2 <= (lim["session_hours"] if lim else 12.0), "fits_balance": None}
    if lim:
        spent = ((time.time() if now is None else now) - lim["session_start"]) / 3600 * lim["cu_rate"]
        out["fits_balance"] = hours * rate * 1.2 <= lim["cu_balance"] - spent
    return out


def dry_run(run: Run, m: Manifest, drive: DriveIO, env: dict, setup_s: float) -> dict:
    """MODE=dry (§4): per dtype the golden check, the layout check, the batch-size sweep and the repeat check;
    the weight and output IO; free disk after each step; the projection. Writes dry.json, summary.md and
    golden-<dtype>.parquet. No score from it enters the study. A dtype that fails is recorded, not fatal."""
    cfg, log, lim = run.cfg, run.log, run.cfg.limits
    dry: dict = {"format": 1, "run_id": run.run_id, "bundle_id": m.bundle_id, "created": utc_iso(), "env": env,
                 "limits": asdict(lim) if lim else None, "rate_cu_per_h": lim.cu_rate if lim else RATE_A3,
                 "rate_source": "colab usage" if lim else "A3, a third-party table",
                 "layout_batch_tokens": cfg.sweep_start, "setup_s": round(setup_s, 1),
                 "io": {"load_s": {}}, "disk": [], "dtypes": {}}

    def disk(step: str) -> None:
        dry["disk"].append({"step": step, "free_gb": round(free_gb(cfg.state_dir), 2)})

    disk("start")
    t0 = time.time()
    weights = fetch_weights(cfg, m, m.golden_vintage, run.progress, log)
    dry["io"].update(weights_vintage=m.golden_vintage, weights_s=round(time.time() - t0, 1))
    disk("weights fetched")
    rows, reference = load_golden(run, m, drive)
    measured = load_vintage_rows(run, m, drive, m.golden_vintage)
    dry.update(golden_rows=len(rows), sweep_vintage=m.golden_vintage, sweep_rows=len(measured),
               sweep_tokens=int(measured.n_tokens.sum()))
    for dtype in cfg.dtypes:
        entry: dict = {}
        dry["dtypes"][dtype] = entry
        model = None
        try:
            t0 = time.time()
            model = load_model(weights, dtype, cfg.device)
            dry["io"]["load_s"][dtype] = round(time.time() - t0, 1)
            cand = torch.tensor(m.cand_ids, device=cfg.device)
            t0 = time.time()
            golden = score_rows(run, model, rows, cfg.sweep_start, cand, m.top_k, f"golden {dtype}")
            check_scores(golden, m.vocab)
            one = score_rows(run, model, rows, 1, cand, m.top_k, f"layout {dtype}")
            entry["golden_s"] = round(time.time() - t0, 1)
            entry["golden"] = compare(golden, reference, dtype, per_prompt=True)
            entry["layout"] = compare(golden, one, dtype, per_prompt=True)
            entry["golden_pass"] = entry["golden"]["max"] <= GOLDEN_LIMIT[dtype]
            entry["layout_pass"] = entry["layout"]["max"] <= LAYOUT_LIMIT[dtype] if dtype in LAYOUT_LIMIT else None
            entry["sweep"] = sweep(run, model, measured, cand, m.top_k)
            if entry["sweep"]["chosen"] is None:
                raise RuntimeError("no batch size fits in GPU memory")
            first = score_rows(run, model, rows, entry["sweep"]["chosen"], cand, m.top_k, f"repeat {dtype}")
            second = score_rows(run, model, rows, entry["sweep"]["chosen"], cand, m.top_k, f"repeat {dtype}")
            entry["repeat_bit_identical"] = first.same_bits(second)
            local = run.local / f"golden-{dtype}.parquet"
            write_table_atomic(first.table(), local)
            drive.put(local, f"{run.remote}/golden-{dtype}.parquet")
            log(f"dry {dtype}: golden max {entry['golden']['max']:.3g}, layout max {entry['layout']['max']:.3g}, "
                f"{entry['sweep']['chosen']} tokens per batch at {entry['sweep']['tokens_per_s']:,.0f} tokens/s, "
                f"repeat {'bit-identical' if entry['repeat_bit_identical'] else 'differs'}")
        except StopRun:
            raise
        except Exception as e:
            entry["error"] = f"{type(e).__name__}: {e}"
            log(f"dry {dtype}: {entry['error']}")
        finally:
            model = None
            free_device(cfg.device)
            disk(f"after {dtype}")
    shutil.rmtree(weights, ignore_errors=True)
    clean_hf_cache(cfg)
    disk("weights deleted")
    dry["io"].update(output_io(run, m, drive))
    disk("output test")
    dry["projection"] = {d: project(dry, m, d) for d, e in dry["dtypes"].items() if e.get("sweep", {}).get("chosen")}
    data = json.dumps(dry, indent=1).encode()
    drive.put_bytes(data, f"{run.remote}/dry.json")
    drive.put_bytes(summarize(json.loads(data)).encode(), f"{run.remote}/summary.md")
    return dry


def summarize(dry: dict) -> str:
    """summary.md (§4): the measured data first, then the projection per dtype. It states no preference between
    dtypes: ADR-010 is decided from it. On the Mac: summarize(json.loads(Path("dry.json").read_text()))."""
    env, io = dry.get("env") or {}, dry["io"]
    gpu, pkgs, dtypes = env.get("gpu") or {}, env.get("packages") or {}, list(dry["dtypes"])

    def row(*cells: object) -> str:
        return "| " + " | ".join(str(c) for c in cells) + " |"

    def rule(n: int) -> str:
        return row(*["---"] * n)

    def yes(flag: bool | None) -> str:
        return "—" if flag is None else ("yes" if flag else "**no**")

    hardware = gpu.get("name") or env.get("device", "?")
    if gpu:
        hardware += f", {gpu['sms']} SMs, {gpu['memory_gb']} GB, CUDA {gpu['cuda']}"
    out = [f"# Measurement session `{dry['run_id']}`", "",
           f"- Bundle `{dry['bundle_id']}`, measured {dry['created']}.",
           f"- {hardware}; torch {pkgs.get('torch')}, transformers {pkgs.get('transformers')}.",
           f"- Compute-unit rate {dry['rate_cu_per_h']} CU/h ({dry['rate_source']}).",
           "- No score from this session enters the study (colab.md §4).", ""]
    for key, title, against in (
            ("golden", "Golden unit against the Mac fp32 reference", "one prompt per forward pass on the Mac"),
            ("layout", "Batch layout", "the same prompts at one prompt per batch")):
        limits = GOLDEN_LIMIT if key == "golden" else LAYOUT_LIMIT
        out += [f"## {title}", "",
                f"{dry['golden_rows']:,} prompts in batches of {dry['layout_batch_tokens']:,} tokens, against "
                f"{against}. Largest difference per prompt: in candidate log-probability for fp32, in candidate "
                f"probability for bf16 and fp16.", "",
                row("dtype", "metric", "q50", "q90", "q99", "max", "threshold", "passes", "top-1 agreement"), rule(9)]
        for d in dtypes:
            e = dry["dtypes"][d]
            if key not in e:
                out.append(row(d, f"not measured: {e.get('error', '?')}", "", "", "", "", "", "", ""))
                continue
            r = e[key]
            out.append(row(d, r["metric"], f"{r['q50']:.3g}", f"{r['q90']:.3g}", f"{r['q99']:.3g}", f"{r['max']:.3g}",
                           limits.get(d, "recorded only"), yes(e.get(f"{key}_pass")), f"{r['top1_agree']:.4f}"))
        out.append("")
    out += ["## Repeatability", "", "The golden unit scored twice at the chosen batch size, compared bit for bit. "
            "Where the two differ, a crash cannot resume in the same session (§6).", "",
            row("dtype", "bit-identical", "same-session resume"), rule(3)]
    for d in dtypes:
        rep = dry["dtypes"][d].get("repeat_bit_identical")
        out.append(row(d, yes(rep).replace("**", ""), "—" if rep is None else ("allowed" if rep else "off")))
    sizes = sorted({p["batch_tokens"] for d in dtypes for p in dry["dtypes"][d].get("sweep", {}).get("points", [])})
    out += ["", "## Batch-size sweep", "",
            f"Tokens per second over real tokens, on {dry['sweep_rows']:,} prompts ({dry['sweep_tokens']:,} tokens) "
            f"of vintage {dry['sweep_vintage']}; peak GPU memory as a share of the total in brackets. ← marks the "
            f"chosen size: the smallest within 5 % of the best, under 80 % of memory (§4).", "",
            row("tokens per batch", *dtypes), rule(1 + len(dtypes))]
    for size in sizes:
        cells = []
        for d in dtypes:
            sw = dry["dtypes"][d].get("sweep", {})
            p = next((p for p in sw.get("points", []) if p["batch_tokens"] == size), None)
            if p is None or p.get("oom"):
                cells.append("" if p is None else "out of memory")
                continue
            text = f"{p['tokens_per_s']:,.0f}"
            if p.get("mem_frac") is not None:
                text += f" ({p['mem_frac']:.0%})"
            cells.append(text + (" ←" if size == sw.get("chosen") else ""))
        out.append(row(f"{size:,}", *cells))
    loads = ", ".join(f"{d} {s} s" for d, s in io["load_s"].items())
    out += ["", "## IO", "",
            f"- Vintage {io['weights_vintage']} weights: fetched and checked in {io['weights_s']} s; loaded in {loads}.",
            f"- One output of {io['upload_rows']:,} rows ({io['upload_bytes'] / 1e6:.1f} MB): uploaded and checked "
            f"by Drive's md5 in {io['upload_s']} s.",
            f"- Setup (environment check and staging): {dry['setup_s']} s.", "",
            "## Free disk", "", row("after", "GB"), rule(2), *(row(x["step"], x["free_gb"]) for x in dry["disk"]), "",
            f"## Projection for bundle `{dry['bundle_id']}`", "",
            "hours = tokens / tokens per second + fixed costs (setup, the golden check, a download and load per "
            "vintage, an upload per unit); CU = hours × rate. The gate passes when hours × 1.2 fit the session "
            "and CU × 1.2 fit the balance (§4).", "",
            row("dtype", "tokens per batch", "tokens", "scoring h", "fixed h", "total h", "CU", "fits a session",
                "fits the balance"), rule(9)]
    for d, p in dry.get("projection", {}).items():
        out.append(row(d, f"{p['batch_tokens']:,}", f"{p['tokens']:,}", f"{p['scoring_h']:.2f}", f"{p['fixed_h']:.2f}",
                       f"{p['hours']:.2f}", f"{p['cu']:.1f}", yes(p["fits_session"]), yes(p["fits_balance"])))
    out += ["", "This summary states no preference between dtypes; ADR-010 is decided from it."]
    return "\n".join(out) + "\n"


def read_dry(cfg: Config, drive: DriveIO, env: dict, log: Log) -> dict:
    """dry.json of the run named by DRY (§4). It may come from an earlier bundle: tokens/s depends on the GPU, the
    dtype and the batch size, and the guard re-measures it from the first unit on."""
    dry = json.loads(drive.get_bytes(f"runs/{cfg.dry}/dry.json"))
    sweep_entry = dry.get("dtypes", {}).get(cfg.dtype, {}).get("sweep") or {}
    if not sweep_entry.get("chosen"):
        raise StopRun(f"DRY={cfg.dry}: dry.json holds no measured batch size for {cfg.dtype} (§4)")
    then, now = ((dry.get("env") or {}).get("gpu") or {}).get("name"), (env.get("gpu") or {}).get("name")
    if then != now:
        log(f"note: dry.json was measured on {then}; this runtime has {now}")
    log(f"dry.json from {cfg.dry}: {cfg.dtype} at {sweep_entry['chosen']} tokens per batch, "
        f"{sweep_entry['tokens_per_s']:,.0f} tokens/s")
    return dry


def dry_rate(dry: dict, dtype: str, batch_tokens: int) -> float:
    sw = dry["dtypes"][dtype]["sweep"]
    point = next((p for p in sw["points"] if p["batch_tokens"] == batch_tokens and not p.get("oom")), None)
    return point["tokens_per_s"] if point else sw["tokens_per_s"]


def dry_io(dry: dict | None, dtype: str) -> dict | None:
    if dry is None:
        return None
    return {"weights_s": dry["io"]["weights_s"], "load_s": dry["io"]["load_s"][dtype],
            "upload_s": dry["io"]["upload_s"]}


def remaining_hours(m: Manifest, units: list[str], current_vintage: int | None, tokens_per_s: float,
                    io: dict | None) -> float:
    """§4's formula for the units left: tokens / tokens-per-second, plus a download and load per vintage not yet
    loaded and an upload per unit; without dry.json, WEIGHT_SWITCH_S per vintage and no upload time."""
    tokens = sum(int(m.unit(u)["tokens"]) for u in units)
    vintages = len({int(m.unit(u)["vintage"]) for u in units} - {current_vintage})
    weight_s = io["weights_s"] + io["load_s"] if io else WEIGHT_SWITCH_S
    upload_s = io["upload_s"] if io else 0.0
    return (tokens / tokens_per_s + vintages * weight_s + len(units) * upload_s) / 3600


def check_fits(limits: Limits | None, hours: float, what: str) -> None:
    """§4: hours × 1.2 within the session time left, and CU × 1.2 within the balance left. Raises StopRun."""
    if limits is None:
        return
    elapsed_h = (time.time() - limits.session_start) / 3600
    left_h = limits.session_hours - elapsed_h
    cu_left = limits.cu_balance - elapsed_h * limits.cu_rate
    if hours * 1.2 > left_h:
        raise StopRun(f"{what}: {hours:.2f} h of work × 1.2 exceeds the {left_h:.2f} h left in the session (§4)")
    if hours * limits.cu_rate * 1.2 > cu_left:
        raise StopRun(f"{what}: {hours * limits.cu_rate:.1f} CU of work × 1.2 exceeds the {cu_left:.1f} CU left "
                      f"(§4)")


def gate(run: Run, m: Manifest, order: list[str], dry: dict | None) -> None:
    """§4, before the first unit: the rest at dry.json's rate must fit with the 1.2 margin. The guard repeats the
    test after every unit at the measured rate, so a first unit slower than dry.json stops the run there."""
    cfg = run.cfg
    if dry is None or cfg.limits is None:
        run.log("gate: skipped, without dry.json or limits (allowed on the Mac only)")
        return
    hours = remaining_hours(m, order, None, dry_rate(dry, cfg.dtype, run.batch_tokens), dry_io(dry, cfg.dtype))
    check_fits(cfg.limits, hours, "gate")
    run.log(f"gate: {hours:.2f} h and {hours * cfg.limits.cu_rate:.1f} CU of work fit with the 1.2 margin (§4)")


# ------------------------------------------------------------------------------------------- §5 main run

@dataclass(eq=False)
class Run:
    cfg: Config
    run_id: str
    session: str
    local: Path
    log: Log
    resumed: bool
    started: float = field(default_factory=time.time)
    stop: threading.Event = field(default_factory=threading.Event)
    stop_reason: str = ""
    batch_tokens: int = 0  # frozen for the run: BATCH_TOKENS, else dry.json's choice, else 8192 (§4, §5)
    committer: Committer | None = None
    preflight: dict | None = None
    dry: dict | None = None  # MODE=dry: the report written to dry.json
    reaper_pid: int | None = None
    dropped: int = 0  # MODE=main, fp16: prompts left out in this run folder so far, for the guard (ADR-010)
    log_lock: threading.Lock = field(default_factory=threading.Lock)  # one writer of log.txt on Drive at a time
    finished: threading.Event = field(default_factory=threading.Event)
    progress: Progress = field(init=False)
    _finishing: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.progress = Progress(self.beat)

    @property
    def remote(self) -> str:
        return f"runs/{self.run_id}"

    def beat(self, keep_until: float = 0.0) -> None:
        try:
            heartbeat(self.cfg.state_dir, self.run_id, keep_until)
        except OSError as e:
            print(f"heartbeat: {e}", flush=True)

    def claim_finish(self) -> bool:
        with self._lock:
            if self._finishing:
                return False
            self._finishing = True
            return True


def boot_id() -> str:
    p = Path("/proc/sys/kernel/random/boot_id")
    return p.read_text().strip() if p.exists() else "no-boot-id"


def session_id(cfg: Config) -> str:
    """The UTC start time of the first job on this VM, kept on the VM disk with the kernel's boot id (§5). A new
    VM, a new boot or RERUN=1 gives a new one, and so a new run folder."""
    path, boot = cfg.state_dir / ".session_id", boot_id()
    try:
        held = json.loads(path.read_text())
    except (OSError, ValueError):
        held = {}
    if not cfg.rerun and held.get("boot_id") == boot and held.get("session"):
        return held["session"]
    session = utc_stamp()
    while session == held.get("session"):  # two sessions within one second: only in tests
        time.sleep(0.2)
        session = utc_stamp()
    atomic_write(path, json.dumps({"session": session, "boot_id": boot}).encode())
    return session


def open_run(cfg: Config, drive: DriveIO, log: Log) -> Run:
    """The run folder runs/<bundle_id>/main-<dtype>-<session>/ or dry-<session>/ (§5): found again by the same
    session, so the same command resumes; a new session gets a new folder. Starts the reaper (§7)."""
    session = session_id(cfg)
    name = f"main-{cfg.dtype}-{session}" if cfg.mode == "main" else f"dry-{session}"
    run_id = f"{cfg.bundle_id}/{name}"
    local = cfg.state_dir / "runs" / run_id
    (local / "scores").mkdir(parents=True, exist_ok=True)
    log.attach(local / "log.txt")
    run = Run(cfg, run_id, session, local, log, resumed=bool(drive.find(f"runs/{run_id}/run.json")))
    log(f"run {run_id}: {'resumed' if run.resumed else 'new'}")
    run.reaper_pid = start_reaper(cfg, run_id, log)
    return run


def write_settings(run: Run, env: dict, drive: DriveIO) -> None:
    """run.json on the first job of a run; on a resume of MODE=main, the settings that fix the scores must be
    unchanged. A measurement session simply measures again."""
    cfg = run.cfg
    settings = {"bundle_id": cfg.bundle_id, "mode": cfg.mode, "dtype": cfg.dtype, "dtypes": list(cfg.dtypes),
                "batch_tokens": run.batch_tokens, "dry": cfg.dry, "device": cfg.device, "target": cfg.target,
                "session": run.session, "run_id": run.run_id, "started": utc_iso(run.started),
                "limits": asdict(cfg.limits) if cfg.limits else None, "env": env}
    if not run.resumed or cfg.mode == "dry":
        drive.put_bytes(json.dumps(settings, indent=1, sort_keys=True).encode(), f"{run.remote}/run.json")
        return
    before = json.loads(drive.get_bytes(f"{run.remote}/run.json"))
    for key in ("bundle_id", "mode", "dtype", "batch_tokens", "device"):
        if before[key] != settings[key]:
            raise StopRun(f"{key} is {settings[key]!r}, but this run began with {before[key]!r}; "
                          f"start a new run with RERUN=1 (§5)")
    if before.get("env", {}).get("packages") != env.get("packages"):
        run.log(f"note: package versions differ from run.json: {before.get('env', {}).get('packages')}")


def refuse_if_complete(run: Run, drive: DriveIO) -> None:
    """MODE=main does not score a bundle and dtype again once a complete run of them exists, unless RERUN=1 (§5)."""
    cfg = run.cfg
    if cfg.rerun:
        return
    mine, prefix = run.run_id.rsplit("/", 1)[1], f"{cfg.mode}-{cfg.dtype}-"
    for entry in drive.ls(f"runs/{cfg.bundle_id}"):
        if not entry.is_dir or not entry.name.startswith(prefix) or entry.name == mine:
            continue
        path = f"runs/{cfg.bundle_id}/{entry.name}/outcome.json"
        if drive.find(path) and json.loads(drive.get_bytes(path)).get("status") == "complete":
            raise StopRun(f"a complete run of this bundle and dtype exists ({entry.name}); set RERUN=1 to score "
                          f"it again (§5)")


def pending_units(run: Run, m: Manifest, drive: DriveIO) -> list[str]:
    """Manifest order minus units with a done marker in this run folder. A finished local output without a
    marker goes to the Committer, unscored; unfinished writes (*.tmp) are deleted (§5)."""
    done = {f.name[:-5] for f in drive.ls(f"{run.remote}/done") if f.name.endswith(".json")}
    handed = set()
    for p in sorted((run.local / "scores").iterdir()):
        uid = p.name[:-len(".parquet")] if p.name.endswith(".parquet") else None
        if p.name.endswith(".tmp"):
            p.unlink()
        elif uid in done:
            p.unlink()
            p.with_name(f"{uid}.info.json").unlink(missing_ok=True)
        elif uid in m.data["units"]:
            info_path = p.with_name(f"{uid}.info.json")
            info = (json.loads(info_path.read_text()) if info_path.exists()
                    else {"rows": m.unit(uid)["rows"], "tokens": m.unit(uid)["tokens"], "seconds": None,
                          "dropped": []})
            try:
                ok = pq.read_metadata(p).num_rows == m.unit(uid)["rows"] - len(info.get("dropped", []))
            except Exception:
                ok = False
            if not ok:
                p.unlink()
                continue
            run.committer.submit(uid, p, info)
            run.dropped += len(info.get("dropped", []))
            handed.add(uid)
    for uid in sorted(done):  # dropped prompts of units committed earlier in this run folder count too
        if uid in m.data["units"]:
            run.dropped += len(json.loads(drive.get_bytes(f"{run.remote}/done/{uid}.json")).get("dropped", []))
    todo = [u for u in m.units() if u not in done and u not in handed]
    run.log(f"units: {len(done)} done, {len(handed)} finished locally and handed to the committer, "
            f"{len(todo)} to score")
    return todo


def score_unit(run: Run, m: Manifest, model: torch.nn.Module, uid: str, cand: torch.Tensor,
               drive: DriveIO) -> tuple[Path, dict]:
    """Input through Drive, sha256 == manifest; frozen batches; checks before writing (§6); the output is
    written as .tmp, fsynced and renamed (R6). -> (local output, its counts and seconds)."""
    cfg, unit = run.cfg, m.unit(uid)
    if free_gb(cfg.state_dir) < cfg.min_free_gb:
        raise StopRun(f"disk: below {cfg.min_free_gb} GB free before {uid} (R6)")
    src = run.local / "inputs" / f"{uid}.parquet"
    drive.get(m.path(f"units/{uid}.parquet"), src)
    if sha256_file(src) != unit["sha256"]:
        raise BundleError(f"{uid}: downloaded file differs from the manifest's sha256")
    rows = read_unit(src)
    if len(rows) != unit["rows"]:
        raise BundleError(f"{uid}: {len(rows)} rows, the manifest says {unit['rows']}")
    t0 = time.time()
    scores = score_rows(run, model, rows, run.batch_tokens, cand, m.top_k, uid)
    dropped: list[int] = []
    if cfg.dtype == "fp16":  # elsewhere a value that is not finite means a bug, and check_scores stops the run
        scores, dropped = drop_non_finite(scores)
        if dropped:
            run.log(f"{uid}: left out {len(dropped)} prompts with a value that is not finite in fp16 (ADR-010): "
                    f"prompt_key {', '.join(map(str, dropped[:10]))}{' …' if len(dropped) > 10 else ''}")
    try:
        check_scores(scores, m.vocab)
    except ScoreError as e:
        raise ScoreError(f"{uid}: {e}") from None
    out = run.local / "scores" / f"{uid}.parquet"
    # rows: the unit's input rows, as in the manifest; the file holds rows − len(dropped), in input order
    info = {"rows": len(rows), "tokens": int(unit["tokens"]), "seconds": round(time.time() - t0, 1),
            "dropped": dropped}
    atomic_write(out.with_name(f"{uid}.info.json"), json.dumps(info).encode())
    write_table_atomic(scores.table(), out)
    src.unlink()
    run.log(f"scored {uid}: {info['rows']} rows, {info['tokens']} tokens in {info['seconds']} s")
    return out, info


class CommitError(RuntimeError):
    """An output could not be committed to Drive (R7)."""


class Committer:
    """One background thread (§5): upload to Drive and require its md5 to equal the local file's, then the done
    marker, then delete the local file (R7). Scoring waits while `limit` outputs are unconfirmed (R6)."""

    def __init__(self, drive: DriveIO, run: Run, limit: int = 2) -> None:
        self.drive, self.run, self.limit = drive, run, limit
        self._q: queue.Queue = queue.Queue()
        self._cv = threading.Condition()
        self.pending = 0
        self.error: BaseException | None = None
        self._thread = threading.Thread(target=self._work, name="committer", daemon=True)
        self._thread.start()

    def submit(self, uid: str, path: Path, info: dict) -> None:
        with self._cv:
            while self.pending >= self.limit and self.error is None:
                if self.run.stop.is_set():
                    raise StopRun(self.run.stop_reason or "stopped")
                self._cv.wait(timeout=5)
                self.run.beat()
            if self.error is not None:
                raise CommitError(f"an earlier commit failed: {self.error!r}") from self.error
            self.pending += 1
        self._q.put((uid, path, info))

    def _work(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            try:
                if self.error is None:
                    self._commit(*item)
            except BaseException as e:
                self.error = e
                self.run.log(f"commit {item[0]} failed: {e!r}")
            finally:
                with self._cv:
                    self.pending -= 1
                    self._cv.notify_all()

    def _commit(self, uid: str, path: Path, info: dict) -> None:
        md5, sha = file_hashes(path)
        t0 = time.time()
        self.drive.put(path, f"{self.run.remote}/scores/{uid}.parquet")
        marker = {**info, "unit": uid, "md5": md5, "sha256": sha, "bytes": path.stat().st_size,
                  "upload_seconds": round(time.time() - t0, 1), "committed": utc_iso()}
        self.drive.put_bytes(json.dumps(marker, indent=1, sort_keys=True).encode(),
                             f"{self.run.remote}/done/{uid}.json")
        path.unlink()
        path.with_name(f"{uid}.info.json").unlink(missing_ok=True)
        self.run.progress.bump("committed")
        self.run.log(f"committed {uid}")

    def drain(self, timeout: float | None = None, honor_stop: bool = True) -> None:
        """Wait until every output is committed; raises CommitError on a failed commit or after `timeout`."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cv:
            while self.pending > 0 and self.error is None:
                if honor_stop and self.run.stop.is_set():
                    raise StopRun(self.run.stop_reason or "stopped")
                if deadline is not None and time.monotonic() >= deadline:
                    raise CommitError(f"{self.pending} outputs still uncommitted after {timeout:.0f} s")
                self._cv.wait(timeout=1)
                self.run.beat()
        if self.error is not None:
            raise CommitError(f"a commit failed: {self.error!r}") from self.error

    def close(self) -> None:
        self._q.put(None)


def guard(run: Run, m: Manifest, left: list[str], current_vintage: int, tokens_per_s: float,
          dry: dict | None) -> None:
    """§5, after each unit: StopRun if free disk is below the threshold (R6), or if the units left, at the rate
    measured in this run, no longer fit the session time or the compute-unit balance with the 1.2 margin (§4)."""
    cfg = run.cfg
    free = free_gb(cfg.state_dir)
    if free < cfg.min_free_gb:
        raise StopRun(f"disk: {free:.1f} GB free, below {cfg.min_free_gb} GB (R6)")
    if cfg.limits is None or tokens_per_s <= 0:
        return
    check_fits(cfg.limits, remaining_hours(m, left, current_vintage, tokens_per_s, dry_io(dry, cfg.dtype)), "guard")


# ------------------------------------------------------------------------ §6 verification and auto-shutdown

def verify(remote: str, m: Manifest, drive: DriveIO, log: Log) -> dict:
    """§6, from Drive metadata only: per manifest unit exactly one done marker whose counts equal the manifest,
    and a live scores file with the marker's md5. Other live files of that name are trashed (A33), so the Mac
    finds one file per unit. -> {"status": "complete" | "incomplete", per-unit table, totals}."""
    markers: dict[str, int] = {}
    for f in drive.ls(f"{remote}/done"):
        if f.name.endswith(".json"):
            markers[f.name[:-5]] = markers.get(f.name[:-5], 0) + 1
    scores: dict[str, list[FileMeta]] = {}
    for f in drive.ls(f"{remote}/scores"):
        scores.setdefault(f.name, []).append(f)
    table: dict[str, dict] = {}
    for uid in m.units():
        unit = m.unit(uid)
        row: dict = {"rows": unit["rows"], "tokens": unit["tokens"], "problem": None}
        table[uid] = row
        if markers.get(uid, 0) != 1:
            row["problem"] = f"{markers.get(uid, 0)} done markers"
            continue
        marker = json.loads(drive.get_bytes(f"{remote}/done/{uid}.json"))
        files = scores.get(f"{uid}.parquet", [])
        keep = [f for f in files if f.md5 == marker["md5"]]
        row["dropped"] = [int(k) for k in marker.get("dropped", [])]
        if (marker["rows"], marker["tokens"]) != (unit["rows"], unit["tokens"]) or len(row["dropped"]) > unit["rows"]:
            row["problem"] = "the marker's counts differ from the manifest"
        elif not keep:
            row["problem"] = "no scores file with the marker's md5"
        else:
            for f in files:
                if f is not keep[0]:
                    drive.trash_file(f"{remote}/scores", f)
                    log(f"verify: trashed a second scores/{uid}.parquet")
    bad = [uid for uid, row in table.items() if row["problem"]]
    for uid in bad:
        log(f"verify: {uid}: {table[uid]['problem']}")
    dropped = {uid: row.pop("dropped") for uid, row in table.items() if row.get("dropped")}
    for row in table.values():
        row.pop("dropped", None)
    return {"status": "incomplete" if bad else "complete", "units": table,
            "rows": sum(r["rows"] for r in table.values()), "tokens": sum(r["tokens"] for r in table.values()),
            "dropped": sum(len(k) for k in dropped.values()), "dropped_keys": dropped}


def unassign(log: Log) -> None:
    """runtime.unassign() POSTs to the runtime-management service (A9); tried 3 times."""
    for attempt in range(1, 4):
        try:
            from google.colab import runtime

            log("unassigning the runtime")
            runtime.unassign()
            return
        except Exception as e:
            log(f"unassign, attempt {attempt}: {e!r}")
            time.sleep(10)
    log("unassign failed 3 times: the reaper (§7) or the Mac backstop (§6) releases the runtime")


def verify_dry(run: Run, drive: DriveIO, log: Log) -> dict:
    """§6 for MODE=dry: every report file is in the run folder (put() confirmed each by Drive's md5). A dtype whose
    golden or layout check failed, or that could not be measured, is listed; the measurement is still complete."""
    measured = [d for d, e in run.dry["dtypes"].items() if "repeat_bit_identical" in e]
    need = ["run.json", "dry.json", "summary.md", *(f"golden-{d}.parquet" for d in measured)]
    missing = [name for name in need if len(drive.find(f"{run.remote}/{name}")) != 1]
    for name in missing:
        log(f"verify: {name} missing")
    return {"status": "incomplete" if missing else "complete", "missing": missing,
            "dtype_errors": {d: e["error"] for d, e in run.dry["dtypes"].items() if "error" in e},
            "checks_failed": [d for d, e in run.dry["dtypes"].items()
                              if e.get("golden_pass") is False or e.get("layout_pass") is False]}


GO_FILE = ".datedgpt_go"  # in state_dir: /content/.datedgpt_go on Colab, launch's HOLD_GO_PATH


def wait_for_next(cfg: Config, run: Run, log: Log, minutes: float) -> None:
    """KEEP_AFTER_MIN after success, KEEP_ON_FAIL_MIN after a failure: the kernel stays busy here, so the backend
    keeps the runtime (A22), until the go file of the next step, or of the same step run again after a fix,
    arrives; the reaper holds off until the same deadline. Without a go file, release."""
    go, deadline = cfg.state_dir / GO_FILE, time.time() + 60 * minutes
    heartbeat(cfg.state_dir, run.run_id, deadline)
    log(f"keeping the runtime for the next step, up to {minutes:g} min")
    while time.time() < deadline and not go.exists():
        time.sleep(min(5.0, max(0.05, deadline - time.time())))
    if go.exists():
        go.unlink(missing_ok=True)
        log("the next step takes the runtime over")
        return
    log("no next step came")
    if cfg.target != "local":
        unassign(log)


def finish(cfg: Config, run: Run | None, outcome: dict, drive: DriveIO, log: Log) -> None:
    """§6: after a failure, drain for at most DRAIN_MIN; write outcome.json and log.txt, each confirmed by Drive's
    md5. With KEEP_AFTER_MIN after success, or KEEP_ON_FAIL_MIN after a failure, the cell then waits for the next
    step of the session (wait_for_next). A complete run that ends the session lets the reaper release the runtime,
    as its test (§7). Otherwise release the runtime. Runs once per run, from the main thread or from the watchdog,
    and never raises."""
    if run is not None and not run.claim_finish():
        return
    try:
        complete = outcome.get("status") == "complete"
        keep_min = cfg.keep_after_min if complete else cfg.keep_min
        hand_over = run is not None and keep_min > 0  # this step waits in the cell for the next one
        if run is not None:
            if not complete and run.committer is not None:
                try:
                    run.committer.drain(timeout=cfg.drain_s, honor_stop=False)
                except Exception as e:
                    log(f"drain: {e}")
            record = {**outcome, "run_id": run.run_id, "ended": utc_iso(), "preflight": run.preflight,
                      "hours": round((time.time() - run.started) / 3600, 3), "progress": dict(run.progress.counts)}
            if cfg.limits is not None:
                record["cu_estimate"] = round(record["hours"] * cfg.limits.cu_rate, 2)
            test_reaper = complete and not hand_over and run.reaper_pid is not None  # the session's last step
            if hand_over:
                record["kept_for_next_min"] = keep_min
            elif complete:
                record["reaper_test"] = "requested" if test_reaper else "not run: no reaper (no TBE_RUNTIME_ADDR)"
            write_record(run, record, drive, log)
            if test_reaper:
                record["reaper_test"] = reaper_test(cfg, run, log)  # on Colab a release ends the VM in here
                log(f"reaper test: {record['reaper_test']}")
                write_record(run, record, drive, log)
            if hand_over:
                wait_for_next(cfg, run, log, keep_min)
                return
        if cfg.target == "local":
            return
        if not complete and cfg.keep_min > 0:
            heartbeat(cfg.state_dir, run.run_id if run else "", time.time() + 60 * cfg.keep_min)
            log(f"keeping the runtime for {cfg.keep_min:g} min (KEEP_ON_FAIL_MIN); the reaper releases it then (§7)")
            return
        unassign(log)
    except Exception as e:
        log(f"finish: {e!r}")
    finally:
        if run is not None:
            run.finished.set()


class Watchdog:
    """§6: a thread. If no progress count moves for STALL_MIN, it sets the stop flag that the main thread checks
    after each batch, logs the stall, and runs finish itself, since the main thread may be stuck in a CUDA call."""

    def __init__(self, run: Run, on_stall: Callable[[str], None]) -> None:
        self.run, self.on_stall = run, on_stall
        self._halt = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="watchdog", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._halt.set()

    def _loop(self) -> None:
        every = min(30.0, self.run.cfg.stall_s / 4)
        while not self._halt.wait(every):
            idle = self.run.progress.idle_s()
            if idle > self.run.cfg.stall_s:
                reason = f"stall: no progress for {idle / 60:.1f} min (§6)"
                self.run.stop_reason = reason
                self.run.stop.set()
                self.run.log(reason)
                self.on_stall(reason)
                return


def upload_log(run: Run, drive: DriveIO) -> None:
    with run.log_lock:
        drive.put(run.local / "log.txt", f"{run.remote}/log.txt")


def write_record(run: Run, record: dict, drive: DriveIO, log: Log) -> None:
    """outcome.json, then log.txt, each confirmed by Drive's md5; a failure is logged, never raised (§6)."""
    for what, write in (
            ("outcome.json", lambda: drive.put_bytes(json.dumps(record, indent=1, sort_keys=True, default=str).encode(),
                                                     f"{run.remote}/outcome.json")),
            ("log.txt", lambda: upload_log(run, drive))):
        try:
            write()
        except Exception as e:
            log(f"finish: {what} not written: {e!r}")


class LogFlusher:
    """§6: log.txt to Drive at most every LOG_EVERY_S while the job makes progress. The Mac backstop stops a runtime
    whose log.txt has not changed for 20 min, so a working job must never look like a dead one; the watchdog's stop
    (15 min without progress) uploads it at once. Its own thread, so a slow Drive call cannot delay the watchdog."""

    def __init__(self, run: Run, drive: DriveIO) -> None:
        self.run, self.drive = run, drive
        self._halt = threading.Event()
        self._sent_for: float | None = None
        self._sent_at = -1e9
        self._thread = threading.Thread(target=self._loop, name="log-flusher", daemon=True)

    def flush(self) -> None:
        moved = self.run.progress.moved_at()
        try:
            upload_log(self.run, self.drive)
            self._sent_for, self._sent_at = moved, time.monotonic()
        except Exception as e:
            print(f"{utc_iso()} log.txt not uploaded: {e!r}", flush=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._halt.set()

    def _loop(self) -> None:
        every = self.run.cfg.log_every_s
        while not self._halt.wait(min(30.0, every / 4)):
            if self.run.progress.moved_at() != self._sent_for and time.monotonic() - self._sent_at >= every:
                self.flush()


def free_device(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def clean_hf_cache(cfg: Config) -> None:
    """R6: anything hf-xet left under the cache (A28) goes after each vintage; weights live in STATE_DIR."""
    if cfg.target == "colab":
        root = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
        shutil.rmtree(root / "xet", ignore_errors=True)


# ------------------------------------------------------------------------------------------------ §7 the reaper

REAPER_SOURCE = r'''"""The reaper (docs/colab.md §7): a process of its own that releases the runtime once the job's heartbeat is
older than STALE_S and any keep_until has passed, or at once when the job asks. It runs no job code and makes the
request that google.colab.runtime.unassign() makes (A9). Arguments: state_dir stale_s every_s addr [max_s]."""
import json
import os
import sys
import time
import urllib.request

state_dir, stale_s, every_s, addr = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
max_s = float(sys.argv[5]) if len(sys.argv) > 5 else 26 * 3600


def log(msg):
    with open(os.path.join(state_dir, "reaper.log"), "a") as f:
        f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + msg + "\n")


def due(now):
    try:
        with open(os.path.join(state_dir, ".heartbeat")) as f:
            beat = json.load(f)
    except (OSError, ValueError):
        return None
    if beat.get("release"):
        return "the job asked for it"
    age = now - beat.get("time", now)
    if age > stale_s and now > beat.get("keep_until", 0):
        return "no heartbeat for %.1f min" % (age / 60)
    return None


log("started, pid %d; releases after %.0f s without a heartbeat" % (os.getpid(), stale_s))
start = time.time()
while time.time() - start < max_s:
    reason = due(time.time())
    if reason:
        try:
            request = urllib.request.Request("http://%s/unassign" % addr, data=b"", method="POST")
            with urllib.request.urlopen(request, timeout=30) as response:
                status = response.status
        except Exception as e:
            status = repr(e)
        log("unassign (%s): %s" % (reason, status))
        if status == 200:
            log("released")
            sys.exit(0)
    time.sleep(every_s)
log("stopped at its maximum lifetime")
'''

_REAPERS: dict[str, subprocess.Popen] = {}


def _reaper_pid(state_dir: Path) -> int | None:
    """The live reaper of this VM, if any: the process started here, or the one in reaper.pid (a kernel restart
    loses the first)."""
    proc = _REAPERS.get(str(state_dir))
    if proc is not None:
        return proc.pid if proc.poll() is None else None
    try:
        pid = int((state_dir / "reaper.pid").read_text())
        os.kill(pid, 0)
    except (OSError, ValueError):
        return None
    cmdline = Path(f"/proc/{pid}/cmdline")
    if cmdline.exists() and b"reaper.py" not in cmdline.read_bytes():  # the pid now belongs to something else
        return None
    return pid


def start_reaper(cfg: Config, run_id: str, log: Log) -> int | None:
    """§7: one reaper per VM, in a process session of its own, so it outlives a hung, dead or restarted kernel.
    Without TBE_RUNTIME_ADDR there is nothing to post to, and no reaper. -> its pid."""
    if not cfg.reaper_addr:
        log("reaper: none, since TBE_RUNTIME_ADDR is not set")
        return None
    pid = _reaper_pid(cfg.state_dir)
    heartbeat(cfg.state_dir, run_id)  # before it looks: never a missing, stale or releasing heartbeat
    if pid is not None:
        log(f"reaper: already running, pid {pid}")
        return pid
    script = cfg.state_dir / "reaper.py"
    atomic_write(script, REAPER_SOURCE.encode())
    with open(cfg.state_dir / "reaper.err", "ab") as err:
        proc = subprocess.Popen([sys.executable, "-I", str(script), str(cfg.state_dir), str(cfg.reaper_stale_s),
                                 str(cfg.reaper_every_s), cfg.reaper_addr],
                                start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=err)
    _REAPERS[str(cfg.state_dir)] = proc
    atomic_write(cfg.state_dir / "reaper.pid", str(proc.pid).encode())
    log(f"reaper: pid {proc.pid}; releases the runtime after {cfg.reaper_stale_s / 60:g} min without a heartbeat (§7)")
    return proc.pid


def stop_reaper(state_dir: Path) -> None:
    """Locally only: a reaper must not outlive the job on the Mac. On Colab it lives until the VM goes."""
    pid = _reaper_pid(state_dir)
    if pid is not None:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    proc = _REAPERS.pop(str(state_dir), None)
    if proc is not None:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def reaper_test(cfg: Config, run: Run, log: Log) -> str:
    """§7, at the end of a measurement session: the reaper, not the kernel, releases the runtime. On Colab a
    success ends the VM inside this call; locally the stand-in answers and the reaper logs it. -> the result."""
    path = cfg.state_dir / "reaper.log"
    seen = path.stat().st_size if path.exists() else 0
    heartbeat(cfg.state_dir, run.run_id, release=True)
    log("asking the reaper to release the runtime, as its test (§7)")
    deadline, new = time.monotonic() + cfg.reaper_test_s, ""
    while time.monotonic() < deadline:
        new = path.read_bytes()[seen:].decode(errors="replace") if path.exists() else ""
        if "released" in new:
            return "passed"
        time.sleep(0.5)
    tail = " | ".join(new.strip().splitlines()[-3:]) or "nothing new"
    return f"failed: still assigned {cfg.reaper_test_s:.0f} s after the request; reaper.log: {tail}"


# ---------------------------------------------------------------------------------------------------- main

def main_run(run: Run, m: Manifest, drive: DriveIO, env: dict) -> dict:
    """MODE=main (§4–§6): the batch size from dry.json; pending units; the gate; per vintage the weights, the
    preflight on the golden vintage, the units with the guard after each; drain; verify. -> the outcome."""
    cfg, log = run.cfg, run.log
    dry = read_dry(cfg, drive, env, log) if cfg.dry else None
    run.batch_tokens = cfg.batch_tokens or (dry["dtypes"][cfg.dtype]["sweep"]["chosen"] if dry else 8192)
    write_settings(run, env, drive)
    refuse_if_complete(run, drive)
    run.committer = Committer(drive, run)
    todo = pending_units(run, m, drive)
    order = [u for v in m.vintages() for u in todo if m.unit(u)["vintage"] == v]
    if order and run.resumed and dry is not None and not dry["dtypes"][cfg.dtype].get("repeat_bit_identical", True):
        raise StopRun(f"same-session resume is off in {cfg.dtype}: the measurement session found the golden unit "
                      f"not bit-identical when scored twice; RERUN=1 starts the run again (§6)")
    if order:
        gate(run, m, order, dry)
    scored_tokens, scored_s = 0, 0.0
    for v in (m.vintages() if order else []):  # nothing left to score: no model and no preflight needed
        mine = [u for u in order if m.unit(u)["vintage"] == v]
        if v != m.golden_vintage and not mine:
            continue
        weights = fetch_weights(cfg, m, v, run.progress, log)
        model = load_model(weights, cfg.dtype, cfg.device)
        cand = torch.tensor(m.cand_ids, device=cfg.device)
        if v == m.golden_vintage:
            run.preflight = preflight(run, m, model, cand, drive)
        for uid in mine:
            path, info = score_unit(run, m, model, uid, cand, drive)
            scored_tokens, scored_s = scored_tokens + info["tokens"], scored_s + info["seconds"]
            run.committer.submit(uid, path, info)
            run.dropped += len(info["dropped"])
            requests = sum(m.unit(u)["rows"] for u in m.units())
            if run.dropped > cfg.drop_max_fraction * requests:  # this unit is still committed, by the drain
                raise StopRun(f"{run.dropped} prompts left out for values that are not finite, more than "
                              f"{cfg.drop_max_fraction:g} of the bundle's {requests} requests (ADR-010); the choice "
                              f"goes back to the user, and DROP_MAX_FRACTION lifts the limit")
            guard(run, m, order[order.index(uid) + 1:], v, scored_tokens / max(scored_s, 1e-9), dry)
        del model
        free_device(cfg.device)
        shutil.rmtree(weights, ignore_errors=True)
        clean_hf_cache(cfg)
    run.committer.drain()
    return verify(run.remote, m, drive, log)


def main(env: Mapping[str, str] | None = None) -> dict:
    """Open the run (and the reaper), check the environment, stage the bundle, then MODE=dry measures (§4) or
    MODE=main scores (§5); finish whatever happened (§6). -> the outcome, as written to outcome.json."""
    env = os.environ if env is None else env
    try:
        cfg = Config.from_env(env)
    except Exception as e:  # a failure like any other: on Colab the runtime goes, unless it is to be kept (§6)
        print(f"{utc_iso()} settings: {e}", flush=True)
        keep = float(str(env.get("KEEP_ON_FAIL_MIN", "") or "0").strip() or 0)
        if str(env.get("TARGET", "") or "colab").strip() != "local" and keep <= 0:
            unassign(Log())
        raise
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    (cfg.state_dir / GO_FILE).unlink(missing_ok=True)  # one left by an earlier step must not end this step's wait
    log = Log()
    drive = make_drive(cfg)
    run: Run | None = None
    watchdog: Watchdog | None = None
    flusher: LogFlusher | None = None
    outcome: dict = {"status": "failed", "reason": "no outcome"}
    started = time.time()
    try:
        drive.check()
        run = open_run(cfg, drive, log)
        flusher = LogFlusher(run, drive)
        flusher.flush()  # the Mac sees the run folder at once
        flusher.start()

        def on_stall(reason: str) -> None:
            flusher.flush()  # "stall" reaches Drive before the drain, so the Mac never takes it for dead (§6)
            finish(cfg, run, {"status": "stopped", "reason": reason}, drive, log)

        watchdog = Watchdog(run, on_stall)
        watchdog.start()
        env_report = env_check(cfg, log)
        m = stage(cfg, drive, log)
        if cfg.mode == "dry":
            run.batch_tokens = cfg.sweep_start
            write_settings(run, env_report, drive)
            run.dry = dry_run(run, m, drive, env_report, time.time() - started)
            outcome = verify_dry(run, drive, log)
        else:
            outcome = main_run(run, m, drive, env_report)
    except StopRun as e:
        outcome = {"status": "stopped", "reason": str(e)}
    except BaseException as e:
        outcome = {"status": "failed", "reason": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
    finally:
        if watchdog is not None:
            watchdog.stop()
        if flusher is not None:
            flusher.stop()
        log(f"outcome: {outcome['status']}" + (f" ({outcome['reason']})" if outcome.get("reason") else ""))
        finish(cfg, run, outcome, drive, log)
        if run is not None:
            run.finished.wait(timeout=cfg.drain_s + cfg.reaper_test_s + 120)
            if run.committer is not None:
                run.committer.close()
        if cfg.target == "local":
            stop_reaper(cfg.state_dir)
    return outcome


if __name__ == "__main__":  # true in a Colab cell and for `python job.py`; false when pytest imports this file
    _outcome = main()
    if os.environ.get("TARGET", "colab") == "local":
        sys.exit(0 if _outcome["status"] == "complete" else 1)
