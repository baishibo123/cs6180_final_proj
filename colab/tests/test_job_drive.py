"""DriveIO (colab.md §1, R7): LocalDrive, and ApiDrive's logic over a fake transport."""
from __future__ import annotations

import hashlib

import pytest

import job
from support import FakeTransport


def _file(tmp_path, data: bytes):
    p = tmp_path / f"src-{hashlib.md5(data).hexdigest()[:6]}"
    p.write_bytes(data)
    return p


def test_local_drive_round_trip(tmp_path):
    (tmp_path / "root").mkdir()
    d = job.LocalDrive(tmp_path / "root", tmp_path / "tmp")
    d.check()
    meta = d.put(_file(tmp_path, b"one"), "runs/x/a.bin")
    assert meta.md5 == hashlib.md5(b"one").hexdigest() and meta.sha256 == hashlib.sha256(b"one").hexdigest()
    d.put(_file(tmp_path, b"two"), "runs/x/a.bin")  # replaces: the first goes to .trash
    assert [f.name for f in d.ls("runs/x")] == ["a.bin"] and d.get_bytes("runs/x/a.bin") == b"two"
    assert [f.name for f in d.ls("runs") if f.is_dir] == ["x"] and d.ls("runs/none") == []
    assert d.trash("runs/x/a.bin") == 1 and d.find("runs/x/a.bin") == []
    with pytest.raises(job.DriveError):
        d.get("runs/x/a.bin", tmp_path / "out")
    with pytest.raises(job.DriveError):
        d.find("runs/../escape")


def test_api_drive_put_replaces_and_get_checks(tmp_path):
    t = FakeTransport()
    d = job.ApiDrive(t, "datedgpt-scoring", tmp_path / "tmp")
    d.check()
    src = _file(tmp_path, b"x" * 10)
    d.put(src, "runs/b/r/scores/u.parquet")
    d.put(src, "runs/b/r/scores/u.parquet")
    assert len(d.find("runs/b/r/scores/u.parquet")) == 1
    assert sum(f["name"] == "u.parquet" for f in t.files.values()) == 2  # one live, one in the trash
    assert d.get_bytes("runs/b/r/scores/u.parquet") == b"x" * 10
    assert [f.name for f in d.ls("runs/b/r")] == ["scores"] and d.ls("runs/none") == []


def test_api_drive_reuploads_a_bad_copy_and_gives_up_after_three(tmp_path):
    t = FakeTransport()
    d = job.ApiDrive(t, "datedgpt-scoring", tmp_path / "tmp")
    src = _file(tmp_path, b"data")
    t.bad_uploads = 2
    assert d.put(src, "a/f").md5 == hashlib.md5(b"data").hexdigest()
    assert len(d.find("a/f")) == 1  # the two bad copies are in the trash
    t.bad_uploads = 3
    with pytest.raises(job.DriveError):
        d.put(src, "a/f")


def test_api_drive_get_needs_exactly_one_live_file(tmp_path):
    t = FakeTransport()
    d = job.ApiDrive(t, "datedgpt-scoring", tmp_path / "tmp")
    src = _file(tmp_path, b"data")
    d.put(src, "a/f")
    t.upload(d._folder(("a",), create=False), "f", src)  # a second live file with that name
    with pytest.raises(job.DriveError):
        d.get("a/f", tmp_path / "out")
    with pytest.raises(job.DriveError):
        d.get("a/missing", tmp_path / "out")


def test_api_drive_uses_the_older_of_two_folders(tmp_path):
    t = FakeTransport()
    root = t.children("root", "datedgpt-scoring")[0]["id"]
    older = t.create_folder(root, "runs")
    t.create_folder(root, "runs")
    d = job.ApiDrive(t, "datedgpt-scoring", tmp_path / "tmp")
    d.put(_file(tmp_path, b"data"), "runs/f")
    assert [f["name"] for f in t.children(older)] == ["f"]


def test_google_transport_builds_its_connection_with_build_http(monkeypatch):
    """A plain httplib2.Http raises RedirectMissingLocation on the 308 between resumable-upload chunks (A39);
    googleapiclient's build_http() does not. The libraries are absent on the Mac, so they are stood in for."""
    import sys
    import types

    built = []

    class Base:
        timeout = 60
        redirect_codes = frozenset({301, 302, 303, 307})  # build_http() leaves 308 out

    googleapiclient, http_mod = types.ModuleType("googleapiclient"), types.ModuleType("googleapiclient.http")
    http_mod.build_http = lambda: built.append(Base()) or built[-1]
    googleapiclient.http = http_mod
    auth_httplib2 = types.ModuleType("google_auth_httplib2")
    auth_httplib2.AuthorizedHttp = lambda creds, http: types.SimpleNamespace(creds=creds, http=http)
    for name, module in (("googleapiclient", googleapiclient), ("googleapiclient.http", http_mod),
                         ("google_auth_httplib2", auth_httplib2)):
        monkeypatch.setitem(sys.modules, name, module)
    t = object.__new__(job.GoogleTransport)
    t._creds, t._timeout, t._local = "creds", 45.0, __import__("threading").local()
    http = t._http()
    assert built and http.http is built[0] and http.http.timeout == 45.0 and 308 not in http.http.redirect_codes
    assert t._http() is http  # one connection per thread


def test_api_drive_check_fails_without_the_root_folder(tmp_path):
    d = job.ApiDrive(FakeTransport(root_name="other"), "datedgpt-scoring", tmp_path / "tmp")
    with pytest.raises(job.DriveError):
        d.check()
