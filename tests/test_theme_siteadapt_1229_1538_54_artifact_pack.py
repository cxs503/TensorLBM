"""Unit tests for the generic artifact pack/unpack helper."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import sys
import tarfile
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_TOOL = _REPO / "tools" / "theme-siteadapt-1229-1538-54_artifact_pack.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("artifact_pack_tool", _TOOL)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


ap = _load_tool()


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _tree(root: Path):
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = p.read_bytes()
    return out


def _md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def test_collect_manifest_and_roundtrip(tmp_path):
    work = tmp_path / "work"
    _write(work / "a.txt", b"alpha")
    _write(work / "sub" / "b.bin", bytes(range(256)))
    _write(work / "sub" / "empty.dat", b"")

    archive = tmp_path / "out.tar.gz"
    summary = ap.pack(str(work), str(archive))

    assert summary["files"] == 3
    assert summary["skipped"] == 0
    assert summary["bytes"] == 5 + 256

    manifest = json.loads(Path(summary["manifest"]).read_text())
    assert manifest["file_count"] == 3
    assert manifest["manifest_sha256"] == summary["manifest_sha256"]
    assert manifest["manifest_sha256"] == ap.manifest_sha256(manifest)
    assert [e["path"] for e in manifest["files"]] == ["a.txt", "sub/b.bin", "sub/empty.dat"]
    for e in manifest["files"]:
        assert e["md5"] == _md5((work / e["path"]).read_bytes())
        assert e["size"] == len((work / e["path"]).read_bytes())

    dest = tmp_path / "dest"
    usummary = ap.unpack(str(archive), str(dest))
    assert usummary["files"] == 3
    assert usummary["bytes"] == summary["bytes"]
    assert usummary["manifest_sha256"] == summary["manifest_sha256"]
    assert _tree(dest) == _tree(work)


def test_manifest_hash_and_archive_deterministic(tmp_path):
    work = tmp_path / "work"
    _write(work / "z.txt", b"last")
    _write(work / "a" / "y.txt", b"middle")
    _write(work / "a" / "b.txt", b"first")

    s1 = ap.pack(str(work), str(tmp_path / "one.tar.gz"))
    s2 = ap.pack(str(work), str(tmp_path / "two.tar.gz"))
    assert s1["manifest_sha256"] == s2["manifest_sha256"]
    assert (tmp_path / "one.tar.gz").read_bytes() == (tmp_path / "two.tar.gz").read_bytes()

    # Also deterministic without compression.
    s3 = ap.pack(str(work), str(tmp_path / "one.tar"))
    s4 = ap.pack(str(work), str(tmp_path / "two.tar"))
    assert s3["manifest_sha256"] == s4["manifest_sha256"]
    assert (tmp_path / "one.tar").read_bytes() == (tmp_path / "two.tar").read_bytes()


def test_large_file_skipped_and_recorded(tmp_path):
    work = tmp_path / "work"
    _write(work / "small.txt", b"12345")
    _write(work / "big.bin", b"x" * 4096)

    archive = tmp_path / "out.tar.gz"
    summary = ap.pack(str(work), str(archive), max_bytes=1024)
    assert summary["files"] == 1
    assert summary["skipped"] == 1

    manifest = json.loads(Path(summary["manifest"]).read_text())
    assert [e["path"] for e in manifest["files"]] == ["small.txt"]
    assert manifest["skipped"] == [
        {"path": "big.bin", "size": 4096, "reason": "too_large", "limit": 1024}
    ]

    dest = tmp_path / "dest"
    ap.unpack(str(archive), str(dest))
    assert _tree(dest) == {"small.txt": b"12345"}


def test_baseline_delta_only_changed(tmp_path):
    work = tmp_path / "work"
    _write(work / "same.txt", b"unchanged")
    _write(work / "mod.txt", b"v1")
    _write(work / "gone.txt", b"bye")

    first = ap.pack(str(work), str(tmp_path / "first.tar.gz"))
    baseline = ap._read_baseline(first["manifest"])

    _write(work / "mod.txt", b"v2")
    (work / "gone.txt").unlink()
    _write(work / "new.txt", b"fresh")

    delta = ap.pack(
        str(work), str(tmp_path / "delta.tar.gz"), baseline=baseline
    )
    assert delta["files"] == 2
    assert delta["unchanged"] == 1

    manifest = json.loads(Path(delta["manifest"]).read_text())
    assert sorted(e["path"] for e in manifest["files"]) == ["mod.txt", "new.txt"]
    assert manifest["files"][0]["md5"] == _md5(b"v2")

    dest = tmp_path / "dest"
    ap.unpack(str(tmp_path / "delta.tar.gz"), str(dest))
    assert _tree(dest) == {"mod.txt": b"v2", "new.txt": b"fresh"}


def test_symlink_skipped(tmp_path):
    work = tmp_path / "work"
    _write(work / "real.txt", b"real")
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"secret")
    os.symlink(outside, work / "link.txt")

    summary = ap.pack(str(work), str(tmp_path / "out.tar.gz"))
    assert summary["files"] == 1
    manifest = json.loads(Path(summary["manifest"]).read_text())
    assert manifest["skipped"] == [{"path": "link.txt", "reason": "symlink"}]
    dest = tmp_path / "dest"
    ap.unpack(str(tmp_path / "out.tar.gz"), str(dest))
    assert _tree(dest) == {"real.txt": b"real"}


def test_tampered_content_rejected_without_partial_dest(tmp_path):
    work = tmp_path / "work"
    _write(work / "good.txt", b"good-content")
    _write(work / "other.txt", b"other-content")
    archive = tmp_path / "out.tar.gz"
    s = ap.pack(str(work), str(archive))

    # Rebuild an archive whose member bytes differ from the saved manifest.
    raw = tmp_path / "tampered.tar.gz"
    with tarfile.open(archive, mode="r:gz") as src, tarfile.open(raw, mode="w:gz") as dst:
        for member in src.getmembers():
            data = src.extractfile(member).read()
            if member.name == "good.txt":
                data = b"XXXX-content"
            info = tarfile.TarInfo(member.name)
            info.size = len(data)
            info.mtime = 0
            dst.addfile(info, io.BytesIO(data))
    # Keep the saved manifest hash valid but pointing at the original files.
    tm = json.loads((tmp_path / "out.tar.gz.manifest.json").read_text())
    tm["manifest_sha256"] = ap.manifest_sha256(tm)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(tm))

    dest = tmp_path / "dest"
    with pytest.raises(ap.IntegrityError):
        ap.unpack(str(raw), str(dest), manifest_path=str(manifest_path))
    assert not dest.exists() or _tree(dest) == {}
    assert s["files"] == 2


def test_path_traversal_rejected(tmp_path):
    work = tmp_path / "work"
    _write(work / "ok.txt", b"ok")
    bad = tmp_path / "bad.tar"
    payload = b"evil"
    with tarfile.open(bad, mode="w") as tf:
        info = tarfile.TarInfo("../escape.txt")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    manifest = {
        "schema": 1,
        "max_bytes": 1024,
        "files": [{"path": "../escape.txt", "size": 4, "md5": _md5(payload)}],
        "skipped": [],
        "total_bytes": 4,
        "file_count": 1,
    }
    manifest["manifest_sha256"] = ap.manifest_sha256(manifest)
    mpath = tmp_path / "m.json"
    mpath.write_text(json.dumps(manifest))

    with pytest.raises(ap.PathTraversalError):
        ap.unpack(str(bad), str(tmp_path / "dest"), manifest_path=str(mpath))
    assert not (tmp_path / "escape.txt").exists()

    # Absolute paths and backslashes are rejected too.
    for evil in ("/etc/passwd", "a\\b", "a/../../b"):
        with pytest.raises(ap.PathTraversalError):
            ap._safe_relpath(evil)


def test_manifest_tamper_detected(tmp_path):
    work = tmp_path / "work"
    _write(work / "a.txt", b"a")
    archive = tmp_path / "out.tar.gz"
    s = ap.pack(str(work), str(archive))
    m = json.loads(Path(s["manifest"]).read_text())
    m["files"][0]["size"] = 999  # hash no longer matches the manifest body
    bad = tmp_path / "bad_manifest.json"
    bad.write_text(json.dumps(m))
    with pytest.raises(ap.ManifestError):
        ap.unpack(str(archive), str(tmp_path / "dest"), manifest_path=str(bad))


def test_missing_member_in_archive_detected(tmp_path):
    work = tmp_path / "work"
    _write(work / "a.txt", b"a")
    _write(work / "b.txt", b"b")
    archive = tmp_path / "out.tar.gz"
    s = ap.pack(str(work), str(archive))
    manifest = json.loads(Path(s["manifest"]).read_text())

    trimmed = tmp_path / "trimmed.tar.gz"
    with tarfile.open(archive, mode="r:gz") as src, tarfile.open(trimmed, mode="w:gz") as dst:
        for member in src.getmembers():
            if member.name == "b.txt":
                continue
            dst.addfile(member, src.extractfile(member))
    mpath = tmp_path / "m.json"
    mpath.write_text(json.dumps(manifest))
    dest = tmp_path / "dest"
    with pytest.raises(ap.IntegrityError):
        ap.unpack(str(trimmed), str(dest), manifest_path=str(mpath))
    assert not dest.exists() or _tree(dest) == {}


def test_cli_pack_unpack_json(tmp_path, capsys):
    work = tmp_path / "work"
    _write(work / "x.txt", b"xyz")
    archive = tmp_path / "cli.tar.gz"
    dest = tmp_path / "dest"

    rc = ap.main(["pack", str(work), str(archive), "--json"])
    assert rc == 0
    packed = json.loads(capsys.readouterr().out)
    assert packed["files"] == 1 and packed["manifest_sha256"]

    ok_manifest = tmp_path / "cli.tar.gz.manifest.json"
    assert ok_manifest.exists()

    rc = ap.main(["unpack", str(archive), str(dest), "--json"])
    assert rc == 0
    unpacked = json.loads(capsys.readouterr().out)
    assert unpacked["files"] == 1
    assert unpacked["manifest_sha256"] == packed["manifest_sha256"]
    assert _tree(dest) == {"x.txt": b"xyz"}

    # Error path exits non-zero with a typed message on stderr.
    bad = tmp_path / "nonexistent.tar.gz"
    rc = ap.main(["unpack", str(bad), str(tmp_path / "d2")])
    assert rc == 2
    assert "error:" in capsys.readouterr().err
