"""Regression tests for destination-symlink escapes in artifact unpack."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_TOOL = _REPO / "tools" / "theme-siteadapt-1229-1538-54_artifact_pack.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("artifact_pack_symlink_tool", _TOOL)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


ap = _load_tool()


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _pack(work: Path, archive: Path) -> dict:
    return ap.pack(str(work), str(archive))


def test_final_file_symlink_cannot_overwrite_outside_file(tmp_path):
    work = tmp_path / "work"
    _write(work / "file.txt", b"new")
    outside = tmp_path / "outside.txt"
    _write(outside, b"old")
    dest = tmp_path / "dest"
    dest.mkdir()
    os.symlink(outside, dest / "file.txt")
    archive = tmp_path / "out.tar.gz"
    _pack(work, archive)

    with pytest.raises(ap.PathTraversalError):
        ap.unpack(str(archive), str(dest))

    assert outside.read_bytes() == b"old"


def test_parent_directory_symlink_cannot_escape_destination(tmp_path):
    work = tmp_path / "work"
    _write(work / "sub" / "file.txt", b"new")
    outside = tmp_path / "outside"
    _write(outside / "file.txt", b"old")
    dest = tmp_path / "dest"
    dest.mkdir()
    os.symlink(outside, dest / "sub", target_is_directory=True)
    archive = tmp_path / "out.tar.gz"
    _pack(work, archive)

    with pytest.raises(ap.PathTraversalError):
        ap.unpack(str(archive), str(dest))

    assert (outside / "file.txt").read_bytes() == b"old"


def test_nested_directory_symlink_is_rejected(tmp_path):
    work = tmp_path / "work"
    _write(work / "a" / "b" / "file.txt", b"new")
    outside = tmp_path / "outside"
    _write(outside / "file.txt", b"old")
    dest = tmp_path / "dest"
    (dest / "a").mkdir(parents=True)
    os.symlink(outside, dest / "a" / "b", target_is_directory=True)
    archive = tmp_path / "out.tar.gz"
    _pack(work, archive)

    with pytest.raises(ap.PathTraversalError):
        ap.unpack(str(archive), str(dest))

    assert (outside / "file.txt").read_bytes() == b"old"


def test_destination_root_symlink_is_rejected(tmp_path):
    work = tmp_path / "work"
    _write(work / "file.txt", b"new")
    real_dest = tmp_path / "real_dest"
    real_dest.mkdir()
    dest_link = tmp_path / "dest_link"
    os.symlink(real_dest, dest_link, target_is_directory=True)
    archive = tmp_path / "out.tar.gz"
    _pack(work, archive)

    with pytest.raises(ap.PathTraversalError):
        ap.unpack(str(archive), str(dest_link))

    assert not (real_dest / "file.txt").exists()


def test_symlink_to_inside_destination_is_still_rejected(tmp_path):
    work = tmp_path / "work"
    _write(work / "file.txt", b"new")
    dest = tmp_path / "dest"
    _write(dest / "actual" / "file.txt", b"old")
    os.symlink(dest / "actual" / "file.txt", dest / "file.txt")
    archive = tmp_path / "out.tar.gz"
    _pack(work, archive)

    with pytest.raises(ap.PathTraversalError):
        ap.unpack(str(archive), str(dest))

    assert (dest / "actual" / "file.txt").read_bytes() == b"old"


def test_regular_existing_file_is_replaced(tmp_path):
    work = tmp_path / "work"
    _write(work / "file.txt", b"new")
    dest = tmp_path / "dest"
    _write(dest / "file.txt", b"old")
    archive = tmp_path / "out.tar.gz"
    _pack(work, archive)

    summary = ap.unpack(str(archive), str(dest))

    assert summary["files"] == 1
    assert (dest / "file.txt").read_bytes() == b"new"


def test_existing_hardlink_does_not_mutate_outside_inode(tmp_path):
    work = tmp_path / "work"
    _write(work / "file.txt", b"new")
    outside = tmp_path / "outside.txt"
    _write(outside, b"old")
    dest = tmp_path / "dest"
    dest.mkdir()
    try:
        os.link(outside, dest / "file.txt")
    except OSError as exc:
        pytest.skip(f"hard links unavailable: {type(exc).__name__}")
    archive = tmp_path / "out.tar.gz"
    _pack(work, archive)

    ap.unpack(str(archive), str(dest))

    assert outside.read_bytes() == b"old"
    assert (dest / "file.txt").read_bytes() == b"new"
    assert not os.path.samefile(outside, dest / "file.txt")


def test_normal_nested_roundtrip_is_unchanged(tmp_path):
    work = tmp_path / "work"
    _write(work / "a" / "b" / "file.bin", bytes(range(256)))
    _write(work / "empty.txt", b"")
    archive = tmp_path / "out.tar.gz"
    packed = _pack(work, archive)
    dest = tmp_path / "dest"

    unpacked = ap.unpack(str(archive), str(dest))

    assert unpacked["files"] == packed["files"] == 2
    assert (dest / "a" / "b" / "file.bin").read_bytes() == bytes(range(256))
    assert (dest / "empty.txt").read_bytes() == b""


def test_preflight_rejects_before_writing_any_member(tmp_path):
    work = tmp_path / "work"
    _write(work / "a.txt", b"a")
    _write(work / "z.txt", b"z")
    outside = tmp_path / "outside.txt"
    _write(outside, b"old")
    dest = tmp_path / "dest"
    dest.mkdir()
    os.symlink(outside, dest / "z.txt")
    archive = tmp_path / "out.tar.gz"
    _pack(work, archive)

    with pytest.raises(ap.PathTraversalError):
        ap.unpack(str(archive), str(dest))

    assert not (dest / "a.txt").exists()
    assert outside.read_bytes() == b"old"


def test_cli_reports_symlink_escape_without_writing(tmp_path, capsys):
    work = tmp_path / "work"
    _write(work / "file.txt", b"new")
    outside = tmp_path / "outside.txt"
    _write(outside, b"old")
    dest = tmp_path / "dest"
    dest.mkdir()
    os.symlink(outside, dest / "file.txt")
    archive = tmp_path / "out.tar.gz"
    _pack(work, archive)

    rc = ap.main(["unpack", str(archive), str(dest)])

    assert rc == 2
    assert "error:" in capsys.readouterr().err
    assert outside.read_bytes() == b"old"
