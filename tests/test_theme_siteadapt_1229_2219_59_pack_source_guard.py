"""Regression tests for artifact source snapshot consistency."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

_TOOL = (
    Path(__file__).resolve().parents[1]
    / "tools"
    / "theme-siteadapt-1229-1538-54_artifact_pack.py"
)
_ORIGINAL = b"original-source"
_MUTATED = b"mutated--source"
_OUTSIDE = b"outside--secret"


def _load():
    spec = importlib.util.spec_from_file_location("artifact_pack_source_guard_tests", _TOOL)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ap = _load()


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _tree(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def _old_outputs(tmp_path: Path) -> tuple[Path, Path, bytes, bytes]:
    archive = tmp_path / "out.tar"
    manifest = tmp_path / "out.tar.manifest.json"
    old_archive = b"old-archive"
    old_manifest = b"old-manifest"
    archive.write_bytes(old_archive)
    manifest.write_bytes(old_manifest)
    return archive, manifest, old_archive, old_manifest


def _assert_preserved(
    archive: Path, manifest: Path, old_archive: bytes, old_manifest: bytes
) -> None:
    assert archive.read_bytes() == old_archive
    assert manifest.read_bytes() == old_manifest
    assert not list(archive.parent.glob(".artifact-pack-*"))


def test_normal_roundtrip_and_deterministic_archive(tmp_path):
    work = tmp_path / "work"
    _write(work / "a.bin", bytes(range(256)))
    _write(work / "sub" / "empty.dat", b"")
    first = tmp_path / "first.tar.gz"
    second = tmp_path / "second.tar.gz"

    one = ap.pack(str(work), str(first))
    two = ap.pack(str(work), str(second))

    assert one["manifest_sha256"] == two["manifest_sha256"]
    assert first.read_bytes() == second.read_bytes()
    dest = tmp_path / "dest"
    summary = ap.unpack(str(first), str(dest), strict=True)
    assert summary["files"] == 2
    assert _tree(dest) == _tree(work)


def test_mutate_after_collect_fails_without_replacing_outputs(tmp_path, monkeypatch):
    work = tmp_path / "work"
    _write(work / "victim.bin", _ORIGINAL)
    archive, manifest, old_archive, old_manifest = _old_outputs(tmp_path)
    original_collect = ap.collect_files

    def collect_then_mutate(*args, **kwargs):
        result = original_collect(*args, **kwargs)
        (work / "victim.bin").write_bytes(_MUTATED)
        return result

    monkeypatch.setattr(ap, "collect_files", collect_then_mutate)
    with pytest.raises(ap.SourceChangedError, match="victim.bin"):
        ap.pack(str(work), str(archive))
    _assert_preserved(archive, manifest, old_archive, old_manifest)


def test_mutate_during_copy_fails_without_replacing_outputs(tmp_path, monkeypatch):
    work = tmp_path / "work"
    _write(work / "victim.bin", _ORIGINAL)
    archive, manifest, old_archive, old_manifest = _old_outputs(tmp_path)
    original_tarinfo = ap._tarinfo

    def tarinfo_then_mutate(name: str, size: int):
        if name == "victim.bin":
            (work / "victim.bin").write_bytes(_MUTATED)
        return original_tarinfo(name, size)

    monkeypatch.setattr(ap, "_tarinfo", tarinfo_then_mutate)
    with pytest.raises(ap.SourceChangedError, match="victim.bin"):
        ap.pack(str(work), str(archive))
    _assert_preserved(archive, manifest, old_archive, old_manifest)


def test_truncate_during_copy_is_typed_source_change(tmp_path, monkeypatch):
    work = tmp_path / "work"
    _write(work / "victim.bin", _ORIGINAL)
    archive, manifest, old_archive, old_manifest = _old_outputs(tmp_path)
    original_tarinfo = ap._tarinfo

    def tarinfo_then_truncate(name: str, size: int):
        if name == "victim.bin":
            (work / "victim.bin").write_bytes(b"")
        return original_tarinfo(name, size)

    monkeypatch.setattr(ap, "_tarinfo", tarinfo_then_truncate)
    with pytest.raises(ap.SourceChangedError, match="victim.bin"):
        ap.pack(str(work), str(archive))
    _assert_preserved(archive, manifest, old_archive, old_manifest)


def test_grow_during_copy_is_typed_source_change(tmp_path, monkeypatch):
    work = tmp_path / "work"
    _write(work / "victim.bin", _ORIGINAL)
    archive, manifest, old_archive, old_manifest = _old_outputs(tmp_path)
    original_tarinfo = ap._tarinfo

    def tarinfo_then_grow(name: str, size: int):
        if name == "victim.bin":
            (work / "victim.bin").write_bytes(_ORIGINAL + b"extra")
        return original_tarinfo(name, size)

    monkeypatch.setattr(ap, "_tarinfo", tarinfo_then_grow)
    with pytest.raises(ap.SourceChangedError, match="victim.bin"):
        ap.pack(str(work), str(archive))
    _assert_preserved(archive, manifest, old_archive, old_manifest)


def test_final_symlink_swap_is_rejected(tmp_path, monkeypatch):
    work = tmp_path / "work"
    _write(work / "victim.bin", _ORIGINAL)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(_OUTSIDE)
    archive, manifest, old_archive, old_manifest = _old_outputs(tmp_path)
    original_collect = ap.collect_files

    def collect_then_swap(*args, **kwargs):
        result = original_collect(*args, **kwargs)
        (work / "victim.bin").unlink()
        (work / "victim.bin").symlink_to(outside)
        return result

    monkeypatch.setattr(ap, "collect_files", collect_then_swap)
    with pytest.raises(ap.PathTraversalError, match="victim.bin"):
        ap.pack(str(work), str(archive))
    _assert_preserved(archive, manifest, old_archive, old_manifest)


def test_parent_symlink_swap_is_rejected(tmp_path, monkeypatch):
    work = tmp_path / "work"
    _write(work / "sub" / "victim.bin", _ORIGINAL)
    outside = tmp_path / "outside"
    _write(outside / "victim.bin", _OUTSIDE)
    archive, manifest, old_archive, old_manifest = _old_outputs(tmp_path)
    original_collect = ap.collect_files

    def collect_then_swap(*args, **kwargs):
        result = original_collect(*args, **kwargs)
        (work / "sub").rename(work / "sub-old")
        (work / "sub").symlink_to(outside, target_is_directory=True)
        return result

    monkeypatch.setattr(ap, "collect_files", collect_then_swap)
    with pytest.raises(ap.PathTraversalError, match="sub/victim.bin"):
        ap.pack(str(work), str(archive))
    _assert_preserved(archive, manifest, old_archive, old_manifest)


def test_fifo_swap_is_rejected_without_blocking(tmp_path, monkeypatch):
    work = tmp_path / "work"
    _write(work / "victim.bin", _ORIGINAL)
    archive, manifest, old_archive, old_manifest = _old_outputs(tmp_path)
    original_collect = ap.collect_files

    def collect_then_swap(*args, **kwargs):
        result = original_collect(*args, **kwargs)
        (work / "victim.bin").unlink()
        os.mkfifo(work / "victim.bin")
        return result

    monkeypatch.setattr(ap, "collect_files", collect_then_swap)
    with pytest.raises(ap.ArtifactHygieneError, match="not a regular file"):
        ap.pack(str(work), str(archive))
    _assert_preserved(archive, manifest, old_archive, old_manifest)


def test_source_root_symlink_is_rejected(tmp_path):
    real = tmp_path / "real"
    _write(real / "a.txt", b"a")
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    archive = tmp_path / "out.tar"

    with pytest.raises(ap.PathTraversalError, match="root symlink"):
        ap.pack(str(link), str(archive))
    assert not archive.exists()


def test_stable_symlink_is_skipped(tmp_path):
    work = tmp_path / "work"
    _write(work / "real.txt", b"real")
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"outside")
    (work / "link.txt").symlink_to(outside)
    archive = tmp_path / "out.tar"

    summary = ap.pack(str(work), str(archive))
    manifest = json.loads(Path(summary["manifest"]).read_text())
    assert summary["files"] == 1
    assert manifest["skipped"] == [{"path": "link.txt", "reason": "symlink"}]
    dest = tmp_path / "dest"
    ap.unpack(str(archive), str(dest))
    assert _tree(dest) == {"real.txt": b"real"}


def test_large_file_skip_contract_is_preserved(tmp_path):
    work = tmp_path / "work"
    _write(work / "small.txt", b"12345")
    _write(work / "large.bin", b"x" * 4096)
    archive = tmp_path / "out.tar"

    summary = ap.pack(str(work), str(archive), max_bytes=1024)
    manifest = json.loads(Path(summary["manifest"]).read_text())
    assert summary["files"] == 1
    assert manifest["skipped"] == [
        {"path": "large.bin", "size": 4096, "reason": "too_large", "limit": 1024}
    ]


def test_delta_mode_is_preserved(tmp_path):
    work = tmp_path / "work"
    _write(work / "same.txt", b"same")
    _write(work / "mod.txt", b"v1")
    first = ap.pack(str(work), str(tmp_path / "first.tar"))
    baseline = ap._read_baseline(first["manifest"])
    (work / "mod.txt").write_bytes(b"v2")

    delta = ap.pack(str(work), str(tmp_path / "delta.tar"), baseline=baseline)
    manifest = json.loads(Path(delta["manifest"]).read_text())
    assert delta["unchanged"] == 1
    assert [entry["path"] for entry in manifest["files"]] == ["mod.txt"]


def test_custom_manifest_is_preserved_on_failure(tmp_path, monkeypatch):
    work = tmp_path / "work"
    _write(work / "victim.bin", _ORIGINAL)
    archive = tmp_path / "out.tar"
    manifest = tmp_path / "custom.json"
    old_archive = b"old-archive"
    old_manifest = b"old-manifest"
    archive.write_bytes(old_archive)
    manifest.write_bytes(old_manifest)
    original_collect = ap.collect_files

    def collect_then_mutate(*args, **kwargs):
        result = original_collect(*args, **kwargs)
        (work / "victim.bin").write_bytes(_MUTATED)
        return result

    monkeypatch.setattr(ap, "collect_files", collect_then_mutate)
    with pytest.raises(ap.SourceChangedError):
        ap.pack(str(work), str(archive), manifest_path=str(manifest))
    _assert_preserved(archive, manifest, old_archive, old_manifest)


def test_second_publish_failure_rolls_back_archive(tmp_path, monkeypatch):
    work = tmp_path / "work"
    _write(work / "a.txt", b"new-content")
    archive, manifest, old_archive, old_manifest = _old_outputs(tmp_path)
    original_replace = ap.os.replace

    def fail_manifest_publish(src, dst):
        if os.fspath(dst) == os.fspath(manifest):
            raise OSError("injected manifest publish failure")
        return original_replace(src, dst)

    monkeypatch.setattr(ap.os, "replace", fail_manifest_publish)
    with pytest.raises(OSError, match="injected manifest publish failure"):
        ap.pack(str(work), str(archive))
    _assert_preserved(archive, manifest, old_archive, old_manifest)


def test_archive_and_manifest_paths_must_differ(tmp_path):
    work = tmp_path / "work"
    _write(work / "a.txt", b"a")
    same = tmp_path / "same.tar"

    with pytest.raises(ValueError, match="must differ"):
        ap.pack(str(work), str(same), manifest_path=str(same))
    assert not same.exists()


def test_cli_failure_is_nonzero_and_preserves_outputs(tmp_path, monkeypatch, capsys):
    work = tmp_path / "work"
    _write(work / "victim.bin", _ORIGINAL)
    archive, manifest, old_archive, old_manifest = _old_outputs(tmp_path)
    original_collect = ap.collect_files

    def collect_then_mutate(*args, **kwargs):
        result = original_collect(*args, **kwargs)
        (work / "victim.bin").write_bytes(_MUTATED)
        return result

    monkeypatch.setattr(ap, "collect_files", collect_then_mutate)
    rc = ap.main(["pack", str(work), str(archive), "--json"])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert "SourceChangedError" in captured.err
    _assert_preserved(archive, manifest, old_archive, old_manifest)
