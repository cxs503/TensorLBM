"""Regression tests for archive snapshot consistency during artifact unpack."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_PACK_TOOL = _REPO / "tools" / "theme-siteadapt-1229-1538-54_artifact_pack.py"
_AUDITOR_TOOL = _REPO / "tools" / "theme-siteadapt-1229-1835-83_artifact_contract_audit.py"
_GUARD_TOOL = _REPO / "tools" / "theme-siteadapt-1229-2353-26_archive_snapshot_guard.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ap = _load("archive_snapshot_pack_tests", _PACK_TOOL)
audit = _load("archive_snapshot_auditor_tests", _AUDITOR_TOOL)
guard = _load("archive_snapshot_guard_tests", _GUARD_TOOL)


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _tree(root: Path) -> dict[str, bytes]:
    if not root.exists():
        return {}
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def _valid_archive(root: Path, suffix: str = ".tar") -> tuple[Path, Path, Path]:
    work = root / "work"
    _write(work / "payload.bin", guard.PAYLOAD)
    archive = root / ("artifact" + suffix)
    packed = ap.pack(str(work), str(archive))
    return work, archive, Path(packed["manifest"])


@pytest.mark.parametrize(
    "name,strict,symlink,coordinated",
    [
        ("legacy_swap_after_verify", False, False, False),
        ("strict_swap_after_verify", True, False, False),
        ("strict_symlink_swap_after_verify", True, True, False),
        ("strict_coordinated_swap_after_audit", True, False, True),
    ],
)
def test_predeclared_archive_race_fails_closed(
    tmp_path: Path, name: str, strict: bool, symlink: bool, coordinated: bool
) -> None:
    row = guard._run_race(
        tmp_path,
        ap,
        name,
        strict=strict,
        symlink=symlink,
        coordinated=coordinated,
    )

    assert row["injection"]["called"] is True
    assert row["status"] == "REJECTED"
    assert row["error_type"] == "ArchiveChangedError"
    assert row["evil_extracted"] is False
    assert row["destination_unchanged"] is True
    assert row["destination_files"] == ["sentinel.txt"]


@pytest.mark.parametrize("suffix", [".tar", ".tar.gz"])
@pytest.mark.parametrize("kind", ["empty", "single", "nested_unicode"])
def test_valid_roundtrip_is_byte_exact(tmp_path: Path, suffix: str, kind: str) -> None:
    work = tmp_path / "work"
    work.mkdir()
    if kind == "single":
        _write(work / "a.bin", bytes(range(256)))
    elif kind == "nested_unicode":
        _write(work / "nested" / "empty.dat", b"")
        _write(work / "nested" / "unicode-λ.txt", "verified-λ".encode())
    archive = tmp_path / ("artifact" + suffix)
    packed = ap.pack(str(work), str(archive))
    dest = tmp_path / "dest"

    summary = ap.unpack(str(archive), str(dest), strict=True)

    assert summary["files"] == packed["files"]
    assert summary["bytes"] == packed["bytes"]
    assert _tree(dest) == _tree(work)


def test_unlink_after_verification_is_typed_and_preserves_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, archive, manifest = _valid_archive(tmp_path)
    dest = tmp_path / "dest"
    _write(dest / "sentinel.txt", guard.SENTINEL)
    original = ap._verify_archive_snapshot

    def verify_after_unlink(*args, **kwargs):
        archive.unlink()
        return original(*args, **kwargs)

    monkeypatch.setattr(ap, "_verify_archive_snapshot", verify_after_unlink)
    with pytest.raises(ap.ArchiveChangedError):
        ap.unpack(str(archive), str(dest), manifest_path=str(manifest))
    assert _tree(dest) == {"sentinel.txt": guard.SENTINEL}


def test_directory_replacement_is_typed_and_preserves_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, archive, manifest = _valid_archive(tmp_path)
    dest = tmp_path / "dest"
    _write(dest / "sentinel.txt", guard.SENTINEL)
    original = ap._verify_archive_snapshot

    def verify_after_directory_swap(*args, **kwargs):
        backup = tmp_path / "original.tar"
        os.replace(archive, backup)
        archive.mkdir()
        return original(*args, **kwargs)

    monkeypatch.setattr(ap, "_verify_archive_snapshot", verify_after_directory_swap)
    with pytest.raises(ap.ArchiveChangedError):
        ap.unpack(str(archive), str(dest), manifest_path=str(manifest))
    assert _tree(dest) == {"sentinel.txt": guard.SENTINEL}


def test_swap_after_identity_check_cannot_change_extracted_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, external, evil_archive, _ = guard._make_race_case(tmp_path, ap)
    original = ap._prepare_destination

    def prepare_after_swap(*args, **kwargs):
        os.replace(evil_archive, archive)
        return original(*args, **kwargs)

    monkeypatch.setattr(ap, "_prepare_destination", prepare_after_swap)
    dest = tmp_path / "dest"
    summary = ap.unpack(str(archive), str(dest), manifest_path=str(external), strict=True)

    assert summary["files"] == 1
    assert _tree(dest) == {"payload.bin": guard.PAYLOAD}


def test_strict_uses_embedded_manifest_after_external_manifest_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work, archive, external = _valid_archive(tmp_path)
    evil_manifest = json.loads(external.read_text(encoding="utf-8"))
    for entry in evil_manifest["files"]:
        entry["md5"] = guard.hashlib.md5(guard.EVIL_PAYLOAD).hexdigest()
        entry["size"] = len(guard.EVIL_PAYLOAD)
    evil_manifest["total_bytes"] = sum(e["size"] for e in evil_manifest["files"])
    evil_manifest["manifest_sha256"] = ap.manifest_sha256(evil_manifest)
    replacement = tmp_path / "replacement.json"
    _write(replacement, guard._manifest_bytes(evil_manifest))
    original = ap._validate_strict_contract

    def validate_then_swap_external(*args, **kwargs):
        result = original(*args, **kwargs)
        os.replace(replacement, external)
        return result

    monkeypatch.setattr(ap, "_validate_strict_contract", validate_then_swap_external)
    dest = tmp_path / "dest"
    summary = ap.unpack(str(archive), str(dest), manifest_path=str(external), strict=True)

    assert summary["files"] == 1
    assert _tree(dest) == _tree(work)


def test_auditor_fileobj_accepts_valid_and_leaves_handle_open(tmp_path: Path) -> None:
    _, archive, _ = _valid_archive(tmp_path, ".tar.gz")
    with archive.open("rb") as handle:
        result = audit.audit_archive_fileobj(handle)
        assert result["status"] == "PASS"
        assert handle.closed is False


def test_auditor_fileobj_rejects_content_tamper(tmp_path: Path) -> None:
    _, archive, _ = _valid_archive(tmp_path)
    raw = bytearray(archive.read_bytes())
    index = raw.index(guard.PAYLOAD)
    raw[index : index + len(guard.PAYLOAD)] = b"X" * len(guard.PAYLOAD)
    archive.write_bytes(raw)
    with archive.open("rb") as handle:
        with pytest.raises(audit.ContractError) as excinfo:
            audit.audit_archive_fileobj(handle)
    assert excinfo.value.code == "content_md5_mismatch"


def test_path_auditor_api_remains_compatible(tmp_path: Path) -> None:
    _, archive, external = _valid_archive(tmp_path)
    result = audit.audit_archive(archive, external)
    assert result["status"] == "PASS"
    assert result["file_count"] == 1


def test_cli_strict_tar_gz_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    work = tmp_path / "work"
    _write(work / "a.txt", b"abc")
    archive = tmp_path / "artifact.tar.gz"
    ap.pack(str(work), str(archive))
    dest = tmp_path / "dest"

    rc = ap.main(["unpack", str(archive), str(dest), "--strict-contract", "--json"])

    assert rc == 0
    result = json.loads(capsys.readouterr().out)
    assert result["files"] == 1
    assert _tree(dest) == {"a.txt": b"abc"}


def test_cli_invalid_archive_returns_two(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    archive = tmp_path / "invalid.tar"
    archive.write_bytes(b"not a tar archive")
    rc = ap.main(["unpack", str(archive), str(tmp_path / "dest"), "--strict-contract"])
    assert rc == 2
    assert "invalid_archive" in capsys.readouterr().err


def test_race_cases_leave_no_pack_temporary_files(tmp_path: Path) -> None:
    guard._run_race(
        tmp_path,
        ap,
        "strict_swap_after_verify",
        strict=True,
        symlink=False,
        coordinated=False,
    )
    assert not list(tmp_path.glob(".artifact-pack-*"))


def test_evidence_checker_accepts_fixed_evidence(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    evidence = guard.run("fixed")
    path = tmp_path / "results.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")
    assert guard.check(path) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "PASS"
    assert result["summary"]["rejected"] == 4


def test_evidence_checker_rejects_tampered_evidence(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    evidence = guard.run("fixed")
    evidence["races"][0]["evil_extracted"] = True
    path = tmp_path / "results.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")
    assert guard.check(path) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "FAIL"
    assert result["errors"]


def test_snapshot_open_rejects_directory(tmp_path: Path) -> None:
    with pytest.raises(ap.ArtifactHygieneError):
        ap.unpack(str(tmp_path), str(tmp_path / "dest"))


@pytest.mark.parametrize("strict", [False, True])
def test_missing_archive_keeps_typed_error_contract(tmp_path: Path, strict: bool) -> None:
    expected = ap.StrictContractError if strict else ap.ArtifactHygieneError
    with pytest.raises(expected):
        ap.unpack(str(tmp_path / "missing.tar"), str(tmp_path / "dest"), strict=strict)


@pytest.mark.parametrize("suffix", [".tar", ".tar.gz"])
def test_default_and_strict_roundtrip_parity(tmp_path: Path, suffix: str) -> None:
    work, archive, _ = _valid_archive(tmp_path, suffix)
    legacy = tmp_path / "legacy"
    strict = tmp_path / "strict"
    one = ap.unpack(str(archive), str(legacy))
    two = ap.unpack(str(archive), str(strict), strict=True)
    assert one["files"] == two["files"] == 1
    assert one["bytes"] == two["bytes"] == len(guard.PAYLOAD)
    assert _tree(legacy) == _tree(strict) == _tree(work)
