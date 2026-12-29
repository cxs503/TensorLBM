"""Tests for the independent T09 artifact contract auditor."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import tarfile
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_PACK_TOOL = _REPO / "tools" / "theme-siteadapt-1229-1538-54_artifact_pack.py"
_AUDIT_TOOL = _REPO / "tools" / "theme-siteadapt-1229-1835-83_artifact_contract_audit.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


ap = _load("artifact_pack_under_test", _PACK_TOOL)
audit = _load("artifact_contract_audit", _AUDIT_TOOL)


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _manifest_bytes(manifest: dict) -> bytes:
    return (json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode()


def _read_members(archive: Path) -> list[tuple[str, bytes]]:
    with tarfile.open(archive, "r:*") as handle:
        return [(member.name, handle.extractfile(member).read()) for member in handle.getmembers()]


def _write_members(archive: Path, members: list[tuple[str, bytes]]) -> None:
    with tarfile.open(archive, "w") as handle:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 0
            handle.addfile(info, io.BytesIO(data))


def _replace_manifest(members: list[tuple[str, bytes]], manifest: dict) -> list[tuple[str, bytes]]:
    raw = _manifest_bytes(manifest)
    return [(name, raw if name == "manifest.json" else data) for name, data in members]


def _rehash(manifest: dict) -> dict:
    manifest["manifest_sha256"] = audit._canonical_manifest_hash(manifest)
    return manifest


def _base_case(tmp_path: Path):
    work = tmp_path / "work"
    _write(work / "a.txt", b"alpha")
    _write(work / "sub" / "b.txt", b"beta")
    archive = tmp_path / "base.tar"
    summary = ap.pack(str(work), str(archive))
    manifest = json.loads(Path(summary["manifest"]).read_text())
    return archive, manifest, _read_members(archive)


def _valid_case(tmp_path: Path, kind: str) -> Path:
    work = tmp_path / f"work-{kind}"
    archive = tmp_path / f"{kind}.tar"
    if kind == "empty":
        work.mkdir()
        ap.pack(str(work), str(archive))
    elif kind == "nested":
        _write(work / "a.txt", b"alpha")
        _write(work / "sub" / "b.bin", bytes(range(256)))
        _write(work / "sub" / "empty.dat", b"")
        ap.pack(str(work), str(archive))
    elif kind == "unicode":
        _write(work / "空间" / "β.txt", "naïve".encode("utf-8"))
        ap.pack(str(work), str(archive))
    elif kind == "large_skip":
        _write(work / "small.txt", b"123")
        _write(work / "large.bin", b"x" * 64)
        ap.pack(str(work), str(archive), max_bytes=16)
    elif kind == "delta":
        _write(work / "same.txt", b"same")
        _write(work / "changed.txt", b"old")
        first = ap.pack(str(work), str(tmp_path / "first.tar"))
        baseline = ap._read_baseline(first["manifest"])
        _write(work / "changed.txt", b"new")
        _write(work / "added.txt", b"added")
        ap.pack(str(work), str(archive), baseline=baseline)
    else:  # pragma: no cover - test guard
        raise AssertionError(kind)
    return archive


@pytest.mark.parametrize("kind", ["empty", "nested", "unicode", "large_skip", "delta"])
def test_valid_pack_outputs_pass(tmp_path: Path, kind: str) -> None:
    archive = _valid_case(tmp_path, kind)
    result = audit.audit_archive(archive)
    assert result["status"] == "PASS"
    assert result["schema"] == 1
    assert result["member_count"] == result["file_count"] + 1


def _mutation(name: str, manifest: dict, members: list[tuple[str, bytes]]):
    manifest = copy.deepcopy(manifest)
    members = list(members)
    if name == "missing_hash":
        manifest.pop("manifest_sha256")
    elif name == "bad_counts":
        manifest["file_count"] = 99
        manifest["total_bytes"] = 999
        _rehash(manifest)
    elif name == "bad_size":
        manifest["files"][0]["size"] += 1
        manifest["total_bytes"] = sum(entry["size"] for entry in manifest["files"])
        _rehash(manifest)
    elif name == "duplicate_entry":
        manifest["files"].append(copy.deepcopy(manifest["files"][0]))
        manifest["file_count"] = len(manifest["files"])
        manifest["total_bytes"] = sum(entry["size"] for entry in manifest["files"])
        _rehash(manifest)
    elif name == "extra_member":
        members.append(("extra.txt", b"extra"))
    elif name == "duplicate_member":
        members.append(("a.txt", b"alpha"))
    elif name == "noncanonical_path":
        manifest["files"][0]["path"] = "./a.txt"
        _rehash(manifest)
        members = [("./a.txt" if member_name == "a.txt" else member_name, data) for member_name, data in members]
    elif name == "bad_max_bytes":
        manifest["max_bytes"] = -1
        _rehash(manifest)
    elif name == "bad_skipped":
        manifest["skipped"] = [{"path": "x", "reason": "bogus"}]
        _rehash(manifest)
    else:  # pragma: no cover - test guard
        raise AssertionError(name)
    return _replace_manifest(members, manifest), manifest


_PREDECLARED = [
    "missing_hash",
    "bad_counts",
    "bad_size",
    "duplicate_entry",
    "extra_member",
    "duplicate_member",
    "noncanonical_path",
    "bad_max_bytes",
    "bad_skipped",
]


@pytest.mark.parametrize("name", _PREDECLARED)
def test_predeclared_mutation_is_accepted_by_legacy_and_rejected_by_auditor(
    tmp_path: Path, name: str
) -> None:
    base_archive, base_manifest, base_members = _base_case(tmp_path)
    members, manifest = _mutation(name, base_manifest, base_members)
    archive = tmp_path / f"{name}.tar"
    external = tmp_path / f"{name}.json"
    _write_members(archive, members)
    external.write_bytes(_manifest_bytes(manifest))

    # This is the reproduced defect: the current unpack path accepts the case.
    ap.unpack(str(archive), str(tmp_path / f"legacy-{name}"), manifest_path=str(external))

    with pytest.raises(audit.ContractError) as excinfo:
        audit.audit_archive(archive, external)
    assert excinfo.value.code


def test_duplicate_json_key_is_rejected(tmp_path: Path) -> None:
    archive = tmp_path / "duplicate-key.tar"
    raw = b'{"schema": 1, "schema": 1}\n'
    with tarfile.open(archive, "w") as handle:
        info = tarfile.TarInfo("manifest.json")
        info.size = len(raw)
        handle.addfile(info, io.BytesIO(raw))
    with pytest.raises(audit.ContractError) as excinfo:
        audit.audit_archive(archive)
    assert excinfo.value.code == "duplicate_json_key"


def test_external_manifest_mismatch_is_rejected(tmp_path: Path) -> None:
    archive, manifest, _ = _base_case(tmp_path)
    manifest["max_bytes"] = 128
    _rehash(manifest)
    external = tmp_path / "external.json"
    external.write_bytes(_manifest_bytes(manifest))
    with pytest.raises(audit.ContractError) as excinfo:
        audit.audit_archive(archive, external)
    assert excinfo.value.code == "external_manifest_mismatch"


def test_missing_member_is_rejected(tmp_path: Path) -> None:
    archive, manifest, members = _base_case(tmp_path)
    members = [(name, data) for name, data in members if name != "a.txt"]
    mutated = tmp_path / "missing.tar"
    _write_members(mutated, members)
    with pytest.raises(audit.ContractError) as excinfo:
        audit.audit_archive(mutated)
    assert excinfo.value.code == "missing_member"


def test_content_tamper_is_rejected(tmp_path: Path) -> None:
    archive, _, members = _base_case(tmp_path)
    members = [(name, b"ALPHA" if name == "a.txt" else data) for name, data in members]
    mutated = tmp_path / "tampered.tar"
    _write_members(mutated, members)
    with pytest.raises(audit.ContractError) as excinfo:
        audit.audit_archive(mutated)
    assert excinfo.value.code == "content_md5_mismatch"


def test_non_regular_expected_member_is_rejected(tmp_path: Path) -> None:
    archive, _, members = _base_case(tmp_path)
    mutated = tmp_path / "symlink.tar"
    with tarfile.open(mutated, "w") as handle:
        for name, data in members:
            info = tarfile.TarInfo(name)
            if name == "a.txt":
                info.type = tarfile.SYMTYPE
                info.linkname = "sub/b.txt"
                info.size = 0
                handle.addfile(info)
            else:
                info.size = len(data)
                handle.addfile(info, io.BytesIO(data))
    with pytest.raises(audit.ContractError) as excinfo:
        audit.audit_archive(mutated)
    assert excinfo.value.code == "non_regular_member"


def test_path_prefix_conflict_is_rejected(tmp_path: Path) -> None:
    payload_a = b"a"
    payload_b = b"b"
    manifest = {
        "schema": 1,
        "max_bytes": 1024,
        "files": [
            {"path": "a", "size": 1, "md5": audit.hashlib.md5(payload_a).hexdigest()},
            {"path": "a/b", "size": 1, "md5": audit.hashlib.md5(payload_b).hexdigest()},
        ],
        "skipped": [],
        "total_bytes": 2,
        "file_count": 2,
    }
    _rehash(manifest)
    archive = tmp_path / "prefix.tar"
    _write_members(archive, [("a", payload_a), ("a/b", payload_b), ("manifest.json", _manifest_bytes(manifest))])
    with pytest.raises(audit.ContractError) as excinfo:
        audit.audit_archive(archive)
    assert excinfo.value.code == "path_prefix_conflict"


def test_case_insensitive_path_collision_is_rejected(tmp_path: Path) -> None:
    payload = b"x"
    manifest = {
        "schema": 1,
        "max_bytes": 1024,
        "files": [
            {"path": "A.txt", "size": 1, "md5": audit.hashlib.md5(payload).hexdigest()},
            {"path": "a.txt", "size": 1, "md5": audit.hashlib.md5(payload).hexdigest()},
        ],
        "skipped": [],
        "total_bytes": 2,
        "file_count": 2,
    }
    _rehash(manifest)
    archive = tmp_path / "case.tar"
    _write_members(
        archive,
        [("A.txt", payload), ("a.txt", payload), ("manifest.json", _manifest_bytes(manifest))],
    )
    with pytest.raises(audit.ContractError) as excinfo:
        audit.audit_archive(archive)
    assert excinfo.value.code == "duplicate_path"


def test_cli_returns_zero_for_valid_and_two_for_invalid(tmp_path: Path, capsys) -> None:
    archive, _, members = _base_case(tmp_path)
    assert audit.main(["audit", str(archive)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "PASS"

    members.append(("extra.txt", b"extra"))
    invalid = tmp_path / "invalid.tar"
    _write_members(invalid, members)
    assert audit.main(["audit", str(invalid)]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "FAIL"
    assert result["error"]["code"] == "unexpected_member"
