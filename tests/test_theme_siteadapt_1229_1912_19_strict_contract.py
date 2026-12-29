"""Integration tests for opt-in strict artifact unpack contract validation."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_CASES_PATH = _REPO / "benchmarks" / "theme-siteadapt-1229-1835-83_artifact_contract_cases.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


cases = _load("strict_contract_cases", _CASES_PATH)
ap = cases.ap

_VALID_CASES = ("empty", "nested", "unicode", "large_skip", "delta")
_MUTATIONS = (
    "missing_hash",
    "bad_counts",
    "bad_size",
    "duplicate_entry",
    "extra_member",
    "duplicate_member",
    "noncanonical_path",
    "bad_max_bytes",
    "bad_skipped",
)
_EXPECTED_CODES = {
    "missing_hash": "missing_manifest_hash",
    "bad_counts": "file_count_mismatch",
    "bad_size": "member_size_mismatch",
    "duplicate_entry": "duplicate_path",
    "extra_member": "unexpected_member",
    "duplicate_member": "duplicate_member",
    "noncanonical_path": "noncanonical_path",
    "bad_max_bytes": "invalid_max_bytes",
    "bad_skipped": "invalid_skip_reason",
}


def _mutation_files(tmp_path: Path, name: str) -> tuple[Path, Path]:
    manifest, members = cases._base_case(tmp_path)
    members, manifest = cases._mutate(name, manifest, members)
    archive = tmp_path / f"{name}.tar"
    external = tmp_path / f"{name}.json"
    cases._write_members(archive, members)
    external.write_bytes(cases._manifest_bytes(manifest))
    return archive, external


def _assert_no_extracted_files(dest: Path) -> None:
    assert not dest.exists() or not any(dest.rglob("*"))


@pytest.mark.parametrize("kind", _VALID_CASES)
def test_strict_accepts_real_pack_outputs(tmp_path: Path, kind: str) -> None:
    row = cases._valid_case(tmp_path, kind)
    archive = tmp_path / f"{kind}.tar"
    dest = tmp_path / f"strict-{kind}"

    summary = ap.unpack(str(archive), str(dest), strict=True)

    assert row["status"] == "PASS"
    assert summary["files"] == row["file_count"]
    assert summary["bytes"] == row["total_bytes"]
    assert summary["manifest_sha256"] == row["manifest_sha256"]


@pytest.mark.parametrize("name", _MUTATIONS)
def test_strict_rejects_predeclared_mutation_without_writing(
    tmp_path: Path, name: str
) -> None:
    archive, external = _mutation_files(tmp_path, name)
    dest = tmp_path / f"strict-{name}"

    with pytest.raises(ap.StrictContractError) as excinfo:
        ap.unpack(str(archive), str(dest), manifest_path=str(external), strict=True)

    assert excinfo.value.code == _EXPECTED_CODES[name]
    _assert_no_extracted_files(dest)


@pytest.mark.parametrize("name", _MUTATIONS)
def test_legacy_default_still_accepts_predeclared_mutation(
    tmp_path: Path, name: str
) -> None:
    archive, external = _mutation_files(tmp_path, name)
    dest = tmp_path / f"legacy-{name}"

    summary = ap.unpack(str(archive), str(dest), manifest_path=str(external))

    assert summary["files"] >= 2


def test_strict_rejection_preserves_existing_destination(tmp_path: Path) -> None:
    archive, external = _mutation_files(tmp_path, "extra_member")
    dest = tmp_path / "dest"
    dest.mkdir()
    sentinel = dest / "sentinel.txt"
    sentinel.write_bytes(b"keep")

    with pytest.raises(ap.StrictContractError):
        ap.unpack(str(archive), str(dest), manifest_path=str(external), strict=True)

    assert sentinel.read_bytes() == b"keep"
    assert sorted(path.name for path in dest.iterdir()) == ["sentinel.txt"]


def test_strict_cli_rejects_with_exit_two(tmp_path: Path, capsys) -> None:
    archive, external = _mutation_files(tmp_path, "bad_counts")
    dest = tmp_path / "cli-dest"

    rc = ap.main(
        [
            "unpack",
            str(archive),
            str(dest),
            "--manifest",
            str(external),
            "--strict-contract",
        ]
    )

    assert rc == 2
    assert "file_count_mismatch" in capsys.readouterr().err
    _assert_no_extracted_files(dest)


def test_strict_cli_accepts_valid_archive(tmp_path: Path, capsys) -> None:
    row = cases._valid_case(tmp_path, "nested")
    archive = tmp_path / "nested.tar"
    dest = tmp_path / "cli-valid"

    rc = ap.main(["unpack", str(archive), str(dest), "--strict-contract", "--json"])

    assert rc == 0
    result = json.loads(capsys.readouterr().out)
    assert result["files"] == row["file_count"]
    assert result["bytes"] == row["total_bytes"]


def test_strict_rejects_external_manifest_mismatch(tmp_path: Path) -> None:
    manifest, _ = cases._base_case(tmp_path)
    archive = tmp_path / "base.tar"
    work = tmp_path / "work-base"
    # _base_case already created the canonical archive; rebuild only the external manifest.
    manifest["max_bytes"] = 128
    cases._rehash(manifest)
    external = tmp_path / "external.json"
    external.write_bytes(cases._manifest_bytes(manifest))

    with pytest.raises(ap.StrictContractError) as excinfo:
        ap.unpack(str(archive), str(tmp_path / "dest"), manifest_path=str(external), strict=True)

    assert excinfo.value.code == "external_manifest_mismatch"
    assert work.exists()


def test_strict_rejects_duplicate_json_key(tmp_path: Path) -> None:
    archive = tmp_path / "duplicate-key.tar"
    raw = b'{"schema": 1, "schema": 1}\n'
    cases._write_members(archive, [("manifest.json", raw)])

    with pytest.raises(ap.StrictContractError) as excinfo:
        ap.unpack(str(archive), str(tmp_path / "dest"), strict=True)

    assert excinfo.value.code == "duplicate_json_key"


def test_strict_missing_archive_is_typed_error(tmp_path: Path) -> None:
    with pytest.raises(ap.StrictContractError) as excinfo:
        ap.unpack(str(tmp_path / "missing.tar"), str(tmp_path / "dest"), strict=True)

    assert excinfo.value.code == "invalid_archive"
