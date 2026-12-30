"""Regression tests for fail-closed delta-baseline manifest ingestion."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_GUARD_PATH = _REPO / "tools" / "theme-siteadapt-1230-1141-50_baseline_guard.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


guard = _load("baseline_guard_tests", _GUARD_PATH)
ap = guard._load("baseline_guard_pack_tests", guard._TOOL)
auditor = guard._load("baseline_guard_auditor_tests", guard._AUDITOR)


@pytest.fixture
def case(tmp_path):
    return guard._make_case(tmp_path, ap, auditor)


def _write_mutation(root: Path, baseline: dict, name: str) -> Path:
    mutated = guard._mutate(name, baseline, auditor)
    path = root / f"{name}.json"
    path.write_bytes(guard._manifest_bytes(mutated))
    return path


def test_predeclared_contract_has_twelve_distinct_mutations():
    assert len(guard._MUTATIONS) == 12
    assert len({name for name, _ in guard._MUTATIONS}) == 12
    assert {code for _, code in guard._MUTATIONS} == {
        "missing_manifest_hash",
        "manifest_hash_mismatch",
        "file_count_mismatch",
        "total_bytes_mismatch",
        "invalid_md5",
        "duplicate_path",
        "noncanonical_path",
        "reserved_path",
        "path_prefix_conflict",
        "manifest_keys",
    }


@pytest.mark.parametrize("name,expected_code", guard._MUTATIONS)
def test_malformed_baseline_is_rejected_with_contract_code(
    tmp_path, case, name, expected_code
):
    _, baseline = case
    path = _write_mutation(tmp_path, baseline, name)

    with pytest.raises(ap.BaselineManifestError) as excinfo:
        ap._read_baseline(str(path))

    assert excinfo.value.code == expected_code


def test_clean_baseline_keeps_legal_delta_behavior(tmp_path, case):
    work, baseline = case
    result = guard._clean_control(tmp_path, work, baseline, ap)

    assert result == {
        "baseline_accepted": True,
        "delta_files": ["changed.txt", "new.txt"],
        "unchanged": 2,
        "changed_file_present": True,
        "new_file_present": True,
    }


def test_stale_hash_cannot_rebind_md5_and_drop_changed_file(tmp_path, case):
    work, baseline = case
    result = guard._stale_hash_drop_case(tmp_path, work, baseline, ap)

    assert result["pack_accepted"] is False
    assert result["error_type"] == "BaselineManifestError"
    assert result["error_code"] == "manifest_hash_mismatch"
    assert result["changed_file_omitted"] is False
    assert result["delta_files"] == []
    assert not (tmp_path / "stale-hash-drop.tar").exists()


def test_cli_pack_rejects_bad_baseline_before_creating_archive(
    tmp_path, case, capsys
):
    work, baseline = case
    path = _write_mutation(tmp_path, baseline, "missing_hash")
    archive = tmp_path / "should-not-exist.tar"

    rc = ap.main(["pack", str(work), str(archive), "--baseline", str(path)])

    assert rc == 2
    stderr = capsys.readouterr().err
    assert "BaselineManifestError" in stderr
    assert "missing_manifest_hash" in stderr
    assert not archive.exists()


def test_duplicate_json_key_is_rejected(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_bytes(b'{"schema": 1, "schema": 1, "files": []}')

    with pytest.raises(ap.BaselineManifestError) as excinfo:
        ap._read_baseline(str(path))

    assert excinfo.value.code == "duplicate_json_key"


def test_non_utf8_baseline_is_rejected(tmp_path):
    path = tmp_path / "invalid-utf8.json"
    path.write_bytes(b"\xff\xfe\x00")

    with pytest.raises(ap.BaselineManifestError) as excinfo:
        ap._read_baseline(str(path))

    assert excinfo.value.code == "invalid_json"


def test_oversized_baseline_is_rejected(tmp_path, case, monkeypatch):
    _, baseline = case
    path = tmp_path / "large.json"
    path.write_bytes(guard._manifest_bytes(baseline))
    monkeypatch.setattr(ap, "_STRICT_AUDITOR", auditor)
    monkeypatch.setattr(auditor, "DEFAULT_MAX_MANIFEST_BYTES", 32)

    with pytest.raises(ap.BaselineManifestError) as excinfo:
        ap._read_baseline(str(path))

    assert excinfo.value.code == "manifest_too_large"


def test_valid_baseline_with_skipped_entries_remains_accepted(tmp_path):
    work = tmp_path / "work"
    guard._write(work / "small.txt", b"small")
    guard._write(work / "large.bin", b"x" * 64)
    archive = tmp_path / "base.tar"
    packed = ap.pack(str(work), str(archive), max_bytes=16)
    baseline_path = Path(packed["manifest"])

    mapping = ap._read_baseline(str(baseline_path))

    assert mapping == {"small.txt": guard._md5(b"small")}


def test_evidence_checker_accepts_fixed_evidence(tmp_path, capsys):
    evidence = guard.run("after")
    path = tmp_path / "after.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")

    assert guard.check(path) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "PASS"
    assert result["summary"]["expected_codes_matched"] == 12


def test_evidence_checker_rejects_relabelled_pre_fix_evidence(tmp_path, capsys):
    evidence = guard.run("after")
    evidence["label"] = "before"
    path = tmp_path / "relabelled.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")

    assert guard.check(path) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "FAIL"
    assert "label must be after" in result["errors"]


def test_evidence_checker_rejects_summary_drift(tmp_path, capsys):
    evidence = guard.run("after")
    evidence["summary"]["accepted"] = 1
    path = tmp_path / "drift.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")

    assert guard.check(path) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "FAIL"
    assert "malformed baselines were accepted" in result["errors"]


def test_evidence_checker_rejects_tool_hash_drift(tmp_path, capsys):
    evidence = guard.run("after")
    evidence["production_tool_sha256"] = "0" * 64
    path = tmp_path / "hash-drift.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")

    assert guard.check(path) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "FAIL"
    assert "production tool hash mismatch" in result["errors"]
