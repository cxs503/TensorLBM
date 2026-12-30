from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "theme-siteadapt-1230-0055-49_same_inode_guard.py"
PRE_FIX = ROOT / "docs" / "theme-siteadapt-1230-0055-49" / "pre_fix.json"

_SPEC = importlib.util.spec_from_file_location("same_inode_guard_tests", SCRIPT)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError("cannot load same-inode guard")
guard = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(guard)
ap = guard._load_pack_tool()


@pytest.fixture(scope="module")
def evidence(tmp_path_factory) -> dict:
    result = guard.run("fixed")
    path = tmp_path_factory.mktemp("same-inode-evidence-") / "evidence.json"
    path.write_text(json.dumps(result), encoding="utf-8")
    assert guard.check(path)["status"] == "PASS"
    return result


def _row(evidence: dict, name: str) -> dict:
    return next(item for item in evidence["races"] if item["name"] == name)


def _archive_with_expected(root: Path, original: bytes) -> tuple[Path, dict]:
    work = root / "work"
    work.mkdir(parents=True)
    (work / "payload.bin").write_bytes(original)
    archive = root / "artifact.tar"
    packed = ap.pack(str(work), str(archive))
    manifest = json.loads(Path(packed["manifest"]).read_text(encoding="utf-8"))
    expected = {entry["path"]: entry for entry in manifest["files"]}
    return archive, expected


def test_predeclared_contract_has_two_real_races(evidence):
    assert evidence["task_key"] == guard.TASK_KEY
    assert evidence["payload_bytes"] == 2 * 1024 * 1024
    assert [row["name"] for row in evidence["races"]] == [
        "after_verify",
        "before_destination",
    ]
    assert all(row["strict"] is True for row in evidence["races"])


def test_after_verify_tamper_fails_closed(evidence):
    row = _row(evidence, "after_verify")
    assert row["status"] == "REJECTED"
    assert row["error_type"] == "IntegrityError"
    assert row["destination_preserved"] is True
    assert row["unverified_bytes"] == 0


def test_before_destination_tamper_extracts_original_snapshot(evidence):
    row = _row(evidence, "before_destination")
    assert row["status"] == "ACCEPTED"
    assert row["original_extracted"] is True
    assert row["evil_extracted"] is False
    assert row["unverified_bytes"] == 0


def test_summary_has_no_unsafe_accepts(evidence):
    assert evidence["summary"] == {
        "race_cases": 2,
        "rejected": 1,
        "accepted": 1,
        "unsafe_accepts": 0,
        "unverified_bytes": 0,
        "destination_preserved": 1,
        "valid_roundtrips_passed": 6,
    }


@pytest.mark.parametrize("name", ["after_verify", "before_destination"])
def test_each_race_injection_really_ran(evidence, name):
    row = _row(evidence, name)
    assert row["injection"]["called"] is True
    assert row["injection"]["hook"] == name


@pytest.mark.parametrize("suffix", [".tar", ".tar.gz"])
@pytest.mark.parametrize("kind", ["empty", "single", "nested_unicode"])
def test_valid_roundtrips_remain_byte_exact(evidence, suffix, kind):
    row = next(
        item
        for item in evidence["valid_roundtrips"]
        if item["suffix"] == suffix and item["kind"] == kind
    )
    assert row["status"] == "PASS"
    assert row["files"] == row["packed_files"]


def test_evidence_checker_accepts_fixed_evidence(evidence, tmp_path):
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")
    result = guard.check(path)
    assert result["status"] == "PASS"
    assert result["errors"] == []


def test_evidence_checker_rejects_summary_drift(evidence, tmp_path):
    changed = copy.deepcopy(evidence)
    changed["summary"]["unverified_bytes"] = 1
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    assert guard.check(path)["status"] == "FAIL"


def test_evidence_checker_rejects_tool_hash_drift(evidence, tmp_path):
    changed = copy.deepcopy(evidence)
    changed["tool_sha256"] = "0" * 64
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    errors = guard.check(path)["errors"]
    assert any("tool hash" in item for item in errors)


def test_evidence_checker_rejects_pre_fix_artifact():
    result = guard.check(PRE_FIX)
    assert result["status"] == "FAIL"
    assert "label must be fixed" in result["errors"]


def test_cli_writes_and_checks_reproducible_evidence(tmp_path):
    output = tmp_path / "evidence.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    generated = subprocess.run(
        [sys.executable, str(SCRIPT), "--label", "fixed", "--out", str(output)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert generated.returncode == 0, generated.stderr[-1000:]
    checked = subprocess.run(
        [sys.executable, str(SCRIPT), "--check", str(output)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert checked.returncode == 0, checked.stderr[-1000:]
    assert json.loads(checked.stdout)["status"] == "PASS"


def test_private_snapshot_is_unnamed_on_posix(tmp_path):
    original, _ = guard._payloads()
    archive, expected = _archive_with_expected(tmp_path, original)
    archive_file, opened_stat = ap._open_archive_snapshot(str(archive), strict=True)
    snapshot_file = None
    try:
        ap._verify_archive_snapshot(str(archive), archive_file, expected, opened_stat)
        snapshot_file = ap._copy_verified_snapshot(archive_file, expected)
        if os.name != "nt":
            assert not isinstance(snapshot_file.name, (str, os.PathLike))
    finally:
        archive_file.close()
        if snapshot_file is not None:
            snapshot_file.close()

def test_private_snapshot_reverifies_tampered_copy(tmp_path):
    original, evil = guard._payloads()
    archive, expected = _archive_with_expected(tmp_path, original)
    archive_file, opened_stat = ap._open_archive_snapshot(str(archive), strict=True)
    try:
        ap._verify_archive_snapshot(str(archive), archive_file, expected, opened_stat)
        guard._tamper_in_place(archive, original, evil)
        with pytest.raises(ap.IntegrityError):
            ap._copy_verified_snapshot(archive_file, expected)
    finally:
        archive_file.close()


def test_private_snapshot_is_independent_of_later_source_writes(tmp_path):
    original, evil = guard._payloads()
    archive, expected = _archive_with_expected(tmp_path, original)
    archive_file, opened_stat = ap._open_archive_snapshot(str(archive), strict=True)
    snapshot_file = None
    try:
        ap._verify_archive_snapshot(str(archive), archive_file, expected, opened_stat)
        snapshot_file = ap._copy_verified_snapshot(archive_file, expected)
        guard._tamper_in_place(archive, original, evil)
        snapshot_file.seek(0)
        with tarfile.open(fileobj=snapshot_file, mode="r:*") as handle:
            extracted = handle.extractfile("payload.bin").read()
        assert extracted == original
        assert extracted != evil
    finally:
        archive_file.close()
        if snapshot_file is not None:
            snapshot_file.close()



def test_strict_audit_to_manifest_reload_same_inode_swap_is_rejected(tmp_path, monkeypatch):
    original, evil = guard._payloads()
    good, _ = _archive_with_expected(tmp_path / "good", original)
    evil_archive, _ = _archive_with_expected(tmp_path / "evil", evil)
    dest = tmp_path / "dest"
    guard._write(dest / "sentinel.txt", guard.SENTINEL)
    real_validate = ap._validate_strict_contract

    def validate_then_overwrite(*args, **kwargs):
        result = real_validate(*args, **kwargs)
        good.write_bytes(evil_archive.read_bytes())
        return result

    monkeypatch.setattr(ap, "_validate_strict_contract", validate_then_overwrite)
    with pytest.raises(ap.ArchiveChangedError):
        ap.unpack(str(good), str(dest), strict=True)
    assert guard._tree(dest) == {"sentinel.txt": guard.SENTINEL}


def test_copy_time_same_inode_tamper_is_rejected(tmp_path, monkeypatch):
    original, evil = guard._payloads()
    archive, expected = _archive_with_expected(tmp_path, original)
    archive_file, opened_stat = ap._open_archive_snapshot(str(archive), strict=True)
    real_copyfileobj = ap.shutil.copyfileobj

    def copy_then_tamper(source, output, length):
        output.write(source.read(length))
        guard._tamper_in_place(archive, original, evil)
        real_copyfileobj(source, output, length)

    monkeypatch.setattr(ap.shutil, "copyfileobj", copy_then_tamper)
    try:
        ap._verify_archive_snapshot(str(archive), archive_file, expected, opened_stat)
        with pytest.raises(ap.IntegrityError):
            ap._copy_verified_snapshot(archive_file, expected)
    finally:
        archive_file.close()

def test_snapshot_copy_failure_closes_temporary_file(tmp_path, monkeypatch):
    original, _ = guard._payloads()
    archive, expected = _archive_with_expected(tmp_path, original)
    archive_file, _ = ap._open_archive_snapshot(str(archive), strict=True)
    created = []
    real_temporary_file = ap.tempfile.TemporaryFile

    def recording_temporary_file(*args, **kwargs):
        handle = real_temporary_file(*args, **kwargs)
        created.append(handle)
        return handle

    def fail_copy(*args, **kwargs):
        raise OSError("injected copy failure")

    monkeypatch.setattr(ap.tempfile, "TemporaryFile", recording_temporary_file)
    monkeypatch.setattr(ap.shutil, "copyfileobj", fail_copy)
    try:
        with pytest.raises(OSError, match="injected copy failure"):
            ap._copy_verified_snapshot(archive_file, expected)
        assert len(created) == 1
        assert created[0].closed is True
    finally:
        archive_file.close()


def test_unpack_closes_private_snapshot_after_success(tmp_path, monkeypatch):
    original, _ = guard._payloads()
    archive, _ = _archive_with_expected(tmp_path, original)
    created = []
    real_copy = ap._copy_verified_snapshot

    def recording_copy(*args, **kwargs):
        handle = real_copy(*args, **kwargs)
        created.append(handle)
        return handle

    monkeypatch.setattr(ap, "_copy_verified_snapshot", recording_copy)
    ap.unpack(str(archive), str(tmp_path / "dest"), strict=True)
    assert len(created) == 1
    assert created[0].closed is True


def test_unpack_closes_private_snapshot_after_destination_failure(tmp_path, monkeypatch):
    original, _ = guard._payloads()
    archive, _ = _archive_with_expected(tmp_path, original)
    dest = tmp_path / "dest"
    (dest / "payload.bin").mkdir(parents=True)
    created = []
    real_copy = ap._copy_verified_snapshot

    def recording_copy(*args, **kwargs):
        handle = real_copy(*args, **kwargs)
        created.append(handle)
        return handle

    monkeypatch.setattr(ap, "_copy_verified_snapshot", recording_copy)
    with pytest.raises(ap.ArtifactHygieneError):
        ap.unpack(str(archive), str(dest), strict=True)
    assert len(created) == 1
    assert created[0].closed is True


@pytest.mark.parametrize("name", ["after_verify", "before_destination"])
def test_legacy_mode_has_the_same_inode_guard(tmp_path, name):
    original, evil = guard._payloads()
    row = guard._run_race(tmp_path, ap, name, original, evil, strict=False)
    assert row["injection"]["called"] is True
    assert row["unverified_bytes"] == 0
    if name == "after_verify":
        assert row["status"] == "REJECTED"
        assert row["error_type"] == "IntegrityError"
        assert row["destination_preserved"] is True
    else:
        assert row["status"] == "ACCEPTED"
        assert row["original_extracted"] is True
        assert row["evil_extracted"] is False
