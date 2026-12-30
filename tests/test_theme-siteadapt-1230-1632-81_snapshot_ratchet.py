"""Regression tests for the singular-snapshot supplemental ratchet."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "theme-siteadapt-1230-1632-81_snapshot_ratchet.py"
POLICY_PATH = ROOT / "tools" / "theme-siteadapt-1230-1632-81_snapshot_policy.json"


def _load():
    spec = importlib.util.spec_from_file_location("theme_siteadapt_1230_1632_81_snapshot", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


SNAPSHOT = _load()


def _git(root: Path, *args: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    return result.stdout


def _init_repo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "ratchet@example.invalid")
    _git(root, "config", "user.name", "Snapshot Test")
    (root / "src").mkdir()
    (root / "src" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "initial")


def _add(root: Path, relative: str, data: bytes) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    _git(root, "add", relative)


def test_live_repository_matches_frozen_singular_snapshot_inventory() -> None:
    policy = SNAPSHOT.load_policy(POLICY_PATH)
    report = SNAPSHOT.audit_repository(ROOT, policy)
    assert report["all_pass"] is True
    assert report["counts"] == {
        "tracked_snapshot_entries": 8,
        "oversize_snapshot_tracked": 0,
        "total_findings": 0,
    }
    assert SNAPSHOT.validate_report(report)


def test_new_singular_snapshot_file_is_rejected(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    policy = SNAPSHOT.build_policy(tmp_path, max_bytes=1024)
    _add(tmp_path, "snapshot/state.json", b"{}")
    report = SNAPSHOT.audit_repository(tmp_path, policy)
    assert report["all_pass"] is False
    assert {item["kind"] for item in report["findings"]} == {"snapshot_inventory_drift"}
    assert SNAPSHOT.validate_report(report)


def test_modified_singular_snapshot_file_is_rejected(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _add(tmp_path, "snapshot/state.json", b"old")
    _git(tmp_path, "commit", "-q", "-m", "snapshot baseline")
    policy = SNAPSHOT.build_policy(tmp_path, max_bytes=1024)
    _add(tmp_path, "snapshot/state.json", b"new")
    report = SNAPSHOT.audit_repository(tmp_path, policy)
    assert report["all_pass"] is False
    assert report["findings"][0]["kind"] == "snapshot_inventory_drift"


def test_deleted_singular_snapshot_file_is_rejected(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _add(tmp_path, "snapshot/state.json", b"old")
    _git(tmp_path, "commit", "-q", "-m", "snapshot baseline")
    policy = SNAPSHOT.build_policy(tmp_path, max_bytes=1024)
    _git(tmp_path, "rm", "-q", "snapshot/state.json")
    report = SNAPSHOT.audit_repository(tmp_path, policy)
    assert report["all_pass"] is False
    assert report["findings"][0]["kind"] == "snapshot_inventory_drift"


def test_plural_snapshot_directory_is_left_to_legacy_ratchet(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    policy = SNAPSHOT.build_policy(tmp_path, max_bytes=1024)
    _add(tmp_path, "snapshots/state.json", b"{}")
    report = SNAPSHOT.audit_repository(tmp_path, policy)
    assert report["all_pass"] is True
    assert report["counts"]["tracked_snapshot_entries"] == 0


def test_oversize_singular_snapshot_file_is_rejected(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _add(tmp_path, "snapshot/state.bin", b"x" * 2048)
    _git(tmp_path, "commit", "-q", "-m", "oversize snapshot")
    policy = SNAPSHOT.build_policy(tmp_path, max_bytes=1024)
    report = SNAPSHOT.audit_repository(tmp_path, policy)
    assert report["all_pass"] is False
    assert {item["kind"] for item in report["findings"]} == {"oversize_snapshot_tracked"}


def test_policy_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    raw = POLICY_PATH.read_text(encoding="utf-8")
    raw = raw.replace('"entry_count": 8,', '"entry_count": 1, "entry_count": 8,', 1)
    path = tmp_path / "duplicate.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(SNAPSHOT.SnapshotError, match="duplicate JSON key"):
        SNAPSHOT.load_policy(path)


def test_policy_loader_rejects_nonfinite_constant(tmp_path: Path) -> None:
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    policy["extra"] = float("nan")
    path = tmp_path / "nonfinite.json"
    path.write_text(json.dumps(policy), encoding="utf-8")
    with pytest.raises(SNAPSHOT.SnapshotError, match="non-finite JSON constant"):
        SNAPSHOT.load_policy(path)


@pytest.mark.parametrize(
    "mutation",
    ("extra", "task_key", "directory", "raised_cap", "bad_digest", "negative_count"),
)
def test_policy_loader_rejects_contract_mutations(tmp_path: Path, mutation: str) -> None:
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    if mutation == "extra":
        policy["extra"] = 1
    elif mutation == "task_key":
        policy["task_key"] = "wrong"
    elif mutation == "directory":
        policy["snapshot_dir_name"] = "snapshots"
    elif mutation == "raised_cap":
        policy["max_bytes"] = SNAPSHOT.DEFAULT_MAX_BYTES * 2
    elif mutation == "bad_digest":
        policy["inventory_sha256"] = "g" * 64
    else:
        policy["entry_count"] = -1
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(policy), encoding="utf-8")
    with pytest.raises(SNAPSHOT.SnapshotError):
        SNAPSHOT.load_policy(path)


def test_report_validator_rejects_count_tamper() -> None:
    report = SNAPSHOT.audit_repository(ROOT, SNAPSHOT.load_policy(POLICY_PATH))
    tampered = copy.deepcopy(report)
    tampered["counts"]["total_findings"] = 1
    assert SNAPSHOT.validate_report(tampered) is False
