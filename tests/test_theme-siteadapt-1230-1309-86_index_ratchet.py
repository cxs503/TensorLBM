"""Regression tests for the index-bound T15 tracked-artifact ratchet."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RATCHET_PATH = ROOT / "tools" / "theme-siteadapt-1230-0947-98_repo_hygiene_ratchet.py"
AUDIT_PATH = ROOT / "tools" / "theme-siteadapt-1230-1309-86_index_ratchet_audit.py"
POLICY_PATH = ROOT / "tools" / "theme-siteadapt-1230-0947-98_repo_hygiene_ratchet_policy.json"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


RATCHET = _load("theme_siteadapt_1230_1309_86_ratchet", RATCHET_PATH)
AUDIT = _load("theme_siteadapt_1230_1309_86_audit", AUDIT_PATH)


def _git(root: Path, *args: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    return result.stdout


@pytest.mark.parametrize(
    ("name", "setup", "mutate", "expected_kind"), AUDIT.PROBES
)
def test_predeclared_index_bypass_is_rejected(
    tmp_path: Path,
    name: str,
    setup,
    mutate,
    expected_kind: str,
) -> None:
    case = tmp_path / name
    case.mkdir()
    setup(case)
    before, _ = AUDIT.load_before(ROOT, AUDIT.DEFAULT_BEFORE_REF)
    policy = before.build_policy(case, max_bytes=1024)
    mutate(case)

    before_report = before.audit_repository(case, policy)
    after_report = RATCHET.audit_repository(case, policy)

    assert before_report["all_pass"] is True
    assert after_report["all_pass"] is False
    assert expected_kind in {item["kind"] for item in after_report["findings"]}
    assert RATCHET.validate_report(after_report)


@pytest.mark.parametrize(("name", "setup", "mutate"), AUDIT.CONTROLS)
def test_legal_index_control_remains_accepted(
    tmp_path: Path, name: str, setup, mutate
) -> None:
    case = tmp_path / name
    case.mkdir()
    setup(case)
    before, _ = AUDIT.load_before(ROOT, AUDIT.DEFAULT_BEFORE_REF)
    policy = before.build_policy(case, max_bytes=1024)
    mutate(case)

    report = RATCHET.audit_repository(case, policy)

    assert report["all_pass"] is True
    assert report["counts"]["total_findings"] == 0
    assert RATCHET.validate_report(report)


def test_live_repository_has_zero_index_findings() -> None:
    policy = RATCHET.load_policy(POLICY_PATH)
    report = RATCHET.audit_repository(ROOT, policy)

    assert report["all_pass"] is True
    assert report["counts"]["total_findings"] == 0
    assert report["counts"]["allowlist_entries"] == 556
    assert report["counts"]["heavy_tracked"] == 556
    assert RATCHET.validate_report(report)


def test_build_policy_hashes_index_not_restored_worktree(tmp_path: Path) -> None:
    AUDIT._setup_heavy(tmp_path)
    AUDIT._mutate_staged_drift_restored(tmp_path)

    policy = RATCHET.build_policy(tmp_path)
    entry = policy["allowlist"][0]

    assert entry["size_bytes"] == len(b"mutated-content")
    assert entry["sha256"] == hashlib.sha256(b"mutated-content").hexdigest()
    assert (tmp_path / "benchmarks/case/field.npz").read_bytes() == b"original"


def test_staged_deletion_reports_allowlist_stale(tmp_path: Path) -> None:
    AUDIT._setup_heavy(tmp_path)
    policy = RATCHET.build_policy(tmp_path)
    _git(tmp_path, "rm", "-q", "benchmarks/case/field.npz")

    report = RATCHET.audit_repository(tmp_path, policy)

    assert report["all_pass"] is False
    assert {item["kind"] for item in report["findings"]} == {"allowlist_stale"}


def test_unmerged_index_fails_closed(tmp_path: Path) -> None:
    AUDIT._setup_heavy(tmp_path)
    policy = RATCHET.build_policy(tmp_path)
    path = "benchmarks/case/field.npz"
    # Create three real blobs and install conflict stages directly in the index.
    oids = []
    for payload in (b"base", b"ours", b"theirs"):
        oid = subprocess.run(
            ["git", "-C", str(tmp_path), "hash-object", "-w", "--stdin"],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        ).stdout.decode("ascii").strip()
        oids.append(oid)
    index_info = "".join(
        f"100644 {oid} {stage}\t{path}\n"
        for stage, oid in enumerate(oids, start=1)
    ).encode("utf-8")
    result = subprocess.run(
        ["git", "-C", str(tmp_path), "update-index", "--index-info"],
        input=index_info,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")

    with pytest.raises(RATCHET.RatchetError, match="unmerged index entry"):
        RATCHET.audit_repository(tmp_path, policy)


def test_evidence_check_accepts_real_run_and_rejects_tamper(tmp_path: Path) -> None:
    evidence = AUDIT.run(ROOT)
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")

    assert AUDIT.check(path, ROOT) == []

    tampered = copy.deepcopy(evidence)
    tampered["summary"]["after_expected"] = 3
    path.write_text(json.dumps(tampered), encoding="utf-8")
    assert "summary mismatch" in AUDIT.check(path, ROOT)

    tampered = copy.deepcopy(evidence)
    tampered["probes"][0]["after_expected"] = False
    path.write_text(json.dumps(tampered), encoding="utf-8")
    assert any("after expectation failed" in item for item in AUDIT.check(path, ROOT))
