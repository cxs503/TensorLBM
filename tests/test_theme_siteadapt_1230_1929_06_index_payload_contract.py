"""Tests for the strict index-payload contract gate (T15 residual audit)."""

from __future__ import annotations

import copy
import importlib.util
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = (
    REPO_ROOT
    / "tools"
    / "theme-siteadapt-1230-1929-06_index_payload_contract.py"
)


def _load_tool():
    spec = importlib.util.spec_from_file_location(
        "theme_siteadapt_1230_1929_06_tool", TOOL_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the contract tool")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TOOL = _load_tool()


def _live_report():
    legacy = TOOL._legacy_ratchet()
    snapshot = TOOL._snapshot_ratchet()
    policy = legacy.load_policy(REPO_ROOT / TOOL.LEGACY_POLICY_REL)
    snapshot_policy = snapshot.load_policy(REPO_ROOT / TOOL.SNAPSHOT_POLICY_REL)
    return TOOL.audit_repository(REPO_ROOT, policy, snapshot_policy)


def test_live_repository_clean_and_report_valid():
    report = _live_report()
    assert TOOL.validate_report(report) is True
    assert report["all_pass"] is True
    assert report["findings"] == []
    assert report["counts"]["total_findings"] == 0
    assert report["counts"]["intent_to_add"] == 0
    assert report["counts"]["unsupported_mode"] == 0
    assert report["counts"]["allowlist_entries"] == 556
    assert report["counts"]["heavy_tracked"] == 556
    assert report["counts"]["tracked_entries"] > 20000


def test_audit_matrix_legacy_false_accepts_and_strict_rejections():
    evidence = TOOL.run_audit()
    assert TOOL.validate_audit(evidence) == []
    summary = evidence["summary"]
    assert summary["illegal_total"] == len(TOOL.ILLEGAL_CASES) == 14
    assert summary["legacy_false_accepts"] == 14
    assert summary["strict_rejects"] == 14
    assert summary["control_total"] == len(TOOL.CONTROL_CASES) == 6
    assert summary["legacy_accept_controls"] == 6
    assert summary["strict_accept_controls"] == 6
    assert summary["payloads_materialized"] == 5
    materialized = {row["case"]: row["committed_payload_bytes"] for row in summary["materialized"]}
    for name in (
        "ita_oversize_json_21mb",
        "ita_oversize_csv_21mb",
        "ita_oversize_md_21mb",
        "ita_oversize_nested_txt_21mb",
    ):
        assert materialized[name] == 21 * 1024 * 1024
    assert materialized["ita_in_case_snapshot_dir_1mb"] == 1024 * 1024
    for row in evidence["illegal_cases"]:
        assert row["legacy"]["all_pass"] is True
        assert row["legacy"]["error_types"] == []
        assert row["strict"]["all_pass"] is False
        assert row["strict"]["valid_report"] is True
        assert row["expected_strict_kind"] in row["strict"]["finding_kinds"]
    for row in evidence["control_cases"]:
        assert row["legacy_accepted"] is True
        assert row["strict_accepted"] is True
    supplementary = evidence["supplementary_cases"][0]
    assert supplementary["legacy_rejected"] is True
    assert supplementary["strict_rejected"] is True


def test_report_validator_rejects_tampering():
    report = _live_report()
    assert TOOL.validate_report(report) is True

    mutations = []
    item = copy.deepcopy(report)
    item["schema_version"] = True
    mutations.append(item)

    item = copy.deepcopy(report)
    item["counts"]["tracked_entries"] = True
    mutations.append(item)

    item = copy.deepcopy(report)
    item["counts"]["total_findings"] = 1
    mutations.append(item)

    item = copy.deepcopy(report)
    item["all_pass"] = False
    mutations.append(item)

    item = copy.deepcopy(report)
    item["extra"] = 1
    mutations.append(item)

    item = copy.deepcopy(report)
    item["policy"]["max_bytes"] = 20971520.0
    mutations.append(item)

    item = copy.deepcopy(report)
    item["findings"] = [
        {"kind": "unknown_kind", "path": "x", "reason": "r"},
    ]
    mutations.append(item)

    item = copy.deepcopy(report)
    item["counts"]["total_findings"] = 1
    item["findings"] = [{"kind": "allowlist_stale", "reason": "r"}]
    item["all_pass"] = False
    item["counts"]["allowlist_stale"] = 1
    mutations.append(item)

    item = copy.deepcopy(report)
    item["counts"]["intent_to_add"] = 1
    item["counts"]["total_findings"] = 1
    item["all_pass"] = False
    item["findings"] = [
        {
            "kind": "intent_to_add_unbound",
            "path": "payload.json",
            "reason": "r",
            "worktree_size_bytes": 1,
            "mode": "100644",
        }
    ]
    mutations.append(item)

    results = [TOOL.validate_report(candidate) for candidate in mutations]
    assert results == [False] * len(mutations)


def test_flags_parser_distinguishes_ita_from_empty_file():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "repo"
        TOOL._init_repo(root)
        TOOL._write(root, "empty.txt", b"")
        TOOL._git(root, ["add", "empty.txt"])
        TOOL._write(root, "payload.json", b"payload")
        TOOL._git(root, ["add", "-N", "payload.json"])
        flags = TOOL.parse_index_flags(root)
        assert flags["empty.txt"] & TOOL.ITA_FLAG == 0
        assert flags["src/mod.py"] & TOOL.ITA_FLAG == 0
        assert flags["payload.json"] & TOOL.ITA_FLAG != 0
        entries = TOOL._legacy_ratchet().index_entries(root)
        assert {entry["path"] for entry in entries} == set(flags)


def test_heavy_classification_case_insensitive_and_singular_separation():
    legacy = TOOL._legacy_ratchet()
    policy = legacy.load_policy(REPO_ROOT / TOOL.LEGACY_POLICY_REL)
    assert TOOL.classify_heavy_path("Snapshots/field.json", policy) == (
        True,
        "snapshot_dir",
        False,
    )
    assert TOOL.classify_heavy_path("RESTART/state.json", policy) == (
        True,
        "snapshot_dir",
        False,
    )
    assert TOOL.classify_heavy_path("snapshots/keep.json", policy) == (
        True,
        "snapshot_dir",
        False,
    )
    assert TOOL.classify_heavy_path("development/snapshot/data.json", policy) == (
        True,
        "snapshot_dir",
        True,
    )
    assert TOOL.classify_heavy_path("models/weights.NPZ", policy) == (
        True,
        "suffix",
        False,
    )
    assert TOOL.classify_heavy_path("src/mod.py", policy) == (False, None, False)
