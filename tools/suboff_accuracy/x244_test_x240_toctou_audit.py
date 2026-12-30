from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/suboff_accuracy/x244_x240_toctou_audit.py"
SPEC = importlib.util.spec_from_file_location("x244_under_test", TOOL)
x244 = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(x244)


@pytest.fixture(scope="module")
def payload():
    return x244.run_audit(ROOT)


def _case(payload, case_id):
    return next(item for item in payload["results"] if item["id"] == case_id)


def test_schema_and_reviewed_commit(payload):
    assert payload["schema"] == "suboff-accuracy-x244-x240-toctou-audit/v1"
    assert payload["reviewed_commit"] == x244.PINNED_X240_COMMIT
    assert len(payload["reviewed_commit"]) == 40


def test_x240_baseline_is_reproduced(payload):
    assert payload["x240_baseline"]["reproduced"] is True
    summary = payload["x240_baseline"]["summary"]
    assert summary["n_invalid_cases"] == 12
    assert summary["n_honest_controls"] == 4
    assert summary["n_x154_false_accept"] == 11
    assert summary["n_x240_invalid_reject"] == 12
    assert summary["n_x240_honest_accept"] == 4


def test_case_counts(payload):
    assert payload["summary"]["n_invalid_cases"] == 12
    assert payload["summary"]["n_honest_controls"] == 4
    assert len(payload["results"]) == 16


def test_summary_thresholds(payload):
    summary = payload["summary"]
    assert summary["n_x240_false_accept"] == 12
    assert summary["n_x244_invalid_reject"] == 12
    assert summary["n_x244_honest_accept"] == 4
    assert summary["n_x240_honest_accept"] == 4
    assert summary["n_crashes"] == 0
    assert summary["thresholds_passed"] is True
    assert summary["target_gate_pass"] is False


@pytest.mark.parametrize("case", x244.INVALID_CASES, ids=lambda case: case["id"])
def test_each_invalid_case_is_false_accepted_by_x240(payload, case):
    result = _case(payload, case["id"])
    assert result["expected_valid"] is False
    assert result["x240"]["ok"] is True
    assert result["x240_false_accept"] is True


@pytest.mark.parametrize("case", x244.INVALID_CASES, ids=lambda case: case["id"])
def test_each_invalid_case_is_rejected_by_x244(payload, case):
    result = _case(payload, case["id"])
    assert result["x244"]["ok"] is False
    assert result["x244_false_accept"] is False
    assert result["x244"]["errors"]


@pytest.mark.parametrize("case", x244.HONEST_CASES, ids=lambda case: case["id"])
def test_each_honest_case_is_accepted_by_both_gates(payload, case):
    result = _case(payload, case["id"])
    assert result["expected_valid"] is True
    assert result["x240"]["ok"] is True
    assert result["x244"]["ok"] is True
    assert result["x240_false_reject"] is False
    assert result["x244_false_reject"] is False
    assert result["crashes"] == 0


@pytest.mark.parametrize(
    "case_id",
    [
        "x127_regular_code_substitution",
        "x62_regular_code_substitution",
        "x62_rewrites_x07_after_boundary_check",
        "x62_rewrites_report_after_load",
        "x62_rewrites_manifest_after_load",
        "x62_replaces_report_with_symlink_after_check",
        "x62_hardlinks_x07_after_check",
    ],
)
def test_tool_content_cases_are_bound_by_pinned_hash(payload, case_id):
    result = _case(payload, case_id)
    assert any("pinned SHA-256 mismatch" in error for error in result["x244"]["errors"])


@pytest.mark.parametrize(
    "case_id",
    [
        "postcheck_report_mutation",
        "postcheck_manifest_mutation",
        "postcheck_markdown_mutation",
        "postcheck_x07_hardlink",
    ],
)
def test_postcheck_cases_have_persistent_drift_evidence(payload, case_id):
    result = _case(payload, case_id)
    assert any("post-check" in error for error in result["x244"]["errors"])
    assert result["metadata"]["x244"]["crashed"] is False


def test_postcheck_report_is_physically_tampered(payload):
    result = _case(payload, "postcheck_report_mutation")
    assert result["metadata"]["x244"]["report_physical_validation"] is True


def test_postcheck_manifest_is_tampered(payload):
    result = _case(payload, "postcheck_manifest_mutation")
    assert result["metadata"]["x244"]["manifest_x244_tampered"] is True


def test_postcheck_x07_hardlink_changes_identity_not_bytes(payload):
    result = _case(payload, "postcheck_x07_hardlink")
    metadata = result["metadata"]["x244"][x244.X07_TOOL]
    assert metadata["nlink"] == 2
    assert metadata["sha256"] == x244.PINNED_TOOL_SHA256[x244.X07_TOOL]


def test_single_link_reader_accepts_regular_file(tmp_path):
    path = tmp_path / "regular.txt"
    path.write_text("ok", encoding="utf-8")
    snapshot = x244._read_single_link(tmp_path, "regular.txt")
    assert snapshot["data"] == b"ok"
    assert snapshot["bytes"] == 2
    assert snapshot["identity"][3] == 1


def test_single_link_reader_rejects_symlink(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    external = tmp_path / "external.txt"
    external.write_text("ok", encoding="utf-8")
    (root / "linked.txt").symlink_to(external)
    with pytest.raises(OSError):
        x244._read_single_link(root, "linked.txt")


def test_single_link_reader_rejects_hardlink(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    external = tmp_path / "external.txt"
    external.write_text("ok", encoding="utf-8")
    os.link(external, root / "linked.txt")
    with pytest.raises(ValueError, match="hard-linked"):
        x244._read_single_link(root, "linked.txt")


def test_cli_check_returns_zero_for_completed_audit():
    completed = subprocess.run(
        [sys.executable, str(TOOL), "check", "--source-repo", str(ROOT)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    summary = json.loads(completed.stdout)
    assert summary["n_x240_false_accept"] == 12
    assert summary["n_x244_invalid_reject"] == 12
    assert summary["thresholds_passed"] is True


def test_audit_has_no_remote_or_solver_work(payload):
    assert payload["scope"]["solver_steps"] == 0
    assert payload["scope"]["remote_jobs"] == 0
    assert payload["scope"]["gpu_jobs"] == 0
    assert payload["resource"]["remote_node_hours"] == 0.0
    assert payload["resource"]["gpu_jobs"] == 0


def test_markdown_render_is_deterministic(payload):
    rendered = x244.render_markdown(payload)
    assert rendered == x244.render_markdown(payload)
    assert "12/12" in rendered
    assert "request changes" in rendered


def test_reviewed_artifact_hashes_are_present(payload):
    assert set(payload["reviewed_artifacts"]) == {
        x244.X240_TOOL,
        x244.X154_TOOL,
        x244.X127_TOOL,
        x244.X62_TOOL,
        x244.X07_TOOL,
    }
    for digest in payload["reviewed_artifacts"].values():
        assert len(digest) == 64
    assert payload["reviewed_artifacts"][x244.X240_TOOL] == x244.PINNED_X240_SHA256


def test_payload_does_not_leak_temporary_paths(payload):
    rendered = json.dumps(payload, ensure_ascii=False)
    assert str(ROOT) not in rendered
    assert "x244_fixture_" not in rendered
    assert "external_report.json" not in rendered
    assert "external_x07" not in rendered
