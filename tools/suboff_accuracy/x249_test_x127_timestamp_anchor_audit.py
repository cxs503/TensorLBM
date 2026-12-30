"""Regression tests for the X249 X127 timestamp-anchor audit."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/suboff_accuracy/x249_x127_timestamp_anchor_audit.py"
EXPECTED_UTC = "2026-12-29T16:26:29.906949+00:00"
SPEC = importlib.util.spec_from_file_location("x249_under_test", TOOL)
x249 = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(x249)


@pytest.fixture(scope="module")
def payload():
    return x249.run_audit(ROOT, expected_generated_utc=EXPECTED_UTC)


def _invalid(payload, case_id):
    return next(item for item in payload["results"]["invalid"] if item["id"] == case_id)


def _honest(payload, case_id):
    return next(item for item in payload["results"]["honest"] if item["id"] == case_id)


def test_schema_and_reviewed_commit(payload):
    assert payload["schema"] == "suboff-accuracy-x249-x127-timestamp-anchor-audit/v1"
    assert payload["reviewed_commit"] == "28eff7742259017015b7e25f64b262992db3b835"
    assert payload["explicit_expected_generated_utc"] == EXPECTED_UTC


def test_predeclared_counts_and_thresholds(payload):
    summary = payload["summary"]
    assert summary["n_invalid_cases"] == 6
    assert summary["n_honest_controls"] == 4
    assert summary["n_x127_default_false_accept"] == 6
    assert summary["n_x249_original_anchor_reject"] == 6
    assert summary["n_x249_honest_accept"] == 4
    assert summary["n_valid_mutated_anchor_accept"] == 2
    assert summary["n_invalid_syntax_reject"] == 4
    assert summary["n_crashes"] == 0
    assert summary["thresholds_passed"] is True
    assert summary["target_gate_pass"] is False


@pytest.mark.parametrize("case", x249.TIMESTAMP_MUTATIONS, ids=lambda case: case["id"])
def test_default_path_false_accepts_each_timestamp_mutation(payload, case):
    result = _invalid(payload, case["id"])
    assert result["x127_default"]["ok"] is True
    assert result["x127_default_false_accept"] is True
    assert result["x249_original_anchor"]["ok"] is False
    assert result["x249_original_anchor_reject"] is True


@pytest.mark.parametrize("case", x249.TIMESTAMP_MUTATIONS, ids=lambda case: case["id"])
def test_mutated_anchor_delegation_matches_utc_validity(payload, case):
    result = _invalid(payload, case["id"])
    assert result["x249_mutated_anchor"]["ok"] is case["valid_utc"]
    if not case["valid_utc"]:
        assert result["x249_mutated_anchor"]["errors"]


@pytest.mark.parametrize("case", x249.HONEST_CASES, ids=lambda case: case["id"])
def test_honest_controls_are_accepted(payload, case):
    result = _honest(payload, case["id"])
    assert result["x249"]["ok"] is True
    assert result["x249_accept"] is True


def test_first_default_replay_uses_real_cli(payload):
    result = _invalid(payload, "forged_utc_offset")
    assert result["x127_default_mode"] == {"mode": "cli_audit", "returncode": 0}


def test_missing_anchor_is_a_structured_rejection():
    result = x249.validate(ROOT, expected_generated_utc=None)
    assert result["ok"] is False
    assert result["n_independent_checks"] == 1
    assert any("required" in error and "refused" in error for error in result["errors"])


def test_missing_anchor_never_calls_delegate():
    class ForbiddenGate:
        def validate_strict(self, *args, **kwargs):
            raise AssertionError("delegate must not be called without an anchor")

    result = x249.validate(ROOT, expected_generated_utc=None, x154_module=ForbiddenGate())
    assert result["ok"] is False


@pytest.mark.parametrize(
    "value",
    [
        "2001-02-03T04:05:06",
        "2001-02-03",
        "2001-02-03T04:05:06+14:00",
        " 2001-02-03T04:05:06+00:00 ",
        "",
        None,
    ],
)
def test_invalid_explicit_anchors_are_rejected_before_delegate(value):
    class ForbiddenGate:
        def validate_strict(self, *args, **kwargs):
            raise AssertionError("delegate must not be called with an invalid anchor")

    result = x249.validate(ROOT, expected_generated_utc=value, x154_module=ForbiddenGate())
    assert result["ok"] is False
    assert result["errors"]


def test_cli_requires_explicit_anchor():
    completed = subprocess.run(
        [sys.executable, str(TOOL), "validate", "--repo-root", str(ROOT)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 2
    assert "--expected-generated-utc" in completed.stderr


def test_cli_check_reproduces_predeclared_result():
    completed = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "check",
            "--source-repo",
            str(ROOT),
            "--expected-generated-utc",
            EXPECTED_UTC,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    summary = json.loads(completed.stdout)
    assert summary["n_x127_default_false_accept"] == 6
    assert summary["n_x249_original_anchor_reject"] == 6
    assert summary["n_x249_honest_accept"] == 4
    assert summary["thresholds_passed"] is True


def test_scope_has_no_solver_or_remote_work(payload):
    assert payload["scope"]["solver_steps"] == 0
    assert payload["scope"]["remote_jobs"] == 0
    assert payload["scope"]["gpu_jobs"] == 0
    assert payload["resource"]["remote_node_hours"] == 0.0
    assert payload["resource"]["solver_steps"] == 0


def test_reviewed_artifacts_are_hash_bound(payload):
    artifacts = payload["reviewed_artifacts"]
    assert set(artifacts) == {
        "x127_tool",
        "x154_tool",
        "x113_tool",
        "x07_report",
        "x07_markdown",
        "x62_manifest",
    }
    for artifact in artifacts.values():
        assert artifact["path"].startswith(("tools/", "docs/"))
        assert len(artifact["sha256"]) == 64


def test_committed_evidence_matches_reproduced_summary(payload):
    evidence = json.loads((ROOT / x249.AUDIT_JSON).read_text(encoding="utf-8"))
    assert evidence["summary"] == payload["summary"]
    assert evidence["reviewed_commit"] == payload["reviewed_commit"]
    assert evidence["explicit_expected_generated_utc"] == EXPECTED_UTC


def test_markdown_render_is_deterministic(payload):
    first = x249.render_markdown(payload)
    second = x249.render_markdown(payload)
    assert first == second
    assert "6/6" in first
    assert "request changes" in first
