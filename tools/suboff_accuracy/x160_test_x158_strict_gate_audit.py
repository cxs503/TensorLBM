"""Regression tests for the X160 adversarial audit of X158."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import x160_x158_strict_gate_audit as x160  # noqa: E402


@pytest.fixture(scope="module")
def original():
    return x160.load_json_strict(x160.REPO_ROOT / x160.ARTIFACT_REL)


@pytest.fixture(scope="module")
def base(original):
    return x160.normalized_control(original)


@pytest.fixture(scope="module")
def payload():
    return x160.build_payload()


def test_defect_is_reproduced(payload):
    summary = payload["summary"]
    assert summary["n_mutations"] == 13
    assert summary["n_x158_false_accept"] == 13
    assert summary["n_x160_strict_rejection"] == 13
    assert summary["n_controls"] == 4
    assert summary["n_x160_control_accept"] == 4
    assert summary["defect_reproduced"] is True


@pytest.mark.parametrize("name", x160.ARTIFACT_MUTATIONS)
def test_predeclared_artifact_mutation_is_false_accepted_by_x158_and_rejected_by_x160(
    base, payload, name
):
    row = next(row for row in payload["mutations"] if row["mutation"] == name)
    assert row["x158_accepted"] is True
    assert row["x160_rejected"] is True
    assert row["x160_errors"]


def test_no_git_source_commit_is_false_accepted_by_x158_and_rejected_by_x160(payload):
    row = next(row for row in payload["mutations"] if row["mutation"] == "no_git_source_commit")
    assert row["x158_accepted"] is True
    assert row["artifact_source_commit"] is None
    assert row["target_source_commit"] is None
    assert row["x160_rejected"] is True


@pytest.mark.parametrize("name", x160.LEGAL_CONTROLS)
def test_legal_control_is_accepted(base, payload, name):
    row = next(row for row in payload["controls"] if row["control"] == name)
    assert row["x160_accepted"] is True
    assert row["x160_errors"] == []
    assert x160.strict_validate_artifact(x160.make_legal_control(name, base)) == []


def test_results_anchor_mismatch_is_rejected_independently(base, tmp_path):
    root = x160._results_anchor_mismatch_root(x160.REPO_ROOT)
    try:
        mutated = x160.mutate_artifact("results_anchor_mismatch", base)
        assert x160.x158.validate_artifact(mutated, root) == []
        errors = x160.strict_validate_artifact(mutated, root)
        assert any("anchor does not match" in error for error in errors)
    finally:
        import shutil

        shutil.rmtree(root)


def test_warmup_window_conflict_is_rejected(base):
    mutated = x160.mutate_artifact("warmup_window_conflict", base)
    errors = x160.strict_validate_artifact(mutated)
    assert any("warmup_steps conflicts" in error for error in errors)


@pytest.mark.parametrize(
    "value", [-1, True, 1.0, 1201, None]
)
def test_window_start_requires_strict_in_range_integer(base, value):
    mutated = copy.deepcopy(base)
    mutated["benchmark_meta"]["window_start_steps"] = value
    assert x160.strict_validate_artifact(mutated)


def test_missing_count_metadata_is_rejected(base):
    for field in ("total_steps", "n_series_samples"):
        mutated = copy.deepcopy(base)
        del mutated["benchmark_meta"][field]
        assert any(field in error for error in x160.strict_validate_artifact(mutated))


def test_anchor_reynolds_binding_is_enforced(base):
    for name in ("wrong_re_anchor", "wrong_config_reynolds"):
        mutated = x160.mutate_artifact(name, base)
        assert x160.strict_validate_artifact(mutated)


def test_effective_sample_count_requires_float(base):
    mutated = x160.mutate_artifact("effective_sample_count_float_to_int", base)
    errors = x160.strict_validate_artifact(mutated)
    assert any("effective_sample_count" in error for error in errors)


@pytest.mark.parametrize(
    "left,right,expected",
    [
        (True, 1, False),
        (1, 1.0, False),
        ({"a": [1, True]}, {"a": [1.0, True]}, False),
        ({"a": [1, True]}, {"a": [1, True]}, True),
    ],
)
def test_strict_equal_has_no_python_coercion(left, right, expected):
    assert x160.strict_equal(left, right) is expected


def test_strict_equal_rejects_nonfinite_float():
    assert x160.strict_equal(math.inf, math.inf) is False
    assert x160.strict_equal(math.nan, math.nan) is False


def test_strict_json_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        x160.load_json_strict(path)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_strict_json_rejects_nonfinite_and_overflow(tmp_path, token):
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a": ' + token + "}", encoding="utf-8")
    with pytest.raises(ValueError):
        x160.load_json_strict(path)


@pytest.mark.parametrize(
    "value,expected",
    [
        ("a" * 40, True),
        ("A" * 40, False),
        ("a" * 39, False),
        (None, False),
        ("g" * 40, False),
    ],
)
def test_source_commit_contract(value, expected):
    actual = bool(x160.COMMIT_RE.fullmatch(value)) if isinstance(value, str) else False
    assert actual is expected


def test_strict_check_evidence_accepts_real_x158_evidence():
    assert x160.strict_check_evidence(
        x160.REPO_ROOT / x160.x158.EVIDENCE_REL,
        x160.REPO_ROOT / x160.x158.MARKDOWN_REL,
    )


def test_protocol_eligibility_is_diagnostic_and_false_for_archive(base):
    eligibility = x160.protocol_eligibility(base)
    assert eligibility["eligible"] is False
    assert eligibility["flow_through_steps"] == pytest.approx(1333.3333333333335)
    assert eligibility["warmup_ftt"] == pytest.approx(0.45)
    assert eligibility["window_fraction"] == pytest.approx(0.5)
    assert eligibility["n_ftt_blocks"] == 0
    assert eligibility["half_mean_drift_pct"] > 2.0
    assert eligibility["linear_trend_pct"] > 1.0
    assert eligibility["confidence95_half_width_pct"] > 1.0


def test_scope_makes_no_physical_claim(payload):
    assert payload["scope"] == {
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "physical_validation": False,
        "ct_normalization": "not_applicable_static_evidence_audit",
        "threat_model": "One evidence-contract field is changed at a time; harmless metadata controls are retained.",
    }


def test_findings_are_severity_ranked(payload):
    assert [item["id"] for item in payload["findings"]] == [
        "X160-F1",
        "X160-F2",
        "X160-F3",
        "X160-F4",
    ]
    assert [item["severity"] for item in payload["findings"]] == [
        "high",
        "high",
        "medium",
        "high",
    ]


def test_target_and_prereg_are_bound(payload):
    assert x160.COMMIT_RE.fullmatch(payload["target"]["commit"])
    assert x160.SHA256_RE.fullmatch(payload["target"]["sha256"])
    assert x160.SHA256_RE.fullmatch(payload["prereg"]["sha256"])


def test_evidence_files_exist_and_are_bounded():
    for rel in (x160.EVIDENCE_REL, x160.MARKDOWN_REL, x160.PREREG_REL):
        path = x160.REPO_ROOT / rel
        assert path.is_file()
        assert path.stat().st_size < 5_000_000


def test_cli_check_target_returns_expected_failure_code():
    proc = subprocess.run(
        [sys.executable, "tools/suboff_accuracy/x160_x158_strict_gate_audit.py", "--check-target"],
        cwd=x160.REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["defect_reproduced"] is True


def test_cli_check_evidence_returns_zero():
    proc = subprocess.run(
        [sys.executable, "tools/suboff_accuracy/x160_x158_strict_gate_audit.py", "--check-evidence"],
        cwd=x160.REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["evidence_reproduces"] is True


def test_markdown_contains_key_numbers_and_limits(payload):
    text = x160.render_markdown(payload)
    assert "13/13" in text
    assert "4/4" in text
    assert "physical" in text
    assert "待独立复核" in text
