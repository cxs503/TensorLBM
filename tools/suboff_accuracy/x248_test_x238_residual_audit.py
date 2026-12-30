"""Focused tests for the X248 residual audit of X238."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = REPO_ROOT / "tools/suboff_accuracy/x248_x238_residual_audit.py"
SPEC = importlib.util.spec_from_file_location("x248_audit", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
x248 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x248)


@pytest.fixture(scope="module")
def audit():
    return x248.build_audit()


def test_target_identity_and_source_binding(audit):
    assert audit["target"]["commit"] == x248.TARGET_COMMIT
    hashes = audit["target"]["source_hashes"]
    assert set(hashes) == set(x248.SOURCE_PATHS)
    assert all(len(value) == 64 for value in hashes.values())
    assert len(audit["target"]["prereg_sha256"]) == 64


def test_summary_counts(audit):
    summary = audit["summary"]
    assert summary["n_numeric_cases"] == 5
    assert summary["n_target_numeric_defects"] == 5
    assert summary["n_reference_numeric_handled"] == 5
    assert summary["n_sidecar_mutations"] == 4
    assert summary["n_target_sidecar_false_accepts"] == 4
    assert summary["n_strict_sidecar_rejections"] == 4
    assert summary["n_ordinary_controls"] == 12
    assert summary["n_ordinary_within_tolerance"] == 12
    assert summary["n_valid_sidecar_controls"] == 2
    assert summary["n_valid_sidecar_equal"] == 2


@pytest.mark.parametrize("case", x248.NUMERIC_CASES, ids=[case["name"] for case in x248.NUMERIC_CASES])
def test_each_numeric_prediction_is_reproduced(audit, case):
    row = next(item for item in audit["numeric_cases"] if item["name"] == case["name"])
    assert row["target_defect"] is True
    assert row["reference_handled"] is True


@pytest.mark.parametrize("case", x248.SIDECAR_CASES, ids=[case["name"] for case in x248.SIDECAR_CASES])
def test_each_sidecar_prediction_is_reproduced(audit, case):
    row = next(item for item in audit["sidecar_mutations"] if item["name"] == case["name"])
    assert row["target_false_accept"] is True
    assert row["strict_rejected"] is True


def test_denominator_overflow_reference_is_nonzero():
    kwargs = dict(x248.NUMERIC_CASES[0]["kwargs"])
    assert x248.drag_coefficient(**kwargs) == 0.0
    assert x248.strict_drag_coefficient(**kwargs) == pytest.approx(2.727915724595086e-200, rel=1e-12)


def test_denominator_underflow_reference_is_finite():
    kwargs = dict(x248.NUMERIC_CASES[1]["kwargs"])
    with pytest.raises(ZeroDivisionError):
        x248.drag_coefficient(**kwargs)
    assert x248.strict_drag_coefficient(**kwargs) == pytest.approx(2.727915724595086e200, rel=1e-12)


def test_huge_integer_has_typed_reference_error():
    kwargs = dict(x248.NUMERIC_CASES[2]["kwargs"])
    with pytest.raises(OverflowError):
        x248.drag_coefficient(**kwargs)
    with pytest.raises(ValueError, match="finite float range"):
        x248.strict_drag_coefficient(**kwargs)


def test_dynamic_pressure_reference_avoids_intermediate_underflow():
    kwargs = dict(x248.NUMERIC_CASES[3]["kwargs"])
    with pytest.raises(ZeroDivisionError):
        x248.drag_coefficient(**kwargs)
    assert x248.strict_drag_coefficient(**kwargs) == pytest.approx(0.0006901703618631131, rel=1e-12)


def test_coefficient_overflow_is_rejected_by_reference():
    kwargs = dict(x248.NUMERIC_CASES[4]["kwargs"])
    assert math.isinf(x248.drag_coefficient(**kwargs))
    with pytest.raises(ValueError, match="overflows"):
        x248.strict_drag_coefficient(**kwargs)


def test_ordinary_controls_are_not_overrejected(audit):
    rows = audit["ordinary_controls"]
    assert all(row["within_tolerance"] for row in rows)
    assert audit["summary"]["max_ordinary_relative_error"] <= x248.REL_TOL
    assert audit["summary"]["max_ordinary_relative_error"] == pytest.approx(2.0228995465486987e-16, rel=1e-12)


def test_valid_sidecar_controls_are_accepted(audit):
    assert all(row["equal"] for row in audit["valid_sidecar_controls"])


def test_strict_loader_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "sidecar.json"
    path.write_text('{"r_over_l": 0.0583, "r_over_l": 0.1166}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        x248.strict_load_weight_sidecar(path)


def test_strict_loader_rejects_unused_nonfinite_constant(tmp_path):
    path = tmp_path / "sidecar.json"
    path.write_text('{"r_over_l": 0.0583, "unused": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        x248.strict_load_weight_sidecar(path)


def test_strict_loader_accepts_bare_valid_sidecar(tmp_path):
    path = tmp_path / "sidecar.json"
    path.write_text('{"r_over_l": 0.0583}', encoding="utf-8")
    assert x248.strict_load_weight_sidecar(path) == 0.0583


def test_reference_rejects_boolean_and_nonfinite():
    with pytest.raises(ValueError):
        x248.strict_drag_coefficient(True, 0.0583, 4.356, 0.06)
    with pytest.raises(ValueError):
        x248.strict_drag_coefficient(float("nan"), 0.0583, 4.356, 0.06)
    with pytest.raises(ValueError):
        x248.strict_drag_coefficient(1.0, 0.0583, 4.356, 0.0)


def test_expected_findings_and_gate_disposition(audit):
    assert audit["expected_findings_reproduced"] is True
    assert audit["reference_gate_pass"] is True
    assert audit["target_gate_pass"] is False
    assert audit["disposition"] == "request_changes_to_X238_before_reuse_as_SP1_normalization_authority"


def test_scope_has_no_solver_or_remote_work(audit):
    scope = audit["scope"]
    assert scope["solver_steps"] == 0
    assert scope["remote_jobs"] == 0
    assert scope["gpu_jobs"] == 0
    assert scope["node_hours"] == 0.0
    assert scope["physical_accuracy_claim"] is False


def test_physical_error_is_not_evaluated(audit):
    judgment = audit["error_judgment"]
    assert judgment["physical_C_T_error_vs_0.003142"] == "not_evaluated_no_solver_run"
    assert judgment["within_3_percent"] == "not_evaluated"
    assert "flow-solver run" in audit["checks_not_run"]
    assert "different-model independent review" in audit["checks_not_run"]


def test_audit_is_deterministic(audit):
    fresh = x248.build_audit()
    assert x248._canonical_sha256(fresh) == x248._canonical_sha256(audit)


def test_committed_evidence_matches_fresh(audit):
    stored = x248.load_json_strict(x248.DEFAULT_OUT)
    assert x248._tree_errors(stored, audit) == []


def test_check_cli_returns_zero_for_reproducible_audit(capsys):
    assert x248.main(["--check"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["target_gate_pass"] is False
    assert payload["reference_gate_pass"] is True


def test_markdown_contains_required_review_sections(audit):
    text = x248.render_markdown(audit)
    assert "5/5" in text
    assert "4/4" in text
    assert "12/12" in text
    assert "Request changes" not in text  # report is Chinese; disposition is machine-readable in JSON
    assert "请求在 X238" in text
    assert "未评估" in text
    assert "待独立复核" in text


def test_audit_json_has_no_nonfinite_values(audit):
    encoded = json.dumps(audit, allow_nan=False)
    assert json.loads(encoded)["schema"] == x248.SCHEMA
