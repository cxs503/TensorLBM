from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = REPO_ROOT / "tools/suboff_accuracy/x123_x118_adversarial_audit.py"
SPEC = importlib.util.spec_from_file_location("x123_audit", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
x123 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x123)


@pytest.fixture(scope="module")
def snapshot():
    return x123.load_json_strict(x123.SNAPSHOT_PATH)


@pytest.fixture(scope="module")
def audit(snapshot):
    return x123.build_audit(snapshot)


@pytest.fixture(scope="module")
def target(snapshot):
    with x123.materialize_target(snapshot) as (_, module):
        yield module


def test_snapshot_schema_and_commit(snapshot):
    assert snapshot["schema"] == "suboff-accuracy-x123-target-snapshot/v1"
    assert snapshot["target_commit"] == "d0a9a6f404e0ceb54382b791ee5d40091c55be14"
    assert snapshot["target_parent"] == "433f7fef32bbf6a6c86d2321fbbb3edf9f443295"
    assert len(snapshot["files"]) == 11


@pytest.mark.parametrize("relative", list(x123.load_json_strict(x123.SNAPSHOT_PATH)["files"]))
def test_snapshot_file_hash(snapshot, relative):
    item = snapshot["files"][relative]
    assert x123._sha256_text(item["content"]) == item["sha256"]


def test_prereg_is_bound(audit):
    prereg = x123.load_json_strict(x123.PREREG_PATH)
    assert audit["prereg"]["object"] == prereg
    assert audit["prereg"]["canonical_sha256"] == x123._canonical_sha256(prereg)
    assert prereg["lane"] == "X123"
    assert prereg["kind"] == "audit"
    assert prereg["target"] == "X118"


def test_api_replay_passes_24_cases(audit):
    assert audit["api_replay"]["n_cases"] == 24
    assert audit["api_replay"]["n_passed"] == 24
    assert audit["api_replay"]["max_decimal_rel_error"] <= 1.0e-12
    assert all(row["passed"] for row in audit["api_replay"]["rows"])


def test_original_invalid_cases_all_rejected(audit):
    assert audit["invalid_replay"]["n_cases"] == 18
    assert audit["invalid_replay"]["n_rejected"] == 18
    assert audit["invalid_replay"]["passed"] is True


def test_mutation_summary(audit):
    summary = audit["summary"]
    assert summary["n_mutations"] == 12
    assert summary["n_target_false_accepts"] == 12
    assert summary["n_strict_rejections"] == 12


def test_numeric_edge_summary(audit):
    summary = audit["summary"]
    assert summary["n_numeric_edges"] == 4
    assert summary["n_numeric_defects"] == 4
    assert summary["n_reference_handled"] == 4


def test_target_gate_fails_but_reference_passes(audit):
    assert audit["summary"]["target_gate_pass"] is False
    assert audit["summary"]["strict_reference_pass"] is True
    assert audit["disposition"] == "request_changes_to_X118_before_integration"


def test_scope_has_no_solver_or_remote_work(audit):
    scope = audit["scope"]
    assert scope["solver_steps"] == 0
    assert scope["remote_jobs"] == 0
    assert scope["gpu_jobs"] == 0
    assert scope["node_hours"] == 0.0
    assert scope["physical_accuracy_claim"] is False


@pytest.mark.parametrize("name", x123.MUTATION_NAMES)
def test_each_predeclared_mutation_exposes_target_false_accept(audit, name):
    row = next(item for item in audit["mutations"] if item["name"] == name)
    assert row["target_accepted"] is True
    assert row["strict_rejected"] is True
    assert row["strict_error_count"] >= 1


@pytest.mark.parametrize("name", [name for name, _ in x123.NUMERIC_EDGE_CASES])
def test_each_numeric_edge_is_a_real_defect(audit, name):
    row = next(item for item in audit["numeric_edges"] if item["name"] == name)
    assert row["target_defect"] is True
    assert row["reference_handled"] is True


def test_overflow_reference_is_nonzero(target):
    kwargs = dict(x123.NUMERIC_EDGE_CASES)["denominator_overflow_returns_zero"]
    assert target.compute_ct_pair(**kwargs)["C_T_analytical"] == 0.0
    reference = x123.reference_pair(**kwargs)
    assert reference["C_T_analytical"] == pytest.approx(3.16691359369695e-200, rel=1.0e-12)


def test_underflow_reference_is_finite(target):
    kwargs = dict(x123.NUMERIC_EDGE_CASES)["denominator_underflow_untyped"]
    with pytest.raises(ZeroDivisionError):
        target.compute_ct_pair(**kwargs)
    reference = x123.reference_pair(**kwargs)
    assert reference["C_T_analytical"] == pytest.approx(3.1669135936969504e200, rel=1.0e-12)


def test_huge_integer_has_typed_reference_error(target):
    kwargs = dict(x123.NUMERIC_EDGE_CASES)["huge_integer_untyped_overflow"]
    with pytest.raises(OverflowError):
        target.compute_ct_pair(**kwargs)
    with pytest.raises(ValueError, match="finite float range"):
        x123.reference_pair(**kwargs)


def test_dynamic_pressure_reference_avoids_intermediate_underflow(target):
    kwargs = dict(x123.NUMERIC_EDGE_CASES)["dynamic_pressure_intermediate_underflow"]
    with pytest.raises(ValueError, match="dynamic_pressure"):
        target.compute_ct_pair(**kwargs)
    reference = x123.reference_pair(**kwargs)
    assert reference["dynamic_pressure"] == pytest.approx(2.4703282292062324, rel=1.0e-12)
    assert reference["C_T_analytical"] == pytest.approx(0.0008012380592422695, rel=1.0e-12)


def test_strict_validator_accepts_original_bundle(target, snapshot):
    errors = x123.strict_validate_bundle(
        target,
        snapshot,
        x123._snapshot_evidence(snapshot),
        markdown=x123._snapshot_markdown(snapshot),
    )
    assert errors == []


def test_strict_validator_rejects_unchecked_api_field(target, snapshot):
    mutated = x123._mutate_evidence("api_correct_ct_analytical", x123._snapshot_evidence(snapshot))
    errors = x123.strict_validate_bundle(target, snapshot, mutated)
    assert any("api_matrix[0].correct_C_T_analytical" in error for error in errors)


def test_strict_validator_rejects_markdown_tamper(target, snapshot):
    errors = x123.strict_validate_bundle(
        target,
        snapshot,
        x123._snapshot_evidence(snapshot),
        markdown=x123._snapshot_markdown(snapshot) + "tamper\n",
    )
    assert "Markdown does not match rendered evidence" in errors


def test_strict_validator_rejects_force_history_tamper(target, snapshot):
    mutated = x123._mutate_evidence("micro_force_fy", x123._snapshot_evidence(snapshot))
    errors = x123.strict_validate_bundle(target, snapshot, mutated)
    assert errors


def test_reference_rejects_nonfinite_and_bool():
    with pytest.raises(TypeError):
        x123.reference_dynamic_pressure(True)
    with pytest.raises(ValueError):
        x123.reference_dynamic_pressure(float("nan"))
    with pytest.raises(ValueError):
        x123.reference_dynamic_pressure(0.0)


def test_reference_rejects_unrepresentable_result():
    with pytest.raises(ValueError, match="underflows"):
        x123.reference_ct(
            1.0e-300,
            area="analytical",
            L=1.0e100,
            u_in=1.0e100,
            rho0=2.0,
        )


def test_audit_is_deterministic(audit, snapshot):
    fresh = x123.build_audit(snapshot)
    assert x123._canonical_sha256(fresh) == x123._canonical_sha256(audit)


def test_committed_evidence_matches_fresh(audit):
    stored = x123.load_json_strict(x123.DEFAULT_OUT)
    assert x123._tree_errors(stored, audit) == []


def test_check_cli_returns_one_for_real_target_defects(capsys):
    assert x123.main(["--check"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["gate_pass"] is False


def test_selftest_cli_returns_zero(capsys):
    assert x123.main(["--selftest"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["summary"]["n_target_false_accepts"] == 12


def test_markdown_contains_key_findings(audit):
    text = x123.render_markdown(audit)
    assert "24/24" in text
    assert "12/12" in text
    assert "4/4" in text
    assert "Request changes to X118" in text
    assert "not evaluated" in text


def test_audit_json_has_no_nonfinite_values(audit):
    encoded = json.dumps(audit, allow_nan=False)
    assert json.loads(encoded)["schema"] == x123.SCHEMA
