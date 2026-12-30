"""Tests for the X169 independent audit of X155 epsilon C_T normalization."""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from tools.suboff_accuracy import x169_x155_normalization_audit as audit  # noqa: E402


@pytest.fixture(scope="module")
def payload() -> dict:
    return audit.load_json_strict(audit.OUT)


@pytest.fixture(scope="module")
def target_bundle() -> dict:
    return audit.load_json_strict(audit.TARGET_JSON)


@pytest.fixture(scope="module")
def canonical_control(payload: dict, target_bundle: dict) -> dict:
    return audit._canonical_control(target_bundle, payload["reruns"])


def test_schema_and_summary(payload: dict) -> None:
    assert payload["schema"] == audit.SCHEMA
    assert payload["summary"]["n_arms"] == 5
    assert payload["summary"]["n_finite"] == 5
    assert payload["summary"]["n_not_stationary"] == 5


def test_scope_has_no_remote_or_physical_claim(payload: dict) -> None:
    scope = payload["scope"]
    assert scope["solver_steps"] == 500
    assert scope["local_micro_runs"] == 5
    assert scope["remote_jobs"] == 0
    assert scope["gpu_jobs"] == 0
    assert scope["node_hours"] == 0.0
    assert scope["physical_accuracy_claim"] is False


def test_geometry_gate_and_area_ratio(payload: dict) -> None:
    geometry = payload["geometry"]
    assert geometry["gate"] == "pass"
    assert geometry["L_over_D"] == pytest.approx(8.57, rel=1.0e-15)
    assert geometry["prismatic_coefficient"] == pytest.approx(0.7919413076849774, rel=1.0e-12)
    assert geometry["prismatic_rel_error_vs_nominal"] < 0.02
    assert geometry["block_coefficient_BT"] == pytest.approx(0.6219892485743548, rel=1.0e-12)
    assert geometry["area_ratio_rel_error"] < 1.0e-9


def test_dynamic_pressure_and_target_ratio() -> None:
    assert audit.dynamic_pressure() == pytest.approx(0.72, rel=1.0e-15)
    assert audit.target_ratio() == pytest.approx(0.72, rel=1.0e-15)
    assert audit.canonical_ct(audit.AREA_RATIO) == pytest.approx(1.0 / 0.72, rel=1.0e-15)


@pytest.mark.parametrize("value", [True, False, float("nan"), float("inf"), 0.0, -1.0])
def test_dynamic_pressure_rejects_invalid(value) -> None:
    with pytest.raises((TypeError, ValueError)):
        audit.dynamic_pressure(value)


@pytest.mark.parametrize("value", [True, float("nan"), float("inf")])
def test_canonical_ct_rejects_invalid_force(value) -> None:
    with pytest.raises((TypeError, ValueError)):
        audit.canonical_ct(value)


def test_all_raw_histories_have_expected_steps(payload: dict) -> None:
    expected = [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    for run in payload["reruns"]:
        assert [row["step"] for row in run["force_history"]] == expected
        assert run["n_tail_samples"] == 1
        assert run["fx_mean_tail"] == run["force_history"][-1]["fx"]
        assert run["fx_last"] == run["force_history"][-1]["fx"]


def test_force_reproduction_within_tolerance(payload: dict) -> None:
    assert payload["summary"]["max_fx_relative_difference"] <= audit.FORCE_REL_TOL
    for row in payload["comparisons"]:
        assert row["fx_relative_difference"] <= audit.FORCE_REL_TOL


def test_normalization_ratio_is_exactly_qL2(payload: dict) -> None:
    assert payload["normalization"]["expected_X155_over_canonical"] == pytest.approx(0.72, rel=1.0e-15)
    assert payload["summary"]["X155_over_canonical_min"] == pytest.approx(0.72, rel=1.0e-15)
    assert payload["summary"]["X155_over_canonical_max"] == pytest.approx(0.72, rel=1.0e-15)
    assert payload["summary"]["canonical_relative_bias_pct"] == pytest.approx(-28.0, rel=1.0e-15)


def test_each_arm_has_28_percent_low_absolute_ct(payload: dict) -> None:
    for row in payload["comparisons"]:
        assert row["X155_over_canonical"] == pytest.approx(0.72, rel=1.0e-15)
        assert row["canonical_relative_bias_pct"] == pytest.approx(-28.0, rel=1.0e-15)
        assert row["canonical_C_T"] == pytest.approx(row["archived_X155_C_T"] / 0.72, rel=1.0e-15)


def test_relative_epsilon_metrics_are_scale_invariant(payload: dict) -> None:
    invariance = payload["scale_invariance"]
    assert invariance["relative_conclusion_unchanged"] is True
    assert invariance["absolute_metric_differences"]["rel_change_1p0_vs_0p3_pct"] <= audit.FORCE_REL_TOL
    assert invariance["absolute_metric_differences"]["rel_change_0p7_vs_0p5_pct"] <= audit.FORCE_REL_TOL
    assert invariance["absolute_metric_differences"]["scaling_exponent_p"] <= audit.FORCE_REL_TOL
    assert invariance["canonical_analysis"]["scaling_exponent_p"] == pytest.approx(1.9767854038933148, rel=1.0e-12)


def test_all_arms_explicitly_nonstationary(payload: dict) -> None:
    for run in payload["reruns"]:
        assert run["stationary"] == "not_stationary"
        assert run["warmup_ftt"] == pytest.approx(0.06, rel=1.0e-15)
        assert run["sampling_ftt"] == pytest.approx(0.24, rel=1.0e-15)
        assert set(run["stationarity_reasons"]) == {
            "warmup_lt_2_ftt",
            "sampling_lt_5_ftt",
            "fewer_than_8_complete_ftt_blocks",
        }


def test_final_and_weight_field_hashes_present(payload: dict) -> None:
    for run in payload["reruns"]:
        assert len(run["final_field_sha256"]) == 64
        assert len(run["weight_field_sha256"]) == 64
        int(run["final_field_sha256"], 16)
        int(run["weight_field_sha256"], 16)


def test_midplane_field_is_real_finite_data(payload: dict) -> None:
    for run in payload["reruns"]:
        if run["tag"] == "x155-eps0.5-repeat":
            assert run["midplane_speed"] is None
            continue
        field = np.asarray(run["midplane_speed"], dtype=np.float64)
        assert field.shape == (42, 120)
        assert np.isfinite(field).all()
        assert float(field.max()) > 0.0


def test_mutation_summary(payload: dict) -> None:
    summary = payload["mutation_campaign"]["summary"]
    assert summary["n_mutations"] == 12
    assert summary["n_target_false_accepts"] == 11
    assert summary["n_strict_rejections"] == 12
    assert summary["n_canonical_controls_accepted"] == 1


@pytest.mark.parametrize("name", audit.MUTATION_NAMES)
def test_each_predeclared_mutation_is_strictly_rejected(payload: dict, name: str) -> None:
    row = next(item for item in payload["mutation_campaign"]["mutations"] if item["name"] == name)
    assert row["strict_rejected"] is True
    assert row["strict_errors"]


@pytest.mark.parametrize("name", [name for name in audit.MUTATION_NAMES if name != "M07_ct_scaled_one_percent"])
def test_target_check_false_accepts_predeclared_mutations(payload: dict, name: str) -> None:
    row = next(item for item in payload["mutation_campaign"]["mutations"] if item["name"] == name)
    assert row["target_accepted"] is True
    assert row["target_output"] == "check: PASS"


def test_scaled_ct_mutation_is_rejected_only_by_float_equality(payload: dict) -> None:
    row = next(item for item in payload["mutation_campaign"]["mutations"] if item["name"] == "M07_ct_scaled_one_percent")
    assert row["target_accepted"] is False
    assert "mismatch rel_change_1p0_vs_0p3_pct" in row["target_output"]
    assert row["strict_rejected"] is True
    assert any("C_T_normalization_mismatch" in error for error in row["strict_errors"])


def test_original_target_bundle_fails_strict_gate(payload: dict, target_bundle: dict) -> None:
    errors = audit.strict_validate_bundle(target_bundle, audit.source_hashes())
    assert errors
    assert payload["target_gate"]["original_bundle_accepted"] is False
    assert sum("C_T_normalization_mismatch" in error for error in errors) == 5
    assert "source_hashes_missing" in errors


def test_canonical_positive_control_passes_strict_gate(canonical_control: dict) -> None:
    assert audit.strict_validate_bundle(canonical_control, audit.source_hashes()) == []
    expected_hash = audit._canonical_sha256(
        {key: value for key, value in canonical_control.items() if key != "payload_sha256"}
    )
    assert canonical_control["payload_sha256"] == expected_hash


def test_canonical_control_has_raw_histories_and_source_binding(canonical_control: dict) -> None:
    assert canonical_control["source_hashes"] == audit.source_hashes()
    for arm in canonical_control["arms"]:
        assert len(arm["raw_force_history"]) == 11
        assert arm["n_tail_samples"] == 1
        assert arm["force_history_sha256"] == audit._canonical_sha256(arm["raw_force_history"])


def test_strict_loader_rejects_duplicate_keys() -> None:
    with pytest.raises(ValueError, match="duplicate JSON key"):
        audit.loads_json_strict('{"schema": "a", "schema": "b"}')


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_strict_loader_rejects_nonfinite(token: str) -> None:
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        audit.loads_json_strict('{"value": ' + token + "}")


def test_strict_validator_rejects_boolean_ct(canonical_control: dict) -> None:
    mutated = copy.deepcopy(canonical_control)
    mutated["arms"][0]["C_T"] = True
    errors = audit.strict_validate_bundle(mutated, audit.source_hashes())
    assert any("numeric" in error for error in errors)


def test_strict_validator_rejects_stationary_relabel(canonical_control: dict) -> None:
    mutated = copy.deepcopy(canonical_control)
    mutated["arms"][0]["stationary"] = "stationary"
    errors = audit.strict_validate_bundle(mutated, audit.source_hashes())
    assert any("stationarity_label" in error for error in errors)


def test_strict_validator_rejects_history_tamper(canonical_control: dict) -> None:
    mutated = copy.deepcopy(canonical_control)
    mutated["arms"][0]["raw_force_history"][-1]["fx"] += 1.0e-3
    errors = audit.strict_validate_bundle(mutated, audit.source_hashes())
    assert any("fx_history_mismatch" in error for error in errors)
    assert any("history_hash_mismatch" in error for error in errors)


def test_source_hashes_match_current_files(payload: dict) -> None:
    assert payload["target"]["source_hashes"] == audit.source_hashes()
    assert payload["target"]["commit"] == audit.TARGET_COMMIT


def test_audit_payload_hash(payload: dict) -> None:
    expected = audit._canonical_sha256({key: value for key, value in payload.items() if key != "audit_sha256"})
    assert payload["audit_sha256"] == expected


def test_audit_json_has_no_nonfinite_and_is_below_size_limit(payload: dict) -> None:
    encoded = json.dumps(payload, allow_nan=False)
    assert json.loads(encoded)["schema"] == audit.SCHEMA
    assert audit.OUT.stat().st_size < 5_000_000


def test_findings_are_severity_ranked(payload: dict) -> None:
    findings = payload["findings"]
    assert [row["id"] for row in findings] == ["X169-F1", "X169-F2", "X169-F3", "X169-F4"]
    assert [row["severity"] for row in findings] == ["high", "medium", "medium", "low"]


def test_disposition_and_claim_boundary(payload: dict) -> None:
    assert payload["disposition"] == "request_changes_to_X155_absolute_CT_and_evidence_gate"
    assert len(payload["overstated_claims"]) == 2
    assert "main-anchor experimental comparison" in payload["checks_not_run"]
    assert "different-model verification" in payload["checks_not_run"]


def test_markdown_contains_key_numbers(payload: dict) -> None:
    text = audit.render_markdown(payload)
    assert "11/12" in text
    assert "12/12" in text
    assert "-28%" in text
    assert "0.72" in text
    assert "未定常" in text
    assert "not evaluated" in text


def test_no_site_or_mission_terms() -> None:
    text = Path(__file__).read_text(encoding="utf-8")
    text += audit.render_markdown(audit.load_json_strict(audit.OUT))
    for forbidden in ("m" + "36654", "do" + "nau", "sd" + "aa", "a" + "100", "x86" + "_64", "loong" + "64", "cj" + "169"):
        assert forbidden not in text


def test_check_cli_returns_zero(capsys) -> None:
    assert audit.main(["--check"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is True
    assert result["target_gate_pass"] is False


def test_gate_cli_returns_one_for_real_target_defect(capsys) -> None:
    assert audit.main(["--gate"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is True
    assert result["gate_pass"] is False
    assert sum("C_T_normalization_mismatch" in error for error in result["errors"]) == 5


def test_selftest_cli_returns_zero(capsys, payload: dict, target_bundle: dict) -> None:
    assert audit.main(["--selftest"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is True
    assert result["summary"] == payload["mutation_campaign"]["summary"]


def test_mutation_campaign_is_deterministic(payload: dict, target_bundle: dict) -> None:
    first = audit.run_mutation_campaign(target_bundle, payload["reruns"])
    second = audit.run_mutation_campaign(target_bundle, payload["reruns"])
    assert first["summary"] == second["summary"] == payload["mutation_campaign"]["summary"]
    assert first["canonical_control_accepted"] is True
    assert second["canonical_control_accepted"] is True
