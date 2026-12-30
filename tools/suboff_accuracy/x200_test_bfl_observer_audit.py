from __future__ import annotations

import copy
import math

import pytest

from tools.suboff_accuracy import x200_bfl_observer_audit as audit


@pytest.fixture(scope="module")
def evidence():
    return audit.build_evidence()


def test_bfl_observer_identity_is_exact():
    case = audit.run_case("bfl", steps=12, warmup=3)
    assert case["geometry"]["bfl"]["boundary_link_count"] > 0
    assert case["identity"]["max_abs_residual_x"] <= 1.0e-10
    assert case["identity"]["max_relative_residual"] <= 1.0e-6
    assert case["identity"]["max_link_vs_production_delta_residual_x"] <= 1.0e-10
    assert all(row["modified_fluid_nodes"] > 0 for row in case["samples"])


def test_stair_observer_order_is_invariant():
    case = audit.run_case("stair", steps=12, warmup=3)
    assert case["identity"]["max_abs_post_minus_pre_Fx"] <= 1.0e-12
    assert case["identity"]["max_abs_residual_x"] == 0.0
    assert all(row["modified_fluid_nodes"] == 0 for row in case["samples"])


def test_canonical_evidence_is_accepted(evidence):
    assert audit.validate_evidence(evidence) == []


def test_geometry_qualification_is_explicit(evidence):
    coarse = evidence["cases"]["bfl"]["geometry"]
    qualified = evidence["geometry_qualified_cases"]["bfl"]["geometry"]
    assert coarse["geometry_qualified"] is False
    assert coarse["voxel_cb_relative_difference_pct"] > 3.0
    assert qualified["geometry_qualified"] is True
    assert qualified["voxel_cb_relative_difference_pct"] <= 3.0
    assert qualified["validation"]["B_equals_D"] is True
    assert qualified["validation"]["L_over_D_matches_analytic"] is True


def test_no_stationarity_or_error_budget_claim(evidence):
    for group in ("cases", "geometry_qualified_cases"):
        for case in evidence[group].values():
            assert case["stationarity"]["stationary"] is False
            assert case["stationarity"]["label"] == "未定常"
            assert case["parameters"]["complete_flow_through_blocks"] == 0
            assert case["force"]["eligible_for_error_budget"] is False
            assert case["force"]["C_T_ref"] is None


def test_preregistered_sign_prediction_is_reported_falsified(evidence):
    adjudication = evidence["prereg_adjudication"]
    assert adjudication["identity_hypothesis"] == "confirmed"
    assert adjudication["predicted_sign"] == "falsified"
    assert (
        adjudication["bfl_positive_difference_steps"]
        + adjudication["bfl_negative_difference_steps"]
        + adjudication["bfl_zero_difference_steps"]
        == 30
    )


def test_check_rejects_force_mutation(evidence):
    mutated = copy.deepcopy(evidence)
    mutated["cases"]["bfl"]["samples"][0]["postwall_Fx"] += 1.0e-6
    assert any("identity_abs" in item for item in audit.validate_evidence(mutated))


def test_check_rejects_summary_mutation(evidence):
    mutated = copy.deepcopy(evidence)
    mutated["cases"]["bfl"]["identity"]["max_abs_residual_x"] = 1.0
    assert "L20:bfl:summary_abs" in audit.validate_evidence(mutated)


def test_check_rejects_stair_order_mutation(evidence):
    mutated = copy.deepcopy(evidence)
    mutated["cases"]["stair"]["samples"][0]["postwall_Fx"] += 1.0e-6
    errors = audit.validate_evidence(mutated)
    assert any("identity_abs" in item for item in errors)
    assert "L20:stair:order_invariance" in errors


def test_check_rejects_stationarity_mutation(evidence):
    mutated = copy.deepcopy(evidence)
    mutated["cases"]["bfl"]["stationarity"]["stationary"] = True
    assert "L20:bfl:stationary_flag" in audit.validate_evidence(mutated)


def test_check_rejects_source_hash_mutation(evidence):
    mutated = copy.deepcopy(evidence)
    mutated["cases"]["bfl"]["source_sha256"]["control_volume_force"] = "0" * 64
    assert "L20:bfl:source_sha256" in audit.validate_evidence(mutated)


def test_check_rejects_missing_sample(evidence):
    mutated = copy.deepcopy(evidence)
    mutated["cases"]["bfl"]["samples"].pop()
    errors = audit.validate_evidence(mutated)
    assert "L20:bfl:sample_count_raw" in errors
    assert "L20:bfl:sample_count" in errors


def test_check_rejects_geometry_mutation(evidence):
    mutated = copy.deepcopy(evidence)
    mutated["geometry_qualified_cases"]["bfl"]["geometry"]["validation"][
        "voxel_cb_within_3pct"
    ] = False
    assert "L30:bfl:geometry:voxel_cb_within_3pct" in audit.validate_evidence(mutated)


def test_check_rejects_error_budget_eligibility_mutation(evidence):
    mutated = copy.deepcopy(evidence)
    mutated["cases"]["bfl"]["force"]["eligible_for_error_budget"] = True
    assert "L20:bfl:error_budget_eligibility" in audit.validate_evidence(mutated)


def test_check_rejects_prereg_adjudication_mutation(evidence):
    mutated = copy.deepcopy(evidence)
    mutated["prereg_adjudication"]["predicted_sign"] = "confirmed"
    assert "prereg:sign" in audit.validate_evidence(mutated)


def test_check_rejects_unexpected_reference(evidence):
    mutated = copy.deepcopy(evidence)
    mutated["cases"]["bfl"]["force"]["C_T_ref"] = 0.003142
    assert "L20:bfl:unexpected_reference" in audit.validate_evidence(mutated)


def test_check_rejects_short_sample_window(evidence):
    mutated = copy.deepcopy(evidence)
    mutated["cases"]["bfl"]["parameters"]["sample_window_fraction"] = 0.10
    assert "L20:bfl:sample_window" in audit.validate_evidence(mutated)


def test_json_safe_maps_nonfinite_to_null():
    assert audit._json_safe({"value": math.inf}) == {"value": None}
