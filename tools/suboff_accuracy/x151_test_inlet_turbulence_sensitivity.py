from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = REPO_ROOT / "tools/suboff_accuracy/x151_inlet_turbulence_sensitivity.py"
SPEC = importlib.util.spec_from_file_location("x151_under_test", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
x151 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x151)


def _rms(ux: torch.Tensor, uy: torch.Tensor, uz: torch.Tensor) -> float:
    return float(torch.sqrt((ux.square() + uy.square() + uz.square()).mean() / 3.0))


def test_ti0_is_exactly_zero() -> None:
    ux, uy, uz, divergence = x151.inlet_fluctuation_3d("ti0", 8, 9, 0.06, 3)
    assert torch.count_nonzero(ux) == 0
    assert torch.count_nonzero(uy) == 0
    assert torch.count_nonzero(uz) == 0
    assert torch.count_nonzero(divergence) == 0


@pytest.mark.parametrize("variant,ti", [("ti1", 0.01), ("ti5", 0.05), ("ti5_phase_reversed", 0.05)])
def test_measured_ti_matches_target(variant: str, ti: float) -> None:
    ux, uy, uz, _ = x151.inlet_fluctuation_3d(variant, 20, 30, 0.06, 7)
    assert math.isclose(_rms(ux, uy, uz) / 0.06, ti, rel_tol=1.0e-13, abs_tol=1.0e-15)


def test_phase_reversal_preserves_rms_but_changes_field() -> None:
    a = x151.inlet_fluctuation_3d("ti5", 20, 30, 0.06, 7)
    b = x151.inlet_fluctuation_3d("ti5_phase_reversed", 20, 30, 0.06, 7)
    assert math.isclose(_rms(*a[:3]), _rms(*b[:3]), rel_tol=1.0e-13)
    assert not torch.equal(a[0], b[0])


def test_analytic_divergence_is_zero() -> None:
    for step in (0, 1, 17, 79):
        _, _, _, divergence = x151.inlet_fluctuation_3d("ti5", 20, 30, 0.06, step)
        assert float(divergence.abs().max()) <= 1.0e-12


def test_wall_normal_velocity_is_exactly_zero() -> None:
    _, uy, uz, _ = x151.inlet_fluctuation_3d("ti5", 20, 30, 0.06, 11)
    assert torch.count_nonzero(uy[0, :]) == 0
    assert torch.count_nonzero(uy[-1, :]) == 0
    assert torch.count_nonzero(uz[:, 0]) == 0
    assert torch.count_nonzero(uz[:, -1]) == 0


def test_fluctuations_have_zero_cross_sectional_mean() -> None:
    ux, uy, uz, _ = x151.inlet_fluctuation_3d("ti5", 20, 30, 0.06, 11)
    assert abs(float(ux.mean())) <= 1.0e-15
    assert abs(float(uy.mean())) <= 1.0e-15
    assert abs(float(uz.mean())) <= 1.0e-15


@pytest.mark.parametrize("bad", ["uniform", "ti2", "", None])
def test_unknown_variant_is_rejected(bad: object) -> None:
    with pytest.raises(ValueError):
        x151.inlet_fluctuation_3d(bad, 8, 8, 0.06, 0)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [True, -1, 1.5])
def test_invalid_step_is_rejected(bad: object) -> None:
    with pytest.raises(ValueError):
        x151.inlet_fluctuation_3d("ti5", 8, 8, 0.06, bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [0.0, -0.1, 0.2, float("nan"), float("inf"), True])
def test_invalid_speed_is_rejected(bad: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        x151.inlet_fluctuation_3d("ti5", 8, 8, bad, 0)  # type: ignore[arg-type]


def test_ti0_operator_matches_production() -> None:
    state = x151._synthetic_state()
    expected = x151._ORIGINAL_BC(state, u_in=0.06, faces=x151.ALL_FACES)
    actual = x151.apply_inlet_variant(state, "ti0", 0.06, 0)
    assert torch.equal(actual, expected)


def test_perturbed_operator_replaces_only_incoming_populations() -> None:
    state = x151._synthetic_state()
    out = x151.apply_inlet_variant(state, "ti5", 0.06, 0)
    target, _ = x151._fluctuation_equilibrium(state, "ti5", 0.06, 0)
    other = x151._ORIGINAL_BC(state, u_in=0.06, faces=x151.ALL_FACES[1:])
    sl = x151._face_slice("x-")
    for direction in x151._incoming_directions("x-"):
        assert torch.equal(out[(direction,) + sl], target[(direction,) + sl])
    for direction in x151._outgoing_directions("x-"):
        assert torch.equal(out[(direction,) + sl], other[(direction,) + sl])


def test_synthetic_probe_contracts() -> None:
    probe = x151.synthetic_probe()
    assert probe["all_nonbaseline_active"] is True
    assert probe["all_contracts_pass"] is True
    assert probe["phase_reversed_max_abs_delta"] > 0.0


def test_profile_record_contract_passes() -> None:
    record = x151._profile_record("ti5", 20, 30, 0.06)
    assert record["contract_pass"] is True
    assert record["ti_relative_error_max"] <= 1.0e-6
    assert record["divergence_max_abs"] <= 1.0e-12
    assert record["wall_normal_max_abs"] == 0.0


def test_micro_stationarity_is_explicitly_false() -> None:
    result = x151.diagnostic_stationarity(
        [1.0 + 0.001 * i for i in range(60)],
        total_steps=80,
        warmup_steps=20,
        flow_through_steps=2.0 * 20 / 0.06,
    )
    assert result["stationary"] is False
    assert result["label"] == "未定常"
    assert "warmup_lt_2_ftt" in result["reasons"]
    assert "fewer_than_8_complete_ftt_blocks" in result["reasons"]


def test_stationarity_rejects_wrong_series_length() -> None:
    with pytest.raises(ValueError):
        x151.diagnostic_stationarity([1.0] * 59, total_steps=80, warmup_steps=20, flow_through_steps=666.0)


def test_comparison_reports_decay_and_sign() -> None:
    left = {"L": 20, "variant": "ti5", "ct_series": [1.0 + 0.01 * (1.0 - i / 60.0) for i in range(60)]}
    right = {"L": 20, "variant": "ti0", "ct_series": [1.0] * 60}
    row = x151._comparison_row(left, right)
    assert row["early_abs_delta_pct"] > row["tail_abs_delta_pct"] > 0.0
    assert row["decay_ratio"] < 1.0
    assert row["signed_tail_delta_pct"] > 0.0


def test_expected_records_include_phase_controls_and_repeats() -> None:
    records = x151._expected_records()
    assert len(records) == 10
    assert records.count((20, "ti0", True)) == 1
    assert records.count((30, "ti0", True)) == 1
    assert (20, "ti5_phase_reversed", False) in records
    assert (30, "ti5_phase_reversed", False) in records


def test_geometry_gates_pass_at_both_micro_grids() -> None:
    for length in (20, 30):
        geometry = x151._geometry_record(length)
        assert geometry["all_geometry_gates_pass"] is True
        assert geometry["nearest_boundary_cells"] >= 1


@pytest.mark.parametrize("kwargs", [
    {"L": 0, "steps": 80, "warmup": 20, "u_in": 0.06, "reynolds": 1000.0, "resolved_reynolds": 1000.0},
    {"L": 20, "steps": 20, "warmup": 20, "u_in": 0.06, "reynolds": 1000.0, "resolved_reynolds": 1000.0},
    {"L": 20, "steps": 80, "warmup": 20, "u_in": 0.0, "reynolds": 1000.0, "resolved_reynolds": 1000.0},
])
def test_invalid_run_spec_is_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        x151.validate_spec(**kwargs)


def test_close_rejects_boolean_and_nonfinite() -> None:
    assert x151._close(True, 1.0) is False
    assert x151._close(float("nan"), 1.0) is False
    assert x151._close(1.0, 1.0) is True


@pytest.fixture(scope="module")
def checked_in_payload() -> dict:
    import json

    path = REPO_ROOT / "docs/suboff_accuracy/X151_inlet_turbulence_sensitivity.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_checked_in_evidence_validates(checked_in_payload: dict) -> None:
    x151.validate_payload(checked_in_payload)


def test_evidence_rejects_schema_mutation(checked_in_payload: dict) -> None:
    import copy

    payload = copy.deepcopy(checked_in_payload)
    payload["schema"] = "tampered"
    with pytest.raises(ValueError):
        x151.validate_payload(payload)


def test_evidence_rejects_ct_hash_mutation(checked_in_payload: dict) -> None:
    import copy

    payload = copy.deepcopy(checked_in_payload)
    payload["runs"][0]["ct_series"][0] += 1.0e-6
    with pytest.raises(ValueError):
        x151.validate_payload(payload)


def test_evidence_rejects_false_stationary_label(checked_in_payload: dict) -> None:
    import copy

    payload = copy.deepcopy(checked_in_payload)
    payload["runs"][0]["stationarity"]["label"] = "定常"
    with pytest.raises(ValueError):
        x151.validate_payload(payload)


def test_evidence_rejects_profile_contract_mutation(checked_in_payload: dict) -> None:
    import copy

    payload = copy.deepcopy(checked_in_payload)
    payload["runs"][1]["profile"]["contract_pass"] = False
    with pytest.raises(ValueError):
        x151.validate_payload(payload)


def test_evidence_rejects_nonidentical_repeat_claim(checked_in_payload: dict) -> None:
    import copy

    payload = copy.deepcopy(checked_in_payload)
    payload["baseline_repeat"]["20"]["bitwise_identical"] = False
    with pytest.raises(ValueError):
        x151.validate_payload(payload)


def test_evidence_rejects_comparison_mutation(checked_in_payload: dict) -> None:
    import copy

    payload = copy.deepcopy(checked_in_payload)
    payload["turbulence_comparisons"][0]["tail_abs_delta_pct"] += 1.0
    with pytest.raises(ValueError):
        x151.validate_payload(payload)


def test_evidence_rejects_prereg_hash_mutation(checked_in_payload: dict) -> None:
    import copy

    payload = copy.deepcopy(checked_in_payload)
    payload["prereg"]["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        x151.validate_payload(payload)
