"""Regression tests for the X191 strict free-slip evidence contract."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tools" / "suboff_accuracy")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import x191_free_slip_contract as x  # noqa: E402


@pytest.fixture(scope="module")
def payload() -> dict:
    return x.build_payload("2026-12-30T00:00:00+00:00")


@pytest.mark.parametrize("axis", x.AXES)
def test_independent_mirror_map_is_exact_involution_and_bijection(axis: int) -> None:
    record = x.mirror_record(axis)
    assert record["directions"] == 19
    assert record["mismatched_directions"] == 0
    assert record["involution"] is True
    assert record["bijective"] is True
    mapping = record["mapping"]
    assert all(mapping[mapping[index]] == index for index in range(19))
    assert len(set(mapping)) == 19


@pytest.mark.parametrize("axis", x.AXES)
@pytest.mark.parametrize("dtype", x.DTYPES)
@pytest.mark.parametrize("mask_kind", x.MASK_KINDS)
def test_production_operator_matches_independent_specular_reference(
    axis: int, dtype: torch.dtype, mask_kind: str
) -> None:
    case = x.operator_case(axis, dtype, mask_kind)
    assert case["exact_equal"] is True
    assert case["max_abs_difference"] == 0.0
    assert case["unmasked_max_abs_difference"] == 0.0
    assert case["invariants_within_tolerance"] is True
    tolerance = x.FLOAT32_INVARIANT_TOL if dtype == torch.float32 else x.FLOAT64_INVARIANT_TOL
    assert case["mass_invariant_rel_error"] <= tolerance
    assert case["normal_momentum_flip_rel_error"] <= tolerance
    assert max(case["tangential_momentum_rel_errors"]) <= tolerance


def test_operator_matrix_has_all_24_exact_cases(payload: dict) -> None:
    matrix = payload["operator_matrix"]
    assert matrix["n_cases"] == 24
    assert matrix["n_exact"] == 24
    assert matrix["n_invariants_within_tolerance"] == 24
    assert matrix["max_abs_difference"] == 0.0
    assert matrix["max_unmasked_difference"] == 0.0


def test_direction_dependent_wrapper_probe_is_nontrivial_and_exact(payload: dict) -> None:
    probe = payload["wrapper_probe"]
    assert probe["exact_equal"] is True
    assert probe["max_abs_difference"] == 0.0
    assert probe["n_nontrivial_faces"] == 4
    assert [row["face"] for row in probe["faces"]] == ["y-", "y+", "z-", "z+"]
    assert all(row["changed_populations"] > 0 for row in probe["faces"])
    assert probe["legacy_direction_independent_changed_populations"] == 0


def test_legacy_mass_only_contract_accepts_non_specular_reverse(payload: dict) -> None:
    controls = payload["wrong_operator_controls"]
    assert controls["legacy_x120_contract_pass_for_reverse"] is True
    assert controls["legacy_x120_reported_active_for_reverse"] is True
    assert controls["legacy_x120_mass_delta_for_reverse"] == 0.0
    assert controls["n_legacy_mass_only_accepts"] == 3
    assert controls["n_strict_specular_accepts"] == 0
    for row in controls["rows"]:
        assert abs(row["mass_delta_vs_specular"]) <= 1.0e-12
        assert row["legacy_mass_only_accepts"] is True
        assert row["strict_specular_accepts"] is False
        assert row["max_abs_difference_vs_specular"] > 0.0


def test_strict_gate_reproduces_canonical_payload(payload: dict) -> None:
    result = x.validate_payload(payload)
    assert result["max_recomputation_difference"] == 0.0
    assert result["mutations_rejected"] == 16
    assert result["mutations_total"] == 16
    assert result["legal_controls_accepted"] == 4
    assert result["legal_controls_total"] == 4


def test_predeclared_mutation_campaign_is_fully_rejected(payload: dict) -> None:
    rows = payload["mutation_campaign"]
    assert tuple(row["id"] for row in rows) == x.MUTATION_NAMES
    assert len(rows) == 16
    assert all(row["strict_accepted"] is False for row in rows)
    assert all(row["error"] for row in rows)


def test_semantics_preserving_controls_are_accepted(payload: dict) -> None:
    rows = payload["legal_controls"]
    assert [row["id"] for row in rows] == [
        "canonical", "deep_copy", "json_roundtrip", "reversed_dict_order"
    ]
    assert all(row["strict_accepted"] is True for row in rows)


def test_canonical_hash_tamper_is_rejected(payload: dict) -> None:
    mutated = copy.deepcopy(payload)
    mutated["canonical_sha256"] = "0" * 64
    with pytest.raises(x.ContractError, match="canonical_sha256"):
        x.validate_payload(mutated)


def test_source_hash_tamper_is_rejected(payload: dict) -> None:
    mutated = copy.deepcopy(payload)
    mutated["sources"][x.TARGET_X120] = "0" * 64
    with pytest.raises(x.ContractError, match="sources"):
        x.validate_core(mutated)


def test_prereg_hash_tamper_is_rejected(payload: dict) -> None:
    mutated = copy.deepcopy(payload)
    mutated["prereg"]["sha256"] = "0" * 64
    with pytest.raises(x.ContractError, match="prereg"):
        x.validate_core(mutated)


def test_boolean_integer_type_confusion_is_rejected(payload: dict) -> None:
    mutated = copy.deepcopy(payload)
    mutated["operator_matrix"]["cases"][0]["exact_equal"] = 1
    with pytest.raises(x.ContractError, match="boolean"):
        x.validate_core(mutated)


def test_float_integer_type_confusion_is_rejected(payload: dict) -> None:
    mutated = copy.deepcopy(payload)
    mutated["operator_matrix"]["cases"][0]["max_abs_difference"] = 0
    with pytest.raises(x.ContractError, match="float"):
        x.validate_core(mutated)


@pytest.mark.parametrize("axis", (-1, 3, True, 1.0))
def test_invalid_axis_is_rejected(axis) -> None:
    with pytest.raises((TypeError, ValueError)):
        x.mirror_record(axis)


def test_wrong_lattice_rank_is_rejected() -> None:
    with pytest.raises(ValueError, match="shape"):
        x.exact_free_slip(torch.zeros(27, 2, 2, 2), torch.zeros(2, 2, 2, dtype=torch.bool), 0)


def test_wrong_mask_shape_is_rejected() -> None:
    with pytest.raises(ValueError, match="mask"):
        x.exact_free_slip(torch.zeros(19, 2, 2, 2), torch.zeros(2, 2, dtype=torch.bool), 0)


def test_nonfinite_state_is_rejected() -> None:
    state = x.direction_dependent_state()
    state[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        x.exact_free_slip(state, torch.zeros(state.shape[1:], dtype=torch.bool), 0)


def test_no_physical_resistance_or_remote_claim_is_present(payload: dict) -> None:
    scope = payload["scope"]
    assert scope["solver_steps"] == 0
    assert scope["remote_jobs"] == 0
    assert scope["gpu_jobs"] == 0
    assert scope["node_hours"] == 0.0
    assert scope["C_T"] is None
    assert scope["C_T_ref"] is None
    assert scope["rel_err"] is None
    assert scope["stationarity"] == "not_applicable_contract_audit"


def test_strict_json_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"schema": "a", "schema": "b"}', encoding="utf-8")
    with pytest.raises(x.ContractError, match="duplicate"):
        x._strict_json_load(path)


def test_strict_json_loader_rejects_nonfinite_constant(tmp_path: Path) -> None:
    path = tmp_path / "nonfinite.json"
    path.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(x.ContractError, match="non-standard"):
        x._strict_json_load(path)


def test_markdown_renderer_contains_key_numbers(payload: dict) -> None:
    text = x.render_markdown(payload)
    assert "**24/24**" in text
    assert "**4/4**" in text
    assert "**3/3**" in text
    assert "**0/3**" in text
    assert "**16/16**" in text
    assert "pending independent review" in text


def test_fixed_timestamp_payload_is_deterministic() -> None:
    first = x.build_payload("2026-12-30T00:00:00+00:00")
    second = x.build_payload("2026-12-30T00:00:00+00:00")
    assert first["canonical_sha256"] == second["canonical_sha256"]
    assert first["operator_matrix"] == second["operator_matrix"]
    assert first["wrapper_probe"] == second["wrapper_probe"]
    assert first["wrong_operator_controls"] == second["wrong_operator_controls"]
