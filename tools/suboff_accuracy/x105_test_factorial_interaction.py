"""Tests for the X105 factorial interaction audit."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from tools.suboff_accuracy import x105_factorial_interaction as x105


def _synthetic_runs(function, length: int = 12) -> dict[str, dict]:
    runs = {}
    for code in x105.coded_corners():
        tag = x105._tag(length, code)
        runs[tag] = {"ct_window_means": {window: math.exp(function(code)) for window in x105.WINDOWS}}
    return runs


def _controls(all_identical: bool = True) -> dict:
    return {
        "expected": 18,
        "observed": 18,
        "bitwise_identical_count": 18 if all_identical else 17,
        "all_bitwise_identical": all_identical,
    }


def _effect_row(length: int, window: str, ratio: float) -> dict:
    return {
        "length_lu": length,
        "window": window,
        "max_interaction_ratio": ratio,
        "interaction_gate_pass": ratio <= x105.INTERACTION_RATIO_GATE,
    }


def test_coded_corners_are_complete_and_balanced() -> None:
    corners = x105.coded_corners()
    assert len(corners) == 16
    assert len({tuple(row[param] for param in x105.PARAMS) for row in corners}) == 16
    for param in x105.PARAMS:
        assert sum(row[param] == 1 for row in corners) == 8
        assert sum(row[param] == -1 for row in corners) == 8


def test_control_corners_include_baseline_and_all_one_factor_controls() -> None:
    rows = x105.control_corners()
    assert len(rows) == 9
    assert sum(not any(row.values()) for row in rows) == 1
    assert sum(sum(value != 0 for value in row.values()) == 1 for row in rows) == 8
    for param in x105.PARAMS:
        assert {row[param] for row in rows if sum(value != 0 for value in row.values()) == 1 and row[param] != 0} == {-1, 1}


def test_coded_corners_reject_empty_and_duplicate_params() -> None:
    with pytest.raises(ValueError):
        x105.coded_corners(())
    with pytest.raises(ValueError):
        x105.coded_corners(("u_in", "u_in"))


def test_overrides_reject_uncoded_values() -> None:
    with pytest.raises(ValueError):
        x105._overrides_for_code({"u_in": 0, "re": 1, "eps": -1, "r_over_l": 1})
    with pytest.raises(ValueError):
        x105._overrides_for_code({"u_in": 2, "re": 1, "eps": -1, "r_over_l": 1})
    with pytest.raises(ValueError):
        x105._overrides_for_code({"u_in": True, "re": 1, "eps": -1, "r_over_l": 1})
    mults, overrides = x105._overrides_for_code({"u_in": 0, "re": 0, "eps": 0, "r_over_l": 0})
    assert overrides == {}
    assert "r_over_l" not in mults
    mults, overrides = x105._overrides_for_code({"u_in": 1, "re": 0, "eps": 0, "r_over_l": 0})
    assert overrides == {"u_in": x105.BASE_U * (1.0 + x105.H_REL)}


def test_factorial_effects_recover_additive_main_effects() -> None:
    coefficients = {"u_in": -0.8, "re": -0.1, "eps": 1.2, "r_over_l": -0.3}

    def response(code: dict[str, int]) -> float:
        return 0.4 + sum(coefficients[param] * code[param] for param in x105.PARAMS)

    row = x105.factorial_effects(_synthetic_runs(response), 12, "tail20")
    for param, expected in coefficients.items():
        assert row["main_effects"][param] == pytest.approx(expected, abs=1e-14)
    for value in row["interactions"].values():
        assert value == pytest.approx(0.0, abs=1e-14)
    assert row["max_interaction_ratio"] == pytest.approx(0.0, abs=1e-14)
    assert row["first_order_max_abs_residual"] == pytest.approx(0.0, abs=1e-14)
    assert row["full_model_max_abs_residual"] == pytest.approx(0.0, abs=1e-14)


def test_factorial_effects_recover_one_pair_interaction() -> None:
    coefficients = {"u_in": -0.8, "re": -0.1, "eps": 1.2, "r_over_l": -0.3}

    def response(code: dict[str, int]) -> float:
        return (
            0.4
            + sum(coefficients[param] * code[param] for param in x105.PARAMS)
            + 0.24 * code["u_in"] * code["eps"]
        )

    row = x105.factorial_effects(_synthetic_runs(response, length=20), 20, "last1")
    assert row["interactions"]["u_in*eps"] == pytest.approx(0.24, abs=1e-14)
    for name, value in row["interactions"].items():
        if name != "u_in*eps":
            assert value == pytest.approx(0.0, abs=1e-14)
    assert row["interaction_ratios"]["u_in*eps"] == pytest.approx(0.24 / 1.2, abs=1e-14)
    assert row["first_order_max_abs_residual"] == pytest.approx(0.24, abs=1e-14)
    assert row["full_model_max_abs_residual"] == pytest.approx(0.0, abs=1e-14)


def test_interaction_ratio_gate_is_strict_at_boundary() -> None:
    effects = [_effect_row(12, "last1", 0.10), _effect_row(12, "tail20", 0.10)]
    verdict = x105.hypothesis_verdict(effects, _controls(True))
    assert verdict["all_interaction_gates_pass"] is True
    assert verdict["claim_acceptance_met"] is True
    assert verdict["hypothesis_falsified"] is False

    effects.append(_effect_row(20, "last1", math.nextafter(0.10, math.inf)))
    verdict = x105.hypothesis_verdict(effects, _controls(True))
    assert verdict["all_interaction_gates_pass"] is False
    assert verdict["claim_acceptance_met"] is True
    assert verdict["hypothesis_supported"] is False
    assert verdict["hypothesis_falsified"] is True
    assert verdict["adjudication_status"] == "falsified"


def test_control_reproduction_failure_blocks_claim() -> None:
    effects = [_effect_row(12, "last1", 0.0)]
    verdict = x105.hypothesis_verdict(effects, _controls(False))
    assert verdict["controls_all_bitwise_identical"] is False
    assert verdict["claim_acceptance_met"] is False
    assert verdict["hypothesis_supported"] is False
    assert verdict["hypothesis_falsified"] is False
    assert verdict["adjudication_status"] == "not_adjudicable_control_failure"


def test_archive_control_tag_mapping() -> None:
    assert x105._archive_control_tag(12, None, None) == "L12_base_start"
    assert x105._archive_control_tag(20, "u_in", 1) == "L20_u_in_h0.05_s+1_r0"
    assert x105._archive_control_tag(12, "eps", -1) == "L12_eps_h0.05_s-1_r0"


@pytest.fixture(scope="module")
def evidence() -> dict:
    path = x105.DEFAULT_OUTPUT
    if not path.exists():
        pytest.skip("X105 evidence has not been generated yet")
    return json.loads(path.read_text(encoding="utf-8"))


def test_committed_evidence_validates(evidence: dict) -> None:
    assert x105.validate_evidence(evidence, script_path=Path(x105.__file__)) == []


def test_committed_evidence_has_32_factorial_16_controls_and_2_baselines(evidence: dict) -> None:
    assert len(evidence["runs"]) == 50
    assert evidence["checks"]["factorial_run_count"] == 32
    assert evidence["checks"]["single_factor_control_count"] == 16
    assert evidence["checks"]["baseline_run_count"] == 2
    assert evidence["checks"]["all_runs_finite"] is True
    assert evidence["checks"]["all_runs_not_stationary"] is True
    assert evidence["checks"]["all_histories_dense"] is True
    assert evidence["design"]["physical_accuracy_claim"] is False


def test_committed_evidence_reproduces_all_controls(evidence: dict) -> None:
    assert evidence["controls"]["expected"] == 18
    assert evidence["controls"]["bitwise_identical_count"] == 18
    assert evidence["controls"]["all_bitwise_identical"] is True
    assert evidence["controls"]["max_abs_fx_difference"] == 0.0


def test_committed_effect_counts_and_ledger_schema(evidence: dict) -> None:
    assert len(evidence["effects"]) == 6
    assert sum(len(row["main_effects"]) for row in evidence["effects"]) == 24
    assert sum(len(row["interactions"]) for row in evidence["effects"]) == 36
    assert evidence["oat_consistency"]["count"] == 24
    required = {
        "lane", "run_id", "source_path", "hull_cells_L", "cells_total", "levels", "Re", "Ma",
        "collision", "wall_treatment", "domain_Lf", "viscosity_floor", "steps", "flow_through",
        "C_T", "C_T_ref", "rel_err", "stationary", "ci95_pct", "batch", "hardware", "procs",
        "s_per_step", "wall_s", "job_id", "prereg_before_run", "date", "note",
    }
    assert len(evidence["ledger_rows"]) == 50
    for row in evidence["ledger_rows"]:
        assert set(row) == required
        assert row["C_T"] is None
        assert row["stationary"] is False
        assert row["job_id"] is None


def test_evidence_validator_rejects_material_mutations(evidence: dict) -> None:
    mutations = []

    row = copy.deepcopy(evidence)
    next(iter(row["runs"].values()))["finite"] = False
    mutations.append(row)

    row = copy.deepcopy(evidence)
    next(iter(row["runs"].values()))["stationarity"]["stationarity_verdict"] = "stationary"
    mutations.append(row)

    row = copy.deepcopy(evidence)
    row["controls"]["bitwise_identical_count"] = 17
    mutations.append(row)

    row = copy.deepcopy(evidence)
    row["effects"].pop()
    mutations.append(row)

    row = copy.deepcopy(evidence)
    row["provenance"]["x56_archive_sha256"] = "0" * 64
    mutations.append(row)

    row = copy.deepcopy(evidence)
    row["hypothesis_verdict"]["claim_acceptance_met"] = not row["hypothesis_verdict"]["claim_acceptance_met"]
    mutations.append(row)

    row = copy.deepcopy(evidence)
    row["effects"][0]["main_effects"]["u_in"] += 1.0
    mutations.append(row)

    row = copy.deepcopy(evidence)
    row["ledger_rows"][0]["C_T"] = 0.003142
    mutations.append(row)

    row = copy.deepcopy(evidence)
    row["oat_consistency"]["rows"][0]["difference"] += 1.0
    mutations.append(row)

    for mutated in mutations:
        assert x105.validate_evidence(mutated, script_path=Path(x105.__file__))
