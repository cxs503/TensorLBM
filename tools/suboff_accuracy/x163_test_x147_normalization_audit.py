"""Tests for the X163 independent audit of X147 normalization evidence."""

from __future__ import annotations

import copy
import importlib.util
import math
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SPEC = importlib.util.spec_from_file_location(
    "x163_test_module", HERE / "x163_x147_normalization_audit.py"
)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)
EVIDENCE_PATH = REPO_ROOT / "docs/suboff_accuracy/X163_x147_normalization_audit.json"


@pytest.fixture(scope="module")
def evidence() -> dict:
    return audit.load_json_strict(EVIDENCE_PATH)


def test_committed_evidence_passes_full_replay(evidence: dict) -> None:
    assert audit.validate_evidence(evidence) == []


def test_summary_reproduces_normalization_defect(evidence: dict) -> None:
    summary = evidence["summary"]
    assert summary["expected_bias_factor"] == pytest.approx(2.88, rel=1e-15)
    assert summary["canonical_ct"] == pytest.approx(0.6224682714004935, rel=1e-15)
    assert summary["normalization_defect_reproduced"] is True
    assert summary["relative_equivalence_preserved"] is True


def test_both_arms_have_identical_corrected_coefficient(evidence: dict) -> None:
    slice_arm = evidence["arms"]["slice"]
    roll_arm = evidence["arms"]["roll"]
    assert slice_arm["canonical_C_T"] == roll_arm["canonical_C_T"]
    assert slice_arm["x147_over_canonical"] == pytest.approx(2.88, rel=1e-15)
    assert roll_arm["x147_over_canonical"] == pytest.approx(2.88, rel=1e-15)


def test_independent_formula_matches_archived_values(evidence: dict) -> None:
    config = evidence["config"]
    for arm in evidence["arms"].values():
        expected = arm["fx_mean_tail"] / (
            0.5 * config["rho0"] * config["u_in"] ** 2
            * evidence["reference"]["area_ratio"] * config["L"] ** 2
        )
        assert arm["canonical_C_T"] == pytest.approx(expected, rel=1e-15)


def test_target_tool_reproduces_the_defect(evidence: dict) -> None:
    target = audit._load_target_tool()
    for arm in evidence["arms"].values():
        assert target.compute_ct(arm["fx_mean_tail"]) == pytest.approx(
            arm["x147_C_T"], rel=1e-15
        )
        assert target.compute_ct(arm["fx_mean_tail"]) == pytest.approx(
            arm["canonical_C_T"] * 2.88, rel=1e-15
        )


@pytest.mark.parametrize(
    "length,u_in,rho0",
    [(40.0, 0.06, 1.0), (20.0, 0.06, 1.0), (60.0, 0.03, 1.0), (40.0, 0.06, 2.0)],
)
def test_bias_factor_is_dynamic_pressure_times_length_squared(
    length: float, u_in: float, rho0: float
) -> None:
    fx = 0.1
    old = fx / audit.AREA_RATIO
    correct = audit.canonical_ct(fx, length=length, u_in=u_in, rho0=rho0)
    assert old / correct == pytest.approx(0.5 * rho0 * u_in * u_in * length * length, rel=1e-14)


@pytest.mark.parametrize("delta", [0.0, 1e-9, 1e-3])
def test_relative_difference_is_invariant_under_common_positive_scale(delta: float) -> None:
    fx_slice = 0.5660743713378906
    fx_roll = fx_slice * (1.0 + delta)
    old_slice = fx_slice / audit.AREA_RATIO
    old_roll = fx_roll / audit.AREA_RATIO
    new_slice = audit.canonical_ct(fx_slice, length=40.0, u_in=0.06)
    new_roll = audit.canonical_ct(fx_roll, length=40.0, u_in=0.06)
    old_rel = abs(old_slice - old_roll) / abs(old_slice)
    new_rel = abs(new_slice - new_roll) / abs(new_slice)
    assert new_rel == pytest.approx(old_rel, rel=1e-14, abs=1e-15)


def test_no_physical_or_absolute_ct_claim(evidence: dict) -> None:
    assert evidence["scope"]["solver_runs"] == 0
    assert evidence["scope"]["remote_runs"] == 0
    assert evidence["scope"]["physical_accuracy_claim"] is False
    assert evidence["scope"]["valid_absolute_ct_claim"] is False
    assert all(arm["valid_ct_claim"] is False for arm in evidence["arms"].values())
    assert all(arm["physical_accuracy_claim"] is False for arm in evidence["arms"].values())


def test_both_arms_are_explicitly_not_stationary(evidence: dict) -> None:
    assert evidence["summary"]["n_not_stationary"] == 2
    for arm in evidence["arms"].values():
        assert "未定常" in arm["stationary"]


def test_markdown_force_token_inconsistency_is_recorded(evidence: dict) -> None:
    secondary = evidence["secondary_finding"]
    assert secondary["json_fx_exact"] == "0.5660743713378906"
    assert secondary["markdown_row_tokens"] == ["0.565313…"]
    assert secondary["all_rows_match_json"] is False


def test_source_hashes_match_reviewed_files(evidence: dict) -> None:
    for record in evidence["sources"].values():
        path = REPO_ROOT / record["path"]
        assert record["sha256"] == audit.sha256_file(path)


def test_prereg_snapshot_is_bound(evidence: dict) -> None:
    prereg = audit.load_json_strict(audit.PREREG)
    assert evidence["prereg"]["canonical_sha256"] == audit.canonical_sha256(prereg)
    assert prereg["lane"] == "X163"
    assert prereg["planned_runs"] == [
        "local static audit of committed X147 JSON and source",
        "pytest mutation campaign; no solver or remote run",
    ]


@pytest.mark.parametrize("name", audit.MUTATION_NAMES)
def test_predeclared_mutation_is_rejected(evidence: dict, name: str) -> None:
    mutated = audit.apply_mutation(evidence, name)
    errors = audit.validate_evidence(mutated)
    assert errors, f"mutation {name} was accepted"


def test_mutation_campaign_is_complete(evidence: dict) -> None:
    campaign = evidence["mutation_campaign"]
    assert len(campaign) == 19
    assert [item["mutation"] for item in campaign] == list(audit.MUTATION_NAMES)
    assert all(item["rejected"] is True for item in campaign)
    assert all(item["error_count"] >= 1 for item in campaign)


def test_strict_json_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        audit.load_json_strict(path)


def test_strict_json_loader_rejects_nonfinite_constant(tmp_path: Path) -> None:
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        audit.load_json_strict(path)


def test_validator_rejects_nonfinite_tree_without_crashing(evidence: dict) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["arms"]["slice"]["fx_mean_tail"] = math.inf
    errors = audit.validate_evidence(mutated)
    assert any("finite" in item for item in errors)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fx": 0.1, "length": 0.0, "u_in": 0.06},
        {"fx": 0.1, "length": 40.0, "u_in": -0.06},
        {"fx": 0.1, "length": 40.0, "u_in": 0.06, "rho0": 0.0},
        {"fx": 0.1, "length": 40.0, "u_in": 0.06, "area_ratio": -1.0},
        {"fx": math.nan, "length": 40.0, "u_in": 0.06},
    ],
)
def test_canonical_coefficient_rejects_invalid_inputs(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        audit.canonical_ct(**kwargs)


def test_validator_rejects_boolean_as_number(evidence: dict) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["config"]["L"] = True
    assert audit.validate_evidence(mutated)


def test_validator_rejects_missing_arm(evidence: dict) -> None:
    mutated = copy.deepcopy(evidence)
    del mutated["arms"]["roll"]
    assert audit.validate_evidence(mutated)


def test_validator_rejects_extra_root_key(evidence: dict) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["unexpected"] = True
    assert audit.validate_evidence(mutated)


def test_report_contains_key_numbers_and_disposition() -> None:
    text = (REPO_ROOT / "docs/suboff_accuracy/X163_x147_normalization_audit.md").read_text(
        encoding="utf-8"
    )
    assert "2.88" in text
    assert "0.6224682714004935" in text
    assert "19/19" in text
    assert "REQUEST_CHANGES" in text
    assert "待独立复核" in text
