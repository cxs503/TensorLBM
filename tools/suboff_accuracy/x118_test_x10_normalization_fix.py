"""Tests for the X118 X10 dynamic-pressure normalization repair proposal."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SPEC = importlib.util.spec_from_file_location(
    "x118_test_module", HERE / "x118_x10_normalization_fix.py"
)
assert SPEC is not None and SPEC.loader is not None
fix = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(fix)
EVIDENCE_PATH = REPO_ROOT / "docs" / "suboff_accuracy" / "X118_normalization_fix.json"


@pytest.fixture(scope="module")
def evidence() -> dict:
    return fix.load_json_strict(EVIDENCE_PATH)


def test_committed_evidence_passes_full_replay(evidence: dict) -> None:
    assert fix.validate_evidence(evidence) == []


def test_area_ratio_is_the_reviewed_x10_constant() -> None:
    assert fix.ANALYTICAL_AREA_RATIO == fix.X10.ANALYTICAL_AREA_RATIO


def test_dynamic_pressure_definition() -> None:
    assert fix.dynamic_pressure(0.06, 1.0) == pytest.approx(0.0018, rel=0.0, abs=1e-18)
    assert fix.dynamic_pressure(0.06, 2.0) == pytest.approx(0.0036, rel=0.0, abs=1e-18)


def test_zero_force_is_valid_and_returns_zero() -> None:
    assert fix.compute_ct_analytical(0.0, 40.0, 0.06) == 0.0
    assert fix.compute_ct_pidl(0.0, 1.0 / 17.14, 40.0, 0.06) == 0.0



def test_dynamic_pressure_rejects_overflow() -> None:
    with pytest.raises(ValueError, match="dynamic_pressure"):
        fix.dynamic_pressure(1e308, 1e308)


def test_dynamic_pressure_rejects_underflow() -> None:
    with pytest.raises(ValueError, match="dynamic_pressure"):
        fix.dynamic_pressure(1e-300, 1e-300)


def test_area_overflow_is_rejected() -> None:
    with pytest.raises(ValueError, match="area"):
        fix.compute_ct_analytical(0.1, 1e308, 0.06)


def test_area_underflow_is_rejected() -> None:
    with pytest.raises(ValueError, match="area"):
        fix.compute_ct_pidl(0.1, 1.0 / 17.14, 1e-300, 0.06)


def test_coefficient_overflow_is_rejected() -> None:
    with pytest.raises(ValueError, match="C_T_analytical"):
        fix.compute_ct_analytical(1e308, 1e-100, 1.0)


def test_ratio_audit_rejects_zero_force() -> None:
    with pytest.raises(ValueError, match="nonzero"):
        fix.audit_one(
            0.0, r_over_l=1.0 / 17.14, L=40.0, u_in=0.06, rho0=1.0
        )

def test_negative_force_preserves_sign() -> None:
    assert fix.compute_ct_analytical(-0.1, 40.0, 0.06) < 0.0
    assert fix.compute_ct_pidl(-0.1, 1.0 / 17.14, 40.0, 0.06) < 0.0


@pytest.mark.parametrize("index", range(24))
def test_legal_api_matrix_row_matches_independent_and_production_references(
    evidence: dict, index: int
) -> None:
    row = evidence["api_matrix"][index]
    recomputed = fix.audit_one(
        row["fx"],
        r_over_l=row["r_over_l"],
        L=row["L"],
        u_in=row["u_in"],
        rho0=row["rho0"],
        area_ratio=row["area_ratio"],
    )
    assert recomputed["passed"] is True
    assert row["passed"] is True
    assert recomputed["expected_old_over_correct"] == pytest.approx(
        0.5 * row["rho0"] * row["u_in"] ** 2 * row["L"] ** 2, rel=1e-14
    )
    assert recomputed["repair_vs_independent_analytic_rel_error"] <= 1e-12
    assert recomputed["repair_vs_independent_pidl_rel_error"] <= 1e-12
    assert recomputed["repair_vs_production_pidl_rel_error"] <= 1e-12


@pytest.mark.parametrize("name", [case[0] for case in fix.INVALID_CASES])
def test_predeclared_invalid_input_is_rejected(name: str) -> None:
    rows = {row["name"]: row for row in fix.evaluate_invalid_cases()}
    assert rows[name]["rejected"] is True
    assert rows[name]["error_type"] in {"TypeError", "ValueError"}


def test_invalid_campaign_is_complete(evidence: dict) -> None:
    assert len(evidence["invalid_inputs"]) == 18
    assert all(row["rejected"] is True for row in evidence["invalid_inputs"])


def test_l40_old_bias_is_2p88(evidence: dict) -> None:
    row = next(
        row
        for row in evidence["api_matrix"]
        if row["L"] == 40.0 and row["u_in"] == 0.06 and row["rho0"] == 1.0
    )
    assert row["old_over_correct_analytical"] == pytest.approx(2.88, rel=1e-14)
    assert row["old_over_correct_pidl"] == pytest.approx(2.88, rel=1e-14)
    assert row["analytic_identity_rel_error"] <= 1e-12
    assert row["pidl_identity_rel_error"] <= 1e-12


def test_l60_old_bias_is_6p48(evidence: dict) -> None:
    row = next(
        row
        for row in evidence["api_matrix"]
        if row["L"] == 60.0 and row["u_in"] == 0.06 and row["rho0"] == 1.0
    )
    assert row["old_over_correct_analytical"] == pytest.approx(6.48, rel=1e-14)
    assert row["old_over_correct_pidl"] == pytest.approx(6.48, rel=1e-14)
    assert row["analytic_identity_rel_error"] <= 1e-12
    assert row["pidl_identity_rel_error"] <= 1e-12


def test_old_bias_is_not_a_universal_constant(evidence: dict) -> None:
    ratios = {
        round(row["old_over_correct_analytical"], 12)
        for row in evidence["api_matrix"]
    }
    assert len(ratios) > 1
    assert all(
        math.isclose(
            row["old_over_correct_analytical"],
            row["expected_old_over_correct"],
            rel_tol=1e-12,
        )
        for row in evidence["api_matrix"]
    )


def test_two_real_micro_runs_are_present(evidence: dict) -> None:
    assert [row["run_id"] for row in evidence["micro_runs"]] == [
        "L40_Re1e3",
        "L60_Re1e3",
    ]
    assert all(row["solver"]["finite"] is True for row in evidence["micro_runs"])
    assert all(
        row["solver"]["n_logged_samples"] == 30 for row in evidence["micro_runs"]
    )


def test_micro_force_histories_have_strictly_increasing_steps(evidence: dict) -> None:
    for run in evidence["micro_runs"]:
        steps = [row["step"] for row in run["force_history"]]
        assert steps == list(range(1, 31))


def test_micro_normalization_uses_reproducible_file_tail(evidence: dict) -> None:
    for run in evidence["micro_runs"]:
        solver = run["solver"]
        assert solver["tail_samples"] == 3
        assert solver["normalization_force_source"] == "file_tail_mean"
        fx_values = [row["fx"] for row in run["force_history"]]
        recomputed = math.fsum(fx_values[-3:]) / 3
        assert solver["file_tail_mean"] == pytest.approx(recomputed, rel=0.0, abs=1e-15)
        assert run["normalization"]["fx"] == solver["file_tail_mean"]
        assert math.isfinite(solver["summary_tail_rel_error"])
        assert solver["summary_tail_rel_error"] >= 0.0


def test_micro_runs_are_not_stationary(evidence: dict) -> None:
    assert evidence["summary"]["n_stationary"] == 0
    assert evidence["summary"]["n_not_stationary"] == 2
    for run in evidence["micro_runs"]:
        stationarity = run["stationarity"]
        assert stationarity["stationary"] is False
        assert stationarity["warmup_ftt"] < 2.0
        assert stationarity["n_complete_ftt_blocks"] == 0
        assert stationarity["ci95_pct_ftt_blocks"] is None


def test_no_micro_run_asserts_a_valid_ct(evidence: dict) -> None:
    assert evidence["scope"]["valid_ct_claim"] is False
    assert evidence["scope"]["physical_accuracy_claim"] is False
    assert evidence["summary"]["all_valid_ct_claims_false"] is True
    assert all(run["valid_ct_claim"] is False for run in evidence["micro_runs"])


def test_micro_normalization_matches_production_pidl(evidence: dict) -> None:
    for run in evidence["micro_runs"]:
        assert (
            run["normalization"]["repair_vs_production_pidl_rel_error"] <= 1e-12
        )


def test_prereg_snapshot_is_bound(evidence: dict) -> None:
    prereg = fix.load_json_strict(fix.PREREG_SNAPSHOT)
    assert evidence["prereg"]["object"] == prereg
    assert evidence["prereg"]["canonical_sha256"] == fix._canonical_sha256(prereg)
    assert prereg["lane"] == "X118"
    assert prereg["kind"] == "audit"
    assert prereg["target"] == "X10"


def test_source_hashes_match_reviewed_files(evidence: dict) -> None:
    assert evidence["sources"] == fix.source_hashes()


def test_strict_json_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        fix.load_json_strict(path)


def test_strict_json_loader_rejects_nonfinite_constant(tmp_path: Path) -> None:
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        fix.load_json_strict(path)


def test_validator_rejects_nonfinite_tree(evidence: dict) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["micro_runs"][0]["force_history"][0]["fx"] = float("inf")
    assert any("non-finite" in error for error in fix.validate_evidence(mutated))


@pytest.mark.parametrize(
    "mutation",
    [
        "api_error",
        "invalid_accept",
        "micro_stationary",
        "valid_ct_claim",
        "force_value",
        "source_hash",
        "summary_count",
    ],
)
def test_predeclared_evidence_mutations_are_rejected(
    evidence: dict, mutation: str
) -> None:
    mutated = copy.deepcopy(evidence)
    if mutation == "api_error":
        mutated["api_matrix"][0]["repair_vs_production_pidl_rel_error"] = 1.0
    elif mutation == "invalid_accept":
        mutated["invalid_inputs"][0]["rejected"] = False
    elif mutation == "micro_stationary":
        mutated["micro_runs"][0]["stationarity"]["stationary"] = True
    elif mutation == "valid_ct_claim":
        mutated["micro_runs"][0]["valid_ct_claim"] = True
    elif mutation == "force_value":
        mutated["micro_runs"][0]["force_history"][0]["fx"] += 1.0
    elif mutation == "source_hash":
        mutated["sources"]["x10"] = "0" * 64
    elif mutation == "summary_count":
        mutated["summary"]["n_api_passed"] = 23
    errors = fix.validate_evidence(mutated)
    assert errors, f"mutation {mutation} was accepted"


def test_markdown_contains_key_numbers_and_limits() -> None:
    text = (REPO_ROOT / "docs" / "suboff_accuracy" / "X118_normalization_fix.md").read_text(
        encoding="utf-8"
    )
    assert "2.88" in text
    assert "6.48" in text
    assert "24/24" in text
    assert "18/18" in text
    assert "2/2 not stationary" in text
    assert "not evaluated" in text
    assert "Independent review is pending" in text


def test_evidence_is_json_serializable_without_nonfinite_values(evidence: dict) -> None:
    encoded = json.dumps(evidence, allow_nan=False)
    assert json.loads(encoded)["schema"] == fix.SCHEMA
