"""Regression tests for the hard-mask GEMM/eager equivalence evidence case."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "theme-siteadapt-1230-1534-49_t10_hard_mask_equivalence.py"
SPEC = importlib.util.spec_from_file_location("theme_siteadapt_1534_49_t10", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.fixture(scope="session")
def evidence():
    results = MODULE.run_case()
    return results, MODULE.make_verdict(results)


def _write_evidence(tmp_path: Path, results: dict, verdict: dict) -> None:
    (tmp_path / "results.json").write_text(json.dumps(results), encoding="utf-8")
    (tmp_path / "verdict.json").write_text(json.dumps(verdict), encoding="utf-8")


def test_frozen_case_contract(evidence) -> None:
    results, _ = evidence
    assert results["case"] == MODULE.CASE
    assert results["case"]["grid"] == {"nz": 8, "ny": 10, "nx": 20}
    assert results["case"]["steps"] == 20
    assert results["case"]["dtype"] == "float64"
    assert results["case"]["boundaries"] == {
        "inlet": "zouhe",
        "outlet": "convective",
        "walls": "free-slip",
    }


def test_raw_histories_are_complete_and_finite(evidence) -> None:
    results, _ = evidence
    for name, arm in results["arms"].items():
        assert len(arm["force_x_history"]) == MODULE.CASE["steps"]
        assert len(arm["cd_history"]) == MODULE.CASE["steps"]
        assert len(arm["energy_history"]) == MODULE.CASE["steps"]
        assert all(math.isfinite(value) for value in arm["force_x_history"])
        assert all(math.isfinite(value) for value in arm["cd_history"])
        assert all(math.isfinite(value) for value in arm["energy_history"])
        assert math.isfinite(arm["final_energy"])


def test_split_matches_eager(evidence) -> None:
    results, _ = evidence
    comparison = results["comparisons"]["split_vs_eager"]
    assert comparison["within_tolerance"] is True
    assert comparison["final_state_max_rel"] <= MODULE.TOLERANCE
    assert comparison["cd_history_max_rel"] <= MODULE.TOLERANCE
    assert comparison["final_energy_rel"] <= MODULE.TOLERANCE


def test_packed_matches_eager(evidence) -> None:
    results, _ = evidence
    comparison = results["comparisons"]["packed_vs_eager"]
    assert comparison["within_tolerance"] is True
    assert comparison["final_state_max_rel"] <= MODULE.TOLERANCE
    assert comparison["cd_history_max_rel"] <= MODULE.TOLERANCE
    assert comparison["final_energy_rel"] <= MODULE.TOLERANCE


def test_negative_controls_are_sensitive(evidence) -> None:
    results, _ = evidence
    controls = results["negative_controls"]
    assert controls["sensitive"] is True
    assert controls["tau_plus_1pct_final_state_max_rel"] > MODULE.NEGATIVE_CONTROL_THRESHOLD
    assert controls["mask_shifted_x_final_state_max_rel"] > MODULE.NEGATIVE_CONTROL_THRESHOLD


def test_evidence_size_is_below_limit(evidence) -> None:
    results, verdict = evidence
    payload = json.dumps({"results": results, "verdict": verdict}).encode("utf-8")
    assert len(payload) < 5_000_000


def test_initial_field_is_deterministic() -> None:
    first = MODULE._initial_field(MODULE.CASE)
    second = MODULE._initial_field(MODULE.CASE)
    assert torch.equal(first, second)


def test_cd_normalizer_matches_declared_formula() -> None:
    case = MODULE.CASE
    expected = 0.5 * case["rho0"] * case["u_in"] ** 2 * math.pi * case["sphere"]["radius"] ** 2
    assert MODULE._cd_normalizer(case) == expected


def test_uniform_equilibrium_energy_matches_analytic_value() -> None:
    case = MODULE.CASE
    grid = case["grid"]
    shape = (grid["nz"], grid["ny"], grid["nx"])
    ones = torch.ones(shape, dtype=torch.float64)
    zeros = torch.zeros_like(ones)
    f = MODULE.equilibrium3d(ones, case["u_in"] * ones, zeros, zeros)
    mask = MODULE._solid_mask(case)
    expected = 0.5 * case["rho0"] * case["u_in"] ** 2 * int((~mask).sum())
    assert MODULE._kinetic_energy(f, ~mask) == pytest.approx(expected, rel=0.0, abs=1.0e-15)


def test_relative_difference_known_values() -> None:
    reference = torch.tensor([1.0, -2.0, 4.0], dtype=torch.float64)
    actual = reference + torch.tensor([0.01, 0.0, -0.04], dtype=torch.float64)
    assert MODULE._relative_difference(actual, reference) == pytest.approx(0.01)
    assert MODULE._history_relative_difference([1.0, 2.0], [1.0, 4.0]) == pytest.approx(0.5)


def test_check_accepts_canonical_evidence(evidence, tmp_path) -> None:
    results, verdict = evidence
    _write_evidence(tmp_path, results, verdict)
    assert MODULE.main(["--output-dir", str(tmp_path), "--check"]) == 0


@pytest.mark.parametrize(
    "mutation",
    [
        "comparison_metric",
        "cd_history",
        "final_state",
        "negative_control",
        "summary_flag",
        "case_steps",
        "verdict_status",
    ],
)
def test_check_rejects_tampered_evidence(evidence, tmp_path, mutation) -> None:
    results, verdict = evidence
    results = copy.deepcopy(results)
    verdict = copy.deepcopy(verdict)
    if mutation == "comparison_metric":
        results["comparisons"]["split_vs_eager"]["final_state_max_rel"] = 0.0
    elif mutation == "cd_history":
        results["arms"]["split"]["cd_history"][0] += 1.0
    elif mutation == "final_state":
        arm = results["arms"]["packed"]
        tensor = MODULE._decode_final_state(arm, "packed")
        tensor[0, 0, 0, 0] += 1.0
        arm["final_state"] = MODULE._encode_final_state(tensor)
    elif mutation == "negative_control":
        results["negative_controls"]["tau_plus_1pct_final_state_max_rel"] = 0.0
    elif mutation == "summary_flag":
        results["summary"]["all_within_tolerance"] = False
    elif mutation == "case_steps":
        results["case"]["steps"] = 19
    elif mutation == "verdict_status":
        verdict["status"] = "FAIL"
    _write_evidence(tmp_path, results, verdict)
    assert MODULE.main(["--output-dir", str(tmp_path), "--check"]) == 1
