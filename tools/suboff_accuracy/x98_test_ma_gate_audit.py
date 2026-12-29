"""Regression tests for the X98 read-only Mach-squared gate audit."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from tools.suboff_accuracy import x98_ma_gate_audit as x98

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def evidence():
    return json.loads((ROOT / "docs/suboff_accuracy/X98_ma_gate_audit.json").read_text(encoding="utf-8"))


def test_source_identity_is_bound(evidence):
    assert evidence["source"]["x05_sha256"] == x98._sha256(x98.X05_SOURCE)
    assert evidence["source"]["x05_tool"] == "tools/suboff_accuracy/x05_ma_sweep.py"


def test_schema_and_thresholds(evidence):
    assert evidence["schema"] == x98.SCHEMA
    assert evidence["thresholds"]["slope_band"] == [0.95, 1.05]
    assert evidence["thresholds"]["r2_min"] == 0.95


def test_production_shift_order_is_sz_sy_sx(evidence):
    contract = evidence["shift_contract"]
    assert contract["production_order_is_sz_sy_sx"] is True
    assert contract["x05_first_nonrest"] != contract["production_first_nonrest"]


@pytest.mark.parametrize(
    ("name", "strict_expected", "slope_range"),
    [
        ("A_x05_3d_x05_shifts", False, (0.48, 0.52)),
        ("B_x05_3d_production_shifts", False, (0.48, 0.52)),
        ("C_solenoidal_2d_x05_shifts", False, (0.48, 0.52)),
        ("D_solenoidal_2d_production_shifts", True, (0.95, 1.05)),
    ],
)
def test_factorial_arm_decisions(evidence, name, strict_expected, slope_range):
    arm = evidence["arms"][name]
    assert arm["old_gate"]["pass"] is True
    assert arm["strict_gate"]["pass"] is strict_expected
    assert slope_range[0] <= arm["old_gate"]["slope"] <= slope_range[1]
    assert arm["old_gate"]["r2"] >= 0.95


def test_only_corrected_factorial_cell_passes_strict_gate(evidence):
    assert [name for name, arm in evidence["arms"].items() if arm["strict_gate"]["pass"]] == [
        "D_solenoidal_2d_production_shifts"
    ]


def test_corrected_control_quadruples_per_mach_doubling(evidence):
    arm = evidence["arms"]["D_solenoidal_2d_production_shifts"]
    assert arm["doubling_ratios"] == pytest.approx([4.0, 4.0], rel=0.003)


def test_x05_initial_field_is_not_solenoidal(evidence):
    div = evidence["arms"]["A_x05_3d_x05_shifts"]["field_divergence"]
    assert div["continuous_max_abs_div_over_u_amp"] == 1.0
    assert div["discrete_max_abs_div_over_u_amp"] == pytest.approx(math.sin(2 * math.pi / 20), rel=1e-12)


def test_control_initial_field_is_discretely_solenoidal(evidence):
    div = evidence["arms"]["D_solenoidal_2d_production_shifts"]["field_divergence"]
    assert div["continuous_max_abs_div_over_u_amp"] == 0.0
    assert abs(div["discrete_max_abs_div_over_u_amp"]) <= 1e-12


def test_synthetic_old_gate_accepts_every_exact_power_law(evidence):
    assert len(evidence["synthetic"]) == 5
    assert all(case["old_gate"]["pass"] is True for case in evidence["synthetic"])


def test_synthetic_old_gate_has_four_false_passes(evidence):
    false_passes = [case for case in evidence["synthetic"] if case["old_gate"]["pass"] and case["exponent"] != 1.0]
    assert len(false_passes) == 4


def test_synthetic_strict_gate_accepts_only_ma_squared(evidence):
    accepted = [case["exponent"] for case in evidence["synthetic"] if case["strict_gate"]["pass"]]
    assert accepted == [1.0]


def test_constant_series_is_an_old_gate_false_pass():
    case = next(c for c in x98.synthetic_cases() if c["exponent"] == 0.0)
    assert case["old_gate"]["r2"] == 1.0
    assert case["old_gate"]["pass"] is True
    assert case["strict_gate"]["pass"] is False


def test_strict_gate_rejects_half_slope():
    points = [{"ma": ma, "rel_fluct": 0.004 * math.sqrt(ma * ma)} for ma in x98.MA_VALUES]
    result = x98.strict_gate(points)
    assert result["slope"] == pytest.approx(0.5, rel=1e-12)
    assert result["r2"] == pytest.approx(1.0, abs=1e-12)
    assert result["pass"] is False


def test_strict_gate_rejects_low_r2():
    points = [
        {"ma": 0.025, "rel_fluct": 1e-6},
        {"ma": 0.05, "rel_fluct": 2e-6},
        {"ma": 0.1, "rel_fluct": 1e-6},
    ]
    result = x98.strict_gate(points)
    assert result["r2"] < 0.95
    assert result["pass"] is False


@pytest.mark.parametrize("exponent", [0.95, 1.0, 1.05])
def test_strict_gate_inclusive_slope_boundaries(exponent):
    points = [{"ma": ma, "rel_fluct": 0.004 * (ma * ma) ** exponent} for ma in x98.MA_VALUES]
    assert x98.strict_gate(points)["pass"] is True


@pytest.mark.parametrize("exponent", [0.949, 1.051])
def test_strict_gate_rejects_outside_slope_boundaries(exponent):
    points = [{"ma": ma, "rel_fluct": 0.004 * (ma * ma) ** exponent} for ma in x98.MA_VALUES]
    assert x98.strict_gate(points)["pass"] is False


def test_invalid_matrix_has_at_least_twenty_cases(evidence):
    assert len(evidence["invalid_matrix"]) >= 20


def test_invalid_matrix_is_fail_closed_without_crashes(evidence):
    assert all(row["rejected"] is True for row in evidence["invalid_matrix"])
    assert all(row["strict_gate"]["pass"] is False for row in evidence["invalid_matrix"])


@pytest.mark.parametrize(
    "points",
    [
        [],
        [{"ma": 0.025, "rel_fluct": 1e-3}] * 3,
        [{"ma": True, "rel_fluct": 1e-3}] * 3,
        [{"ma": 0.025, "rel_fluct": float("nan")}] * 3,
        [{"ma": 0.025, "rel_fluct": 1 + 2j}] * 3,
    ],
)
def test_representative_invalid_inputs_do_not_crash(points):
    result = x98.strict_gate(points)
    assert result["valid"] is False
    assert result["pass"] is False


def test_duplicate_ma_is_rejected():
    points = [{"ma": 0.025, "rel_fluct": 1e-3}] * 3
    with pytest.raises(ValueError, match="duplicate"):
        x98.fit_power_law(points)


def test_ma_squared_mismatch_is_rejected():
    points = [
        {"ma": 0.025, "ma_sq": 1.0, "rel_fluct": 1e-3},
        {"ma": 0.05, "ma_sq": 0.0025, "rel_fluct": 2e-3},
        {"ma": 0.1, "ma_sq": 0.01, "rel_fluct": 4e-3},
    ]
    with pytest.raises(ValueError, match="ma_sq"):
        x98.fit_power_law(points)


def test_stored_x05_fit_and_pass_are_recomputed(evidence):
    arm = evidence["arms"]["A_x05_3d_x05_shifts"]
    payload = {"points": arm["points"], "fit": arm["old_gate"], "pass": arm["old_gate"]["pass"]}
    result = x98.audit_x05_payload(payload)
    assert result["old_gate"]["pass"] is True
    assert result["strict_gate"]["pass"] is False


def test_tampered_stored_pass_is_rejected(evidence):
    arm = copy.deepcopy(evidence["arms"]["A_x05_3d_x05_shifts"])
    payload = {"points": arm["points"], "fit": arm["old_gate"], "pass": False}
    with pytest.raises(ValueError, match="stored pass"):
        x98.audit_x05_payload(payload)


def test_tampered_stored_slope_is_rejected(evidence):
    arm = copy.deepcopy(evidence["arms"]["A_x05_3d_x05_shifts"])
    arm["old_gate"]["slope"] = 1.0
    payload = {"points": arm["points"], "fit": arm["old_gate"], "pass": arm["old_gate"]["pass"]}
    with pytest.raises(ValueError, match="slope"):
        x98.audit_x05_payload(payload)


def test_check_evidence_passes(evidence):
    result = x98.check_evidence()
    assert result["pass"] is True
    assert result["n_checks"] >= 30
    assert all(check["pass"] for check in result["checks"])


def test_cli_check_exit_zero():
    proc = subprocess.run(
        [sys.executable, "tools/suboff_accuracy/x98_ma_gate_audit.py", "--check"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["pass"] is True
    assert payload["failed"] == []
