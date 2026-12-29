"""Invariant and adversarial tests for the X111 Mach-squared gate."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "tools/suboff_accuracy/x111_ma_gate_hardening.py"
EVIDENCE = ROOT / "docs/suboff_accuracy/X111_ma_gate_hardening.json"

spec = importlib.util.spec_from_file_location("x111_under_test", SOURCE)
x111 = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(x111)


@pytest.fixture(scope="module")
def evidence():
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_evidence_check_passes(evidence):
    result = x111.check_evidence(EVIDENCE)
    assert result["pass"] is True
    assert result["errors"] == []


def test_cli_check_exit_zero():
    proc = subprocess.run(
        [sys.executable, "tools/suboff_accuracy/x111_ma_gate_hardening.py", "--check"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["pass"] is True
    assert payload["n_mutations"] == 20
    assert payload["mutation_rejections"] == 20


def test_exact_ma_squared_positive_control_passes(evidence):
    result = evidence["counterexamples"]["exact_ma_squared"]["x111"]
    assert result["pass"] is True
    assert result["fit"]["slope"] == pytest.approx(1.0, abs=1.0e-15)
    assert result["fit"]["r2"] == pytest.approx(1.0, abs=1.0e-15)
    assert [row["observed_ratio"] for row in result["doubling"]] == pytest.approx([4.0, 4.0])


@pytest.mark.parametrize("name", ["nonzero_intercept", "local_power_drift", "single_point_outlier"])
def test_predeclared_counterexamples_are_x98_only_false_accepts(evidence, name):
    result = evidence["counterexamples"][name]["x111"]
    assert result["x98_positive_subset"]["pass"] is True
    assert result["pass"] is False


def test_three_x98_false_accepts_are_recorded(evidence):
    assert evidence["summary"]["x98_false_accepts"] == 3
    assert evidence["summary"]["x111_false_accepts"] == 0


def test_x111_rejects_every_counterexample(evidence):
    assert all(
        evidence["counterexamples"][name]["x111"]["pass"] is False
        for name in x111.COUNTEREXAMPLE_NAMES
    )


def test_nonzero_intercept_is_caught_by_zero_mach_limit(evidence):
    result = evidence["counterexamples"]["nonzero_intercept"]["x111"]
    assert result["fit"]["slope"] == pytest.approx(0.9986503398487077, rel=1.0e-12)
    assert result["zero_ma"]["rel_fluct"] == 1.0e-8
    assert result["zero_ma"]["ok"] is False


def test_local_power_drift_is_caught_by_doubling_and_amplitude(evidence):
    result = evidence["counterexamples"]["local_power_drift"]["x111"]
    assert result["slope_ok"] is True
    assert result["r2_ok"] is True
    assert result["ratios_ok"] is False
    assert result["amplitude"]["ok"] is False


def test_single_point_outlier_is_caught_by_doubling(evidence):
    result = evidence["counterexamples"]["single_point_outlier"]["x111"]
    assert result["slope_ok"] is True
    assert result["r2_ok"] is True
    assert result["ratios_ok"] is False
    assert result["doubling"][0]["observed_ratio"] == pytest.approx(4.571428571428571, rel=1.0e-12)


def test_micro_uses_production_shift_order(evidence):
    contract = evidence["micro"]["shift_contract"]
    assert contract["order"] == "sz_sy_sx"
    assert contract["first_nonrest"] == [0, 0, 1]
    assert contract["production_order"] is True


def test_micro_field_is_discretely_solenoidal(evidence):
    divergence = evidence["micro"]["field"]["divergence"]
    assert divergence["continuous_max_abs_div_over_u_amp"] == 0.0
    assert abs(divergence["discrete_max_abs_div_over_u_amp"]) <= 1.0e-12


def test_micro_slope_and_r2_meet_predeclared_bands(evidence):
    fit = evidence["micro"]["x111"]["fit"]
    assert 0.95 <= fit["slope"] <= 1.05
    assert fit["r2"] >= 0.95
    assert fit["slope"] == pytest.approx(1.0003451178837433, rel=1.0e-12)


def test_micro_doubling_ratios_meet_predeclared_band(evidence):
    ratios = [row["observed_ratio"] for row in evidence["micro"]["x111"]["doubling"]]
    assert ratios == pytest.approx([4.0007980930361935, 4.003030613879516], rel=1.0e-12)
    assert all(3.9 <= value <= 4.1 for value in ratios)


def test_micro_zero_mach_limit_is_exact(evidence):
    zero = evidence["micro"]["points"][0]
    assert zero["ma"] == 0.0
    assert zero["rel_fluct"] == 0.0
    assert zero["rel_fluct"] <= 1.0e-12


def test_micro_amplitude_is_constant(evidence):
    amplitude = evidence["micro"]["x111"]["amplitude"]
    assert amplitude["cv"] <= 0.02
    assert amplitude["cv"] == pytest.approx(0.00041222625588133795, rel=1.0e-12)


def test_micro_outputs_are_finite_and_mass_conservative(evidence):
    for point in evidence["micro"]["points"]:
        assert point["finite"] is True
        assert point["mass_relative_drift_max"] <= 1.0e-12
        assert point["rho_min"] > 0.0


def test_mutation_matrix_has_at_least_sixteen_cases(evidence):
    assert len(evidence["mutations"]) >= 16
    assert evidence["summary"]["mutation_cases"] == len(evidence["mutations"])


def test_all_mutations_are_rejected(evidence):
    assert all(row["rejected"] is True for row in evidence["mutations"])
    assert evidence["summary"]["mutation_rejections"] == len(evidence["mutations"])


def test_mutation_replay_is_fail_closed(evidence):
    for row in evidence["mutations"]:
        mutated = copy.deepcopy(evidence)
        mutated.pop("mutations", None)
        x111._apply_path(mutated, row["path"], x111._mutation_value(row))
        assert x111.validate_evidence(mutated, check_mutations=False), row["name"]


@pytest.mark.parametrize(
    "name",
    [
        "zero_ma_nonzero",
        "missing_zero",
        "duplicate_ma",
        "negative_rel",
        "nan_rel",
        "inf_rel",
        "bool_ma",
        "bool_rel",
        "ma_sq_mismatch",
        "zero_samples",
        "truncated_points",
        "extra_zero",
        "outlier_rel",
        "stored_slope",
        "stored_pass",
        "summary_false_accepts",
        "source_hash",
        "threshold_zero",
        "counterexample_points",
        "micro_config",
    ],
)
def test_each_declared_mutation_is_rejected(evidence, name):
    row = next(item for item in evidence["mutations"] if item["name"] == name)
    mutated = copy.deepcopy(evidence)
    mutated.pop("mutations", None)
    x111._apply_path(mutated, row["path"], x111._mutation_value(row))
    assert x111.validate_evidence(mutated, check_mutations=False)


def test_stored_slope_tamper_is_rejected(evidence):
    mutated = copy.deepcopy(evidence)
    mutated["micro"]["x111"]["fit"]["slope"] = 1.0
    assert "micro stored slope does not recompute" in x111.validate_evidence(mutated, check_mutations=False)


def test_summary_tamper_is_rejected(evidence):
    mutated = copy.deepcopy(evidence)
    mutated["summary"]["x98_false_accepts"] = 0
    assert "X98 false-accept count mismatch" in x111.validate_evidence(mutated, check_mutations=False)


def test_threshold_tamper_is_rejected(evidence):
    mutated = copy.deepcopy(evidence)
    mutated["thresholds"]["zero_ma_rel_max"] = 1.0
    assert "thresholds mismatch" in x111.validate_evidence(mutated, check_mutations=False)


def test_source_hash_tamper_is_rejected(evidence):
    mutated = copy.deepcopy(evidence)
    mutated["source"]["x98_sha256"] = "0" * 64
    assert "X98 source hash mismatch" in x111.validate_evidence(mutated, check_mutations=False)


def test_small_numerical_noise_preserves_exact_ma_squared_scaling():
    points = [
        {"ma": 0.0, "rel_fluct": 0.0},
        {"ma": 0.025, "rel_fluct": 0.004 * 0.025**2 * 0.999},
        {"ma": 0.05, "rel_fluct": 0.004 * 0.05**2 * 1.002},
        {"ma": 0.1, "rel_fluct": 0.004 * 0.1**2 * 0.9985},
    ]
    result = x111.evaluate_series(points, expected_ma=x111.MA_VALUES)
    assert result["pass"] is True
    assert result["amplitude"]["cv"] < 0.002


def test_generic_doubling_ladder_uses_expected_ratio():
    ma_values = (0.0, 0.02, 0.04, 0.08)
    points = [{"ma": ma, "rel_fluct": 0.004 * ma * ma} for ma in ma_values]
    result = x111.evaluate_series(points, expected_ma=ma_values)
    assert result["pass"] is True
    assert [row["expected_ratio"] for row in result["doubling"]] == pytest.approx([4.0, 4.0])


@pytest.mark.parametrize(
    "points",
    [
        None,
        [],
        [{"ma": 0.0, "rel_fluct": 0.0}],
        [{"ma": 0.0, "rel_fluct": 0.0}] * 4,
        [{"ma": 0.0, "rel_fluct": -1.0}] + [{"ma": ma, "rel_fluct": 1.0} for ma in (0.025, 0.05, 0.1)],
        [{"ma": 0.0, "rel_fluct": 0.0}] + [{"ma": ma, "rel_fluct": 0.0} for ma in (0.025, 0.05, 0.1)],
        [{"ma": 0.0, "rel_fluct": 0.0}] + [{"ma": ma, "rel_fluct": float("nan")} for ma in (0.025, 0.05, 0.1)],
        [{"ma": 0.0, "rel_fluct": 0.0}] + [{"ma": ma, "rel_fluct": 1.0 + 2.0j} for ma in (0.025, 0.05, 0.1)],
    ],
)
def test_invalid_point_contracts_fail_closed(points):
    result = x111.evaluate_series(points)
    assert result["valid"] is False
    assert result["pass"] is False


def test_zero_mach_point_is_mandatory():
    points = [
        {"ma": 0.025, "rel_fluct": 2.5e-6},
        {"ma": 0.05, "rel_fluct": 1.0e-5},
        {"ma": 0.1, "rel_fluct": 4.0e-5},
    ]
    result = x111.evaluate_series(points)
    assert result["valid"] is False
    assert "Ma=0" in result["reason"]


def test_positive_mach_zero_fluctuation_is_rejected():
    points = [
        {"ma": 0.0, "rel_fluct": 0.0},
        {"ma": 0.025, "rel_fluct": 0.0},
        {"ma": 0.05, "rel_fluct": 1.0e-5},
        {"ma": 0.1, "rel_fluct": 4.0e-5},
    ]
    result = x111.evaluate_series(points)
    assert result["valid"] is False
    assert "zero rel_fluct" in result["reason"]


def test_ma_squared_metadata_mismatch_is_rejected():
    points = [
        {"ma": 0.0, "ma_sq": 0.0, "rel_fluct": 0.0},
        {"ma": 0.025, "ma_sq": 1.0, "rel_fluct": 2.5e-6},
        {"ma": 0.05, "ma_sq": 0.0025, "rel_fluct": 1.0e-5},
        {"ma": 0.1, "ma_sq": 0.01, "rel_fluct": 4.0e-5},
    ]
    result = x111.evaluate_series(points)
    assert result["valid"] is False
    assert "inconsistent ma_sq" in result["reason"]


def test_sample_count_must_be_positive_integer():
    points = [
        {"ma": 0.0, "rel_fluct": 0.0, "n_samples": 150},
        {"ma": 0.025, "rel_fluct": 2.5e-6, "n_samples": 0},
        {"ma": 0.05, "rel_fluct": 1.0e-5, "n_samples": 150},
        {"ma": 0.1, "rel_fluct": 4.0e-5, "n_samples": 150},
    ]
    result = x111.evaluate_series(points)
    assert result["valid"] is False
    assert "invalid n_samples" in result["reason"]


def test_boolean_mach_is_rejected():
    points = [
        {"ma": 0.0, "rel_fluct": 0.0},
        {"ma": True, "rel_fluct": 2.5e-6},
        {"ma": 0.05, "rel_fluct": 1.0e-5},
        {"ma": 0.1, "rel_fluct": 4.0e-5},
    ]
    result = x111.evaluate_series(points)
    assert result["valid"] is False
    assert "non-boolean" in result["reason"]


def test_nonfinite_mach_is_rejected():
    points = [
        {"ma": 0.0, "rel_fluct": 0.0},
        {"ma": float("inf"), "rel_fluct": 2.5e-6},
        {"ma": 0.05, "rel_fluct": 1.0e-5},
        {"ma": 0.1, "rel_fluct": 4.0e-5},
    ]
    result = x111.evaluate_series(points)
    assert result["valid"] is False
    assert "invalid ma" in result["reason"]


def test_duplicate_mach_is_rejected():
    points = [
        {"ma": 0.0, "rel_fluct": 0.0},
        {"ma": 0.025, "rel_fluct": 2.5e-6},
        {"ma": 0.025, "rel_fluct": 2.6e-6},
        {"ma": 0.1, "rel_fluct": 4.0e-5},
    ]
    result = x111.evaluate_series(points)
    assert result["valid"] is False
    assert "duplicate ma" in result["reason"]


def test_wrong_declared_ladder_is_rejected():
    points = [
        {"ma": 0.0, "rel_fluct": 0.0},
        {"ma": 0.02, "rel_fluct": 1.6e-6},
        {"ma": 0.04, "rel_fluct": 6.4e-6},
        {"ma": 0.08, "rel_fluct": 2.56e-5},
    ]
    result = x111.evaluate_series(points, expected_ma=x111.MA_VALUES)
    assert result["valid"] is False
    assert "declared ladder" in result["reason"]


def test_unsorted_input_is_sorted_before_evaluation():
    points = [
        {"ma": 0.1, "rel_fluct": 4.0e-5},
        {"ma": 0.0, "rel_fluct": 0.0},
        {"ma": 0.05, "rel_fluct": 1.0e-5},
        {"ma": 0.025, "rel_fluct": 2.5e-6},
    ]
    result = x111.evaluate_series(points, expected_ma=x111.MA_VALUES)
    assert result["pass"] is True
    assert result["fit"]["ma_values"] == [0.025, 0.05, 0.1]


def test_math_isclose_not_used_as_physical_gate():
    # A perfect log-linear fit with the wrong exponent must still fail.
    points = [{"ma": 0.0, "rel_fluct": 0.0}]
    points += [{"ma": ma, "rel_fluct": 0.004 * math.sqrt(ma * ma)} for ma in (0.025, 0.05, 0.1)]
    result = x111.evaluate_series(points, expected_ma=x111.MA_VALUES)
    assert result["fit"]["r2"] == pytest.approx(1.0, abs=1.0e-15)
    assert result["fit"]["slope"] == pytest.approx(0.5, abs=1.0e-15)
    assert result["pass"] is False
