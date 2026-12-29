#!/usr/bin/env python3
"""Tests for the X100 statistical calibration of the frozen protocol-4 stationarity gate."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from tools.suboff_accuracy import x100_stationarity_calibration as x100

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/suboff_accuracy/X100_stationarity_calibration.json"
MARKDOWN = ROOT / "docs/suboff_accuracy/X100_stationarity_calibration.md"


@pytest.fixture(scope="module")
def gate():
    return x100.load_gate()


@pytest.fixture(scope="module")
def evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def _coverage_row(evidence: dict, n: int, phi: float) -> dict:
    for row in evidence["coverage"]:
        if row["n_blocks"] == n and row["phi"] == phi:
            return row
    raise KeyError((n, phi))


def _drift_row(evidence: dict, n: int, phi: float, drift: float) -> dict:
    for row in evidence["drift"]:
        if (
            row["n_blocks"] == n
            and row["phi"] == phi
            and row["drift_pct_of_mean"] == drift
        ):
            return row
    raise KeyError((n, phi, drift))


# --- closed-form models -------------------------------------------------------


def test_inflation_closed_form_matches_large_monte_carlo() -> None:
    means = x100.simulate_block_means(11, 40000, 8, 0.75)
    observed = float(np.std(means.mean(axis=1), ddof=1) * math.sqrt(8) / 0.01)
    theory = x100.inflation_factor(8, 0.75)
    assert abs(observed - theory) / theory <= 0.03


def test_inflation_edge_values() -> None:
    assert x100.inflation_factor(8, 0.0) == pytest.approx(1.0)
    assert x100.inflation_factor(8, 0.5) == pytest.approx(1.5821, abs=5.0e-4)
    assert x100.inflation_factor(2000, 0.5) == pytest.approx(
        math.sqrt(3.0), abs=0.01
    )
    assert x100.inflation_factor(10, 0.4) == x100.inflation_factor(10, 0.4)


def test_inflation_rejects_invalid_arguments() -> None:
    for bad in ((1, 0.5), (8, 1.0), (8, -1.0), (8, float("nan")), (8, float("inf"))):
        with pytest.raises(ValueError):
            x100.inflation_factor(*bad)


def test_sample_bias_model_matches_expected_sample_variance() -> None:
    n, phi = 8, 0.75
    means = x100.simulate_block_means(12, 40000, n, phi)
    sample_variance = float(np.mean(np.var(means, axis=1, ddof=1)))
    v = x100.inflation_factor(n, phi) ** 2
    expected = 0.01**2 * (n - v) / (n - 1)
    assert sample_variance == pytest.approx(expected, rel=0.03)
    assert x100.sample_bias_inflation_factor(n, phi) == pytest.approx(2.8525, abs=5.0e-3)


def test_sample_bias_model_rejects_degenerate_cases() -> None:
    for bad in ((1, 0.5), (8, 1.0), (8, -1.0)):
        with pytest.raises(ValueError):
            x100.sample_bias_inflation_factor(*bad)


# --- AR(1) generator ----------------------------------------------------------


def test_ar1_generator_recovers_lag1_autocorrelation() -> None:
    for phi in (0.25, 0.5, 0.75):
        means = x100.simulate_block_means(13, 4000, 64, phi)
        rho = float(x100._lag1_autocorrelation(means).mean())
        assert abs(rho - phi) < 0.08


def test_ar1_generator_has_unit_marginal_variance_and_mean() -> None:
    means = x100.simulate_block_means(14, 20000, 16, 0.5)
    column_sd = means.std(axis=0)
    assert np.all(np.abs(column_sd - 0.01) < 0.0005)
    assert abs(float(means.mean()) - 1.0) < 5.0e-4


def test_drift_ramp_is_centered_on_one() -> None:
    means = x100.simulate_block_means(15, 5, 8, 0.5, sigma_rel=0.0, drift_pct=8.0)
    block_means = means.mean(axis=1)
    assert float(block_means.mean()) == pytest.approx(1.0, abs=1.0e-12)
    assert float(means[0, 0]) == pytest.approx(0.96, abs=1.0e-12)
    assert float(means[0, -1]) == pytest.approx(1.04, abs=1.0e-12)


def test_generator_rejects_invalid_arguments() -> None:
    for bad in ((1, 10, 8, 1.0), (1, 10, 8, float("nan")), (1, 0, 8, 0.5), (1, 10, 1, 0.5)):
        with pytest.raises(ValueError):
            x100.simulate_block_means(*bad)


# --- coverage and correction --------------------------------------------------


def test_iid_coverage_is_near_nominal(gate) -> None:
    row = x100.coverage_cell(gate, 8, 0.0, seed=21, trials=4000)
    assert 0.93 <= row["coverage_naive_ci95"] <= 0.97
    assert abs(row["inflation_observed"] - 1.0) < 0.06


def test_naive_coverage_collapses_with_autocorrelation(gate) -> None:
    coverages = [
        x100.coverage_cell(gate, 8, phi, seed=22, trials=3000)["coverage_naive_ci95"]
        for phi in (0.0, 0.5, 0.75, 0.9)
    ]
    assert coverages == sorted(coverages, reverse=True)
    assert coverages[-1] < 0.5


def test_plugin_estimator_improves_coverage(gate) -> None:
    row = x100.coverage_cell(gate, 32, 0.75, seed=23, trials=4000)
    assert row["coverage_corrected_ci95"] >= row["coverage_naive_ci95"] + 0.25
    assert 0.85 <= row["coverage_corrected_ci95"] <= 0.98


def test_plugin_estimator_does_not_narrow_iid_intervals(gate) -> None:
    row = x100.coverage_cell(gate, 16, 0.0, seed=24, trials=3000)
    assert row["median_corrected_over_naive_ratio"] >= 0.95
    assert row["coverage_corrected_ci95"] >= row["coverage_naive_ci95"] - 0.02


def test_coverage_cell_is_deterministic(gate) -> None:
    first = x100.coverage_cell(gate, 8, 0.75, seed=25, trials=800)
    second = x100.coverage_cell(gate, 8, 0.75, seed=25, trials=800)
    other = x100.coverage_cell(gate, 8, 0.75, seed=26, trials=800)
    assert first == second
    assert first["coverage_naive_ci95"] != other["coverage_naive_ci95"]


# --- frozen gate integration --------------------------------------------------


def test_thresholds_are_the_frozen_protocol_values() -> None:
    assert x100.THRESHOLDS == {
        "ci95_pct": 1.0,
        "half_window_diff_pct": 2.0,
        "trend_pct": 1.0,
        "min_blocks": 8,
        "min_window_fraction": 0.20,
    }
    assert x100.GATE_KWARGS["ci_threshold_pct"] == 1.0
    assert x100.GATE_KWARGS["trend_threshold_pct"] == 1.0


def test_gate_accepts_well_behaved_series_and_rejects_large_drift(gate) -> None:
    rng = np.random.default_rng(31)
    blocks = rng.standard_normal(8) * 0.002 + 1.0
    series, warmup, ftt = x100.expand_to_series(blocks)
    result = gate.assess_stationarity(
        [float(v) for v in series],
        total_steps=len(series),
        warmup_steps=warmup,
        flow_through_steps=float(ftt),
        **x100.GATE_KWARGS,
    )
    assert result["stationary"] is True
    strong = x100.drift_cell(gate, 8, 0.0, 8.0, seed=32, trials=80)
    assert strong["accept_rate"] <= 0.05


def test_drift_false_acceptance_rises_with_phi(gate) -> None:
    low = x100.drift_cell(gate, 8, 0.0, 2.0, seed=33, trials=200)
    high = x100.drift_cell(gate, 8, 0.75, 2.0, seed=33, trials=200)
    assert high["accept_rate"] > low["accept_rate"]


def test_within_block_noise_does_not_change_drift_acceptance_materially(gate) -> None:
    clean = x100.drift_cell(gate, 8, 0.5, 4.0, seed=34, trials=200, within_cv=0.0)
    noisy = x100.drift_cell(gate, 8, 0.5, 4.0, seed=34, trials=200, within_cv=0.3)
    assert abs(clean["accept_rate"] - noisy["accept_rate"]) <= 0.08


# --- evidence bundle ----------------------------------------------------------


def test_evidence_schema_and_verdict(evidence) -> None:
    assert evidence["schema"] == x100.SCHEMA
    assert evidence["lane"] == "X100"
    assert evidence["verdict"]["all_checks_pass"] is True
    assert all(evidence["verdict"]["checks"].values())
    assert isinstance(evidence["verdict"]["prereg_checks"], dict)


def test_evidence_hashes_are_pinned(evidence) -> None:
    gate_sha = hashlib.sha256(x100.GATE_PATH.read_bytes()).hexdigest()
    assert evidence["gate_source"]["sha256"] == gate_sha
    x59_sha = hashlib.sha256(x100.X59_EVIDENCE.read_bytes()).hexdigest()
    assert evidence["archive"]["x59_evidence_sha256"] == x59_sha


def test_coverage_grid_is_complete(evidence) -> None:
    keys = {(r["n_blocks"], r["phi"]) for r in evidence["coverage"]}
    assert keys == {
        (n, phi) for n in x100.N_GRID for phi in x100.PHI_GRID
    }
    for row in evidence["coverage"]:
        assert row["trials"] == x100.TRIALS_COVERAGE
        assert 0.0 <= row["coverage_naive_ci95"] <= 1.0
        assert 0.0 <= row["coverage_corrected_ci95"] <= 1.0
        assert row["effective_blocks_theory"] == pytest.approx(
            row["n_blocks"] * (1.0 - row["phi"]) / (1.0 + row["phi"])
        )


def test_drift_grid_is_complete(evidence) -> None:
    keys = {
        (r["n_blocks"], r["phi"], r["drift_pct_of_mean"]) for r in evidence["drift"]
    }
    assert keys == {
        (n, phi, drift)
        for n in x100.DRIFT_N_GRID
        for phi in x100.DRIFT_PHI_GRID
        for drift in x100.DRIFT_GRID_PCT
    }
    assert len(evidence["drift"]) == 32


def test_evidence_cell_reproduces_from_stored_seed(gate, evidence) -> None:
    row = _coverage_row(evidence, 8, 0.75)
    recomputed = x100.coverage_cell(
        gate, 8, 0.75, seed=row["seed"], trials=row["trials"]
    )
    assert recomputed["coverage_naive_ci95"] == row["coverage_naive_ci95"]
    assert recomputed["coverage_corrected_ci95"] == row["coverage_corrected_ci95"]
    assert recomputed["inflation_observed"] == row["inflation_observed"]


def test_sample_bias_model_and_gating_checks(evidence) -> None:
    assert all(
        row["inflation_relative_error_sample_bias"] <= 0.10 for row in evidence["coverage"]
    )
    assert _coverage_row(evidence, 8, 0.75)["coverage_naive_ci95"] <= 0.82
    assert 0.93 <= _coverage_row(evidence, 8, 0.0)["coverage_naive_ci95"] <= 0.97
    assert all(
        row["coverage_corrected_ci95"] >= 0.88
        for row in evidence["coverage"]
        if row["effective_blocks_theory"] >= 4.5
    )
    assert all(
        row["coverage_corrected_ci95"] >= 0.91
        for row in evidence["coverage"]
        if row["effective_blocks_theory"] >= 9.0
    )


def test_drift_findings_are_recorded(evidence) -> None:
    assert _drift_row(evidence, 8, 0.0, 0.0)["accept_rate"] <= 0.6
    assert _drift_row(evidence, 8, 0.75, 2.0)["accept_rate"] > _drift_row(
        evidence, 8, 0.0, 2.0
    )["accept_rate"]
    assert max(
        row["accept_rate"] for row in evidence["drift"] if row["drift_pct_of_mean"] == 8.0
    ) <= 0.02


def test_archive_replay_agrees_with_x59(evidence) -> None:
    archive = evidence["archive"]
    assert archive["n_runs"] == 4
    assert archive["n_agreements"] == 4
    assert archive["n_stationary"] == 0
    assert archive["max_shared_relative_difference"] <= 1.0e-12
    assert archive["n_runs_with_zero_protocol_blocks"] == 4
    for row in archive["runs"]:
        assert row["agrees_with_x59"] is True
        assert row["n_complete_ftt_blocks"] == 0
        assert row["diagnostic_subblocks"]["n_blocks"] == 8
        assert row["source_sha256"] == hashlib.sha256(
            (ROOT / row["source_path"]).read_bytes()
        ).hexdigest()


def test_prediction_ledger_is_consistent(evidence) -> None:
    predictions = evidence["verdict"]["predictions"]
    rows = predictions["rows"]
    assert predictions["n_predictions"] == len(rows)
    assert predictions["n_confirmed"] + predictions["n_falsified"] == len(rows)
    assert predictions["n_confirmed"] == sum(1 for r in rows if r["status"] == "confirmed")
    for row in rows:
        assert row["status"] in ("confirmed", "falsified")
    assert evidence["verdict"]["prediction_all_confirmed"] is False


def test_deterministic_repeat_flag(evidence) -> None:
    assert evidence["deterministic_repeat"] is True
    assert _coverage_row(evidence, 8, 0.0)["seed"] == x100.SEEDS["coverage"]


def test_markdown_matches_evidence(evidence) -> None:
    text = MARKDOWN.read_text(encoding="utf-8")
    assert evidence["gate_source"]["sha256"][:16] in text
    assert "Registered checks: **PASS**" in text
    row = _coverage_row(evidence, 8, 0.75)
    assert f"{row['coverage_naive_ci95']:.4f}" in text
    assert f"{row['inflation_theory_sample_bias']:.4f}" in text
    assert "unverified" not in text.lower()


def test_check_command_passes() -> None:
    assert x100.check_evidence(EVIDENCE, MARKDOWN) is True


def test_selftest_passes() -> None:
    assert x100.selftest() is True
