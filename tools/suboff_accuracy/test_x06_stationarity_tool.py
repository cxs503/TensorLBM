"""Tests for x06_stationarity_tool — SUBOFF §4 stationarity checker.

Five synthetic sequences:
  - S1: perfectly stationary (constant C_T)
  - S2: stationary with small Gaussian noise (σ = 0.1 % of mean)
  - S3: stationary with moderate noise (σ = 0.5 % of mean)
  - S4: non-stationary — linear drift (trend > 2 %)
  - S5: non-stationary — large oscillations (CI95 > 1 %)

All runs in the container (no remote compute).
"""

from __future__ import annotations

import math
import sys
import unittest

import numpy as np

# Ensure the repo src is on the path.
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent.parent / "src"))

from tools.suboff_accuracy.x06_stationarity_tool import (
    _CI95_TOLERANCE_PCT,
    _MIN_BLOCKS_FOR_CI95,
    _PROTOCOL_MIN_WARMUP_FTT,
    _SPLIT_HALF_TOLERANCE_PCT,
    check_stationarity,
)

# ---------------------------------------------------------------------------
# Synthetic data generators
# ---------------------------------------------------------------------------
_CT_REF = 0.003142  # SUBOFF AFF-1 experimental C_T
_FTT = 100          # flow-through in steps (for synthetic tests)
_WARMUP = 250       # 2.5 FTT warmup


def _make_stationary(mean: float, sigma: float, n: int, seed: int = 42) -> list[float]:
    """Stationary series: mean ± Gaussian noise."""
    rng = np.random.default_rng(seed)
    return (mean + rng.normal(0, sigma * mean, n)).tolist()


def _make_drifting(mean: float, drift_per_ftt: float, n: int, seed: int = 42) -> list[float]:
    """Non-stationary series with linear drift."""
    rng = np.random.default_rng(seed)
    steps = np.arange(n)
    drift = drift_per_ftt * mean * steps / _FTT
    noise = rng.normal(0, 0.001 * mean, n)
    return (mean + drift + noise).tolist()


def _make_oscillating(mean: float, amplitude: float, period: int, n: int, seed: int = 42) -> list[float]:
    """Non-stationary series with periodic oscillation."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    osc = amplitude * mean * np.sin(2 * math.pi * t / period)
    noise = rng.normal(0, 0.001 * mean, n)
    return (mean + osc + noise).tolist()


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------
class TestStationarityTool(unittest.TestCase):
    """Five synthetic sequences: 3 stationary, 2 non-stationary."""

    # --- S1: perfectly stationary (constant C_T) ---
    def test_s1_constant(self):
        series = [_CT_REF] * 800
        report = check_stationarity(
            series,
            flow_through_steps=_FTT,
            warmup_steps=_WARMUP,
        )
        self.assertTrue(report.is_stationary, f"S1 should be stationary: {report.reason}")
        self.assertEqual(report.warmup.passes, True)
        self.assertEqual(report.split_half.passes, True)
        self.assertEqual(report.ci95.passes, True)
        self.assertEqual(report.reason, "")

    # --- S2: stationary with small Gaussian noise (σ = 0.1 %) ---
    def test_s2_small_noise(self):
        series = _make_stationary(_CT_REF, 0.001, 800, seed=42)
        report = check_stationarity(
            series,
            flow_through_steps=_FTT,
            warmup_steps=_WARMUP,
        )
        self.assertTrue(report.is_stationary, f"S2 should be stationary: {report.reason}")
        self.assertEqual(report.warmup.passes, True)
        self.assertLess(report.split_half.half_mean_drift_pct, _SPLIT_HALF_TOLERANCE_PCT)
        self.assertLess(report.ci95.ci95_half_width_pct, _CI95_TOLERANCE_PCT)

    # --- S3: stationary with moderate noise (σ = 0.5 %) ---
    def test_s3_moderate_noise(self):
        series = _make_stationary(_CT_REF, 0.005, 800, seed=42)
        report = check_stationarity(
            series,
            flow_through_steps=_FTT,
            warmup_steps=_WARMUP,
        )
        self.assertTrue(report.is_stationary, f"S3 should be stationary: {report.reason}")
        self.assertEqual(report.warmup.passes, True)
        self.assertLess(report.split_half.half_mean_drift_pct, _SPLIT_HALF_TOLERANCE_PCT)
        self.assertLess(report.ci95.ci95_half_width_pct, _CI95_TOLERANCE_PCT)

    # --- S4: non-stationary — linear drift (trend > 2 %) ---
    def test_s4_linear_drift(self):
        series = _make_drifting(_CT_REF, 0.05, 800, seed=42)
        report = check_stationarity(
            series,
            flow_through_steps=_FTT,
            warmup_steps=_WARMUP,
        )
        self.assertFalse(report.is_stationary, f"S4 should NOT be stationary: {report.reason}")
        self.assertEqual(report.warmup.passes, True)
        self.assertEqual(report.split_half.passes, False)
        self.assertGreater(report.split_half.half_mean_drift_pct, _SPLIT_HALF_TOLERANCE_PCT)

    # --- S5: non-stationary — large oscillations (CI95 > 1 %) ---
    # Amplitude 10% of mean with period=50 steps ensures CI95 exceeds 1%
    def test_s5_oscillations(self):
        series = _make_oscillating(_CT_REF, 0.10, 50, 800, seed=42)
        report = check_stationarity(
            series,
            flow_through_steps=_FTT,
            warmup_steps=_WARMUP,
            block_size=10,  # small blocks to capture oscillation
        )
        self.assertFalse(report.is_stationary, f"S5 should NOT be stationary: {report.reason}")
        self.assertEqual(report.warmup.passes, True)
        self.assertEqual(report.ci95.passes, False)
        self.assertGreater(report.ci95.ci95_half_width_pct, _CI95_TOLERANCE_PCT)

    # --- S6: insufficient warmup (should fail warmup check) ---
    def test_s6_insufficient_warmup(self):
        series = _make_stationary(_CT_REF, 0.001, 800, seed=42)
        report = check_stationarity(
            series,
            flow_through_steps=_FTT,
            warmup_steps=50,  # only 0.5 FTT
        )
        self.assertFalse(report.is_stationary, f"S6 should NOT be stationary: {report.reason}")
        self.assertEqual(report.warmup.passes, False)

    # --- S7: empty series ---
    def test_s7_empty(self):
        report = check_stationarity(
            [],
            flow_through_steps=_FTT,
            warmup_steps=_WARMUP,
        )
        self.assertFalse(report.is_stationary)
        self.assertIn("empty", report.reason.lower())

    # --- S8: to_dict round-trip ---
    def test_s8_to_dict(self):
        series = _make_stationary(_CT_REF, 0.001, 800, seed=42)
        report = check_stationarity(
            series,
            flow_through_steps=_FTT,
            warmup_steps=_WARMUP,
        )
        d = report.to_dict()
        self.assertIn("is_stationary", d)
        self.assertIn("warmup", d)
        self.assertIn("split_half", d)
        self.assertIn("ci95", d)
        self.assertIn("block_report", d)
        self.assertTrue(d["is_stationary"])

    # --- S9: protocol constants are reasonable ---
    def test_s9_protocol_constants(self):
        self.assertEqual(_PROTOCOL_MIN_WARMUP_FTT, 2.0)
        self.assertEqual(_SPLIT_HALF_TOLERANCE_PCT, 2.0)
        self.assertEqual(_CI95_TOLERANCE_PCT, 1.0)
        self.assertEqual(_MIN_BLOCKS_FOR_CI95, 8)


# ---------------------------------------------------------------------------
# Quick smoke test (run directly)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Run tests with verbose output
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestStationarityTool)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
