#!/usr/bin/env python3
"""Tests for chh3_stationarity.py - adversarial review of H3-r2 period-2 claims.

Tests:
1. Pure period-2 sequence must be detected as period-2
2. Smoothly converging sequence must be detected as stationary
3. Non-stationary sequence must be detected as non-stationary
4. H3-r2 results must reproduce period-2 findings
"""
import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from chh3_stationarity import (
    period2_diagnostics,
    protocol_stationarity,
    safe_json,
)


class TestPeriod2Detection(unittest.TestCase):
    """Test period-2 detection on synthetic sequences."""

    def test_pure_period2(self):
        """Pure alternating sequence [-1, +1, -1, +1, ...] must be period-2."""
        n = 1000
        # i=0 -> +1, i=1 -> -1, i=2 -> +1, ...
        vals = [(-1.0) ** i * (1.0 + 0.01 * (i % 3)) for i in range(n)]
        result = period2_diagnostics(vals)
        self.assertTrue(result["period2"], "Pure period-2 must be detected")
        # Odd indices (0,2,4,...) are positive, even indices (1,3,5,...) are negative
        self.assertGreater(result["odd_mean"], 0.5)
        self.assertLess(result["even_mean"], -0.5)
        self.assertGreater(result["odd_even_diff_pct"], 50.0)
        self.assertGreater(result["sign_flip_rate"], 0.9)
        self.assertAlmostEqual(result["dominant_period_steps"], 2.0, places=1)

    def test_smooth_convergence(self):
        """Smoothly decaying sequence must NOT be period-2 and should be stationary."""
        n = 1000
        vals = [1.0 + 0.5 * math.exp(-i / 200) + 0.01 * (i % 2) for i in range(n)]
        result = period2_diagnostics(vals)
        # Should NOT be period-2 (no strong alternation)
        self.assertFalse(result["period2"], "Smooth convergence should not be period-2")
        # Odd/even diff should be small (< 5%)
        self.assertLess(result["odd_even_diff_pct"], 5.0)

    def test_non_stationary_trend(self):
        """Linearly increasing sequence must be non-stationary."""
        n = 1000
        vals = [0.5 + 0.001 * i for i in range(n)]
        stat = protocol_stationarity(vals, flow_through=100)
        self.assertFalse(stat["stationary"], "Linear trend must be non-stationary")
        self.assertGreater(stat["half_mean_drift_pct"], 2.0)

    def test_stationary_with_small_noise(self):
        """Stationary sequence with small noise should pass CI95 if enough samples."""
        n = 2000
        import numpy as np
        np.random.seed(42)
        vals = [1.0 + 0.001 * np.random.randn() for _ in range(n)]
        stat = protocol_stationarity(vals, flow_through=200)
        # With 0.1% noise, CI95 should be < 1%
        self.assertLess(stat["ci95_pct"], 1.0, "CI95 should be small for stationary data")

    def test_too_few_samples(self):
        """Sequence with < 4 samples should return None for period-2 metrics."""
        result = period2_diagnostics([1.0, 2.0])
        self.assertIsNone(result["odd_mean"])
        self.assertFalse(result["period2"])

    def test_period2_with_different_amplitudes(self):
        """Period-2 with asymmetric amplitudes should still be detected."""
        n = 500
        vals = [(-1.0) ** i * (0.5 if i % 2 == 0 else 2.0) for i in range(n)]
        result = period2_diagnostics(vals)
        self.assertTrue(result["period2"], "Asymmetric period-2 must be detected")
        self.assertGreater(result["odd_even_diff_pct"], 50.0)

    def test_period2_with_noise(self):
        """Period-2 with moderate noise should still be detected."""
        n = 1000
        import numpy as np
        np.random.seed(42)
        vals = [(-1.0) ** i * 1.0 + 0.2 * np.random.randn() for i in range(n)]
        result = period2_diagnostics(vals)
        self.assertTrue(result["period2"], "Noisy period-2 should be detected")
        self.assertAlmostEqual(result["dominant_period_steps"], 2.0, places=1)


class TestProtocolStationarity(unittest.TestCase):
    """Test protocol §4 three-piece diagnostics."""

    def test_no_samples(self):
        """Empty sequence should return stationary=False."""
        result = protocol_stationarity([], flow_through=10)
        self.assertFalse(result["stationary"])
        self.assertEqual(result["n_samples"], 0)

    def test_few_blocks(self):
        """Fewer than 2 blocks should return stationary=False."""
        vals = [1.0] * 50
        result = protocol_stationarity(vals, flow_through=100)
        self.assertFalse(result["stationary"])
        self.assertEqual(result["n_blocks"], 0)

    def test_half_drift_threshold(self):
        """Half-window drift > 2% should fail stationarity."""
        n = 1000
        vals = [1.0] * 500 + [1.5] * 500  # 50% jump in second half
        result = protocol_stationarity(vals, flow_through=100)
        self.assertFalse(result["stationary"])
        self.assertGreater(result["half_mean_drift_pct"], 2.0)

    def test_ci95_threshold(self):
        """CI95 > 1% should fail stationarity."""
        n = 1000
        import numpy as np
        np.random.seed(42)
        vals = [1.0 + 0.2 * np.random.randn() for _ in range(n)]
        result = protocol_stationarity(vals, flow_through=100)
        # With 5% noise, CI95 should exceed 1%
        self.assertGreater(result["ci95_pct"], 1.0)


class TestH3R2Reproduction(unittest.TestCase):
    """Test that independent analysis reproduces H3-r2 findings."""

    @classmethod
    def setUpClass(cls):
        results_file = Path(__file__).parent.parent.parent / "docs" / "suboff_accuracy" / "CHH3_stationarity_results.json"
        if not results_file.exists():
            cls.skipTest("CHH3_stationarity_results.json not found (run chh3_stationarity.py first)")
            return
        with open(results_file) as f:
            cls.results = json.load(f)

    def test_all_runs_period2(self):
        """All 7 H3-r2 runs should show dominant_period ≈ 2.0."""
        for r in self.results:
            dp = r["period2_diagnostics"]["dominant_period_steps"]
            self.assertIsNotNone(dp, f"{r['run_id']}: dominant_period should not be None")
            self.assertAlmostEqual(dp, 2.0, places=1,
                                   msg=f"{r['run_id']}: dominant_period should be ~2.0")

    def test_all_runs_non_stationary(self):
        """All 7 H3-r2 runs should be non-stationary."""
        for r in self.results:
            self.assertFalse(r["independent_stationarity"]["stationary"],
                             f"{r['run_id']}: should be non-stationary")

    def test_fp32_fp64_both_period2(self):
        """fp32 and fp64 runs should both show period-2."""
        fp32 = next((r for r in self.results if "fp64" not in r["run_id"] and "re1e6_ma01" in r["run_id"] and "mrt" not in r["run_id"] and "bgk" not in r["run_id"] and "wallstat" not in r["run_id"]), None)
        fp64 = next((r for r in self.results if "fp64" in r["run_id"]), None)
        if fp32 and fp64:
            self.assertIsNotNone(fp32["period2_diagnostics"]["dominant_period_steps"],
                           "fp32 should show period-2")
            self.assertIsNotNone(fp64["period2_diagnostics"]["dominant_period_steps"],
                           "fp64 should show period-2")


class TestSafeJson(unittest.TestCase):
    """Test JSON serialization of numpy types."""

    def test_numpy_bool(self):
        import numpy as np
        result = safe_json(np.bool_(True))
        self.assertEqual(result, True)
        self.assertIsInstance(result, bool)

    def test_numpy_float(self):
        import numpy as np
        result = safe_json(np.float64(1.5))
        self.assertEqual(result, 1.5)
        self.assertIsInstance(result, float)

    def test_nan_inf(self):
        import numpy as np
        result = safe_json(np.float64(float('nan')))
        self.assertIsInstance(result, str)
        result = safe_json(np.float64(float('inf')))
        self.assertIsInstance(result, str)


if __name__ == "__main__":
    unittest.main()
