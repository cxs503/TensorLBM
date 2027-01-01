#!/usr/bin/env python3
"""X297 tests: BC sensitivity audit tool correctness and contract checks."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tools.suboff_accuracy.x297_bc_sensitivity import run_audit


class TestX297BCSensitivity(unittest.TestCase):
    """Tests for X297 BC sensitivity audit tool."""

    def test_01_all_four_arms_run(self):
        """All 4 arms must complete without error."""
        res = run_audit(L=15.0, Re=1000.0, warm=5, sample=10)
        self.assertIn("arm0_baseline", res["arm_results"])
        self.assertIn("arm1_inlet_zouhe", res["arm_results"])
        self.assertIn("arm2_outlet_convective", res["arm_results"])
        self.assertIn("arm3_walls_freestream", res["arm_results"])

    def test_02_arm_results_have_required_fields(self):
        """Each arm result must have steps, warm, sample, wall_s, fx_* fields."""
        res = run_audit(L=15.0, Re=1000.0, warm=5, sample=10)
        for name, arm_res in res["arm_results"].items():
            self.assertIn("steps", arm_res)
            self.assertIn("warm", arm_res)
            self.assertIn("sample", arm_res)
            self.assertIn("wall_s", arm_res)
            self.assertIn("fx_mean_all", arm_res)
            self.assertIn("fx_std_all", arm_res)
            self.assertIn("fx_tail_mean", arm_res)
            self.assertIn("fx_first_half", arm_res)
            self.assertIn("fx_second_half", arm_res)

    def test_03_comparisons_structure(self):
        """Comparisons must have rel_diff, abs_rel_diff_pct, below_5pct."""
        res = run_audit(L=15.0, Re=1000.0, warm=5, sample=10)
        for name in ["arm1_inlet_zouhe", "arm2_outlet_convective", "arm3_walls_freestream"]:
            self.assertIn(name, res["comparisons"])
            comp = res["comparisons"][name]
            self.assertIn("rel_diff_vs_baseline", comp)
            self.assertIn("abs_rel_diff_pct", comp)
            self.assertIn("below_5pct", comp)

    def test_04_hypothesis_flags(self):
        """hypothesis_supported and falsification_triggered must be boolean."""
        res = run_audit(L=15.0, Re=1000.0, warm=5, sample=10)
        self.assertIsInstance(res["hypothesis_supported"], bool)
        self.assertIsInstance(res["falsification_triggered"], bool)
        self.assertEqual(res["hypothesis_supported"], res["all_below_5pct"])
        self.assertEqual(res["falsification_triggered"], not res["all_below_5pct"])

    def test_05_fx_values_are_finite(self):
        """All fx values must be finite (no NaN/Inf)."""
        res = run_audit(L=15.0, Re=1000.0, warm=5, sample=10)
        for name, arm_res in res["arm_results"].items():
            self.assertTrue(np.isfinite(arm_res["fx_mean_all"]),
                            f"{name} fx_mean_all is not finite")
            self.assertTrue(np.isfinite(arm_res["fx_tail_mean"]),
                            f"{name} fx_tail_mean is not finite")

    def test_06_steps_match_sample(self):
        """Number of fx samples must equal sample parameter."""
        res = run_audit(L=15.0, Re=1000.0, warm=5, sample=10)
        for name, arm_res in res["arm_results"].items():
            self.assertEqual(arm_res["steps"], arm_res["sample"],
                             f"{name} steps={arm_res['steps']} != sample={arm_res['sample']}")

    def test_07_baseline_half_diff_computed(self):
        """Baseline half-diff must be computed and finite."""
        res = run_audit(L=15.0, Re=1000.0, warm=5, sample=10)
        self.assertTrue(np.isfinite(res["baseline_half_diff_pct"]),
                        "baseline_half_diff_pct is not finite")

    def test_08_comparisons_are_computed(self):
        """Comparisons must be computed for all variant arms."""
        res = run_audit(L=15.0, Re=1000.0, warm=5, sample=10)
        for name in ["arm1_inlet_zouhe", "arm2_outlet_convective", "arm3_walls_freestream"]:
            self.assertIn(name, res["comparisons"])
            comp = res["comparisons"][name]
            # rel_diff_vs_baseline should be a finite number (even if very small)
            self.assertTrue(np.isfinite(comp["rel_diff_vs_baseline"]),
                            f"{name} rel_diff_vs_baseline is not finite")
            # abs_rel_diff_pct should be non-negative
            self.assertGreaterEqual(comp["abs_rel_diff_pct"], 0)
            # below_5pct should be boolean
            self.assertIsInstance(comp["below_5pct"], bool)


if __name__ == "__main__":
    unittest.main()
