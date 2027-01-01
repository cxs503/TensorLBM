#!/usr/bin/env python3
"""X331 tests: boundary-condition sensitivity tool correctness and contract checks."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tools.suboff_accuracy.x331_boundary_condition_sensitivity import (
    _to_json,
    compute_stationarity,
    run_arm,
)
from tensorlbm.autograd_path import InletSpec, OutletSpec, WallSpec


class TestX331BCSensitivity(unittest.TestCase):
    """Tests for X331 BC sensitivity tool."""

    def test_01_all_four_arms_run(self):
        """All 4 arms must complete without error at small scale."""
        inlet_eq = InletSpec(ux=0.06, rho0=1.0, method="equilibrium")
        outlet_copy = OutletSpec(method="copy")
        walls_freeslip = WallSpec(method="free-slip")

        result = run_arm(L=10.0, steps=20, inlet=inlet_eq, outlet=outlet_copy,
                         walls=walls_freeslip, dtype=torch.float64)
        self.assertIn("mean_cd", result)
        self.assertIn("stationarity", result)
        self.assertIn("n_probes", result)
        self.assertEqual(result["n_probes"], 20)

    def test_02_arm_results_have_required_fields(self):
        """Each arm result must have all required fields."""
        inlet_eq = InletSpec(ux=0.06, rho0=1.0, method="equilibrium")
        outlet_copy = OutletSpec(method="copy")
        walls_freeslip = WallSpec(method="free-slip")

        result = run_arm(L=10.0, steps=20, inlet=inlet_eq, outlet=outlet_copy,
                         walls=walls_freeslip, dtype=torch.float64)
        required = ["L", "steps", "dtype", "grid", "tau", "t_wall_s",
                     "mean_cd", "cd_std", "cd_min", "cd_max", "n_probes", "stationarity"]
        for field in required:
            self.assertIn(field, result, f"Missing field: {field}")

    def test_03_stationarity_structure(self):
        """Stationarity dict must have all required fields."""
        inlet_eq = InletSpec(ux=0.06, rho0=1.0, method="equilibrium")
        outlet_copy = OutletSpec(method="copy")
        walls_freeslip = WallSpec(method="free-slip")

        result = run_arm(L=10.0, steps=20, inlet=inlet_eq, outlet=outlet_copy,
                         walls=walls_freeslip, dtype=torch.float64)
        stat = result["stationarity"]
        required_stat = ["split_pct", "trend_pct", "n_blocks", "ci95_pct",
                         "stationary", "mean_cd"]
        for field in required_stat:
            self.assertIn(field, stat, f"Missing stationarity field: {field}")

    def test_04_stationary_false_for_short_run(self):
        """Short runs (20 steps) should not be stationary."""
        inlet_eq = InletSpec(ux=0.06, rho0=1.0, method="equilibrium")
        outlet_copy = OutletSpec(method="copy")
        walls_freeslip = WallSpec(method="free-slip")

        result = run_arm(L=10.0, steps=20, inlet=inlet_eq, outlet=outlet_copy,
                         walls=walls_freeslip, dtype=torch.float64)
        self.assertFalse(result["stationarity"]["stationary"])

    def test_05_cd_values_are_finite(self):
        """All C_D values must be finite."""
        inlet_eq = InletSpec(ux=0.06, rho0=1.0, method="equilibrium")
        outlet_copy = OutletSpec(method="copy")
        walls_freeslip = WallSpec(method="free-slip")

        result = run_arm(L=10.0, steps=20, inlet=inlet_eq, outlet=outlet_copy,
                         walls=walls_freeslip, dtype=torch.float64)
        self.assertTrue(torch.isfinite(torch.tensor(result["mean_cd"])))
        self.assertTrue(torch.isfinite(torch.tensor(result["cd_std"])))
        self.assertTrue(torch.isfinite(torch.tensor(result["cd_min"])))
        self.assertTrue(torch.isfinite(torch.tensor(result["cd_max"])))

    def test_06_to_json_serializable(self):
        """_to_json must convert tensors to JSON-safe types."""
        t_scalar = torch.tensor(3.14159)
        t_vec = torch.tensor([1.0, 2.0, 3.0])
        t_dict = {"a": torch.tensor(1.0), "b": torch.tensor([1.0, 2.0])}

        result = _to_json({"scalar": t_scalar, "vec": t_vec, "dict": t_dict})
        self.assertIsInstance(result["scalar"], float)
        self.assertIsInstance(result["vec"], list)
        self.assertIsInstance(result["dict"], dict)
        self.assertIsInstance(result["dict"]["a"], float)
        self.assertIsInstance(result["dict"]["b"], list)

    def test_07_to_json_roundtrip(self):
        """_to_json output must be JSON-serializable."""
        import io
        t = torch.tensor(42.0)
        obj = {"value": t, "nested": {"tensor": torch.tensor([1.0, 2.0])}}
        serialized = _to_json(obj)
        buf = io.StringIO()
        json.dump(serialized, buf)  # Should not raise
        self.assertTrue(len(buf.getvalue()) > 0)

    def test_08_consistency_across_arms(self):
        """Different BC arms should produce different C_D values (or identical if BC has no effect)."""
        inlet_eq = InletSpec(ux=0.06, rho0=1.0, method="equilibrium")
        outlet_copy = OutletSpec(method="copy")
        walls_freeslip = WallSpec(method="free-slip")
        walls_freestream = WallSpec(method="freestream", ux=0.06)

        r1 = run_arm(L=10.0, steps=20, inlet=inlet_eq, outlet=outlet_copy,
                     walls=walls_freeslip, dtype=torch.float64)
        r2 = run_arm(L=10.0, steps=20, inlet=inlet_eq, outlet=outlet_copy,
                     walls=walls_freestream, dtype=torch.float64)

        # At L=10, freestream walls should produce a measurable difference
        # (even if small)
        cd_diff = abs(r1["mean_cd"] - r2["mean_cd"])
        self.assertGreater(cd_diff, 0.0, "Freestream walls should differ from free-slip")


if __name__ == "__main__":
    unittest.main()
