#!/usr/bin/env python3
"""Unit and independent cross-check tests for the X03 momentum gate.

The X03 gate verifies that the nested 2:1 block AMR conserves momentum (not
only mass) and reproduces the existing ``test_nested_static_block_amr``
failure: the per-direction reflux residual is ~5e-6 in float32 (rounding),
which is far above the absolute 2e-11 threshold but negligible relative to
the root-grid total mass (2.3e-9).  A synthetic zero-mass / non-zero-momentum
residual must be flagged by the momentum gate even though the mass-only gate
would pass it.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import torch

TOOLS_DIR = Path(__file__).resolve().parent
REPO = TOOLS_DIR.parents[1]
SRC = REPO / "src"
for _path in (str(TOOLS_DIR), str(SRC)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import x03_nested_momentum_gate as x03  # noqa: E402


class TestMomentumResidual(unittest.TestCase):
    """The momentum residual is the lattice-velocity weighted sum."""

    def test_zero_mass_nonzero_momentum_is_detected(self):
        residual = torch.zeros(19, dtype=torch.float64)
        residual[1] = 1.0  # +x
        residual[3] = -1.0  # +y
        mass = float(residual.sum())
        mom = x03.momentum_residual(residual)
        self.assertEqual(mass, 0.0)
        self.assertEqual(float(mom[0]), 1.0)
        self.assertEqual(float(mom[1]), -1.0)
        self.assertEqual(float(mom[2]), 0.0)

    def test_mass_only_gate_would_miss_it(self):
        record = x03.check_synthetic_counterexample()
        self.assertTrue(record["mass_only_gate_would_pass"])
        self.assertEqual(record["momentum_gate_verdict"], "MOMENTUM_NOT_CONSERVED")

    def test_rejects_wrong_shape(self):
        with self.assertRaises(ValueError):
            x03.momentum_residual(torch.zeros(5))


class TestNestedConservation(unittest.TestCase):
    """The nested 2:1 AMR conserves mass and momentum in float32."""

    def test_three_level_conserved_and_stable(self):
        record = x03.run_nested_conservation_check(levels=3, steps=50, seed=23)
        self.assertEqual(record["verdict"], "CONSERVED_AND_STABLE")
        self.assertLessEqual(record["mass_drift_rel"], 1.0e-7)
        self.assertLessEqual(record["momentum_residual_rel"], 1.0e-8)
        self.assertTrue(record["finite_everywhere"])
        self.assertTrue(record["positive_density"])

    def test_four_level_conserved_and_stable(self):
        record = x03.run_nested_conservation_check(levels=4, steps=50, seed=23)
        self.assertEqual(record["verdict"], "CONSERVED_AND_STABLE")
        self.assertLessEqual(record["mass_drift_rel"], 1.0e-7)
        self.assertLessEqual(record["momentum_residual_rel"], 1.0e-8)
        self.assertTrue(record["finite_everywhere"])
        self.assertTrue(record["positive_density"])

    def test_reproduces_existing_test_failure_magnitude(self):
        """The existing 2e-11 absolute threshold is unachievable in float32.

        The per-direction reflux residual is ~5e-6 (float32 rounding), six
        orders of magnitude above the absolute 2e-11 threshold, while the
        relative mass drift (6e-8) and relative momentum residual (2.3e-9)
        both pass the proper relative gates.
        """
        record = x03.run_nested_conservation_check(levels=3, steps=50, seed=23)
        self.assertGreater(record["max_mass_residual"], 1.0e-6)
        self.assertGreater(record["max_momentum_residual"], 1.0e-6)
        self.assertLess(record["mass_drift_rel"], 1.0e-7)
        self.assertLess(record["momentum_residual_rel"], 1.0e-8)

    def test_fp64_residual_is_machine_precision(self):
        """In float64 the same reflux residual drops to ~1e-15.

        This isolates the root cause: the ~5e-6 residual is float32 rounding
        in the correction application, not a conservation defect.
        """
        torch.manual_seed(23)
        from tensorlbm.d3q19 import equilibrium3d
        from tensorlbm.refinement import BoxRegion
        from tensorlbm.solver3d import collide_mrt3d, stream3d
        from tensorlbm.static_block_amr import (
            AMRAdvanceResult,
            NestedStaticBlockAMR3D,
            StaticBlockAMRConfig,
        )

        def _equilibrium(shape):
            rho = torch.full(shape, 1.01, dtype=torch.float64)
            ux = torch.full(shape, 0.025, dtype=torch.float64)
            uy = torch.full(shape, -0.006, dtype=torch.float64)
            uz = torch.full(shape, 0.003, dtype=torch.float64)
            return equilibrium3d(rho, ux, uy, uz)

        outer = StaticBlockAMRConfig(
            BoxRegion(x0=3, x1=11, y0=3, y1=9, z0=3, z1=9),
            tau_coarse=0.56,
        )
        inner = StaticBlockAMRConfig(
            BoxRegion(x0=4, x1=14, y0=4, y1=10, z0=4, z1=10),
            tau_coarse=outer.tau_fine,
        )
        coarse = _equilibrium((12, 12, 14))
        coarse = coarse + 1.0e-6 * torch.randn_like(coarse)
        hierarchy = NestedStaticBlockAMR3D(coarse, (outer, inner))

        def advance(state, tau, level, substep):
            del level, substep
            post = collide_mrt3d(state, tau=tau)
            return AMRAdvanceResult(stream3d(post), post)

        maximum = 0.0
        for _ in range(3):
            for ledger in hierarchy.step(advance):
                maximum = max(maximum, float(ledger.residual.abs().max()))
        self.assertLess(maximum, 1.0e-12)


class TestMainOutput(unittest.TestCase):
    """The CLI emits a JSON record with both levels and the counterexample."""

    def test_cli_json_roundtrip(self):
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "x03.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "x03_nested_momentum_gate.py"),
                    "--steps",
                    "10",
                    "--output",
                    str(out),
                ],
                capture_output=True,
                text=True,
                timeout=600,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            record = json.loads(out.read_text(encoding="utf-8"))
            self.assertIn("three_level", record)
            self.assertIn("four_level", record)
            self.assertIn("synthetic_counterexample", record)


if __name__ == "__main__":
    unittest.main()
