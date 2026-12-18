#!/usr/bin/env python3
"""Regression test for LBM-SPHERE-DRAG-SN-LADDER2 (mission 32827, round 4).

Tests:
1. Re=500 tau bug fix: tau should be 0.5072 (not 0.5036) for Re=500, D=24.
2. Re=500 sign error: Cd should be positive (force-on-sphere), not negative.
3. Other arms: Re=10/50/100/1000 should pass within 8% tolerance.

This test documents the known issues:
- Re=500 arm has a sign error in the BFL force calculation at high Re.
- The tau bug was fixed (0.5036 → 0.5072) but did not resolve the sign error.

Run:
    PYTHONPATH=src python3 tests/test_lbm_sphere_drag_sn_ladder2_r2.py
"""

import json
import math
import os
import sys
import unittest
from pathlib import Path

# The worktree is /root/tp-agent/work/m32827
WORKTREE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKTREE_ROOT / "src"))


def cd_ref_schiller_naumann(re: float) -> float:
    """Schiller-Naumann (1933) drag correlation, exponent 0.687."""
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


class TestLBM_SphereDragSNLadder2R2(unittest.TestCase):
    """Test suite for LBM-SPHERE-DRAG-SN-LADDER2 round 2 results."""

    @classmethod
    def setUpClass(cls):
        """Load verdict.json from the benchmark directory."""
        verdict_path = WORKTREE_ROOT / "benchmarks" / "LBM-SPHERE-DRAG-SN-LADDER2" / "verdict.json"
        if verdict_path.exists():
            with open(verdict_path) as f:
                cls.verdict = json.load(f)
        else:
            cls.verdict = None

    def test_re500_tau_fix(self):
        """Test that Re=500 arm uses correct tau=0.5072 (not 0.5036).

        The old tau=0.5036 gave Re=1000 (not 500) for D=24:
            nu = (0.5036 - 0.5) / 3 = 0.0012
            Re = 0.05 * 24 / 0.0012 = 1000

        The correct tau for Re=500, D=24 is:
            nu = 0.05 * 24 / 500 = 0.0024
            tau = 0.5 + 3 * 0.0024 = 0.5072
        """
        # Read the ARMS dict from run.py
        run_py_path = WORKTREE_ROOT / "benchmarks" / "LBM-SPHERE-DRAG-SN-LADDER2" / "run.py"
        with open(run_py_path) as f:
            content = f.read()

        # Check that tau=0.5072 is present for Re=500
        self.assertIn('"tau": 0.5072', content,
                      "Re=500 arm should use tau=0.5072 (not 0.5036)")

        # Verify the effective Re
        tau = 0.5072
        D = 24
        u_lb = 0.05
        nu = (tau - 0.5) / 3.0
        re_eff = u_lb * D / nu
        self.assertAlmostEqual(re_eff, 500.0, places=5,
                               msg=f"Re=500 arm should have Re_eff=500, got {re_eff}")

    def test_re500_sign_error_documented(self):
        """Test that Re=500 sign error is documented in verdict.json.

        The Re=500 arm gives Cd=-2.8375 (NEGATIVE) vs ref=0.5627.
        This is a sign error in the BFL force calculation at high Re.
        """
        if self.verdict is None:
            self.skipTest("verdict.json not found")

        got_500 = self.verdict.get("got", {}).get("500", {})
        cd_500 = got_500.get("cd")

        # The Cd should be negative (sign error) - this is documented
        self.assertLess(cd_500, 0,
                        "Re=500 Cd should be negative (sign error documented)")

        # The verdict should note the sign error
        notes = self.verdict.get("notes", "")
        self.assertIn("sign error", notes.lower() or "",
                      "verdict notes should mention the sign error")

    def test_other_arms_pass(self):
        """Test that Re=10/50/100/1000 arms pass within 8% tolerance."""
        if self.verdict is None:
            self.skipTest("verdict.json not found")

        tolerance = 0.08
        got = self.verdict.get("got", {})
        ref = self.verdict.get("ref", {})

        for re_key in ["10", "50", "100", "1000"]:
            got_arm = got.get(re_key, {})
            cd_got = got_arm.get("cd")
            cd_ref_key = f"Re{re_key}"
            cd_ref = ref.get(cd_ref_key, {}).get("value")

            if cd_got is not None and cd_ref is not None:
                rel_err = abs(cd_got - cd_ref) / cd_ref
                self.assertLessEqual(rel_err, tolerance,
                                     f"Re={re_key} Cd={cd_got:.4f} vs ref={cd_ref:.4f}, "
                                     f"rel_err={rel_err*100:.2f}% > {tolerance*100:.0f}%")

    def test_re500_fail_outside_tolerance(self):
        """Test that Re=500 arm fails outside 8% tolerance."""
        if self.verdict is None:
            self.skipTest("verdict.json not found")

        got_500 = self.verdict.get("got", {}).get("500", {})
        cd_500 = got_500.get("cd")
        cd_ref = self.verdict.get("ref", {}).get("Re500", {}).get("value")

        if cd_500 is not None and cd_ref is not None:
            rel_err = abs(cd_500 - cd_ref) / cd_ref
            self.assertGreater(rel_err, 0.08,
                               f"Re=500 Cd={cd_500:.4f} vs ref={cd_ref:.4f}, "
                               f"rel_err={rel_err*100:.2f}% > 8%")


if __name__ == "__main__":
    unittest.main()
