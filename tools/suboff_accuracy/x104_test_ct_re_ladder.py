#!/usr/bin/env python3
"""Unit and independent cross-check tests for the X104 C_T(Re) ladder tool."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
REPO = TOOLS_DIR.parents[1]
sys.path.insert(0, str(TOOLS_DIR))
sys.path.insert(0, str(REPO / "src"))

import x104_ct_re_ladder as x104  # noqa: E402


class LadderConstructionTest(unittest.TestCase):
    def setUp(self):
        self.points = x104.build_ladder()

    def test_ladder_has_six_bare_hull_points(self):
        self.assertEqual(len(self.points), 6)

    def test_ladder_sorted_by_speed(self):
        speeds = [p.speed_knots for p in self.points]
        self.assertEqual(speeds, sorted(speeds))

    def test_no_full_hull_points(self):
        # The ladder must contain only bare-hull (configuration 1) points; the
        # full-configuration (AFF-8) points are a different hull and must not
        # leak in (PROTOCOL §1 forbids mixing AFF-8 with AFF-1).
        from tensorlbm.suboff_reference_data import SUBOFF_TOW_TANK_RESISTANCE_TABLE14

        bare = {p.speed_knots for p in SUBOFF_TOW_TANK_RESISTANCE_TABLE14 if p.hull_type == "bare_hull"}
        ladder = {p.speed_knots for p in self.points}
        self.assertEqual(ladder, bare)

    def test_speed_mps_conversion(self):
        for p in self.points:
            self.assertAlmostEqual(p.speed_mps, p.speed_knots * x104.KNOT_TO_MPS, places=12)

    def test_re_matches_independent(self):
        for p in self.points:
            expected = p.speed_mps * x104.MODEL_LENGTH_M / x104.NU_WATER_DEFAULT
            self.assertAlmostEqual(p.re, expected, delta=1e-6 * expected)

    def test_ct_independent_recomputation(self):
        s_m2 = x104.analytic_wetted_area_m2()
        for p in self.points:
            expected = p.resistance_n / (
                0.5 * x104.RHO_WATER_DEFAULT * p.speed_mps * p.speed_mps * s_m2
            )
            self.assertAlmostEqual(p.c_t, expected, delta=1e-12)

    def test_wetted_area_reasonable(self):
        s_m2 = x104.analytic_wetted_area_m2()
        self.assertGreater(s_m2, 5.5)
        self.assertLess(s_m2, 6.5)


class AnchorAndFormFactorTest(unittest.TestCase):
    def setUp(self):
        self.points = x104.build_ladder()
        self.anchor = x104.main_anchor_check(self.points)
        self.stats = x104.form_factor_stats(self.points)

    def test_ct_main_anchor_within_5pct(self):
        self.assertLessEqual(abs(self.anchor["rel_err_pct"]), 5.0)
        self.assertTrue(self.anchor["within_5pct"])

    def test_ct_main_anchor_close_to_frozen(self):
        # The computed primary-anchor C_T should be very close to the frozen
        # reference 0.003142 (the small residual is the rho/S convention).
        self.assertLess(abs(self.anchor["c_t_computed"] - 0.003142) / 0.003142, 0.01)

    def test_re_main_anchor_matches_frozen(self):
        # With the anchor-consistent nu, the computed Re at 5.92 kn must equal
        # the frozen primary-anchor Re.
        self.assertAlmostEqual(self.anchor["re_computed"], x104.PRIMARY_ANCHOR_RE_REF, delta=1.0)

    def test_form_factor_main_anchor_near_ref(self):
        anchor_point = min(self.points, key=lambda p: abs(p.speed_knots - 5.92))
        rel = abs(anchor_point.form_factor - x104.FORM_FACTOR_REF) / x104.FORM_FACTOR_REF
        self.assertLess(rel, 0.02)

    def test_form_factor_stats_bounds(self):
        ffs = [p.form_factor for p in self.points]
        self.assertGreaterEqual(self.stats["median"], min(ffs))
        self.assertLessEqual(self.stats["median"], max(ffs))
        self.assertAlmostEqual(
            self.stats["spread_max_minus_min"], max(ffs) - min(ffs), places=12
        )
        self.assertGreaterEqual(self.stats["max_abs_dev_from_median_pct"], 0.0)

    def test_form_factor_not_constant(self):
        # The whole point of the diagnostic: the form factor is NOT constant
        # across the measured Re range.  Guard against a degenerate ladder that
        # would silently report a zero spread.
        self.assertGreater(self.stats["spread_max_minus_min"], 0.01)


class IttcAndSensitivityTest(unittest.TestCase):
    def test_ittc_cf_known_value(self):
        from tensorlbm.suboff_reference_data import compute_ittc1957_cf

        re = 1.1647e7
        expected = 0.075 / (math.log10(re) - 2.0) ** 2
        self.assertAlmostEqual(compute_ittc1957_cf(re), expected, places=14)

    def test_ittc_cf_monotone_decreasing(self):
        from tensorlbm.suboff_reference_data import compute_ittc1957_cf

        vals = [compute_ittc1957_cf(re) for re in (1e6, 1e7, 1e8)]
        self.assertGreater(vals[0], vals[1])
        self.assertGreater(vals[1], vals[2])

    def test_sensitivity_range_contains_base(self):
        points = x104.build_ladder()
        for row in x104.form_factor_sensitivity(points):
            self.assertLessEqual(row["form_factor_min"], row["form_factor_base"])
            self.assertGreaterEqual(row["form_factor_max"], row["form_factor_base"])
            self.assertGreater(row["form_factor_range_pct"], 0.0)

    def test_nu_anchor_derivation(self):
        expected = (
            x104.PRIMARY_ANCHOR_SPEED_KNOTS
            * x104.KNOT_TO_MPS
            * x104.MODEL_LENGTH_M
            / x104.PRIMARY_ANCHOR_RE_REF
        )
        self.assertAlmostEqual(x104.NU_ANCHOR, expected, places=20)
        self.assertAlmostEqual(x104.NU_WATER_DEFAULT, x104.NU_ANCHOR, places=20)


class ContractTest(unittest.TestCase):
    def test_invalid_constants_rejected(self):
        with self.assertRaises(ValueError):
            x104._point_ladder(5.92, 87.40, rho_water=-1.0, nu_water=1.0e-6,
                               length_m=4.356, s_m2=5.99)

    def test_empty_stats_rejected(self):
        with self.assertRaises(ValueError):
            x104.form_factor_stats([])

    def test_check_passes(self):
        report = x104.build_report()
        self.assertEqual(x104._check(report), 0)

    def test_check_fails_on_bad_anchor(self):
        report = x104.build_report()
        # Mutate the anchor so its C_T is far outside the 5% gate.
        report["main_anchor"] = dict(report["main_anchor"])
        report["main_anchor"]["rel_err_pct"] = 42.0
        report["main_anchor"]["within_5pct"] = False
        self.assertEqual(x104._check(report), 1)

    def test_check_fails_on_wrong_point_count(self):
        report = x104.build_report()
        report["points"] = report["points"][:3]
        self.assertEqual(x104._check(report), 1)

    def test_check_fails_on_nonfinite(self):
        report = x104.build_report()
        bad = [dict(p) for p in report["points"]]
        bad[0]["c_t"] = float("nan")
        report["points"] = bad
        self.assertEqual(x104._check(report), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
