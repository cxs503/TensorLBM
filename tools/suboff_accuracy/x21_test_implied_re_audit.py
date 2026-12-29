#!/usr/bin/env python3
"""Unit, extraction and corpus tests for the X21 implied-Reynolds audit.

The tests are written against the tool's public functions and against the
in-repository corpus.  They assert invariants (inversion round trips, analytic
sensitivity against a finite difference, pointer binding, exclusion of
component coefficients, determinism) rather than merely executing the code.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
REPO = TOOLS_DIR.parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import x21_implied_re_audit as x21  # noqa: E402


def _synthetic_record() -> dict:
    """A small record with a configuration block, a result node and a series."""

    return {
        "schema": "synthetic/v1",
        "configuration": {
            "reynolds": 1.0e7,
            "resolved_reynolds": 1.0e5,
            "lattice_speed": 0.06,
            "hull_length": 40.0,
            "collision_nu": 2.4e-5,
            "wall_nu": 2.4e-7,
            "tau": 0.500072,
            "smagorinsky_cs": 0.05,
            "steps": 4000,
            "run_id": "synthetic-1",
        },
        "result": {
            "Ct_cv": 0.08,
            "Ct_fric": 0.003,
            "ct_reference": 0.003142,
            "reference_error_pct": 2446.0,
            "y_plus_bounds": [30.0, 5000.0],
            "y_plus_mean": 5500.0,
            "y_plus_max": 15000.0,
            "y_plus_min": 5.0,
            "drag_stationarity": {
                "mean": 0.09,
                "block_means": [0.08, 0.09, 0.10],
            },
        },
        "ct_time_series": [
            {"step": 1, "ct_cv": 0.20, "ct_fric": 0.001},
            {"step": 2, "ct_cv": 0.10, "ct_fric": 0.002},
            {"step": 3, "ct_cv": 0.06, "ct_fric": 0.003},
        ],
    }


class TestFrictionLine(unittest.TestCase):
    def test_cf_matches_closed_form(self) -> None:
        self.assertAlmostEqual(x21.ittc1957_cf(1.0e5), 0.075 / 9.0, places=15)
        self.assertAlmostEqual(
            x21.ittc1957_cf(1.0e7), 0.075 / (7.0 - 2.0) ** 2, places=15
        )

    def test_cf_rejects_invalid_reynolds(self) -> None:
        for value in (0.0, -5.0, 100.0, 99.9, float("nan"), float("inf"), "abc", None):
            with self.assertRaises(ValueError):
                x21.ittc1957_cf(value)

    def test_inverse_round_trip(self) -> None:
        for reynolds in (2.0e2, 1.0e3, 1.0e5, 1.1647e7, 3.5e7):
            cf = x21.ittc1957_cf(reynolds)
            self.assertAlmostEqual(
                x21.ittc1957_re_from_cf(cf) / reynolds, 1.0, places=10
            )

    def test_inverse_rejects_non_positive(self) -> None:
        for value in (0.0, -1.0, float("nan"), "x"):
            with self.assertRaises(ValueError):
                x21.ittc1957_re_from_cf(value)

    def test_inverse_uses_upper_branch(self) -> None:
        # C_F = 0.075 corresponds to log10(Re) - 2 = 1 on the upper branch.
        self.assertAlmostEqual(x21.ittc1957_re_from_cf(0.075), 1.0e3, places=6)
        # The lower branch would give Re < 100 and is never returned.
        self.assertGreater(x21.ittc1957_re_from_cf(10.0), 100.0)

    def test_total_line_applies_form_factor(self) -> None:
        self.assertAlmostEqual(
            x21.total_line(1.0e5, 1.075), 1.075 * 0.075 / 9.0, places=15
        )
        with self.assertRaises(ValueError):
            x21.total_line(1.0e5, 0.0)

    def test_implied_re_round_trip(self) -> None:
        for reynolds in (1.0e3, 1.0e5, 1.1647e7):
            ct = x21.total_line(reynolds)
            self.assertAlmostEqual(
                x21.implied_re_from_ct(ct) / reynolds, 1.0, places=10
            )

    def test_ratio_to_line_is_unity_on_the_line(self) -> None:
        ct = x21.total_line(1.1647e7)
        self.assertAlmostEqual(x21.ratio_to_line(ct, 1.1647e7), 1.0, places=12)

    def test_amplification_matches_finite_difference(self) -> None:
        for ct in (0.003142, 0.01, 0.08):
            analytic = x21.implied_re_amplification(ct)
            step = 1.0e-6
            upper = math.log(x21.implied_re_from_ct(ct * (1.0 + step)))
            lower = math.log(x21.implied_re_from_ct(ct * (1.0 - step)))
            numeric = abs((upper - lower) / (2.0 * step))
            self.assertAlmostEqual(analytic / numeric, 1.0, places=6)

    def test_amplification_grows_with_lower_coefficient(self) -> None:
        self.assertGreater(
            x21.implied_re_amplification(0.003), x21.implied_re_amplification(0.08)
        )


class TestInverseLimits(unittest.TestCase):
    def test_inverse_rejects_out_of_double_range(self) -> None:
        for value in (1.0e-300, 1.0e-200):
            with self.assertRaises(ValueError):
                x21.ittc1957_re_from_cf(value)

    def test_inverse_accepts_large_coefficient(self) -> None:
        self.assertGreater(x21.ittc1957_re_from_cf(10.0), 100.0)


class TestFloatingPointBookkeeping(unittest.TestCase):
    def test_spacing_of_binary32_and_binary64(self) -> None:
        self.assertEqual(x21.floating_spacing(0.5, 23), 2.0**-24)
        self.assertEqual(x21.floating_spacing(0.5, 52), 2.0**-53)
        self.assertEqual(x21.floating_spacing(1.5, 23), 2.0**-23)

    def test_quantization_levels_and_error(self) -> None:
        gap = 8.0 * 2.0**-24
        self.assertAlmostEqual(x21.quantization_levels(gap, 23), 8.0, places=12)
        self.assertAlmostEqual(
            x21.relative_quantization_error(gap, 23), 0.5 / 8.0, places=12
        )

    def test_quantization_rejects_non_positive_gap(self) -> None:
        for value in (0.0, -1.0, float("inf")):
            with self.assertRaises(ValueError):
                x21.quantization_levels(value, 23)


class TestKeySelection(unittest.TestCase):
    def test_total_keys_accepted(self) -> None:
        for key in ("ct", "CT", "Ct_cv", "ct_wall_total", "Ct_sim_primary", "Cd_total"):
            self.assertTrue(x21.is_total_ct_key(key), key)

    def test_component_and_reference_keys_rejected(self) -> None:
        for key in (
            "ct_fric",
            "ct_pres",
            "ct_reference",
            "ct_cv_change",
            "ct_cv_import",
            "reference_error_pct",
            "mean_resistance_n",
            "not_a_coefficient",
        ):
            self.assertFalse(x21.is_total_ct_key(key), key)


class TestExtraction(unittest.TestCase):
    def test_rows_bind_pointers_and_inherit_context(self) -> None:
        rows = x21.extract_rows(_synthetic_record(), "synthetic.json")
        by_pointer = {row["ct_pointer"]: row for row in rows}
        self.assertIn("/result/Ct_cv", by_pointer)
        row = by_pointer["/result/Ct_cv"]
        self.assertEqual(row["source_file"], "synthetic.json")
        self.assertEqual(row["re_declared"], 1.0e7)
        self.assertEqual(row["re_collision"], 1.0e5)
        self.assertEqual(
            row["field_pointers"]["re_declared"], "/configuration/reynolds"
        )
        self.assertEqual(row["run_id"], "synthetic-1")
        self.assertEqual(row["record_class"], "simulation_record")

    def test_component_and_reference_values_excluded(self) -> None:
        rows = x21.extract_rows(_synthetic_record(), "synthetic.json")
        pointers = {row["ct_pointer"] for row in rows}
        self.assertNotIn("/result/Ct_fric", pointers)
        self.assertNotIn("/result/ct_reference", pointers)
        self.assertNotIn("/result/reference_error_pct", pointers)

    def test_block_stationarity_mean_is_a_row(self) -> None:
        rows = x21.extract_rows(_synthetic_record(), "synthetic.json")
        pointers = {row["ct_pointer"] for row in rows}
        self.assertIn("/result/drag_stationarity/mean", pointers)

    def test_series_is_aggregated_once(self) -> None:
        rows = x21.extract_rows(_synthetic_record(), "synthetic.json")
        series_rows = [row for row in rows if row["ct_provenance"] == "series_mean"]
        self.assertEqual(len(series_rows), 1)
        row = series_rows[0]
        self.assertEqual(row["series"]["count"], 3)
        self.assertAlmostEqual(row["series"]["mean"], (0.20 + 0.10 + 0.06) / 3.0)
        self.assertEqual(row["series"]["first_step"], 1.0)
        self.assertEqual(row["series"]["last_step"], 3.0)
        self.assertAlmostEqual(row["ct"], row["series"]["mean"])

    def test_list_of_runs_is_not_aggregated(self) -> None:
        doc = {
            "runs": [
                {"run_id": "a", "reynolds": 1.0e5, "ct": 0.010, "steps": 2000},
                {"run_id": "b", "reynolds": 2.0e5, "ct": 0.009, "steps": 2000},
            ]
        }
        rows = x21.extract_rows(doc, "runs.json")
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["re_declared"] for row in rows}, {1.0e5, 2.0e5})

    def test_reference_paths_are_classified(self) -> None:
        doc = {
            "reference_recomputation": {
                "points": {"5.92": {"Re": 1.1647e7, "CT": 0.003142}}
            },
            "solver": {"resolved_reynolds": 1.0e5, "tau": 0.500072},
        }
        rows = x21.extract_rows(doc, "ref.json")
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["record_class"], "reference_point")
        self.assertEqual(row["re_declared"], 1.1647e7)
        self.assertNotIn("re_collision", row)
        self.assertNotIn("tau", row)
        self.assertTrue(row["context_stripped"])
        derived = x21.derive_row(row, {"re_frozen": 1.1647e7, "ct_reference": 0.003142})
        self.assertNotIn("re_collision_over_declared", derived["derived"])
        self.assertIn(
            "reference_point_without_simulation_context", derived["notes"]
        )

    def test_ancestor_field_origin_is_recorded(self) -> None:
        doc = {"reynolds": 5.0e5, "nested": {"deep": {"ct": 0.02}}}
        rows = x21.extract_rows(doc, "ancestor.json")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["re_declared"], 5.0e5)
        self.assertEqual(rows[0]["field_pointers"]["re_declared"], "/reynolds")
        self.assertEqual(rows[0]["context_origin"]["re_declared"], "ancestor")

    def test_document_fallback_supplies_missing_context(self) -> None:
        doc = {
            "unrelated_branch": {"reynolds": 5.0e5},
            "nested": {"deep": {"ct": 0.02}},
        }
        rows = x21.extract_rows(doc, "fallback.json")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["re_declared"], 5.0e5)
        self.assertEqual(
            rows[0]["field_pointers"]["re_declared"], "/unrelated_branch/reynolds"
        )
        self.assertEqual(rows[0]["context_origin"]["re_declared"], "document_fallback")

    def test_context_block_origin_is_recorded(self) -> None:
        rows = x21.extract_rows(_synthetic_record(), "synthetic.json")
        row = next(r for r in rows if r["ct_pointer"] == "/result/Ct_cv")
        self.assertEqual(row["context_origin"]["re_declared"], "context_block")
        self.assertEqual(row["context_origin"]["re_collision"], "context_block")

    def test_deviation_and_criterion_paths_are_skipped(self) -> None:
        doc = {
            "criteria": {"M1": {"CT": 0.003142}},
            "anchor": {"rel_dev": {"CT": 4.0e-13}},
            "result": {"ct": 0.05},
        }
        stats: dict[str, int] = {}
        rows = x21.extract_rows(doc, "blocked.json", stats)
        self.assertEqual([row["ct_pointer"] for row in rows], ["/result/ct"])
        self.assertEqual(stats.get("path_blocked"), 2)

    def test_non_numeric_and_missing_values_do_not_crash(self) -> None:
        doc = {"result": {"ct": "not-a-number", "reynolds": None, "tau": [1, 2]}}
        rows = x21.extract_rows(doc, "weird.json")
        self.assertEqual(rows, [])

    def test_path_blocked_tokens_are_case_insensitive(self) -> None:
        self.assertTrue(x21._path_is_blocked("/Anchor/REL_DEV/CT"))
        self.assertTrue(x21._path_is_blocked("/criteria/4/CT"))
        self.assertFalse(x21._path_is_blocked("/result/Ct_cv"))

    def test_non_numeric_and_missing_values_do_not_crash(self) -> None:
        doc = {"result": {"ct": "not-a-number", "reynolds": None, "tau": [1, 2]}}
        rows = x21.extract_rows(doc, "weird.json")
        self.assertEqual(rows, [])

    def test_path_blocked_tokens_are_case_insensitive(self) -> None:
        self.assertTrue(x21._path_is_blocked("/Anchor/REL_DEV/CT"))
        self.assertTrue(x21._path_is_blocked("/criteria/4/CT"))
        self.assertFalse(x21._path_is_blocked("/result/Ct_cv"))


class TestDerivation(unittest.TestCase):
    def setUp(self) -> None:
        self.anchor = {"re_frozen": 1.1647e7, "ct_reference": 0.003142}

    def _row(self, **overrides: object) -> dict:
        row = {
            "ct": 0.08,
            "re_declared": 1.1647e7,
            "re_collision": 1.0e5,
            "collision_nu": 2.4e-5,
            "tau": 0.500072,
            "y_plus_bounds": [30.0, 5000.0],
            "y_plus_mean": 5500.0,
            "y_plus_max": 15000.0,
            "y_plus_min": 5.0,
            "ct_provenance": "scalar",
            "steps": 4000,
        }
        row.update(overrides)
        return row

    def test_above_line_verdict_and_ladder(self) -> None:
        row = x21.derive_row(self._row(), self.anchor)
        self.assertEqual(row["verdict"], "above_line_at_declared_re")
        self.assertAlmostEqual(
            row["derived"]["re_collision_over_declared"], 1.0e5 / 1.1647e7
        )
        self.assertGreater(row["derived"]["ct_over_line_declared"], 2.0)
        self.assertTrue(row["derived"]["re_implied_extrapolated"])

    def test_consistent_with_declared_re(self) -> None:
        ct = x21.total_line(1.1647e7)
        row = x21.derive_row(self._row(ct=ct), self.anchor)
        self.assertEqual(row["verdict"], "consistent_with_declared_re")
        self.assertIn(
            "wall_model_mediated_consistency_collision_re_far_below_declared",
            row["notes"],
        )

    def test_consistent_with_collision_re(self) -> None:
        ct = x21.total_line(1.0e5)
        row = x21.derive_row(self._row(ct=ct), self.anchor)
        self.assertEqual(row["verdict"], "consistent_with_collision_re")

    def test_negative_coefficient_has_no_implied_reynolds(self) -> None:
        row = x21.derive_row(self._row(ct=-0.19), self.anchor)
        self.assertEqual(row["verdict"], "no_positive_ct")
        self.assertNotIn("re_implied", row["derived"])

    def test_tau_consistency_against_collision_viscosity(self) -> None:
        row = x21.derive_row(self._row(), self.anchor)
        self.assertAlmostEqual(row["derived"]["tau_from_collision_nu"], 0.500072)
        self.assertLess(row["derived"]["tau_consistency_rel_err"], 1.0e-12)

    def test_y_plus_bound_violations_reported(self) -> None:
        row = x21.derive_row(self._row(), self.anchor)
        violations = row["derived"]["y_plus_bound_violations"]
        self.assertIn("y_plus_max_above_declared_upper_bound", violations)
        self.assertIn("y_plus_min_below_declared_lower_bound", violations)
        self.assertIn("y_plus_mean_outside_declared_bounds", violations)

    def test_violations_without_rejection_are_flagged(self) -> None:
        row = x21.derive_row(self._row(maximum_rejected_fraction=0.0), self.anchor)
        self.assertTrue(row["derived"]["y_plus_violations_without_rejection"])
        kept = x21.derive_row(self._row(maximum_rejected_fraction=0.25), self.anchor)
        self.assertNotIn("y_plus_violations_without_rejection", kept["derived"])

    def test_bounds_are_extracted_from_a_configuration_block(self) -> None:
        rows = x21.extract_rows(_synthetic_record(), "synthetic.json")
        row = next(r for r in rows if r["ct_pointer"] == "/result/Ct_cv")
        self.assertEqual(row["y_plus_bounds"], [30.0, 5000.0])
        self.assertEqual(row["context_origin"]["y_plus_bounds"], "node")

    def test_no_violations_when_inside_bounds(self) -> None:
        row = x21.derive_row(
            self._row(y_plus_mean=300.0, y_plus_max=4000.0, y_plus_min=40.0),
            self.anchor,
        )
        self.assertNotIn("y_plus_bound_violations", row["derived"])

    def test_smoke_records_are_flagged(self) -> None:
        row = x21.derive_row(self._row(steps=20), self.anchor)
        self.assertIn("declared_steps_below_credibility_floor", row["notes"])

    def test_extreme_coefficients_do_not_crash(self) -> None:
        for ct in (1.0e-300, 1.0e300):
            row = x21.derive_row(self._row(ct=ct), self.anchor)
            self.assertIn("verdict", row)
        tiny = x21.derive_row(self._row(ct=1.0e-300), self.anchor)
        self.assertIn("implied_reynolds_not_computable", tiny["notes"])
        self.assertNotIn("re_implied", tiny["derived"])

    def test_document_fallback_reynolds_is_flagged(self) -> None:
        row = self._row()
        row["context_origin"] = {"re_declared": "document_fallback"}
        derived = x21.derive_row(row, self.anchor)
        self.assertIn("declared_reynolds_from_document_fallback", derived["notes"])

    def test_lattice_reynolds_recomputed_from_viscosity(self) -> None:
        row = x21.derive_row(
            self._row(lattice_speed=0.06, hull_length=40.0), self.anchor
        )
        self.assertAlmostEqual(row["derived"]["re_from_lattice"], 1.0e5, places=6)
        self.assertAlmostEqual(
            row["derived"]["re_from_lattice_over_collision"], 1.0, places=9
        )


class TestReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = x21.build_report(
            REPO, ("benchmarks/LBM-SUBOFF-BENCH/solver_runs/*.json",)
        )

    def test_anchor_self_check_within_one_percent(self) -> None:
        check = self.report["anchor_self_check"]
        self.assertTrue(check["within_one_percent"])
        self.assertLessEqual(check["relative_error"], 0.01)
        self.assertGreater(check["amplification"], 1.0)

    def test_corpus_yields_rows_with_pointers(self) -> None:
        rows = self.report["rows"]
        self.assertGreaterEqual(len(rows), 10)
        for row in rows:
            self.assertTrue(row["ct_pointer"].startswith("/"))
            self.assertIsInstance(row["field_pointers"], dict)
            self.assertIn(
                row["verdict"],
                {
                    "consistent_with_declared_re",
                    "consistent_with_collision_re",
                    "above_line_at_declared_re",
                    "below_line_at_declared_re",
                    "consistent_with_anchor_re",
                    "above_line_at_anchor_re",
                    "below_line_at_anchor_re",
                    "no_positive_ct",
                    "undetermined",
                },
            )

    def test_no_absolute_paths_in_evidence(self) -> None:
        for row in self.report["rows"]:
            self.assertFalse(row["source_file"].startswith("/"))
            for pointer in row["field_pointers"].values():
                self.assertTrue(pointer.startswith("/"))

    def test_predictions_are_evaluated(self) -> None:
        predictions = self.report["predictions"]
        self.assertTrue(predictions["sign_prediction"]["confirmed"])
        self.assertTrue(predictions["ladder_prediction"]["confirmed"])
        self.assertIn("evaluable", predictions["low_re_control"])

    def test_report_is_deterministic(self) -> None:
        again = x21.build_report(
            REPO, ("benchmarks/LBM-SUBOFF-BENCH/solver_runs/*.json",)
        )
        self.assertEqual(
            json.dumps(self.report["rows"], sort_keys=True),
            json.dumps(again["rows"], sort_keys=True),
        )

    def test_markdown_renders_without_placeholder(self) -> None:
        text = x21.render_markdown(self.report)
        self.assertIn("## 6. Simulation rows", text)
        self.assertNotIn("TODO", text)


class TestCrossCheckWithExistingTool(unittest.TestCase):
    def test_friction_line_matches_existing_implementation(self) -> None:
        path = TOOLS_DIR / "x11_ittc_form_factor.py"
        if not path.exists():  # pragma: no cover - defensive
            self.skipTest("x11 tool not present")
        spec = importlib.util.spec_from_file_location("x11_cross_check", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for reynolds in (1.0e3, 1.0e5, 1.1647e7, 3.5e7):
            mine = x21.ittc1957_cf(reynolds)
            theirs = module.ittc1957_cf(reynolds)
            self.assertAlmostEqual(mine / theirs, 1.0, places=14)
        self.assertAlmostEqual(
            x21.total_line(1.1647e7) / module.total_coefficient(1.1647e7),
            1.0,
            places=14,
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
