#!/usr/bin/env python3
"""Unit and independent cross-check tests for the X11 conversion tool."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal, localcontext
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
REPO = TOOLS_DIR.parents[1]
sys.path.insert(0, str(TOOLS_DIR))

import x11_ittc_form_factor as x11  # noqa: E402


def _load_existing_ittc():
    path = REPO / "benchmarks/LBM-SUBOFF-BENCH/run.py"
    spec = importlib.util.spec_from_file_location("x11_existing_suboff_bench", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load the existing ITTC implementation")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ittc57_cf


def _richardson_derivative(function, point: float, relative_step: float = 1.0e-4) -> float:
    step = point * relative_step

    def central(h: float) -> float:
        return (function(point + h) - function(point - h)) / (2.0 * h)

    coarse = central(step)
    fine = central(step / 2.0)
    return (4.0 * fine - coarse) / 3.0


class IttcFormFactorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.existing_cf = staticmethod(_load_existing_ittc())

    def test_matches_existing_benchmark_implementation(self) -> None:
        for reynolds in (1.0e5, 1.0e6, 1.0e7, 1.1647e7, 1.0e8, 1.0e9):
            with self.subTest(reynolds=reynolds):
                self.assertEqual(x11.ittc1957_cf(reynolds), self.existing_cf(reynolds))

    def test_friction_line_is_monotone_decreasing(self) -> None:
        values = [x11.ittc1957_cf(re) for re in (1.0e5, 1.0e6, 1.0e7, 1.0e8)]
        self.assertTrue(all(left > right for left, right in zip(values, values[1:])))

    def test_frozen_main_anchor_values_and_error(self) -> None:
        report = x11.build_report(REPO)
        result = report["results"]
        self.assertEqual(report["anchor"]["Re_frozen"], 1.1647e7)
        self.assertEqual(result["C_F"], 0.0029220940438586395)
        self.assertEqual(result["C_T"], 0.0031412510971480373)
        comparison = report["comparisons"]["frozen_reference"]
        self.assertAlmostEqual(comparison["signed_error_pct"], -0.023835227624523583, places=15)
        self.assertLess(comparison["absolute_error_pct"], 0.03)
        self.assertTrue(comparison["within_3pct"])
        self.assertTrue(comparison["within_5pct"])

    def test_high_precision_decimal_reference(self) -> None:
        with localcontext() as context:
            context.prec = 60
            reynolds = Decimal("11647000")
            numerator = Decimal("0.075")
            factor = Decimal("1.075")
            denominator = reynolds.log10() - 2
            cf = numerator / denominator**2
            ct = factor * cf
            dcf_dre = -2 * numerator / (
                Decimal(10).ln() * reynolds * denominator**3
            )
            re_std = Decimal("116470")
            factor_std = Decimal("0.01075")
            ct_std = ((factor * dcf_dre * re_std) ** 2 + (cf * factor_std) ** 2).sqrt()
        result = x11.propagate_total_uncertainty(
            1.1647e7,
            1.075,
            re_std=116470.0,
            one_plus_k_std=0.01075,
        )
        self.assertLess(abs(result["C_F"] - float(cf)), 1.0e-18)
        self.assertLess(abs(result["C_T"] - float(ct)), 1.0e-18)
        self.assertLess(abs(result["dC_F_dRe"] - float(dcf_dre)), 1.0e-24)
        self.assertLess(abs(result["C_T_std"] - float(ct_std)), 1.0e-18)

    def test_implied_form_factor(self) -> None:
        report = x11.build_report(REPO)
        implied = report["results"]["implied_one_plus_k_frozen_reference"]
        self.assertAlmostEqual(implied, 1.075256289784217, places=15)
        self.assertAlmostEqual(x11.implied_one_plus_k(1.1647e7, 0.003142), implied, places=15)

    def test_analytic_derivative_matches_richardson_finite_difference(self) -> None:
        for reynolds in (1.0e5, 1.0e6, 1.1647e7, 1.0e8):
            with self.subTest(reynolds=reynolds):
                analytic = x11.ittc1957_cf_derivative(reynolds)
                numeric = _richardson_derivative(x11.ittc1957_cf, reynolds)
                relative_error = abs(analytic - numeric) / abs(analytic)
                self.assertLess(relative_error, 1.0e-10)

    def test_uncertainty_matches_independent_finite_difference_gradient(self) -> None:
        reynolds = 1.1647e7
        one_plus_k = 1.075
        re_std = 0.01 * reynolds
        factor_std = 0.01 * one_plus_k
        result = x11.propagate_total_uncertainty(
            reynolds,
            one_plus_k,
            re_std=re_std,
            one_plus_k_std=factor_std,
        )
        gradient_re = _richardson_derivative(x11.ittc1957_cf, reynolds) * one_plus_k
        gradient_factor = x11.ittc1957_cf(reynolds)
        numeric_std = math.hypot(gradient_re * re_std, gradient_factor * factor_std)
        relative_error = abs(result["C_T_std"] - numeric_std) / numeric_std
        self.assertLess(relative_error, 1.0e-10)
        self.assertAlmostEqual(result["C_T_std_relative_pct"], 1.0145906528629094, places=12)

    def test_uncertainty_is_zero_and_scales_linearly(self) -> None:
        zero = x11.propagate_total_uncertainty(1.1647e7)
        one = x11.propagate_total_uncertainty(1.1647e7, re_std=1.1647e5)
        two = x11.propagate_total_uncertainty(1.1647e7, re_std=2.3294e5)
        self.assertEqual(zero["C_T_std"], 0.0)
        self.assertEqual(zero["C_T_ci95_half_width"], 0.0)
        self.assertAlmostEqual(two["C_T_std"], 2.0 * one["C_T_std"], places=18)

    def test_total_coefficient_is_linear_in_form_factor(self) -> None:
        cf = x11.ittc1957_cf(1.1647e7)
        self.assertEqual(x11.total_coefficient(1.1647e7, 1.0), cf)
        self.assertEqual(x11.total_coefficient(1.1647e7, 2.0), 2.0 * cf)

    def test_invalid_inputs_are_rejected(self) -> None:
        for reynolds in (0.0, -1.0, 100.0, float("nan"), float("inf")):
            with self.subTest(reynolds=reynolds):
                with self.assertRaises(ValueError):
                    x11.ittc1957_cf(reynolds)
        for factor in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(factor=factor):
                with self.assertRaises(ValueError):
                    x11.total_coefficient(1.0e7, factor)
        for keyword in ("re_std", "one_plus_k_std"):
            with self.subTest(keyword=keyword):
                with self.assertRaises(ValueError):
                    x11.propagate_total_uncertainty(1.0e7, **{keyword: -1.0})
                with self.assertRaises(ValueError):
                    x11.propagate_total_uncertainty(1.0e7, **{keyword: float("nan")})

    def test_anchor_values_are_loaded_from_repository_evidence(self) -> None:
        anchor = x11.load_main_anchor(REPO)
        case = json.loads((REPO / "benchmarks/LBM-SUBOFF-BENCH/case.json").read_text())
        conventions = case["reference_recomputation_paths"]["conventions"]
        expected_re = (
            case["anchors"][0]["speed_kn"]
            * conventions["kn_to_ms"]
            * conventions["L_max_m"]
            / conventions["nu_m2_s"]
        )
        self.assertEqual(anchor["Re_exact_from_case"], expected_re)
        self.assertEqual(anchor["Re_frozen"], float(f"{expected_re:.5g}"))
        for source in anchor["sources"]:
            self.assertTrue((REPO / source).is_file())

    def test_cli_writes_machine_and_human_readable_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "result.json"
            markdown = Path(temporary) / "result.md"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "x11_ittc_form_factor.py"),
                    "--repo-root",
                    str(REPO),
                    "--output",
                    str(output),
                    "--markdown",
                    str(markdown),
                    "--re-std",
                    "116470",
                    "--one-plus-k-std",
                    "0.01075",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema"], "suboff-accuracy-x11-ittc-form-factor/v1")
            self.assertFalse(payload["physical_validation"])
            self.assertFalse(payload["cfd_validation"])
            self.assertIn("Strict <3%", markdown.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
