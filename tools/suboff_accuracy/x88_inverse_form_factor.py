#!/usr/bin/env python3
"""Inverse ITTC-1957 form-factor uncertainty audit for the SUBOFF anchor.

The forward relation is C_T=(1+k)C_F(Re).  This tool inverts it at the
frozen AFF-1 anchor, propagates declared input uncertainty with the analytic
first-order covariance formula, and checks that approximation against a
fixed-seed Gaussian-copula lognormal Monte Carlo experiment.  It performs no
flow solve and makes no physical-accuracy or stationarity claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from datetime import datetime, timezone
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any, Callable

try:  # Package import and direct-script execution are both supported.
    from . import x56_ittc_adversarial as x56
except ImportError:  # pragma: no cover - exercised by the CLI smoke test
    import x56_ittc_adversarial as x56

ITTC1957_NUMERATOR = 0.075
NORMAL_95 = 1.959963984540054
DECIMAL_PRECISION = 60
DEFAULT_SAMPLES = 200_000
DEFAULT_SEED = 20261229
CV_GRID = (0.01, 0.05, 0.10)
CORRELATION_GRID = (-0.5, 0.0, 0.5)
GRADIENT_TOLERANCE = 1.0e-10
STD_RELATIVE_TOLERANCE = 0.02
COVERAGE_LOW = 94.5
COVERAGE_HIGH = 95.5
ROUNDTRIP_TOLERANCE = 1.0e-12


def _finite_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _finite_nonnegative(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result


def _correlation(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("correlation must be a real number")
    result = float(value)
    if not math.isfinite(result) or result < -1.0 or result > 1.0:
        raise ValueError("correlation must be in [-1, 1]")
    return result


def _sample_count(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("samples must be an integer")
    if value < 10_000:
        raise ValueError("samples must be at least 10000")
    return value


def ittc1957_cf(reynolds: float) -> float:
    """Return the ITTC-1957 friction coefficient."""

    re = _finite_positive("reynolds", reynolds)
    denominator = math.log10(re) - 2.0
    if denominator == 0.0:
        raise ValueError("reynolds is at the ITTC-1957 singularity")
    return ITTC1957_NUMERATOR / denominator**2


def ittc1957_cf_derivative(reynolds: float) -> float:
    """Return dC_F/dRe analytically."""

    re = _finite_positive("reynolds", reynolds)
    denominator = math.log10(re) - 2.0
    if denominator == 0.0:
        raise ValueError("reynolds is at the ITTC-1957 singularity")
    return -2.0 * ITTC1957_NUMERATOR / (math.log(10.0) * re * denominator**3)


def inverse_form_factor(reynolds: float, ct_reference: float) -> float:
    """Return (1+k)=C_T/C_F(Re)."""

    ct = _finite_positive("ct_reference", ct_reference)
    return ct / ittc1957_cf(reynolds)


def inverse_gradient(reynolds: float, ct_reference: float) -> tuple[float, float]:
    """Return (df/dRe, df/dC_T) for f=C_T/C_F(Re)."""

    re = _finite_positive("reynolds", reynolds)
    ct = _finite_positive("ct_reference", ct_reference)
    cf = ittc1957_cf(re)
    dcf = ittc1957_cf_derivative(re)
    factor = ct / cf
    return -factor * dcf / cf, 1.0 / cf


def decimal_reference(
    reynolds: float, ct_reference: float, *, precision: int = DECIMAL_PRECISION
) -> dict[str, Decimal]:
    """Independently evaluate the inverse value and gradient with Decimal."""

    re = _finite_positive("reynolds", reynolds)
    ct = _finite_positive("ct_reference", ct_reference)
    if precision < 50:
        raise ValueError("precision must be at least 50 decimal digits")
    with localcontext() as context:
        context.prec = precision
        re_dec = Decimal.from_float(re)
        ct_dec = Decimal.from_float(ct)
        numerator = Decimal("0.075")
        denominator = re_dec.log10() - Decimal(2)
        cf = numerator / (denominator * denominator)
        dcf = -Decimal(2) * numerator / (
            Decimal(10).ln() * re_dec * denominator**3
        )
        factor = ct_dec / cf
        return {
            "C_F": +cf,
            "dC_F_dRe": +dcf,
            "form_factor": +factor,
            "dform_dRe": +(-factor * dcf / cf),
            "dform_dCT": +(Decimal(1) / cf),
        }


def richardson_derivative(
    function: Callable[[float], float], x: float, relative_step: float = 1.0e-4
) -> float:
    """Return a fourth-order Richardson-extrapolated central derivative."""

    x_value = _finite_positive("x", x)
    step = _finite_positive("relative_step", relative_step) * x_value
    coarse = (function(x_value + step) - function(x_value - step)) / (2.0 * step)
    fine = (function(x_value + step / 2.0) - function(x_value - step / 2.0)) / step
    return (4.0 * fine - coarse) / 3.0


def _relative_error(value: float, reference: Decimal) -> float:
    return float(abs(Decimal.from_float(value) - reference) / abs(reference))


def delta_method(
    reynolds: float,
    ct_reference: float,
    *,
    cv: float,
    correlation: float,
) -> dict[str, float]:
    """Propagate equal lognormal input coefficients of variation."""

    re = _finite_positive("reynolds", reynolds)
    ct = _finite_positive("ct_reference", ct_reference)
    cv_value = _finite_nonnegative("cv", cv)
    if cv_value >= 1.0:
        raise ValueError("cv must be less than 1")
    rho = _correlation(correlation)
    factor = inverse_form_factor(re, ct)
    df_dre, df_dct = inverse_gradient(re, ct)
    sigma_re = cv_value * re
    sigma_ct = cv_value * ct
    term_re = df_dre * sigma_re
    term_ct = df_dct * sigma_ct
    variance = term_re**2 + term_ct**2 + 2.0 * rho * term_re * term_ct
    scale = term_re**2 + term_ct**2
    if variance < -1.0e-14 * max(scale, 1.0):
        raise ValueError("correlated variance is negative beyond roundoff")
    std = math.sqrt(max(0.0, variance))
    half_width = NORMAL_95 * std
    return {
        "form_factor": factor,
        "dform_dRe": df_dre,
        "dform_dCT": df_dct,
        "sigma_Re": sigma_re,
        "sigma_CT": sigma_ct,
        "correlation": rho,
        "variance": variance,
        "std": std,
        "std_relative_pct": 100.0 * std / factor,
        "ci95_low": factor - half_width,
        "ci95_high": factor + half_width,
    }


def _lognormal_parameters(mean: float, cv: float) -> tuple[float, float]:
    """Return (mu, sigma) for a lognormal with the requested arithmetic CV."""

    variance_log = math.log1p(cv * cv)
    return math.log(mean) - 0.5 * variance_log, math.sqrt(variance_log)


def _standard_normals(count: int, seed: int) -> tuple[list[float], list[float]]:
    rng = random.Random(seed)
    first = [rng.gauss(0.0, 1.0) for _ in range(count)]
    second = [rng.gauss(0.0, 1.0) for _ in range(count)]
    return first, second


def monte_carlo_case(
    reynolds: float,
    ct_reference: float,
    *,
    cv: float,
    correlation: float,
    normals: tuple[list[float], list[float]],
) -> dict[str, float | list[float]]:
    """Evaluate the exact inverse function on correlated lognormal inputs."""

    re = _finite_positive("reynolds", reynolds)
    ct = _finite_positive("ct_reference", ct_reference)
    cv_value = _finite_nonnegative("cv", cv)
    if cv_value >= 1.0:
        raise ValueError("cv must be less than 1")
    rho = _correlation(correlation)
    first, second = normals
    if len(first) != len(second) or not first:
        raise ValueError("normal samples must be non-empty and equal length")

    mu_re, sigma_re = _lognormal_parameters(re, cv_value)
    mu_ct, sigma_ct = _lognormal_parameters(ct, cv_value)
    complement = math.sqrt(max(0.0, 1.0 - rho * rho))
    factors: list[float] = []
    max_roundtrip_relative_error = 0.0
    for z_re, z_independent in zip(first, second):
        z_ct = rho * z_re + complement * z_independent
        re_sample = math.exp(mu_re + sigma_re * z_re)
        ct_sample = math.exp(mu_ct + sigma_ct * z_ct)
        cf_sample = ittc1957_cf(re_sample)
        factor_sample = ct_sample / cf_sample
        factors.append(factor_sample)
        ct_back = factor_sample * cf_sample
        max_roundtrip_relative_error = max(
            max_roundtrip_relative_error, abs(ct_back - ct_sample) / ct_sample
        )

    ordered = sorted(factors)
    count = len(ordered)
    lower_index = int(math.floor(0.025 * (count - 1)))
    upper_index = int(math.ceil(0.975 * (count - 1)))
    return {
        "mean": statistics.fmean(factors),
        "std": statistics.stdev(factors),
        "q025": ordered[lower_index],
        "q975": ordered[upper_index],
        "min": ordered[0],
        "max": ordered[-1],
        "max_roundtrip_relative_error": max_roundtrip_relative_error,
        "samples": factors,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _repo_relative(path: Path, repo_root: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(repo_root).as_posix()
    except ValueError:
        return resolved.name


def load_anchor(repo_root: Path) -> dict[str, Any]:
    """Load the frozen AFF-1 coefficient anchor from repository evidence."""

    case_rel = "benchmarks/LBM-SUBOFF-BENCH/case.json"
    analysis_rel = "docs/suboff_accuracy/SP0_analysis.json"
    case_path = repo_root / case_rel
    analysis_path = repo_root / analysis_rel
    case = json.loads(case_path.read_text(encoding="utf-8"))
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    conventions = case["reference_recomputation_paths"]["conventions"]
    anchor = case["anchors"][0]
    if anchor["id"] != "A1":
        raise ValueError("the first benchmark anchor must be A1")
    speed_ms = float(anchor["speed_kn"]) * float(conventions["kn_to_ms"])
    re_exact = speed_ms * float(conventions["L_max_m"]) / float(conventions["nu_m2_s"])
    re_frozen = float(f"{re_exact:.5g}")
    ct_reference = float(analysis["normalization"]["frozen_gate_reference"])
    return {
        "Re_exact_from_case": re_exact,
        "Re_frozen": re_frozen,
        "C_T_ref": ct_reference,
        "sources": [
            {"path": case_rel, "sha256": _sha256(case_path)},
            {"path": analysis_rel, "sha256": _sha256(analysis_path)},
        ],
    }


def _gradient_audit(reynolds: float, ct_reference: float) -> dict[str, Any]:
    reference = decimal_reference(reynolds, ct_reference)
    value = inverse_form_factor(reynolds, ct_reference)
    df_dre, df_dct = inverse_gradient(reynolds, ct_reference)
    numeric_dre = richardson_derivative(
        lambda re: inverse_form_factor(re, ct_reference), reynolds
    )
    numeric_dct = richardson_derivative(
        lambda ct: inverse_form_factor(reynolds, ct), ct_reference
    )
    errors = {
        "form_factor_decimal": _relative_error(value, reference["form_factor"]),
        "dform_dRe_decimal": _relative_error(df_dre, reference["dform_dRe"]),
        "dform_dCT_decimal": _relative_error(df_dct, reference["dform_dCT"]),
        "dform_dRe_richardson": abs(df_dre - numeric_dre) / abs(df_dre),
        "dform_dCT_richardson": abs(df_dct - numeric_dct) / abs(df_dct),
    }
    return {
        "C_F": ittc1957_cf(reynolds),
        "form_factor": value,
        "dform_dRe": df_dre,
        "dform_dCT": df_dct,
        "dform_dRe_richardson": numeric_dre,
        "dform_dCT_richardson": numeric_dct,
        "decimal": {key: str(item) for key, item in reference.items()},
        "relative_errors": errors,
        "max_relative_error": max(errors.values()),
        "pass": max(errors.values()) <= GRADIENT_TOLERANCE,
    }


def build_report(
    repo_root: Path,
    *,
    samples: int = DEFAULT_SAMPLES,
    seed: int = DEFAULT_SEED,
    generated_utc: str | None = None,
) -> dict[str, Any]:
    """Build the deterministic machine-readable audit report."""

    repo_root = repo_root.resolve()
    sample_count = _sample_count(samples)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    anchor = load_anchor(repo_root)
    re = anchor["Re_frozen"]
    ct = anchor["C_T_ref"]
    gradient = _gradient_audit(re, ct)
    factor = inverse_form_factor(re, ct)
    x56_factor = x56.implied_one_plus_k(re, ct)
    x56_roundtrip = x56.total_coefficient(re, x56_factor)
    baseline = {
        "x56_implied_form_factor": x56_factor,
        "x56_roundtrip_CT": x56_roundtrip,
        "form_factor_relative_difference": abs(factor - x56_factor) / abs(factor),
        "roundtrip_relative_error": abs(x56_roundtrip - ct) / ct,
        "pass": abs(factor - x56_factor) / abs(factor) <= ROUNDTRIP_TOLERANCE
        and abs(x56_roundtrip - ct) / ct <= ROUNDTRIP_TOLERANCE,
    }

    normals = _standard_normals(sample_count, seed)
    rows: list[dict[str, Any]] = []
    for cv in CV_GRID:
        for rho in CORRELATION_GRID:
            delta = delta_method(re, ct, cv=cv, correlation=rho)
            mc = monte_carlo_case(
                re,
                ct,
                cv=cv,
                correlation=rho,
                normals=normals,
            )
            mc_std = float(mc["std"])
            std_relative_difference = abs(mc_std - delta["std"]) / delta["std"]
            covered = sum(
                delta["ci95_low"] <= value <= delta["ci95_high"]
                for value in mc["samples"]
            )
            coverage_pct = 100.0 * covered / sample_count
            row = {
                "cv": cv,
                "correlation": rho,
                "delta": delta,
                "monte_carlo": {
                    "mean": mc["mean"],
                    "std": mc_std,
                    "std_relative_difference": std_relative_difference,
                    "q025": mc["q025"],
                    "q975": mc["q975"],
                    "min": mc["min"],
                    "max": mc["max"],
                    "covered": covered,
                    "coverage_pct": coverage_pct,
                    "max_roundtrip_relative_error": mc["max_roundtrip_relative_error"],
                },
                "pass": std_relative_difference <= STD_RELATIVE_TOLERANCE
                and COVERAGE_LOW <= coverage_pct <= COVERAGE_HIGH
                and float(mc["max_roundtrip_relative_error"]) <= ROUNDTRIP_TOLERANCE,
            }
            rows.append(row)

    correlation_monotonic = True
    for cv in CV_GRID:
        group = [row for row in rows if row["cv"] == cv]
        stds = [row["monte_carlo"]["std"] for row in group]
        correlation_monotonic = correlation_monotonic and stds[0] < stds[1] < stds[2]

    max_std_difference = max(
        row["monte_carlo"]["std_relative_difference"] for row in rows
    )
    coverage_values = [row["monte_carlo"]["coverage_pct"] for row in rows]
    max_roundtrip = max(
        row["monte_carlo"]["max_roundtrip_relative_error"] for row in rows
    )
    checks = {
        "gradient": gradient["pass"],
        "x56_baseline_roundtrip": baseline["pass"],
        "monte_carlo_std": max_std_difference <= STD_RELATIVE_TOLERANCE,
        "delta_interval_coverage": min(coverage_values) >= COVERAGE_LOW
        and max(coverage_values) <= COVERAGE_HIGH,
        "sample_roundtrip": max_roundtrip <= ROUNDTRIP_TOLERANCE,
        "correlation_sign": correlation_monotonic,
    }
    return {
        "schema": "suboff-accuracy-x88-inverse-form-factor/v1",
        "generated_utc": generated_utc or datetime.now(timezone.utc).isoformat(),
        "status": "mathematical_uncertainty_audit",
        "physical_validation": False,
        "cfd_validation": False,
        "stationarity": "not_applicable_no_solver_run",
        "ct_normalization": "coefficient-only inverse conversion; no force or area normalization performed",
        "provenance": {
            "tool": {
                "path": _repo_relative(Path(__file__), repo_root),
                "sha256": _sha256(Path(__file__)),
            },
            "x56_baseline": {
                "path": _repo_relative(Path(x56.__file__), repo_root),
                "sha256": _sha256(Path(x56.__file__)),
            },
        },
        "design": {
            "decision": "Whether first-order covariance propagation is adequate for inverse ITTC form-factor uncertainty at the frozen AFF-1 anchor.",
            "alternative": "The exact inverse function evaluated by fixed-seed Monte Carlo is the reference for nonlinearity and interval coverage.",
            "input_distribution": "Gaussian-copula lognormal with equal arithmetic coefficients of variation for Re and C_T",
            "cv_grid": list(CV_GRID),
            "correlation_grid": list(CORRELATION_GRID),
            "samples_per_case": sample_count,
            "seed": seed,
            "sample_evaluations": sample_count * len(CV_GRID) * len(CORRELATION_GRID),
            "std_relative_tolerance": STD_RELATIVE_TOLERANCE,
            "coverage_band_pct": [COVERAGE_LOW, COVERAGE_HIGH],
            "gradient_tolerance": GRADIENT_TOLERANCE,
            "roundtrip_tolerance": ROUNDTRIP_TOLERANCE,
            "stopping_rule": "Fixed nine-case, 200000-sample design; no threshold changes after results.",
        },
        "anchor": {
            **anchor,
            "C_F": gradient["C_F"],
            "form_factor": factor,
            "gradient": gradient,
            "x56_baseline": baseline,
        },
        "cases": rows,
        "checks": checks,
        "summary": {
            "case_count": len(rows),
            "passed_cases": sum(row["pass"] for row in rows),
            "max_gradient_relative_error": gradient["max_relative_error"],
            "max_monte_carlo_std_relative_difference": max_std_difference,
            "coverage_min_pct": min(coverage_values),
            "coverage_max_pct": max(coverage_values),
            "max_sample_roundtrip_relative_error": max_roundtrip,
            "correlation_monotonic": correlation_monotonic,
            "overall_pass": all(checks.values()) and all(row["pass"] for row in rows),
        },
        "interpretation_limits": [
            "The CV/correlation grid is a declared mathematical uncertainty scenario, not a measurement of experimental input uncertainty.",
            "The Monte Carlo reference shares the exact inverse formula; it tests propagation nonlinearity, not the ITTC correlation itself.",
            "No solver, force history, stationarity analysis, grid study, or physical C_T accuracy assessment is performed.",
            "The experimental reference remains an in-repository transcription and is not independently re-transcribed here.",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render the report without introducing numbers by hand."""

    anchor = report["anchor"]
    gradient = anchor["gradient"]
    baseline = anchor["x56_baseline"]
    summary = report["summary"]
    design = report["design"]
    lines = [
        "# X88 — Inverse ITTC form-factor uncertainty audit",
        "",
        "## 1. Case and frozen criteria",
        "",
        "The bare-hull AFF-1 main anchor is used only as a coefficient-conversion case. "
        "No flow solver is executed.",
        "",
        "| Item | Value | Source |",
        "|---|---:|---|",
        f"| Re, frozen | {anchor['Re_frozen']:.12g} | reconstructed from the benchmark case |",
        f"| Re, exact case reconstruction | {anchor['Re_exact_from_case']:.16g} | benchmark conventions |",
        f"| C_T reference | {anchor['C_T_ref']:.16g} | frozen normalization record |",
        f"| C_F | {anchor['C_F']:.16g} | ITTC-1957 |",
        f"| Inverted (1+k) | {anchor['form_factor']:.16g} | C_T/C_F |",
        "",
        "## 2. Method and predeclared experimental design",
        "",
        f"- Decision: {design['decision']}",
        f"- Reference/control: {design['alternative']}",
        f"- Inputs: {design['input_distribution']}; CV in {design['cv_grid']}; correlation in {design['correlation_grid']}.",
        f"- Repetitions: {design['samples_per_case']} samples per case, seed {design['seed']}; {design['sample_evaluations']} exact inverse evaluations.",
        f"- Predeclared gates: gradient <= {design['gradient_tolerance']:.0e}; Monte Carlo/delta standard-deviation difference <= {design['std_relative_tolerance']:.0%}; coverage in {design['coverage_band_pct'][0]:.1f}–{design['coverage_band_pct'][1]:.1f}%; round-trip <= {design['roundtrip_tolerance']:.0e}.",
        f"- Stopping rule: {design['stopping_rule']}",
        "- Confounders: the CV grid is synthetic and the Monte Carlo reference shares the inverse formula; neither is a physical validation.",
        "",
        "## 3. Results",
        "",
        "| CV | Correlation | Delta std | MC std | Relative difference | Delta-95 coverage | MC 95% interval | Pass |",
        "|---:|---:|---:|---:|---:|---:|---|:---:|",
    ]
    for row in report["cases"]:
        mc = row["monte_carlo"]
        lines.append(
            f"| {row['cv']:.0%} | {row['correlation']:+.1f} | {row['delta']['std']:.12g} | "
            f"{mc['std']:.12g} | {mc['std_relative_difference']:.6%} | {mc['coverage_pct']:.6f}% | "
            f"[{mc['q025']:.12g}, {mc['q975']:.12g}] | {'PASS' if row['pass'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            f"Analytic gradient maximum relative error: **{summary['max_gradient_relative_error']:.3e}**.",
            f"X56 baseline round-trip relative error: **{baseline['roundtrip_relative_error']:.3e}**.",
            f"Maximum Monte Carlo/delta standard-deviation difference: **{summary['max_monte_carlo_std_relative_difference']:.6%}**.",
            f"Coverage range: **{summary['coverage_min_pct']:.6f}%–{summary['coverage_max_pct']:.6f}%**.",
            f"Maximum sample round-trip relative error: **{summary['max_sample_roundtrip_relative_error']:.3e}**.",
            "",
            "## 4. Figure",
            "",
            "No field cloud is generated because this task runs no solver and saves no flow field. "
            "The accompanying progress-report figure compares delta and Monte Carlo standard "
            "deviations and interval coverage across the nine predeclared cases.",
            "",
            "## 5. Notes and limitations",
            "",
            "- Positive correlation increases uncertainty because both inverse partial derivatives are positive.",
            "- The lognormal construction matches arithmetic means and coefficients of variation before sampling.",
            "- Monte Carlo quantiles use nearest order statistics at 2.5% and 97.5%; coverage uses the delta-method normal interval.",
            "- The result judges only uncertainty propagation for the inverse coefficient map.",
            "- No CFD, stationarity, grid-convergence, wall-model, or physical-accuracy claim is made.",
            "",
            "## 6. Error judgment",
            "",
            f"Gradient gate: **{'PASS' if report['checks']['gradient'] else 'FAIL'}**.",
            f"Standard-deviation gate: **{'PASS' if report['checks']['monte_carlo_std'] else 'FAIL'}**.",
            f"Coverage gate: **{'PASS' if report['checks']['delta_interval_coverage'] else 'FAIL'}**.",
            f"Round-trip gate: **{'PASS' if report['checks']['sample_roundtrip'] else 'FAIL'}**.",
            f"Overall: **{'PASS' if summary['overall_pass'] else 'FAIL'}**.",
            "The physical C_T error against experiment and the <3% accuracy question are **not evaluated** because no solver result is produced.",
            "",
            "## 7. Reproduction",
            "",
            "```bash",
            "python3 tools/suboff_accuracy/x88_inverse_form_factor.py \\",
            "  --output docs/suboff_accuracy/X88_inverse_form_factor.json \\",
            "  --markdown docs/suboff_accuracy/X88_inverse_form_factor.md",
            "python3 tools/suboff_accuracy/x88_inverse_form_factor.py \\",
            "  --output docs/suboff_accuracy/X88_inverse_form_factor.json \\",
            "  --markdown docs/suboff_accuracy/X88_inverse_form_factor.md --check",
            "python3 -m pytest -q tools/suboff_accuracy/x88_test_inverse_form_factor.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check and (args.output is None or args.markdown is None):
        parser.error("--check requires --output and --markdown")

    if args.check:
        saved = json.loads(args.output.read_text(encoding="utf-8"))
        rebuilt = build_report(
            args.repo_root,
            samples=int(saved["design"]["samples_per_case"]),
            seed=int(saved["design"]["seed"]),
            generated_utc=saved["generated_utc"],
        )
        json_ok = rebuilt == saved
        markdown_ok = args.markdown.read_text(encoding="utf-8") == render_markdown(rebuilt)
        result = {
            "json_reproduced": json_ok,
            "markdown_reproduced": markdown_ok,
            "overall_pass": rebuilt["summary"]["overall_pass"],
            "passed_cases": rebuilt["summary"]["passed_cases"],
            "case_count": rebuilt["summary"]["case_count"],
        }
        print(json.dumps(result, indent=2))
        return 0 if json_ok and markdown_ok and rebuilt["summary"]["overall_pass"] else 1

    started = time.perf_counter()
    report = build_report(args.repo_root, samples=args.samples, seed=args.seed)
    elapsed = time.perf_counter() - started
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "overall_pass": report["summary"]["overall_pass"],
                "passed_cases": report["summary"]["passed_cases"],
                "case_count": report["summary"]["case_count"],
                "wall_s": elapsed,
            },
            indent=2,
        )
    )
    return 0 if report["summary"]["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
