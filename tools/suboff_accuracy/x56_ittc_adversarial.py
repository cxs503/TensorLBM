#!/usr/bin/env python3
"""Adversarial, fail-closed audit of the SUBOFF ITTC-1957 conversion.

The module independently recomputes the friction line with 80-digit Decimal
arithmetic, checks analytic derivatives against Richardson finite differences,
probes invalid-input handling in the older X11 entry point, and propagates
first-order uncertainty including input covariance.  It is coefficient-only:
no flow solver is run and no physical-accuracy claim is made.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any, Callable

try:  # Package import and direct-script execution are both supported.
    from . import x11_ittc_conversion as legacy
except ImportError:  # pragma: no cover - exercised by the CLI smoke test
    import x11_ittc_conversion as legacy

ITTC1957_NUMERATOR = 0.075
DEFAULT_ONE_PLUS_K = 1.075
MIN_REYNOLDS = 100.0
NORMAL_95 = 1.959963984540054
DECIMAL_PRECISION = 80
RE_GRID = (
    1.0e3,
    2.0e3,
    5.0e3,
    1.0e4,
    2.0e4,
    5.0e4,
    1.0e5,
    2.0e5,
    5.0e5,
    1.0e6,
    1.0e7,
    1.0e8,
    1.0e9,
)
INVALID_CASES = (
    ("nan_reynolds", float("nan"), DEFAULT_ONE_PLUS_K),
    ("positive_inf_reynolds", float("inf"), DEFAULT_ONE_PLUS_K),
    ("reynolds_at_singularity", MIN_REYNOLDS, DEFAULT_ONE_PLUS_K),
    ("reynolds_below_domain", 1.0, DEFAULT_ONE_PLUS_K),
    ("zero_form_factor", 1.1647e7, 0.0),
    ("negative_form_factor", 1.1647e7, -1.0),
    ("nan_form_factor", 1.1647e7, float("nan")),
    ("positive_inf_form_factor", 1.1647e7, float("inf")),
)


def _finite_float(name: str, value: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive_float(name: str, value: float) -> float:
    result = _finite_float(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _nonnegative_float(name: str, value: float) -> float:
    result = _finite_float(name, value)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


def checked_reynolds(reynolds: float) -> float:
    result = _positive_float("reynolds", reynolds)
    if result <= MIN_REYNOLDS:
        raise ValueError(f"reynolds must be greater than {MIN_REYNOLDS:g}")
    return result


def checked_correlation(correlation: float) -> float:
    result = _finite_float("correlation", correlation)
    if result < -1.0 or result > 1.0:
        raise ValueError("correlation must be in [-1, 1]")
    return result


def ittc1957_cf(reynolds: float) -> float:
    """Return the ITTC-1957 friction coefficient for a valid Reynolds number."""

    re = checked_reynolds(reynolds)
    return ITTC1957_NUMERATOR / (math.log10(re) - 2.0) ** 2


def ittc1957_cf_derivative(reynolds: float) -> float:
    """Return the analytic derivative dC_F/dRe."""

    re = checked_reynolds(reynolds)
    denominator = math.log10(re) - 2.0
    return -2.0 * ITTC1957_NUMERATOR / (math.log(10.0) * re * denominator**3)


def total_coefficient(reynolds: float, one_plus_k: float = DEFAULT_ONE_PLUS_K) -> float:
    """Return C_T=(1+k)C_F with fail-closed input validation."""

    factor = _positive_float("one_plus_k", one_plus_k)
    return factor * ittc1957_cf(reynolds)


def implied_one_plus_k(reynolds: float, ct_reference: float) -> float:
    reference = _positive_float("ct_reference", ct_reference)
    return reference / ittc1957_cf(reynolds)


def decimal_reference(reynolds: float, *, precision: int = DECIMAL_PRECISION) -> dict[str, Decimal]:
    """Independently evaluate C_F and dC_F/dRe with Decimal arithmetic."""

    re = checked_reynolds(reynolds)
    if precision < 50:
        raise ValueError("precision must be at least 50 decimal digits")
    with localcontext() as context:
        context.prec = precision
        re_dec = Decimal.from_float(re)
        numerator = Decimal("0.075")
        denominator = re_dec.log10() - Decimal(2)
        cf = numerator / (denominator * denominator)
        derivative = -Decimal(2) * numerator / (
            Decimal(10).ln() * re_dec * denominator * denominator * denominator
        )
        return {"C_F": +cf, "dC_F_dRe": +derivative}


def richardson_derivative(
    function: Callable[[float], float], x: float, relative_step: float = 1.0e-4
) -> float:
    """Fourth-order central-difference derivative with Richardson extrapolation."""

    x = _finite_float("x", x)
    step = _positive_float("relative_step", relative_step) * abs(x)
    if step == 0.0:
        raise ValueError("derivative step must be non-zero")
    coarse = (function(x + step) - function(x - step)) / (2.0 * step)
    fine = (function(x + step / 2.0) - function(x - step / 2.0)) / step
    return (4.0 * fine - coarse) / 3.0


def propagate_total_uncertainty(
    reynolds: float,
    one_plus_k: float = DEFAULT_ONE_PLUS_K,
    *,
    re_std: float = 0.0,
    one_plus_k_std: float = 0.0,
    correlation: float = 0.0,
) -> dict[str, float]:
    """Propagate first-order uncertainty with a supplied input correlation.

    The normal 95% interval is an approximation.  Model-form error and
    uncertainty in the frozen experimental reference are not included.
    """

    re = checked_reynolds(reynolds)
    factor = _positive_float("one_plus_k", one_plus_k)
    sigma_re = _nonnegative_float("re_std", re_std)
    sigma_factor = _nonnegative_float("one_plus_k_std", one_plus_k_std)
    rho = checked_correlation(correlation)

    cf = ittc1957_cf(re)
    dcf_dre = ittc1957_cf_derivative(re)
    dct_dre = factor * dcf_dre
    dct_dfactor = cf
    term_re = dct_dre * sigma_re
    term_factor = dct_dfactor * sigma_factor
    variance = term_re * term_re + term_factor * term_factor + 2.0 * rho * term_re * term_factor
    scale = term_re * term_re + term_factor * term_factor
    if variance < -1.0e-14 * max(scale, 1.0):
        raise ValueError("correlated variance is negative beyond roundoff")
    variance = max(0.0, variance)
    ct = factor * cf
    ct_std = math.sqrt(variance)
    half_width = NORMAL_95 * ct_std
    return {
        "C_F": cf,
        "C_T": ct,
        "dC_F_dRe": dcf_dre,
        "dC_T_dRe": dct_dre,
        "dC_T_d_one_plus_k": dct_dfactor,
        "correlation": rho,
        "variance": variance,
        "C_T_std": ct_std,
        "C_T_std_relative_pct": 100.0 * ct_std / ct,
        "C_T_ci95_half_width": half_width,
        "C_T_ci95_low": ct - half_width,
        "C_T_ci95_high": ct + half_width,
    }


def _relative_error(value: float, reference: Decimal) -> float:
    return abs(Decimal.from_float(value) - reference) / abs(reference)


def _json_number(value: float) -> float | str:
    if math.isfinite(value):
        return value
    if math.isnan(value):
        return "NaN"
    return "Infinity" if value > 0.0 else "-Infinity"


def _probe_legacy_case(name: str, reynolds: float, one_plus_k: float) -> dict[str, Any]:
    record: dict[str, Any] = {
        "name": name,
        "reynolds": _json_number(reynolds),
        "one_plus_k": _json_number(one_plus_k),
        "exception": None,
        "value": None,
        "finite": None,
        "positive": None,
        "accepted_invalid": False,
        "rejected_as_value_error": False,
    }
    try:
        cf = legacy.ittcf1957_cf(reynolds)
        value = legacy.compute_ct(cf, one_plus_k)
    except Exception as exc:  # The audit intentionally records the exact failure mode.
        record["exception"] = type(exc).__name__
        record["rejected_as_value_error"] = isinstance(exc, ValueError)
        return record
    record["value"] = _json_number(value)
    record["finite"] = math.isfinite(value)
    record["positive"] = value > 0.0
    record["accepted_invalid"] = True
    return record


def _probe_strict_case(name: str, reynolds: float, one_plus_k: float) -> dict[str, Any]:
    record: dict[str, Any] = {
        "name": name,
        "reynolds": _json_number(reynolds),
        "one_plus_k": _json_number(one_plus_k),
        "rejected_as_value_error": False,
        "exception": None,
    }
    try:
        total_coefficient(reynolds, one_plus_k)
    except ValueError as exc:
        record["rejected_as_value_error"] = True
        record["exception"] = str(exc)
    except Exception as exc:  # pragma: no cover - a strict-gate defect if reached
        record["exception"] = type(exc).__name__
    return record


def audit_legacy_invalid_inputs() -> dict[str, Any]:
    rows = [_probe_legacy_case(*case) for case in INVALID_CASES]
    escapes = [row for row in rows if row["accepted_invalid"]]
    non_clean_rejections = [
        row
        for row in rows
        if row["exception"] is not None and not row["rejected_as_value_error"]
    ]
    return {
        "cases": rows,
        "case_count": len(rows),
        "escape_count": len(escapes),
        "escape_names": [row["name"] for row in escapes],
        "non_clean_rejection_count": len(non_clean_rejections),
        "non_clean_rejection_names": [row["name"] for row in non_clean_rejections],
        "minimum_expected_escapes": 6,
        "pass": len(escapes) >= 6,
    }


def audit_strict_invalid_inputs() -> dict[str, Any]:
    rows = [_probe_strict_case(*case) for case in INVALID_CASES]
    rejected = sum(row["rejected_as_value_error"] for row in rows)
    return {
        "cases": rows,
        "case_count": len(rows),
        "rejected_count": rejected,
        "pass": rejected == len(rows),
    }


def _load_anchor(repo_root: Path) -> dict[str, Any]:
    case_path = repo_root / "benchmarks/LBM-SUBOFF-BENCH/case.json"
    analysis_path = repo_root / "docs/suboff_accuracy/SP0_analysis.json"
    case = json.loads(case_path.read_text(encoding="utf-8"))
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    conventions = case["reference_recomputation_paths"]["conventions"]
    anchor = case["anchors"][0]
    if anchor["id"] != "A1":
        raise ValueError("the first benchmark anchor must be A1")
    speed = float(anchor["speed_kn"]) * float(conventions["kn_to_ms"])
    re_exact = speed * float(conventions["L_max_m"]) / float(conventions["nu_m2_s"])
    return {
        "Re_exact_from_case": re_exact,
        "Re_frozen": float(f"{re_exact:.5g}"),
        "C_T_ref_frozen": float(analysis["normalization"]["frozen_gate_reference"]),
        "sources": [
            "benchmarks/LBM-SUBOFF-BENCH/case.json",
            "docs/suboff_accuracy/SP0_analysis.json",
        ],
    }


def _covariance_audit(reynolds: float, one_plus_k: float) -> dict[str, Any]:
    re_std = 0.01 * reynolds
    factor_std = 0.01 * one_plus_k
    reference = decimal_reference(reynolds)
    with localcontext() as context:
        context.prec = DECIMAL_PRECISION
        re_dec = Decimal.from_float(reynolds)
        factor_dec = Decimal.from_float(one_plus_k)
        sigma_re = Decimal.from_float(re_std)
        sigma_factor = Decimal.from_float(factor_std)
        term_re = factor_dec * reference["dC_F_dRe"] * sigma_re
        term_factor = reference["C_F"] * sigma_factor
        rows = []
        for rho in (-1.0, 0.0, 1.0):
            result = propagate_total_uncertainty(
                reynolds,
                one_plus_k,
                re_std=re_std,
                one_plus_k_std=factor_std,
                correlation=rho,
            )
            rho_dec = Decimal.from_float(rho)
            variance = (
                term_re * term_re
                + term_factor * term_factor
                + Decimal(2) * rho_dec * term_re * term_factor
            )
            std = variance.sqrt()
            relative_error = abs(Decimal.from_float(result["C_T_std"]) - std) / std
            rows.append(
                {
                    "correlation": rho,
                    "C_T_std": result["C_T_std"],
                    "C_T_std_decimal": str(std),
                    "relative_error": float(relative_error),
                    "pass": relative_error <= Decimal("1e-14"),
                }
            )
    return {
        "re_std": re_std,
        "one_plus_k_std": factor_std,
        "rows": rows,
        "pass": all(row["pass"] for row in rows),
    }


def build_report(repo_root: Path, *, generated_utc: str | None = None) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    anchor = _load_anchor(repo_root)
    re = anchor["Re_frozen"]
    factor = DEFAULT_ONE_PLUS_K
    reference = decimal_reference(re)
    cf = ittc1957_cf(re)
    ct = total_coefficient(re, factor)
    derivative = ittc1957_cf_derivative(re)
    cf_error = _relative_error(cf, reference["C_F"])
    ct_reference = reference["C_F"] * Decimal.from_float(factor)
    ct_error = _relative_error(ct, ct_reference)
    derivative_error = _relative_error(derivative, reference["dC_F_dRe"])

    grid_rows = []
    for grid_re in RE_GRID:
        grid_reference = decimal_reference(grid_re)
        grid_cf = ittc1957_cf(grid_re)
        grid_derivative = ittc1957_cf_derivative(grid_re)
        numeric_derivative = richardson_derivative(ittc1957_cf, grid_re)
        grid_rows.append(
            {
                "Re": grid_re,
                "C_F": grid_cf,
                "C_F_decimal": str(grid_reference["C_F"]),
                "C_F_relative_error": float(_relative_error(grid_cf, grid_reference["C_F"])),
                "dC_F_dRe": grid_derivative,
                "dC_F_dRe_decimal": str(grid_reference["dC_F_dRe"]),
                "dC_F_dRe_relative_error": float(
                    _relative_error(grid_derivative, grid_reference["dC_F_dRe"])
                ),
                "dC_F_dRe_richardson": numeric_derivative,
                "richardson_relative_error": abs(grid_derivative - numeric_derivative)
                / abs(grid_derivative),
            }
        )

    legacy_audit = audit_legacy_invalid_inputs()
    strict_audit = audit_strict_invalid_inputs()
    covariance_audit = _covariance_audit(re, factor)
    signed_error_pct = 100.0 * (ct - anchor["C_T_ref_frozen"]) / anchor["C_T_ref_frozen"]
    checks = {
        "main_cf_decimal_relative_error_le_1e_14": cf_error <= Decimal("1e-14"),
        "main_ct_decimal_relative_error_le_1e_14": ct_error <= Decimal("1e-14"),
        "main_derivative_decimal_relative_error_le_1e_14": derivative_error
        <= Decimal("1e-14"),
        "grid_13_points": len(grid_rows) == 13,
        "grid_cf_decimal_relative_error_le_1e_14": all(
            row["C_F_relative_error"] <= 1.0e-14 for row in grid_rows
        ),
        "grid_derivative_decimal_relative_error_le_1e_14": all(
            row["dC_F_dRe_relative_error"] <= 1.0e-14 for row in grid_rows
        ),
        "grid_richardson_relative_error_le_1e_10": all(
            row["richardson_relative_error"] <= 1.0e-10 for row in grid_rows
        ),
        "legacy_at_least_6_of_8_escapes": legacy_audit["pass"],
        "strict_8_of_8_rejected": strict_audit["pass"],
        "covariance_rho_minus1_0_plus1": covariance_audit["pass"],
    }
    return {
        "schema": "suboff-accuracy-x56-ittc-adversarial/v1",
        "generated_utc": generated_utc or datetime.now(timezone.utc).isoformat(),
        "status": "adversarial_coefficient_audit_only",
        "physical_validation": False,
        "cfd_validation": False,
        "stationarity": "not_applicable_no_solver_run",
        "ct_normalization": "coefficient-only conversion; no force or area normalization performed",
        "method": {
            "formula": "C_F=0.075/(log10(Re)-2)^2; C_T=(1+k)C_F",
            "decimal_precision": DECIMAL_PRECISION,
            "minimum_reynolds_exclusive": MIN_REYNOLDS,
            "normal_95": NORMAL_95,
            "re_grid": list(RE_GRID),
            "invalid_case_count": len(INVALID_CASES),
            "covariance_cases": [-1.0, 0.0, 1.0],
        },
        "anchor": {
            **anchor,
            "one_plus_k": factor,
            "C_F": cf,
            "C_F_decimal": str(reference["C_F"]),
            "C_F_relative_error": float(cf_error),
            "C_T": ct,
            "C_T_decimal": str(ct_reference),
            "C_T_relative_error": float(ct_error),
            "dC_F_dRe": derivative,
            "dC_F_dRe_decimal": str(reference["dC_F_dRe"]),
            "dC_F_dRe_relative_error": float(derivative_error),
            "signed_error_pct": signed_error_pct,
            "absolute_error_pct": abs(signed_error_pct),
            "within_3pct": abs(signed_error_pct) < 3.0,
            "within_5pct": abs(signed_error_pct) <= 5.0,
        },
        "grid": grid_rows,
        "legacy_invalid_inputs": legacy_audit,
        "strict_invalid_inputs": strict_audit,
        "covariance": covariance_audit,
        "checks": checks,
        "overall_pass": all(checks.values()),
        "interpretation_limits": [
            "Agreement is algebraic consistency, not CFD or physical validation.",
            "The experimental reference is an in-repository transcription.",
            "First-order propagation excludes model-form error and reference uncertainty.",
            "The normal 95% interval is an approximation, not a tolerance interval.",
            "No solver was run, so stationarity and flow-through criteria do not apply.",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    anchor = report["anchor"]
    legacy = report["legacy_invalid_inputs"]
    strict = report["strict_invalid_inputs"]
    covariance = report["covariance"]
    lines = [
        "# X56 — ITTC-1957 conversion adversarial audit",
        "",
        "## 1. Case and scope",
        "",
        "This is a coefficient-only audit of the frozen bare-hull anchor. It independently",
        "recomputes the ITTC-1957 friction line with 80-digit Decimal arithmetic, checks",
        "13 Reynolds-number points against Richardson finite differences, probes eight invalid",
        "inputs in the older X11 entry point, and verifies covariance-aware first-order uncertainty.",
        "No flow field is produced and no physical-accuracy claim is made.",
        "",
        "## 2. Method",
        "",
        "- Formula: `C_F=0.075/(log10(Re)-2)^2`, `C_T=(1+k)C_F`.",
        f"- Frozen inputs: Re={anchor['Re_frozen']:.12g}, `(1+k)`={anchor['one_plus_k']:.12g}.",
        f"- Decimal precision: {report['method']['decimal_precision']} digits.",
        "- Derivative check: fourth-order Richardson extrapolation of central differences.",
        "- Invalid inputs: NaN/Inf Reynolds number, the Re=100 singularity, Re below the domain,",
        "  zero/negative/NaN/Inf form factor.",
        "- Uncertainty: `Var(C_T)=a^2+b^2+2*rho*a*b` with `rho=-1,0,1`.",
        "",
        "## 3. Results",
        "",
        "| Quantity | Float result | Decimal reference | Relative error |",
        "|---|---:|---:|---:|",
        f"| C_F | {anchor['C_F']:.17g} | {anchor['C_F_decimal']} | {anchor['C_F_relative_error']:.3e} |",
        f"| C_T | {anchor['C_T']:.17g} | {anchor['C_T_decimal']} | {anchor['C_T_relative_error']:.3e} |",
        f"| dC_F/dRe | {anchor['dC_F_dRe']:.17g} | {anchor['dC_F_dRe_decimal']} | {anchor['dC_F_dRe_relative_error']:.3e} |",
        "",
        f"Against the frozen reference `{anchor['C_T_ref_frozen']:.12g}`, signed error is",
        f"{anchor['signed_error_pct']:.12g}% and absolute error is {anchor['absolute_error_pct']:.12g}%.",
        "",
        f"Legacy X11 invalid-input escapes: **{legacy['escape_count']}/{legacy['case_count']}**.",
        f"X56 strict rejections: **{strict['rejected_count']}/{strict['case_count']}**.",
        "",
        "| Correlation | C_T standard uncertainty | Decimal reference | Relative error |",
        "|---:|---:|---:|---:|",
    ]
    for row in covariance["rows"]:
        lines.append(
            f"| {row['correlation']:.0f} | {row['C_T_std']:.17g} | "
            f"{row['C_T_std_decimal']} | {row['relative_error']:.3e} |"
        )
    lines.extend(
        [
            "",
            "## 4. Figure",
            "",
            "No field cloud is generated because this task runs no solver. The report figure",
            "compares float and Decimal friction coefficients over the 13-point Reynolds grid",
            "and shows the invalid-input decision matrix.",
            "",
            "## 5. Notes and limitations",
            "",
            "- The older X11 entry point is fail-open for non-finite and non-positive inputs;",
            "  the strict X56 API rejects all eight cases with `ValueError`.",
            "- The Re=100 singularity raises `ZeroDivisionError` in the older entry point rather",
            "  than the intended `ValueError`; it is counted as a non-clean rejection.",
            "- Covariance support is an extension, not a correction to X11's explicitly independent",
            "  uncertainty scenario.",
            "- The reference remains an in-repository transcription; no primary-source check was run.",
            "- No CFD, stationarity, grid-convergence, or wall-model validation is implied;",
            "  this is not CFD or physical validation.",
            "",
            "## 6. Error judgment",
            "",
            f"Main-anchor absolute coefficient error: **{anchor['absolute_error_pct']:.12g}%**.",
            f"Strict <3%: **{'PASS' if anchor['within_3pct'] else 'FAIL'}**; 5% gate:",
            f"**{'PASS' if anchor['within_5pct'] else 'FAIL'}**. This judges only the algebraic conversion.",
            f"All audit checks: **{'PASS' if report['overall_pass'] else 'FAIL'}**.",
            "",
            "## 7. Reproduction",
            "",
            "```bash",
            "python3 tools/suboff_accuracy/x56_ittc_adversarial.py \\",
            "  --output docs/suboff_accuracy/X56_ittc_adversarial.json \\",
            "  --markdown docs/suboff_accuracy/X56_ittc_adversarial.md",
            "python3 tools/suboff_accuracy/x56_ittc_adversarial.py \\",
            "  --output docs/suboff_accuracy/X56_ittc_adversarial.json \\",
            "  --markdown docs/suboff_accuracy/X56_ittc_adversarial.md --check",
            "python3 -m pytest -q tools/suboff_accuracy/x56_test_ittc_adversarial.py",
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
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check and (args.output is None or args.markdown is None):
        parser.error("--check requires --output and --markdown")

    if args.check:
        saved = json.loads(args.output.read_text(encoding="utf-8"))
        rebuilt = build_report(args.repo_root, generated_utc=saved["generated_utc"])
        json_ok = rebuilt == saved
        markdown_ok = args.markdown.read_text(encoding="utf-8") == render_markdown(rebuilt)
        result = {
            "json_reproduced": json_ok,
            "markdown_reproduced": markdown_ok,
            "overall_pass": rebuilt["overall_pass"],
            "legacy_escape_count": rebuilt["legacy_invalid_inputs"]["escape_count"],
            "strict_rejected_count": rebuilt["strict_invalid_inputs"]["rejected_count"],
        }
        print(json.dumps(result, indent=2))
        return 0 if json_ok and markdown_ok and rebuilt["overall_pass"] else 1

    report = build_report(args.repo_root)
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(report), encoding="utf-8")
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
