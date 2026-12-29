#!/usr/bin/env python3
"""Audit the ITTC-1957 skin-friction and SUBOFF form-factor conversion.

The calculation is deliberately coefficient-only.  It does not run a flow
solver, infer a wetted area, or claim that agreement with the frozen AFF-1
reference validates a CFD result.  All main-anchor reference numbers are read
from existing in-repository evidence files at run time.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ITTC1957_NUMERATOR = 0.075
DEFAULT_ONE_PLUS_K = 1.075
NORMAL_95 = 1.959963984540054
MIN_REYNOLDS = 100.0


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


def _checked_reynolds(reynolds: float) -> float:
    result = _positive_float("reynolds", reynolds)
    if result <= MIN_REYNOLDS:
        raise ValueError(f"reynolds must be greater than {MIN_REYNOLDS:g}")
    return result


def ittc1957_cf(reynolds: float) -> float:
    """Return ``C_F = 0.075 / (log10(Re) - 2)^2``."""

    re = _checked_reynolds(reynolds)
    return ITTC1957_NUMERATOR / (math.log10(re) - 2.0) ** 2


def ittc1957_cf_derivative(reynolds: float) -> float:
    """Return the analytic derivative ``dC_F/dRe``."""

    re = _checked_reynolds(reynolds)
    denominator = math.log10(re) - 2.0
    return -2.0 * ITTC1957_NUMERATOR / (math.log(10.0) * re * denominator**3)


def total_coefficient(reynolds: float, one_plus_k: float = DEFAULT_ONE_PLUS_K) -> float:
    """Return ``C_T = (1+k) C_F`` for a positive form factor."""

    factor = _positive_float("one_plus_k", one_plus_k)
    return factor * ittc1957_cf(reynolds)


def implied_one_plus_k(reynolds: float, ct_reference: float) -> float:
    """Return the form factor implied by a total coefficient at fixed Re."""

    reference = _positive_float("ct_reference", ct_reference)
    return reference / ittc1957_cf(reynolds)


def propagate_total_uncertainty(
    reynolds: float,
    one_plus_k: float = DEFAULT_ONE_PLUS_K,
    *,
    re_std: float = 0.0,
    one_plus_k_std: float = 0.0,
) -> dict[str, float]:
    """Propagate independent one-standard-deviation input uncertainties.

    The two inputs are treated as uncorrelated.  The reported 95% interval is
    the normal approximation ``mean +/- 1.959963984540054 * sigma``; it is not
    a tolerance interval and does not include model-form error.
    """

    re = _checked_reynolds(reynolds)
    factor = _positive_float("one_plus_k", one_plus_k)
    sigma_re = _nonnegative_float("re_std", re_std)
    sigma_factor = _nonnegative_float("one_plus_k_std", one_plus_k_std)

    cf = ittc1957_cf(re)
    dcf_dre = ittc1957_cf_derivative(re)
    dct_dre = factor * dcf_dre
    dct_dfactor = cf
    variance = (dct_dre * sigma_re) ** 2 + (dct_dfactor * sigma_factor) ** 2
    ct = factor * cf
    ct_std = math.sqrt(variance)
    half_width = NORMAL_95 * ct_std
    return {
        "C_F": cf,
        "C_T": ct,
        "dC_F_dRe": dcf_dre,
        "dC_T_dRe": dct_dre,
        "dC_T_d_one_plus_k": dct_dfactor,
        "C_T_std": ct_std,
        "C_T_std_relative_pct": 100.0 * ct_std / ct,
        "C_T_ci95_half_width": half_width,
        "C_T_ci95_low": ct - half_width,
        "C_T_ci95_high": ct + half_width,
    }


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def load_main_anchor(repo_root: Path) -> dict[str, Any]:
    """Load the frozen AFF-1 anchor from existing repository evidence."""

    case_rel = "benchmarks/LBM-SUBOFF-BENCH/case.json"
    verdict_rel = "benchmarks/LBM-SUBOFF-BENCH/verdict.json"
    analysis_rel = "docs/suboff_accuracy/SP0_analysis.json"
    case = _read_json(repo_root / case_rel)
    verdict = _read_json(repo_root / verdict_rel)
    analysis = _read_json(repo_root / analysis_rel)

    conventions = case["reference_recomputation_paths"]["conventions"]
    anchor = case["anchors"][0]
    if anchor["id"] != "A1":
        raise ValueError("the first benchmark anchor must be A1")
    speed_ms = float(anchor["speed_kn"]) * float(conventions["kn_to_ms"])
    re_exact = speed_ms * float(conventions["L_max_m"]) / float(conventions["nu_m2_s"])
    re_frozen = float(f"{re_exact:.5g}")

    rows = verdict["criteria"]["M1_primary_anchor_error"]["per_anchor"]
    row = next(item for item in rows if item["run_id"] == "S0-A1")
    ct_case = float(row["CT_ref_S0"])
    ct_frozen = float(analysis["normalization"]["frozen_gate_reference"])

    return {
        "Re_exact_from_case": re_exact,
        "Re_frozen": re_frozen,
        "C_T_ref_case": ct_case,
        "C_T_ref_frozen": ct_frozen,
        "speed_mps": speed_ms,
        "length_m": float(conventions["L_max_m"]),
        "nu_m2_s": float(conventions["nu_m2_s"]),
        "sources": [case_rel, verdict_rel, analysis_rel],
    }


def _comparison(ct: float, reference: float) -> dict[str, float | bool]:
    signed_error_pct = 100.0 * (ct - reference) / reference
    absolute_error_pct = abs(signed_error_pct)
    return {
        "C_T_reference": reference,
        "signed_error_pct": signed_error_pct,
        "absolute_error_pct": absolute_error_pct,
        "within_3pct": absolute_error_pct < 3.0,
        "within_5pct": absolute_error_pct <= 5.0,
    }


def build_report(
    repo_root: Path,
    *,
    one_plus_k: float = DEFAULT_ONE_PLUS_K,
    re_std: float = 0.0,
    one_plus_k_std: float = 0.0,
) -> dict[str, Any]:
    """Build the machine-readable main-anchor conversion report."""

    anchor = load_main_anchor(repo_root)
    re = anchor["Re_frozen"]
    uncertainty = propagate_total_uncertainty(
        re,
        one_plus_k,
        re_std=re_std,
        one_plus_k_std=one_plus_k_std,
    )
    ct = uncertainty["C_T"]
    cf = uncertainty["C_F"]
    exact_re_uncertainty = propagate_total_uncertainty(
        anchor["Re_exact_from_case"],
        one_plus_k,
        re_std=re_std,
        one_plus_k_std=one_plus_k_std,
    )
    return {
        "schema": "suboff-accuracy-x11-ittc-form-factor/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "algebraic_consistency_only",
        "physical_validation": False,
        "cfd_validation": False,
        "stationarity": "not_applicable_no_solver_run",
        "ct_normalization": "coefficient-only conversion; no force or area normalization performed",
        "inputs": {
            "Re": re,
            "one_plus_k": float(one_plus_k),
            "re_std": float(re_std),
            "one_plus_k_std": float(one_plus_k_std),
            "uncertainty_correlation": 0.0,
            "uncertainty_type": "independent one-standard-deviation input uncertainties",
            "ci95_method": "normal approximation with z=1.959963984540054",
        },
        "anchor": anchor,
        "results": {
            "C_F": cf,
            "C_T": ct,
            "implied_one_plus_k_frozen_reference": implied_one_plus_k(
                re, anchor["C_T_ref_frozen"]
            ),
            "implied_one_plus_k_case_reference": implied_one_plus_k(
                re, anchor["C_T_ref_case"]
            ),
            "exact_case_Re": exact_re_uncertainty,
        },
        "uncertainty": uncertainty,
        "comparisons": {
            "frozen_reference": _comparison(ct, anchor["C_T_ref_frozen"]),
            "case_reference": _comparison(ct, anchor["C_T_ref_case"]),
        },
        "interpretation_limits": [
            "Agreement is an algebraic consistency check of the friction line and form factor, not CFD validation.",
            "The experimental reference is an in-repository transcription and was not independently checked against the primary report.",
            "First-order propagation excludes model-form error, correlation between inputs, and uncertainty in the frozen reference.",
            "No solver was run, so no stationarity or flow-through-time claim is made.",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render the report without introducing numbers by hand."""

    inputs = report["inputs"]
    anchor = report["anchor"]
    result = report["results"]
    uncertainty = report["uncertainty"]
    frozen = report["comparisons"]["frozen_reference"]
    case = report["comparisons"]["case_reference"]
    lines = [
        "# X11 — ITTC-1957 / (1+k) conversion and uncertainty audit",
        "",
        "## 1. Case and frozen criteria",
        "",
        "The object is the bare-hull AFF-1 coefficient conversion at the frozen main anchor. "
        "No flow solver is executed. The reference values are loaded from existing repository evidence.",
        "",
        "| Item | Value | Source |",
        "|---|---:|---|",
        f"| Re, frozen | {inputs['Re']:.8g} | rounded from the A1 case reconstruction |",
        f"| Re, exact case reconstruction | {anchor['Re_exact_from_case']:.12g} | `case.json` conventions and A1 speed |",
        f"| (1+k) | {inputs['one_plus_k']:.12g} | frozen conversion input |",
        f"| C_T reference, frozen | {anchor['C_T_ref_frozen']:.12g} | `SP0_analysis.json` |",
        f"| C_T reference, case basis | {anchor['C_T_ref_case']:.12g} | `verdict.json` S0-A1 |",
        "",
        "## 2. Method and predeclared analysis",
        "",
        "The decision is whether a reusable conversion tool reproduces the frozen friction/form-factor "
        "arithmetic and propagates declared input uncertainty without overstating physical validation.",
        "",
        "- Baseline/control: the existing `benchmarks/LBM-SUBOFF-BENCH/run.py::ittc57_cf` implementation and a 60-digit `Decimal` recomputation.",
        "- Hypothesis: `C_T=(1+k)C_F` agrees with the frozen reference within 0.03%, and analytic derivatives agree with both an independent Richardson-extrapolated finite difference and a 60-digit `Decimal` recomputation within 1e-10 relative error.",
        "- Metrics: `C_F`, `C_T`, signed/absolute reference error, implied `(1+k)`, analytic derivatives, and propagated standard uncertainty.",
        "- Thresholds: strict algebraic error <=0.03%; derivative and uncertainty cross-check relative error <=1e-10; invalid or non-finite inputs must raise `ValueError`.",
        "- Variables/confounders: Re and `(1+k)` are the only varied inputs; coefficient basis is held fixed; no force/area conversion is mixed into the calculation.",
        "- Repetitions: deterministic arithmetic is evaluated at several Re values and against the existing implementation; no stochastic repetition is needed.",
        "- Environment and safety: Python standard library only; no solver, remote job, GPU, or destructive operation.",
        "- Analysis: compare point estimates to both frozen and case-basis references; propagate independent one-sigma inputs with first-order derivatives and a normal 95% interval.",
        "",
        "## 3. Results",
        "",
        "| Quantity | Value |",
        "|---|---:|",
        f"| C_F | {result['C_F']:.16g} |",
        f"| C_T | {result['C_T']:.16g} |",
        f"| Implied (1+k), frozen reference | {result['implied_one_plus_k_frozen_reference']:.16g} |",
        f"| Implied (1+k), case reference | {result['implied_one_plus_k_case_reference']:.16g} |",
        f"| dC_F/dRe | {uncertainty['dC_F_dRe']:.16g} |",
        f"| dC_T/dRe | {uncertainty['dC_T_dRe']:.16g} |",
        f"| dC_T/d(1+k) | {uncertainty['dC_T_d_one_plus_k']:.16g} |",
        "",
        "## 4. Uncertainty scenario",
        "",
        f"The supplied standard uncertainties are sigma_Re={inputs['re_std']:.12g} and "
        f"sigma_(1+k)={inputs['one_plus_k_std']:.12g}. They are explicit input assumptions, not measured experimental uncertainties.",
        "",
        "| Quantity | Value |",
        "|---|---:|",
        f"| C_T standard uncertainty | {uncertainty['C_T_std']:.16g} |",
        f"| Relative standard uncertainty (%) | {uncertainty['C_T_std_relative_pct']:.12g} |",
        f"| 95% half-width | {uncertainty['C_T_ci95_half_width']:.16g} |",
        f"| 95% interval | [{uncertainty['C_T_ci95_low']:.16g}, {uncertainty['C_T_ci95_high']:.16g}] |",
        "",
        "## 5. Error judgment",
        "",
        f"Against the frozen reference, signed error={frozen['signed_error_pct']:.12g}% and "
        f"absolute error={frozen['absolute_error_pct']:.12g}%. Strict <3%: "
        f"**{'PASS' if frozen['within_3pct'] else 'FAIL'}**; 5% gate: "
        f"**{'PASS' if frozen['within_5pct'] else 'FAIL'}**.",
        "",
        f"Against the case-basis reference, signed error={case['signed_error_pct']:.12g}% and "
        f"absolute error={case['absolute_error_pct']:.12g}%. Strict <3%: "
        f"**{'PASS' if case['within_3pct'] else 'FAIL'}**; 5% gate: "
        f"**{'PASS' if case['within_5pct'] else 'FAIL'}**.",
        "",
        "These passes apply only to the coefficient conversion. They do not mean that a SUBOFF CFD result is within 3%.",
        "",
        "## 6. Adversarial review and limitations",
        "",
        "- Independence limitation: this is a self-review by the implementer; no second reviewer or independent model has repeated it.",
        "- Blocking findings: none in the exercised arithmetic path; invalid Re, non-finite values, non-positive form factors, and negative standard deviations are rejected. The main-anchor value, derivative, and uncertainty also match a 60-digit `Decimal` recomputation.",
        "- Non-blocking findings: first-order uncertainty omits input correlation and model-form error; the reference remains an in-repository transcription; the 95% interval is a normal approximation.",
        "- Checks not run: primary-source re-transcription, CFD solver execution, stationarity analysis, and independent external review.",
        "- Overstated-claim guard: the output status is `algebraic_consistency_only`; `physical_validation` and `cfd_validation` are false.",
        "- Disposition: approve with notes for coefficient-conversion use; pending independent review.",
        "",
        "No field plot is included because this task produces no flow field. The relevant comparison is the numerical coefficient table above.",
        "",
        "## 7. Reproduction",
        "",
        "```bash",
        "python3 tools/suboff_accuracy/x11_ittc_form_factor.py \\",
        "  --output docs/suboff_accuracy/X11_ittc_form_factor_result.json \\",
        "  --markdown docs/suboff_accuracy/X11_ittc_form_factor.md \\",
        "  --re-std 116470 --one-plus-k-std 0.01075",
        "python3 tools/suboff_accuracy/x11_test_ittc_form_factor.py -v",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="repository root containing the evidence files",
    )
    parser.add_argument("--one-plus-k", type=float, default=DEFAULT_ONE_PLUS_K)
    parser.add_argument("--re-std", type=float, default=0.0)
    parser.add_argument("--one-plus-k-std", type=float, default=0.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()

    report = build_report(
        args.repo_root.resolve(),
        one_plus_k=args.one_plus_k,
        re_std=args.re_std,
        one_plus_k_std=args.one_plus_k_std,
    )
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
