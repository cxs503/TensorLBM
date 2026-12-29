"""Audit SUBOFF C_T area conventions and bind them to source artifacts.

The frozen campaign uses the analytic bare-hull wetted area.  The benchmark
case also carries an experimental WSA value, and the fast-path coefficient
helper uses a pi*D*L area.  Those three numbers are close enough to look
interchangeable in a summary but are not identical.  This tool recomputes the
analytic area independently, audits every X48 force-history case and every
archived LBM-SUBOFF-BENCH raw run, and fails closed when a C_T labelled as
protocol-basis does not use the canonical analytic area.

No solver is run.  The audit is deterministic and read-only except for the
explicit JSON/Markdown output paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

from tensorlbm.suboff_cad import (
    SuboffConfig,
    suboff_analytic_wetted_area,
    suboff_radius_profile,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "suboff-accuracy/x55-normalization-provenance/v1"
CASE_REL = Path("benchmarks/LBM-SUBOFF-BENCH/case.json")
X01_REL = Path("docs/suboff_accuracy/X01_geometry_fidelity.json")
X48_REL = Path("docs/suboff_accuracy/X48_fast_force_ct.json")
X48_SOURCE_REL = Path("tools/suboff_accuracy/x48_fast_force_ct.py")
BENCHMARK_RUN_RELS = tuple(
    Path("benchmarks/LBM-SUBOFF-BENCH/solver_runs") / f"{name}.json"
    for name in ("S0-A1", "S0-A1-G0", "S0-A3", "S0-A5")
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _pointer_get(document: dict[str, Any], pointer: str) -> Any:
    if not pointer.startswith("/"):
        raise ValueError("JSON pointer must start with '/'")
    value: Any = document
    for token in pointer[1:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(value, list):
            value = value[int(token)]
        else:
            value = value[token]
    return value


def _positive_float(name: str, value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _relative_error(actual: float, expected: float) -> float:
    if expected == 0.0:
        return math.inf if actual != 0.0 else 0.0
    return abs(actual - expected) / abs(expected)


def _frustum_area(length_m: float, samples: int) -> float:
    """Surface-of-revolution area from conical frusta, without derivatives."""

    xi = np.linspace(0.0, 1.0, samples, dtype=np.float64)
    radius = (
        np.asarray(suboff_radius_profile(xi), dtype=np.float64)
        * SuboffConfig().r_over_l
        * length_m
    )
    dx = length_m / (samples - 1)
    dr = np.diff(radius)
    slant = np.sqrt(dx * dx + dr * dr)
    return float(np.sum(np.pi * (radius[:-1] + radius[1:]) * slant))


def integrate_analytic_area(
    length_m: float = 4.356, samples: int = 100_001
) -> dict[str, float | int]:
    """Independently integrate the analytic bare-hull wetted area.

    Two derivative-free frustum sums are Richardson-extrapolated.  The
    production derivative/trapezoid helper is evaluated only as a cross-check.
    """

    length_m = _positive_float("length_m", length_m)
    try:
        sample_count = int(samples)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("samples must be an integer >= 16") from exc
    if isinstance(samples, bool) or sample_count != samples or sample_count < 16:
        raise ValueError("samples must be an integer >= 16")
    samples = sample_count
    coarse = _frustum_area(length_m, samples)
    fine = _frustum_area(length_m, 2 * samples - 1)
    richardson = (4.0 * fine - coarse) / 3.0
    production = float(suboff_analytic_wetted_area(length_m))
    return {
        "length_m": length_m,
        "samples_coarse": samples,
        "samples_fine": 2 * samples - 1,
        "frustum_coarse_m2": coarse,
        "frustum_fine_m2": fine,
        "analytic_richardson_m2": richardson,
        "production_helper_m2": production,
        "production_relative_difference": _relative_error(production, richardson),
    }


def area_conventions(
    *, length_m: float, wsa_m2: float, analytic_m2: float, r_over_l: float
) -> dict[str, float]:
    """Return the four in-repo area conventions in physical units."""

    length_m = _positive_float("length_m", length_m)
    wsa_m2 = _positive_float("wsa_m2", wsa_m2)
    analytic_m2 = _positive_float("analytic_m2", analytic_m2)
    r_over_l = _positive_float("r_over_l", r_over_l)
    return {
        "analytic_bare_hull_m2": analytic_m2,
        "experimental_wsa_m2": wsa_m2,
        "pi_dl_solver_radius_m2": 2.0 * math.pi * r_over_l * length_m**2,
        "pi_dl_darpa_diameter_m2": math.pi * 0.508 * length_m,
        "l_squared_m2": length_m**2,
        "wsa_excess_over_analytic_pct": 100.0 * (wsa_m2 / analytic_m2 - 1.0),
        "ct_wsa_relative_bias_pct": 100.0 * (analytic_m2 / wsa_m2 - 1.0),
        "ct_correction_increase_pct": 100.0 * (wsa_m2 / analytic_m2 - 1.0),
    }


def convert_ct(ct: float, *, from_area_m2: float, to_area_m2: float) -> float:
    """Convert a force coefficient between two area normalizations."""

    ct = _positive_float("ct", ct)
    from_area_m2 = _positive_float("from_area_m2", from_area_m2)
    to_area_m2 = _positive_float("to_area_m2", to_area_m2)
    return ct * from_area_m2 / to_area_m2


def _case_length_lu(name: str) -> float:
    match = re.fullmatch(r"L(\d+)_(?:uniform|rest)", name)
    if match is None:
        raise ValueError(f"cannot parse hull length from X48 case name: {name!r}")
    return float(match.group(1))


def _check(name: str, passed: bool, *, actual: Any = None, expected: Any = None) -> dict[str, Any]:
    item: dict[str, Any] = {"name": name, "pass": bool(passed)}
    if actual is not None:
        item["actual"] = actual
    if expected is not None:
        item["expected"] = expected
    return item


def audit_repo(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Build the deterministic X55 audit report."""

    repo_root = Path(repo_root)
    case_path = repo_root / CASE_REL
    x01_path = repo_root / X01_REL
    x48_path = repo_root / X48_REL
    x48_source_path = repo_root / X48_SOURCE_REL
    case = _load_json(case_path)
    x01 = _load_json(x01_path)
    x48 = _load_json(x48_path)

    length_m = _positive_float(
        "L_max_m", _pointer_get(case, "/reference_recomputation_paths/conventions/L_max_m")
    )
    wsa_m2 = _positive_float(
        "WSA_m2", _pointer_get(case, "/reference_recomputation_paths/conventions/WSA_m2")
    )
    x01_area_m2 = _positive_float(
        "X01 analytic area", _pointer_get(x01, "/anchor/conventions/1/area_m2")
    )
    integration = integrate_analytic_area(length_m)
    analytic_m2 = float(integration["analytic_richardson_m2"])
    conventions = area_conventions(
        length_m=length_m,
        wsa_m2=wsa_m2,
        analytic_m2=analytic_m2,
        r_over_l=SuboffConfig().r_over_l,
    )

    hypothesis_checks = [
        _check(
            "independent_area_matches_x01",
            _relative_error(analytic_m2, x01_area_m2) <= 1.0e-9,
            actual=analytic_m2,
            expected=x01_area_m2,
        ),
        _check(
            "production_helper_crosscheck",
            float(integration["production_relative_difference"]) <= 1.0e-8,
            actual=integration["production_relative_difference"],
            expected=0.0,
        ),
    ]

    x48_source_text = x48_source_path.read_text(encoding="utf-8") if x48_source_path.exists() else ""
    x48_source_claims_protocol = "protocol-basis" in x48_source_text
    x48_cases: list[dict[str, Any]] = []
    for case_report in x48.get("cases", []):
        name = str(case_report["name"])
        hull_length = _case_length_lu(name)
        coeff = case_report["coefficients"]
        recorded_area = _positive_float(f"{name}.area_wsa_lu2", coeff["area_wsa_lu2"])
        area_pi_dl = _positive_float(f"{name}.area_pi_dl_lu2", coeff["area_pi_dl_lu2"])
        ct_tail = _positive_float(f"{name}.ct_tail", coeff["ct_tail"])
        cd_tail = _positive_float(f"{name}.cd_tail", coeff["cd_tail"])
        expected_wsa = wsa_m2 * (hull_length / length_m) ** 2
        expected_analytic = analytic_m2 * (hull_length / length_m) ** 2
        area_error = _relative_error(recorded_area, expected_wsa)
        analytic_area_error = _relative_error(recorded_area, expected_analytic)
        identity_error = _relative_error(ct_tail / cd_tail, area_pi_dl / recorded_area)
        corrected_ct = convert_ct(
            ct_tail, from_area_m2=recorded_area, to_area_m2=expected_analytic
        )
        normalization_text = str(coeff.get("ct_normalization", ""))
        claims_protocol = x48_source_claims_protocol or "protocol" in normalization_text.lower()
        x48_cases.append(
            {
                "name": name,
                "hull_length_lu": hull_length,
                "recorded_area_lu2": recorded_area,
                "expected_experimental_wsa_lu2": expected_wsa,
                "expected_analytic_area_lu2": expected_analytic,
                "area_matches_experimental_wsa": area_error <= 1.0e-12,
                "area_matches_analytic": analytic_area_error <= 1.0e-8,
                "experimental_wsa_relative_error": area_error,
                "analytic_relative_error": analytic_area_error,
                "ct_over_cd_identity_relative_error": identity_error,
                "ct_tail_recorded": ct_tail,
                "ct_tail_analytic_basis": corrected_ct,
                "ct_correction_increase_pct": 100.0 * (corrected_ct / ct_tail - 1.0),
                "ct_recorded_relative_bias_pct": 100.0 * (ct_tail / corrected_ct - 1.0),
                "claims_protocol_basis": claims_protocol,
                "ct_normalization": normalization_text,
            }
        )
        hypothesis_checks.extend(
            [
                _check(f"{name}:area_matches_case_wsa", area_error <= 1.0e-12, actual=area_error, expected=0.0),
                _check(f"{name}:ct_cd_identity", identity_error <= 1.0e-12, actual=identity_error, expected=0.0),
            ]
        )

    if len(x48_cases) != 4:
        raise ValueError(f"expected 4 X48 cases, found {len(x48_cases)}")

    benchmark_runs: list[dict[str, Any]] = []
    for rel in BENCHMARK_RUN_RELS:
        path = repo_root / rel
        run = _load_json(path)
        hull_length = _positive_float(
            f"{rel}:hull_length", _pointer_get(run, "/configuration/hull_length")
        )
        recorded_area = _positive_float(
            f"{rel}:reference_area", _pointer_get(run, "/result/reference_area")
        )
        expected_analytic = analytic_m2 * (hull_length / length_m) ** 2
        expected_wsa = wsa_m2 * (hull_length / length_m) ** 2
        analytic_error = _relative_error(recorded_area, expected_analytic)
        wsa_error = _relative_error(recorded_area, expected_wsa)
        benchmark_runs.append(
            {
                "path": rel.as_posix(),
                "hull_length_lu": hull_length,
                "reference_area_convention": str(
                    _pointer_get(run, "/configuration/reference_area_convention")
                ),
                "benchmark_meta_wsa_m2": _positive_float(
                    f"{rel}:wsa_m2", _pointer_get(run, "/benchmark_meta/wsa_m2")
                ),
                "recorded_reference_area_lu2": recorded_area,
                "expected_analytic_area_lu2": expected_analytic,
                "expected_experimental_wsa_lu2": expected_wsa,
                "analytic_relative_error": analytic_error,
                "experimental_wsa_relative_error": wsa_error,
                "uses_analytic_area": analytic_error <= 1.0e-8,
                "uses_experimental_wsa": wsa_error <= 1.0e-8,
            }
        )

    if len(benchmark_runs) != 4:
        raise ValueError(f"expected 4 benchmark runs, found {len(benchmark_runs)}")

    compliance_checks = [
        _check(
            "x48_cases_use_canonical_analytic_area",
            all(item["area_matches_analytic"] for item in x48_cases),
            actual=sum(item["area_matches_analytic"] for item in x48_cases),
            expected=4,
        ),
        _check(
            "benchmark_runs_use_canonical_analytic_area",
            all(item["uses_analytic_area"] for item in benchmark_runs),
            actual=sum(item["uses_analytic_area"] for item in benchmark_runs),
            expected=4,
        ),
    ]
    for item in benchmark_runs:
        hypothesis_checks.append(
            _check(
                f"{item['path']}:reference_area_matches_analytic",
                item["uses_analytic_area"],
                actual=item["analytic_relative_error"],
                expected=0.0,
            )
        )

    blocking = not compliance_checks[0]["pass"]
    findings = [
        {
            "id": "X55-F1",
            "severity": "major",
            "blocking": blocking,
            "scope": "X48 four force-history cases",
            "finding": (
                "X48 labels its WSA-normalized coefficients as protocol-basis C_T, "
                "but the frozen protocol/SP0 and all four raw benchmark runs use the "
                "analytic bare-hull area."
            ),
            "evidence": {
                "x48_cases_using_experimental_wsa": sum(
                    item["area_matches_experimental_wsa"] for item in x48_cases
                ),
                "x48_cases_using_analytic_area": sum(
                    item["area_matches_analytic"] for item in x48_cases
                ),
                "ct_correction_increase_pct": conventions["ct_correction_increase_pct"],
                "ct_recorded_relative_bias_pct": conventions["ct_wsa_relative_bias_pct"],
            },
            "remediation": (
                "Relabel X48 coefficients as experimental-WSA diagnostics or recompute "
                "them with the analytic bare-hull area before any protocol comparison."
            ),
        },
        {
            "id": "X55-N1",
            "severity": "note",
            "blocking": False,
            "scope": "four raw benchmark runs",
            "finding": (
                "benchmark_meta.wsa_m2 remains 5.998 m2 while "
                "configuration.reference_area_convention and result.reference_area "
                "use the analytic area; downstream consumers must use result.reference_area."
            ),
            "evidence": {
                "runs_with_analytic_reference_area": sum(
                    item["uses_analytic_area"] for item in benchmark_runs
                ),
                "runs_with_wsa_metadata": sum(
                    abs(item["benchmark_meta_wsa_m2"] - wsa_m2) <= 1.0e-12
                    for item in benchmark_runs
                ),
            },
            "remediation": "Document the metadata field as experimental reference data, not solver normalization.",
        },
    ]

    source_files = [CASE_REL, X01_REL, X48_REL, *BENCHMARK_RUN_RELS]
    if x48_source_path.exists():
        source_files.append(X48_SOURCE_REL)
    return {
        "schema": SCHEMA,
        "canonical_normalization": {
            "formula": "C_T = R_T / (0.5 * rho * V^2 * S_analytic_bare_hull)",
            "analytic_area_m2": analytic_m2,
            "length_m": length_m,
            "source": "independent derivative-free frustum integration with Richardson extrapolation",
        },
        "inputs": [
            {"path": rel.as_posix(), "sha256": _sha256(repo_root / rel)}
            for rel in source_files
        ],
        "integration": integration,
        "x01_area_m2": x01_area_m2,
        "conventions": conventions,
        "x48_source_claims_protocol_basis": x48_source_claims_protocol,
        "x48_cases": x48_cases,
        "benchmark_runs": benchmark_runs,
        "hypothesis_checks": hypothesis_checks,
        "compliance_checks": compliance_checks,
        "findings": findings,
        "summary": {
            "analytic_area_m2": analytic_m2,
            "analytic_vs_x01_relative_error": _relative_error(analytic_m2, x01_area_m2),
            "wsa_area_excess_pct": conventions["wsa_excess_over_analytic_pct"],
            "ct_correction_increase_pct": conventions["ct_correction_increase_pct"],
            "ct_recorded_relative_bias_pct": conventions["ct_wsa_relative_bias_pct"],
            "x48_cases": len(x48_cases),
            "x48_cases_using_experimental_wsa": sum(
                item["area_matches_experimental_wsa"] for item in x48_cases
            ),
            "x48_cases_using_analytic_area": sum(
                item["area_matches_analytic"] for item in x48_cases
            ),
            "benchmark_runs": len(benchmark_runs),
            "benchmark_runs_using_analytic_area": sum(
                item["uses_analytic_area"] for item in benchmark_runs
            ),
            "hypothesis_checks_passed": sum(item["pass"] for item in hypothesis_checks),
            "hypothesis_checks_total": len(hypothesis_checks),
            "blocking_findings": sum(item["blocking"] for item in findings),
            "gate_pass": all(item["pass"] for item in compliance_checks),
        },
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "stationarity_assessed": False,
            "physical_accuracy_claim": False,
            "note": "Area provenance and coefficient conversion only; no C_T accuracy or stationarity claim.",
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render a compact human-readable report from the JSON evidence."""

    summary = report["summary"]
    conventions = report["conventions"]
    lines = [
        "# X55 — C_T area-convention provenance audit",
        "",
        "## Scope and method",
        "",
        "Read-only audit of the frozen case, X01 area evidence, X48 force-history "
        "coefficients, and four raw benchmark runs. The analytic bare-hull area is "
        "recomputed by two derivative-free frustum sums with Richardson extrapolation; "
        "the production helper is a cross-check. No solver step or remote job is used.",
        "",
        "## Area conventions",
        "",
        "| convention | area (m²) | relative to analytic |",
        "|---|---:|---:|",
        f"| analytic bare hull | {conventions['analytic_bare_hull_m2']:.12f} | 0 |",
        f"| experimental WSA | {conventions['experimental_wsa_m2']:.12f} | {conventions['wsa_excess_over_analytic_pct']:+.9f}% |",
        f"| πDL, solver radius | {conventions['pi_dl_solver_radius_m2']:.12f} | {100.0 * (conventions['pi_dl_solver_radius_m2'] / conventions['analytic_bare_hull_m2'] - 1.0):+.9f}% |",
        f"| πDL, DARPA diameter | {conventions['pi_dl_darpa_diameter_m2']:.12f} | {100.0 * (conventions['pi_dl_darpa_diameter_m2'] / conventions['analytic_bare_hull_m2'] - 1.0):+.9f}% |",
        f"| L² | {conventions['l_squared_m2']:.12f} | {100.0 * (conventions['l_squared_m2'] / conventions['analytic_bare_hull_m2'] - 1.0):+.9f}% |",
        "",
        f"Independent analytic area: **{summary['analytic_area_m2']:.12f} m²**; "
        f"relative difference from X01: **{summary['analytic_vs_x01_relative_error']:.3e}**.",
        "",
        "## X48 force-history cases",
        "",
        "| case | recorded area (lu²) | analytic area (lu²) | recorded C_T | analytic-basis C_T | increase |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in report["x48_cases"]:
        lines.append(
            f"| {item['name']} | {item['recorded_area_lu2']:.9f} | "
            f"{item['expected_analytic_area_lu2']:.9f} | {item['ct_tail_recorded']:.12g} | "
            f"{item['ct_tail_analytic_basis']:.12g} | {item['ct_correction_increase_pct']:+.9f}% |"
        )
    lines.extend(
        [
            "",
            f"All **{summary['x48_cases_using_experimental_wsa']}/4** X48 cases use the "
            f"experimental WSA. Re-expressing the same force with the canonical analytic "
            f"area increases C_T by **{summary['ct_correction_increase_pct']:+.9f}%**; "
            f"the recorded WSA-basis value has relative bias "
            f"**{summary['ct_recorded_relative_bias_pct']:+.9f}%**.",
            "",
            "## Raw benchmark runs",
            "",
            "| run | recorded reference area (lu²) | analytic area (lu²) | relative error |",
            "|---|---:|---:|---:|",
        ]
    )
    for item in report["benchmark_runs"]:
        lines.append(
            f"| {Path(item['path']).stem} | {item['recorded_reference_area_lu2']:.9f} | "
            f"{item['expected_analytic_area_lu2']:.9f} | {item['analytic_relative_error']:.3e} |"
        )
    lines.extend(
        [
            "",
            f"**{summary['benchmark_runs_using_analytic_area']}/4** raw benchmark runs use "
            "the canonical analytic area.",
            "",
            "## Findings and disposition",
            "",
        ]
    )
    for finding in report["findings"]:
        lines.append(
            f"- **{finding['id']} ({finding['severity']}, blocking={finding['blocking']})**: "
            f"{finding['finding']} Remediation: {finding['remediation']}"
        )
    lines.extend(
        [
            "",
            f"Gate result: **{'PASS' if summary['gate_pass'] else 'FAIL'}**. "
            f"Blocking findings: {summary['blocking_findings']}.",
            "",
            "## Limits",
            "",
            "This audit does not run the solver, assess stationarity, or validate any C_T "
            "against the experiment. The X48 values are short transient diagnostics. "
            "Independent review is pending.",
            "",
        ]
    )
    return "\n".join(lines)


def build_outputs(repo_root: Path, json_path: Path, markdown_path: Path) -> dict[str, Any]:
    report = audit_repo(repo_root)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return report


def check_outputs(repo_root: Path, json_path: Path, markdown_path: Path) -> int:
    """Return 0 for a clean reproduced gate, 1 for findings, 2 for mismatch."""

    report = audit_repo(repo_root)
    try:
        saved = _load_json(json_path)
        saved_markdown = markdown_path.read_text(encoding="utf-8")
    except (FileNotFoundError, ValueError) as exc:
        print(f"X55 check failed: {type(exc).__name__}", file=sys.stderr)
        return 2
    if saved != report or saved_markdown != render_markdown(report):
        print("X55 check failed: saved evidence does not reproduce", file=sys.stderr)
        return 2
    print(json.dumps(report["summary"], ensure_ascii=False, sort_keys=True))
    return 0 if report["summary"]["gate_pass"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "docs/suboff_accuracy/X55_normalization_provenance.json",
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=REPO_ROOT / "docs/suboff_accuracy/X55_normalization_provenance.md",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        return check_outputs(args.repo_root, args.output, args.markdown)
    report = build_outputs(args.repo_root, args.output, args.markdown)
    print(json.dumps(report["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
