"""X63: independent adversarial audit of the X10 intermediate-anchor prereg.

The audit uses only repository evidence.  It recomputes speed, Reynolds number,
and total-resistance coefficient for the six bare-hull Table 14 points, compares
them with the stored values, and evaluates the predictions in the sanitized X10
preregistration snapshot.  No flow solver is executed.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA = "suboff-x63-intermediate-anchor-audit/v1"
CASE_REL = Path("benchmarks/LBM-SUBOFF-BENCH/case.json")
RESULTS_REL = Path("benchmarks/LBM-SUBOFF-BENCH/results.json")
SNAPSHOT_REL = Path("docs/suboff_accuracy/X63_x10_prereg_snapshot.json")
EXPECTED_SPEEDS = ("5.92", "10.00", "11.84", "13.92", "16.00", "17.99")
REPRO_TOL = 1.0e-12


class AuditError(ValueError):
    """Raised when source evidence is missing, malformed, or inconsistent."""


def _load_json(path: Path) -> Any:
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise AuditError(f"missing evidence file: {path.as_posix()}") from exc
    except json.JSONDecodeError as exc:
        raise AuditError(f"invalid JSON in {path.as_posix()}: {exc.msg}") from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AuditError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise AuditError(f"{name} must be finite")
    return result


def _positive(value: Any, name: str) -> float:
    result = _number(value, name)
    if result <= 0.0:
        raise AuditError(f"{name} must be positive")
    return result


def _rel_err(actual: float, reference: float) -> float:
    if reference == 0.0:
        return 0.0 if actual == 0.0 else math.inf
    return abs(actual - reference) / abs(reference)


def _pointer(data: Any, pointer: str) -> Any:
    if pointer == "":
        return data
    if not pointer.startswith("/"):
        raise AuditError(f"invalid JSON pointer: {pointer}")
    node = data
    for raw in pointer[1:].split("/"):
        key = raw.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or key not in node:
            raise AuditError(f"JSON pointer does not resolve: {pointer}")
        node = node[key]
    return node


def _validate_bare_hull(case: dict[str, Any], results: dict[str, Any]) -> None:
    case_hull = case.get("hull_configuration")
    result_hull = results.get("hull_configuration")
    if not isinstance(case_hull, dict) or not isinstance(result_hull, dict):
        raise AuditError("hull_configuration must be an object in both sources")
    for label, hull in (("case", case_hull), ("results", result_hull)):
        if hull.get("code") != "S0" or hull.get("name") != "bare hull":
            raise AuditError(f"{label} source is not the S0 bare-hull configuration")
        text = hull.get("experimental_configuration")
        if not isinstance(text, str) or not text.startswith("AFF-1 / configuration 1"):
            raise AuditError(f"{label} source is not labelled AFF-1 configuration 1")
        if hull.get("solver_hull_type") != "BARE_HULL":
            raise AuditError(f"{label} source does not declare BARE_HULL")


def _conventions(results: dict[str, Any]) -> dict[str, float]:
    conventions = results.get("conventions")
    if not isinstance(conventions, dict):
        raise AuditError("results.conventions must be an object")
    return {
        "rho_kg_m3": _positive(conventions.get("rho_kg_m3"), "rho_kg_m3"),
        "nu_m2_s": _positive(conventions.get("nu_m2_s"), "nu_m2_s"),
        "kn_to_ms": _positive(conventions.get("kn_to_ms"), "kn_to_ms"),
        "WSA_m2": _positive(conventions.get("WSA_m2"), "WSA_m2"),
        "L_max_m": _positive(conventions.get("L_max_m"), "L_max_m"),
    }


def _points(results: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        paths = results["reference_recomputation"]["paths"]
        p1 = paths["P1"]["points"]
        p2 = paths["P2"]["points"]
    except KeyError as exc:
        raise AuditError(f"missing reference recomputation path: {exc.args[0]}") from exc
    if not isinstance(p1, dict) or not isinstance(p2, dict):
        raise AuditError("P1 and P2 points must be objects")
    if set(p1) != set(EXPECTED_SPEEDS) or set(p2) != set(EXPECTED_SPEEDS):
        raise AuditError("P1 and P2 must contain exactly the six frozen bare-hull speeds")
    return p1, p2


def ittc1957_cf(reynolds: float) -> float:
    """Return the ITTC-1957 friction coefficient for a positive finite Re."""
    re_value = _positive(reynolds, "Re")
    denominator = math.log10(re_value) - 2.0
    if denominator == 0.0:
        raise AuditError("ITTC-1957 logarithm denominator is zero")
    return 0.075 / (denominator * denominator)


def _parse_x10_re_estimates(snapshot: dict[str, Any]) -> dict[str, float]:
    if snapshot.get("source_lane") != "X10":
        raise AuditError("prereg snapshot source_lane must be X10")
    prereg = snapshot.get("prereg")
    if not isinstance(prereg, dict):
        raise AuditError("prereg snapshot is missing its prereg object")
    text = prereg.get("predicted_magnitude")
    if not isinstance(text, str):
        raise AuditError("X10 predicted_magnitude must be text")
    patterns = {
        "5.92": r"5\.92\s*节\s*,\s*Re\s*~?\s*([0-9]+(?:\.[0-9]+)?)\s*[eE]\s*([0-9]+)",
        "17.99": r"17\.99\s*节\s*,\s*Re\s*~?\s*([0-9]+(?:\.[0-9]+)?)\s*[eE]\s*([0-9]+)",
    }
    estimates: dict[str, float] = {}
    for speed, pattern in patterns.items():
        match = re.search(pattern, text)
        if match is None:
            raise AuditError(f"cannot parse X10 Re estimate for {speed} kn")
        estimates[speed] = float(match.group(1)) * (10.0 ** int(match.group(2)))
    return estimates


def _monotonic_decreasing(values: list[float]) -> bool:
    return all(later <= earlier + 1.0e-12 for earlier, later in zip(values, values[1:]))


def _monotonic_increasing(values: list[float]) -> bool:
    return all(later + 1.0e-12 >= earlier for earlier, later in zip(values, values[1:]))


def _prediction(
    prediction_id: str,
    statement: str,
    passed: bool,
    evidence: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": prediction_id,
        "statement": statement,
        "status": "PASS" if passed else "FAIL",
        "evidence": evidence,
    }


def build_audit(repo_root: Path) -> dict[str, Any]:
    """Build the complete audit from repository evidence."""
    root = Path(repo_root)
    case_path = root / CASE_REL
    results_path = root / RESULTS_REL
    snapshot_path = root / SNAPSHOT_REL
    case = _load_json(case_path)
    results = _load_json(results_path)
    snapshot = _load_json(snapshot_path)
    if not isinstance(case, dict) or not isinstance(results, dict) or not isinstance(snapshot, dict):
        raise AuditError("case, results, and snapshot roots must be objects")
    _validate_bare_hull(case, results)
    conventions = _conventions(results)
    p1, p2 = _points(results)
    estimates = _parse_x10_re_estimates(snapshot)

    rows: list[dict[str, Any]] = []
    for speed in EXPECTED_SPEEDS:
        stored = p1[speed]
        alternate = p2[speed]
        if not isinstance(stored, dict) or not isinstance(alternate, dict):
            raise AuditError(f"point {speed} must be an object in P1 and P2")
        required = ("V_ms", "RT_N", "Re", "CT")
        for field in required:
            if field not in stored or field not in alternate:
                raise AuditError(f"point {speed} is missing {field}")
        stored_v = _positive(stored["V_ms"], f"{speed}.V_ms")
        stored_rt = _positive(stored["RT_N"], f"{speed}.RT_N")
        stored_re = _positive(stored["Re"], f"{speed}.Re")
        stored_ct = _positive(stored["CT"], f"{speed}.CT")
        alt_v = _positive(alternate["V_ms"], f"{speed}.P2.V_ms")
        alt_rt = _positive(alternate["RT_N"], f"{speed}.P2.RT_N")
        alt_re = _positive(alternate["Re"], f"{speed}.P2.Re")
        alt_ct = _positive(alternate["CT"], f"{speed}.P2.CT")

        speed_kn = _positive(float(speed), f"{speed}.speed_kn")
        computed_v = speed_kn * conventions["kn_to_ms"]
        computed_re = computed_v * conventions["L_max_m"] / conventions["nu_m2_s"]
        computed_ct = stored_rt / (
            0.5 * conventions["rho_kg_m3"] * computed_v * computed_v * conventions["WSA_m2"]
        )
        errors = {
            "V_ms": _rel_err(computed_v, stored_v),
            "Re": _rel_err(computed_re, stored_re),
            "CT": _rel_err(computed_ct, stored_ct),
        }
        p1_p2_errors = {
            "V_ms": _rel_err(stored_v, alt_v),
            "RT_N": _rel_err(stored_rt, alt_rt),
            "Re": _rel_err(stored_re, alt_re),
            "CT": _rel_err(stored_ct, alt_ct),
        }
        cf = ittc1957_cf(computed_re)
        ct_ittc = 1.075 * cf
        pressure_share_pct = 100.0 * (stored_ct - cf) / stored_ct
        excess_over_cf_pct = 100.0 * (stored_ct - cf) / cf
        ct_vs_ittc_pct = 100.0 * (stored_ct - ct_ittc) / ct_ittc
        rows.append(
            {
                "speed_kn": speed_kn,
                "stored": {
                    "V_ms": stored_v,
                    "RT_N": stored_rt,
                    "Re": stored_re,
                    "CT": stored_ct,
                },
                "recomputed": {
                    "V_ms": computed_v,
                    "Re": computed_re,
                    "CT": computed_ct,
                },
                "reproduction_rel_error": errors,
                "p1_p2_rel_error": p1_p2_errors,
                "ITTC1957_CF": cf,
                "ITTC1957_CT_1p075": ct_ittc,
                "CT_minus_CF_pct_of_CT": pressure_share_pct,
                "CT_minus_CF_pct_of_CF": excess_over_cf_pct,
                "CT_vs_ITTC_CT_pct": ct_vs_ittc_pct,
                "reproduced": max(errors.values()) <= REPRO_TOL,
            }
        )

    by_speed = {f"{row['speed_kn']:.2f}": row for row in rows}
    pressure_shares = [row["CT_minus_CF_pct_of_CT"] for row in rows]
    re_estimate_errors = {
        speed: 100.0 * _rel_err(estimates[speed], by_speed[speed]["stored"]["Re"])
        for speed in ("5.92", "17.99")
    }
    predictions = [
        _prediction(
            "X10-P1",
            "C_T_exp > C_F_ITTC at all six speeds",
            all(row["stored"]["CT"] > row["ITTC1957_CF"] for row in rows),
            {"values": [row["stored"]["CT"] > row["ITTC1957_CF"] for row in rows]},
        ),
        _prediction(
            "X10-P2",
            "(C_T-C_F)/C_T decreases monotonically with Re",
            _monotonic_decreasing(pressure_shares),
            {
                "values_pct": pressure_shares,
                "monotonic_increasing": _monotonic_increasing(pressure_shares),
            },
        ),
        _prediction(
            "X10-P3",
            "lowest-speed (C_T-C_F)/C_T lies in the predicted 5-8% band",
            5.0 <= pressure_shares[0] <= 8.0,
            {"value_pct": pressure_shares[0], "band_pct": [5.0, 8.0]},
        ),
        _prediction(
            "X10-P4",
            "highest-speed (C_T-C_F)/C_T lies in the predicted 2-4% band",
            2.0 <= pressure_shares[-1] <= 4.0,
            {"value_pct": pressure_shares[-1], "band_pct": [2.0, 4.0]},
        ),
        _prediction(
            "X10-P5",
            "lowest-speed Re estimate agrees with frozen case within 10%",
            re_estimate_errors["5.92"] <= 10.0,
            {
                "estimate": estimates["5.92"],
                "frozen": by_speed["5.92"]["stored"]["Re"],
                "abs_rel_error_pct": re_estimate_errors["5.92"],
            },
        ),
        _prediction(
            "X10-P6",
            "highest-speed Re estimate agrees with frozen case within 10%",
            re_estimate_errors["17.99"] <= 10.0,
            {
                "estimate": estimates["17.99"],
                "frozen": by_speed["17.99"]["stored"]["Re"],
                "abs_rel_error_pct": re_estimate_errors["17.99"],
            },
        ),
    ]

    max_reproduction_error = max(max(row["reproduction_rel_error"].values()) for row in rows)
    max_p1_p2_error = max(max(row["p1_p2_rel_error"].values()) for row in rows)
    failed = [item["id"] for item in predictions if item["status"] == "FAIL"]
    findings = [
        {
            "severity": "INFO",
            "id": "X63-F1",
            "statement": "All six stored V/Re/C_T triples reproduce from the frozen conventions.",
            "evidence": {
                "max_reproduction_rel_error": max_reproduction_error,
                "max_p1_p2_rel_error": max_p1_p2_error,
            },
        },
        {
            "severity": "HIGH",
            "id": "X63-F2",
            "statement": "The X10 Reynolds-number estimates are inconsistent with the frozen case.",
            "evidence": re_estimate_errors,
        },
        {
            "severity": "HIGH",
            "id": "X63-F3",
            "statement": "The X10 monotonic-decrease prediction for the pressure share is falsified.",
            "evidence": {"pressure_share_pct": pressure_shares},
        },
        {
            "severity": "MEDIUM",
            "id": "X63-F4",
            "statement": "The X10 predicted magnitude bands are not reproduced.",
            "evidence": {
                "lowest_speed_pct": pressure_shares[0],
                "highest_speed_pct": pressure_shares[-1],
            },
        },
    ]

    return {
        "schema": SCHEMA,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "scope": {
            "configuration": "AFF-1 / S0 bare hull",
            "n_points": len(rows),
            "solver_steps": 0,
            "remote_jobs": 0,
            "ct_normalization": "C_T = R_T / (0.5 rho V^2 S_wetted), WSA from results.conventions",
        },
        "sources": {
            "case": {"path": CASE_REL.as_posix(), "sha256": _sha256(case_path)},
            "results": {"path": RESULTS_REL.as_posix(), "sha256": _sha256(results_path)},
            "x10_prereg_snapshot": {
                "path": SNAPSHOT_REL.as_posix(),
                "sha256": _sha256(snapshot_path),
                "source_sha256": snapshot.get("source_sha256"),
            },
        },
        "conventions": conventions,
        "rows": rows,
        "x10_re_estimates": estimates,
        "x10_re_estimate_abs_rel_error_pct": re_estimate_errors,
        "predictions": predictions,
        "summary": {
            "all_reproduced": all(row["reproduced"] for row in rows),
            "max_reproduction_rel_error": max_reproduction_error,
            "max_p1_p2_rel_error": max_p1_p2_error,
            "all_CT_gt_CF": all(row["stored"]["CT"] > row["ITTC1957_CF"] for row in rows),
            "pressure_share_monotonic_decreasing": _monotonic_decreasing(pressure_shares),
            "pressure_share_monotonic_increasing": _monotonic_increasing(pressure_shares),
            "pressure_share_pct": pressure_shares,
            "x10_prediction_pass_count": len(predictions) - len(failed),
            "x10_prediction_fail_count": len(failed),
            "x10_failed_predictions": failed,
        },
        "findings": findings,
        "independence_limitations": [
            "The audit is implemented and executed by the same agent that registered the task.",
            "No second model or external reviewer has reproduced the result.",
            "The X10 prereg is audited as preserved in a sanitized repository snapshot; the shared original is not read at check time.",
        ],
        "checks_not_run": [
            "Primary-source re-transcription of Table 14",
            "Any flow-solver run or stationarity analysis",
            "Independent external review",
        ],
        "overstated_claims": [
            "The X10 Re estimates are not supported by the frozen repository conventions.",
            "The X10 monotonic-decrease and high-speed 2-4% pressure-share predictions are not supported by the six repository points.",
            "Algebraic reproduction of stored coefficients is not physical CFD validation.",
        ],
        "remediation": [
            "Correct the X10 Re estimates to the frozen case values before any solver staircase is interpreted.",
            "Replace the monotonic-decrease hypothesis with the observed non-monotonic sequence, or preregister a new discriminating experiment.",
            "Keep the six-point result labelled as an intermediate-anchor diagnostic, not a replacement for the main anchor.",
        ],
        "disposition": "request changes to X10 prereg Re estimates and pressure-share prediction; X63 scoped evidence pending independent review",
    }


def _comparison_payload(audit: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in audit.items() if key != "generated_at"}


def check_evidence(audit: dict[str, Any], repo_root: Path) -> list[str]:
    """Rebuild the audit and return fail-closed evidence-drift problems."""
    try:
        rebuilt = build_audit(repo_root)
    except (AuditError, OSError) as exc:
        return [f"rebuild failed: {exc}"]
    problems: list[str] = []
    left = _comparison_payload(audit)
    right = _comparison_payload(rebuilt)
    if left.get("schema") != SCHEMA:
        problems.append("schema mismatch")
    for key in sorted(set(left) | set(right)):
        if left.get(key) != right.get(key):
            problems.append(f"evidence drift in {key}")
    return problems


def render_md(audit: dict[str, Any]) -> str:
    """Render the paper-style audit report with numbers injected from JSON."""
    summary = audit["summary"]
    lines = [
        "# X63 — adversarial audit of the X10 intermediate-anchor prereg",
        "",
        "## 1. Case and frozen criteria",
        "",
        "The object is the AFF-1 / S0 bare-hull Table 14 staircase preserved in the repository benchmark. "
        "The audit recomputes `V`, `Re`, and `C_T` from the frozen conventions and evaluates the X10 prereg. "
        "No solver is run and no physical CFD validation is claimed.",
        "",
        "## 2. Method",
        "",
        "- Independent arithmetic: `V = speed_kn * kn_to_ms`, `Re = V * L / nu`, "
        "`C_T = R_T / (0.5 * rho * V^2 * WSA)`.",
        "- Friction comparator: `C_F = 0.075 / (log10(Re) - 2)^2`; the form-factor line uses `(1+k)=1.075`.",
        "- Primary pressure-share metric: `100 * (C_T - C_F) / C_T`.",
        "- Reproduction tolerance: relative error `<= 1e-12`; P1 and P2 transcriptions are cross-checked.",
        "",
        "## 3. Recomputed staircase",
        "",
        "| speed (kn) | Re | C_T stored | C_T recomputed | C_F ITTC | (C_T-C_F)/C_T (%) | C_T vs 1.075 C_F (%) | max rel err |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in audit["rows"]:
        lines.append(
            "| {speed:.2f} | {re:.10e} | {ct:.12g} | {ctr:.12g} | {cf:.12g} | {share:.6f} | {ittc:.6f} | {err:.3e} |".format(
                speed=row["speed_kn"],
                re=row["stored"]["Re"],
                ct=row["stored"]["CT"],
                ctr=row["recomputed"]["CT"],
                cf=row["ITTC1957_CF"],
                share=row["CT_minus_CF_pct_of_CT"],
                ittc=row["CT_vs_ITTC_CT_pct"],
                err=max(row["reproduction_rel_error"].values()),
            )
        )
    lines.extend(
        [
            "",
            f"All six triples reproduced: **{summary['all_reproduced']}**; maximum relative error "
            f"**{summary['max_reproduction_rel_error']:.3e}**; maximum P1/P2 difference "
            f"**{summary['max_p1_p2_rel_error']:.3e}**.",
            "",
            "## 4. X10 prediction adjudication",
            "",
            "| prediction | status | evidence |",
            "|---|---|---|",
        ]
    )
    for item in audit["predictions"]:
        lines.append(f"| {item['id']}: {item['statement']} | {item['status']} | `{json.dumps(item['evidence'], ensure_ascii=False, sort_keys=True)}` |")
    lines.extend(
        [
            "",
            f"X10 predictions passed **{summary['x10_prediction_pass_count']}/6** and failed "
            f"**{summary['x10_prediction_fail_count']}/6**. The pressure-share sequence is "
            f"**{summary['pressure_share_pct']}** percent; monotonic decreasing="
            f"**{summary['pressure_share_monotonic_decreasing']}**, monotonic increasing="
            f"**{summary['pressure_share_monotonic_increasing']}**.",
            "",
            "## 5. Severity-ranked findings and disposition",
            "",
        ]
    )
    for finding in audit["findings"]:
        lines.append(
            f"- **{finding['severity']} {finding['id']}** — {finding['statement']} "
            f"Evidence: `{json.dumps(finding['evidence'], ensure_ascii=False, sort_keys=True)}`."
        )
    lines.extend(
        [
            "",
            f"Disposition: **{audit['disposition']}**.",
            "",
            "Overstated-claim guard:",
        ]
    )
    lines.extend(f"- {item}" for item in audit["overstated_claims"])
    lines.extend(["", "Remediation:"])
    lines.extend(f"- {item}" for item in audit["remediation"])
    lines.extend(
        [
            "",
            "## 6. Reproduction, limitations, and error judgment",
            "",
            "```bash",
            "python3 tools/suboff_accuracy/x63_intermediate_anchor_audit.py --repo-root . "
            "--output docs/suboff_accuracy/X63_intermediate_anchor_audit.json "
            "--markdown docs/suboff_accuracy/X63_intermediate_anchor_audit.md",
            "python3 tools/suboff_accuracy/x63_intermediate_anchor_audit.py --repo-root . "
            "--check docs/suboff_accuracy/X63_intermediate_anchor_audit.json",
            "python3 tools/suboff_accuracy/x63_test_intermediate_anchor_audit.py -v",
            "```",
            "",
            "Independence limitations:",
        ]
    )
    lines.extend(f"- {item}" for item in audit["independence_limitations"])
    lines.extend(["", "Checks not run:"])
    lines.extend(f"- {item}" for item in audit["checks_not_run"])
    lines.extend(
        [
            "",
            "Error judgment: the six repository triples are algebraically consistent within `1e-12`; "
            "this is **not** a CFD error against experiment. The X10 Re and pressure-share predictions "
            "are falsified by the repository evidence. No `<3%` physical-accuracy claim is made.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.check is not None:
            evidence = _load_json(args.check)
            if not isinstance(evidence, dict):
                raise AuditError("evidence root must be an object")
            problems = check_evidence(evidence, args.repo_root)
            print(json.dumps({"status": "PASS" if not problems else "FAIL", "problems": problems}, ensure_ascii=False))
            return 0 if not problems else 1
        audit = build_audit(args.repo_root)
        if args.output is not None:
            _write_text(args.output, json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
        if args.markdown is not None:
            _write_text(args.markdown, render_md(audit))
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "n_points": audit["scope"]["n_points"],
                    "max_reproduction_rel_error": audit["summary"]["max_reproduction_rel_error"],
                    "x10_failed_predictions": audit["summary"]["x10_failed_predictions"],
                },
                ensure_ascii=False,
            )
        )
        return 0
    except (AuditError, OSError) as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
