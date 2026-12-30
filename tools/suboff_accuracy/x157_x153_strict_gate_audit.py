"""X157 adversarial audit of the X153 analytic-basis strict gate.

The audit replays predeclared semantic mutations against X153 and a new
fail-closed reference gate.  It uses archived force histories only; no flow
solver is run.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
import x153_audit_x152 as x153  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "suboff-accuracy/x157-x153-strict-gate-audit/v1"
TARGET_COMMIT = "122f49cde96c59560ee488a7d76d876379bf5c55"
TOL = 1.0e-12
PREREG_REL = Path("docs/suboff_accuracy/X157_prereg.json")
DEFAULT_OUT = REPO_ROOT / "docs/suboff_accuracy/X157_x153_strict_gate_audit.json"
DEFAULT_MD_OUT = REPO_ROOT / "docs/suboff_accuracy/X157_x153_strict_gate_audit.md"

TARGET_HASHES = {
    "tools/suboff_accuracy/x153_audit_x152.py": "23915d7f7a57a93318162d520746800f33425c89ffc2ab6af7fb4fe32340a72b",
    "tools/suboff_accuracy/x153_test_audit_x152.py": "8e4d1a4d4f98b6c4f75f194c147631d78436003b6fdd82e60365db230dd5ad36",
    "docs/suboff_accuracy/X153_x152_strict_gate_audit.json": "244eb7c7d58a0ca2398c7c77664ab6567a3291a461b030de6cc4ed80679a4b69",
    "docs/suboff_accuracy/X153_x152_strict_gate_audit.md": "5f1ca7b447b79102bb64ce1a5233dc1b9a79df799847a0ebb9d14be707dc24f7",
    "docs/suboff_accuracy/X153_prereg.json": "01fd0caa206d91c31cb395e1e207e1c1e2c61bd98374c52e7ccfc9a63d57a630",
}

MUTATION_NAMES = [
    "ct_normalization_missing_dynamic_pressure",
    "ct_normalization_ambiguous_may",
    "ct_normalization_undefined_analytic",
    "ct_ref_normalization_no_conversion",
    "ct_ref_normalization_ambiguous_may",
    "ct_ref_normalization_missing_conversion_semantics",
    "reference_conversion_factor_plus_1pct",
    "summary_ct_over_cd_scaled_error_plus_1pct",
    "summary_ct_over_cd_scaled_error_missing",
    "summary_max_fx_summary_scaled_error_plus_1pct",
    "grid_cell_count_coherent_wrong",
    "fabricated_passing_check",
    "ratio_check_detail_claims_wsa",
    "summary_fx_last_scaled_error_plus_1pct",
]

LEGAL_CONTROL_NAMES = [
    "fully_repaired_base",
    "reordered_coefficient_keys",
    "extra_top_level_metadata",
    "extra_coefficient_metadata",
    "explicit_dual_reference_fields",
    "reordered_checks",
    "extra_check_metadata",
    "extra_raw_fx_metadata",
    "extra_summary_metadata",
]

CHECK_FIELDS = ("name", "pass", "actual", "expected", "tolerance", "detail")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


@lru_cache(maxsize=1)
def _verify_target_identity() -> None:
    resolved = subprocess.run(
        ["git", "rev-parse", "--verify", f"{TARGET_COMMIT}^{{commit}}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if resolved.returncode != 0 or resolved.stdout.strip() != TARGET_COMMIT:
        raise ValueError("target commit identity mismatch")
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", TARGET_COMMIT, "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if ancestor.returncode != 0:
        raise ValueError("target commit is not an ancestor of HEAD")
    for rel, expected in TARGET_HASHES.items():
        pinned = subprocess.run(
            ["git", "show", f"{TARGET_COMMIT}:{rel}"],
            cwd=REPO_ROOT,
            capture_output=True,
            check=False,
        )
        if pinned.returncode != 0 or _sha256_bytes(pinned.stdout) != expected:
            raise ValueError(f"target commit artifact hash mismatch: {rel}")
        if _sha256_file(REPO_ROOT / rel) != expected:
            raise ValueError(f"working-tree target artifact hash mismatch: {rel}")


def _load_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, float]]:
    case_payload = x153.load_json(REPO_ROOT / x153.CASE_REL)
    x48_payload = x153.load_json(REPO_ROOT / x153.X48_REL)
    target = x153.load_json(REPO_ROOT / x153.X152_SNAPSHOT_REL)
    reference = x153._reference_inputs(case_payload, x48_payload)
    return case_payload, x48_payload, target, reference


def _canonical_case(
    name: str,
    target: dict[str, Any],
    reference: dict[str, float],
    source_case: dict[str, Any],
) -> dict[str, Any]:
    _verify_target_identity()
    matches = [case for case in target["cases"] if str(case.get("name")) == name]
    if len(matches) != 1:
        raise ValueError(f"expected one pinned target case named {name!r}")
    return x153.strict_repair_case(matches[0], reference, source_case)


def _semantic_equal(left: Any, right: Any) -> bool:
    return x153._typed_equal(left, right)


def _compare_known_fields(
    actual: dict[str, Any],
    expected: dict[str, Any],
    fields: tuple[str, ...],
    prefix: str,
    errors: list[str],
) -> None:
    for field in fields:
        if field not in expected:
            continue
        if field not in actual:
            errors.append(f"missing {prefix}.{field}")
        elif not _semantic_equal(actual[field], expected[field]):
            errors.append(f"{prefix}.{field} does not match the canonical repaired value")


def strict_validate_case(
    case: dict[str, Any],
    reference: dict[str, float],
    source_case: dict[str, Any],
    *,
    canonical_case: dict[str, Any] | None = None,
) -> list[str]:
    """Fail-closed validator for the complete X153 analytic-basis contract."""
    errors = x153.strict_validate_case(case, reference, source_case)
    if errors or not isinstance(case, dict):
        return errors
    if canonical_case is None:
        target = x153.load_json(REPO_ROOT / x153.X152_SNAPSHOT_REL)
        canonical_case = _canonical_case(str(source_case["name"]), target, reference, source_case)

    coeff = case["coefficients"]
    canonical_coeff = canonical_case["coefficients"]
    if coeff.get("ct_normalization") != x153.CT_LABEL:
        errors.append("ct_normalization must match the complete canonical dynamic-pressure formula")
    if coeff.get("ct_ref_normalization") != x153.REF_LABEL:
        errors.append("ct_ref_normalization must explicitly state the WSA-to-analytic conversion")

    if "reference_conversion_factor" in coeff:
        try:
            factor = x153.number("reference_conversion_factor", coeff["reference_conversion_factor"], positive=True)
            x153.require_close(
                "reference_conversion_factor",
                factor,
                reference["reference_conversion_factor"],
            )
        except ValueError as exc:
            errors.append(str(exc))

    summary = case.get("summary")
    canonical_summary = canonical_case["summary"]
    if isinstance(summary, dict):
        _compare_known_fields(summary, canonical_summary, tuple(canonical_summary.keys()), "summary", errors)
        if "ct_over_cd_scaled_error" not in summary:
            errors.append("missing summary.ct_over_cd_scaled_error")

    checks = case.get("checks")
    canonical_checks = canonical_case["checks"]
    if isinstance(checks, list):
        canonical_by_name = {
            str(check["name"]): check
            for check in canonical_checks
            if isinstance(check, dict) and isinstance(check.get("name"), str)
        }
        actual_by_name: dict[str, dict[str, Any]] = {}
        for index, check in enumerate(checks):
            if not isinstance(check, dict) or not isinstance(check.get("name"), str):
                errors.append(f"checks[{index}] must be a named object")
                continue
            name = check["name"]
            if name in actual_by_name:
                errors.append(f"duplicate check name: {name}")
            else:
                actual_by_name[name] = check
        missing = sorted(set(canonical_by_name) - set(actual_by_name))
        unexpected = sorted(set(actual_by_name) - set(canonical_by_name))
        if missing:
            errors.append("missing canonical checks: " + ", ".join(missing))
        if unexpected:
            errors.append("unexpected non-canonical checks: " + ", ".join(unexpected))
        for name in sorted(set(canonical_by_name) & set(actual_by_name)):
            _compare_known_fields(
                actual_by_name[name],
                canonical_by_name[name],
                CHECK_FIELDS,
                f"checks[{name}]",
                errors,
            )
    return errors


def _refresh_summary_counts(case: dict[str, Any]) -> None:
    checks = case["checks"]
    case["summary"]["n_checks"] = len(checks)
    case["summary"]["n_pass"] = sum(1 for check in checks if isinstance(check, dict) and check.get("pass") is True)
    case["summary"]["integrity_pass"] = case["summary"]["n_pass"] == len(checks)


def apply_mutation(name: str, case: dict[str, Any], reference: dict[str, float]) -> None:
    coeff = case["coefficients"]
    if name == "ct_normalization_missing_dynamic_pressure":
        coeff["ct_normalization"] = "C_T = fx / S_analytic"
    elif name == "ct_normalization_ambiguous_may":
        coeff["ct_normalization"] = "C_T may use S_analytic"
    elif name == "ct_normalization_undefined_analytic":
        coeff["ct_normalization"] = "C_T = fx / (0.5 * rho0 * u_in^2 * S_analytic); S_analytic is undefined"
    elif name == "ct_ref_normalization_no_conversion":
        coeff["ct_ref_normalization"] = "C_T_ref uses S_analytic; no conversion was performed"
    elif name == "ct_ref_normalization_ambiguous_may":
        coeff["ct_ref_normalization"] = "C_T_ref may use S_analytic"
    elif name == "ct_ref_normalization_missing_conversion_semantics":
        coeff["ct_ref_normalization"] = "C_T_ref uses S_analytic"
    elif name == "reference_conversion_factor_plus_1pct":
        coeff["reference_conversion_factor"] *= 1.01
    elif name == "summary_ct_over_cd_scaled_error_plus_1pct":
        case["summary"]["ct_over_cd_scaled_error"] = 0.01
    elif name == "summary_ct_over_cd_scaled_error_missing":
        case["summary"].pop("ct_over_cd_scaled_error")
    elif name == "summary_max_fx_summary_scaled_error_plus_1pct":
        case["summary"]["max_fx_summary_scaled_error"] *= 1.01
    elif name == "grid_cell_count_coherent_wrong":
        check = next(item for item in case["checks"] if item.get("name") == "grid_cell_count")
        check["actual"] = int(check["actual"]) + 1
        check["expected"] = int(check["expected"]) + 1
    elif name == "fabricated_passing_check":
        case["checks"].append({"name": "fabricated_audit_check", "pass": True, "actual": 1, "expected": 1})
        _refresh_summary_counts(case)
    elif name == "ratio_check_detail_claims_wsa":
        check = next(item for item in case["checks"] if item.get("name") == "ct_over_cd_equals_area_ratio")
        check["detail"] = "uses S_WSA"
    elif name == "summary_fx_last_scaled_error_plus_1pct":
        case["summary"]["fx_last_scaled_error"] *= 1.01
    else:
        raise ValueError(f"unknown mutation: {name}")


def _outcome(case: dict[str, Any], reference: dict[str, float], source_case: dict[str, Any], *, strict: bool) -> dict[str, Any]:
    try:
        if strict:
            errors = strict_validate_case(case, reference, source_case)
        else:
            errors = x153.strict_validate_case(case, reference, source_case)
    except Exception as exc:  # noqa: BLE001 - the audit records uncaught target failures
        return {"kind": "uncaught_crash", "exception": type(exc).__name__, "detail": str(exc)[:240], "errors": []}
    if errors:
        return {"kind": "correct_rejection", "exception": None, "detail": None, "errors": errors[:12]}
    return {"kind": "false_accept", "exception": None, "detail": None, "errors": []}


def run_mutation_suite(
    base: dict[str, Any], reference: dict[str, float], source_case: dict[str, Any]
) -> dict[str, Any]:
    base_outcome = _outcome(base, reference, source_case, strict=False)
    if base_outcome["kind"] != "false_accept":
        raise ValueError(f"X153 does not accept the legal mutation base: {base_outcome}")
    rows: list[dict[str, Any]] = []
    for name in MUTATION_NAMES:
        case = copy.deepcopy(base)
        apply_mutation(name, case, reference)
        target = _outcome(case, reference, source_case, strict=False)
        strict = _outcome(case, reference, source_case, strict=True)
        rows.append(
            {
                "name": name,
                "x153_outcome": target["kind"],
                "x153_exception": target["exception"],
                "x153_errors": target["errors"],
                "x157_outcome": strict["kind"],
                "x157_errors": strict["errors"],
                "x157_strict_rejected": strict["kind"] == "correct_rejection",
            }
        )
    return {
        "base_x153_outcome": base_outcome["kind"],
        "mutations": rows,
        "n_mutations": len(rows),
        "n_x153_false_accept": sum(row["x153_outcome"] == "false_accept" for row in rows),
        "n_x153_correct_rejection": sum(row["x153_outcome"] == "correct_rejection" for row in rows),
        "n_x153_uncaught_crash": sum(row["x153_outcome"] == "uncaught_crash" for row in rows),
        "n_x157_strict_rejected": sum(row["x157_strict_rejected"] for row in rows),
    }


def build_legal_controls(
    base: dict[str, Any], reference: dict[str, float], source_case: dict[str, Any]
) -> dict[str, Any]:
    controls: list[tuple[str, dict[str, Any]]] = [("fully_repaired_base", copy.deepcopy(base))]
    reordered = copy.deepcopy(base)
    reordered["coefficients"] = dict(reversed(list(reordered["coefficients"].items())))
    controls.append(("reordered_coefficient_keys", reordered))
    extra_top = copy.deepcopy(base)
    extra_top["audit_metadata"] = {"legal_extra_field": True}
    controls.append(("extra_top_level_metadata", extra_top))
    extra_coeff = copy.deepcopy(base)
    extra_coeff["coefficients"]["audit_metadata"] = {"legal_extra_field": True}
    controls.append(("extra_coefficient_metadata", extra_coeff))
    dual = copy.deepcopy(base)
    dual["coefficients"]["reference_conversion_factor"] = reference["reference_conversion_factor"]
    controls.append(("explicit_dual_reference_fields", dual))
    reordered_checks = copy.deepcopy(base)
    reordered_checks["checks"] = list(reversed(reordered_checks["checks"]))
    controls.append(("reordered_checks", reordered_checks))
    extra_check = copy.deepcopy(base)
    extra_check["checks"][0]["audit_note"] = "legal extra field"
    controls.append(("extra_check_metadata", extra_check))
    extra_raw = copy.deepcopy(base)
    extra_raw["inputs"]["raw_fx"][0]["audit_note"] = "legal extra field"
    controls.append(("extra_raw_fx_metadata", extra_raw))
    extra_summary = copy.deepcopy(base)
    extra_summary["summary"]["audit_note"] = "legal extra field"
    controls.append(("extra_summary_metadata", extra_summary))
    rows = []
    for name, case in controls:
        target = _outcome(case, reference, source_case, strict=False)
        strict = _outcome(case, reference, source_case, strict=True)
        rows.append(
            {
                "name": name,
                "x153_outcome": target["kind"],
                "x157_outcome": strict["kind"],
                "x157_strict_accepted": strict["kind"] == "false_accept",
                "x157_errors": strict["errors"],
            }
        )
    return {
        "controls": rows,
        "n_controls": len(rows),
        "n_x157_accepted": sum(row["x157_strict_accepted"] for row in rows),
    }


def _max_relative_difference(actual: Any, expected: Any) -> float:
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError("series length mismatch")
        return max(
            (
                x153.relative_error(
                    x153.number("actual series value", left),
                    x153.number("expected series value", right),
                )
                for left, right in zip(actual, expected, strict=True)
            ),
            default=0.0,
        )
    return x153.relative_error(
        x153.number("actual value", actual),
        x153.number("expected value", expected),
    )


def independent_recompute(
    x48_payload: dict[str, Any], target: dict[str, Any], reference: dict[str, float]
) -> dict[str, Any]:
    source_cases = {str(case["name"]): case for case in x48_payload["cases"]}
    target_cases = {str(case["name"]): case for case in target["cases"]}
    if len(source_cases) != 4 or len(target_cases) != 4 or set(source_cases) != set(target_cases):
        raise ValueError("expected the same four X48 cases in source and target evidence")
    rows: list[dict[str, Any]] = []
    for name in sorted(source_cases):
        source = source_cases[name]
        pinned = target_cases[name]
        repaired = _canonical_case(name, target, reference, source)
        inputs = source["inputs"]
        length = x153._case_length(name)
        scale2 = (length / reference["length_m"]) ** 2
        wsa = reference["wsa_m2"] * scale2
        analytic = reference["analytic_area_m2"] * scale2
        r_over_l = x153.number("r_over_l", inputs["sres"]["r_over_l"], positive=True)
        pi_dl = 2.0 * math.pi * r_over_l * length * length
        rho0 = x153.number("rho0", inputs["rho0"], positive=True)
        u_in = x153.number("u_in", inputs["sres"]["u_in"], positive=True)
        q = 0.5 * rho0 * u_in * u_in
        fx = [x153.number(f"raw_fx[{i}].fx", row["fx"]) for i, row in enumerate(inputs["raw_fx"])]
        ct_series = [value / (q * analytic) for value in fx]
        cd_series = [value / (q * pi_dl) for value in fx]
        tail_rows = inputs["tail_rows"]
        ct_tail = sum(ct_series[-tail_rows:]) / tail_rows
        cd_tail = sum(cd_series[-tail_rows:]) / tail_rows
        expected = {
            "area_wsa_lu2": wsa,
            "area_analytic_lu2": analytic,
            "area_pi_dl_lu2": pi_dl,
            "area_ratio_pi_dl_over_analytic": pi_dl / analytic,
            "area_ratio_pi_dl_over_wsa": pi_dl / wsa,
            "dynamic_pressure": q,
            "ct_series": ct_series,
            "cd_series": cd_series,
            "ct_series_mean": sum(ct_series) / len(ct_series),
            "cd_series_mean": sum(cd_series) / len(cd_series),
            "ct_tail": ct_tail,
            "cd_tail": cd_tail,
            "ct_over_cd_measured": pi_dl / analytic,
            "normalization_increase_pct": 100.0 * (wsa / analytic - 1.0),
            "pi_dl_mislabel_bias_pct": 100.0 * (cd_tail / ct_tail - 1.0),
            "ct_tail_anchor_rel_err_pct": 100.0 * (ct_tail / reference["ct_ref_analytic"] - 1.0),
        }
        coeff = repaired["coefficients"]
        max_relative_difference = max(
            _max_relative_difference(coeff[key], value) for key, value in expected.items()
        )
        strict_errors = strict_validate_case(repaired, reference, source, canonical_case=repaired)
        rows.append(
            {
                "name": name,
                "source_hash_match": x153._typed_equal(pinned["inputs"]["files"], source["inputs"]["files"]),
                "strict_repaired_case_valid": not strict_errors,
                "strict_repaired_errors": strict_errors,
                "max_physical_coefficient_relative_difference": max_relative_difference,
                "ct_ref_wsa": reference["ct_ref_wsa"],
                "ct_ref_analytic": reference["ct_ref_analytic"],
                "correct_anchor_rel_err_pct": coeff["ct_tail_anchor_rel_err_pct"],
            }
        )
    return {
        "cases": rows,
        "n_cases": len(rows),
        "n_source_hash_matches": sum(row["source_hash_match"] for row in rows),
        "n_strict_repaired_valid": sum(row["strict_repaired_case_valid"] for row in rows),
        "max_physical_coefficient_relative_difference": max(
            row["max_physical_coefficient_relative_difference"] for row in rows
        ),
    }


def build_payload() -> dict[str, Any]:
    _verify_target_identity()
    case_payload, x48_payload, target, reference = _load_inputs()
    source_cases = {str(case["name"]): case for case in x48_payload["cases"]}
    first_name = sorted(source_cases)[0]
    source_case = source_cases[first_name]
    base = _canonical_case(first_name, target, reference, source_case)
    mutation_base = copy.deepcopy(base)
    mutation_base["coefficients"]["reference_conversion_factor"] = reference["reference_conversion_factor"]
    mutation_suite = run_mutation_suite(mutation_base, reference, source_case)
    legal_controls = build_legal_controls(base, reference, source_case)
    recompute = independent_recompute(x48_payload, target, reference)
    findings = [
        {
            "id": "X157-F1",
            "severity": "major",
            "blocking": True,
            "likelihood": "certain",
            "scope": "X153 normalization-label validation",
            "finding": "X153 accepts labels that omit the dynamic-pressure factor or contain no/may/undefined conversion ambiguity because it only searches for the S_analytic substring.",
            "evidence": {
                "mutations": [
                    "ct_normalization_missing_dynamic_pressure",
                    "ct_normalization_ambiguous_may",
                    "ct_normalization_undefined_analytic",
                    "ct_ref_normalization_no_conversion",
                    "ct_ref_normalization_ambiguous_may",
                    "ct_ref_normalization_missing_conversion_semantics",
                ],
                "n_false_accept": 6,
            },
            "remediation": "Require the complete canonical C_T and C_T_ref label strings, including dynamic pressure and explicit WSA-to-analytic conversion semantics.",
        },
        {
            "id": "X157-F2",
            "severity": "major",
            "blocking": True,
            "likelihood": "certain",
            "scope": "X153 optional reference_conversion_factor",
            "finding": "X153 accepts a reference_conversion_factor that is 1% wrong because the field is never read.",
            "evidence": {"mutation": "reference_conversion_factor_plus_1pct", "n_false_accept": 1},
            "remediation": "When present, recompute S_WSA/S_analytic and require relative error <=1e-12.",
        },
        {
            "id": "X157-F3",
            "severity": "major",
            "blocking": True,
            "likelihood": "certain",
            "scope": "X153 summary validation",
            "finding": "X153 ignores ct_over_cd_scaled_error, max_fx_summary_scaled_error, and fx_last_scaled_error, so corrupted or missing summary evidence is accepted.",
            "evidence": {
                "mutations": [
                    "summary_ct_over_cd_scaled_error_plus_1pct",
                    "summary_ct_over_cd_scaled_error_missing",
                    "summary_max_fx_summary_scaled_error_plus_1pct",
                    "summary_fx_last_scaled_error_plus_1pct",
                ],
                "n_false_accept": 4,
            },
            "remediation": "Compare every canonical summary field to the independently repaired case while allowing only extra non-semantic metadata.",
        },
        {
            "id": "X157-F4",
            "severity": "major",
            "blocking": True,
            "likelihood": "certain",
            "scope": "X153 embedded-check validation",
            "finding": "X153 accepts a coherently wrong grid-cell check, an appended fabricated passing check, and a ratio-check detail that claims WSA.",
            "evidence": {
                "mutations": [
                    "grid_cell_count_coherent_wrong",
                    "fabricated_passing_check",
                    "ratio_check_detail_claims_wsa",
                ],
                "n_false_accept": 3,
            },
            "remediation": "Authenticate the canonical check-name set and compare all known check fields; reject duplicate, missing, or fabricated checks.",
        },
        {
            "id": "X157-F5",
            "severity": "info",
            "blocking": False,
            "likelihood": "certain",
            "scope": "X153 physical coefficient migration",
            "finding": "The underlying four-case physical coefficient migration remains reproducible from archived raw forces within floating-point roundoff.",
            "evidence": {
                "n_cases": recompute["n_cases"],
                "max_physical_coefficient_relative_difference": recompute[
                    "max_physical_coefficient_relative_difference"
                ],
            },
            "remediation": "Retain the force-invariance regression tests and replace the fail-open semantic gate with the X157 reference gate.",
        },
    ]
    source_files = {
        rel.as_posix(): _sha256_file(REPO_ROOT / rel)
        for rel in (
            x153.CASE_REL,
            x153.X48_REL,
            x153.X152_SNAPSHOT_REL,
            Path("tools/suboff_accuracy/x153_audit_x152.py"),
            Path("tools/suboff_accuracy/x153_test_audit_x152.py"),
            Path("docs/suboff_accuracy/X153_x152_strict_gate_audit.json"),
            Path("docs/suboff_accuracy/X153_x152_strict_gate_audit.md"),
            PREREG_REL,
            Path("tools/suboff_accuracy/x157_x153_strict_gate_audit.py"),
            Path("tools/suboff_accuracy/x157_test_x153_strict_gate_audit.py"),
        )
    }
    return {
        "schema": SCHEMA,
        "target": {
            "commit": TARGET_COMMIT,
            "artifact_sha256": TARGET_HASHES,
            "prereg_sha256": source_files[PREREG_REL.as_posix()],
        },
        "reference": reference,
        "summary": {
            "n_cases": recompute["n_cases"],
            "n_source_hash_matches": recompute["n_source_hash_matches"],
            "n_strict_repaired_valid": recompute["n_strict_repaired_valid"],
            "max_physical_coefficient_relative_difference": recompute[
                "max_physical_coefficient_relative_difference"
            ],
            "n_mutations": mutation_suite["n_mutations"],
            "n_x153_false_accept": mutation_suite["n_x153_false_accept"],
            "n_x153_correct_rejection": mutation_suite["n_x153_correct_rejection"],
            "n_x153_uncaught_crash": mutation_suite["n_x153_uncaught_crash"],
            "n_x157_strict_rejected": mutation_suite["n_x157_strict_rejected"],
            "n_legal_controls": legal_controls["n_controls"],
            "n_x157_legal_controls_accepted": legal_controls["n_x157_accepted"],
        },
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
            "stationarity_assessed": False,
            "physical_accuracy_claim": False,
        },
        "independent_recompute": recompute,
        "mutation_suite": mutation_suite,
        "legal_controls": legal_controls,
        "findings": findings,
        "overstated_claims": [
            "X153's 24/24 rejection of the X152 mutation list does not establish strictness outside that list.",
            "The X157 reference gate is an audit implementation and remains pending independent review; it is not proof of engineering usability.",
            "No physical C_T accuracy, stationarity, or experimental-error claim is made by this static audit.",
        ],
        "checks_not_run": [
            "No flow-solver step or new force history was produced.",
            "Stationarity and the frozen three-part statistical gate were not assessed.",
            "No physical C_T error against the SUBOFF experiment was evaluated.",
            "No different-model or human review was performed; the reviewer shares the author's model family.",
            "No concurrency, permissions, rollback, or resource-exhaustion test was performed.",
            "The original text force files are not present in this repository snapshot; source hashes are compared between archived transcriptions.",
        ],
        "disposition": "request_changes",
        "source_files": source_files,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    reference = payload["reference"]
    recompute = payload["independent_recompute"]
    mutations = payload["mutation_suite"]
    controls = payload["legal_controls"]
    lines = [
        "# X157 — adversarial audit of the X153 analytic-basis strict gate",
        "",
        "## Scope, identity, and independence",
        "",
        f"Target commit: `{payload['target']['commit']}`.",
        "The review reconstructs the X153 acceptance path from source and archived raw forces, then executes predeclared semantic mutations. The reviewer shares the author's model family; independence is limited to separate implementation and raw-artifact replay.",
        "",
        "No solver or remote job is used. This is a static correctness and evidence-contract audit, not a stationarity or physical-accuracy result.",
        "",
        "## Reference basis",
        "",
        f"- Frozen WSA-basis reference: `{reference['ct_ref_wsa']:.17g}`.",
        f"- Analytic bare-hull area: `{reference['analytic_area_m2']:.17g}` m².",
        f"- Converted analytic-basis reference: `{reference['ct_ref_analytic']:.17g}`.",
        f"- Conversion factor `S_WSA/S_analytic`: `{reference['reference_conversion_factor']:.17g}`.",
        "",
        "## Independent four-case recomputation",
        "",
        "| case | source hashes | strict repair valid | max physical coefficient rel. err. |",
        "|---|---:|---:|---:|",
    ]
    for row in recompute["cases"]:
        lines.append(
            f"| {row['name']} | {row['source_hash_match']} | {row['strict_repaired_case_valid']} | "
            f"{row['max_physical_coefficient_relative_difference']:.3e} |"
        )
    lines.extend(
        [
            "",
            f"- Source-hash matches: **{summary['n_source_hash_matches']}/{summary['n_cases']}**.",
            f"- Maximum physical-coefficient relative difference: **{summary['max_physical_coefficient_relative_difference']:.3e}**.",
            "",
            "## Predeclared mutation replay",
            "",
            f"- X153 false accepts: **{summary['n_x153_false_accept']}/{summary['n_mutations']}**.",
            f"- X153 correct rejections: **{summary['n_x153_correct_rejection']}/{summary['n_mutations']}**.",
            f"- X153 uncaught crashes: **{summary['n_x153_uncaught_crash']}/{summary['n_mutations']}**.",
            f"- X157 strict rejections: **{summary['n_x157_strict_rejected']}/{summary['n_mutations']}**.",
            f"- X157 legal controls accepted: **{summary['n_x157_legal_controls_accepted']}/{summary['n_legal_controls']}**.",
            "",
            "| mutation | X153 outcome | X157 strict rejected |",
            "|---|---|---:|",
        ]
    )
    for row in mutations["mutations"]:
        lines.append(f"| {row['name']} | {row['x153_outcome']} | {row['x157_strict_rejected']} |")
    lines.extend(["", "## Legal controls", "", "| control | X153 outcome | X157 accepted |", "|---|---|---:|"])
    for row in controls["controls"]:
        lines.append(f"| {row['name']} | {row['x153_outcome']} | {row['x157_strict_accepted']} |")
    lines.extend(["", "## Severity-ranked findings", ""])
    for finding in payload["findings"]:
        lines.extend([f"### {finding['id']} — {finding['severity']}", "", finding["finding"], "", f"Remediation: {finding['remediation']}", ""])
    lines.extend(["## Overstated claims", ""])
    lines.extend(f"- {item}" for item in payload["overstated_claims"])
    lines.extend(["", "## Error judgment", ""])
    lines.append(
        "The physical coefficient migration is reproduced within floating-point roundoff. "
        "The blocking defects are in the X153 semantic gate: all 14 predeclared invalid mutations are accepted. "
        "Physical C_T error versus the experiment is not evaluated, so the <3% accuracy question is not applicable."
    )
    lines.extend(["", "## Limitations and checks not run", ""])
    lines.extend(f"- {item}" for item in payload["checks_not_run"])
    lines.extend(["", "## Disposition", "", "**Request changes** to the X153 strict gate. Status: **待独立复核**.", ""])
    return "\n".join(lines)


def write_evidence(payload: dict[str, Any], out: Path, md_out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_out.write_text(render_markdown(payload), encoding="utf-8")


def check_evidence(out: Path = DEFAULT_OUT, md_out: Path = DEFAULT_MD_OUT) -> bool:
    try:
        stored = x153.load_json(out)
        expected = build_payload()
        return stored == expected and md_out.read_text(encoding="utf-8") == render_markdown(expected)
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recompute and compare committed evidence")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    args = parser.parse_args(argv)
    if args.check:
        if not check_evidence(args.out, args.md_out):
            print("CHECK FAIL")
            return 1
        print("CHECK PASS")
        return 0
    payload = build_payload()
    write_evidence(payload, args.out, args.md_out)
    print(json.dumps(payload["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
