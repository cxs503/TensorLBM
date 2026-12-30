"""X153 adversarial audit of the X150 wetted-area migration.

The audit independently checks the migrated X48 artifacts against the frozen
geometry area, refreshes the embedded normalization checks, and exercises a
strict reference gate with predeclared mutations.  It runs no flow solver and
makes no stationarity or physical-accuracy claim.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tools.suboff_accuracy import x150_x55_normalization_repair as x150

SCHEMA = "suboff-accuracy/x153-x150-adversarial-audit/v1"
TARGET_COMMIT = "61affcee3cb97842a10d1cc96b3e7d444696ab11"
BASE_COMMIT = "d51a3440cc74370d891c6f5cc73a48681192f9c6"
X150_REL = Path("docs/suboff_accuracy/X150_x55_normalization_repair.json")
X150_MD_REL = Path("docs/suboff_accuracy/X150_x55_normalization_repair.md")
X48_REL = Path("docs/suboff_accuracy/X48_fast_force_ct.json")
X01_REL = Path("docs/suboff_accuracy/X01_geometry_fidelity.json")
X150_SCRIPT_REL = Path("tools/suboff_accuracy/x150_x55_normalization_repair.py")
X150_TEST_REL = Path("tools/suboff_accuracy/x150_test_x55_normalization_repair.py")
PREREG_REL = Path("docs/suboff_accuracy/X153_prereg.json")
DEFAULT_OUT = REPO_ROOT / "docs/suboff_accuracy/X153_x150_adversarial_audit.json"
DEFAULT_MD_OUT = REPO_ROOT / "docs/suboff_accuracy/X153_x150_adversarial_audit.md"
TOL = 1.0e-12
AREA_TOL = 1.0e-8
CORRECTION_TOL = 1.0e-6
NORMALIZATION_DEFINITION = "100*(S_piDL/S_analytic - 1)"
MUTATIONS = (
    "stale_check_actual",
    "stale_check_expected",
    "stale_summary_error",
    "missing_area_correction_field",
    "wrong_area_correction_field",
    "ambiguous_normalization_field",
    "wrong_normalization_definition",
    "ct_ref_mismatch",
    "ct_ref_null",
    "ct_ref_string",
    "analytic_area_mismatch",
    "force_series_mismatch",
)


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is not allowed: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key is not allowed: {key}")
        result[key] = value
    return result


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _number(name: str, value: Any, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a JSON number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if positive and result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _relative_error(actual: float, expected: float) -> float:
    if expected == 0.0:
        return 0.0 if actual == 0.0 else math.inf
    return abs(actual - expected) / abs(expected)


def _require_close(name: str, actual: float, expected: float, tolerance: float = TOL) -> float:
    error = _relative_error(actual, expected)
    if error > tolerance:
        raise ValueError(f"{name} relative error {error:.17g} exceeds {tolerance:.17g}")
    return error


def _check_named(case: dict[str, Any], name: str) -> dict[str, Any]:
    for item in case.get("checks", []):
        if isinstance(item, dict) and item.get("name") == name:
            return item
    raise ValueError(f"{case.get('name')}: missing embedded check {name}")


def _case_length(name: str) -> float:
    prefix, separator, _ = name.partition("_")
    if separator != "_" or not prefix.startswith("L") or not prefix[1:].isdigit():
        raise ValueError(f"cannot parse case length: {name!r}")
    length = float(prefix[1:])
    if length <= 0.0:
        raise ValueError("case length must be positive")
    return length


def _expected_areas(case: dict[str, Any], reference: dict[str, Any], analytic_area_m2: float) -> tuple[float, float, float]:
    length = _case_length(str(case["name"]))
    scale2 = (length / _number("reference.length_m", reference["length_m"], positive=True)) ** 2
    wsa = _number("reference.wsa_m2", reference["wsa_m2"], positive=True) * scale2
    analytic = _number("analytic_area_m2", analytic_area_m2, positive=True) * scale2
    return length, wsa, analytic


def _independent_force_error(case: dict[str, Any]) -> float:
    coeff = case["coefficients"]
    q = _number("dynamic_pressure", coeff["dynamic_pressure"], positive=True)
    area = _number("area_analytic_lu2", coeff["area_analytic_lu2"], positive=True)
    errors: list[float] = []
    for row, ct in zip(case["inputs"]["raw_fx"], coeff["ct_series"], strict=True):
        fx = _number("raw_fx.fx", row["fx"])
        ct_value = _number("ct_series", ct)
        errors.append(_relative_error(ct_value * q * area, fx))
    return max(errors, default=0.0)


def audit_target() -> dict[str, Any]:
    evidence = load_json(REPO_ROOT / X150_REL)
    original = load_json(REPO_ROOT / X48_REL)
    geometry = load_json(REPO_ROOT / X01_REL)
    reference = {
        "length_m": evidence["reference"]["length_m"],
        "wsa_m2": evidence["reference"]["wsa_m2"],
        "ct_ref": evidence["reference"]["ct_ref"],
    }
    analytic_area_m2 = _number(
        "X01 analytic area", geometry["analytic"]["physical"]["area_gauss_m2"], positive=True
    )
    x150_area_m2 = _number(
        "X150 analytic area",
        evidence["reference"]["analytic_area"]["analytic_richardson_m2"],
        positive=True,
    )
    area_crosscheck = _relative_error(x150_area_m2, analytic_area_m2)
    if area_crosscheck > AREA_TOL:
        raise ValueError(f"independent area cross-check failed: {area_crosscheck:.17g}")

    originals = {str(case["name"]): case for case in original["cases"]}
    rows: list[dict[str, Any]] = []
    for migrated in evidence["cases"]:
        name = str(migrated["name"])
        if name not in originals:
            raise ValueError(f"migrated case has no X48 original: {name}")
        length, expected_wsa, expected_analytic = _expected_areas(migrated, reference, analytic_area_m2)
        coeff = migrated["coefficients"]
        embedded = _check_named(migrated, "ct_over_cd_equals_area_ratio")
        new_ratio = _number("ct_over_cd_measured", coeff["ct_over_cd_measured"], positive=True)
        new_expected_ratio = _number(
            "area_ratio_pi_dl_over_analytic", coeff["area_ratio_pi_dl_over_analytic"], positive=True
        )
        stale_relative_difference = _relative_error(
            _number("embedded.expected", embedded["expected"], positive=True), new_expected_ratio
        )
        independent_correction_pct = 100.0 * (expected_wsa / expected_analytic - 1.0)
        reported_correction_pct = _number(
            "X150 reported correction", evidence["summary"]["ct_correction_increase_pct_max"]
        )
        ambiguous_field_pct = _number("normalization_increase_pct", coeff["normalization_increase_pct"])
        recorded_ct_ref = coeff.get("ct_ref")
        try:
            recorded_ct_ref_value = _number("ct_ref", recorded_ct_ref, positive=True)
            ct_ref_matches = _relative_error(recorded_ct_ref_value, reference["ct_ref"]) <= TOL
        except ValueError:
            ct_ref_matches = False
        rows.append(
            {
                "name": name,
                "hull_length_lu": length,
                "expected_wsa_lu2": expected_wsa,
                "expected_analytic_lu2": expected_analytic,
                "embedded_check_expected": embedded["expected"],
                "new_area_ratio": new_expected_ratio,
                "new_measured_ratio": new_ratio,
                "stale_check_relative_difference": stale_relative_difference,
                "stale_summary_error": migrated["summary"]["ct_over_cd_scaled_error"],
                "recomputed_summary_error": _relative_error(new_ratio, new_expected_ratio),
                "normalization_increase_pct": ambiguous_field_pct,
                "independent_area_correction_increase_pct": independent_correction_pct,
                "x150_reported_correction_increase_pct": reported_correction_pct,
                "correction_crosscheck_relative_difference": _relative_error(
                    independent_correction_pct, reported_correction_pct
                ),
                "ambiguous_field_ratio": ambiguous_field_pct / reported_correction_pct,
                "ambiguous_field_delta_percentage_points": ambiguous_field_pct - reported_correction_pct,
                "ct_ref": recorded_ct_ref,
                "ct_ref_matches_reference": ct_ref_matches,
                "independent_force_relative_error": _independent_force_error(migrated),
            }
        )

    modified = x150.modified_sources(REPO_ROOT)
    modified_x48 = modified[x150.X48_SOURCE_REL.as_posix()]
    patch_label_mismatch = (
        "πDL→WSA increase (%)" in modified_x48
        and "area_ratio_pi_dl_over_analytic" in modified_x48
    )
    patch_has_explicit_definition = "normalization_increase_definition" in modified_x48

    ct_ref_mutations: list[dict[str, Any]] = []
    first_original = copy.deepcopy(original["cases"][0])
    for label, value in (("mismatch", 0.123), ("null", None), ("string", "0.003142")):
        case = copy.deepcopy(first_original)
        case["coefficients"]["ct_ref"] = value
        try:
            x150.migrate_case(case, reference, x150_area_m2)
            accepted = True
            error = None
        except (TypeError, ValueError, KeyError) as exc:
            accepted = False
            error = f"{type(exc).__name__}: {exc}"
        ct_ref_mutations.append({"mutation": label, "value": value, "accepted": accepted, "error": error})

    test_text = (REPO_ROOT / X150_TEST_REL).read_text(encoding="utf-8")
    return {
        "target_commit": TARGET_COMMIT,
        "base_commit": BASE_COMMIT,
        "target_check_evidence_pass": x150.check_evidence(),
        "target_repair_proposal_valid": evidence["summary"]["repair_proposal_valid"],
        "independent_area_m2": analytic_area_m2,
        "x150_area_m2": x150_area_m2,
        "area_crosscheck_relative_difference": area_crosscheck,
        "cases": rows,
        "stale_check_cases": sum(row["stale_check_relative_difference"] > TOL for row in rows),
        "ambiguous_field_cases": sum(row["ambiguous_field_ratio"] > 1.01 for row in rows),
        "ct_ref_mutations_accepted": sum(item["accepted"] for item in ct_ref_mutations),
        "ct_ref_mutations": ct_ref_mutations,
        "patch_label_mismatch": patch_label_mismatch,
        "patch_has_explicit_normalization_definition": patch_has_explicit_definition,
        "x150_test_blind_spots": {
            "asserts_embedded_check_refresh": "ct_over_cd_equals_area_ratio" in test_text,
            "asserts_area_correction_field": "ct_area_correction_increase_pct" in test_text,
            "asserts_ct_ref_validation": "ct_ref" in test_text,
        },
    }


def strict_validate_case(
    original: dict[str, Any],
    migrated: dict[str, Any],
    reference: dict[str, Any],
    analytic_area_m2: float,
) -> list[str]:
    """Return all contract violations for one migrated case."""

    errors: list[str] = []
    name = str(migrated.get("name", ""))
    if name != str(original.get("name", "")):
        errors.append("case name mismatch")
    try:
        length, expected_wsa, expected_analytic = _expected_areas(migrated, reference, analytic_area_m2)
    except (KeyError, TypeError, ValueError) as exc:
        return [f"invalid case geometry: {exc}"]

    original_coeff = original["coefficients"]
    coeff = migrated["coefficients"]
    original_label = str(original_coeff.get("ct_normalization", "")).lower()
    migrated_label = str(coeff.get("ct_normalization", "")).lower()
    if "s_wsa" not in original_label or "experimental" not in original_label:
        errors.append("original case is not explicitly experimental-WSA normalized")
    if "s_analytic" not in migrated_label or "s_wsa" in migrated_label:
        errors.append("migrated case label is not unambiguously analytic-area normalized")

    reference_ct = _number("reference.ct_ref", reference["ct_ref"], positive=True)
    for side, document in (("original", original_coeff), ("migrated", coeff)):
        try:
            value = _number(f"{side}.ct_ref", document.get("ct_ref"), positive=True)
            _require_close(f"{side}.ct_ref", value, reference_ct)
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(str(exc))

    q = area_wsa = area_analytic = area_pi_dl = measured_ratio = expected_ratio = None
    try:
        q = _number("dynamic_pressure", coeff["dynamic_pressure"], positive=True)
        area_wsa = _number("area_wsa_lu2", coeff["area_wsa_lu2"], positive=True)
        area_analytic = _number("area_analytic_lu2", coeff["area_analytic_lu2"], positive=True)
        area_pi_dl = _number("area_pi_dl_lu2", coeff["area_pi_dl_lu2"], positive=True)
        _require_close("area_wsa_lu2", area_wsa, expected_wsa)
        _require_close("area_analytic_lu2", area_analytic, expected_analytic, AREA_TOL)
        expected_ratio = area_pi_dl / area_analytic
        measured_ratio = _number("ct_over_cd_measured", coeff["ct_over_cd_measured"], positive=True)
        _require_close("ct_over_cd_measured", measured_ratio, expected_ratio)
        _require_close(
            "area_ratio_pi_dl_over_analytic",
            _number("area_ratio_pi_dl_over_analytic", coeff["area_ratio_pi_dl_over_analytic"], positive=True),
            expected_ratio,
        )
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(str(exc))

    if q is not None and area_wsa is not None and area_analytic is not None:
        try:
            original_q = _number("original.dynamic_pressure", original_coeff["dynamic_pressure"], positive=True)
            original_wsa = _number("original.area_wsa_lu2", original_coeff["area_wsa_lu2"], positive=True)
            _require_close("dynamic_pressure", q, original_q)
            _require_close("original WSA", original_wsa, area_wsa)
            raw_rows = original["inputs"]["raw_fx"]
            old_ct = original_coeff["ct_series"]
            new_ct = coeff["ct_series"]
            if len(raw_rows) != len(old_ct) or len(raw_rows) != len(new_ct):
                errors.append("force history length mismatch")
            else:
                for index, (row, old_value, new_value) in enumerate(zip(raw_rows, old_ct, new_ct, strict=True)):
                    fx = _number(f"raw_fx[{index}].fx", row["fx"])
                    old_ct_value = _number(f"old_ct[{index}]", old_value)
                    new_ct_value = _number(f"new_ct[{index}]", new_value)
                    _require_close(f"old force[{index}]", old_ct_value * original_q * original_wsa, fx)
                    _require_close(f"new force[{index}]", new_ct_value * q * area_analytic, fx)
                    _require_close(
                        f"conversion[{index}]", new_ct_value, old_ct_value * original_wsa / area_analytic
                    )
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(str(exc))

    if expected_ratio is None or measured_ratio is None:
        errors.append("cannot validate embedded check without a valid area ratio")
    else:
        try:
            embedded = _check_named(migrated, "ct_over_cd_equals_area_ratio")
            if embedded.get("pass") is not True:
                errors.append("embedded ct_over_cd check is not passing")
            _require_close("embedded check actual", _number("embedded.actual", embedded["actual"], positive=True), expected_ratio)
            _require_close("embedded check expected", _number("embedded.expected", embedded["expected"], positive=True), expected_ratio)
            summary_error = _number("summary.ct_over_cd_scaled_error", migrated["summary"]["ct_over_cd_scaled_error"])
            _require_close("summary.ct_over_cd_scaled_error", summary_error, _relative_error(measured_ratio, expected_ratio))
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(str(exc))

    try:
        correction = _number("ct_area_correction_increase_pct", coeff.get("ct_area_correction_increase_pct"))
        expected_correction = 100.0 * (expected_wsa / expected_analytic - 1.0)
        _require_close("ct_area_correction_increase_pct", correction, expected_correction, CORRECTION_TOL)
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(str(exc))

    if "normalization_increase_pct" in coeff:
        definition = coeff.get("normalization_increase_definition")
        if definition != NORMALIZATION_DEFINITION:
            errors.append("normalization_increase_pct lacks the required explicit definition")
        else:
            try:
                value = _number("normalization_increase_pct", coeff["normalization_increase_pct"])
                if area_pi_dl is None or area_analytic is None:
                    raise ValueError("cannot validate normalization field without valid areas")
                expected_value = 100.0 * (area_pi_dl / area_analytic - 1.0)
                _require_close("normalization_increase_pct", value, expected_value)
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(str(exc))

    return errors


def make_repaired_control(
    migrated: dict[str, Any], reference: dict[str, Any], analytic_area_m2: float
) -> dict[str, Any]:
    """Build a legitimate gate control by refreshing only metadata/checks."""

    control = copy.deepcopy(migrated)
    coeff = control["coefficients"]
    _, expected_wsa, _ = _expected_areas(control, reference, analytic_area_m2)
    recorded_analytic = _number("area_analytic_lu2", coeff["area_analytic_lu2"], positive=True)
    recorded_wsa = _number("area_wsa_lu2", coeff["area_wsa_lu2"], positive=True)
    ratio = _number("area_pi_dl_lu2", coeff["area_pi_dl_lu2"], positive=True) / recorded_analytic
    embedded = _check_named(control, "ct_over_cd_equals_area_ratio")
    embedded["actual"] = ratio
    embedded["expected"] = ratio
    embedded["pass"] = True
    embedded["detail"] = "scaled_error=0; refreshed for analytic-area normalization"
    control["summary"]["ct_over_cd_scaled_error"] = _relative_error(
        _number("ct_over_cd_measured", coeff["ct_over_cd_measured"], positive=True), ratio
    )
    coeff["ct_area_correction_increase_pct"] = 100.0 * (recorded_wsa / recorded_analytic - 1.0)
    coeff["normalization_increase_definition"] = NORMALIZATION_DEFINITION
    coeff["ct_ref"] = reference["ct_ref"]
    return control


def mutate_control(control: dict[str, Any], mutation: str) -> dict[str, Any]:
    mutated = copy.deepcopy(control)
    coeff = mutated["coefficients"]
    embedded = _check_named(mutated, "ct_over_cd_equals_area_ratio")
    if mutation == "stale_check_actual":
        embedded["actual"] *= 1.01
    elif mutation == "stale_check_expected":
        embedded["expected"] *= 1.01
    elif mutation == "stale_summary_error":
        mutated["summary"]["ct_over_cd_scaled_error"] = 1.0e-3
    elif mutation == "missing_area_correction_field":
        coeff.pop("ct_area_correction_increase_pct")
    elif mutation == "wrong_area_correction_field":
        coeff["ct_area_correction_increase_pct"] += 1.0
    elif mutation == "ambiguous_normalization_field":
        coeff.pop("normalization_increase_definition")
    elif mutation == "wrong_normalization_definition":
        coeff["normalization_increase_definition"] = "100*(S_piDL/S_WSA - 1)"
    elif mutation == "ct_ref_mismatch":
        coeff["ct_ref"] = 0.123
    elif mutation == "ct_ref_null":
        coeff["ct_ref"] = None
    elif mutation == "ct_ref_string":
        coeff["ct_ref"] = "0.003142"
    elif mutation == "analytic_area_mismatch":
        coeff["area_analytic_lu2"] *= 1.01
    elif mutation == "force_series_mismatch":
        coeff["ct_series"][0] *= 1.01
    else:
        raise ValueError(f"unknown mutation: {mutation}")
    return mutated


def build_payload() -> dict[str, Any]:
    target = audit_target()
    evidence = load_json(REPO_ROOT / X150_REL)
    original = load_json(REPO_ROOT / X48_REL)
    reference = {
        "length_m": evidence["reference"]["length_m"],
        "wsa_m2": evidence["reference"]["wsa_m2"],
        "ct_ref": evidence["reference"]["ct_ref"],
    }
    analytic_area_m2 = target["independent_area_m2"]
    originals = {str(case["name"]): case for case in original["cases"]}
    controls = [make_repaired_control(case, reference, analytic_area_m2) for case in evidence["cases"]]
    control_results = []
    for control in controls:
        errors = strict_validate_case(originals[str(control["name"])], control, reference, analytic_area_m2)
        control_results.append({"name": control["name"], "accepted": not errors, "errors": errors})

    base_control = controls[0]
    mutation_results = []
    for mutation in MUTATIONS:
        mutated = mutate_control(base_control, mutation)
        errors = strict_validate_case(originals[str(base_control["name"])], mutated, reference, analytic_area_m2)
        mutation_results.append({"mutation": mutation, "rejected": bool(errors), "errors": errors})

    target_strict_errors = {}
    for case in evidence["cases"]:
        errors = strict_validate_case(originals[str(case["name"])], case, reference, analytic_area_m2)
        target_strict_errors[str(case["name"])] = errors

    max_stale = max(row["stale_check_relative_difference"] for row in target["cases"])
    max_force_error = max(row["independent_force_relative_error"] for row in target["cases"])
    ambiguous_ratios = [row["ambiguous_field_ratio"] for row in target["cases"]]
    summary = {
        "n_cases": len(target["cases"]),
        "stale_check_cases": target["stale_check_cases"],
        "max_stale_check_relative_difference": max_stale,
        "ambiguous_field_cases": target["ambiguous_field_cases"],
        "ambiguous_field_ratio_min": min(ambiguous_ratios),
        "ambiguous_field_ratio_max": max(ambiguous_ratios),
        "ct_ref_mutations_accepted": target["ct_ref_mutations_accepted"],
        "ct_ref_mutations_total": len(target["ct_ref_mutations"]),
        "patch_label_mismatch": target["patch_label_mismatch"],
        "target_checker_false_accept": target["target_check_evidence_pass"],
        "strict_target_cases_rejected": sum(bool(errors) for errors in target_strict_errors.values()),
        "strict_mutations_rejected": sum(item["rejected"] for item in mutation_results),
        "strict_mutations_total": len(mutation_results),
        "strict_controls_accepted": sum(item["accepted"] for item in control_results),
        "strict_controls_total": len(control_results),
        "independent_force_max_relative_error": max_force_error,
        "area_crosscheck_relative_difference": target["area_crosscheck_relative_difference"],
        "audit_complete": True,
        "disposition": "request_changes_to_x150",
    }
    source_files = {
        rel.as_posix(): _sha256(REPO_ROOT / rel)
        for rel in (
            X150_REL,
            X150_MD_REL,
            X48_REL,
            X01_REL,
            X150_SCRIPT_REL,
            X150_TEST_REL,
            PREREG_REL,
        )
    }
    return {
        "schema": SCHEMA,
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
            "stationarity_assessed": False,
            "physical_accuracy_claim": False,
        },
        "reviewed_commit": TARGET_COMMIT,
        "base_commit": BASE_COMMIT,
        "independence_limitations": [
            "Same executor and working-tree context as the reviewed implementation; no second-model or human review.",
            "The audit recomputes normalization algebra but does not rerun the flow solver.",
            "Synthetic mutations test the evidence contract only and are not physical results.",
        ],
        "predeclared_contract": {
            "tolerance": TOL,
            "area_tolerance": AREA_TOL,
            "correction_tolerance": CORRECTION_TOL,
            "normalization_definition": NORMALIZATION_DEFINITION,
            "mutations": list(MUTATIONS),
            "controls": "four real X150 cases with only stale metadata/checks refreshed",
        },
        "target": target,
        "target_strict_errors": target_strict_errors,
        "mutation_results": mutation_results,
        "control_results": control_results,
        "summary": summary,
        "findings": [
            {
                "id": "X153-F1",
                "severity": "major",
                "likelihood": "certain",
                "scope": "4/4 migrated cases",
                "finding": "Embedded ct_over_cd checks and summary remain on the old WSA ratio after coefficients move to the analytic area.",
                "evidence": f"max relative difference {max_stale:.17g}",
                "remediation": "Refresh embedded check actual/expected and summary error from the migrated coefficients before emitting evidence.",
            },
            {
                "id": "X153-F2",
                "severity": "major",
                "likelihood": "certain",
                "scope": "4/4 migrated cases and the proposed X48 patch",
                "finding": "normalization_increase_pct is 16.092793% while the WSA-to-analytic correction is 0.107573%; the patch also retains a πDL→WSA table label for an analytic ratio.",
                "evidence": f"field/correction ratio {max(ambiguous_ratios):.17g}",
                "remediation": "Add ct_area_correction_increase_pct and rename or explicitly define the πDL/analytic ratio field; update the table label.",
            },
            {
                "id": "X153-F3",
                "severity": "major",
                "likelihood": "certain",
                "scope": "reference provenance for every migrated case",
                "finding": "migrate_case accepts mismatched, null, and string per-case ct_ref values and propagates them unchanged.",
                "evidence": f"{target['ct_ref_mutations_accepted']}/{len(target['ct_ref_mutations'])} mutations accepted",
                "remediation": "Require a finite positive per-case ct_ref equal to the frozen reference within 1e-12 before migration.",
            },
            {
                "id": "X153-F4",
                "severity": "info",
                "likelihood": "certain",
                "scope": "X150 evidence gate",
                "finding": "X150 check_evidence returns true and repair_proposal_valid remains true despite F1-F3.",
                "evidence": "target_check_evidence_pass=true; strict gate rejects 4/4 target cases",
                "remediation": "Extend the gate to validate semantic consistency, not only deterministic equality with regenerated output.",
            },
        ],
        "checks_not_run": [
            "No flow-solver step, new force history, stationarity assessment, or physical C_T comparison.",
            "No remote compute or GPU job.",
            "No second-model or human independent review.",
            "No application of the X150 patch to the production source tree.",
        ],
        "overstated_claims": [
            "X150's force-invariance claim is supported, but its repair_proposal_valid flag does not cover embedded-check freshness, field semantics, or ct_ref provenance.",
            "This audit does not establish physical SUBOFF accuracy or engineering usability.",
        ],
        "source_files": source_files,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    target = payload["target"]
    lines = [
        "# X153 — adversarial audit of the X150 wetted-area migration",
        "",
        "## Scope and independence",
        "",
        f"Reviewed commit: `{payload['reviewed_commit']}`. The audit is read-only, runs no solver, and makes no stationarity or physical-accuracy claim.",
        "",
        "The executor shares the same working-tree context as X150; no second-model or human review was performed. Synthetic mutations test the evidence contract only.",
        "",
        "## Method and predeclared gates",
        "",
        f"- Independent area reference: X01 Gauss area **{target['independent_area_m2']:.15g} m²**; X150 Richardson area **{target['x150_area_m2']:.15g} m²**; relative difference **{target['area_crosscheck_relative_difference']:.3e}**.",
        f"- Embedded checks must match the migrated analytic-area ratio within **{payload['predeclared_contract']['tolerance']:.1e}**.",
        f"- `normalization_increase_pct` must be removed or explicitly defined as `{payload['predeclared_contract']['normalization_definition']}`; `ct_area_correction_increase_pct` must equal the WSA-to-analytic correction.",
        "- Per-case `ct_ref` must be finite, positive, and equal to the reference within `1e-12`.",
        "",
        "## Results",
        "",
        "| case | stale check rel. diff. | field (%) | true correction (%) | field/correction | force rel. err. |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in target["cases"]:
        lines.append(
            f"| {row['name']} | {row['stale_check_relative_difference']:.3e} | "
            f"{row['normalization_increase_pct']:.9f} | {row['x150_reported_correction_increase_pct']:.9f} | "
            f"{row['ambiguous_field_ratio']:.6f}× | {row['independent_force_relative_error']:.3e} |"
        )
    lines.extend(
        [
            "",
            f"- X150 `check_evidence`: **{target['target_check_evidence_pass']}**; `repair_proposal_valid`: **{target['target_repair_proposal_valid']}**.",
            f"- Stale embedded checks: **{summary['stale_check_cases']}/{summary['n_cases']}**; maximum relative difference **{summary['max_stale_check_relative_difference']:.17g}**.",
            f"- Ambiguous normalization field: **{summary['ambiguous_field_cases']}/{summary['n_cases']}**; ratio **{summary['ambiguous_field_ratio_min']:.6f}×–{summary['ambiguous_field_ratio_max']:.6f}×**.",
            f"- Invalid `ct_ref` accepted by `migrate_case`: **{summary['ct_ref_mutations_accepted']}/{summary['ct_ref_mutations_total']}**.",
            f"- Proposed patch retains a WSA table label for an analytic ratio: **{summary['patch_label_mismatch']}**.",
            f"- Strict gate rejects target cases **{summary['strict_target_cases_rejected']}/{summary['n_cases']}**, mutations **{summary['strict_mutations_rejected']}/{summary['strict_mutations_total']}**, and accepts repaired controls **{summary['strict_controls_accepted']}/{summary['strict_controls_total']}**.",
            f"- Independent force invariance maximum relative error: **{summary['independent_force_max_relative_error']:.3e}**.",
            "",
            "## Severity-ranked findings",
            "",
        ]
    )
    for finding in payload["findings"]:
        lines.append(
            f"- **{finding['id']} / {finding['severity']} / {finding['likelihood']}** — {finding['finding']} "
            f"Evidence: {finding['evidence']} Remediation: {finding['remediation']}"
        )
    lines.extend(["", "## Reproduction", "", "```bash", "PYTHONPATH=$PWD/src:$PWD python3 tools/suboff_accuracy/x153_x150_adversarial_audit.py", "PYTHONPATH=$PWD/src:$PWD python3 tools/suboff_accuracy/x153_x150_adversarial_audit.py --check", "PYTHONPATH=$PWD/src:$PWD python3 tools/suboff_accuracy/x153_x150_adversarial_audit.py --check-evidence", "PYTHONPATH=$PWD/src:$PWD pytest -q tools/suboff_accuracy/x153_test_x150_adversarial_audit.py", "```", "", "`--check` intentionally returns rc=1 for the defective X150 evidence; `--check-evidence` returns rc=0 when this audit artifact reproduces.", "", "## Checks not run and overstated claims", ""])
    lines.extend(f"- {item}" for item in payload["checks_not_run"])
    lines.extend(f"- {item}" for item in payload["overstated_claims"])
    lines.extend(["", "## Disposition", "", "**Request changes** to X150. The force-preserving algebra is reproduced, but the emitted evidence is not semantically self-consistent. Status: pending independent review.", ""])
    return "\n".join(lines)


def write_evidence(payload: dict[str, Any], out: Path = DEFAULT_OUT, md_out: Path = DEFAULT_MD_OUT) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_out.write_text(render_markdown(payload), encoding="utf-8")


def check_evidence(out: Path = DEFAULT_OUT, md_out: Path = DEFAULT_MD_OUT) -> bool:
    try:
        stored = load_json(out)
        expected = build_payload()
        return stored == expected and md_out.read_text(encoding="utf-8") == render_markdown(expected)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def check_target() -> tuple[bool, dict[str, Any]]:
    evidence = load_json(REPO_ROOT / X150_REL)
    original = load_json(REPO_ROOT / X48_REL)
    reference = {
        "length_m": evidence["reference"]["length_m"],
        "wsa_m2": evidence["reference"]["wsa_m2"],
        "ct_ref": evidence["reference"]["ct_ref"],
    }
    geometry = load_json(REPO_ROOT / X01_REL)
    analytic_area_m2 = geometry["analytic"]["physical"]["area_gauss_m2"]
    originals = {str(case["name"]): case for case in original["cases"]}
    results = {}
    for case in evidence["cases"]:
        errors = strict_validate_case(originals[str(case["name"])], case, reference, analytic_area_m2)
        results[str(case["name"])] = errors
    return all(not errors for errors in results.values()), results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="strict-check the X150 evidence; rc=1 when defective")
    parser.add_argument("--check-evidence", action="store_true", help="recompute and compare this audit artifact")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    args = parser.parse_args(argv)
    if args.check:
        accepted, results = check_target()
        print(json.dumps({"accepted": accepted, "cases": results}, ensure_ascii=False, sort_keys=True))
        return 0 if accepted else 1
    if args.check_evidence:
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
