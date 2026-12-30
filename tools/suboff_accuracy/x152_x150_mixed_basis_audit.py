"""Adversarial audit of the X150 wetted-area normalization repair.

The audit pins the X150 evidence snapshot, independently converts the frozen
WSA-basis reference to the analytic-area basis, and shows that X150's migrated
anchor-error field mixes the two bases.  It also provides a strict validator
for analytic-basis case artifacts and a predeclared mutation/control suite.

No flow solver is run.  The result is a static correctness audit, not a
stationarity or physical-accuracy claim.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
import types
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np

from tensorlbm.suboff_cad import SuboffConfig, suboff_radius_profile

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "suboff-accuracy/x152-x150-mixed-basis-audit/v1"
TARGET_COMMIT = "ec1555786bf75a95545671999a3b15d2e8aac149"
TARGET_EVIDENCE_SHA256 = "a59372589d0ec3e6fbc36f138805da79c4bdbd8428a66cd0ff26b1b913abdaf8"
TARGET_SOURCE_SHA256 = "fc7998d12b430d2933f02d500f7b7c7caa574b4a3fa58f6422ce27e7d1233289"
TARGET_EVIDENCE_REL = "docs/suboff_accuracy/X150_x55_normalization_repair.json"
TARGET_SOURCE_REL = "tools/suboff_accuracy/x150_x55_normalization_repair.py"
SNAPSHOT_REL = Path("docs/suboff_accuracy/X152_target_X150_evidence.json")
CASE_REL = Path("benchmarks/LBM-SUBOFF-BENCH/case.json")
X48_REL = Path("docs/suboff_accuracy/X48_fast_force_ct.json")
DEFAULT_OUT = REPO_ROOT / "docs/suboff_accuracy/X152_x150_mixed_basis_audit.json"
DEFAULT_MD_OUT = REPO_ROOT / "docs/suboff_accuracy/X152_x150_mixed_basis_audit.md"
TOL = 1.0e-12
DRIFT_TOL_PP = 1.0e-9


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is not allowed: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key is not allowed: {key}")
        result[key] = value
    return result


def load_json_bytes(data: bytes) -> dict[str, Any]:
    value = json.loads(
        data.decode("utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def load_json(path: Path) -> dict[str, Any]:
    return load_json_bytes(path.read_bytes())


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


def _frustum_area(length_m: float, samples: int) -> float:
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


@lru_cache(maxsize=8)
def analytic_area(length_m: float = 4.356, samples: int = 100_001) -> dict[str, float | int]:
    length_m = _number("length_m", length_m, positive=True)
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 16:
        raise ValueError("samples must be an integer >= 16")
    coarse = _frustum_area(length_m, samples)
    fine = _frustum_area(length_m, 2 * samples - 1)
    richardson = (4.0 * fine - coarse) / 3.0
    return {
        "length_m": length_m,
        "samples_coarse": samples,
        "samples_fine": 2 * samples - 1,
        "frustum_coarse_m2": coarse,
        "frustum_fine_m2": fine,
        "analytic_richardson_m2": richardson,
    }


def _git_show(commit: str, rel: str) -> bytes:
    resolved = subprocess.run(
        ["git", "rev-parse", "--verify", f"{commit}^{{commit}}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if resolved.returncode != 0:
        raise ValueError(f"target commit is unavailable: {commit}")
    result = subprocess.run(
        ["git", "show", f"{resolved.stdout.strip()}:{rel}"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise ValueError(f"target path is unavailable: {rel}")
    return result.stdout


def load_target_snapshot() -> tuple[dict[str, Any], dict[str, Any]]:
    data = (REPO_ROOT / SNAPSHOT_REL).read_bytes()
    digest = _sha256_bytes(data)
    if digest != TARGET_EVIDENCE_SHA256:
        raise ValueError(f"target snapshot hash mismatch: {digest}")
    payload = load_json_bytes(data)
    metadata = {
        "commit": TARGET_COMMIT,
        "evidence_path": TARGET_EVIDENCE_REL,
        "evidence_sha256": digest,
        "snapshot_path": SNAPSHOT_REL.as_posix(),
        "source_path": TARGET_SOURCE_REL,
        "source_sha256": TARGET_SOURCE_SHA256,
    }
    return payload, metadata


def _reference_inputs(case_payload: dict[str, Any], x48_payload: dict[str, Any]) -> dict[str, float]:
    conventions = case_payload["reference_recomputation_paths"]["conventions"]
    reference = x48_payload["reference"]
    length_m = _number("length_m", conventions["L_max_m"], positive=True)
    wsa_m2 = _number("wsa_m2", conventions["WSA_m2"], positive=True)
    ct_ref_wsa = _number("ct_ref_wsa", reference["ct_ref"], positive=True)
    _require_close("reference length", length_m, _number("x48.length_m", reference["length_m"], positive=True))
    _require_close("reference WSA", wsa_m2, _number("x48.wsa_m2", reference["wsa_m2"], positive=True))
    area = analytic_area(length_m)
    analytic_area_m2 = float(area["analytic_richardson_m2"])
    ct_ref_analytic = ct_ref_wsa * wsa_m2 / analytic_area_m2
    return {
        "length_m": length_m,
        "wsa_m2": wsa_m2,
        "ct_ref_wsa": ct_ref_wsa,
        "analytic_area_m2": analytic_area_m2,
        "ct_ref_analytic": ct_ref_analytic,
        "reference_conversion_factor": wsa_m2 / analytic_area_m2,
        **{key: float(value) for key, value in area.items()},
    }


def _case_length(name: str) -> float:
    import re

    match = re.fullmatch(r"L(\d+)_(?:uniform|rest)", name)
    if match is None:
        raise ValueError(f"cannot parse hull length from case name: {name!r}")
    return float(match.group(1))


def _expected_areas(name: str, reference: dict[str, float]) -> tuple[float, float, float]:
    length = _case_length(name)
    scale2 = (length / reference["length_m"]) ** 2
    return (
        reference["wsa_m2"] * scale2,
        reference["analytic_area_m2"] * scale2,
        length,
    )


def _tail_force(case: dict[str, Any]) -> float:
    inputs = case["inputs"]
    rows = inputs["raw_fx"]
    tail_rows = inputs["tail_rows"]
    if isinstance(tail_rows, bool) or not isinstance(tail_rows, int) or tail_rows <= 0:
        raise ValueError("tail_rows must be a positive integer")
    if tail_rows > len(rows):
        raise ValueError("tail_rows exceeds history length")
    return sum(_number(f"raw_fx[{i}].fx", row["fx"]) for i, row in enumerate(rows[-tail_rows:], start=len(rows) - tail_rows)) / tail_rows


def analyze_snapshot(
    target: dict[str, Any],
    case_payload: dict[str, Any],
    x48_payload: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    reference = _reference_inputs(case_payload, x48_payload)
    target_reference = target["reference"]
    _require_close("target WSA", _number("target.wsa_m2", target_reference["wsa_m2"], positive=True), reference["wsa_m2"])
    _require_close("target length", _number("target.length_m", target_reference["length_m"], positive=True), reference["length_m"])
    _require_close("target ct_ref", _number("target.ct_ref", target_reference["ct_ref"], positive=True), reference["ct_ref_wsa"])
    _require_close(
        "target analytic area",
        _number("target.analytic_area", target_reference["analytic_area"]["analytic_richardson_m2"], positive=True),
        reference["analytic_area_m2"],
    )

    original_cases = {str(case["name"]): case for case in x48_payload["cases"]}
    target_cases = {str(case["name"]): case for case in target["cases"]}
    if len(original_cases) != 4 or len(target_cases) != 4 or set(original_cases) != set(target_cases):
        raise ValueError("expected the same four X48 cases in current and target evidence")

    rows: list[dict[str, Any]] = []
    for name in sorted(target_cases):
        case = target_cases[name]
        coeff = case["coefficients"]
        expected_wsa, expected_analytic, length = _expected_areas(name, reference)
        recorded_wsa = _number(f"{name}.area_wsa_lu2", coeff.get("area_wsa_lu2"), positive=True)
        recorded_analytic = _number(f"{name}.area_analytic_lu2", coeff.get("area_analytic_lu2"), positive=True)
        _require_close(f"{name}: WSA metadata", recorded_wsa, expected_wsa)
        _require_close(f"{name}: analytic area", recorded_analytic, expected_analytic)
        ct_tail = _number(f"{name}.ct_tail", coeff.get("ct_tail"), positive=True)
        wrong_anchor = _number(f"{name}.ct_tail_anchor_rel_err_pct", coeff.get("ct_tail_anchor_rel_err_pct"))
        correct_anchor = 100.0 * (ct_tail / reference["ct_ref_analytic"] - 1.0)
        original_anchor = _number(
            f"{name}.original_anchor",
            original_cases[name]["coefficients"]["ct_tail_anchor_rel_err_pct"],
        )
        drift_pp = wrong_anchor - correct_anchor
        invariance_rel = _relative_error(correct_anchor, original_anchor)
        dynamic_pressure = _number(f"{name}.dynamic_pressure", coeff.get("dynamic_pressure"), positive=True)
        force_from_ct = ct_tail * dynamic_pressure * recorded_analytic
        force_from_history = _tail_force(case)
        force_rel = _relative_error(force_from_ct, force_from_history)
        rows.append(
            {
                "name": name,
                "hull_length_lu": length,
                "experimental_wsa_lu2": recorded_wsa,
                "analytic_area_lu2": recorded_analytic,
                "ct_tail_analytic_basis": ct_tail,
                "ct_ref_wsa_basis": reference["ct_ref_wsa"],
                "ct_ref_analytic_basis": reference["ct_ref_analytic"],
                "x150_anchor_rel_err_pct": wrong_anchor,
                "correct_anchor_rel_err_pct": correct_anchor,
                "original_x48_anchor_rel_err_pct": original_anchor,
                "anchor_error_drift_pp": drift_pp,
                "corrected_invariance_relative_error": invariance_rel,
                "tail_force_from_ct": force_from_ct,
                "tail_force_from_history": force_from_history,
                "tail_force_relative_error": force_rel,
                "mixed_basis_detected": abs(drift_pp) > DRIFT_TOL_PP,
            }
        )

    drifts = [row["anchor_error_drift_pp"] for row in rows]
    invariance = [row["corrected_invariance_relative_error"] for row in rows]
    force_errors = [row["tail_force_relative_error"] for row in rows]
    patch = str(target["patch"])
    static_checks = {
        "patch_changes_ct_denominator_to_analytic": "area_analytic_lu" in patch and "ct_values = [row.fx / (dynamic_pressure * area_analytic_lu)" in patch,
        "patch_leaves_ct_ref_unchanged": not any(
            line.startswith(("+", "-")) and "ct_ref" in line for line in patch.splitlines()
        ),
        "patch_has_no_analytic_reference_conversion": "ct_ref_analytic" not in patch,
        "target_reports_repair_proposal_valid": target["summary"].get("repair_proposal_valid") is True,
    }

    findings = [
        {
            "id": "X152-F1",
            "severity": "major",
            "blocking": True,
            "likelihood": "certain",
            "scope": "all four migrated X48 cases and the proposed X48 producer patch",
            "finding": "X150 migrates simulated C_T to analytic area but leaves ct_ref on the frozen WSA basis, so ct_tail_anchor_rel_err_pct is a mixed-basis diagnostic.",
            "evidence": {
                "ct_ref_wsa_basis": reference["ct_ref_wsa"],
                "ct_ref_analytic_basis": reference["ct_ref_analytic"],
                "n_mixed_basis_cases": sum(row["mixed_basis_detected"] for row in rows),
                "max_abs_anchor_error_drift_pp": max(abs(value) for value in drifts),
            },
            "remediation": "Convert the reference with C_T_ref_analytic = C_T_ref_WSA * S_WSA / S_analytic, store both basis labels, and recompute the anchor error only after the conversion.",
        },
        {
            "id": "X152-F2",
            "severity": "major",
            "blocking": True,
            "likelihood": "certain",
            "scope": "X150 repair_proposal_valid claim and downstream error-budget consumers",
            "finding": "A consistent basis conversion leaves the physical relative error unchanged, but X150 changes it by 78.46398890792625 to 146.4725604453124 percentage points.",
            "evidence": {
                "min_anchor_error_drift_pp": min(drifts),
                "max_anchor_error_drift_pp": max(drifts),
                "max_corrected_invariance_relative_error": max(invariance),
            },
            "remediation": "Add an anchor-error invariance regression test and exclude mixed-basis anchor fields from the error budget.",
        },
        {
            "id": "X152-F3",
            "severity": "info",
            "likelihood": "certain",
            "scope": "X150 force-invariance claim",
            "finding": "The force-invariance and C_T/C_D identity claims are reproduced; the defect is confined to reference-basis handling rather than the force migration algebra.",
            "evidence": {
                "max_tail_force_relative_error": max(force_errors),
                "target_force_invariance_claim": target["summary"]["max_sample_force_relative_error"],
            },
            "remediation": "Retain the force-invariance tests and add reference-basis tests.",
        },
    ]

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
        "target": metadata,
        "reference": reference,
        "summary": {
            "n_cases": len(rows),
            "n_mixed_basis_cases": sum(row["mixed_basis_detected"] for row in rows),
            "min_anchor_error_drift_pp": min(drifts),
            "max_anchor_error_drift_pp": max(drifts),
            "max_abs_anchor_error_drift_pp": max(abs(value) for value in drifts),
            "max_corrected_invariance_relative_error": max(invariance),
            "max_tail_force_relative_error": max(force_errors),
            "force_invariance_reproduced": max(force_errors) <= TOL,
            "mixed_basis_defect_reproduced": all(row["mixed_basis_detected"] for row in rows),
        },
        "static_checks": static_checks,
        "cases": rows,
        "findings": findings,
        "checks_not_run": [
            "No flow-solver step or new force history was produced.",
            "Stationarity and the frozen three-part statistical gate were not assessed.",
            "No physical C_T error against the SUBOFF experiment was evaluated.",
            "No different-model or human review was performed.",
            "No concurrency, permissions, rollback, or resource-exhaustion test was performed.",
        ],
        "disposition": "request_changes_to_X150_reference_basis_handling; pending_independent_review",
    }


def validate_analytic_case(
    case: dict[str, Any], reference: dict[str, float]
) -> list[str]:
    errors: list[str] = []
    if not isinstance(case, dict):
        return ["case must be an object"]
    coeff = case.get("coefficients")
    if not isinstance(coeff, dict):
        return ["coefficients must be an object"]
    name = str(case.get("name", ""))
    try:
        expected_wsa, expected_analytic, _ = _expected_areas(name, reference)
    except ValueError as exc:
        return [str(exc)]

    label = coeff.get("ct_normalization")
    if not isinstance(label, str) or "s_analytic" not in label.lower() or "s_wsa" in label.lower():
        errors.append("ct_normalization must explicitly use S_analytic and not S_WSA")

    for key, expected, positive in (
        ("area_wsa_lu2", expected_wsa, True),
        ("area_analytic_lu2", expected_analytic, True),
        ("ct_ref", reference["ct_ref_analytic"], True),
        ("ct_tail", None, True),
        ("dynamic_pressure", None, True),
    ):
        if key not in coeff:
            errors.append(f"missing {key}")
            continue
        try:
            value = _number(key, coeff[key], positive=positive)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if expected is not None and _relative_error(value, expected) > TOL:
            errors.append(f"{key} does not match the expected basis value")

    ref_label = coeff.get("ct_ref_normalization")
    if not isinstance(ref_label, str) or "s_analytic" not in ref_label.lower() or "s_wsa" in ref_label.lower():
        errors.append("ct_ref_normalization must explicitly use S_analytic and not S_WSA")

    try:
        ct_tail = _number("ct_tail", coeff["ct_tail"], positive=True)
        wrong = _number("ct_tail_anchor_rel_err_pct", coeff["ct_tail_anchor_rel_err_pct"])
        correct = 100.0 * (ct_tail / reference["ct_ref_analytic"] - 1.0)
        if _relative_error(wrong, correct) > TOL:
            errors.append("ct_tail_anchor_rel_err_pct is inconsistent with the analytic-basis reference")
    except (KeyError, ValueError) as exc:
        errors.append(str(exc))

    try:
        q = _number("dynamic_pressure", coeff["dynamic_pressure"], positive=True)
        area = _number("area_analytic_lu2", coeff["area_analytic_lu2"], positive=True)
        force_from_ct = ct_tail * q * area
        force_from_history = _tail_force(case)
        if _relative_error(force_from_ct, force_from_history) > TOL:
            errors.append("C_T tail does not reproduce the archived tail force")
    except (KeyError, ValueError) as exc:
        errors.append(str(exc))

    try:
        ct_series = coeff["ct_series"]
        cd_series = coeff["cd_series"]
        raw_fx = case["inputs"]["raw_fx"]
        if not isinstance(ct_series, list) or not isinstance(cd_series, list) or not isinstance(raw_fx, list):
            errors.append("ct_series, cd_series, and raw_fx must be lists")
        elif not (len(ct_series) == len(cd_series) == len(raw_fx)) or not raw_fx:
            errors.append("coefficient and force histories must have the same non-zero length")
        else:
            q = _number("dynamic_pressure", coeff["dynamic_pressure"], positive=True)
            area = _number("area_analytic_lu2", coeff["area_analytic_lu2"], positive=True)
            area_pi_dl = _number("area_pi_dl_lu2", coeff["area_pi_dl_lu2"], positive=True)
            for index, (ct_value, cd_value, row) in enumerate(zip(ct_series, cd_series, raw_fx, strict=True)):
                ct = _number(f"ct_series[{index}]", ct_value, positive=True)
                cd = _number(f"cd_series[{index}]", cd_value, positive=True)
                fx = _number(f"raw_fx[{index}].fx", row["fx"])
                if _relative_error(ct * q * area, fx) > TOL:
                    errors.append(f"ct_series[{index}] does not reproduce raw force")
                if _relative_error(cd * q * area_pi_dl, fx) > TOL:
                    errors.append(f"cd_series[{index}] does not reproduce raw force")
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(str(exc))

    try:
        measured = _number("ct_over_cd_measured", coeff["ct_over_cd_measured"], positive=True)
        expected = _number("area_pi_dl_lu2", coeff["area_pi_dl_lu2"], positive=True) / _number(
            "area_analytic_lu2", coeff["area_analytic_lu2"], positive=True
        )
        if _relative_error(measured, expected) > TOL:
            errors.append("C_T/C_D identity is inconsistent with analytic area")
    except (KeyError, ValueError) as exc:
        errors.append(str(exc))
    return errors


def repair_case_reference_basis(
    case: dict[str, Any], reference: dict[str, float]
) -> dict[str, Any]:
    repaired = copy.deepcopy(case)
    coeff = repaired["coefficients"]
    coeff["ct_ref_wsa"] = reference["ct_ref_wsa"]
    coeff["ct_ref"] = reference["ct_ref_analytic"]
    coeff["ct_ref_normalization"] = (
        "C_T_ref uses S_analytic; converted from the frozen WSA-basis transcription"
    )
    coeff["ct_tail_anchor_rel_err_pct"] = 100.0 * (
        _number("ct_tail", coeff["ct_tail"], positive=True) / reference["ct_ref_analytic"] - 1.0
    )
    return repaired


def _mutation_functions(reference: dict[str, float]) -> list[tuple[str, Callable[[dict[str, Any]], None]]]:
    return [
        ("ct_ref_left_on_wsa_basis", lambda c: c["coefficients"].__setitem__("ct_ref", reference["ct_ref_wsa"])),
        ("anchor_error_left_on_wsa_basis", lambda c: c["coefficients"].__setitem__("ct_tail_anchor_rel_err_pct", c["coefficients"]["ct_tail_anchor_rel_err_pct"] + 146.4725604453124)),
        ("missing_reference_basis_label", lambda c: c["coefficients"].pop("ct_ref_normalization")),
        ("reference_label_uses_wsa", lambda c: c["coefficients"].__setitem__("ct_ref_normalization", "C_T_ref uses S_WSA")),
        ("missing_analytic_area", lambda c: c["coefficients"].pop("area_analytic_lu2")),
        ("analytic_area_replaced_by_wsa", lambda c: c["coefficients"].__setitem__("area_analytic_lu2", c["coefficients"]["area_wsa_lu2"])),
        ("wsa_metadata_replaced_by_analytic", lambda c: c["coefficients"].__setitem__("area_wsa_lu2", c["coefficients"]["area_analytic_lu2"])),
        ("normalization_label_uses_wsa", lambda c: c["coefficients"].__setitem__("ct_normalization", "C_T uses S_WSA")),
        ("normalization_label_mixed", lambda c: c["coefficients"].__setitem__("ct_normalization", "C_T uses S_WSA and S_analytic")),
        ("anchor_error_plus_1e_6", lambda c: c["coefficients"].__setitem__("ct_tail_anchor_rel_err_pct", c["coefficients"]["ct_tail_anchor_rel_err_pct"] + 1.0e-6)),
        ("ct_tail_scaled", lambda c: c["coefficients"].__setitem__("ct_tail", c["coefficients"]["ct_tail"] * 1.000001)),
        ("raw_force_changed", lambda c: c["inputs"]["raw_fx"][0].__setitem__("fx", c["inputs"]["raw_fx"][0]["fx"] * 1.000001)),
        ("ct_ref_is_string", lambda c: c["coefficients"].__setitem__("ct_ref", str(c["coefficients"]["ct_ref"]))),
        ("ct_ref_is_nan", lambda c: c["coefficients"].__setitem__("ct_ref", math.nan)),
        ("dynamic_pressure_wrong", lambda c: c["coefficients"].__setitem__("dynamic_pressure", c["coefficients"]["dynamic_pressure"] * 1.000001)),
        ("ct_over_cd_wrong", lambda c: c["coefficients"].__setitem__("ct_over_cd_measured", c["coefficients"]["ct_over_cd_measured"] * 1.000001)),
    ]


def run_strict_suite(
    target: dict[str, Any], reference: dict[str, float]
) -> dict[str, Any]:
    base = repair_case_reference_basis(target["cases"][0], reference)
    if validate_analytic_case(base, reference):
        raise ValueError("repaired legal control is invalid")

    mutations: list[dict[str, Any]] = []
    for name, mutate in _mutation_functions(reference):
        case = copy.deepcopy(base)
        mutate(case)
        errors = validate_analytic_case(case, reference)
        mutations.append({"name": name, "rejected": bool(errors), "errors": errors})

    reordered = copy.deepcopy(base)
    reordered["coefficients"] = dict(reversed(list(reordered["coefficients"].items())))
    extra = copy.deepcopy(base)
    extra["audit_metadata"] = {"legal_extra_field": True}
    dual = copy.deepcopy(base)
    dual["coefficients"]["ct_ref_analytic"] = reference["ct_ref_analytic"]
    controls = [
        ("repaired_target_case", base),
        ("reordered_coefficient_keys", reordered),
        ("extra_metadata", extra),
        ("explicit_dual_reference_fields", dual),
    ]
    legal_controls = [
        {"name": name, "accepted": not validate_analytic_case(case, reference)}
        for name, case in controls
    ]
    return {
        "predeclared_mutations": mutations,
        "n_mutations": len(mutations),
        "n_rejected": sum(item["rejected"] for item in mutations),
        "legal_controls": legal_controls,
        "n_legal_controls": len(legal_controls),
        "n_accepted": sum(item["accepted"] for item in legal_controls),
        "all_mutations_rejected": all(item["rejected"] for item in mutations),
        "all_legal_controls_accepted": all(item["accepted"] for item in legal_controls),
    }


def build_payload() -> dict[str, Any]:
    target, metadata = load_target_snapshot()
    case_payload = load_json(REPO_ROOT / CASE_REL)
    x48_payload = load_json(REPO_ROOT / X48_REL)
    payload = analyze_snapshot(target, case_payload, x48_payload, metadata)
    reference = payload["reference"]
    payload["strict_validator_suite"] = run_strict_suite(target, reference)
    payload["source_files"] = {
        rel.as_posix(): _sha256_file(REPO_ROOT / rel)
        for rel in (SNAPSHOT_REL, CASE_REL, X48_REL)
    }
    return payload


def reproduce_target_code(commit: str = TARGET_COMMIT) -> dict[str, Any]:
    evidence_data = _git_show(commit, TARGET_EVIDENCE_REL)
    source_data = _git_show(commit, TARGET_SOURCE_REL)
    if _sha256_bytes(evidence_data) != TARGET_EVIDENCE_SHA256:
        raise ValueError("target evidence hash mismatch")
    if _sha256_bytes(source_data) != TARGET_SOURCE_SHA256:
        raise ValueError("target source hash mismatch")
    target = load_json_bytes(evidence_data)
    module = types.ModuleType("x152_target_x150")
    module.__file__ = str(REPO_ROOT / TARGET_SOURCE_REL)
    exec(compile(source_data.decode("utf-8"), module.__file__, "exec"), module.__dict__)

    case_payload = load_json(REPO_ROOT / CASE_REL)
    x48_payload = load_json(REPO_ROOT / X48_REL)
    reference = _reference_inputs(case_payload, x48_payload)
    target_cases = {str(case["name"]): case for case in target["cases"]}
    rows: list[dict[str, Any]] = []
    for current_case in x48_payload["cases"]:
        name = str(current_case["name"])
        migrated, metrics = module.migrate_case(current_case, target["reference"], reference["analytic_area_m2"])
        pinned = target_cases[name]
        max_relative_difference = 0.0
        for key in ("ct_tail", "ct_series_mean", "ct_tail_anchor_rel_err_pct"):
            actual = float(migrated["coefficients"][key])
            expected = float(pinned["coefficients"][key])
            max_relative_difference = max(max_relative_difference, _relative_error(actual, expected))
        rows.append(
            {
                "name": name,
                "direct_ct_tail": float(migrated["coefficients"]["ct_tail"]),
                "pinned_ct_tail": float(pinned["coefficients"]["ct_tail"]),
                "direct_anchor_rel_err_pct": float(migrated["coefficients"]["ct_tail_anchor_rel_err_pct"]),
                "pinned_anchor_rel_err_pct": float(pinned["coefficients"]["ct_tail_anchor_rel_err_pct"]),
                "max_relative_difference": max_relative_difference,
                "force_invariance_relative_error": float(metrics["max_sample_force_relative_error"]),
            }
        )
    return {
        "schema": "suboff-accuracy/x152-target-code-reproduction/v1",
        "target_commit": commit,
        "target_source_sha256": TARGET_SOURCE_SHA256,
        "target_evidence_sha256": TARGET_EVIDENCE_SHA256,
        "n_cases": len(rows),
        "max_relative_difference": max(row["max_relative_difference"] for row in rows),
        "all_cases_reproduced": all(row["max_relative_difference"] <= TOL for row in rows),
        "cases": rows,
        "scope": {"solver_steps": 0, "remote_jobs": 0, "gpu_jobs": 0, "node_hours": 0.0},
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    reference = payload["reference"]
    suite = payload["strict_validator_suite"]
    lines = [
        "# X152 — adversarial audit of X150 mixed-basis anchor comparison",
        "",
        "## Scope and method",
        "",
        "The audit pins X150 commit `ec1555786bf75a95545671999a3b15d2e8aac149`, independently recomputes the analytic bare-hull area, converts the frozen WSA-basis reference to analytic basis, and recomputes all four anchor errors. No solver or remote job is used.",
        "",
        "## Reference basis",
        "",
        f"- Frozen WSA-basis reference: `{reference['ct_ref_wsa']:.17g}`.",
        f"- Analytic bare-hull area: `{reference['analytic_area_m2']:.17g}` m².",
        f"- Converted analytic-basis reference: `{reference['ct_ref_analytic']:.17g}`.",
        f"- Conversion factor `S_WSA/S_analytic`: `{reference['reference_conversion_factor']:.17g}`.",
        "",
        "## Results",
        "",
        "| case | X150 anchor error (%) | correct analytic-basis error (%) | drift (percentage points) | corrected invariance rel. err. |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in payload["cases"]:
        lines.append(
            f"| {row['name']} | {row['x150_anchor_rel_err_pct']:.12f} | "
            f"{row['correct_anchor_rel_err_pct']:.12f} | {row['anchor_error_drift_pp']:+.12f} | "
            f"{row['corrected_invariance_relative_error']:.3e} |"
        )
    lines.extend(
        [
            "",
            f"- Mixed-basis cases: **{summary['n_mixed_basis_cases']}/{summary['n_cases']}**.",
            f"- Anchor-error drift range: **{summary['min_anchor_error_drift_pp']:.12f} to {summary['max_anchor_error_drift_pp']:.12f} percentage points**.",
            f"- Maximum corrected invariance relative error: **{summary['max_corrected_invariance_relative_error']:.3e}**.",
            f"- Maximum tail-force relative error: **{summary['max_tail_force_relative_error']:.3e}**.",
            f"- Strict validator: **{suite['n_rejected']}/{suite['n_mutations']} mutations rejected**, **{suite['n_accepted']}/{suite['n_legal_controls']} legal controls accepted**.",
            "",
            "## Severity-ranked findings",
            "",
        ]
    )
    for finding in payload["findings"]:
        lines.append(f"### {finding['id']} — {finding['severity']}")
        lines.append("")
        lines.append(finding["finding"])
        lines.append("")
        lines.append(f"Remediation: {finding['remediation']}")
        lines.append("")
    lines.extend(
        [
            "## Error judgment",
            "",
            "The force migration itself is reproduced within floating-point roundoff. The reference-basis defect is not a physical-accuracy result: it changes the diagnostic relative error by up to 146.472560 percentage points while a consistent conversion leaves the physical relative error invariant. Physical C_T error versus the experiment is not evaluated.",
            "",
            "## Limitations and checks not run",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in payload["checks_not_run"])
    lines.extend(
        [
            "",
            "## Disposition",
            "",
            "**Request changes** to X150 reference-basis handling. Status: **待独立复核**.",
            "",
        ]
    )
    return "\n".join(lines)


def write_evidence(payload: dict[str, Any], out: Path, md_out: Path) -> None:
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recompute and compare committed evidence")
    parser.add_argument("--target-commit", help="execute the pinned target code and print reproduction evidence")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    args = parser.parse_args(argv)
    if args.target_commit:
        print(json.dumps(reproduce_target_code(args.target_commit), ensure_ascii=False, indent=2, sort_keys=True))
        return 0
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
