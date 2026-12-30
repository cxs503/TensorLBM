"""X153 adversarial audit of the X152 analytic-basis strict gate.

The audit replays predeclared mutations against X152 and an independent strict
validator.  It uses archived force histories only; no flow solver is run.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from tensorlbm.suboff_cad import SuboffConfig, suboff_radius_profile

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
import x152_x150_mixed_basis_audit as x152  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "suboff-accuracy/x153-x152-strict-gate-audit/v1"
TARGET_COMMIT = "2282cba46c3a72da9d70ce3df7553ac4d74c3064"
TOL = 1.0e-12
CASE_REL = Path("benchmarks/LBM-SUBOFF-BENCH/case.json")
X48_REL = Path("docs/suboff_accuracy/X48_fast_force_ct.json")
X152_SNAPSHOT_REL = Path("docs/suboff_accuracy/X152_target_X150_evidence.json")
X152_CODE_REL = Path("tools/suboff_accuracy/x152_x150_mixed_basis_audit.py")
X152_TEST_REL = Path("tools/suboff_accuracy/x152_test_x150_mixed_basis_audit.py")
X152_EVIDENCE_REL = Path("docs/suboff_accuracy/X152_x150_mixed_basis_audit.json")
X152_REPRO_REL = Path("docs/suboff_accuracy/X152_target_code_reproduction.json")
PREREG_REL = Path("docs/suboff_accuracy/X153_prereg.json")
DEFAULT_OUT = REPO_ROOT / "docs/suboff_accuracy/X153_x152_strict_gate_audit.json"
DEFAULT_MD_OUT = REPO_ROOT / "docs/suboff_accuracy/X153_x152_strict_gate_audit.md"

TARGET_HASHES = {
    X152_CODE_REL.as_posix(): "e958b31858675df2afafa9315cad4253736d52206a7bb855cc5c82ddb83d6bf7",
    X152_TEST_REL.as_posix(): "7abee008153d2b5685dd6bc9da575e8fc9ed89c27d64e30ef109a58c26fee991",
    X152_EVIDENCE_REL.as_posix(): "f1f9aedaaa7dfab9bccc68b3ee7deb8572020c77e2e1ff92f0fbcdfde33bddfd",
    X152_SNAPSHOT_REL.as_posix(): "a59372589d0ec3e6fbc36f138805da79c4bdbd8428a66cd0ff26b1b913abdaf8",
    X152_REPRO_REL.as_posix(): "b1427b7f5f8d4ca709cd2c900e539b721b878f4bc928b7ea42acb5d568daa58b",
}

MUTATION_NAMES = [
    "ct_ref_wsa_plus_1pct",
    "ct_ref_wsa_missing",
    "ct_ref_analytic_plus_1pct",
    "ct_series_mean_plus_1pct",
    "cd_series_mean_plus_1pct",
    "cd_tail_plus_1pct",
    "pi_dl_area_coherent_plus_1pct",
    "dynamic_pressure_coherent_plus_1pct",
    "rho0_plus_1pct",
    "u_in_plus_1pct",
    "source_fx_sha256_mutated",
    "source_sres_sha256_mutated",
    "raw_fx_step_mutated",
    "tail_rows_coherent_change",
    "normalization_increase_pct_plus_1pct",
    "pi_dl_mislabel_bias_pct_plus_1pct",
    "area_ratio_pi_dl_over_analytic_plus_1pct",
    "area_ratio_pi_dl_over_wsa_plus_1pct",
    "anchor_error_is_diagnostic_only_false",
    "ct_normalization_contradictory_label",
    "ct_ref_normalization_contradictory_label",
    "checks_ct_over_cd_stale",
    "summary_n_pass_increment",
    "ct_ref_giant_integer",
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
]

CT_LABEL = "C_T = fx / (0.5 * rho0 * u_in^2 * S_analytic); S_analytic is the canonical analytic bare-hull wetted area"
CD_LABEL = "C_D = fx / (0.5 * rho0 * u_in^2 * pi*D*L); D = 2*r_over_l*L"
REF_LABEL = "C_T_ref uses S_analytic; converted from the frozen WSA-basis transcription"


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


def number(name: str, value: Any, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a JSON number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is outside the finite float range") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if positive and result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def relative_error(actual: float, expected: float) -> float:
    if expected == 0.0:
        return 0.0 if actual == 0.0 else math.inf
    return abs(actual - expected) / abs(expected)


def require_close(name: str, actual: float, expected: float, tolerance: float = TOL) -> float:
    error = relative_error(actual, expected)
    if error > tolerance:
        raise ValueError(f"{name} relative error {error:.17g} exceeds {tolerance:.17g}")
    return error


def _typed_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_typed_equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_typed_equal(a, b) for a, b in zip(left, right, strict=True))
    return left == right


def _frustum_area(length_m: float, samples: int) -> float:
    xi = np.linspace(0.0, 1.0, samples, dtype=np.float64)
    radius = np.asarray(suboff_radius_profile(xi), dtype=np.float64) * SuboffConfig().r_over_l * length_m
    dx = length_m / (samples - 1)
    dr = np.diff(radius)
    slant = np.sqrt(dx * dx + dr * dr)
    return float(np.sum(np.pi * (radius[:-1] + radius[1:]) * slant))


@lru_cache(maxsize=8)
def analytic_area(length_m: float = 4.356, samples: int = 100_001) -> dict[str, float | int]:
    length_m = number("length_m", length_m, positive=True)
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 16:
        raise ValueError("samples must be an integer >= 16")
    coarse = _frustum_area(length_m, samples)
    fine = _frustum_area(length_m, 2 * samples - 1)
    return {
        "length_m": length_m,
        "samples_coarse": samples,
        "samples_fine": 2 * samples - 1,
        "frustum_coarse_m2": coarse,
        "frustum_fine_m2": fine,
        "analytic_richardson_m2": (4.0 * fine - coarse) / 3.0,
    }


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
        actual = _sha256_file(REPO_ROOT / rel)
        if actual != expected:
            raise ValueError(f"working-tree target artifact hash mismatch: {rel}")


def _reference_inputs(case_payload: dict[str, Any], x48_payload: dict[str, Any]) -> dict[str, float]:
    conventions = case_payload["reference_recomputation_paths"]["conventions"]
    reference = x48_payload["reference"]
    length_m = number("length_m", conventions["L_max_m"], positive=True)
    wsa_m2 = number("wsa_m2", conventions["WSA_m2"], positive=True)
    ct_ref_wsa = number("ct_ref_wsa", reference["ct_ref"], positive=True)
    require_close("reference length", length_m, number("x48.length_m", reference["length_m"], positive=True))
    require_close("reference WSA", wsa_m2, number("x48.wsa_m2", reference["wsa_m2"], positive=True))
    area = analytic_area(length_m)
    analytic_area_m2 = float(area["analytic_richardson_m2"])
    r_over_l = float(SuboffConfig().r_over_l)
    return {
        "length_m": length_m,
        "wsa_m2": wsa_m2,
        "ct_ref_wsa": ct_ref_wsa,
        "analytic_area_m2": analytic_area_m2,
        "ct_ref_analytic": ct_ref_wsa * wsa_m2 / analytic_area_m2,
        "reference_conversion_factor": wsa_m2 / analytic_area_m2,
        "r_over_l": r_over_l,
        "pi_dl_area_m2": 2.0 * math.pi * r_over_l * length_m * length_m,
        **{key: float(value) for key, value in area.items()},
    }


def _case_length(name: str) -> float:
    match = re.fullmatch(r"L(\d+)_(?:uniform|rest)", name)
    if match is None:
        raise ValueError(f"cannot parse hull length from case name: {name!r}")
    return float(match.group(1))


def _expected_areas(name: str, reference: dict[str, float]) -> tuple[float, float, float]:
    length = _case_length(name)
    scale2 = (length / reference["length_m"]) ** 2
    return reference["wsa_m2"] * scale2, reference["analytic_area_m2"] * scale2, length


def _expected_pi_dl(length: float, r_over_l: float) -> float:
    return 2.0 * math.pi * r_over_l * length * length


def _expected_dynamic_pressure(inputs: dict[str, Any]) -> float:
    rho0 = number("rho0", inputs["rho0"], positive=True)
    u_in = number("u_in", inputs["sres"]["u_in"], positive=True)
    return 0.5 * rho0 * u_in * u_in


def _mean(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty list")
    return sum(values) / len(values)


def _analytic_label_ok(label: Any) -> bool:
    if not isinstance(label, str):
        return False
    lowered = label.lower()
    return (
        "s_analytic" in lowered
        and "s_wsa" not in lowered
        and re.search(r"\b(?:not|never|without)\b", lowered) is None
    )


def strict_repair_case(
    case: dict[str, Any], reference: dict[str, float], source_case: dict[str, Any]
) -> dict[str, Any]:
    """Return a fully repaired case derived from the archived source inputs."""
    repaired = copy.deepcopy(case)
    name = str(source_case["name"])
    inputs = copy.deepcopy(source_case["inputs"])
    rows = inputs["raw_fx"]
    tail_rows = inputs["tail_rows"]
    if isinstance(tail_rows, bool) or not isinstance(tail_rows, int) or not 0 < tail_rows <= len(rows):
        raise ValueError("source tail_rows is invalid")
    wsa, analytic, length = _expected_areas(name, reference)
    r_over_l = number("r_over_l", inputs["sres"]["r_over_l"], positive=True)
    pi_dl = _expected_pi_dl(length, r_over_l)
    q = _expected_dynamic_pressure(inputs)
    fx = [number(f"raw_fx[{i}].fx", row["fx"]) for i, row in enumerate(rows)]
    ct_series = [value / (q * analytic) for value in fx]
    cd_series = [value / (q * pi_dl) for value in fx]
    ct_tail = _mean(ct_series[-tail_rows:])
    cd_tail = _mean(cd_series[-tail_rows:])
    coeff = repaired["coefficients"]
    coeff.update(
        {
            "area_wsa_lu2": wsa,
            "area_analytic_lu2": analytic,
            "area_pi_dl_lu2": pi_dl,
            "area_ratio_pi_dl_over_analytic": pi_dl / analytic,
            "area_ratio_pi_dl_over_wsa": pi_dl / wsa,
            "dynamic_pressure": q,
            "ct_series": ct_series,
            "cd_series": cd_series,
            "ct_series_mean": _mean(ct_series),
            "cd_series_mean": _mean(cd_series),
            "ct_tail": ct_tail,
            "cd_tail": cd_tail,
            "ct_over_cd_measured": ct_tail / cd_tail,
            "normalization_increase_pct": 100.0 * (wsa / analytic - 1.0),
            "pi_dl_mislabel_bias_pct": 100.0 * (cd_tail / ct_tail - 1.0),
            "ct_normalization": CT_LABEL,
            "cd_normalization": CD_LABEL,
            "ct_ref_wsa": reference["ct_ref_wsa"],
            "ct_ref": reference["ct_ref_analytic"],
            "ct_ref_analytic": reference["ct_ref_analytic"],
            "ct_ref_normalization": REF_LABEL,
            "anchor_error_is_diagnostic_only": True,
            "ct_tail_anchor_rel_err_pct": 100.0 * (ct_tail / reference["ct_ref_analytic"] - 1.0),
        }
    )
    repaired["inputs"] = inputs
    checks = repaired.get("checks")
    if not isinstance(checks, list):
        raise ValueError("target checks must be a list")
    ratio = pi_dl / analytic
    for check in checks:
        if isinstance(check, dict) and check.get("name") == "ct_over_cd_equals_area_ratio":
            check["actual"] = ratio
            check["expected"] = ratio
            check["pass"] = True
            check["detail"] = "analytic-area C_T/C_D identity"
    summary = repaired.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("target summary must be an object")
    summary["n_checks"] = len(checks)
    summary["n_pass"] = sum(1 for check in checks if isinstance(check, dict) and check.get("pass") is True)
    summary["integrity_pass"] = summary["n_pass"] == len(checks)
    summary["ct_over_cd_scaled_error"] = 0.0
    scope = repaired.get("scope")
    if not isinstance(scope, dict):
        raise ValueError("target scope must be an object")
    scope["physical_accuracy_claim"] = False
    scope["solver_run_by_this_tool"] = False
    scope["stationarity_assessed"] = False
    scope["full_history_hash_verified_against_solver"] = False
    return repaired


def strict_validate_case(
    case: dict[str, Any], reference: dict[str, float], source_case: dict[str, Any]
) -> list[str]:
    """Fail-closed validator for a fully repaired analytic-basis case."""
    errors: list[str] = []
    if not isinstance(case, dict):
        return ["case must be an object"]
    coeff = case.get("coefficients")
    inputs = case.get("inputs")
    if not isinstance(coeff, dict):
        return ["coefficients must be an object"]
    if not isinstance(inputs, dict):
        return ["inputs must be an object"]
    try:
        name = case.get("name")
        if not isinstance(name, str) or name != source_case.get("name"):
            errors.append("case name does not match the archived source case")
            return errors
        source_inputs = source_case["inputs"]
        for key in (
            "files",
            "log_every",
            "n_fx_rows",
            "n_fx_stdout_rows",
            "rho0",
            "sres",
            "sres_parse",
            "tail_rows",
        ):
            if key not in inputs:
                errors.append(f"missing inputs.{key}")
            elif not _typed_equal(inputs[key], source_inputs[key]):
                errors.append(f"inputs.{key} does not match the archived source")
        raw_fx = inputs.get("raw_fx")
        source_raw = source_inputs["raw_fx"]
        if not isinstance(raw_fx, list) or not isinstance(source_raw, list):
            errors.append("raw_fx must be a list")
        elif len(raw_fx) != len(source_raw) or not raw_fx:
            errors.append("raw_fx length does not match the archived source")
        else:
            for index, (row, source_row) in enumerate(zip(raw_fx, source_raw, strict=True)):
                if not isinstance(row, dict):
                    errors.append(f"raw_fx[{index}] must be an object")
                    continue
                for key in ("step", "fx", "fy", "fz"):
                    if key not in row or not _typed_equal(row[key], source_row[key]):
                        errors.append(f"raw_fx[{index}].{key} does not match the archived source")

        wsa, analytic, length = _expected_areas(name, reference)
        r_over_l = number("r_over_l", inputs["sres"]["r_over_l"], positive=True)
        pi_dl = _expected_pi_dl(length, r_over_l)
        q = _expected_dynamic_pressure(inputs)
        rows = inputs["raw_fx"]
        tail_rows = inputs["tail_rows"]
        if isinstance(tail_rows, bool) or not isinstance(tail_rows, int) or not 0 < tail_rows <= len(rows):
            raise ValueError("tail_rows must be a positive integer within the history")
        fx = [number(f"raw_fx[{i}].fx", row["fx"]) for i, row in enumerate(rows)]
        ct_expected = [value / (q * analytic) for value in fx]
        cd_expected = [value / (q * pi_dl) for value in fx]
        ct_tail = _mean(ct_expected[-tail_rows:])
        cd_tail = _mean(cd_expected[-tail_rows:])
        expected_numeric = {
            "area_wsa_lu2": (wsa, True),
            "area_analytic_lu2": (analytic, True),
            "area_pi_dl_lu2": (pi_dl, True),
            "area_ratio_pi_dl_over_analytic": (pi_dl / analytic, True),
            "area_ratio_pi_dl_over_wsa": (pi_dl / wsa, True),
            "dynamic_pressure": (q, True),
            "ct_ref_wsa": (reference["ct_ref_wsa"], True),
            "ct_ref": (reference["ct_ref_analytic"], True),
            "ct_ref_analytic": (reference["ct_ref_analytic"], True),
            "ct_series_mean": (_mean(ct_expected), True),
            "cd_series_mean": (_mean(cd_expected), True),
            "ct_tail": (ct_tail, True),
            "cd_tail": (cd_tail, True),
            "ct_over_cd_measured": (pi_dl / analytic, True),
            "normalization_increase_pct": (100.0 * (wsa / analytic - 1.0), False),
            "pi_dl_mislabel_bias_pct": (100.0 * (cd_tail / ct_tail - 1.0), False),
            "ct_tail_anchor_rel_err_pct": (
                100.0 * (ct_tail / reference["ct_ref_analytic"] - 1.0),
                False,
            ),
        }
        for key, (expected, positive) in expected_numeric.items():
            if key not in coeff:
                errors.append(f"missing {key}")
                continue
            try:
                actual = number(key, coeff[key], positive=positive)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if relative_error(actual, expected) > TOL:
                errors.append(f"{key} does not match the independently recomputed value")

        if coeff.get("anchor_error_is_diagnostic_only") is not True:
            errors.append("anchor_error_is_diagnostic_only must be true")
        if not _analytic_label_ok(coeff.get("ct_normalization")):
            errors.append("ct_normalization must unambiguously use S_analytic")
        if not _analytic_label_ok(coeff.get("ct_ref_normalization")):
            errors.append("ct_ref_normalization must unambiguously use S_analytic")
        if coeff.get("cd_normalization") != CD_LABEL:
            errors.append("cd_normalization does not match the canonical pi*D*L definition")

        ct_series = coeff.get("ct_series")
        cd_series = coeff.get("cd_series")
        if not isinstance(ct_series, list) or not isinstance(cd_series, list):
            errors.append("ct_series and cd_series must be lists")
        elif len(ct_series) != len(ct_expected) or len(cd_series) != len(cd_expected):
            errors.append("coefficient series length does not match raw force history")
        else:
            for index, (ct_value, cd_value, ct_ref, cd_ref) in enumerate(
                zip(ct_series, cd_series, ct_expected, cd_expected, strict=True)
            ):
                try:
                    ct = number(f"ct_series[{index}]", ct_value, positive=True)
                    cd = number(f"cd_series[{index}]", cd_value, positive=True)
                except ValueError as exc:
                    errors.append(str(exc))
                    continue
                if relative_error(ct, ct_ref) > TOL:
                    errors.append(f"ct_series[{index}] does not reproduce raw force on S_analytic")
                if relative_error(cd, cd_ref) > TOL:
                    errors.append(f"cd_series[{index}] does not reproduce raw force on pi*D*L")

        checks = case.get("checks")
        if not isinstance(checks, list) or not checks:
            errors.append("checks must be a non-empty list")
        else:
            for index, check in enumerate(checks):
                if not isinstance(check, dict) or check.get("pass") is not True:
                    errors.append(f"checks[{index}] is not a passing check object")
            ratio_checks = [
                check
                for check in checks
                if isinstance(check, dict) and check.get("name") == "ct_over_cd_equals_area_ratio"
            ]
            if len(ratio_checks) != 1:
                errors.append("expected exactly one ct_over_cd_equals_area_ratio check")
            else:
                ratio_check = ratio_checks[0]
                try:
                    actual = number("ct_over_cd check actual", ratio_check["actual"], positive=True)
                    expected = number("ct_over_cd check expected", ratio_check["expected"], positive=True)
                    if relative_error(actual, pi_dl / analytic) > TOL or relative_error(expected, pi_dl / analytic) > TOL:
                        errors.append("ct_over_cd check is stale or mixed-basis")
                except (KeyError, ValueError) as exc:
                    errors.append(str(exc))

        summary = case.get("summary")
        if not isinstance(summary, dict):
            errors.append("summary must be an object")
        else:
            n_checks = summary.get("n_checks")
            n_pass = summary.get("n_pass")
            if isinstance(n_checks, bool) or not isinstance(n_checks, int) or n_checks != len(checks):
                errors.append("summary.n_checks is inconsistent")
            if isinstance(n_pass, bool) or not isinstance(n_pass, int) or n_pass != n_checks:
                errors.append("summary.n_pass is inconsistent")
            if summary.get("integrity_pass") is not True:
                errors.append("summary.integrity_pass must be true")

        scope = case.get("scope")
        if not isinstance(scope, dict):
            errors.append("scope must be an object")
        else:
            for key in (
                "physical_accuracy_claim",
                "solver_run_by_this_tool",
                "stationarity_assessed",
                "full_history_hash_verified_against_solver",
            ):
                if scope.get(key) is not False:
                    errors.append(f"scope.{key} must be false")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        errors.append(f"malformed case: {exc}")
    return errors


def _set_ratio_check(case: dict[str, Any], ratio: float) -> None:
    for check in case["checks"]:
        if isinstance(check, dict) and check.get("name") == "ct_over_cd_equals_area_ratio":
            check["actual"] = ratio
            check["expected"] = ratio
            check["pass"] = True
            check["detail"] = "mutated coherent area ratio"


def _refresh_anchor(case: dict[str, Any], reference: dict[str, float]) -> None:
    coeff = case["coefficients"]
    coeff["ct_tail_anchor_rel_err_pct"] = 100.0 * (
        number("ct_tail", coeff["ct_tail"], positive=True) / reference["ct_ref_analytic"] - 1.0
    )
    coeff["pi_dl_mislabel_bias_pct"] = 100.0 * (
        number("cd_tail", coeff["cd_tail"], positive=True) / number("ct_tail", coeff["ct_tail"], positive=True)
        - 1.0
    )


def apply_mutation(name: str, case: dict[str, Any], reference: dict[str, float]) -> None:
    coeff = case["coefficients"]
    inputs = case["inputs"]
    factor = 1.01
    if name == "ct_ref_wsa_plus_1pct":
        coeff["ct_ref_wsa"] *= factor
    elif name == "ct_ref_wsa_missing":
        coeff.pop("ct_ref_wsa")
    elif name == "ct_ref_analytic_plus_1pct":
        coeff["ct_ref_analytic"] *= factor
    elif name == "ct_series_mean_plus_1pct":
        coeff["ct_series_mean"] *= factor
    elif name == "cd_series_mean_plus_1pct":
        coeff["cd_series_mean"] *= factor
    elif name == "cd_tail_plus_1pct":
        coeff["cd_tail"] *= factor
    elif name == "pi_dl_area_coherent_plus_1pct":
        coeff["area_pi_dl_lu2"] *= factor
        coeff["cd_series"] = [value / factor for value in coeff["cd_series"]]
        coeff["cd_series_mean"] /= factor
        coeff["cd_tail"] /= factor
        coeff["ct_over_cd_measured"] *= factor
        coeff["area_ratio_pi_dl_over_analytic"] *= factor
        coeff["area_ratio_pi_dl_over_wsa"] *= factor
        _refresh_anchor(case, reference)
        _set_ratio_check(case, coeff["area_ratio_pi_dl_over_analytic"])
    elif name == "dynamic_pressure_coherent_plus_1pct":
        coeff["dynamic_pressure"] *= factor
        coeff["ct_series"] = [value / factor for value in coeff["ct_series"]]
        coeff["cd_series"] = [value / factor for value in coeff["cd_series"]]
        coeff["ct_series_mean"] /= factor
        coeff["cd_series_mean"] /= factor
        coeff["ct_tail"] /= factor
        coeff["cd_tail"] /= factor
        _refresh_anchor(case, reference)
    elif name == "rho0_plus_1pct":
        inputs["rho0"] *= factor
    elif name == "u_in_plus_1pct":
        inputs["sres"]["u_in"] *= factor
    elif name == "source_fx_sha256_mutated":
        digest = inputs["files"]["fx"]["sha256"]
        inputs["files"]["fx"]["sha256"] = ("0" if digest[0] != "0" else "1") + digest[1:]
    elif name == "source_sres_sha256_mutated":
        digest = inputs["files"]["sres"]["sha256"]
        inputs["files"]["sres"]["sha256"] = ("0" if digest[0] != "0" else "1") + digest[1:]
    elif name == "raw_fx_step_mutated":
        inputs["raw_fx"][0]["step"] += 1
    elif name == "tail_rows_coherent_change":
        tail_rows = max(1, inputs["tail_rows"] - 1)
        inputs["tail_rows"] = tail_rows
        coeff["ct_tail"] = _mean(coeff["ct_series"][-tail_rows:])
        coeff["cd_tail"] = _mean(coeff["cd_series"][-tail_rows:])
        coeff["ct_over_cd_measured"] = coeff["ct_tail"] / coeff["cd_tail"]
        _refresh_anchor(case, reference)
    elif name == "normalization_increase_pct_plus_1pct":
        coeff["normalization_increase_pct"] *= factor
    elif name == "pi_dl_mislabel_bias_pct_plus_1pct":
        coeff["pi_dl_mislabel_bias_pct"] *= factor
    elif name == "area_ratio_pi_dl_over_analytic_plus_1pct":
        coeff["area_ratio_pi_dl_over_analytic"] *= factor
    elif name == "area_ratio_pi_dl_over_wsa_plus_1pct":
        coeff["area_ratio_pi_dl_over_wsa"] *= factor
    elif name == "anchor_error_is_diagnostic_only_false":
        coeff["anchor_error_is_diagnostic_only"] = False
    elif name == "ct_normalization_contradictory_label":
        coeff["ct_normalization"] = "C_T does not use S_analytic"
    elif name == "ct_ref_normalization_contradictory_label":
        coeff["ct_ref_normalization"] = "C_T_ref does not use S_analytic"
    elif name == "checks_ct_over_cd_stale":
        _set_ratio_check(case, coeff["area_ratio_pi_dl_over_wsa"])
    elif name == "summary_n_pass_increment":
        case["summary"]["n_pass"] += 1
    elif name == "ct_ref_giant_integer":
        coeff["ct_ref"] = 10**10000
    else:
        raise ValueError(f"unknown mutation: {name}")


def _x152_outcome(case: dict[str, Any], reference: dict[str, float]) -> dict[str, Any]:
    try:
        errors = x152.validate_analytic_case(case, reference)
    except Exception as exc:  # noqa: BLE001 - the audit records uncaught target failures
        return {
            "kind": "uncaught_crash",
            "exception": type(exc).__name__,
            "detail": str(exc)[:240],
            "errors": [],
        }
    if errors:
        return {"kind": "correct_rejection", "exception": None, "detail": None, "errors": errors[:8]}
    return {"kind": "false_accept", "exception": None, "detail": None, "errors": []}


def run_mutation_suite(
    base: dict[str, Any], reference: dict[str, float], source_case: dict[str, Any]
) -> dict[str, Any]:
    base_outcome = _x152_outcome(base, reference)
    if base_outcome["kind"] != "false_accept":
        raise ValueError(f"X152 does not accept the fully repaired legal base: {base_outcome}")
    rows: list[dict[str, Any]] = []
    for name in MUTATION_NAMES:
        case = copy.deepcopy(base)
        apply_mutation(name, case, reference)
        target = _x152_outcome(case, reference)
        strict_errors = strict_validate_case(case, reference, source_case)
        rows.append(
            {
                "name": name,
                "x152_outcome": target["kind"],
                "x152_exception": target["exception"],
                "x152_detail": target["detail"],
                "x152_errors": target["errors"],
                "x153_strict_rejected": bool(strict_errors),
                "x153_strict_errors": strict_errors[:8],
            }
        )
    return {
        "base_x152_outcome": base_outcome["kind"],
        "mutations": rows,
        "n_mutations": len(rows),
        "n_x152_false_accept": sum(row["x152_outcome"] == "false_accept" for row in rows),
        "n_x152_correct_rejection": sum(row["x152_outcome"] == "correct_rejection" for row in rows),
        "n_x152_uncaught_crash": sum(row["x152_outcome"] == "uncaught_crash" for row in rows),
        "n_x153_strict_rejected": sum(row["x153_strict_rejected"] for row in rows),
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
    rows = []
    for name, case in controls:
        strict_errors = strict_validate_case(case, reference, source_case)
        rows.append(
            {
                "name": name,
                "x153_strict_accepted": not strict_errors,
                "x153_strict_errors": strict_errors[:8],
                "x152_outcome": _x152_outcome(case, reference)["kind"],
            }
        )
    return {
        "controls": rows,
        "n_controls": len(rows),
        "n_x153_accepted": sum(row["x153_strict_accepted"] for row in rows),
    }


def independent_recompute(
    target: dict[str, Any], x48_payload: dict[str, Any], reference: dict[str, float]
) -> dict[str, Any]:
    source_cases = {str(case["name"]): case for case in x48_payload["cases"]}
    target_cases = {str(case["name"]): case for case in target["cases"]}
    if len(source_cases) != 4 or len(target_cases) != 4 or set(source_cases) != set(target_cases):
        raise ValueError("expected the same four X48 cases in source and target evidence")
    comparable_fields = [
        "area_wsa_lu2",
        "area_analytic_lu2",
        "area_pi_dl_lu2",
        "area_ratio_pi_dl_over_analytic",
        "area_ratio_pi_dl_over_wsa",
        "dynamic_pressure",
        "ct_series",
        "cd_series",
        "ct_series_mean",
        "cd_series_mean",
        "ct_tail",
        "cd_tail",
        "ct_over_cd_measured",
    ]
    rows: list[dict[str, Any]] = []
    for name in sorted(source_cases):
        source = source_cases[name]
        pinned = target_cases[name]
        repaired = strict_repair_case(pinned, reference, source)
        strict_errors = strict_validate_case(repaired, reference, source)
        max_relative_difference = 0.0
        for key in comparable_fields:
            actual = repaired["coefficients"][key]
            expected = pinned["coefficients"][key]
            if isinstance(actual, list):
                if not isinstance(expected, list) or len(actual) != len(expected):
                    raise ValueError(f"{name}.{key} length mismatch")
                for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
                    max_relative_difference = max(
                        max_relative_difference,
                        relative_error(number(f"{name}.{key}[{index}]", left), number(f"{name}.{key}[{index}]", right)),
                    )
            else:
                max_relative_difference = max(
                    max_relative_difference,
                    relative_error(number(f"{name}.{key}", actual), number(f"{name}.{key}", expected)),
                )
        source_hash_match = _typed_equal(pinned["inputs"]["files"], source["inputs"]["files"])
        partial = x152.repair_case_reference_basis(pinned, reference)
        partial_errors = strict_validate_case(partial, reference, source)
        partial_coeff = partial["coefficients"]
        ratio_check = next(
            check
            for check in partial["checks"]
            if isinstance(check, dict) and check.get("name") == "ct_over_cd_equals_area_ratio"
        )
        rows.append(
            {
                "name": name,
                "source_hash_match": source_hash_match,
                "strict_repaired_case_valid": not strict_errors,
                "strict_repaired_errors": strict_errors,
                "max_physical_coefficient_relative_difference": max_relative_difference,
                "ct_ref_wsa": reference["ct_ref_wsa"],
                "ct_ref_analytic": reference["ct_ref_analytic"],
                "correct_anchor_rel_err_pct": repaired["coefficients"]["ct_tail_anchor_rel_err_pct"],
                "x152_partial_repair_accepted_by_x152": not x152.validate_analytic_case(partial, reference),
                "x152_partial_repair_strict_error_count": len(partial_errors),
                "x152_partial_repair_strict_errors": partial_errors[:8],
                "x152_partial_normalization_increase_pct": partial_coeff["normalization_increase_pct"],
                "expected_normalization_increase_pct": repaired["coefficients"]["normalization_increase_pct"],
                "x152_partial_ratio_check_actual": ratio_check["actual"],
                "expected_ratio_check_actual": repaired["coefficients"]["area_ratio_pi_dl_over_analytic"],
            }
        )
    return {
        "cases": rows,
        "n_cases": len(rows),
        "n_source_hash_matches": sum(row["source_hash_match"] for row in rows),
        "n_strict_repaired_valid": sum(row["strict_repaired_case_valid"] for row in rows),
        "n_x152_partial_repairs_rejected_by_x153": sum(
            row["x152_partial_repair_strict_error_count"] > 0 for row in rows
        ),
        "max_physical_coefficient_relative_difference": max(
            row["max_physical_coefficient_relative_difference"] for row in rows
        ),
    }


def build_payload() -> dict[str, Any]:
    _verify_target_identity()
    case_payload = load_json(REPO_ROOT / CASE_REL)
    x48_payload = load_json(REPO_ROOT / X48_REL)
    target = load_json(REPO_ROOT / X152_SNAPSHOT_REL)
    reference = _reference_inputs(case_payload, x48_payload)
    source_cases = {str(case["name"]): case for case in x48_payload["cases"]}
    target_cases = {str(case["name"]): case for case in target["cases"]}
    first_name = sorted(source_cases)[0]
    base = strict_repair_case(target_cases[first_name], reference, source_cases[first_name])
    mutation_suite = run_mutation_suite(base, reference, source_cases[first_name])
    legal_controls = build_legal_controls(base, reference, source_cases[first_name])
    recompute = independent_recompute(target, x48_payload, reference)
    findings = [
        {
            "id": "X153-F1",
            "severity": "major",
            "blocking": True,
            "likelihood": "certain",
            "scope": "X152 validate_analytic_case and downstream analytic-basis evidence consumers",
            "finding": (
                "X152 falsely accepts 23/24 predeclared semantic, provenance, geometric, "
                "dynamic-pressure, summary, and label mutations."
            ),
            "evidence": {
                "n_mutations": mutation_suite["n_mutations"],
                "n_x152_false_accept": mutation_suite["n_x152_false_accept"],
                "n_x152_correct_rejection": mutation_suite["n_x152_correct_rejection"],
                "n_x153_strict_rejected": mutation_suite["n_x153_strict_rejected"],
            },
            "remediation": (
                "Replace the partial checker with a validator that recomputes every coefficient "
                "and derived field from archived raw force, rho0, u_in, hull length, canonical "
                "areas, frozen reference, and source metadata."
            ),
        },
        {
            "id": "X153-F2",
            "severity": "major",
            "blocking": True,
            "likelihood": "certain",
            "scope": "X152 numeric conversion and CLI evidence checking",
            "finding": (
                "X152 raises an uncaught OverflowError for a giant JSON integer instead of "
                "returning a fail-closed verdict."
            ),
            "evidence": {
                "mutation": "ct_ref_giant_integer",
                "exception": "OverflowError",
                "n_x152_uncaught_crash": mutation_suite["n_x152_uncaught_crash"],
            },
            "remediation": "Catch numeric overflow at the scalar boundary and return a validation error.",
        },
        {
            "id": "X153-F3",
            "severity": "major",
            "blocking": True,
            "likelihood": "certain",
            "scope": "X152 repair_case_reference_basis legal control",
            "finding": (
                "The X152 repaired legal control is still not fully repaired: all four cases retain "
                "the ambiguous normalization_increase_pct value and the stale WSA-basis C_T/C_D check."
            ),
            "evidence": {
                "n_partial_repairs_rejected_by_x153": recompute["n_x152_partial_repairs_rejected_by_x153"],
                "n_cases": recompute["n_cases"],
                "recorded_normalization_increase_pct": recompute["cases"][0]["x152_partial_normalization_increase_pct"],
                "expected_normalization_increase_pct": recompute["cases"][0]["expected_normalization_increase_pct"],
                "recorded_ratio_check_actual": recompute["cases"][0]["x152_partial_ratio_check_actual"],
                "expected_ratio_check_actual": recompute["cases"][0]["expected_ratio_check_actual"],
            },
            "remediation": (
                "Recompute normalization_increase_pct as 100*(S_WSA/S_analytic-1), update the "
                "embedded C_T/C_D check to the analytic-area ratio, and validate both."
            ),
        },
        {
            "id": "X153-F4",
            "severity": "info",
            "blocking": False,
            "likelihood": "certain",
            "scope": "X150 force migration algebra",
            "finding": (
                "The physical coefficient migration is independently reproduced within floating-point "
                "roundoff; the defects are in evidence validation and derived-field semantics."
            ),
            "evidence": {
                "n_cases": recompute["n_cases"],
                "max_physical_coefficient_relative_difference": recompute[
                    "max_physical_coefficient_relative_difference"
                ],
            },
            "remediation": "Retain the force-invariance regression tests and add the stricter X153 gate.",
        },
    ]
    source_files = {
        rel.as_posix(): _sha256_file(REPO_ROOT / rel)
        for rel in (
            CASE_REL,
            X48_REL,
            X152_SNAPSHOT_REL,
            X152_CODE_REL,
            X152_TEST_REL,
            X152_EVIDENCE_REL,
            X152_REPRO_REL,
            PREREG_REL,
            Path("tools/suboff_accuracy/x153_audit_x152.py"),
            Path("tools/suboff_accuracy/x153_test_audit_x152.py"),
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
            "n_x152_false_accept": mutation_suite["n_x152_false_accept"],
            "n_x152_correct_rejection": mutation_suite["n_x152_correct_rejection"],
            "n_x152_uncaught_crash": mutation_suite["n_x152_uncaught_crash"],
            "n_x153_strict_rejected": mutation_suite["n_x153_strict_rejected"],
            "n_legal_controls": legal_controls["n_controls"],
            "n_x153_legal_controls_accepted": legal_controls["n_x153_accepted"],
            "n_x152_partial_repairs_rejected_by_x153": recompute[
                "n_x152_partial_repairs_rejected_by_x153"
            ],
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
            "X152's 16/16 mutation result is reproducible but does not establish strictness outside its own mutation list.",
            "X152's repaired legal control is accepted by X152 but still contains stale and ambiguous derived fields.",
            "No physical C_T accuracy or stationarity claim is made by this audit.",
        ],
        "checks_not_run": [
            "No flow-solver step or new force history was produced.",
            "Stationarity and the frozen three-part statistical gate were not assessed.",
            "No physical C_T error against the SUBOFF experiment was evaluated.",
            "No different-model or human review was performed; the reviewer shares the author's model family.",
            "No concurrency, permissions, rollback, or resource-exhaustion test was performed.",
            "Archived source-file hashes were compared to the X48 transcription; the original text files are not present in this repository snapshot.",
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
        "# X153 — adversarial audit of the X152 analytic-basis strict gate",
        "",
        "## Scope, identity, and independence",
        "",
        f"Target commit: `{payload['target']['commit']}`.",
        "The review reconstructs the validation path from source, raw archived forces, the frozen reference inputs, and the committed X152 artifacts. The reviewer shares the author's model family; independence is limited to separate implementation and raw-artifact replay.",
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
        "| case | source hashes | strict repair valid | max physical coefficient rel. err. | X152 partial repair strict errors |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in recompute["cases"]:
        lines.append(
            f"| {row['name']} | {row['source_hash_match']} | {row['strict_repaired_case_valid']} | "
            f"{row['max_physical_coefficient_relative_difference']:.3e} | "
            f"{row['x152_partial_repair_strict_error_count']} |"
        )
    lines.extend(
        [
            "",
            f"- Source-hash matches: **{summary['n_source_hash_matches']}/{summary['n_cases']}**.",
            f"- Maximum physical-coefficient relative difference: **{summary['max_physical_coefficient_relative_difference']:.3e}**.",
            f"- X152 partial repairs rejected by X153: **{summary['n_x152_partial_repairs_rejected_by_x153']}/{summary['n_cases']}**.",
            "",
            "## Predeclared mutation replay",
            "",
            f"- X152 false accepts: **{summary['n_x152_false_accept']}/{summary['n_mutations']}**.",
            f"- X152 correct rejections: **{summary['n_x152_correct_rejection']}/{summary['n_mutations']}**.",
            f"- X152 uncaught crashes: **{summary['n_x152_uncaught_crash']}/{summary['n_mutations']}**.",
            f"- X153 strict rejections: **{summary['n_x153_strict_rejected']}/{summary['n_mutations']}**.",
            f"- X153 legal controls accepted: **{summary['n_x153_legal_controls_accepted']}/{summary['n_legal_controls']}**.",
            "",
            "| mutation | X152 outcome | X153 strict rejected |",
            "|---|---|---:|",
        ]
    )
    for row in mutations["mutations"]:
        outcome = row["x152_outcome"]
        if row["x152_exception"]:
            outcome += f" ({row['x152_exception']})"
        lines.append(f"| {row['name']} | {outcome} | {row['x153_strict_rejected']} |")
    lines.extend(
        [
            "",
            "## Legal controls",
            "",
            "| control | X153 accepted | X152 outcome |",
            "|---|---:|---|",
        ]
    )
    for row in controls["controls"]:
        lines.append(f"| {row['name']} | {row['x153_strict_accepted']} | {row['x152_outcome']} |")
    lines.extend(["", "## Severity-ranked findings", ""])
    for finding in payload["findings"]:
        lines.append(f"### {finding['id']} — {finding['severity']}")
        lines.append("")
        lines.append(finding["finding"])
        lines.append("")
        lines.append(f"Remediation: {finding['remediation']}")
        lines.append("")
    lines.extend(["## Overstated claims", ""])
    lines.extend(f"- {item}" for item in payload["overstated_claims"])
    lines.extend(["", "## Error judgment", ""])
    lines.append(
        "The physical coefficient migration is reproduced within floating-point roundoff. "
        "The blocking defects are in the evidence gate: 23 invalid mutations are accepted, "
        "one numeric input crashes the gate, and the X152 repaired legal control retains stale fields. "
        "Physical C_T error versus the experiment is not evaluated."
    )
    lines.extend(["", "## Limitations and checks not run", ""])
    lines.extend(f"- {item}" for item in payload["checks_not_run"])
    lines.extend(["", "## Disposition", "", "**Request changes** to the X152 strict gate. Status: **待独立复核**.", ""])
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
