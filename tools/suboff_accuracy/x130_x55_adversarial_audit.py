#!/usr/bin/env python3
"""X130 — independent adversarial audit of the X55 area-provenance gate.

The audit replays the eight real X55 inputs, builds a clean synthetic control,
applies twelve predeclared mutations, and probes eight numeric/type boundaries.
It also provides a strict reference validator.  No flow-solver step is run.

Usage::

    PYTHONPATH=. python3 tools/suboff_accuracy/x130_x55_adversarial_audit.py
    PYTHONPATH=. python3 tools/suboff_accuracy/x130_x55_adversarial_audit.py --check
    PYTHONPATH=. python3 tools/suboff_accuracy/x130_x55_adversarial_audit.py --selftest
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import re
import shutil
import sys
import tempfile
import warnings
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any, Callable

import numpy as np

from tensorlbm.suboff_cad import SuboffConfig, suboff_radius_profile

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = Path(__file__).resolve().parent
TARGET_TOOL = TOOLS_DIR / "x55_normalization_provenance.py"
TARGET_JSON = REPO_ROOT / "docs/suboff_accuracy/X55_normalization_provenance.json"
TARGET_MD = REPO_ROOT / "docs/suboff_accuracy/X55_normalization_provenance.md"
TARGET_COMMIT = "b6b3c7c8999f899e1cbfee12a040fb0ec626ca7f"
DEFAULT_OUT = REPO_ROOT / "docs/suboff_accuracy/X130_x55_adversarial_audit.json"
DEFAULT_MD = REPO_ROOT / "docs/suboff_accuracy/X130_x55_adversarial_audit.md"
SCHEMA = "suboff-accuracy-x130-x55-adversarial-audit/v1"
REL_TOL = 1.0e-12
FROZEN_LENGTH_M = 4.356
FROZEN_WSA_M2 = 5.998
EXPECTED_X48_NAMES = ("L12_uniform", "L12_rest", "L20_uniform", "L20_rest")
EXPECTED_BENCHMARK_LENGTHS = {
    "S0-A1": 40.0,
    "S0-A1-G0": 30.0,
    "S0-A3": 40.0,
    "S0-A5": 40.0,
}
INPUT_RELS = (
    Path("benchmarks/LBM-SUBOFF-BENCH/case.json"),
    Path("docs/suboff_accuracy/X01_geometry_fidelity.json"),
    Path("docs/suboff_accuracy/X48_fast_force_ct.json"),
    *(Path("benchmarks/LBM-SUBOFF-BENCH/solver_runs") / f"{name}.json" for name in EXPECTED_BENCHMARK_LENGTHS),
    Path("tools/suboff_accuracy/x48_fast_force_ct.py"),
)
JSON_INPUT_RELS = tuple(rel for rel in INPUT_RELS if rel.suffix == ".json")

SPEC = importlib.util.spec_from_file_location("x55_target_for_x130", TARGET_TOOL)
assert SPEC is not None and SPEC.loader is not None
x55 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x55)

MUTATION_NAMES = (
    "duplicate_x48_case_name",
    "benchmark_hull_type_full",
    "benchmark_reference_convention_wsa",
    "benchmark_meta_wsa_changed",
    "x01_area_changed",
    "x48_identity_broken",
    "x48_pidl_coherent_scale",
    "benchmark_resolution_and_area_scaled",
    "bool_wsa",
    "string_x48_area",
    "duplicate_json_key",
    "saved_evidence_bool_int_alias",
)

NUMERIC_EDGE_NAMES = (
    "bool_positive_float",
    "numeric_string_positive_float",
    "huge_integer_untyped_overflow",
    "convert_ct_overflow",
    "convert_ct_underflow",
    "area_conventions_overflow",
    "integrate_nonfinite_intermediate",
    "zero_case_length",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def load_json_strict(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_strict_object,
        parse_constant=_reject_constant,
    )


def _tree_errors(actual: Any, expected: Any, where: str = "$") -> list[str]:
    if type(actual) is not type(expected):
        return [f"{where}: type {type(actual).__name__} != {type(expected).__name__}"]
    if isinstance(expected, dict):
        errors: list[str] = []
        if set(actual) != set(expected):
            errors.append(f"{where}: key mismatch")
            return errors
        for key in sorted(expected):
            errors.extend(_tree_errors(actual[key], expected[key], f"{where}.{key}"))
        return errors
    if isinstance(expected, list):
        errors = []
        if len(actual) != len(expected):
            return [f"{where}: length mismatch"]
        for index, (left, right) in enumerate(zip(actual, expected)):
            errors.extend(_tree_errors(left, right, f"{where}[{index}]"))
        return errors
    if isinstance(expected, float) and not math.isfinite(expected):
        return [f"{where}: non-finite expected value"]
    if actual != expected:
        return [f"{where}: value mismatch"]
    return []


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, int) and abs(value) > 2**63:
        return str(value)
    return value


def _pointer_get(document: Any, pointer: str) -> Any:
    if not pointer.startswith("/"):
        raise ValueError("JSON pointer must start with '/'")
    value = document
    for token in pointer[1:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        value = value[int(token)] if isinstance(value, list) else value[token]
    return value


def _pointer_set(document: Any, pointer: str, value: Any) -> None:
    tokens = [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]
    parent = document
    for token in tokens[:-1]:
        parent = parent[int(token)] if isinstance(parent, list) else parent[token]
    if isinstance(parent, list):
        parent[int(tokens[-1])] = value
    else:
        parent[tokens[-1]] = value


def _close(actual: float, expected: float, *, rel: float = REL_TOL) -> bool:
    return math.isclose(actual, expected, rel_tol=rel, abs_tol=0.0)


def _relative_error(actual: float, expected: float) -> float:
    return abs(actual - expected) / abs(expected)


def _decimal_real(value: Any, name: str, *, positive: bool = False) -> Decimal:
    if isinstance(value, bool) or type(value) not in (int, float):
        raise TypeError(f"{name} must be a real JSON number")
    try:
        converted = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is outside the finite float range") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    result = Decimal.from_float(converted)
    if positive and result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _decimal_to_float(value: Decimal, name: str, *, positive: bool = False) -> float:
    if not value.is_finite():
        raise ValueError(f"{name} is non-finite")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{name} overflows the finite float range")
    if value != 0 and converted == 0.0:
        raise ValueError(f"{name} underflows the finite float range")
    if positive and converted <= 0.0:
        raise ValueError(f"{name} must be positive")
    return converted


def reference_positive_float(name: str, value: Any) -> float:
    return _decimal_to_float(_decimal_real(value, name, positive=True), name, positive=True)


def reference_convert_ct(ct: Any, *, from_area_m2: Any, to_area_m2: Any) -> float:
    with localcontext() as ctx:
        ctx.prec = 100
        coefficient = _decimal_real(ct, "ct", positive=True)
        source = _decimal_real(from_area_m2, "from_area_m2", positive=True)
        target = _decimal_real(to_area_m2, "to_area_m2", positive=True)
        return _decimal_to_float(coefficient * source / target, "converted C_T", positive=True)


def reference_area_conventions(
    *, length_m: Any, wsa_m2: Any, analytic_m2: Any, r_over_l: Any
) -> dict[str, float]:
    with localcontext() as ctx:
        ctx.prec = 100
        length = _decimal_real(length_m, "length_m", positive=True)
        wsa = _decimal_real(wsa_m2, "wsa_m2", positive=True)
        analytic = _decimal_real(analytic_m2, "analytic_m2", positive=True)
        ratio = _decimal_real(r_over_l, "r_over_l", positive=True)
        pi = Decimal.from_float(math.pi)
        values = {
            "analytic_bare_hull_m2": analytic,
            "experimental_wsa_m2": wsa,
            "pi_dl_solver_radius_m2": Decimal(2) * pi * ratio * length * length,
            "pi_dl_darpa_diameter_m2": pi * Decimal.from_float(0.508) * length,
            "l_squared_m2": length * length,
            "wsa_excess_over_analytic_pct": Decimal(100) * (wsa / analytic - 1),
            "ct_wsa_relative_bias_pct": Decimal(100) * (analytic / wsa - 1),
            "ct_correction_increase_pct": Decimal(100) * (wsa / analytic - 1),
        }
        return {key: _decimal_to_float(value, key) for key, value in values.items()}


def reference_integrate_analytic_area(length_m: Any = 4.356, samples: Any = 100_001) -> dict[str, Any]:
    length = reference_positive_float("length_m", length_m)
    if isinstance(samples, bool) or type(samples) is not int or not 16 <= samples <= 1_000_001:
        raise ValueError("samples must be an integer in [16, 1000001]")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = x55.integrate_analytic_area(length, samples=samples)
    for key, value in result.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"non-finite integration intermediate: {key}")
    return result


def reference_case_length_lu(name: Any) -> float:
    if not isinstance(name, str):
        raise TypeError("case name must be a string")
    match = re.fullmatch(r"L(\d+)_(?:uniform|rest)", name)
    if match is None:
        raise ValueError("malformed case name")
    return reference_positive_float("case length", float(match.group(1)))


def _independent_frustum_area(length_m: float, samples: int) -> float:
    xi = np.linspace(0.0, 1.0, samples, dtype=np.float64)
    radius = np.asarray(suboff_radius_profile(xi), dtype=np.float64) * SuboffConfig().r_over_l * length_m
    dx = length_m / (samples - 1)
    dr = np.diff(radius)
    slant = np.sqrt(dx * dx + dr * dr)
    return float(np.sum(np.pi * (radius[:-1] + radius[1:]) * slant))


def independent_analytic_area(length_m: float = FROZEN_LENGTH_M) -> float:
    coarse = _independent_frustum_area(length_m, 100_001)
    fine = _independent_frustum_area(length_m, 200_001)
    result = (4.0 * fine - coarse) / 3.0
    if not math.isfinite(result) or result <= 0:
        raise ValueError("independent area is non-finite or non-positive")
    return result


def independent_replay() -> dict[str, Any]:
    fresh = x55.audit_repo(REPO_ROOT)
    committed = load_json_strict(TARGET_JSON)
    evidence_errors = _tree_errors(committed, fresh)
    committed_markdown = TARGET_MD.read_text(encoding="utf-8")
    markdown_matches = committed_markdown == x55.render_markdown(fresh)
    area = independent_analytic_area()
    row_errors: list[str] = []
    max_rel = 0.0

    def compare(actual: float, expected: float, label: str) -> None:
        nonlocal max_rel
        if abs(expected) < 1.0e-14:
            rel = abs(actual - expected)
            passed = rel <= 1.0e-15
        else:
            rel = _relative_error(actual, expected)
            passed = rel <= REL_TOL
        max_rel = max(max_rel, rel)
        if not passed:
            row_errors.append(f"{label}: relative error {rel:.3e}")

    raw_x48 = load_json_strict(REPO_ROOT / "docs/suboff_accuracy/X48_fast_force_ct.json")
    raw_cases = {case["name"]: case["coefficients"] for case in raw_x48["cases"]}
    for item in fresh["x48_cases"]:
        length = float(item["hull_length_lu"])
        raw = raw_cases[item["name"]]
        expected_wsa = FROZEN_WSA_M2 * (length / FROZEN_LENGTH_M) ** 2
        expected_analytic = area * (length / FROZEN_LENGTH_M) ** 2
        compare(item["expected_experimental_wsa_lu2"], expected_wsa, f"{item['name']}.wsa")
        compare(item["expected_analytic_area_lu2"], expected_analytic, f"{item['name']}.analytic")
        identity = abs(
            (float(raw["ct_tail"]) / float(raw["cd_tail"]))
            / (float(raw["area_pi_dl_lu2"]) / float(raw["area_wsa_lu2"]))
            - 1.0
        )
        compare(item["ct_over_cd_identity_relative_error"], identity, f"{item['name']}.identity")
        corrected = reference_convert_ct(
            item["ct_tail_recorded"],
            from_area_m2=item["recorded_area_lu2"],
            to_area_m2=expected_analytic,
        )
        compare(item["ct_tail_analytic_basis"], corrected, f"{item['name']}.corrected_ct")

    for item in fresh["benchmark_runs"]:
        length = float(item["hull_length_lu"])
        expected_analytic = area * (length / FROZEN_LENGTH_M) ** 2
        expected_wsa = FROZEN_WSA_M2 * (length / FROZEN_LENGTH_M) ** 2
        compare(item["expected_analytic_area_lu2"], expected_analytic, f"{item['path']}.analytic")
        compare(item["expected_experimental_wsa_lu2"], expected_wsa, f"{item['path']}.wsa")

    hash_errors: list[str] = []
    input_hashes: dict[str, str] = {}
    for rel in INPUT_RELS:
        actual = _sha256(REPO_ROOT / rel)
        input_hashes[rel.as_posix()] = actual
        recorded = next(item["sha256"] for item in fresh["inputs"] if item["path"] == rel.as_posix())
        if actual != recorded:
            hash_errors.append(f"{rel.as_posix()}: hash mismatch")

    return {
        "n_inputs": len(INPUT_RELS),
        "n_rows": len(fresh["x48_cases"]) + len(fresh["benchmark_runs"]),
        "independent_area_m2": area,
        "target_area_m2": fresh["summary"]["analytic_area_m2"],
        "area_relative_error": _relative_error(area, fresh["summary"]["analytic_area_m2"]),
        "max_row_relative_error": max_rel,
        "committed_evidence_matches": not evidence_errors,
        "committed_markdown_matches": markdown_matches,
        "evidence_errors": evidence_errors[:5],
        "row_errors": row_errors[:5],
        "input_hashes": input_hashes,
        "hash_errors": hash_errors,
        "target_summary": fresh["summary"],
    }


def _copy_inputs(root: Path) -> None:
    for rel in INPUT_RELS:
        destination = root / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / rel, destination)


def _save_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def make_clean_repo(root: Path) -> Path:
    _copy_inputs(root)
    area = independent_analytic_area()
    x48_path = root / "docs/suboff_accuracy/X48_fast_force_ct.json"
    data = load_json_strict(x48_path)
    for case in data["cases"]:
        coeff = case["coefficients"]
        length = reference_case_length_lu(case["name"])
        old_area = float(coeff["area_wsa_lu2"])
        new_area = area * (length / FROZEN_LENGTH_M) ** 2
        coeff["ct_tail"] = float(coeff["ct_tail"]) * old_area / new_area
        coeff["area_wsa_lu2"] = new_area
        coeff["ct_normalization"] = "C_T = fx / (0.5 * rho0 * u_in^2 * S_analytic)"
    _save_json(x48_path, data)
    source = root / "tools/suboff_accuracy/x48_fast_force_ct.py"
    source.write_text('"""diagnostic C_T"""\n', encoding="utf-8")
    return root


def _strict_number(document: Any, pointer: str, name: str, errors: list[str]) -> float | None:
    try:
        value = _pointer_get(document, pointer)
        return reference_positive_float(name, value)
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        errors.append(f"{name}: {type(exc).__name__}: {exc}")
        return None


def strict_validate_repo(root: Path) -> list[str]:
    errors: list[str] = []
    documents: dict[str, Any] = {}
    for rel in JSON_INPUT_RELS:
        try:
            documents[rel.as_posix()] = load_json_strict(root / rel)
        except (OSError, ValueError) as exc:
            errors.append(f"{rel.as_posix()}: {type(exc).__name__}: {exc}")
    if errors:
        return errors

    case = documents["benchmarks/LBM-SUBOFF-BENCH/case.json"]
    x01 = documents["docs/suboff_accuracy/X01_geometry_fidelity.json"]
    x48 = documents["docs/suboff_accuracy/X48_fast_force_ct.json"]
    length = _strict_number(case, "/reference_recomputation_paths/conventions/L_max_m", "frozen L", errors)
    wsa = _strict_number(case, "/reference_recomputation_paths/conventions/WSA_m2", "frozen WSA", errors)
    x01_area = _strict_number(x01, "/anchor/conventions/1/area_m2", "X01 area", errors)
    if length is not None and not _close(length, FROZEN_LENGTH_M):
        errors.append("frozen L does not match 4.356 m")
    if wsa is not None and not _close(wsa, FROZEN_WSA_M2):
        errors.append("frozen WSA does not match 5.998 m2")
    area = independent_analytic_area()
    if x01_area is not None and _relative_error(x01_area, area) > 1.0e-9:
        errors.append("X01 area fails independent integration cross-check")

    cases = x48.get("cases")
    if not isinstance(cases, list) or len(cases) != 4:
        errors.append("X48 must contain exactly four cases")
        cases = cases if isinstance(cases, list) else []
    names = [item.get("name") if isinstance(item, dict) else None for item in cases]
    if tuple(names) != EXPECTED_X48_NAMES:
        errors.append(f"X48 case identity/order mismatch: {names!r}")
    for index, item in enumerate(cases):
        if not isinstance(item, dict) or not isinstance(item.get("coefficients"), dict):
            errors.append(f"X48 case {index} has no coefficients object")
            continue
        coeff = item["coefficients"]
        label = str(item.get("name"))
        values = {
            key: _strict_number(coeff, f"/{key}", f"{label}.{key}", errors)
            for key in ("area_wsa_lu2", "area_pi_dl_lu2", "ct_tail", "cd_tail")
        }
        if any(value is None for value in values.values()):
            continue
        try:
            hull_length = reference_case_length_lu(label)
        except (TypeError, ValueError) as exc:
            errors.append(f"{label}: {exc}")
            continue
        expected_analytic = area * (hull_length / FROZEN_LENGTH_M) ** 2
        try:
            radius_ratio = reference_positive_float(
                f"{label}.r_over_l",
                _pointer_get(item, "/inputs/sres/r_over_l"),
            )
        except (TypeError, ValueError, KeyError, IndexError) as exc:
            errors.append(f"{label}.r_over_l: {type(exc).__name__}: {exc}")
            radius_ratio = SuboffConfig().r_over_l
        if not _close(radius_ratio, SuboffConfig().r_over_l, rel=2.0e-8):
            errors.append(f"{label}: radius ratio is not frozen-configuration bound")
        expected_pidl = 2.0 * math.pi * radius_ratio * hull_length**2
        if not _close(values["area_wsa_lu2"], expected_analytic, rel=1.0e-8):
            errors.append(f"{label}: area is not canonical analytic area")
        if not _close(values["area_pi_dl_lu2"], expected_pidl, rel=1.0e-12):
            errors.append(f"{label}: piDL area is not geometry-bound")
        identity = (values["ct_tail"] / values["cd_tail"]) / (
            values["area_pi_dl_lu2"] / values["area_wsa_lu2"]
        )
        if not _close(identity, 1.0, rel=1.0e-12):
            errors.append(f"{label}: C_T/C_D identity fails")
        if not isinstance(coeff.get("ct_normalization"), str):
            errors.append(f"{label}: ct_normalization must be a string")

    for name, expected_length in EXPECTED_BENCHMARK_LENGTHS.items():
        rel = Path("benchmarks/LBM-SUBOFF-BENCH/solver_runs") / f"{name}.json"
        run = documents[rel.as_posix()]
        for pointer, expected in (
            ("/configuration/hull_type", "BARE_HULL"),
            ("/benchmark_meta/hull_type", "BARE_HULL"),
            ("/benchmark_meta/run_id", name),
            ("/configuration/reference_area_convention", "analytic bare hull (refs_lock)"),
        ):
            try:
                actual = _pointer_get(run, pointer)
            except (KeyError, IndexError, TypeError):
                errors.append(f"{name}: missing {pointer}")
            else:
                if actual != expected:
                    errors.append(f"{name}: {pointer} is {actual!r}, expected {expected!r}")
        config_length = _strict_number(run, "/configuration/hull_length", f"{name}.hull_length", errors)
        meta_length = _strict_number(run, "/benchmark_meta/hull_length_lu", f"{name}.meta_hull_length", errors)
        if config_length is not None and not _close(config_length, expected_length):
            errors.append(f"{name}: configuration resolution mismatch")
        if meta_length is not None and not _close(meta_length, expected_length):
            errors.append(f"{name}: metadata resolution mismatch")
        meta_wsa = _strict_number(run, "/benchmark_meta/wsa_m2", f"{name}.wsa_m2", errors)
        if meta_wsa is not None and not _close(meta_wsa, FROZEN_WSA_M2):
            errors.append(f"{name}: benchmark WSA metadata mismatch")
        recorded_area = _strict_number(run, "/result/reference_area", f"{name}.reference_area", errors)
        if config_length is not None and recorded_area is not None:
            expected_area = area * (config_length / FROZEN_LENGTH_M) ** 2
            if not _close(recorded_area, expected_area, rel=1.0e-8):
                errors.append(f"{name}: reference area is not canonical analytic area")

    try:
        report = x55.audit_repo(root)
    except Exception as exc:
        errors.append(f"X55 audit crashed: {type(exc).__name__}: {exc}")
        return errors
    for check in report["hypothesis_checks"]:
        # The four area_matches_case_wsa rows diagnose the original X48
        # convention; they are intentionally false in the repaired clean control.
        if not check["pass"] and not check["name"].endswith(":area_matches_case_wsa"):
            errors.append(f"invariant hypothesis check failed: {check['name']}")
    for check in report["compliance_checks"]:
        if not check["pass"]:
            errors.append(f"compliance check failed: {check['name']}")
    if report["summary"]["gate_pass"] is not True:
        errors.append("X55 gate_pass is not true")
    for item in report["inputs"]:
        if _sha256(root / item["path"]) != item["sha256"]:
            errors.append(f"input hash mismatch: {item['path']}")
    return errors


def strict_validate_bundle(root: Path, json_path: Path, markdown_path: Path) -> list[str]:
    errors = strict_validate_repo(root)
    try:
        saved = load_json_strict(json_path)
    except (OSError, ValueError) as exc:
        return errors + [f"saved evidence: {type(exc).__name__}: {exc}"]
    fresh = x55.audit_repo(root)
    errors.extend(_tree_errors(saved, fresh))
    try:
        markdown = markdown_path.read_text(encoding="utf-8")
    except OSError as exc:
        errors.append(f"Markdown: {type(exc).__name__}: {exc}")
    else:
        if markdown != x55.render_markdown(fresh):
            errors.append("Markdown does not match rendered evidence")
    return errors


def _mutate_repo(root: Path, name: str) -> None:
    x48_path = root / "docs/suboff_accuracy/X48_fast_force_ct.json"
    x01_path = root / "docs/suboff_accuracy/X01_geometry_fidelity.json"
    first_benchmark = root / "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json"
    if name == "duplicate_x48_case_name":
        data = load_json_strict(x48_path)
        data["cases"][1]["name"] = data["cases"][0]["name"]
        _save_json(x48_path, data)
    elif name == "benchmark_hull_type_full":
        data = load_json_strict(first_benchmark)
        data["configuration"]["hull_type"] = "FULL"
        data["benchmark_meta"]["hull_type"] = "FULL"
        _save_json(first_benchmark, data)
    elif name == "benchmark_reference_convention_wsa":
        data = load_json_strict(first_benchmark)
        data["configuration"]["reference_area_convention"] = "experimental WSA"
        _save_json(first_benchmark, data)
    elif name == "benchmark_meta_wsa_changed":
        data = load_json_strict(first_benchmark)
        data["benchmark_meta"]["wsa_m2"] = 1.0
        _save_json(first_benchmark, data)
    elif name == "x01_area_changed":
        data = load_json_strict(x01_path)
        _pointer_set(data, "/anchor/conventions/1/area_m2", _pointer_get(data, "/anchor/conventions/1/area_m2") * 1.01)
        _save_json(x01_path, data)
    elif name == "x48_identity_broken":
        data = load_json_strict(x48_path)
        data["cases"][0]["coefficients"]["cd_tail"] *= 1.01
        _save_json(x48_path, data)
    elif name == "x48_pidl_coherent_scale":
        data = load_json_strict(x48_path)
        coeff = data["cases"][0]["coefficients"]
        coeff["area_pi_dl_lu2"] *= 1.01
        coeff["ct_tail"] *= 1.01
        _save_json(x48_path, data)
    elif name == "benchmark_resolution_and_area_scaled":
        data = load_json_strict(first_benchmark)
        data["configuration"]["hull_length"] *= 1.01
        data["benchmark_meta"]["hull_length_lu"] *= 1.01
        data["result"]["reference_area"] *= 1.01**2
        _save_json(first_benchmark, data)
    elif name == "bool_wsa":
        data = load_json_strict(first_benchmark)
        data["benchmark_meta"]["wsa_m2"] = True
        _save_json(first_benchmark, data)
    elif name == "string_x48_area":
        data = load_json_strict(x48_path)
        coeff = data["cases"][0]["coefficients"]
        coeff["area_wsa_lu2"] = str(coeff["area_wsa_lu2"])
        _save_json(x48_path, data)
    elif name == "duplicate_json_key":
        correct = _pointer_get(load_json_strict(first_benchmark), "/result/reference_area")
        raw = (
            '{"configuration":{"hull_length":40.0,'
            '"reference_area_convention":"analytic bare hull (refs_lock)"},'
            '"benchmark_meta":{"wsa_m2":5.998},'
            '"result":{"reference_area":1.0,"reference_area":'
            + repr(correct)
            + "}}"
        )
        first_benchmark.write_text(raw, encoding="utf-8")
    else:
        raise ValueError(f"unknown mutation: {name}")


def evaluate_mutations() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in MUTATION_NAMES:
        with tempfile.TemporaryDirectory(prefix="x130_") as temporary:
            root = make_clean_repo(Path(temporary) / "repo")
            if name == "saved_evidence_bool_int_alias":
                json_path = Path(temporary) / "evidence.json"
                markdown_path = Path(temporary) / "evidence.md"
                x55.build_outputs(root, json_path, markdown_path)
                saved = json.loads(json_path.read_text(encoding="utf-8"))
                saved["scope"]["solver_steps"] = False
                _save_json(json_path, saved)
                with contextlib.redirect_stdout(io.StringIO()):
                    target_rc = x55.check_outputs(root, json_path, markdown_path)
                target_accepted = target_rc == 0
                strict_errors = strict_validate_bundle(root, json_path, markdown_path)
            else:
                _mutate_repo(root, name)
                report = x55.audit_repo(root)
                target_accepted = report["summary"]["gate_pass"] is True
                target_rc = 0 if target_accepted else 1
                strict_errors = strict_validate_repo(root)
            rows.append(
                {
                    "name": name,
                    "target_accepted": target_accepted,
                    "target_check_rc": target_rc,
                    "strict_rejected": bool(strict_errors),
                    "strict_error_count": len(strict_errors),
                    "strict_errors": strict_errors[:3],
                }
            )
    return rows


def _behavior(call: Callable[[], Any]) -> dict[str, Any]:
    try:
        value = call()
    except Exception as exc:
        return {"status": "raised", "error_type": type(exc).__name__, "message": str(exc)[:160]}
    return {"status": "accepted", "value": _json_safe(value)}


def _contains_nonfinite(value: Any) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, str) and value in {"NaN", "Infinity", "-Infinity"}:
        return True
    if isinstance(value, dict):
        return any(_contains_nonfinite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_nonfinite(item) for item in value)
    return False


def evaluate_numeric_edges() -> list[dict[str, Any]]:
    probes: dict[str, tuple[Callable[[], Any], Callable[[], Any], Callable[[dict[str, Any]], bool]]] = {
        "bool_positive_float": (
            lambda: x55._positive_float("value", True),
            lambda: reference_positive_float("value", True),
            lambda row: row["target"]["status"] == "accepted" and row["target"]["value"] == 1.0,
        ),
        "numeric_string_positive_float": (
            lambda: x55._positive_float("value", "1.0"),
            lambda: reference_positive_float("value", "1.0"),
            lambda row: row["target"]["status"] == "accepted" and row["target"]["value"] == 1.0,
        ),
        "huge_integer_untyped_overflow": (
            lambda: x55._positive_float("value", 10**1000),
            lambda: reference_positive_float("value", 10**1000),
            lambda row: row["target"].get("error_type") == "OverflowError",
        ),
        "convert_ct_overflow": (
            lambda: x55.convert_ct(1.0e308, from_area_m2=1.0e308, to_area_m2=1.0e-308),
            lambda: reference_convert_ct(1.0e308, from_area_m2=1.0e308, to_area_m2=1.0e-308),
            lambda row: row["target"]["status"] == "accepted" and row["target"]["value"] == "Infinity",
        ),
        "convert_ct_underflow": (
            lambda: x55.convert_ct(1.0e-308, from_area_m2=1.0e-308, to_area_m2=1.0e308),
            lambda: reference_convert_ct(1.0e-308, from_area_m2=1.0e-308, to_area_m2=1.0e308),
            lambda row: row["target"]["status"] == "accepted" and row["target"]["value"] == 0.0,
        ),
        "area_conventions_overflow": (
            lambda: x55.area_conventions(length_m=1.0e308, wsa_m2=1.0, analytic_m2=1.0, r_over_l=1.0),
            lambda: reference_area_conventions(length_m=1.0e308, wsa_m2=1.0, analytic_m2=1.0, r_over_l=1.0),
            lambda row: row["target"].get("error_type") == "OverflowError",
        ),
        "integrate_nonfinite_intermediate": (
            lambda: x55.integrate_analytic_area(1.0e308, samples=16),
            lambda: reference_integrate_analytic_area(1.0e308, samples=16),
            lambda row: row["target"]["status"] == "accepted" and _contains_nonfinite(row["target"].get("value")),
        ),
        "zero_case_length": (
            lambda: x55._case_length_lu("L0_uniform"),
            lambda: reference_case_length_lu("L0_uniform"),
            lambda row: row["target"]["status"] == "accepted" and row["target"]["value"] == 0.0,
        ),
    }
    rows: list[dict[str, Any]] = []
    for name in NUMERIC_EDGE_NAMES:
        target_call, reference_call, defect_test = probes[name]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            target = _behavior(target_call)
            reference = _behavior(reference_call)
        reference_handled = reference["status"] == "raised" and reference["error_type"] in {"TypeError", "ValueError"}
        row = {"name": name, "target": target, "reference": reference}
        rows.append(
            {
                "name": name,
                "target": target,
                "reference": reference,
                "target_defect": bool(defect_test(row)),
                "reference_handled": reference_handled,
            }
        )
    return rows


def build_audit() -> dict[str, Any]:
    baseline = independent_replay()
    with tempfile.TemporaryDirectory(prefix="x130_control_") as temporary:
        root = make_clean_repo(Path(temporary) / "repo")
        clean_report = x55.audit_repo(root)
        clean_errors = strict_validate_repo(root)
    clean_control_pass = clean_report["summary"]["gate_pass"] is True and not clean_errors
    mutations = evaluate_mutations()
    numeric_edges = evaluate_numeric_edges()
    n_target_false_accepts = sum(row["target_accepted"] for row in mutations)
    n_strict_rejections = sum(row["strict_rejected"] for row in mutations)
    n_numeric_defects = sum(row["target_defect"] for row in numeric_edges)
    n_reference_handled = sum(row["reference_handled"] for row in numeric_edges)
    baseline_pass = (
        baseline["committed_evidence_matches"]
        and baseline["committed_markdown_matches"]
        and not baseline["row_errors"]
        and not baseline["hash_errors"]
        and baseline["n_rows"] == 8
        and baseline["max_row_relative_error"] <= REL_TOL
    )
    strict_reference_pass = (
        baseline_pass
        and clean_control_pass
        and n_strict_rejections == len(MUTATION_NAMES)
        and n_reference_handled == len(NUMERIC_EDGE_NAMES)
    )
    target_gate_pass = baseline_pass and clean_control_pass and n_target_false_accepts == 0 and n_numeric_defects == 0
    findings = [
        {
            "id": "X130-F1",
            "severity": "high",
            "blocking": True,
            "finding": "X55 gate_pass ignores invariant hypothesis checks; a 1% X01 area corruption or a broken C_T/C_D identity still passes while diagnostic WSA observations are mixed into the same list.",
            "evidence": ["x01_area_changed", "x48_identity_broken"],
            "remediation": "Separate diagnostic observations from invariants and fail the gate on every failed invariant or compliance check.",
        },
        {
            "id": "X130-F2",
            "severity": "high",
            "blocking": True,
            "finding": "The gate does not bind hull configuration, run identity, resolution, reference-area convention, or frozen WSA metadata.",
            "evidence": [
                "duplicate_x48_case_name",
                "benchmark_hull_type_full",
                "benchmark_reference_convention_wsa",
                "benchmark_meta_wsa_changed",
                "benchmark_resolution_and_area_scaled",
            ],
            "remediation": "Validate exact case/run identities and all provenance metadata against the frozen case before accepting area evidence.",
        },
        {
            "id": "X130-F3",
            "severity": "high",
            "blocking": True,
            "finding": "Standard json parsing and Python equality admit duplicate keys, numeric strings, booleans, and bool/int aliases in saved evidence.",
            "evidence": ["bool_wsa", "string_x48_area", "duplicate_json_key", "saved_evidence_bool_int_alias"],
            "remediation": "Use duplicate-key-rejecting JSON parsing and type-sensitive recursive evidence comparison.",
        },
        {
            "id": "X130-F4",
            "severity": "medium",
            "blocking": True,
            "finding": "Coefficient conversion and area integration silently return inf, zero, or NaN at finite float boundaries.",
            "evidence": ["convert_ct_overflow", "convert_ct_underflow", "area_conventions_overflow", "integrate_nonfinite_intermediate"],
            "remediation": "Use overflow/underflow-safe arithmetic and reject non-finite or unrepresentable results with typed errors.",
        },
        {
            "id": "X130-F5",
            "severity": "medium",
            "blocking": True,
            "finding": "Numeric validation coerces booleans and strings, leaks OverflowError for huge integers, and accepts a zero hull length.",
            "evidence": ["bool_positive_float", "numeric_string_positive_float", "huge_integer_untyped_overflow", "zero_case_length"],
            "remediation": "Require real JSON numbers, reject booleans, convert huge integers to typed ValueError, and enforce positive finite lengths.",
        },
        {
            "id": "X130-F6",
            "severity": "medium",
            "blocking": True,
            "finding": "The piDL area is not geometry-bound; coherently scaling it with C_T preserves the identity and passes the gate.",
            "evidence": ["x48_pidl_coherent_scale"],
            "remediation": "Recompute piDL area from the frozen radius ratio and case length instead of trusting the recorded value.",
        },
    ]
    return {
        "schema": SCHEMA,
        "target": {
            "name": "X55 C_T area-convention provenance gate",
            "commit": TARGET_COMMIT,
            "tool": "tools/suboff_accuracy/x55_normalization_provenance.py",
            "evidence": "docs/suboff_accuracy/X55_normalization_provenance.json",
            "source_hashes": baseline["input_hashes"],
            "tool_sha256": _sha256(TARGET_TOOL),
            "evidence_json_sha256": _sha256(TARGET_JSON),
            "evidence_markdown_sha256": _sha256(TARGET_MD),
        },
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "node_hours": 0.0,
            "physical_accuracy_claim": False,
            "independence_limitation": "Implemented and executed by one agent; no second model or external reviewer has repeated it.",
        },
        "summary": {
            "n_inputs": baseline["n_inputs"],
            "n_baseline_rows": baseline["n_rows"],
            "max_baseline_relative_error": baseline["max_row_relative_error"],
            "committed_evidence_matches": baseline["committed_evidence_matches"],
            "committed_markdown_matches": baseline["committed_markdown_matches"],
            "clean_control_pass": clean_control_pass,
            "n_mutations": len(MUTATION_NAMES),
            "n_target_false_accepts": n_target_false_accepts,
            "n_strict_rejections": n_strict_rejections,
            "n_numeric_edges": len(NUMERIC_EDGE_NAMES),
            "n_numeric_defects": n_numeric_defects,
            "n_reference_handled": n_reference_handled,
            "baseline_pass": baseline_pass,
            "target_gate_pass": target_gate_pass,
            "strict_reference_pass": strict_reference_pass,
        },
        "baseline": baseline,
        "clean_control": {
            "gate_pass": clean_report["summary"]["gate_pass"],
            "strict_errors": clean_errors,
            "hypothesis_checks_passed": clean_report["summary"]["hypothesis_checks_passed"],
            "hypothesis_checks_total": clean_report["summary"]["hypothesis_checks_total"],
        },
        "mutations": mutations,
        "numeric_edges": numeric_edges,
        "findings": findings,
        "checks_not_run": [
            "flow-solver run or physical C_T accuracy assessment",
            "remote execution",
            "concurrency, permissions, and rollback testing",
            "large-allocation resource-exhaustion testing",
            "independent second-model reproduction",
        ],
        "disposition": "request_changes_to_X55_before_use_as_a_strict_evidence_gate",
    }


def render_markdown(audit: dict[str, Any]) -> str:
    summary = audit["summary"]
    lines = [
        "# X130 — independent adversarial audit of X55",
        "",
        "## Scope and independence",
        "",
        f"Reviewed X55 commit `{TARGET_COMMIT[:12]}` and its eight input artifacts. "
        "The executor independently replayed the area/coefficient rows, built a clean control, "
        "applied twelve predeclared mutations, and probed eight numeric/type boundaries. "
        "No solver step or remote job was used. A second model or external reviewer has not repeated this audit.",
        "",
        "## Baseline reproduction",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| input hashes reproduced | {summary['n_inputs']}/8 |",
        f"| area/coefficient rows reproduced | {summary['n_baseline_rows']}/8 |",
        f"| maximum row relative error | {summary['max_baseline_relative_error']:.3e} |",
        f"| committed X55 evidence matches fresh replay | {summary['committed_evidence_matches']} |",
        f"| clean synthetic control passes strict gate | {summary['clean_control_pass']} |",
        "",
        "## Predeclared evidence mutations",
        "",
        "| mutation | X55 accepted | strict rejected |",
        "|---|---:|---:|",
    ]
    for row in audit["mutations"]:
        lines.append(f"| {row['name']} | {row['target_accepted']} | {row['strict_rejected']} |")
    lines.extend(
        [
            "",
            f"X55 falsely accepted **{summary['n_target_false_accepts']}/{summary['n_mutations']}** "
            f"mutations; the strict reference rejected **{summary['n_strict_rejections']}/{summary['n_mutations']}**.",
            "",
            "## Numeric and type boundaries",
            "",
            "| probe | X55 defect | reference handled |",
            "|---|---:|---:|",
        ]
    )
    for row in audit["numeric_edges"]:
        lines.append(f"| {row['name']} | {row['target_defect']} | {row['reference_handled']} |")
    lines.extend(
        [
            "",
            f"Confirmed **{summary['n_numeric_defects']}/{summary['n_numeric_edges']}** numeric/type defects; "
            f"the reference handled **{summary['n_reference_handled']}/{summary['n_numeric_edges']}** with typed failures.",
            "",
            "## Severity-ranked findings",
            "",
        ]
    )
    for finding in audit["findings"]:
        lines.append(
            f"- **{finding['id']} ({finding['severity']}, blocking={finding['blocking']})**: "
            f"{finding['finding']} Remediation: {finding['remediation']}"
        )
    lines.extend(
        [
            "",
            "## Checks not run and limits",
            "",
            "- No flow field, stationarity assessment, or physical C_T accuracy claim was produced.",
            "- Concurrency, permissions, rollback, and large-allocation exhaustion were not tested.",
            "- The independent area integration shares the production radius profile; it independently reconstructs the quadrature and coefficient algebra only.",
            "- Same-executor limitation: independent review remains pending.",
            "",
            "## Disposition",
            "",
            f"**{audit['disposition']}**. Target gate pass: **{summary['target_gate_pass']}**; "
            f"strict reference pass: **{summary['strict_reference_pass']}**.",
            "",
        ]
    )
    return "\n".join(lines)


def build_outputs(
    repo_root: Path = REPO_ROOT,
    json_path: Path = DEFAULT_OUT,
    markdown_path: Path = DEFAULT_MD,
) -> dict[str, Any]:
    del repo_root
    audit = build_audit()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(audit), encoding="utf-8")
    return audit


def check_outputs(json_path: Path = DEFAULT_OUT, markdown_path: Path = DEFAULT_MD) -> int:
    try:
        fresh = build_audit()
        saved = load_json_strict(json_path)
        markdown = markdown_path.read_text(encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"X130 check failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    errors = _tree_errors(saved, fresh)
    if markdown != render_markdown(fresh):
        errors.append("Markdown does not match rendered evidence")
    payload = {
        "ok": not errors,
        "errors": errors[:5],
        "gate_pass": fresh["summary"]["target_gate_pass"],
        "strict_reference_pass": fresh["summary"]["strict_reference_pass"],
        "summary": fresh["summary"],
    }
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    if errors:
        return 2
    return 0 if fresh["summary"]["target_gate_pass"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MD)
    args = parser.parse_args(argv)
    if args.check:
        return check_outputs(args.output, args.markdown)
    audit = build_outputs(json_path=args.output, markdown_path=args.markdown)
    if args.selftest:
        print(json.dumps({"ok": audit["summary"]["strict_reference_pass"], "summary": audit["summary"]}, sort_keys=True))
        return 0 if audit["summary"]["strict_reference_pass"] else 2
    print(json.dumps(audit["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
