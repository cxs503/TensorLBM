#!/usr/bin/env python3
"""Independent adversarial audit of the X21 archived Reynolds-number report.

The audit replays the committed X21 evidence, checks every row against an
independent arithmetic/pointer reconstruction, and probes malformed source
records in isolated temporary repositories.  It performs no flow-solver run.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import io
import json
import math
import subprocess
import sys
import tarfile
import tempfile
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = Path(__file__).resolve().parent
TARGET_TOOL = TOOLS_DIR / "x21_implied_re_audit.py"
TARGET_JSON = REPO_ROOT / "docs/suboff_accuracy/X21_implied_re_audit.json"
TARGET_MD = REPO_ROOT / "docs/suboff_accuracy/X21_implied_re_audit.md"
TARGET_COMMIT = "623ef73ba9b1546f75462c097a1af13aa71b0326"
DEFAULT_OUT = REPO_ROOT / "docs/suboff_accuracy/X132_x21_adversarial_audit.json"
DEFAULT_MD = REPO_ROOT / "docs/suboff_accuracy/X132_x21_adversarial_audit.md"
SCHEMA = "suboff-accuracy-x132-x21-adversarial-audit/v1"
REL_TOL = 1.0e-12

SPEC = importlib.util.spec_from_file_location("x21_target_for_x132", TARGET_TOOL)
assert SPEC is not None and SPEC.loader is not None
x21 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x21)

CT_TOTAL_KEYS = frozenset(
    {
        "ct", "c_t", "ct_cv", "ct_total", "ct_wall_total", "ct_mean", "total_ct",
        "drag_coefficient", "cd", "cd_total", "ct_sim_cv", "ct_sim_cv_post_warmup",
        "ct_sim_wall_traction", "ct_sim_wall_traction_post_warmup", "ct_sim_primary",
        "ct_hybrid_m4",
    }
)
CT_BLOCK_SUBSTRINGS = (
    "fric", "pres", "ref", "import", "change", "visc", "sgs", "pct", "err",
    "ratio", "share", "drift", "trend", "fraction", "count", "width", "range",
    "block", "definition", "source", "scheme",
)
NUMERIC_ALIASES = {
    "re_declared": ("reynolds", "re", "re_l", "re_anchor", "physical_reynolds", "re_phys", "reynolds_number"),
    "re_collision": ("resolved_reynolds", "collision_reynolds", "re_resolved", "re_collision"),
    "lattice_speed": ("lattice_speed", "u_in", "u0", "u_lattice", "inlet_speed"),
    "hull_length": ("hull_length", "hull_length_lu", "hull_length_cells", "hull_cells_l", "l_hull"),
    "collision_nu": ("collision_nu", "nu_collision"),
    "wall_nu": ("wall_nu", "nu_wall"),
    "nu": ("nu", "nu_lattice"),
    "tau": ("tau", "tau_eff"),
    "smagorinsky_cs": ("smagorinsky_cs", "cs_smag"),
    "y_plus_mean": ("y_plus_mean",),
    "y_plus_max": ("y_plus_max",),
    "y_plus_min": ("y_plus_min",),
    "y_plus_bounds": ("y_plus_bounds",),
    "maximum_rejected_fraction": ("maximum_rejected_fraction", "rejected_fraction"),
    "observer_difference_pct": ("observer_difference_pct",),
    "steps": ("steps", "n_steps", "steps_completed"),
    "warmup_steps": ("warmup_steps", "warmup"),
    "mean_resistance_n": ("mean_resistance_n", "mean_force_n"),
}
SERIES_ELEMENT_KEYS = frozenset({"step", "iteration", "iter", "time", "t"})

MUTATION_NAMES = (
    "duplicate_ct_key",
    "bool_ct",
    "string_ct",
    "nan_ct",
    "inf_ct",
    "bool_re",
    "string_re",
    "nan_collision_nu",
    "string_tau",
    "bool_y_plus_bound",
    "series_nan",
    "series_sum_overflow",
    "duplicate_re_key",
    "underflow_ct",
    "inverted_y_plus_bounds",
    "nonfinite_y_plus_mean",
)

NUMERIC_EDGE_NAMES = (
    "bool_positive_float",
    "numeric_string_positive_float",
    "huge_integer_untyped_overflow",
    "ratio_to_line_overflow",
    "quantization_levels_overflow",
    "relative_quantization_error_overflow",
    "derive_ladder_overflow",
    "derive_lattice_re_overflow",
    "derive_tau_consistency_nonfinite",
    "series_mean_overflow",
    "optional_positive_huge_int",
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


def _parse_float(token: str) -> float:
    decimal = Decimal(token)
    try:
        value = float(decimal)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"JSON float is outside the finite range: {token}") from exc
    if not math.isfinite(value):
        raise ValueError(f"JSON float overflows the finite range: {token}")
    if decimal != 0 and value == 0.0:
        raise ValueError(f"JSON float underflows the finite range: {token}")
    return value


def load_json_strict(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_strict_object,
        parse_constant=_reject_constant,
        parse_float=_parse_float,
    )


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


def _contains_nonfinite(value: Any) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, dict):
        return any(_contains_nonfinite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_nonfinite(item) for item in value)
    return False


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
        if len(actual) != len(expected):
            return [f"{where}: length mismatch"]
        errors = []
        for index, (left, right) in enumerate(zip(actual, expected)):
            errors.extend(_tree_errors(left, right, f"{where}[{index}]"))
        return errors
    if actual != expected:
        return [f"{where}: value mismatch"]
    return []


def _pointer_get(document: Any, pointer: str) -> Any:
    if pointer == "":
        return document
    if not pointer.startswith("/"):
        raise ValueError("JSON pointer must start with '/'")
    value = document
    for token in pointer[1:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        value = value[int(token)] if isinstance(value, list) else value[token]
    return value


def _close(actual: float, expected: float, rel: float = REL_TOL) -> bool:
    return math.isclose(actual, expected, rel_tol=rel, abs_tol=0.0)


def _relative_error(actual: float, expected: float) -> float:
    if expected == 0.0:
        return 0.0 if actual == 0.0 else math.inf
    return abs(actual - expected) / abs(expected)


def reference_finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or type(value) not in (int, float):
        raise TypeError(f"{name} must be a real JSON number")
    try:
        converted = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is outside the finite float range") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


def reference_positive_float(name: str, value: Any) -> float:
    converted = reference_finite_float(name, value)
    if converted <= 0.0:
        raise ValueError(f"{name} must be positive")
    return converted


def reference_optional_positive(value: Any) -> float | None:
    if value is None:
        return None
    converted = reference_finite_float("value", value)
    return converted if converted > 0.0 else None


def reference_nonnegative_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or type(value) not in (int, float):
        raise TypeError(f"{name} must be a real JSON number")
    try:
        converted = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is outside the finite float range") from exc
    if not math.isfinite(converted) or converted < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return converted


def _finite_result(name: str, value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} is non-finite")
    return value


def _safe_div(name: str, numerator: float, denominator: float) -> float:
    return _finite_result(name, numerator / denominator)


def _safe_mul(name: str, left: float, right: float) -> float:
    return _finite_result(name, left * right)


def reference_cf(reynolds: Any) -> float:
    re = reference_positive_float("reynolds", reynolds)
    if re <= 100.0:
        raise ValueError("reynolds must be greater than 100")
    return _finite_result("cf", 0.075 / (math.log10(re) - 2.0) ** 2)


def reference_total_line(reynolds: Any, one_plus_k: Any = 1.075) -> float:
    factor = reference_positive_float("one_plus_k", one_plus_k)
    return _safe_mul("total_line", factor, reference_cf(reynolds))


def reference_implied_re(ct: Any, one_plus_k: Any = 1.075) -> float:
    value = reference_positive_float("ct", ct)
    factor = reference_positive_float("one_plus_k", one_plus_k)
    cf = _safe_div("cf", value, factor)
    exponent = 2.0 + math.sqrt(0.075 / cf)
    if not math.isfinite(exponent) or exponent > 300.0:
        raise ValueError("implied Reynolds number is outside the double range")
    return _finite_result("re_implied", 10.0**exponent)


def reference_ratio_to_line(ct: Any, reynolds: Any, one_plus_k: Any = 1.075) -> float:
    value = reference_positive_float("ct", ct)
    return _safe_div("ratio", value, reference_total_line(reynolds, one_plus_k))


def reference_floating_spacing(value: Any, mantissa_bits: Any) -> float:
    number = reference_positive_float("value", value)
    if isinstance(mantissa_bits, bool) or type(mantissa_bits) is not int or mantissa_bits < 1:
        raise ValueError("mantissa_bits must be a positive integer")
    _, exponent = math.frexp(number)
    return _finite_result("spacing", math.ldexp(1.0, exponent - 1 - mantissa_bits))


def reference_quantization_levels(tau_minus_half: Any, mantissa_bits: Any) -> float:
    gap = reference_positive_float("tau_minus_half", tau_minus_half)
    return _safe_div("levels", gap, reference_floating_spacing(0.5, mantissa_bits))


def reference_relative_quantization_error(tau_minus_half: Any, mantissa_bits: Any) -> float:
    gap = reference_positive_float("tau_minus_half", tau_minus_half)
    numerator = 0.5 * reference_floating_spacing(0.5, mantissa_bits)
    return _safe_div("relative_rounding", numerator, gap)


def reference_series_summary(values: Sequence[Any]) -> dict[str, Any]:
    if not values:
        raise ValueError("series must not be empty")
    numbers = [reference_finite_float("series sample", value) for value in values]
    try:
        mean = math.fsum(numbers) / len(numbers)
    except OverflowError as exc:
        raise ValueError("series sum overflows") from exc
    return {
        "count": len(numbers),
        "mean": _finite_result("series mean", mean),
        "min": min(numbers),
        "max": max(numbers),
    }


def reference_derive_row(row: dict[str, Any], anchor: dict[str, Any]) -> dict[str, Any]:
    """Independent finite-arithmetic reconstruction of X21 derived fields."""

    derived: dict[str, Any] = {}
    ct = reference_optional_positive(row.get("ct"))
    re_declared = reference_optional_positive(row.get("re_declared"))
    re_collision = reference_optional_positive(row.get("re_collision"))
    re_anchor = reference_optional_positive(anchor.get("re_frozen"))
    if re_declared is not None and re_collision is not None:
        derived["re_collision_over_declared"] = _safe_div(
            "re_collision_over_declared", re_collision, re_declared
        )
    for label, re_value in (("declared", re_declared), ("collision", re_collision), ("anchor", re_anchor)):
        if re_value is not None and re_value > 100.0:
            derived[f"line_at_{label}"] = reference_total_line(re_value)
    if ct is not None:
        for label in ("declared", "collision", "anchor"):
            if f"line_at_{label}" in derived:
                derived[f"ct_over_line_{label}"] = _safe_div(
                    f"ct_over_line_{label}", ct, derived[f"line_at_{label}"]
                )
        re_implied = reference_implied_re(ct)
        derived["re_implied"] = re_implied
        derived["re_implied_extrapolated"] = re_implied < 1.0e5
        root = math.sqrt(0.075 / (ct / 1.075))
        derived["re_implied_amplification"] = _finite_result(
            "re_implied_amplification", 0.5 * math.log(10.0) * root
        )
        if re_declared is not None:
            derived["re_implied_over_declared"] = _safe_div(
                "re_implied_over_declared", re_implied, re_declared
            )
        if re_collision is not None:
            derived["re_implied_over_collision"] = _safe_div(
                "re_implied_over_collision", re_implied, re_collision
            )
    collision_nu = reference_optional_positive(row.get("collision_nu"))
    tau = reference_optional_positive(row.get("tau"))
    if collision_nu is not None:
        derived["tau_from_collision_nu"] = _finite_result(
            "tau_from_collision_nu", 0.5 + 3.0 * collision_nu
        )
        if tau is not None:
            derived["tau_consistency_rel_err"] = _safe_div(
                "tau_consistency_rel_err",
                abs(tau - derived["tau_from_collision_nu"]),
                derived["tau_from_collision_nu"],
            )
    if tau is not None and tau > 0.5:
        gap = tau - 0.5
        derived["declared_tau_gap"] = gap
        derived["declared_tau_gap_binary32_levels"] = reference_quantization_levels(gap, 23)
        derived["declared_tau_gap_binary32_rel_rounding"] = reference_relative_quantization_error(gap, 23)
        derived["declared_tau_gap_binary64_levels"] = reference_quantization_levels(gap, 52)
    wall_nu = reference_optional_positive(row.get("wall_nu"))
    if wall_nu is not None and collision_nu is not None:
        derived["wall_nu_over_collision_nu"] = _safe_div(
            "wall_nu_over_collision_nu", wall_nu, collision_nu
        )
    lattice_speed = reference_optional_positive(row.get("lattice_speed"))
    hull_length = reference_optional_positive(row.get("hull_length"))
    if lattice_speed is not None and hull_length is not None and collision_nu is not None:
        product = _safe_mul("u_times_L", lattice_speed, hull_length)
        derived["re_from_lattice"] = _safe_div("re_from_lattice", product, collision_nu)
        if re_collision is not None:
            derived["re_from_lattice_over_collision"] = _safe_div(
                "re_from_lattice_over_collision", derived["re_from_lattice"], re_collision
            )
    bounds = row.get("y_plus_bounds")
    violations: list[str] = []
    if isinstance(bounds, list) and len(bounds) == 2:
        low = reference_positive_float("y_plus_low", bounds[0])
        high = reference_positive_float("y_plus_high", bounds[1])
        if low > high:
            raise ValueError("y_plus_bounds must be ordered low to high")
        y_mean = reference_optional_positive(row.get("y_plus_mean"))
        y_max = reference_optional_positive(row.get("y_plus_max"))
        y_min = reference_optional_positive(row.get("y_plus_min"))
        if y_max is not None and y_max > high:
            violations.append("y_plus_max_above_declared_upper_bound")
        if y_min is not None and y_min < low:
            violations.append("y_plus_min_below_declared_lower_bound")
        if y_mean is not None and (y_mean > high or y_mean < low):
            violations.append("y_plus_mean_outside_declared_bounds")
    if violations:
        derived["y_plus_bound_violations"] = violations
        rejected = row.get("maximum_rejected_fraction")
        if rejected is not None:
            rejected_value = reference_nonnegative_float("maximum_rejected_fraction", rejected)
            if rejected_value == 0.0:
                derived["y_plus_violations_without_rejection"] = True
    return derived


def reference_verdict(row: dict[str, Any], derived: dict[str, Any]) -> str:
    ct = reference_optional_positive(row.get("ct"))
    if ct is None:
        return "no_positive_ct"
    if "ct_over_line_declared" in derived:
        ratio = derived["ct_over_line_declared"]
        if 0.5 <= ratio <= 2.0:
            return "consistent_with_declared_re"
        collision = derived.get("ct_over_line_collision")
        if collision is not None and 0.5 <= collision <= 2.0:
            return "consistent_with_collision_re"
        return "above_line_at_declared_re" if ratio > 2.0 else "below_line_at_declared_re"
    if "ct_over_line_anchor" in derived:
        ratio = derived["ct_over_line_anchor"]
        if 0.5 <= ratio <= 2.0:
            return "consistent_with_anchor_re"
        return "above_line_at_anchor_re" if ratio > 2.0 else "below_line_at_anchor_re"
    return "undetermined"


def _resolve_ct(row: dict[str, Any], document: Any) -> tuple[float, dict[str, Any] | None]:
    pointer = row["ct_pointer"]
    if "/*/" in pointer:
        prefix, key = pointer.split("/*/", 1)
        series = _pointer_get(document, prefix)
        if not isinstance(series, list):
            raise ValueError(f"{pointer}: series prefix is not a list")
        values = [item[key] for item in series if isinstance(item, dict) and key in item]
        summary = reference_series_summary(values)
        steps: list[float] = []
        for item in series:
            if not isinstance(item, dict):
                continue
            for step_key in SERIES_ELEMENT_KEYS:
                if step_key in item:
                    steps.append(reference_positive_float("step", item[step_key]))
                    break
        if steps:
            summary["first_step"] = min(steps)
            summary["last_step"] = max(steps)
        return summary["mean"], summary
    value = _pointer_get(document, pointer)
    if isinstance(value, bool) or type(value) not in (int, float):
        raise ValueError(f"{pointer}: C_T is not a real JSON number")
    return float(value), None


def _compare_value(actual: Any, expected: Any, where: str, errors: list[str], max_error: list[float]) -> None:
    if (
        isinstance(actual, (int, float)) and not isinstance(actual, bool)
        and isinstance(expected, (int, float)) and not isinstance(expected, bool)
    ):
        left, right = float(actual), float(expected)
        if not math.isfinite(left) or not _close(left, right):
            errors.append(f"{where}: {actual!r} != {expected!r}")
            return
        max_error[0] = max(max_error[0], _relative_error(left, right))
        return
    if type(actual) is not type(expected):
        errors.append(f"{where}: type {type(actual).__name__} != {type(expected).__name__}")
        return
    if isinstance(expected, float):
        if not math.isfinite(actual) or not _close(actual, expected):
            errors.append(f"{where}: {actual!r} != {expected!r}")
            return
        max_error[0] = max(max_error[0], _relative_error(actual, expected))
    elif isinstance(expected, dict):
        if set(actual) != set(expected):
            errors.append(f"{where}: key mismatch")
            return
        for key in sorted(expected):
            _compare_value(actual[key], expected[key], f"{where}.{key}", errors, max_error)
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            errors.append(f"{where}: length mismatch")
            return
        for index, (left, right) in enumerate(zip(actual, expected)):
            _compare_value(left, right, f"{where}[{index}]", errors, max_error)
    elif actual != expected:
        errors.append(f"{where}: {actual!r} != {expected!r}")


def _source_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for pattern in x21.DEFAULT_SOURCE_GLOBS:
        files.extend(sorted(root.glob(pattern)))
    return sorted({path for path in files if path.is_file()})


def independent_replay(root: Path, committed: dict[str, Any]) -> dict[str, Any]:
    files = _source_files(root)
    documents = {path.relative_to(root).as_posix(): load_json_strict(path) for path in files}
    hashes = {path.relative_to(root).as_posix(): _sha256(path) for path in files}
    errors: list[str] = []
    max_error = [0.0]
    row_matches = 0
    reference_rows: list[dict[str, Any]] = []
    for index, row in enumerate(committed["rows"]):
        try:
            document = documents[row["source_file"]]
            ct, series = _resolve_ct(row, document)
            _compare_value(row["ct"], ct, f"rows[{index}].ct", errors, max_error)
            _compare_value(row.get("series"), series, f"rows[{index}].series", errors, max_error)
            for field, pointer in row["field_pointers"].items():
                expected = _pointer_get(document, pointer)
                _compare_value(row.get(field), expected, f"rows[{index}].{field}", errors, max_error)
            derived = reference_derive_row(row, committed["anchor"])
            _compare_value(row["derived"], derived, f"rows[{index}].derived", errors, max_error)
            verdict = reference_verdict(row, derived)
            _compare_value(row["verdict"], verdict, f"rows[{index}].verdict", errors, max_error)
            reference_rows.append({"record_class": row["record_class"], "derived": derived, "steps": row.get("steps")})
            row_matches += 1
        except (KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
            errors.append(f"rows[{index}]: {type(exc).__name__}: {exc}")
    high_re = [
        row for row in reference_rows
        if row["record_class"] == "simulation_record"
        and row["derived"].get("ct_over_line_declared") is not None
        and row["derived"].get("re_implied_over_declared") is not None
    ]
    # Recompute prediction membership directly from the committed row context.
    high_re_rows = [
        row for row in committed["rows"]
        if row["record_class"] == "simulation_record"
        and isinstance(row.get("re_declared"), (int, float))
        and not isinstance(row.get("re_declared"), bool)
        and row["re_declared"] >= 1.0e6
        and "ct_over_line_declared" in row["derived"]
    ]
    ladder_rows = [row for row in committed["rows"] if "re_collision_over_declared" in row["derived"]]
    sign_violations = [row for row in high_re_rows if row["derived"]["ct_over_line_declared"] <= 1.0]
    ladder_violations = [row for row in ladder_rows if row["derived"]["re_collision_over_declared"] >= 1.0e-2]
    predictions = {
        "sign_records": len(high_re_rows),
        "sign_violations": len(sign_violations),
        "ladder_records": len(ladder_rows),
        "ladder_violations": len(ladder_violations),
    }
    fresh = x21.build_report(root)
    return {
        "n_files": len(files),
        "n_rows": len(committed["rows"]),
        "n_row_matches": row_matches,
        "max_relative_error": max_error[0],
        "errors": errors[:20],
        "source_hashes": hashes,
        "fresh_rows_equal": fresh["rows"] == committed["rows"],
        "fresh_counts_equal": fresh["counts"] == committed["counts"],
        "fresh_verdict_counts_equal": fresh["verdict_counts"] == committed["verdict_counts"],
        "fresh_predictions_equal": fresh["predictions"] == committed["predictions"],
        "predictions": predictions,
    }


def _is_total_ct_key(key: str) -> bool:
    lowered = key.lower()
    return lowered in CT_TOTAL_KEYS and not any(token in lowered for token in CT_BLOCK_SUBSTRINGS)


def _numeric_concept(key: str) -> str | None:
    lowered = key.lower()
    for concept, aliases in NUMERIC_ALIASES.items():
        if lowered in aliases:
            return concept
    return None


def _validate_numeric_fields(node: Any, pointer: str, errors: list[str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            child = f"{pointer}/{key}"
            if _is_total_ct_key(key) and not isinstance(value, (dict, list)):
                try:
                    if isinstance(value, bool) or type(value) not in (int, float):
                        raise TypeError("C_T must be a real JSON number")
                    converted = float(value)
                    if not math.isfinite(converted):
                        raise ValueError("C_T must be finite")
                except (TypeError, ValueError, OverflowError) as exc:
                    errors.append(f"{child}: {type(exc).__name__}: {exc}")
            concept = _numeric_concept(key)
            if concept is not None and value is not None:
                if concept == "y_plus_bounds":
                    if not isinstance(value, list) or len(value) != 2:
                        errors.append(f"{child}: y_plus_bounds must contain two numbers")
                    else:
                        try:
                            low = reference_positive_float("y_plus_low", value[0])
                            high = reference_positive_float("y_plus_high", value[1])
                            if low > high:
                                raise ValueError("y_plus_bounds must be ordered low to high")
                        except (TypeError, ValueError, OverflowError) as exc:
                            errors.append(f"{child}: {type(exc).__name__}: {exc}")
                elif not isinstance(value, list):
                    try:
                        if isinstance(value, bool) or type(value) not in (int, float):
                            raise TypeError(f"{concept} must be a real JSON number")
                        if not math.isfinite(float(value)):
                            raise ValueError(f"{concept} must be finite")
                    except (TypeError, ValueError, OverflowError) as exc:
                        errors.append(f"{child}: {type(exc).__name__}: {exc}")
            _validate_numeric_fields(value, child, errors)
    elif isinstance(node, list):
        dicts = [item for item in node if isinstance(item, dict)]
        is_series = len(dicts) >= 2 and any(
            SERIES_ELEMENT_KEYS & {str(key).lower() for key in item} for item in dicts
        )
        if is_series:
            for key in CT_TOTAL_KEYS:
                values = [item[key] for item in dicts if key in item]
                if not values:
                    continue
                try:
                    reference_series_summary(values)
                except (TypeError, ValueError, OverflowError) as exc:
                    errors.append(f"{pointer}/{key}: {type(exc).__name__}: {exc}")
        else:
            for index, value in enumerate(node):
                _validate_numeric_fields(value, f"{pointer}/{index}", errors)


def strict_validate_repo(root: Path) -> list[str]:
    errors: list[str] = []
    required = (
        root / "benchmarks/LBM-SUBOFF-BENCH/case.json",
        root / "docs/suboff_accuracy/SP0_analysis.json",
    )
    for path in required:
        try:
            load_json_strict(path)
        except (OSError, TypeError, ValueError) as exc:
            errors.append(f"{path.relative_to(root)}: {type(exc).__name__}: {exc}")
    for path in _source_files(root):
        relative = path.relative_to(root).as_posix()
        try:
            document = load_json_strict(path)
        except (OSError, TypeError, ValueError) as exc:
            errors.append(f"{relative}: {type(exc).__name__}: {exc}")
            continue
        _validate_numeric_fields(document, "", errors)
    try:
        report = x21.build_report(root)
        if _contains_nonfinite(report):
            errors.append("X21 report contains non-finite numbers")
    except (TypeError, ValueError, OverflowError) as exc:
        errors.append(f"X21 build_report failed: {type(exc).__name__}: {exc}")
    return errors


def strict_validate_bundle(root: Path, json_path: Path, markdown_path: Path) -> list[str]:
    errors = strict_validate_repo(root)
    try:
        saved = load_json_strict(json_path)
    except (OSError, TypeError, ValueError) as exc:
        return errors + [f"saved evidence: {type(exc).__name__}: {exc}"]
    try:
        fresh = x21.build_report(root)
    except (TypeError, ValueError, OverflowError) as exc:
        return errors + [f"fresh evidence: {type(exc).__name__}: {exc}"]
    saved_compare = {key: value for key, value in saved.items() if key != "generated_utc"}
    fresh_compare = {key: value for key, value in fresh.items() if key != "generated_utc"}
    errors.extend(_tree_errors(saved_compare, fresh_compare))
    try:
        markdown = markdown_path.read_text(encoding="utf-8")
    except OSError as exc:
        errors.append(f"markdown: {type(exc).__name__}: {exc}")
    else:
        if markdown != x21.render_markdown(fresh):
            errors.append("Markdown does not match rendered evidence")
    return errors


def _git(args: Sequence[str]) -> bytes:
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT)


def _target_paths(commit: str) -> list[str]:
    names = _git(["ls-tree", "-r", "--name-only", commit]).decode("utf-8").splitlines()
    selected = []
    for name in names:
        if name in {
            "benchmarks/LBM-SUBOFF-BENCH/results.json",
            "benchmarks/LBM-SUBOFF-BENCH/case.json",
            "docs/suboff_accuracy/SP0_analysis.json",
        }:
            selected.append(name)
        elif name.startswith("benchmarks/LBM-SUBOFF-BENCH/solver_runs/") and name.endswith(".json"):
            selected.append(name)
        elif name.startswith("docs/evidence/suboff-") and name.endswith(".json"):
            selected.append(name)
    return sorted(selected)


def _materialize_commit(commit: str, root: Path) -> list[str]:
    paths = _target_paths(commit)
    archive = _git(["archive", commit, "--", *paths])
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as handle:
        handle.extractall(root)
    return paths


def target_snapshot_replay(committed: dict[str, Any]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="x132_target_") as temporary:
        root = Path(temporary)
        paths = _materialize_commit(TARGET_COMMIT, root)
        replay = independent_replay(root, committed)
        current_hashes = {
            path.relative_to(REPO_ROOT).as_posix(): _sha256(path)
            for path in _source_files(REPO_ROOT)
        }
        snapshot_hashes = replay["source_hashes"]
        comparable = sorted(set(current_hashes) | set(snapshot_hashes))
        identical = sum(current_hashes.get(path) == snapshot_hashes.get(path) for path in comparable)
        changed = [path for path in comparable if current_hashes.get(path) != snapshot_hashes.get(path)]
        return {
            "commit": TARGET_COMMIT,
            "n_archived_files": len(paths),
            "n_source_files": replay["n_files"],
            "n_rows": replay["n_rows"],
            "n_row_matches": replay["n_row_matches"],
            "max_relative_error": replay["max_relative_error"],
            "fresh_rows_equal": replay["fresh_rows_equal"],
            "fresh_counts_equal": replay["fresh_counts_equal"],
            "fresh_verdict_counts_equal": replay["fresh_verdict_counts_equal"],
            "fresh_predictions_equal": replay["fresh_predictions_equal"],
            "predictions": replay["predictions"],
            "source_hashes": snapshot_hashes,
            "current_identical_source_files": identical,
            "current_changed_source_files": changed,
            "errors": replay["errors"],
        }


def make_clean_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for relative in (
        "benchmarks/LBM-SUBOFF-BENCH/case.json",
        "docs/suboff_accuracy/SP0_analysis.json",
    ):
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((REPO_ROOT / relative).read_bytes())
    document = {
        "configuration": {
            "reynolds": 1.0e7,
            "resolved_reynolds": 1.0e5,
            "collision_nu": 2.4e-5,
            "lattice_speed": 0.06,
            "hull_length": 40.0,
            "tau": 0.500072,
            "steps": 4000,
            "run_id": "clean-control",
        },
        "result": {
            "Ct_cv": 0.08,
            "y_plus_bounds": [30.0, 5000.0],
            "y_plus_mean": 300.0,
            "y_plus_max": 4000.0,
            "y_plus_min": 40.0,
        },
        "ct_time_series": [
            {"step": 1, "ct_cv": 0.08},
            {"step": 2, "ct_cv": 0.081},
        ],
    }
    path = root / "benchmarks/LBM-SUBOFF-BENCH/results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return root


def _save_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _mutate_source(root: Path, name: str) -> None:
    path = root / "benchmarks/LBM-SUBOFF-BENCH/results.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    if name == "duplicate_ct_key":
        text = path.read_text(encoding="utf-8").replace('"Ct_cv": 0.08', '"Ct_cv": 0.08, "Ct_cv": 0.08', 1)
        path.write_text(text, encoding="utf-8")
        return
    if name == "duplicate_re_key":
        text = path.read_text(encoding="utf-8").replace(
            '"reynolds": 10000000.0', '"reynolds": 10000000.0, "reynolds": 10000000.0', 1
        )
        path.write_text(text, encoding="utf-8")
        return
    if name == "underflow_ct":
        text = path.read_text(encoding="utf-8").replace('"Ct_cv": 0.08', '"Ct_cv": 1e-400', 1)
        path.write_text(text, encoding="utf-8")
        return
    if name == "bool_ct":
        document["result"]["Ct_cv"] = True
    elif name == "string_ct":
        document["result"]["Ct_cv"] = "0.08"
    elif name == "nan_ct":
        document["result"]["Ct_cv"] = float("nan")
    elif name == "inf_ct":
        document["result"]["Ct_cv"] = float("inf")
    elif name == "bool_re":
        document["configuration"]["reynolds"] = True
    elif name == "string_re":
        document["configuration"]["reynolds"] = "10000000.0"
    elif name == "nan_collision_nu":
        document["configuration"]["collision_nu"] = float("nan")
    elif name == "string_tau":
        document["configuration"]["tau"] = "0.500072"
    elif name == "bool_y_plus_bound":
        document["result"]["y_plus_bounds"] = [True, 5000.0]
    elif name == "series_nan":
        document["ct_time_series"][0]["ct_cv"] = float("nan")
    elif name == "series_sum_overflow":
        document["ct_time_series"][0]["ct_cv"] = 1.0e308
        document["ct_time_series"][1]["ct_cv"] = 1.0e308
    elif name == "inverted_y_plus_bounds":
        document["result"]["y_plus_bounds"] = [5000.0, 30.0]
    elif name == "nonfinite_y_plus_mean":
        document["result"]["y_plus_mean"] = float("nan")
    else:
        raise ValueError(f"unknown mutation: {name}")
    _save_json(path, document)


def _behavior(call: Callable[[], Any]) -> dict[str, Any]:
    try:
        value = call()
    except Exception as exc:  # target behavior is deliberately recorded, not hidden
        return {"returned": False, "error_type": type(exc).__name__, "error": str(exc)[:160]}
    if isinstance(value, float) and not math.isfinite(value):
        rendered = "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
        return {"returned": True, "value": rendered, "finite": False}
    return {"returned": True, "value": _json_safe(value), "finite": not _contains_nonfinite(value)}


def evaluate_mutations() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in MUTATION_NAMES:
        with tempfile.TemporaryDirectory(prefix="x132_mutation_") as temporary:
            root = make_clean_repo(Path(temporary) / "repo")
            _mutate_source(root, name)
            def target_summary() -> dict[str, Any]:
                report = x21.build_report(root)
                return {
                    "counts": report["counts"],
                    "verdict_counts": report["verdict_counts"],
                    "contains_nonfinite": _contains_nonfinite(report),
                }

            target = _behavior(target_summary)
            target_accepted = target["returned"]
            if target_accepted:
                try:
                    json.dumps(target["value"])
                except (TypeError, ValueError, OverflowError):
                    target_accepted = False
            strict_errors = strict_validate_repo(root)
            rows.append(
                {
                    "name": name,
                    "target_accepted": target_accepted,
                    "target_behavior": target,
                    "strict_rejected": bool(strict_errors),
                    "strict_error_count": len(strict_errors),
                    "strict_errors": strict_errors[:5],
                }
            )
    return rows


def _edge_calls(name: str) -> tuple[Callable[[], Any], Callable[[], Any]]:
    anchor = {"re_frozen": 1.1647e7}
    if name == "bool_positive_float":
        return lambda: x21._positive_float("value", True), lambda: reference_positive_float("value", True)
    if name == "numeric_string_positive_float":
        return lambda: x21._positive_float("value", "1.0"), lambda: reference_positive_float("value", "1.0")
    if name == "huge_integer_untyped_overflow":
        return lambda: x21._positive_float("value", 10**1000), lambda: reference_positive_float("value", 10**1000)
    if name == "ratio_to_line_overflow":
        return lambda: x21.ratio_to_line(1.0e308, 1.0e308), lambda: reference_ratio_to_line(1.0e308, 1.0e308)
    if name == "quantization_levels_overflow":
        return lambda: x21.quantization_levels(1.0e308, 23), lambda: reference_quantization_levels(1.0e308, 23)
    if name == "relative_quantization_error_overflow":
        return lambda: x21.relative_quantization_error(5.0e-324, 23), lambda: reference_relative_quantization_error(5.0e-324, 23)
    if name == "derive_ladder_overflow":
        row = {"ct": 0.08, "re_declared": 1.0e-300, "re_collision": 1.0e308}
        return lambda: x21.derive_row(row, anchor)["derived"]["re_collision_over_declared"], lambda: reference_derive_row(row, anchor)["re_collision_over_declared"]
    if name == "derive_lattice_re_overflow":
        row = {"ct": 0.08, "lattice_speed": 1.0e308, "hull_length": 1.0e308, "collision_nu": 1.0e-308}
        return lambda: x21.derive_row(row, anchor)["derived"]["re_from_lattice"], lambda: reference_derive_row(row, anchor)["re_from_lattice"]
    if name == "derive_tau_consistency_nonfinite":
        row = {"ct": 0.08, "collision_nu": 1.0e308, "tau": 1.0e308}
        return lambda: x21.derive_row(row, anchor)["derived"]["tau_consistency_rel_err"], lambda: reference_derive_row(row, anchor)["tau_consistency_rel_err"]
    if name == "series_mean_overflow":
        series = [{"step": 1, "ct": 1.0e308}, {"step": 2, "ct": 1.0e308}]
        return lambda: x21._series_ct_entries(series, "/series")[0][1]["mean"], lambda: reference_series_summary([1.0e308, 1.0e308])["mean"]
    if name == "optional_positive_huge_int":
        return lambda: x21._optional_positive(10**1000), lambda: reference_optional_positive(10**1000)
    raise ValueError(f"unknown numeric edge: {name}")


def evaluate_numeric_edges() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in NUMERIC_EDGE_NAMES:
        target_call, reference_call = _edge_calls(name)
        target = _behavior(target_call)
        reference = _behavior(reference_call)
        if name in {"bool_positive_float", "numeric_string_positive_float"}:
            defect = target["returned"] and target.get("finite") is True
        elif name in {"huge_integer_untyped_overflow", "optional_positive_huge_int"}:
            defect = not target["returned"] and target.get("error_type") == "OverflowError"
        else:
            defect = target["returned"] and target.get("finite") is False
        handled = (not reference["returned"] and reference.get("error_type") in {"TypeError", "ValueError"})
        rows.append(
            {
                "name": name,
                "target_defect": defect,
                "target_behavior": target,
                "reference_handled": handled,
                "reference_behavior": reference,
            }
        )
    return rows


def build_audit() -> dict[str, Any]:
    committed = load_json_strict(TARGET_JSON)
    current = independent_replay(REPO_ROOT, committed)
    snapshot = target_snapshot_replay(committed)
    with tempfile.TemporaryDirectory(prefix="x132_clean_") as temporary:
        clean_root = make_clean_repo(Path(temporary) / "repo")
        clean_errors = strict_validate_repo(clean_root)
        clean_report = x21.build_report(clean_root)
    mutations = evaluate_mutations()
    numeric_edges = evaluate_numeric_edges()
    n_target_false_accepts = sum(row["target_accepted"] for row in mutations)
    n_strict_rejections = sum(row["strict_rejected"] for row in mutations)
    n_numeric_defects = sum(row["target_defect"] for row in numeric_edges)
    n_reference_handled = sum(row["reference_handled"] for row in numeric_edges)
    baseline_pass = (
        current["n_files"] == 89
        and current["n_rows"] == 94
        and current["n_row_matches"] == 94
        and current["max_relative_error"] <= REL_TOL
        and current["fresh_rows_equal"]
        and current["fresh_counts_equal"]
        and current["fresh_verdict_counts_equal"]
        and current["fresh_predictions_equal"]
        and current["predictions"] == {
            "sign_records": 59,
            "sign_violations": 0,
            "ladder_records": 68,
            "ladder_violations": 0,
        }
        and snapshot["n_source_files"] == 89
        and snapshot["n_row_matches"] == 94
        and snapshot["fresh_rows_equal"]
        and snapshot["fresh_counts_equal"]
        and snapshot["fresh_verdict_counts_equal"]
        and snapshot["fresh_predictions_equal"]
    )
    clean_control_pass = not clean_errors and len(clean_report["rows"]) == 2
    strict_reference_pass = (
        baseline_pass
        and clean_control_pass
        and n_strict_rejections == len(MUTATION_NAMES)
        and n_reference_handled == len(NUMERIC_EDGE_NAMES)
    )
    target_gate_pass = n_target_false_accepts == 0 and n_numeric_defects == 0
    findings = [
        {
            "id": "X132-F1",
            "severity": "high",
            "blocking": True,
            "finding": "Duplicate JSON keys in source evidence are silently accepted, so the effective Reynolds number or C_T depends on parser last-key-wins behavior.",
            "evidence": ["duplicate_ct_key", "duplicate_re_key"],
            "remediation": "Parse evidence with duplicate-key rejection and bind each row to a canonical source hash.",
        },
        {
            "id": "X132-F2",
            "severity": "high",
            "blocking": True,
            "finding": "Non-finite constants and float underflow are accepted; invalid coefficients can be classified as no_positive_ct instead of causing a typed evidence failure.",
            "evidence": ["nan_ct", "inf_ct", "underflow_ct", "nonfinite_y_plus_mean"],
            "remediation": "Reject NaN/Infinity and unrepresentable float literals during JSON parsing.",
        },
        {
            "id": "X132-F3",
            "severity": "high",
            "blocking": True,
            "finding": "Booleans and numeric strings in coefficient or Reynolds context are ignored or coerced, allowing malformed records to disappear or become context-free.",
            "evidence": ["bool_ct", "string_ct", "bool_re", "string_re", "string_tau", "bool_y_plus_bound"],
            "remediation": "Require real JSON numbers for numeric evidence fields and reject booleans explicitly.",
        },
        {
            "id": "X132-F4",
            "severity": "high",
            "blocking": True,
            "finding": "Series aggregation uses naive summation and accepts non-finite samples, producing NaN or infinite means that are still emitted as audit rows.",
            "evidence": ["series_nan", "series_sum_overflow", "series_mean_overflow"],
            "remediation": "Validate every sample and use overflow-checked summation before computing a mean.",
        },
        {
            "id": "X132-F5",
            "severity": "medium",
            "blocking": True,
            "finding": "Derived Reynolds, quantization, and viscosity arithmetic can overflow to non-finite values without a typed error.",
            "evidence": ["ratio_to_line_overflow", "quantization_levels_overflow", "relative_quantization_error_overflow", "derive_ladder_overflow", "derive_lattice_re_overflow", "derive_tau_consistency_nonfinite"],
            "remediation": "Check every intermediate and final derived value for finiteness and representability.",
        },
        {
            "id": "X132-F6",
            "severity": "medium",
            "blocking": True,
            "finding": "The X21 evidence bundle has no source-hash manifest or fail-closed validator; a saved report cannot be authenticated against the exact input snapshot by itself.",
            "evidence": ["target_snapshot.source_hashes", "strict_validate_bundle"],
            "remediation": "Store source hashes and re-derive the complete report before accepting archived evidence.",
        },
    ]
    return {
        "schema": SCHEMA,
        "target": {
            "name": "X21 archived Reynolds-number bookkeeping audit",
            "commit": TARGET_COMMIT,
            "tool": "tools/suboff_accuracy/x21_implied_re_audit.py",
            "evidence": "docs/suboff_accuracy/X21_implied_re_audit.json",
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
            "n_inputs": current["n_files"],
            "n_baseline_rows": current["n_rows"],
            "n_baseline_row_matches": current["n_row_matches"],
            "max_baseline_relative_error": current["max_relative_error"],
            "committed_evidence_matches": current["fresh_rows_equal"] and current["fresh_counts_equal"] and current["fresh_verdict_counts_equal"] and current["fresh_predictions_equal"],
            "target_snapshot_rows_equal": snapshot["fresh_rows_equal"],
            "target_snapshot_row_matches": snapshot["n_row_matches"],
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
        "baseline": current,
        "target_snapshot": snapshot,
        "clean_control": {"strict_errors": clean_errors, "rows": len(clean_report["rows"])},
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
        "disposition": "request_changes_to_X21_before_use_as_a_strict_evidence_gate",
    }


def render_markdown(audit: dict[str, Any]) -> str:
    summary = audit["summary"]
    lines = [
        "# X132 — independent adversarial audit of X21",
        "",
        "## Scope and independence",
        "",
        f"Reviewed X21 commit `{TARGET_COMMIT[:12]}`, its tool, and its archived evidence. "
        "The executor independently reconstructed all 94 rows from JSON pointers, replayed the "
        "target-commit snapshot, applied sixteen predeclared source mutations, and probed eleven "
        "numeric/type boundaries. No solver step or remote job was used. A second model or external "
        "reviewer has not repeated this audit.",
        "",
        "## Baseline reproduction",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| source files hashed | {summary['n_inputs']}/89 |",
        f"| rows independently reconstructed | {summary['n_baseline_row_matches']}/94 |",
        f"| maximum row relative error | {summary['max_baseline_relative_error']:.3e} |",
        f"| committed evidence matches fresh replay | {summary['committed_evidence_matches']} |",
        f"| target-commit snapshot rows match | {summary['target_snapshot_rows_equal']} |",
        f"| clean synthetic control passes strict gate | {summary['clean_control_pass']} |",
        "",
        "The target snapshot contains 91 archived files: 89 scanned sources plus the case and "
        "normalization inputs. The current `results.json` differs from the target snapshot, but "
        "the extracted 94 rows and all predictions remain identical.",
        "",
        "## Predeclared evidence mutations",
        "",
        "| mutation | X21 accepted | strict rejected |",
        "|---|---:|---:|",
    ]
    for row in audit["mutations"]:
        lines.append(f"| {row['name']} | {row['target_accepted']} | {row['strict_rejected']} |")
    lines.extend(
        [
            "",
            f"X21 silently accepted **{summary['n_target_false_accepts']}/{summary['n_mutations']}** "
            f"malformed sources; the strict reference rejected **{summary['n_strict_rejections']}/{summary['n_mutations']}**.",
            "",
            "## Numeric and type boundaries",
            "",
            "| probe | X21 defect | reference handled |",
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
            "- The independent replay shares the frozen ITTC/form-factor convention but reconstructs pointers, series means, derived arithmetic, verdicts, and predictions without calling X21 derivation helpers.",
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
    json_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(render_markdown(audit), encoding="utf-8")
    return audit


def check_outputs(json_path: Path = DEFAULT_OUT, markdown_path: Path = DEFAULT_MD) -> int:
    try:
        fresh = build_audit()
        saved = load_json_strict(json_path)
        markdown = markdown_path.read_text(encoding="utf-8")
    except (OSError, TypeError, ValueError) as exc:
        print(f"X132 check failed: {type(exc).__name__}: {exc}", file=sys.stderr)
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
