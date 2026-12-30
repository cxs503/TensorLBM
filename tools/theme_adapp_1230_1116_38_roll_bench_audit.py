#!/usr/bin/env python3
"""Strict evidence audit for the roll-stream differentiable-step microbenchmark.

The audit recomputes every timing summary and derived gate from the raw repeat
samples.  It also rejects ambiguous JSON, non-finite numbers, schema drift, and
inconsistent bitwise claims.  A mutation-suite mode records which semantic
mutations the legacy report builder accepts and the strict auditor rejects.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import statistics
import struct
import tempfile
from pathlib import Path
from typing import Any

RESULTS_SCHEMA = "theme-adapp-1230-0850-71-roll-stream-benchmark/v1"
AUDIT_SCHEMA = "theme-adapp-1230-1116-38-roll-benchmark-audit/v1"
SCOPES = ("periodic", "band", "full")
IMPLEMENTATIONS = ("reference", "roll")
PHASES = ("forward_us", "backward_us", "total_us")
PARITY_BOOL_KEYS = (
    "forward_bitwise",
    "probe_bitwise",
    "state_gradient_bitwise",
    "tau_gradient_bitwise",
    "weight_gradient_bitwise",
    "hvp_bitwise",
)
PARITY_DIFF_KEYS = (
    "forward_max_abs_diff",
    "state_gradient_max_abs_diff",
    "hvp_max_abs_diff",
)
SUBOFF_BOOL_KEYS = (
    "drag_bitwise",
    "final_state_bitwise",
    "probes_bitwise",
    "geometry_gradients_bitwise",
)
GEOMETRY_PARAMETERS = (
    "r_over_l",
    "sail_scale",
    "fin_scale",
    "l_over_d_mult",
    "nose_len_mult",
    "stern_len_mult",
    "sail_x_mult",
)
MUTATION_NAMES = (
    "raw_reference_total_sample",
    "raw_roll_forward_sample",
    "raw_reference_backward_sample",
    "reference_total_median",
    "reference_total_count",
    "total_reduction",
    "fd_ad_directional",
    "fd_fd_directional",
    "fd_relative_error",
    "parity_forward_flag",
    "suboff_drag_flag",
    "duplicate_gate_pass_key",
)
RELATIVE_TOLERANCE = 1.0e-12
SHA1_RE = re.compile(r"^[0-9a-f]{40}$")


class StrictJSONError(ValueError):
    """Raised when JSON is ambiguous or contains a non-finite constant."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise StrictJSONError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise StrictJSONError(f"non-finite JSON constant: {value}")


def load_strict_json(path: Path) -> Any:
    """Load JSON while rejecting duplicate keys and NaN/Infinity constants."""

    text = path.read_text(encoding="utf-8")
    return json.loads(
        text,
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_constant,
    )


def _error(errors: list[str], path: str, message: str) -> None:
    errors.append(f"{path}: {message}")


def _expect_keys(
    value: Any, expected: set[str], path: str, errors: list[str]
) -> bool:
    if not isinstance(value, dict):
        _error(errors, path, "expected object")
        return False
    actual = set(value)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        _error(errors, path, f"missing keys {missing}")
    if extra:
        _error(errors, path, f"unexpected keys {extra}")
    return not missing and not extra


def _number(
    value: Any,
    path: str,
    errors: list[str],
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _error(errors, path, "expected finite number")
        return None
    result = float(value)
    if not math.isfinite(result):
        _error(errors, path, "expected finite number")
        return None
    if positive and result <= 0.0:
        _error(errors, path, "expected positive number")
    if nonnegative and result < 0.0:
        _error(errors, path, "expected non-negative number")
    return result


def _integer(
    value: Any,
    path: str,
    errors: list[str],
    *,
    minimum: int | None = None,
) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        _error(errors, path, "expected integer")
        return None
    if minimum is not None and value < minimum:
        _error(errors, path, f"expected integer >= {minimum}")
    return value


def _boolean(value: Any, path: str, errors: list[str]) -> bool | None:
    if not isinstance(value, bool):
        _error(errors, path, "expected boolean")
        return None
    return value


def _close(
    actual: Any,
    expected: float,
    path: str,
    errors: list[str],
    max_relative: list[float],
) -> float | None:
    value = _number(actual, path, errors)
    if value is None:
        return None
    relative = abs(value - expected) / max(abs(expected), 1.0e-30)
    max_relative[0] = max(max_relative[0], relative)
    if relative > RELATIVE_TOLERANCE:
        _error(
            errors,
            path,
            f"derived value mismatch: stored={value!r}, recomputed={expected!r}, "
            f"relative_difference={relative:.3e}",
        )
    return value


def _float_bits_equal(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return struct.pack("!d", float(left)) == struct.pack("!d", float(right))


def _validate_timing(
    summary: Any,
    repeats: int,
    path: str,
    errors: list[str],
    max_relative: list[float],
) -> dict[str, float | int] | None:
    expected_keys = {"count", "min_us", "median_us", "max_us", "samples_us"}
    if not _expect_keys(summary, expected_keys, path, errors):
        return None
    samples = summary["samples_us"]
    if not isinstance(samples, list):
        _error(errors, f"{path}.samples_us", "expected array")
        return None
    if len(samples) != repeats:
        _error(
            errors,
            f"{path}.samples_us",
            f"expected {repeats} samples, found {len(samples)}",
        )
    values: list[float] = []
    for index, sample in enumerate(samples):
        value = _number(
            sample,
            f"{path}.samples_us[{index}]",
            errors,
            positive=True,
        )
        if value is not None:
            values.append(value)
    count = _integer(summary["count"], f"{path}.count", errors, minimum=0)
    if count != len(samples):
        _error(
            errors,
            f"{path}.count",
            f"stored count {count!r} does not match sample count {len(samples)}",
        )
    if len(values) != len(samples) or not values:
        return None
    recomputed = {
        "count": len(values),
        "min_us": min(values),
        "median_us": float(statistics.median(values)),
        "max_us": max(values),
    }
    for key in ("min_us", "median_us", "max_us"):
        _close(summary[key], float(recomputed[key]), f"{path}.{key}", errors, max_relative)
    return recomputed


def _validate_parity(
    parity: Any,
    path: str,
    errors: list[str],
    max_relative: list[float],
) -> bool | None:
    expected_keys = set(PARITY_BOOL_KEYS) | set(PARITY_DIFF_KEYS)
    if not _expect_keys(parity, expected_keys, path, errors):
        return None
    flags: dict[str, bool] = {}
    for key in PARITY_BOOL_KEYS:
        value = _boolean(parity[key], f"{path}.{key}", errors)
        if value is not None:
            flags[key] = value
    differences: dict[str, float] = {}
    for key in PARITY_DIFF_KEYS:
        value = _number(parity[key], f"{path}.{key}", errors, nonnegative=True)
        if value is not None:
            differences[key] = value
    for flag, difference in (
        ("forward_bitwise", "forward_max_abs_diff"),
        ("state_gradient_bitwise", "state_gradient_max_abs_diff"),
        ("hvp_bitwise", "hvp_max_abs_diff"),
    ):
        if flag in flags and difference in differences:
            expected = differences[difference] == 0.0
            if flags[flag] != expected:
                _error(
                    errors,
                    f"{path}.{flag}",
                    f"bitwise flag {flags[flag]} disagrees with "
                    f"{difference}={differences[difference]!r}",
                )
    if len(flags) != len(PARITY_BOOL_KEYS):
        return None
    return all(flags.values())


def _validate_finite_difference(
    record: Any,
    tolerance: float,
    path: str,
    errors: list[str],
    max_relative: list[float],
) -> tuple[float | None, bool | None]:
    expected_keys = {"step", "ad_directional", "fd_directional", "relative_error"}
    if not _expect_keys(record, expected_keys, path, errors):
        return None, None
    step = _number(record["step"], f"{path}.step", errors, positive=True)
    if step is not None and step != 1.0e-6:
        _error(errors, f"{path}.step", "expected the predeclared step 1e-06")
    ad = _number(record["ad_directional"], f"{path}.ad_directional", errors)
    fd = _number(record["fd_directional"], f"{path}.fd_directional", errors)
    if ad is None or fd is None:
        return None, None
    expected = abs(ad - fd) / max(abs(ad), abs(fd), 1.0e-30)
    stored = _close(record["relative_error"], expected, f"{path}.relative_error", errors, max_relative)
    return expected, stored is not None and expected <= tolerance


def _validate_suboff(
    suboff: Any,
    path: str,
    errors: list[str],
    max_relative: list[float],
) -> tuple[bool | None, dict[str, Any]]:
    expected_keys = {"config", "drag_coefficient_reference", "drag_coefficient_roll", *SUBOFF_BOOL_KEYS, "geometry_gradients"}
    if not _expect_keys(suboff, expected_keys, path, errors):
        return None, {}
    config = suboff["config"]
    if _expect_keys(config, {"L", "n_steps", "dtype"}, f"{path}.config", errors):
        length = _number(config["L"], f"{path}.config.L", errors, positive=True)
        if length is not None and length != 12.0:
            _error(errors, f"{path}.config.L", "expected the predeclared L=12.0")
        steps = _integer(config["n_steps"], f"{path}.config.n_steps", errors, minimum=1)
        if steps != 2:
            _error(errors, f"{path}.config.n_steps", "expected the predeclared n_steps=2")
        if config["dtype"] != "float64":
            _error(errors, f"{path}.config.dtype", "expected float64")

    reference = _number(
        suboff["drag_coefficient_reference"],
        f"{path}.drag_coefficient_reference",
        errors,
    )
    roll = _number(
        suboff["drag_coefficient_roll"],
        f"{path}.drag_coefficient_roll",
        errors,
    )
    flags: dict[str, bool] = {}
    for key in SUBOFF_BOOL_KEYS:
        value = _boolean(suboff[key], f"{path}.{key}", errors)
        if value is not None:
            flags[key] = value
    if reference is not None and roll is not None and "drag_bitwise" in flags:
        expected = _float_bits_equal(reference, roll)
        if flags["drag_bitwise"] != expected:
            _error(
                errors,
                f"{path}.drag_bitwise",
                f"bitwise flag {flags['drag_bitwise']} disagrees with "
                f"stored drag values (equal={expected})",
            )

    gradients = suboff["geometry_gradients"]
    gradient_rows: list[dict[str, Any]] = []
    if not isinstance(gradients, list):
        _error(errors, f"{path}.geometry_gradients", "expected array")
    else:
        if len(gradients) != len(GEOMETRY_PARAMETERS):
            _error(
                errors,
                f"{path}.geometry_gradients",
                f"expected {len(GEOMETRY_PARAMETERS)} rows, found {len(gradients)}",
            )
        for index, (row, parameter) in enumerate(
            zip(gradients, GEOMETRY_PARAMETERS, strict=False), start=1
        ):
            row_path = f"{path}.geometry_gradients[{index - 1}]"
            if not _expect_keys(row, {"parameter", "reference", "roll", "bitwise"}, row_path, errors):
                continue
            if row["parameter"] != parameter:
                _error(
                    errors,
                    f"{row_path}.parameter",
                    f"expected {parameter!r}, found {row['parameter']!r}",
                )
            left = row["reference"]
            right = row["roll"]
            if left is None and right is None:
                left_value = right_value = None
            else:
                left_value = _number(left, f"{row_path}.reference", errors)
                right_value = _number(right, f"{row_path}.roll", errors)
            bitwise = _boolean(row["bitwise"], f"{row_path}.bitwise", errors)
            if left_value is not None or right_value is not None or (left is None and right is None):
                expected = _float_bits_equal(left_value, right_value)
                if bitwise is not None and bitwise != expected:
                    _error(
                        errors,
                        f"{row_path}.bitwise",
                        f"bitwise flag {bitwise} disagrees with stored values (equal={expected})",
                    )
            gradient_rows.append(
                {
                    "parameter": row["parameter"],
                    "reference": left_value,
                    "roll": right_value,
                    "bitwise": bitwise,
                }
            )
        if "geometry_gradients_bitwise" in flags:
            expected = len(gradient_rows) == len(GEOMETRY_PARAMETERS) and all(
                row["bitwise"] is True for row in gradient_rows
            )
            if flags["geometry_gradients_bitwise"] != expected:
                _error(
                    errors,
                    f"{path}.geometry_gradients_bitwise",
                    f"aggregate flag {flags['geometry_gradients_bitwise']} "
                    f"disagrees with row flags (all_true={expected})",
                )

    if len(flags) != len(SUBOFF_BOOL_KEYS):
        return None, {"geometry_gradients": gradient_rows}
    return all(flags.values()), {
        "drag_coefficient_reference": reference,
        "drag_coefficient_roll": roll,
        "geometry_gradients": gradient_rows,
    }


def validate_results(data: Any, expected_commit: str | None = None) -> dict[str, Any]:
    """Validate and independently recompute a roll-stream benchmark result."""

    errors: list[str] = []
    max_relative = [0.0]
    top_keys = {"schema", "source_commit", "config", "environment", "rows", "suboff_parity", "gate"}
    if not _expect_keys(data, top_keys, "$", errors):
        return {
            "schema": AUDIT_SCHEMA,
            "valid": False,
            "gate_pass": False,
            "errors": errors,
            "max_relative_difference": max_relative[0],
            "recomputed": {},
        }

    if data["schema"] != RESULTS_SCHEMA:
        _error(errors, "$.schema", f"expected {RESULTS_SCHEMA!r}")
    commit = data["source_commit"]
    if not isinstance(commit, str) or SHA1_RE.fullmatch(commit) is None:
        _error(errors, "$.source_commit", "expected 40 lowercase hexadecimal characters")
    elif expected_commit is not None and commit != expected_commit:
        _error(
            errors,
            "$.source_commit",
            f"expected {expected_commit!r}, found {commit!r}",
        )

    config = data["config"]
    config_keys = {
        "dtype",
        "device",
        "threads",
        "iterations_per_repeat",
        "repeats",
        "warmup_per_scope",
        "seed",
        "measurement_order",
        "required_reduction",
        "required_scopes",
        "max_fd_relative_error",
    }
    repeats = 0
    required_reduction = 0.0
    required_scopes = 0
    fd_tolerance = 0.0
    if _expect_keys(config, config_keys, "$.config", errors):
        if config["dtype"] != "float64":
            _error(errors, "$.config.dtype", "expected float64")
        if config["device"] != "cpu":
            _error(errors, "$.config.device", "expected cpu")
        threads = _integer(config["threads"], "$.config.threads", errors, minimum=1)
        if threads != 1:
            _error(errors, "$.config.threads", "expected the predeclared single-thread run")
        iterations = _integer(
            config["iterations_per_repeat"],
            "$.config.iterations_per_repeat",
            errors,
            minimum=1,
        )
        if iterations is None:
            _error(errors, "$.config.iterations_per_repeat", "invalid iteration count")
        repeats_value = _integer(config["repeats"], "$.config.repeats", errors, minimum=1)
        if repeats_value is not None:
            repeats = repeats_value
        _integer(config["warmup_per_scope"], "$.config.warmup_per_scope", errors, minimum=0)
        _integer(config["seed"], "$.config.seed", errors)
        if config["measurement_order"] != "rotating deterministic implementation order":
            _error(errors, "$.config.measurement_order", "unexpected measurement order")
        reduction_value = _number(
            config["required_reduction"],
            "$.config.required_reduction",
            errors,
            nonnegative=True,
        )
        if reduction_value is not None:
            required_reduction = reduction_value
            if reduction_value >= 1.0:
                _error(errors, "$.config.required_reduction", "expected value < 1")
        scopes_value = _integer(config["required_scopes"], "$.config.required_scopes", errors, minimum=1)
        if scopes_value is not None:
            required_scopes = scopes_value
            if scopes_value > len(SCOPES):
                _error(errors, "$.config.required_scopes", "value exceeds available scopes")
        tolerance_value = _number(
            config["max_fd_relative_error"],
            "$.config.max_fd_relative_error",
            errors,
            positive=True,
        )
        if tolerance_value is not None:
            fd_tolerance = tolerance_value

    environment = data["environment"]
    if _expect_keys(environment, {"torch_version"}, "$.environment", errors):
        version = environment["torch_version"]
        if not isinstance(version, str) or not version.strip():
            _error(errors, "$.environment.torch_version", "expected non-empty string")

    rows = data["rows"]
    recomputed_rows: list[dict[str, Any]] = []
    seen_scopes: set[str] = set()
    common_shape: list[int] | None = None
    parity_values: list[bool] = []
    fd_values: list[bool] = []
    reductions: list[float] = []
    if not isinstance(rows, list):
        _error(errors, "$.rows", "expected array")
        rows = []
    if len(rows) != len(SCOPES):
        _error(errors, "$.rows", f"expected {len(SCOPES)} rows, found {len(rows)}")

    for index, row in enumerate(rows):
        path = f"$.rows[{index}]"
        row_keys = {"scope", "shape", "reference", "roll", "total_reduction", "parity", "finite_difference"}
        if not _expect_keys(row, row_keys, path, errors):
            continue
        scope = row["scope"]
        if scope not in SCOPES:
            _error(errors, f"{path}.scope", f"unknown scope {scope!r}")
        elif scope in seen_scopes:
            _error(errors, f"{path}.scope", f"duplicate scope {scope!r}")
        else:
            seen_scopes.add(scope)
        shape = row["shape"]
        if not isinstance(shape, list) or len(shape) != 3:
            _error(errors, f"{path}.shape", "expected three integer dimensions")
        else:
            dimensions = [
                _integer(value, f"{path}.shape[{axis}]", errors, minimum=1)
                for axis, value in enumerate(shape)
            ]
            if all(value is not None for value in dimensions):
                shape_values = [int(value) for value in dimensions]
                if common_shape is None:
                    common_shape = shape_values
                elif shape_values != common_shape:
                    _error(errors, f"{path}.shape", "all scopes must use the same shape")

        timings: dict[str, dict[str, dict[str, float | int]]] = {}
        for implementation in IMPLEMENTATIONS:
            timings[implementation] = {}
            for phase in PHASES:
                timings[implementation][phase] = _validate_timing(
                    row[implementation][phase],
                    repeats,
                    f"{path}.{implementation}.{phase}",
                    errors,
                    max_relative,
                ) or {}
        for implementation in IMPLEMENTATIONS:
            if not {"forward_us", "backward_us", "total_us"} <= set(timings[implementation]):
                continue
            forward_samples = row[implementation]["forward_us"]["samples_us"]
            backward_samples = row[implementation]["backward_us"]["samples_us"]
            total_samples = row[implementation]["total_us"]["samples_us"]
            if all(isinstance(value, list) for value in (forward_samples, backward_samples, total_samples)):
                for sample_index, (left, right, combined) in enumerate(
                    zip(forward_samples, backward_samples, total_samples, strict=False)
                ):
                    left_value = _number(left, f"{path}.{implementation}.forward_us.samples_us[{sample_index}]", errors)
                    right_value = _number(right, f"{path}.{implementation}.backward_us.samples_us[{sample_index}]", errors)
                    combined_value = _number(combined, f"{path}.{implementation}.total_us.samples_us[{sample_index}]", errors)
                    if left_value is not None and right_value is not None and combined_value is not None:
                        _close(
                            combined_value,
                            left_value + right_value,
                            f"{path}.{implementation}.total_us.samples_us[{sample_index}]",
                            errors,
                            max_relative,
                        )

        reference_median = timings["reference"].get("total_us", {}).get("median_us")
        roll_median = timings["roll"].get("total_us", {}).get("median_us")
        reduction: float | None = None
        if reference_median is not None and roll_median is not None:
            if float(reference_median) <= 0.0:
                _error(errors, f"{path}.reference.total_us.median_us", "division by zero")
            else:
                reduction = 1.0 - float(roll_median) / float(reference_median)
                _close(row["total_reduction"], reduction, f"{path}.total_reduction", errors, max_relative)
                reductions.append(reduction)

        parity_pass = _validate_parity(row["parity"], f"{path}.parity", errors, max_relative)
        if parity_pass is not None:
            parity_values.append(parity_pass)
        fd_error, fd_pass = _validate_finite_difference(
            row["finite_difference"],
            fd_tolerance,
            f"{path}.finite_difference",
            errors,
            max_relative,
        )
        if fd_pass is not None:
            fd_values.append(fd_pass)
        recomputed_rows.append(
            {
                "scope": scope,
                "shape": shape,
                "reference": timings["reference"],
                "roll": timings["roll"],
                "total_reduction": reduction,
                "finite_difference_relative_error": fd_error,
                "parity_pass": parity_pass,
                "fd_pass": fd_pass,
            }
        )

    if seen_scopes != set(SCOPES):
        _error(errors, "$.rows", f"expected scopes {list(SCOPES)!r}, found {sorted(seen_scopes)!r}")

    suboff_pass, suboff_recomputed = _validate_suboff(
        data["suboff_parity"], "$.suboff_parity", errors, max_relative
    )
    performance_scopes = sum(value >= required_reduction for value in reductions)
    parity_pass = len(parity_values) == len(SCOPES) and all(parity_values)
    fd_pass = len(fd_values) == len(SCOPES) and all(fd_values)
    suboff_gate = suboff_pass is True
    gate_pass = (
        performance_scopes >= required_scopes
        and parity_pass
        and fd_pass
        and suboff_gate
    )
    recomputed_gate = {
        "performance_scopes": performance_scopes,
        "parity_pass": parity_pass,
        "fd_pass": fd_pass,
        "suboff_pass": suboff_gate,
        "pass": gate_pass,
    }

    gate = data["gate"]
    if _expect_keys(gate, set(recomputed_gate), "$.gate", errors):
        stored_count = _integer(gate["performance_scopes"], "$.gate.performance_scopes", errors, minimum=0)
        if stored_count != performance_scopes:
            _error(
                errors,
                "$.gate.performance_scopes",
                f"stored {stored_count!r}, recomputed {performance_scopes}",
            )
        for key in ("parity_pass", "fd_pass", "suboff_pass", "pass"):
            stored = _boolean(gate[key], f"$.gate.{key}", errors)
            if stored is not None and stored != recomputed_gate[key]:
                _error(
                    errors,
                    f"$.gate.{key}",
                    f"stored {stored}, recomputed {recomputed_gate[key]}",
                )

    return {
        "schema": AUDIT_SCHEMA,
        "valid": not errors,
        "gate_pass": gate_pass,
        "errors": errors,
        "max_relative_difference": max_relative[0],
        "recomputed": {
            "rows": recomputed_rows,
            "suboff": suboff_recomputed,
            "gate": recomputed_gate,
        },
    }


def validate_path(path: Path, expected_commit: str | None = None) -> dict[str, Any]:
    try:
        data = load_strict_json(path)
    except (OSError, UnicodeError, json.JSONDecodeError, StrictJSONError) as exc:
        return {
            "schema": AUDIT_SCHEMA,
            "valid": False,
            "gate_pass": False,
            "errors": [f"$: {type(exc).__name__}: {exc}"],
            "max_relative_difference": 0.0,
            "recomputed": {},
        }
    return validate_results(data, expected_commit=expected_commit)


def apply_mutation(data: dict[str, Any], name: str) -> dict[str, Any]:
    """Return one predeclared semantic mutation of a canonical result."""

    mutated = copy.deepcopy(data)
    row = mutated["rows"][0]
    if name == "raw_reference_total_sample":
        row["reference"]["total_us"]["samples_us"][0] += 1.0
    elif name == "raw_roll_forward_sample":
        row["roll"]["forward_us"]["samples_us"][0] += 1.0
    elif name == "raw_reference_backward_sample":
        row["reference"]["backward_us"]["samples_us"][0] += 1.0
    elif name == "reference_total_median":
        row["reference"]["total_us"]["median_us"] += 1.0
    elif name == "reference_total_count":
        row["reference"]["total_us"]["count"] += 1
    elif name == "total_reduction":
        row["total_reduction"] = 0.99
    elif name == "fd_ad_directional":
        row["finite_difference"]["ad_directional"] += 1.0
    elif name == "fd_fd_directional":
        row["finite_difference"]["fd_directional"] += 1.0
    elif name == "fd_relative_error":
        row["finite_difference"]["relative_error"] = 0.0
    elif name == "parity_forward_flag":
        row["parity"]["forward_bitwise"] = False
    elif name == "suboff_drag_flag":
        mutated["suboff_parity"]["drag_bitwise"] = False
    elif name == "duplicate_gate_pass_key":
        raise ValueError("duplicate-key mutation must be applied to JSON text")
    else:
        raise ValueError(f"unknown mutation: {name}")
    return mutated


def mutation_json_text(canonical_text: str, data: dict[str, Any], name: str) -> str:
    if name == "duplicate_gate_pass_key":
        marker = '"gate": {'
        if marker not in canonical_text:
            raise ValueError("canonical JSON does not contain the expected gate marker")
        return canonical_text.replace(
            marker,
            '"gate": {"pass": false, "pass": true,',
            1,
        )
    return json.dumps(apply_mutation(data, name), indent=2, sort_keys=True) + "\n"


def _legacy_report_accepts(results_path: Path, pytest_new: Path, pytest_related: Path) -> bool:
    try:
        try:
            from tools.theme_adapp_1230_0850_71_report import build_report
        except ImportError:
            from theme_adapp_1230_0850_71_report import build_report
    except ImportError:
        return False
    try:
        build_report(results_path, pytest_new, pytest_related)
    except Exception:
        return False
    return True


def run_mutation_suite(results_path: Path) -> dict[str, Any]:
    """Compare legacy report acceptance with strict rejection for all mutations."""

    canonical_text = results_path.read_text(encoding="utf-8")
    canonical = json.loads(canonical_text)
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="roll-bench-audit-") as temporary:
        root = Path(temporary)
        pytest_new = root / "pytest_new.txt"
        pytest_related = root / "pytest_related.txt"
        pytest_new.write_text("1 passed\n", encoding="utf-8")
        pytest_related.write_text("1 passed\n", encoding="utf-8")
        for name in MUTATION_NAMES:
            mutated_path = root / f"{name}.json"
            mutated_path.write_text(
                mutation_json_text(canonical_text, canonical, name), encoding="utf-8"
            )
            legacy_accepted = _legacy_report_accepts(
                mutated_path, pytest_new, pytest_related
            )
            strict = validate_path(mutated_path)
            rows.append(
                {
                    "mutation": name,
                    "legacy_report_accepted": legacy_accepted,
                    "strict_valid": strict["valid"],
                    "strict_gate_pass": strict["gate_pass"],
                    "strict_error_count": len(strict["errors"]),
                    "first_strict_error": strict["errors"][0] if strict["errors"] else None,
                }
            )
    legacy_count = sum(row["legacy_report_accepted"] for row in rows)
    strict_rejected = sum(not row["strict_valid"] for row in rows)
    return {
        "schema": AUDIT_SCHEMA,
        "mode": "mutation-suite",
        "source_results": results_path.name,
        "mutation_count": len(rows),
        "legacy_report_accepted_count": legacy_count,
        "strict_rejected_count": strict_rejected,
        "all_legacy_accepted": legacy_count == len(rows),
        "all_strict_rejected": strict_rejected == len(rows),
        "rows": rows,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="validate one result")
    mode.add_argument(
        "--mutation-suite",
        action="store_true",
        help="run the 12 predeclared legacy-vs-strict mutations",
    )
    parser.add_argument("--expected-commit", default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.mutation_suite:
        payload = run_mutation_suite(args.results)
        if args.json_out is not None:
            _write_json(args.json_out, payload)
        print(
            json.dumps(
                {
                    key: payload[key]
                    for key in (
                        "mutation_count",
                        "legacy_report_accepted_count",
                        "strict_rejected_count",
                        "all_legacy_accepted",
                        "all_strict_rejected",
                    )
                },
                sort_keys=True,
            )
        )
        return 0 if payload["all_legacy_accepted"] and payload["all_strict_rejected"] else 1

    audit = validate_path(args.results, expected_commit=args.expected_commit)
    if args.json_out is not None:
        _write_json(args.json_out, audit)
    print(
        json.dumps(
            {
                "valid": audit["valid"],
                "gate_pass": audit["gate_pass"],
                "error_count": len(audit["errors"]),
                "max_relative_difference": audit["max_relative_difference"],
                "first_error": audit["errors"][0] if audit["errors"] else None,
            },
            sort_keys=True,
        )
    )
    return 0 if audit["valid"] and audit["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
