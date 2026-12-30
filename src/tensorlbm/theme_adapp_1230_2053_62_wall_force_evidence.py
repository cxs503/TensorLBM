"""Strict evidence contract for the differentiable wall-force probe.

The original probe checker recomputes only part of the derived evidence and
does not bind the payload to the source files that produced it.  This module
keeps the validation policy separate from the numerical probe: callers supply
the expected configuration, thresholds and source hashes, and may supply a
rerun callback to require bit-exact agreement with a fresh execution.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

__all__ = ["EvidenceContractError", "validate_evidence"]


class EvidenceContractError(ValueError):
    """Raised when evidence is malformed, stale, tampered with, or inconsistent."""


def _fail(path: str, message: str) -> None:
    raise EvidenceContractError(f"{path}: {message}")


def _exact_keys(value: Any, keys: set[str], path: str) -> dict[str, Any]:
    if type(value) is not dict:
        _fail(path, "must be an object")
    actual = set(value)
    if actual != keys:
        _fail(path, f"key mismatch; missing={sorted(keys - actual)}, extra={sorted(actual - keys)}")
    return value


def _string(value: Any, path: str) -> str:
    if type(value) is not str:
        _fail(path, "must be a string")
    return value


def _boolean(value: Any, path: str) -> bool:
    if type(value) is not bool:
        _fail(path, "must be a boolean")
    return value


def _integer(value: Any, path: str) -> int:
    if type(value) is not int:
        _fail(path, "must be an integer")
    return value


def _number(value: Any, path: str) -> float:
    if type(value) not in (int, float):
        _fail(path, "must be a real JSON number")
    result = float(value)
    if not math.isfinite(result):
        _fail(path, "must be finite")
    return result


def _list(value: Any, path: str) -> list[Any]:
    if type(value) is not list:
        _fail(path, "must be an array")
    return value


def _strict_equal(actual: Any, expected: Any, path: str) -> None:
    """Compare JSON values without Python's bool/int or int/float coercions."""
    if type(expected) is bool:
        if type(actual) is not bool or actual != expected:
            _fail(path, f"must equal {expected!r}")
    elif type(expected) is int:
        if type(actual) is not int or actual != expected:
            _fail(path, f"must equal integer {expected!r}")
    elif type(expected) is float:
        if type(actual) is not float or actual != expected:
            _fail(path, f"must equal float {expected!r}")
    elif type(expected) is str:
        if type(actual) is not str or actual != expected:
            _fail(path, f"must equal {expected!r}")
    elif type(expected) is list:
        items = _list(actual, path)
        if len(items) != len(expected):
            _fail(path, "array length mismatch")
        for index, (item, wanted) in enumerate(zip(items, expected)):
            _strict_equal(item, wanted, f"{path}[{index}]")
    elif type(expected) is dict:
        obj = _exact_keys(actual, set(expected), path)
        for key, wanted in expected.items():
            _strict_equal(obj[key], wanted, f"{path}.{key}")
    else:  # pragma: no cover - the evidence schema contains only JSON types
        _fail(path, "unsupported expected value type")


def _expected_zero(law: str, floor_case: str, parameter: str) -> bool:
    if parameter == "nu":
        return floor_case == "active_floor"
    if parameter == "nu_floor":
        return floor_case == "inactive_floor"
    if parameter == "b":
        return law == "reichardt"
    return False


def validate_evidence(
    result: Any,
    *,
    expected_config: dict[str, Any],
    expected_thresholds: dict[str, Any],
    expected_source_hashes: dict[str, str],
    rerun_callback: Callable[[], dict[str, Any]] | None = None,
) -> None:
    """Validate a wall-force evidence payload against a fresh reference.

    Validation is fail-closed and checks exact object keys, JSON types, all
    derived gradient/summary fields, source hashes, and optionally exact
    equality with a fresh rerun.  It returns ``None`` and raises
    :class:`EvidenceContractError` on the first contract violation.
    """
    top = _exact_keys(
        result,
        {"schema", "config", "thresholds", "source_hashes", "rows", "summary"},
        "result",
    )
    if _string(top["schema"], "result.schema") != (
        "tensorlbm-theme-adapp-1230-1924-95-wall-force-v1"
    ):
        _fail("result.schema", "schema mismatch")

    _strict_equal(top["config"], expected_config, "result.config")
    _strict_equal(top["thresholds"], expected_thresholds, "result.thresholds")
    _strict_equal(top["source_hashes"], expected_source_hashes, "result.source_hashes")

    config = top["config"]
    thresholds = top["thresholds"]
    laws = config["laws"]
    floor_cases = config["floor_cases"]
    parameters = config["parameters"]
    expected_grid = [(law, floor) for law in laws for floor in floor_cases]
    rows = _list(top["rows"], "result.rows")
    if len(rows) != len(expected_grid):
        _fail("result.rows", "row count mismatch")

    nonzero_errors: list[float] = []
    zero_errors: list[float] = []
    objectives: list[float] = []
    all_gradients_within_limit = True

    for index, (row, (expected_law, expected_floor)) in enumerate(zip(rows, expected_grid)):
        path = f"result.rows[{index}]"
        row = _exact_keys(
            row,
            {
                "law",
                "floor_case",
                "objective",
                "gradients",
                "gradient_ranking",
                "all_finite",
                "objective_positive",
                "all_gradients_within_limit",
            },
            path,
        )
        law = _string(row["law"], f"{path}.law")
        floor_case = _string(row["floor_case"], f"{path}.floor_case")
        if (law, floor_case) != (expected_law, expected_floor):
            _fail(path, "row grid mismatch")
        objective = _number(row["objective"], f"{path}.objective")
        if objective <= thresholds["minimum_objective"]:
            _fail(f"{path}.objective", "must exceed the minimum objective")
        objectives.append(objective)

        gradients = _exact_keys(row["gradients"], set(parameters), f"{path}.gradients")
        row_limit = True
        for parameter in parameters:
            item_path = f"{path}.gradients.{parameter}"
            item = _exact_keys(
                gradients[parameter],
                {
                    "expected_zero",
                    "ad",
                    "fd",
                    "absolute_error",
                    "relative_error",
                    "within_limit",
                },
                item_path,
            )
            expected_zero = _expected_zero(law, floor_case, parameter)
            if _boolean(item["expected_zero"], f"{item_path}.expected_zero") != expected_zero:
                _fail(f"{item_path}.expected_zero", "zero-gradient semantics mismatch")
            ad = _number(item["ad"], f"{item_path}.ad")
            fd = _number(item["fd"], f"{item_path}.fd")
            absolute = abs(ad - fd)
            recorded_absolute = _number(item["absolute_error"], f"{item_path}.absolute_error")
            if recorded_absolute != absolute:
                _fail(f"{item_path}.absolute_error", "is not derived from AD/FD")
            relative = _number(item["relative_error"], f"{item_path}.relative_error")
            if expected_zero:
                if relative != 0.0:
                    _fail(f"{item_path}.relative_error", "zero-gradient relative error must be zero")
                if absolute > thresholds["zero_ad_fd_absolute_error"]:
                    _fail(item_path, "zero-gradient tolerance exceeded")
                zero_errors.append(absolute)
                within_limit = True
            else:
                expected_relative = absolute / max(abs(fd), 1.0e-300)
                if relative != expected_relative:
                    _fail(f"{item_path}.relative_error", "is not derived from AD/FD")
                if ad == 0.0 or fd == 0.0:
                    _fail(item_path, "nonzero gradient is zero")
                if relative > thresholds["nonzero_ad_fd_relative_error"]:
                    _fail(item_path, "nonzero-gradient tolerance exceeded")
                nonzero_errors.append(relative)
                within_limit = True
            if _boolean(item["within_limit"], f"{item_path}.within_limit") is not within_limit:
                _fail(f"{item_path}.within_limit", "does not match the recomputed result")
            row_limit = row_limit and within_limit

        if _boolean(row["all_finite"], f"{path}.all_finite") is not True:
            _fail(f"{path}.all_finite", "must be true")
        if _boolean(row["objective_positive"], f"{path}.objective_positive") is not True:
            _fail(f"{path}.objective_positive", "must be true")
        if _boolean(row["all_gradients_within_limit"], f"{path}.all_gradients_within_limit") is not row_limit:
            _fail(f"{path}.all_gradients_within_limit", "does not match the recomputed result")
        all_gradients_within_limit = all_gradients_within_limit and row_limit

        expected_ranking = sorted(parameters, key=lambda name: abs(gradients[name]["ad"]), reverse=True)
        ranking = _list(row["gradient_ranking"], f"{path}.gradient_ranking")
        if len(ranking) != len(expected_ranking):
            _fail(f"{path}.gradient_ranking", "length mismatch")
        for rank, (actual, wanted) in enumerate(zip(ranking, expected_ranking)):
            if _string(actual, f"{path}.gradient_ranking[{rank}]") != wanted:
                _fail(f"{path}.gradient_ranking", "is not derived from raw AD values")

    expected_summary = {
        "case_count": len(rows),
        "all_finite": True,
        "all_objectives_positive": True,
        "all_gradients_within_limit": all_gradients_within_limit,
        "min_objective": min(objectives),
        "max_nonzero_relative_error": max(nonzero_errors),
        "max_zero_absolute_error": max(zero_errors),
        "nonzero_gradient_count": len(nonzero_errors),
        "zero_gradient_count": len(zero_errors),
    }
    expected_summary["pass"] = (
        expected_summary["case_count"] == 6
        and expected_summary["all_finite"]
        and expected_summary["all_objectives_positive"]
        and expected_summary["all_gradients_within_limit"]
        and expected_summary["max_nonzero_relative_error"]
        <= thresholds["nonzero_ad_fd_relative_error"]
        and expected_summary["max_zero_absolute_error"]
        <= thresholds["zero_ad_fd_absolute_error"]
    )
    _strict_equal(top["summary"], expected_summary, "result.summary")

    if rerun_callback is not None:
        fresh = rerun_callback()
        validate_evidence(
            fresh,
            expected_config=expected_config,
            expected_thresholds=expected_thresholds,
            expected_source_hashes=expected_source_hashes,
            rerun_callback=None,
        )
        if result != fresh:
            _fail("result", "does not exactly match a fresh rerun")
