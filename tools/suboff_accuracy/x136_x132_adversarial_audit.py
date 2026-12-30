#!/usr/bin/env python3
"""Independent adversarial audit of the X132 strict evidence gate.

The audit reproduces the X21 baseline and X132 mutation conclusions, then
challenges X132 with predeclared container, series-context, timestamp, and
symlink mutations.  It performs no flow-solver run and makes no physical
accuracy claim.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = Path(__file__).resolve().parent
TARGET_TOOL = TOOLS_DIR / "x132_x21_adversarial_audit.py"
TARGET_JSON = REPO_ROOT / "docs/suboff_accuracy/X132_x21_adversarial_audit.json"
TARGET_MD = REPO_ROOT / "docs/suboff_accuracy/X132_x21_adversarial_audit.md"
X21_TOOL = TOOLS_DIR / "x21_implied_re_audit.py"
X21_JSON = REPO_ROOT / "docs/suboff_accuracy/X21_implied_re_audit.json"
DEFAULT_OUT = REPO_ROOT / "docs/suboff_accuracy/X136_x132_adversarial_audit.json"
DEFAULT_MD = REPO_ROOT / "docs/suboff_accuracy/X136_x132_adversarial_audit.md"
SCHEMA = "suboff-accuracy-x136-x132-adversarial-audit/v1"
REL_TOL = 1.0e-12


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


x132 = _load_module("x132_target_for_x136", TARGET_TOOL)
x21 = _load_module("x21_target_for_x136", X21_TOOL)

BASELINE_MUTATION_NAMES = (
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

NEW_MUTATION_NAMES = (
    "re_list",
    "re_dict",
    "ct_list",
    "ct_dict",
    "series_re_string",
    "series_tau_bool",
    "series_y_plus_inverted",
    "series_steps_list",
    "generated_utc_missing",
    "generated_utc_bool",
    "generated_utc_number",
    "generated_utc_bad_string",
    "generated_utc_naive",
    "generated_utc_future",
    "symlink_results",
    "symlink_case",
)

BUNDLE_MUTATIONS = frozenset(
    name for name in NEW_MUTATION_NAMES if name.startswith("generated_utc_")
)
SYMLINK_MUTATIONS = frozenset({"symlink_results", "symlink_case"})


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _strict_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _strict_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON float: {token}")
    if value == 0.0 and Decimal(token) != 0:
        raise ValueError(f"JSON float underflow: {token}")
    return value


def load_json_strict(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_strict_pairs,
        parse_constant=_reject_constant,
        parse_float=_strict_float,
    )


def _source_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for pattern in x21.DEFAULT_SOURCE_GLOBS:
        files.extend(sorted(root.glob(pattern)))
    return sorted({path for path in files if path.is_file() or path.is_symlink()})


def _required_files(root: Path) -> tuple[Path, ...]:
    return (
        root / "benchmarks/LBM-SUBOFF-BENCH/case.json",
        root / "docs/suboff_accuracy/SP0_analysis.json",
    )


def _check_regular_file(path: Path, root: Path, errors: list[str]) -> bool:
    relative = path.relative_to(root)
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            errors.append(f"{relative.as_posix()}: symbolic links are not evidence files")
            return False
    if not path.is_file():
        errors.append(f"{relative.as_posix()}: required regular file is missing")
        return False
    return True


def _numeric_aliases() -> dict[str, str]:
    aliases: dict[str, str] = {}
    for concept in x21.NUMERIC_CONCEPTS:
        for key in x21.FIELD_ALIASES[concept]:
            aliases[key.lower()] = concept
    return aliases


NUMERIC_ALIASES = _numeric_aliases()


def _is_total_ct_key(key: str) -> bool:
    lowered = key.lower()
    return lowered in x21.CT_TOTAL_KEYS and not any(
        blocked in lowered for blocked in x21.CT_BLOCK_SUBSTRINGS
    )


def _require_real(value: Any, where: str, label: str, errors: list[str]) -> None:
    if isinstance(value, bool) or type(value) not in (int, float):
        errors.append(f"{where}: {label} must be a real JSON number")
        return
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        errors.append(f"{where}: {label} cannot be represented: {type(exc).__name__}")
        return
    if not math.isfinite(converted):
        errors.append(f"{where}: {label} must be finite")


def _validate_y_plus_bounds(value: Any, where: str, errors: list[str]) -> None:
    if not isinstance(value, list) or len(value) != 2:
        errors.append(f"{where}: y_plus_bounds must contain exactly two numbers")
        return
    for index, item in enumerate(value):
        _require_real(item, f"{where}[{index}]", "y_plus bound", errors)
        if isinstance(item, bool) or type(item) not in (int, float):
            continue
        try:
            if not math.isfinite(float(item)) or float(item) <= 0.0:
                errors.append(f"{where}[{index}]: y_plus bound must be positive and finite")
        except (TypeError, ValueError, OverflowError):
            pass
    if all(type(item) in (int, float) and not isinstance(item, bool) for item in value):
        try:
            if float(value[0]) > float(value[1]):
                errors.append(f"{where}: y_plus_bounds must be ordered low to high")
        except (TypeError, ValueError, OverflowError):
            pass


def _validate_numeric_fields(node: Any, pointer: str, errors: list[str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            child = f"{pointer}/{key}"
            lowered = str(key).lower()
            if _is_total_ct_key(lowered):
                _require_real(value, child, "C_T", errors)
            concept = NUMERIC_ALIASES.get(lowered)
            if concept is not None and value is not None:
                if concept == "y_plus_bounds":
                    _validate_y_plus_bounds(value, child, errors)
                else:
                    _require_real(value, child, concept, errors)
            _validate_numeric_fields(value, child, errors)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            _validate_numeric_fields(value, f"{pointer}/{index}", errors)


def _contains_nonfinite(value: Any) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, dict):
        return any(_contains_nonfinite(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_nonfinite(item) for item in value)
    return False


def strict_validate_repo(root: Path) -> list[str]:
    errors: list[str] = []
    for path in _required_files(root):
        if _check_regular_file(path, root, errors):
            try:
                load_json_strict(path)
            except (OSError, TypeError, ValueError) as exc:
                errors.append(f"{path.relative_to(root).as_posix()}: {type(exc).__name__}: {exc}")
    for path in _source_files(root):
        relative = path.relative_to(root).as_posix()
        if not _check_regular_file(path, root, errors):
            continue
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


def _validate_timestamp(value: Any) -> None:
    if not isinstance(value, str):
        raise TypeError("generated_utc must be a timezone-aware ISO string")
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("generated_utc must be an ISO timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("generated_utc must include a timezone offset")
    if parsed > dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=1):
        raise ValueError("generated_utc is more than one day in the future")


def _tree_errors(actual: Any, expected: Any, where: str = "") -> list[str]:
    errors: list[str] = []
    if type(actual) is not type(expected):
        return [f"{where}: type {type(actual).__name__} != {type(expected).__name__}"]
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            return [f"{where}: key mismatch"]
        for key in sorted(expected):
            errors.extend(_tree_errors(actual[key], expected[key], f"{where}.{key}"))
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            return [f"{where}: length mismatch"]
        for index, (left, right) in enumerate(zip(actual, expected)):
            errors.extend(_tree_errors(left, right, f"{where}[{index}]"))
    elif isinstance(expected, float):
        if not math.isfinite(actual) or actual != expected:
            errors.append(f"{where}: {actual!r} != {expected!r}")
    elif actual != expected:
        errors.append(f"{where}: {actual!r} != {expected!r}")
    return errors


def strict_validate_bundle(root: Path, json_path: Path, markdown_path: Path) -> list[str]:
    errors = strict_validate_repo(root)
    try:
        saved = load_json_strict(json_path)
    except (OSError, TypeError, ValueError) as exc:
        return errors + [f"saved evidence: {type(exc).__name__}: {exc}"]
    if not isinstance(saved, dict):
        return errors + ["saved evidence: top-level value must be an object"]
    try:
        _validate_timestamp(saved.get("generated_utc"))
    except (TypeError, ValueError) as exc:
        errors.append(f"saved evidence.generated_utc: {type(exc).__name__}: {exc}")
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


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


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
    _write_json(path, document)
    return root


def _mutate_baseline(root: Path, name: str) -> None:
    path = root / "benchmarks/LBM-SUBOFF-BENCH/results.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    if name == "duplicate_ct_key":
        text = path.read_text(encoding="utf-8").replace(
            '"Ct_cv": 0.08', '"Ct_cv": 0.08, "Ct_cv": 0.08', 1
        )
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
        raise ValueError(f"unknown baseline mutation: {name}")
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _make_bundle(root: Path) -> tuple[Path, Path, dict[str, Any]]:
    report = x21.build_report(root)
    json_path = root / "X136_evidence.json"
    markdown_path = root / "X136_evidence.md"
    _write_json(json_path, report)
    markdown_path.write_text(x21.render_markdown(report), encoding="utf-8")
    return json_path, markdown_path, report


def _mutate_new(root: Path, name: str) -> None:
    if name in BUNDLE_MUTATIONS:
        json_path, markdown_path, report = _make_bundle(root)
        if name == "generated_utc_missing":
            report.pop("generated_utc")
        elif name == "generated_utc_bool":
            report["generated_utc"] = True
        elif name == "generated_utc_number":
            report["generated_utc"] = 1
        elif name == "generated_utc_bad_string":
            report["generated_utc"] = "not-a-time"
        elif name == "generated_utc_naive":
            report["generated_utc"] = "2026-01-01T00:00:00"
        elif name == "generated_utc_future":
            report["generated_utc"] = "2999-01-01T00:00:00+00:00"
        else:
            raise ValueError(f"unknown bundle mutation: {name}")
        _write_json(json_path, report)
        markdown_path.write_text(x21.render_markdown(report), encoding="utf-8")
        return
    if name in SYMLINK_MUTATIONS:
        relative = (
            "benchmarks/LBM-SUBOFF-BENCH/results.json"
            if name == "symlink_results"
            else "benchmarks/LBM-SUBOFF-BENCH/case.json"
        )
        path = root / relative
        external = root / (path.name + ".external")
        external.write_bytes(path.read_bytes())
        path.unlink()
        path.symlink_to(external)
        return
    path = root / "benchmarks/LBM-SUBOFF-BENCH/results.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    if name == "re_list":
        document["configuration"]["reynolds"] = [1.0e7]
    elif name == "re_dict":
        document["configuration"]["reynolds"] = {"value": 1.0e7}
    elif name == "ct_list":
        document["result"]["Ct_cv"] = [0.08]
    elif name == "ct_dict":
        document["result"]["Ct_cv"] = {"value": 0.08}
    elif name == "series_re_string":
        document["ct_time_series"][0]["reynolds"] = "bad"
    elif name == "series_tau_bool":
        document["ct_time_series"][0]["tau"] = True
    elif name == "series_y_plus_inverted":
        document["ct_time_series"][0]["y_plus_bounds"] = [5000.0, 30.0]
    elif name == "series_steps_list":
        document["ct_time_series"][0]["steps"] = [1]
    else:
        raise ValueError(f"unknown source mutation: {name}")
    _write_json(path, document)


def _behavior(call: Callable[[], Any]) -> dict[str, Any]:
    try:
        value = call()
    except Exception as exc:  # target behavior is recorded, not hidden
        return {"returned": False, "error_type": type(exc).__name__, "error": str(exc)[:160]}
    return {"returned": True, "finite": not _contains_nonfinite(value)}


def _target_errors(root: Path, name: str) -> list[str]:
    if name in BUNDLE_MUTATIONS:
        json_path, markdown_path, _ = _make_bundle(root)
        # _mutate_new recreates the same bundle before changing it.
        _mutate_new(root, name)
        return x132.strict_validate_bundle(root, json_path, markdown_path)
    return x132.strict_validate_repo(root)


def _reference_errors(root: Path, name: str) -> list[str]:
    if name in BUNDLE_MUTATIONS:
        json_path, markdown_path, _ = _make_bundle(root)
        _mutate_new(root, name)
        return strict_validate_bundle(root, json_path, markdown_path)
    return strict_validate_repo(root)


def evaluate_baseline_mutations() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in BASELINE_MUTATION_NAMES:
        with tempfile.TemporaryDirectory(prefix="x136_baseline_") as temporary:
            root = make_clean_repo(Path(temporary) / "repo")
            _mutate_baseline(root, name)
            target = _behavior(lambda: x21.build_report(root))
            target_accepted = target["returned"]
            if target_accepted:
                try:
                    json.dumps(target)
                except (TypeError, ValueError, OverflowError):
                    target_accepted = False
            x132_errors = x132.strict_validate_repo(root)
            x136_errors = strict_validate_repo(root)
            rows.append(
                {
                    "name": name,
                    "x21_accepted": target_accepted,
                    "x21_behavior": target,
                    "x132_rejected": bool(x132_errors),
                    "x132_error_count": len(x132_errors),
                    "x136_rejected": bool(x136_errors),
                    "x136_error_count": len(x136_errors),
                }
            )
    return rows


def evaluate_new_mutations() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in NEW_MUTATION_NAMES:
        with tempfile.TemporaryDirectory(prefix="x136_mutation_") as temporary:
            root = make_clean_repo(Path(temporary) / "repo")
            _mutate_new(root, name)
            x132_errors = _target_errors(root, name)
            x136_errors = _reference_errors(root, name)
            rows.append(
                {
                    "name": name,
                    "class": (
                        "bundle_timestamp"
                        if name in BUNDLE_MUTATIONS
                        else "symlink_source"
                        if name in SYMLINK_MUTATIONS
                        else "source_type_or_series_context"
                    ),
                    "x132_accepted": not bool(x132_errors),
                    "x132_error_count": len(x132_errors),
                    "x132_errors": x132_errors[:5],
                    "x136_rejected": bool(x136_errors),
                    "x136_error_count": len(x136_errors),
                    "x136_errors": x136_errors[:5],
                }
            )
    return rows


def _compare_value(actual: Any, expected: Any, where: str, errors: list[str], max_error: list[float]) -> None:
    if type(actual) is not type(expected):
        errors.append(f"{where}: type {type(actual).__name__} != {type(expected).__name__}")
        return
    if isinstance(expected, dict):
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
    elif isinstance(expected, float):
        if not math.isfinite(actual):
            errors.append(f"{where}: non-finite actual value")
            return
        difference = abs(actual - expected)
        denominator = max(abs(expected), 1.0e-300)
        max_error[0] = max(max_error[0], difference / denominator)
        if difference > REL_TOL * denominator:
            errors.append(f"{where}: {actual!r} != {expected!r}")
    elif actual != expected:
        errors.append(f"{where}: {actual!r} != {expected!r}")


def _pointer_get(document: Any, pointer: str) -> Any:
    if pointer == "":
        return document
    if not pointer.startswith("/"):
        raise ValueError(f"invalid JSON pointer: {pointer}")
    current = document
    for raw_token in pointer[1:].split("/"):
        token = raw_token.replace("~1", "/").replace("~0", "~")
        if isinstance(current, list):
            current = current[int(token)]
        elif isinstance(current, dict):
            current = current[token]
        else:
            raise ValueError(f"JSON pointer traverses a scalar: {pointer}")
    return current


def _check_close(
    actual: Any,
    expected: Any,
    where: str,
    errors: list[str],
    max_error: list[float],
) -> None:
    if isinstance(actual, bool) or isinstance(expected, bool):
        errors.append(f"{where}: boolean is not a numeric evidence value")
        return
    try:
        left = float(actual)
        right = float(expected)
    except (TypeError, ValueError, OverflowError):
        errors.append(f"{where}: non-numeric evidence value")
        return
    if not math.isfinite(left) or not math.isfinite(right):
        errors.append(f"{where}: non-finite evidence value")
        return
    difference = abs(left - right)
    denominator = max(abs(right), 1.0e-300)
    max_error[0] = max(max_error[0], difference / denominator)
    if difference > REL_TOL * denominator:
        errors.append(f"{where}: {left!r} != {right!r}")


def _independent_row_check(
    row: dict[str, Any],
    document: Any,
    one_plus_k: float,
    errors: list[str],
    max_error: list[float],
) -> None:
    where = f"{row['source_file']}:{row['ct_pointer']}"
    pointer = row["ct_pointer"]
    if "/*/" in pointer:
        prefix, key = pointer.split("/*/", 1)
        series = _pointer_get(document, prefix)
        if not isinstance(series, list):
            errors.append(f"{where}: series prefix is not a list")
            return
        values = [item[key] for item in series if isinstance(item, dict) and key in item]
        if not values:
            errors.append(f"{where}: series has no values")
            return
        mean = math.fsum(values) / len(values)
        _check_close(row["ct"], mean, f"{where}.ct", errors, max_error)
        summary = row.get("series")
        if not isinstance(summary, dict):
            errors.append(f"{where}: missing series summary")
        else:
            _check_close(summary["count"], len(values), f"{where}.series.count", errors, max_error)
            _check_close(summary["mean"], mean, f"{where}.series.mean", errors, max_error)
            _check_close(summary["min"], min(values), f"{where}.series.min", errors, max_error)
            _check_close(summary["max"], max(values), f"{where}.series.max", errors, max_error)
            steps: list[float] = []
            for item in series:
                if not isinstance(item, dict):
                    continue
                for step_key in ("step", "iteration", "iter", "time", "t"):
                    if step_key in item:
                        steps.append(float(item[step_key]))
                        break
            if steps and "first_step" in summary:
                _check_close(summary["first_step"], min(steps), f"{where}.series.first_step", errors, max_error)
            if steps and "last_step" in summary:
                _check_close(summary["last_step"], max(steps), f"{where}.series.last_step", errors, max_error)
    else:
        _check_close(row["ct"], _pointer_get(document, pointer), f"{where}.ct", errors, max_error)

    for concept, field_pointer in row.get("field_pointers", {}).items():
        raw = _pointer_get(document, field_pointer)
        if concept not in row:
            errors.append(f"{where}: missing row field {concept}")
            continue
        if concept == "y_plus_bounds":
            if not isinstance(raw, list) or len(raw) != 2 or row[concept] != raw:
                errors.append(f"{where}.{concept}: pointer value mismatch")
            else:
                for index, (left, right) in enumerate(zip(row[concept], raw)):
                    _check_close(left, right, f"{where}.{concept}[{index}]", errors, max_error)
        elif type(row[concept]) in (int, float):
            _check_close(row[concept], raw, f"{where}.{concept}", errors, max_error)
        elif row[concept] != raw:
            errors.append(f"{where}.{concept}: pointer value mismatch")

    derived = row.get("derived", {})
    re_declared = row.get("re_declared")
    re_collision = row.get("re_collision")
    if re_declared and re_collision and "re_collision_over_declared" in derived:
        _check_close(
            derived["re_collision_over_declared"],
            re_collision / re_declared,
            f"{where}.derived.re_collision_over_declared",
            errors,
            max_error,
        )
    if re_declared and re_declared > 1.0e5 and "line_at_declared" in derived:
        line = one_plus_k * 0.075 / (math.log10(re_declared) - 2.0) ** 2
        _check_close(derived["line_at_declared"], line, f"{where}.derived.line_at_declared", errors, max_error)
        if row.get("ct") is not None and "ct_over_line_declared" in derived:
            _check_close(
                derived["ct_over_line_declared"],
                row["ct"] / line,
                f"{where}.derived.ct_over_line_declared",
                errors,
                max_error,
            )
    if row.get("collision_nu") is not None and "tau_from_collision_nu" in derived:
        _check_close(
            derived["tau_from_collision_nu"],
            0.5 + 3.0 * row["collision_nu"],
            f"{where}.derived.tau_from_collision_nu",
            errors,
            max_error,
        )


def independent_row_replay(committed: dict[str, Any]) -> dict[str, Any]:
    documents = {
        path.relative_to(REPO_ROOT).as_posix(): load_json_strict(path)
        for path in _source_files(REPO_ROOT)
        if path.is_file() and not path.is_symlink()
    }
    errors: list[str] = []
    max_error = [0.0]
    matches = 0
    for index, row in enumerate(committed["rows"]):
        row_errors: list[str] = []
        try:
            document = documents[row["source_file"]]
            _independent_row_check(
                row,
                document,
                float(committed["inputs"]["one_plus_k"]),
                row_errors,
                max_error,
            )
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            row_errors.append(f"rows[{index}]: {type(exc).__name__}: {exc}")
        if not row_errors:
            matches += 1
        errors.extend(row_errors[:3])
    return {
        "n_rows": len(committed["rows"]),
        "n_row_matches": matches,
        "max_relative_error": max_error[0],
        "errors": errors[:10],
    }


def reproduce_baseline() -> dict[str, Any]:
    committed = load_json_strict(X21_JSON)
    fresh = x21.build_report(REPO_ROOT)
    errors: list[str] = []
    max_error = [0.0]
    row_matches = 0
    for index, (actual, expected) in enumerate(zip(fresh["rows"], committed["rows"])):
        row_errors: list[str] = []
        _compare_value(actual, expected, f"rows[{index}]", row_errors, max_error)
        if not row_errors:
            row_matches += 1
        errors.extend(row_errors[:3])
    if len(fresh["rows"]) != len(committed["rows"]):
        errors.append("row count mismatch")
    counts_equal = fresh["counts"] == committed["counts"]
    verdict_counts_equal = fresh["verdict_counts"] == committed["verdict_counts"]
    predictions_equal = fresh["predictions"] == committed["predictions"]
    current_hashes = {
        path.relative_to(REPO_ROOT).as_posix(): _sha256(path)
        for path in _source_files(REPO_ROOT)
        if path.is_file() and not path.is_symlink()
    }
    archived = load_json_strict(TARGET_JSON)
    expected_hashes = archived["baseline"]["source_hashes"]
    hash_matches = sum(current_hashes.get(key) == value for key, value in expected_hashes.items())
    independent = independent_row_replay(committed)
    return {
        "n_source_files": len(current_hashes),
        "n_hash_matches": hash_matches,
        "n_rows": len(fresh["rows"]),
        "n_row_matches": row_matches,
        "max_relative_error": max_error[0],
        "counts_equal": counts_equal,
        "verdict_counts_equal": verdict_counts_equal,
        "predictions_equal": predictions_equal,
        "predictions": fresh["predictions"],
        "independent_rows": independent,
        "errors": errors[:10],
    }


def _target_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", str(TARGET_TOOL.relative_to(REPO_ROOT))],
            cwd=REPO_ROOT,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_audit() -> dict[str, Any]:
    baseline = reproduce_baseline()
    baseline_mutations = evaluate_baseline_mutations()
    mutations = evaluate_new_mutations()
    with tempfile.TemporaryDirectory(prefix="x136_clean_") as temporary:
        root = make_clean_repo(Path(temporary) / "repo")
        clean_x132_errors = x132.strict_validate_repo(root)
        clean_x136_errors = strict_validate_repo(root)
        clean_rows = len(x21.build_report(root)["rows"])
        json_path, markdown_path, _ = _make_bundle(root)
        clean_bundle_x132_errors = x132.strict_validate_bundle(root, json_path, markdown_path)
        clean_bundle_x136_errors = strict_validate_bundle(root, json_path, markdown_path)
    n_x132_accepts = sum(row["x132_accepted"] for row in mutations)
    n_x136_rejections = sum(row["x136_rejected"] for row in mutations)
    n_baseline_x21_accepts = sum(row["x21_accepted"] for row in baseline_mutations)
    n_baseline_x132_rejections = sum(row["x132_rejected"] for row in baseline_mutations)
    n_baseline_x136_rejections = sum(row["x136_rejected"] for row in baseline_mutations)
    clean_pass = not any(
        (
            clean_x132_errors,
            clean_x136_errors,
            clean_bundle_x132_errors,
            clean_bundle_x136_errors,
        )
    )
    baseline_pass = (
        baseline["n_hash_matches"] == baseline["n_source_files"] == 89
        and baseline["n_row_matches"] == baseline["n_rows"] == 94
        and baseline["independent_rows"]["n_row_matches"] == 94
        and baseline["counts_equal"]
        and baseline["verdict_counts_equal"]
        and baseline["predictions_equal"]
        and n_baseline_x21_accepts == 16
        and n_baseline_x132_rejections == 16
        and n_baseline_x136_rejections == 16
    )
    target_gate_pass = n_x132_accepts == 0
    strict_reference_pass = clean_pass and n_x136_rejections == len(NEW_MUTATION_NAMES)
    findings = [
        {
            "id": "X136-F1",
            "severity": "high",
            "blocking": True,
            "finding": "Numeric C_T fields accept list/dict containers and Reynolds fields accept lists; malformed evidence can bypass scalar type checks while X21 still builds a report.",
            "evidence": ["re_list", "ct_list", "ct_dict", "series_steps_list"],
            "remediation": "Require real JSON scalars for every numeric alias and C_T key; recurse into all containers.",
        },
        {
            "id": "X136-F2",
            "severity": "high",
            "blocking": True,
            "finding": "Time-series elements are not recursively validated, so string/boolean Reynolds, boolean tau, and inverted y+ bounds inside a series are accepted.",
            "evidence": ["series_re_string", "series_tau_bool", "series_y_plus_inverted"],
            "remediation": "Validate every series element with the same numeric contract as top-level records.",
        },
        {
            "id": "X136-F3",
            "severity": "high",
            "blocking": True,
            "finding": "strict_validate_bundle removes generated_utc before comparison without validating it; missing, non-string, malformed, naive, and far-future timestamps are accepted.",
            "evidence": [
                "generated_utc_missing",
                "generated_utc_bool",
                "generated_utc_number",
                "generated_utc_bad_string",
                "generated_utc_naive",
                "generated_utc_future",
            ],
            "remediation": "Require a timezone-aware ISO timestamp before excluding it from deterministic content comparison.",
        },
        {
            "id": "X136-F4",
            "severity": "high",
            "blocking": True,
            "finding": "Source and anchor files may be symbolic links; the strict gate follows them and accepts evidence whose bytes are outside the repository tree.",
            "evidence": ["symlink_results", "symlink_case"],
            "remediation": "Reject symbolic links in every path component of required and scanned evidence files.",
        },
    ]
    return {
        "schema": SCHEMA,
        "target": {
            "name": "X132 strict evidence gate for the X21 archived Reynolds-number report",
            "commit": _target_commit(),
            "tool": "tools/suboff_accuracy/x132_x21_adversarial_audit.py",
            "evidence": "docs/suboff_accuracy/X132_x21_adversarial_audit.json",
            "tool_sha256": _sha256(TARGET_TOOL),
            "evidence_json_sha256": _sha256(TARGET_JSON),
            "evidence_markdown_sha256": _sha256(TARGET_MD),
        },
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "node_hours": 0.0,
            "physical_accuracy_claim": False,
            "independence_limitation": "One executor implemented and ran the audit; no second model or external reviewer has repeated it. Baseline mutation replay uses independently written mutations but the same synthetic control contract.",
        },
        "summary": {
            "n_baseline_source_files": baseline["n_source_files"],
            "n_baseline_hash_matches": baseline["n_hash_matches"],
            "n_baseline_rows": baseline["n_rows"],
            "n_baseline_row_matches": baseline["n_row_matches"],
            "n_baseline_independent_row_matches": baseline["independent_rows"]["n_row_matches"],
            "max_baseline_relative_error": baseline["max_relative_error"],
            "max_baseline_independent_relative_error": baseline["independent_rows"]["max_relative_error"],
            "n_baseline_mutations": len(baseline_mutations),
            "n_baseline_x21_accepts": n_baseline_x21_accepts,
            "n_baseline_x132_rejections": n_baseline_x132_rejections,
            "n_baseline_x136_rejections": n_baseline_x136_rejections,
            "n_new_mutations": len(mutations),
            "n_x132_false_accepts": n_x132_accepts,
            "n_x136_strict_rejections": n_x136_rejections,
            "clean_control_pass": clean_pass,
            "baseline_pass": baseline_pass,
            "target_gate_pass": target_gate_pass,
            "strict_reference_pass": strict_reference_pass,
        },
        "baseline": baseline,
        "baseline_mutations": baseline_mutations,
        "clean_control": {
            "rows": clean_rows,
            "x132_repo_errors": clean_x132_errors,
            "x136_repo_errors": clean_x136_errors,
            "x132_bundle_errors": clean_bundle_x132_errors,
            "x136_bundle_errors": clean_bundle_x136_errors,
        },
        "mutations": mutations,
        "findings": findings,
        "checks_not_run": [
            "flow-solver run or physical C_T accuracy assessment",
            "remote execution",
            "concurrency, permissions, rollback, and large-allocation exhaustion testing",
            "independent second-model reproduction",
        ],
        "disposition": "request_changes_to_X132_before_use_as_a_strict_evidence_gate",
    }


def render_markdown(audit: dict[str, Any]) -> str:
    summary = audit["summary"]
    lines = [
        "# X136 — independent adversarial audit of the X132 strict evidence gate",
        "",
        "## Scope and independence",
        "",
        f"Reviewed X132 commit `{audit['target']['commit'][:12]}`. The executor independently "
        "reconstructed the X21 baseline, replayed the sixteen X132 source mutations, and applied "
        "sixteen new predeclared evidence mutations. No solver step or remote job was used. "
        "A second model or external reviewer has not repeated this audit.",
        "",
        "## Baseline reproduction",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| source hashes matched | {summary['n_baseline_hash_matches']}/{summary['n_baseline_source_files']} |",
        f"| rows re-executed against committed evidence | {summary['n_baseline_row_matches']}/{summary['n_baseline_rows']} |",
        f"| rows independently pointer/arithmetic checked | {summary['n_baseline_independent_row_matches']}/{summary['n_baseline_rows']} |",
        f"| maximum re-execution row relative error | {summary['max_baseline_relative_error']:.3e} |",
        f"| maximum independent relative error | {summary['max_baseline_independent_relative_error']:.3e} |",
        f"| X132 baseline mutations reproduced | {summary['n_baseline_x132_rejections']}/{summary['n_baseline_mutations']} |",
        f"| clean synthetic control accepted | {summary['clean_control_pass']} |",
        "",
        "## New predeclared evidence mutations",
        "",
        "| mutation | class | X132 accepted | X136 rejected |",
        "|---|---|---:|---:|",
    ]
    for row in audit["mutations"]:
        lines.append(
            f"| {row['name']} | {row['class']} | {row['x132_accepted']} | {row['x136_rejected']} |"
        )
    lines.extend(
        [
            "",
            f"X132 falsely accepted **{summary['n_x132_false_accepts']}/{summary['n_new_mutations']}** "
            f"new malformed-evidence mutations; the X136 strict reference rejected "
            f"**{summary['n_x136_strict_rejections']}/{summary['n_new_mutations']}**.",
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
            "- The clean control is synthetic and tests only the evidence contract; it is not physical evidence.",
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
    json_path: Path = DEFAULT_OUT,
    markdown_path: Path = DEFAULT_MD,
) -> dict[str, Any]:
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
        print(f"X136 check failed: {type(exc).__name__}: {exc}", file=sys.stderr)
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


def main(argv: Sequence[str] | None = None) -> int:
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
        print(
            json.dumps(
                {"ok": audit["summary"]["strict_reference_pass"], "summary": audit["summary"]},
                sort_keys=True,
            )
        )
        return 0 if audit["summary"]["strict_reference_pass"] else 2
    print(json.dumps(audit["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
