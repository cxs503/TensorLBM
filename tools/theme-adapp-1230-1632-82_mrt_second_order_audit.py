"""Independent adversarial audit of the full-rate MRT second-order AD gate.

The original gate checks several raw/metric/summary relationships, but it does
not bind every scalar, output hash, or interpretation field to a fresh run.
This auditor reloads the archived evidence with strict JSON semantics,
recomputes the scalar sufficient statistics, reruns the original numerical
harness, and exercises a predeclared mutation catalogue against both gates.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import io
import json
import math
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TASK_KEY = "theme-adapp-1230-1632-82"
ORIGINAL_TOOL = ROOT / "tools" / "theme-adapp-1230-1552-41_mrt_full_rate_second_order.py"
ARCHIVED_EVIDENCE = ROOT / "docs" / "theme-adapp-1230-1552-41" / "results.json"
SCHEMA = "tensorlbm.ad.mrt_full_rate_second_order.audit/v1"
RECOMPUTE_ABS_TOL = 1.0e-12
RECOMPUTE_REL_TOL = 1.0e-12

TOP_KEYS = {
    "schema",
    "task_key",
    "provenance",
    "config",
    "thresholds",
    "rows",
    "summary",
    "verdict",
}
PROVENANCE_KEYS = {
    "harness_sha256",
    "device",
    "dtype",
    "torch_version",
    "input_state_sha256",
    "probe_sha256",
    "source_sha256",
}
CONFIG_KEYS = {
    "shape_nzyx",
    "steps",
    "seed",
    "fd_h",
    "d2_h",
    "scopes",
    "directions",
    "base_rates",
}
THRESHOLD_KEYS = {
    "forward_relative_error",
    "gradient_relative_error",
    "hvp_eager_relative_error",
    "hvp_fd_relative_error",
    "scalar_second_relative_error",
}
ROW_KEYS = {
    "scope",
    "direction",
    "steps",
    "solid",
    "closures",
    "parameter_values",
    "loss",
    "eager_loss",
    "legacy_loss",
    "v_dot_hv",
    "scalar_second",
    "raw",
    "metrics",
    "legacy_metrics",
    "finite",
    "pass",
    "legacy_detected",
    "fixed_output_sha256",
    "eager_output_sha256",
    "legacy_output_sha256",
}
RAW_KEYS = {
    "forward",
    "gradient",
    "hvp_eager",
    "hvp_fd",
    "scalar_second",
    "legacy_forward",
    "legacy_gradient",
    "legacy_hvp_eager",
    "legacy_hvp_fd",
}
METRIC_KEYS = THRESHOLD_KEYS
LEGACY_METRIC_KEYS = {
    "forward_relative_error",
    "gradient_relative_error",
    "hvp_eager_relative_error",
    "hvp_fd_relative_error",
}
SUMMARY_KEYS = {
    "case_count",
    "passed",
    "failed",
    "legacy_detected",
    "max_forward_relative_error",
    "max_gradient_relative_error",
    "max_hvp_eager_relative_error",
    "max_hvp_fd_relative_error",
    "max_scalar_second_relative_error",
    "all_passed",
    "negative_control_passed",
}
VERDICT_KEYS = {"pass", "review_status", "interpretation"}

MUTATIONS = (
    "loss_only",
    "eager_loss_only",
    "legacy_loss_only",
    "d2_h_only",
    "d2_half_only",
    "output_hashes_zero",
    "output_hash_swap",
    "legacy_hash_equal_fixed",
    "verdict_interpretation",
    "extra_top_level",
    "nonfinite_extra_field",
    "torch_version_forged",
    "config_steps_float",
    "coherent_scalar_forgery",
    "zero_gradient_raw",
    "duplicate_json_key",
)


class EvidenceError(ValueError):
    """Raised when evidence violates the strict audit contract."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_original():
    spec = importlib.util.spec_from_file_location("mrt_second_order_original", ORIGINAL_TOOL)
    if spec is None or spec.loader is None:
        raise EvidenceError("cannot load the original numerical harness")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _reject_constant(value: str) -> None:
    raise EvidenceError(f"non-finite JSON constant: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise EvidenceError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def strict_json_loads(text: str) -> Any:
    try:
        return json.loads(
            text,
            parse_constant=_reject_constant,
            object_pairs_hook=_unique_object,
        )
    except EvidenceError:
        raise
    except Exception as exc:
        raise EvidenceError(f"cannot parse JSON: {type(exc).__name__}") from exc


def load_strict_json(path: Path) -> dict[str, Any]:
    payload = strict_json_loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise EvidenceError("top-level JSON value must be an object")
    return payload


def _ensure_finite(value: Any, label: str) -> None:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise EvidenceError(f"{label} must be finite")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _ensure_finite(item, f"{label}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _ensure_finite(item, f"{label}.{key}")
        return
    raise EvidenceError(f"{label} has unsupported JSON type")


def _exact_keys(value: Any, expected: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise EvidenceError(f"{label} must be an object")
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise EvidenceError(f"{label} keys mismatch: missing={missing}, extra={extra}")
    return value


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceError(f"{label} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise EvidenceError(f"{label} must be finite")
    return result


def _integer(value: Any, label: str) -> int:
    if type(value) is not int:
        raise EvidenceError(f"{label} must be a JSON integer")
    return value


def _string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise EvidenceError(f"{label} must be a non-empty string")
    return value


def _sha(value: Any, label: str) -> str:
    text = _string(value, label)
    if len(text) != 64:
        raise EvidenceError(f"{label} must be a SHA-256 hex string")
    try:
        int(text, 16)
    except ValueError as exc:
        raise EvidenceError(f"{label} must be a SHA-256 hex string") from exc
    return text


def _close(
    got: Any,
    expected: float,
    label: str,
    *,
    abs_tol: float = RECOMPUTE_ABS_TOL,
    rel_tol: float = RECOMPUTE_REL_TOL,
) -> float:
    value = _number(got, label)
    if not math.isclose(value, expected, rel_tol=rel_tol, abs_tol=abs_tol):
        raise EvidenceError(f"{label} mismatch: got={value!r}, expected={expected!r}")
    return value


def _same_typed(got: Any, expected: Any, label: str) -> None:
    if type(got) is not type(expected):
        raise EvidenceError(f"{label} type mismatch: got={type(got).__name__}")
    if isinstance(expected, dict):
        _exact_keys(got, set(expected), label)
        for key in expected:
            _same_typed(got[key], expected[key], f"{label}.{key}")
    elif isinstance(expected, list):
        if len(got) != len(expected):
            raise EvidenceError(f"{label} length mismatch")
        for index, (left, right) in enumerate(zip(got, expected, strict=True)):
            _same_typed(left, right, f"{label}[{index}]")
    elif isinstance(expected, float):
        _close(got, expected, label, abs_tol=0.0, rel_tol=0.0)
    elif got != expected:
        raise EvidenceError(f"{label} mismatch: got={got!r}, expected={expected!r}")


def _raw_record(record: Any, label: str) -> float:
    _exact_keys(record, {"difference_l2", "scale_l2", "relative_error"}, label)
    difference = _number(record["difference_l2"], f"{label}.difference_l2")
    scale = _number(record["scale_l2"], f"{label}.scale_l2")
    relative = _number(record["relative_error"], f"{label}.relative_error")
    if difference < 0.0 or scale <= 0.0 or relative < 0.0:
        raise EvidenceError(f"{label} contains invalid raw values")
    expected = difference / scale
    if not math.isclose(relative, expected, rel_tol=RECOMPUTE_REL_TOL, abs_tol=1.0e-15):
        raise EvidenceError(f"{label} does not match its sufficient statistics")
    return expected


def _summary_from_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "case_count": len(rows),
        "passed": sum(bool(row["pass"]) for row in rows),
        "failed": sum(not bool(row["pass"]) for row in rows),
        "legacy_detected": sum(bool(row["legacy_detected"]) for row in rows),
        "max_forward_relative_error": max(
            row["metrics"]["forward_relative_error"] for row in rows
        ),
        "max_gradient_relative_error": max(
            row["metrics"]["gradient_relative_error"] for row in rows
        ),
        "max_hvp_eager_relative_error": max(
            row["metrics"]["hvp_eager_relative_error"] for row in rows
        ),
        "max_hvp_fd_relative_error": max(
            row["metrics"]["hvp_fd_relative_error"] for row in rows
        ),
        "max_scalar_second_relative_error": max(
            row["metrics"]["scalar_second_relative_error"] for row in rows
        ),
        "all_passed": all(bool(row["pass"]) for row in rows),
        "negative_control_passed": sum(bool(row["legacy_detected"]) for row in rows)
        >= 8,
    }


def _validate_row(row: Any, expected_row: dict[str, Any], index: int) -> None:
    label = f"rows[{index}]"
    _exact_keys(row, ROW_KEYS, label)
    for key in ("scope", "direction", "steps", "solid", "closures", "parameter_values"):
        _same_typed(row[key], expected_row[key], f"{label}.{key}")
    _integer(row["steps"], f"{label}.steps")
    if type(row["closures"]) is not bool:
        raise EvidenceError(f"{label}.closures must be a JSON boolean")

    for key in ("loss", "eager_loss", "legacy_loss", "v_dot_hv"):
        _number(row[key], f"{label}.{key}")

    scalar = _exact_keys(
        row["scalar_second"], {"d2_h", "d2_half", "d2_richardson"}, f"{label}.scalar_second"
    )
    d2_h = _number(scalar["d2_h"], f"{label}.scalar_second.d2_h")
    d2_half = _number(scalar["d2_half"], f"{label}.scalar_second.d2_half")
    d2_richardson = _number(
        scalar["d2_richardson"], f"{label}.scalar_second.d2_richardson"
    )
    expected_richardson = (4.0 * d2_half - d2_h) / 3.0
    _close(
        d2_richardson,
        expected_richardson,
        f"{label}.scalar_second Richardson relation",
        abs_tol=1.0e-15,
    )

    raw = _exact_keys(row["raw"], RAW_KEYS, f"{label}.raw")
    relative = {name: _raw_record(raw[name], f"{label}.raw.{name}") for name in RAW_KEYS}

    scalar_diff = abs(float(row["v_dot_hv"]) - d2_richardson)
    scalar_scale = max(abs(float(row["v_dot_hv"])), abs(d2_richardson), 1.0e-300)
    _close(
        raw["scalar_second"]["difference_l2"],
        scalar_diff,
        f"{label}.raw.scalar_second.difference_l2",
    )
    _close(raw["scalar_second"]["scale_l2"], scalar_scale, f"{label}.raw.scalar_second.scale_l2")
    _close(
        relative["scalar_second"],
        scalar_diff / scalar_scale,
        f"{label}.raw.scalar_second.relative_error",
    )

    metrics = _exact_keys(row["metrics"], METRIC_KEYS, f"{label}.metrics")
    for raw_name, metric_name in (
        ("forward", "forward_relative_error"),
        ("gradient", "gradient_relative_error"),
        ("hvp_eager", "hvp_eager_relative_error"),
        ("hvp_fd", "hvp_fd_relative_error"),
        ("scalar_second", "scalar_second_relative_error"),
    ):
        _close(metrics[metric_name], relative[raw_name], f"{label}.metrics.{metric_name}")

    legacy_metrics = _exact_keys(
        row["legacy_metrics"], LEGACY_METRIC_KEYS, f"{label}.legacy_metrics"
    )
    for raw_name, metric_name in (
        ("legacy_forward", "forward_relative_error"),
        ("legacy_gradient", "gradient_relative_error"),
        ("legacy_hvp_eager", "hvp_eager_relative_error"),
        ("legacy_hvp_fd", "hvp_fd_relative_error"),
    ):
        _close(
            legacy_metrics[metric_name],
            relative[raw_name],
            f"{label}.legacy_metrics.{metric_name}",
        )

    thresholds = expected_row["_thresholds"]
    expected_pass = all(metrics[name] <= thresholds[name] for name in METRIC_KEYS)
    expected_detected = any(legacy_metrics[name] > thresholds[name] for name in LEGACY_METRIC_KEYS)
    if row["finite"] is not True:
        raise EvidenceError(f"{label}.finite must be true")
    if row["pass"] is not expected_pass:
        raise EvidenceError(f"{label}.pass does not match metrics")
    if row["legacy_detected"] is not expected_detected:
        raise EvidenceError(f"{label}.legacy_detected does not match legacy metrics")

    fixed_hash = _sha(row["fixed_output_sha256"], f"{label}.fixed_output_sha256")
    eager_hash = _sha(row["eager_output_sha256"], f"{label}.eager_output_sha256")
    legacy_hash = _sha(row["legacy_output_sha256"], f"{label}.legacy_output_sha256")
    if (raw["forward"]["difference_l2"] == 0.0) != (fixed_hash == eager_hash):
        raise EvidenceError(f"{label} forward error and output hashes are inconsistent")
    if (raw["legacy_forward"]["difference_l2"] == 0.0) != (legacy_hash == eager_hash):
        raise EvidenceError(f"{label} legacy forward error and output hashes are inconsistent")
    if fixed_hash == eager_hash and row["loss"] != row["eager_loss"]:
        raise EvidenceError(f"{label} equal output hashes require equal eager losses")
    if legacy_hash == eager_hash and row["legacy_loss"] != row["eager_loss"]:
        raise EvidenceError(f"{label} equal legacy output hashes require equal losses")


def _compare_to_fresh(
    got: Any,
    expected: Any,
    label: str,
    stats: dict[str, Any],
) -> None:
    if isinstance(expected, dict):
        _exact_keys(got, set(expected), label)
        for key in expected:
            _compare_to_fresh(got[key], expected[key], f"{label}.{key}", stats)
    elif isinstance(expected, list):
        if not isinstance(got, list) or len(got) != len(expected):
            raise EvidenceError(f"{label} list length mismatch")
        for index, (left, right) in enumerate(zip(got, expected, strict=True)):
            _compare_to_fresh(left, right, f"{label}[{index}]", stats)
    elif isinstance(expected, bool):
        if got is not expected:
            raise EvidenceError(f"{label} boolean mismatch")
    elif isinstance(expected, int):
        if type(got) is not int or got != expected:
            raise EvidenceError(f"{label} integer mismatch")
    elif isinstance(expected, float):
        value = _close(got, expected, label)
        difference = abs(value - expected)
        if difference > stats["max_abs_diff"]:
            stats["max_abs_diff"] = difference
            stats["max_abs_diff_path"] = label
    elif isinstance(expected, str):
        if got != expected:
            raise EvidenceError(f"{label} string mismatch")
        if len(expected) == 64 and all(char in "0123456789abcdef" for char in expected):
            stats["sha256_compared"] += 1
    else:
        raise EvidenceError(f"{label} has unsupported fresh-run type")


def validate_payload(payload: dict[str, Any], fresh: dict[str, Any]) -> dict[str, Any]:
    """Validate internal semantics and bind the record to a fresh numerical run."""
    _ensure_finite(payload, "payload")
    _exact_keys(payload, TOP_KEYS, "payload")
    if payload["schema"] != fresh["schema"]:
        raise EvidenceError("unexpected schema")
    if payload["task_key"] != fresh["task_key"]:
        raise EvidenceError("unexpected task key")
    _same_typed(payload["config"], fresh["config"], "config")
    _same_typed(payload["thresholds"], fresh["thresholds"], "thresholds")
    _same_typed(payload["provenance"], fresh["provenance"], "provenance")

    rows = payload["rows"]
    fresh_rows = fresh["rows"]
    if not isinstance(rows, list) or len(rows) != len(fresh_rows):
        raise EvidenceError("row coverage mismatch")
    for index, (row, fresh_row) in enumerate(zip(rows, fresh_rows, strict=True)):
        expected_row = dict(fresh_row)
        expected_row["_thresholds"] = fresh["thresholds"]
        _validate_row(row, expected_row, index)

    summary = _summary_from_rows(rows)
    _same_typed(payload["summary"], summary, "summary")
    expected_verdict = {
        "pass": bool(summary["all_passed"] and summary["negative_control_passed"]),
        "review_status": "pending_independent_review",
        "interpretation": fresh["verdict"]["interpretation"],
    }
    _same_typed(payload["verdict"], expected_verdict, "verdict")

    stats: dict[str, Any] = {
        "max_abs_diff": 0.0,
        "max_abs_diff_path": None,
        "sha256_compared": 0,
    }
    _compare_to_fresh(payload, fresh, "payload", stats)
    return summary


def recompute_evidence(archived: dict[str, Any], fresh: dict[str, Any]) -> dict[str, Any]:
    summary = validate_payload(archived, fresh)
    stats: dict[str, Any] = {
        "max_abs_diff": 0.0,
        "max_abs_diff_path": None,
        "sha256_compared": 0,
    }
    _compare_to_fresh(archived, fresh, "payload", stats)
    richardson_residual = 0.0
    loss_hash_residual = 0.0
    scalar_residual = 0.0
    raw_ratio_residual = 0.0
    output_hashes = 0
    for row in archived["rows"]:
        scalar = row["scalar_second"]
        richardson_residual = max(
            richardson_residual,
            abs(scalar["d2_richardson"] - (4.0 * scalar["d2_half"] - scalar["d2_h"]) / 3.0),
        )
        if row["fixed_output_sha256"] == row["eager_output_sha256"]:
            loss_hash_residual = max(
                loss_hash_residual,
                abs(row["loss"] - row["eager_loss"]),
            )
        scalar_residual = max(
            scalar_residual,
            abs(
                row["raw"]["scalar_second"]["difference_l2"]
                - abs(row["v_dot_hv"] - scalar["d2_richardson"])
            ),
        )
        for record in row["raw"].values():
            raw_ratio_residual = max(
                raw_ratio_residual,
                abs(record["relative_error"] - record["difference_l2"] / record["scale_l2"]),
            )
        output_hashes += 3
    return {
        "case_count": summary["case_count"],
        "passed": summary["passed"],
        "failed": summary["failed"],
        "legacy_detected": summary["legacy_detected"],
        "max_abs_diff_vs_fresh": stats["max_abs_diff"],
        "max_abs_diff_path": stats["max_abs_diff_path"],
        "sha256_compared": stats["sha256_compared"],
        "output_hashes_compared": output_hashes,
        "output_hash_mismatches": 0,
        "richardson_max_abs_residual": richardson_residual,
        "loss_hash_max_abs_residual": loss_hash_residual,
        "scalar_raw_max_abs_residual": scalar_residual,
        "raw_ratio_max_abs_residual": raw_ratio_residual,
        "summary_matches": archived["summary"] == summary,
    }


def apply_mutation(base: dict[str, Any], name: str) -> dict[str, Any]:
    payload = copy.deepcopy(base)
    if name == "duplicate_json_key":
        return payload
    row = payload["rows"][0]
    if name == "loss_only":
        row["loss"] += 1.0
    elif name == "eager_loss_only":
        row["eager_loss"] += 1.0
    elif name == "legacy_loss_only":
        row["legacy_loss"] += 1.0
    elif name == "d2_h_only":
        row["scalar_second"]["d2_h"] += 1.0
    elif name == "d2_half_only":
        row["scalar_second"]["d2_half"] += 1.0
    elif name == "output_hashes_zero":
        for key in ("fixed_output_sha256", "eager_output_sha256", "legacy_output_sha256"):
            row[key] = "0" * 64
    elif name == "output_hash_swap":
        row["fixed_output_sha256"], row["legacy_output_sha256"] = (
            row["legacy_output_sha256"],
            row["fixed_output_sha256"],
        )
    elif name == "legacy_hash_equal_fixed":
        row["legacy_output_sha256"] = row["fixed_output_sha256"]
    elif name == "verdict_interpretation":
        payload["verdict"]["interpretation"] = "engineering acceptance passed"
    elif name == "extra_top_level":
        payload["engineering_acceptance"] = True
    elif name == "nonfinite_extra_field":
        row["hidden_error"] = float("nan")
    elif name == "torch_version_forged":
        payload["provenance"]["torch_version"] = "forged-version"
    elif name == "config_steps_float":
        payload["config"]["steps"] = float(payload["config"]["steps"])
    elif name == "coherent_scalar_forgery":
        factor = 2.0
        row["v_dot_hv"] *= factor
        for key in ("d2_h", "d2_half", "d2_richardson"):
            row["scalar_second"][key] *= factor
        raw = row["raw"]["scalar_second"]
        raw["difference_l2"] *= factor
        raw["scale_l2"] *= factor
        row["metrics"]["scalar_second_relative_error"] = raw["relative_error"]
        payload["summary"] = _summary_from_rows(payload["rows"])
    elif name == "zero_gradient_raw":
        row["raw"]["gradient"] = {
            "difference_l2": 0.0,
            "scale_l2": 1.0,
            "relative_error": 0.0,
        }
        row["metrics"]["gradient_relative_error"] = 0.0
        payload["summary"] = _summary_from_rows(payload["rows"])
    else:
        raise ValueError(f"unknown mutation {name!r}")
    return payload


def _duplicate_key_text(base: dict[str, Any]) -> str:
    text = json.dumps(base, indent=2, sort_keys=True, allow_nan=False)
    marker = '"summary": '
    position = text.index(marker)
    return text[:position] + '"summary": {"case_count": 0}, ' + text[position:]


def _old_gate_accepts(original: Any, base: dict[str, Any], name: str) -> bool:
    if name == "duplicate_json_key":
        with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8") as handle:
            handle.write(_duplicate_key_text(base))
            handle.flush()
            with redirect_stdout(io.StringIO()):
                return original.main(["--check", handle.name]) == 0
    try:
        original.verify_payload(apply_mutation(base, name))
    except (ValueError, KeyError, TypeError):
        return False
    return True


def _strict_gate_rejects(base: dict[str, Any], fresh: dict[str, Any], name: str) -> str:
    try:
        if name == "duplicate_json_key":
            strict_json_loads(_duplicate_key_text(base))
        else:
            validate_payload(apply_mutation(base, name), fresh)
    except (EvidenceError, ValueError, KeyError, TypeError) as exc:
        return f"{type(exc).__name__}: {exc}"
    return ""


def legal_controls(base: dict[str, Any], fresh: dict[str, Any]) -> dict[str, dict[str, Any]]:
    compact = json.loads(json.dumps(base, separators=(",", ":"), allow_nan=False))
    top_reordered = dict(reversed(list(copy.deepcopy(base).items())))
    row_reordered = copy.deepcopy(base)
    for row in row_reordered["rows"]:
        row_items = list(row.items())
        row.clear()
        row.update(reversed(row_items))
    provenance_reordered = copy.deepcopy(base)
    provenance = provenance_reordered["provenance"]
    provenance_items = list(provenance.items())
    provenance.clear()
    provenance.update(reversed(provenance_items))
    return {
        "archived": copy.deepcopy(base),
        "fresh": copy.deepcopy(fresh),
        "compact_roundtrip": compact,
        "top_level_key_order": top_reordered,
        "row_key_order": row_reordered,
        "provenance_key_order": provenance_reordered,
    }


def run_audit(path: Path = ARCHIVED_EVIDENCE) -> dict[str, Any]:
    original = _load_original()
    fresh = json.loads(json.dumps(original.run_all(), allow_nan=False))
    archived = load_strict_json(path)
    recompute = recompute_evidence(archived, fresh)

    mutation_rows = []
    for name in MUTATIONS:
        old_accepted = _old_gate_accepts(original, archived, name)
        strict_error = _strict_gate_rejects(archived, fresh, name)
        mutation_rows.append(
            {
                "mutation": name,
                "old_gate_accepted": old_accepted,
                "strict_gate_rejected": bool(strict_error),
                "strict_error": strict_error,
            }
        )

    controls = legal_controls(archived, fresh)
    control_rows = []
    for name, payload in controls.items():
        try:
            validate_payload(payload, fresh)
            accepted = True
            error = ""
        except (EvidenceError, ValueError, KeyError, TypeError) as exc:
            accepted = False
            error = f"{type(exc).__name__}: {exc}"
        control_rows.append({"control": name, "accepted": accepted, "error": error})

    old_false_accepts = sum(row["old_gate_accepted"] for row in mutation_rows)
    strict_rejections = sum(row["strict_gate_rejected"] for row in mutation_rows)
    controls_accepted = sum(row["accepted"] for row in control_rows)
    passed = (
        recompute["max_abs_diff_vs_fresh"] <= RECOMPUTE_ABS_TOL
        and recompute["output_hash_mismatches"] == 0
        and old_false_accepts >= 12
        and strict_rejections == len(MUTATIONS)
        and controls_accepted == len(control_rows)
    )
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "auditor_sha256": _sha256(Path(__file__)),
        "source_harness_sha256": fresh["provenance"]["harness_sha256"],
        "recompute": recompute,
        "mutations": mutation_rows,
        "mutation_summary": {
            "declared": len(MUTATIONS),
            "old_gate_false_accepts": old_false_accepts,
            "strict_gate_rejections": strict_rejections,
            "strict_gate_false_accepts": len(MUTATIONS) - strict_rejections,
        },
        "legal_controls": control_rows,
        "legal_control_summary": {
            "declared": len(control_rows),
            "accepted": controls_accepted,
        },
        "findings": [
            {
                "severity": "high",
                "id": "F1",
                "title": "Scalar second-derivative chain is not bound to the run",
                "evidence": "d2_h_only, d2_half_only, coherent_scalar_forgery",
                "impact": "A coherently rescaled v.Hv/Richardson record keeps pass=true.",
            },
            {
                "severity": "high",
                "id": "F2",
                "title": "Output hashes are format-only and can contradict forward errors",
                "evidence": "output_hashes_zero, output_hash_swap, legacy_hash_equal_fixed",
                "impact": "Archived tensor identity cannot be trusted from the old gate alone.",
            },
            {
                "severity": "high",
                "id": "F3",
                "title": "Loss fields are not bound to output hashes or a fresh run",
                "evidence": "loss_only, eager_loss_only, legacy_loss_only",
                "impact": "The reported objective values can be changed without detection.",
            },
            {
                "severity": "medium",
                "id": "F4",
                "title": "Gradient sufficient statistics can be replaced by zero",
                "evidence": "zero_gradient_raw",
                "impact": "The old gate accepts a perfect gradient record without tensor evidence.",
            },
            {
                "severity": "medium",
                "id": "F5",
                "title": "Interpretation and extra fields are outside the old schema",
                "evidence": "verdict_interpretation, extra_top_level, nonfinite_extra_field",
                "impact": "Unsupported acceptance claims or hidden non-finite values can be added.",
            },
            {
                "severity": "medium",
                "id": "F6",
                "title": "The old CLI accepts ambiguous JSON",
                "evidence": "duplicate_json_key",
                "impact": "Duplicate keys make the effective evidence parser-dependent.",
            },
            {
                "severity": "low",
                "id": "F7",
                "title": "Environment and numeric types are weakly bound",
                "evidence": "torch_version_forged, config_steps_float",
                "impact": "The record can claim an unrun environment or change integer semantics.",
            },
        ],
        "disposition": "request_changes",
        "review_status": "pending_independent_review",
        "limitations": [
            "The auditor reruns the original numerical harness; it does not reimplement the LBM kernels.",
            "Fresh-run binding is specific to the recorded source hashes and runtime environment.",
            "No physical SUBOFF run or experimental reference is evaluated; engineering acceptance remains pending.",
        ],
        "summary": {
            "all_passed": passed,
            "old_gate_false_accepts": old_false_accepts,
            "strict_gate_rejections": strict_rejections,
            "legal_controls_accepted": controls_accepted,
            "max_abs_diff_vs_fresh": recompute["max_abs_diff_vs_fresh"],
            "output_hash_mismatches": recompute["output_hash_mismatches"],
        },
    }


def render_markdown(audit: dict[str, Any]) -> str:
    recompute = audit["recompute"]
    mutations = audit["mutation_summary"]
    controls = audit["legal_control_summary"]
    lines = [
        "# Independent audit of the full-rate MRT second-order AD evidence gate",
        "",
        "## 1. Case introduction",
        "",
        "The audited gate covers 12 FP64 D3Q19 MRT cases: three scopes (periodic, soft geometry, boundaries) times four directions (`s_q`, `s_pi`, `tau`, `tau+s_q`). Its purpose is to support second-order geometry/wall-parameter optimization for SUBOFF resistance calculations; it is not a physical resistance validation.",
        "",
        "## 2. Method",
        "",
        "The auditor strictly parses the archived JSON, recomputes Richardson and raw sufficient-statistic relationships, reruns the original 12-case numerical harness, compares every numeric leaf and SHA-256 field, and applies 16 predeclared single-concept mutations to the old and strict gates. Six serialization/key-order controls check that strictness does not reject equivalent legal records.",
        "",
        "## 3. Results",
        "",
        "| quantity | observed | limit |",
        "|---|---:|---:|",
        f"| max absolute difference vs fresh run | {recompute['max_abs_diff_vs_fresh']:.3e} | <=1e-12 |",
        f"| output hashes compared | {recompute['output_hashes_compared']} | 36 |",
        f"| output hash mismatches | {recompute['output_hash_mismatches']} | 0 |",
        f"| Richardson max absolute residual | {recompute['richardson_max_abs_residual']:.3e} | <=1e-12 |",
        f"| old-gate false accepts | {mutations['old_gate_false_accepts']}/{mutations['declared']} | >=12/16 |",
        f"| strict-gate rejections | {mutations['strict_gate_rejections']}/{mutations['declared']} | 16/16 |",
        f"| legal controls accepted | {controls['accepted']}/{controls['declared']} | 6/6 |",
        "",
        "## 4. Findings",
        "",
    ]
    for finding in audit["findings"]:
        lines.append(
            f"- **{finding['severity']} {finding['id']} — {finding['title']}**: "
            f"{finding['impact']} Reproduction: `{finding['evidence']}`."
        )
    lines.extend(
        [
            "",
            "## 5. Notes and limitations",
            "",
            "- The fresh-run comparison binds the archive to the current source hashes and runtime; it is intentionally not portable across changed kernels.",
            "- The auditor uses the original harness for tensor regeneration, then independently checks all scalar/raw relationships and hashes.",
            "- No velocity/pressure cloud is produced because this is a derivative-evidence audit, not a flow-field simulation.",
            "- No SUBOFF `C_T` experimental comparison is performed, so the question `is it <3%?` is not applicable.",
            "- Disposition: request changes to the old evidence gate; independent engineering review remains pending.",
            "",
            "## 6. Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src python3 tools/theme-adapp-1230-1632-82_mrt_second_order_audit.py --audit docs/theme-adapp-1230-1552-41/results.json --output docs/theme-adapp-1230-1632-82/theme-adapp-1230-1632-82_audit.json --mutation-json docs/theme-adapp-1230-1632-82/theme-adapp-1230-1632-82_mutations.json --markdown docs/theme-adapp-1230-1632-82/theme-adapp-1230-1632-82_REPORT.md",
            "PYTHONPATH=src python3 -m pytest -q tests/test_theme-adapp-1230-1632-82_mrt_second_order_audit.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=ARCHIVED_EVIDENCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mutation-json", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)
    audit = run_audit(args.audit)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    if args.mutation_json is not None:
        args.mutation_json.parent.mkdir(parents=True, exist_ok=True)
        args.mutation_json.write_text(
            json.dumps(
                {
                    "schema": f"{SCHEMA}.mutations",
                    "task_key": TASK_KEY,
                    "mutations": audit["mutations"],
                    "summary": audit["mutation_summary"],
                },
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(audit), encoding="utf-8")
    print(json.dumps(audit["summary"], sort_keys=True))
    return 0 if audit["summary"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
