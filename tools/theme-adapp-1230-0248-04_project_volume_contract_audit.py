#!/usr/bin/env python3
"""Audit the input and floating-point contract of ``project_volume``.

The historical implementation is retained as a defect reproducer.  The repaired
implementation is checked against the previously committed 208-case projection
evidence, eight control cases, and ten finite extreme-scale cases.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Callable

from tensorlbm.suboff_shape_opt import project_volume

TASK_KEY = "theme-adapp-1230-0248-04"
ROOT = Path(__file__).resolve().parents[1]
REFERENCE_TOOL = ROOT / "tools" / "theme-adapp-1230-0156-82_volume_projection_audit.py"
REFERENCE_EVIDENCE = ROOT / "docs" / "theme-adapp-1230-0156-82" / "results.json"
IMPLEMENTATION = ROOT / "src" / "tensorlbm" / "suboff_shape_opt.py"
COORD_ATOL = 1.0e-12
BAND_ATOL = 1.0e-12


def vulnerable_project_volume(
    x: dict[str, float],
    gv: dict[str, float],
    tol: float,
    lo: dict[str, float],
    hi: dict[str, float],
) -> dict[str, float]:
    """Historical implementation, retained only as the defect reproducer."""
    names = list(x)
    out = {n: min(max(float(x[n]), lo[n]), hi[n]) for n in names}
    g2 = sum(gv[n] * gv[n] for n in names)
    if g2 <= 0.0 or tol <= 0.0:
        return out
    v_lin = 1.0 + sum(gv[n] * (out[n] - 1.0) for n in names)
    excess = 0.0
    if v_lin > 1.0 + tol:
        excess = v_lin - (1.0 + tol)
    elif v_lin < 1.0 - tol:
        excess = v_lin - (1.0 - tol)
    if excess != 0.0:
        out = {n: min(max(out[n] - excess * gv[n] / g2, lo[n]), hi[n]) for n in names}
    return out


def _base() -> dict[str, Any]:
    return {
        "x": {"a": 1.0, "b": 1.0},
        "gv": {"a": 1.0, "b": 1.0},
        "tol": 0.1,
        "lo": {"a": 0.9, "b": 0.9},
        "hi": {"a": 1.1, "b": 1.1},
    }


def invalid_cases() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(name: str, **changes: Any) -> None:
        kwargs = _base()
        kwargs.update(changes)
        rows.append({"name": name, "kwargs": kwargs})

    add("nan_candidate", x={"a": math.nan, "b": 1.0})
    add("infinite_candidate", x={"a": math.inf, "b": 1.0})
    add("nan_gradient", gv={"a": math.nan, "b": 1.0})
    add("infinite_gradient", gv={"a": math.inf, "b": 1.0})
    add("nan_lower_bound", lo={"a": math.nan, "b": 0.9})
    add("infinite_upper_bound", hi={"a": 1.1, "b": math.inf})
    add("nan_tolerance", tol=math.nan)
    add("infinite_tolerance", tol=math.inf)
    add("negative_tolerance", tol=-0.1)
    add("boolean_candidate", x={"a": True, "b": 1.0})
    add("boolean_gradient", gv={"a": True, "b": 1.0})
    add("boolean_lower_bound", lo={"a": True, "b": 0.9})
    add("boolean_tolerance", tol=True)
    add("string_candidate", x={"a": "1.0", "b": 1.0})
    add("string_gradient", gv={"a": "1.0", "b": 1.0})
    add("missing_gradient_key", gv={"a": 1.0})
    add("extra_gradient_key", gv={"a": 1.0, "b": 1.0, "c": 1.0})
    add("missing_lower_bound_key", lo={"a": 0.9})
    add("extra_upper_bound_key", hi={"a": 1.1, "b": 1.1, "c": 1.1})
    add("reversed_bounds", lo={"a": 1.2, "b": 0.9})
    add("empty_parameter_map", x={}, gv={}, lo={}, hi={})
    add(
        "displacement_overflow",
        x={"a": 1.0e308},
        gv={"a": 1.0e308},
        lo={"a": -1.0e308},
        hi={"a": 1.0e308},
    )
    add(
        "breakpoint_overflow",
        x={"a": -1.0e308},
        gv={"a": 1.0e-308},
        tol=1.0e-310,
        lo={"a": 0.0},
        hi={"a": 1.0e308},
    )
    return rows


def extreme_cases() -> list[dict[str, Any]]:
    return [
        {
            "name": "tiny_positive_gradient",
            "x": {"a": 2.0, "b": 1.0},
            "gv": {"a": 1.0e-300, "b": 0.0},
            "tol": 1.0e-310,
            "lo": {"a": 0.0, "b": 0.0},
            "hi": {"a": 2.0, "b": 2.0},
            "feasible": True,
        },
        {
            "name": "tiny_negative_gradient",
            "x": {"a": 0.0, "b": 1.0},
            "gv": {"a": -1.0e-300, "b": 0.0},
            "tol": 1.0e-310,
            "lo": {"a": 0.0, "b": 0.0},
            "hi": {"a": 2.0, "b": 2.0},
            "feasible": True,
        },
        {
            "name": "huge_positive_gradient",
            "x": {"a": 2.0, "b": 1.0},
            "gv": {"a": 1.0e300, "b": 0.0},
            "tol": 0.1,
            "lo": {"a": 0.0, "b": 0.0},
            "hi": {"a": 2.0, "b": 2.0},
            "feasible": True,
        },
        {
            "name": "huge_negative_gradient",
            "x": {"a": 0.0, "b": 1.0},
            "gv": {"a": -1.0e300, "b": 0.0},
            "tol": 0.1,
            "lo": {"a": 0.0, "b": 0.0},
            "hi": {"a": 2.0, "b": 2.0},
            "feasible": True,
        },
        {
            "name": "huge_cancellation_inside_band",
            "x": {"a": 2.0, "b": 2.0},
            "gv": {"a": 1.0e300, "b": -1.0e300},
            "tol": 0.1,
            "lo": {"a": 0.0, "b": 0.0},
            "hi": {"a": 2.0, "b": 2.0},
            "feasible": True,
        },
        {
            "name": "small_tolerance_moderate_gradient",
            "x": {"a": 2.0, "b": 1.0},
            "gv":{"a": 1.0, "b": 0.0},
            "tol": 1.0e-12,
            "lo": {"a": 0.0, "b": 0.0},
            "hi": {"a": 2.0, "b": 2.0},
            "feasible": True,
        },
        {
            "name": "large_coordinate_moderate_displacement",
            "x": {"a": 1.0e150, "b": 1.0},
            "gv": {"a": 1.0e-150, "b": 0.0},
            "tol": 0.1,
            "lo": {"a": 0.0, "b": 0.0},
            "hi": {"a": 2.0e150, "b": 2.0},
            "feasible": True,
        },
        {
            "name": "infeasible_tiny_gradient_box_fallback",
            "x": {"a": 2.0, "b": 1.0},
            "gv": {"a": 1.0e-300, "b": 0.0},
            "tol": 1.0e-310,
            "lo": {"a": 1.5, "b": 0.0},
            "hi": {"a": 2.0, "b": 2.0},
            "feasible": False,
        },
        {
            "name": "mixed_dynamic_range_1e200",
            "x": {"a": 2.0, "b": 2.0},
            "gv": {"a": 1.0e200, "b": -1.0e-200},
            "tol": 0.1,
            "lo": {"a": 0.0, "b": 0.0},
            "hi": {"a": 3.0, "b": 3.0},
            "feasible": True,
        },
        {
            "name": "mixed_dynamic_range_1e300",
            "x": {"a": 2.0, "b": 2.0},
            "gv": {"a": 1.0e300, "b": -1.0e-300},
            "tol": 0.1,
            "lo": {"a": 0.0, "b": 0.0},
            "hi": {"a": 3.0, "b": 3.0},
            "feasible": True,
        },
    ]


def _load_reference_tool():
    spec = importlib.util.spec_from_file_location("volume_projection_reference", REFERENCE_TOOL)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load reference tool")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _displacement(point: dict[str, float], gv: dict[str, float]) -> float:
    return math.fsum(gv[name] * (point[name] - 1.0) for name in point)


def _box_ok(point: dict[str, float], lo: dict[str, float], hi: dict[str, float]) -> bool:
    return all(lo[name] - COORD_ATOL <= point[name] <= hi[name] + COORD_ATOL for name in point)


def _call(func: Callable[..., dict[str, float]], kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        output = func(**copy.deepcopy(kwargs))
    except Exception as error:  # audit records the exact public exception class
        return {"status": "error", "error_type": type(error).__name__, "message": str(error)}
    finite = all(isinstance(value, (int, float)) and math.isfinite(value) for value in output.values())
    try:
        displacement = _displacement(output, kwargs["gv"])
        displacement_finite = math.isfinite(displacement)
    except Exception:
        displacement = None
        displacement_finite = False
    def json_number(value: Any) -> Any:
        if isinstance(value, (int, float)) and math.isfinite(value):
            return value
        return str(value)

    return {
        "status": "returned",
        "output": {name: json_number(value) for name, value in output.items()},
        "finite": finite,
        "displacement": json_number(displacement),
        "displacement_finite": displacement_finite,
    }


def _measure_invalid(case: dict[str, Any]) -> dict[str, Any]:
    baseline = _call(vulnerable_project_volume, case["kwargs"])
    repaired = _call(project_volume, case["kwargs"])
    baseline_bad_accept = baseline["status"] == "returned"
    repaired_contract_ok = (
        repaired["status"] == "error" and repaired.get("error_type") in {"TypeError", "ValueError"}
    )
    return {
        "name": case["name"],
        "baseline": baseline,
        "repaired": repaired,
        "baseline_bad_accept": baseline_bad_accept,
        "repaired_contract_ok": repaired_contract_ok,
    }


def _measure_regression(reference: Any) -> list[dict[str, Any]]:
    stored = json.loads(REFERENCE_EVIDENCE.read_text(encoding="utf-8"))
    cases = reference.deterministic_cases() + reference._random_feasible_cases()
    if len(cases) != len(stored["feasible_cases"]):
        raise RuntimeError("reference case inventory changed")
    rows = []
    for case, old in zip(cases, stored["feasible_cases"]):
        projected = project_volume(case["x"], case["gv"], case["tol"], case["lo"], case["hi"])
        coord_diff = max(abs(projected[name] - old["projected"][name]) for name in projected)
        displacement = _displacement(projected, case["gv"])
        residual = max(0.0, abs(displacement) - case["tol"])
        box_ok = _box_ok(projected, case["lo"], case["hi"])
        band_ok = residual <= BAND_ATOL
        rows.append(
            {
                "name": case["name"],
                "projected": projected,
                "stored_projected": old["projected"],
                "coord_diff": coord_diff,
                "displacement": displacement,
                "residual": residual,
                "box_ok": box_ok,
                "band_ok": band_ok,
                "pass": coord_diff <= COORD_ATOL and box_ok and band_ok,
            }
        )
    return rows


def _measure_controls(reference: Any) -> list[dict[str, Any]]:
    rows = []
    for case in reference.control_cases():
        projected = project_volume(case["x"], case["gv"], case["tol"], case["lo"], case["hi"])
        expected = reference._expected_control(case)
        diff = max(abs(projected[name] - expected[name]) for name in projected)
        rows.append(
            {
                "name": case["name"],
                "projected": projected,
                "expected": expected,
                "max_coord_diff": diff,
                "pass": diff <= COORD_ATOL,
            }
        )
    return rows


def _measure_extreme(case: dict[str, Any]) -> dict[str, Any]:
    projected = project_volume(case["x"], case["gv"], case["tol"], case["lo"], case["hi"])
    finite = all(math.isfinite(value) for value in projected.values())
    box_ok = _box_ok(projected, case["lo"], case["hi"])
    displacement = _displacement(projected, case["gv"])
    residual = max(0.0, abs(displacement) - case["tol"])
    if case["feasible"]:
        semantic_ok = residual <= BAND_ATOL
    else:
        expected = {
            name: min(max(float(case["x"][name]), case["lo"][name]), case["hi"][name])
            for name in case["x"]
        }
        semantic_ok = max(abs(projected[name] - expected[name]) for name in projected) <= COORD_ATOL
    return {
        "name": case["name"],
        "feasible": case["feasible"],
        "projected": projected,
        "finite": finite,
        "box_ok": box_ok,
        "displacement": displacement,
        "residual": residual,
        "semantic_ok": semantic_ok,
        "pass": finite and box_ok and semantic_ok,
    }


def build_payload() -> dict[str, Any]:
    reference = _load_reference_tool()
    invalid = [_measure_invalid(case) for case in invalid_cases()]
    regression = _measure_regression(reference)
    controls = _measure_controls(reference)
    extremes = [_measure_extreme(case) for case in extreme_cases()]
    baseline_bad_accepts = sum(row["baseline_bad_accept"] for row in invalid)
    repaired_rejects = sum(row["repaired_contract_ok"] for row in invalid)
    regression_pass = sum(row["pass"] for row in regression)
    controls_pass = sum(row["pass"] for row in controls)
    extremes_pass = sum(row["pass"] for row in extremes)
    summary = {
        "invalid_total": len(invalid),
        "baseline_bad_accepts": baseline_bad_accepts,
        "repaired_contract_rejects": repaired_rejects,
        "regression_total": len(regression),
        "regression_pass": regression_pass,
        "regression_max_coord_diff": max(row["coord_diff"] for row in regression),
        "regression_max_residual": max(row["residual"] for row in regression),
        "controls_total": len(controls),
        "controls_pass": controls_pass,
        "extremes_total": len(extremes),
        "extremes_pass": extremes_pass,
    }
    summary["passed"] = (
        baseline_bad_accepts >= 12
        and repaired_rejects == len(invalid)
        and regression_pass == len(regression)
        and controls_pass == len(controls)
        and extremes_pass == len(extremes)
    )
    return {
        "schema": "tensorlbm.project-volume-contract/1",
        "task_key": TASK_KEY,
        "implementation_sha256": hashlib.sha256(IMPLEMENTATION.read_bytes()).hexdigest(),
        "reference_evidence_sha256": hashlib.sha256(REFERENCE_EVIDENCE.read_bytes()).hexdigest(),
        "config": {"coord_atol": COORD_ATOL, "band_atol": BAND_ATOL},
        "summary": summary,
        "invalid_cases": invalid,
        "regression_cases": regression,
        "controls": controls,
        "extreme_cases": extremes,
    }


def verify_payload(payload: dict[str, Any]) -> list[str]:
    expected = build_payload()
    errors = []
    for key in expected:
        if payload.get(key) != expected[key]:
            errors.append(key)
    return errors


def serialize(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    return f"""# {TASK_KEY} project_volume contract audit

- Historical bad accepts: {summary['baseline_bad_accepts']}/{summary['invalid_total']}
- Repaired contract rejections: {summary['repaired_contract_rejects']}/{summary['invalid_total']}
- Existing feasible regressions: {summary['regression_pass']}/{summary['regression_total']}
- Maximum coordinate difference: {summary['regression_max_coord_diff']:.3e}
- Maximum displacement residual: {summary['regression_max_residual']:.3e}
- Control semantics: {summary['controls_pass']}/{summary['controls_total']}
- Finite extreme-scale cases: {summary['extremes_pass']}/{summary['extremes_total']}
- Overall: {'PASS' if summary['passed'] else 'FAIL'}

This is an algorithm-contract result, not a physical drag validation or an engineering acceptance verdict.
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    if args.check:
        if args.output is None:
            parser.error("--check requires --output")
        payload = json.loads(args.output.read_text(encoding="utf-8"))
        errors = verify_payload(payload)
        print(json.dumps({"passed": not errors, "errors": errors}, sort_keys=True))
        return 0 if not errors else 1
    payload = build_payload()
    text = serialize(payload)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    if args.markdown:
        args.markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(payload["summary"], sort_keys=True))
    return 0 if payload["summary"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
