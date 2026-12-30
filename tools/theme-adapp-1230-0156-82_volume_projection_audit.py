#!/usr/bin/env python3
"""Audit the box-constrained linearised volume-band projection.

The baseline mode reproduces the historical one-shot correction.  The fixed mode
exercises :func:`tensorlbm.suboff_shape_opt.project_volume` and compares it with
an independent constrained optimisation reference.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path
from typing import Any

from tensorlbm.suboff_shape_opt import project_volume

TASK_KEY = "theme-adapp-1230-0156-82"
SEED = 20261230
RANDOM_CASES = 200
BAND_RTOL = 1.0e-12
REFERENCE_ATOL = 1.0e-9


def legacy_project_volume(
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


def _volume(x: dict[str, float], gv: dict[str, float]) -> float:
    return 1.0 + sum(gv[name] * (x[name] - 1.0) for name in x)


def _box_projection(
    x: dict[str, float], lo: dict[str, float], hi: dict[str, float]
) -> dict[str, float]:
    return {name: min(max(float(x[name]), lo[name]), hi[name]) for name in x}


def _residual(x: dict[str, float], gv: dict[str, float], tol: float) -> float:
    return max(0.0, abs(_volume(x, gv) - 1.0) - tol)


def _case(
    name: str,
    x: dict[str, float],
    gv: dict[str, float],
    tol: float,
    lo: dict[str, float],
    hi: dict[str, float],
) -> dict[str, Any]:
    return {"name": name, "x": x, "gv": gv, "tol": tol, "lo": lo, "hi": hi}


def deterministic_cases() -> list[dict[str, Any]]:
    """Feasible cases where the historical correction is cut off by the box."""
    rows: list[dict[str, Any]] = []
    for index, (a, d) in enumerate(
        [(2.0, 0.20), (3.0, 0.20), (5.0, 0.20), (2.0, 0.10), (3.0, 0.10), (5.0, 0.10)],
        start=1,
    ):
        lo = {"a": 1.0 - d, "b": 1.0 - d}
        hi = {"a": 1.0 + d, "b": 1.0 + d}
        rows.append(
            _case(
                f"lower_active_{index}",
                {"a": hi["a"], "b": hi["b"]},
                {"a": 1.0, "b": -a},
                0.01,
                lo,
                hi,
            )
        )
    for index, (a, d) in enumerate([(2.0, 0.20), (3.0, 0.20)], start=1):
        lo = {"a": 1.0 - d, "b": 1.0 - d}
        hi = {"a": 1.0 + d, "b": 1.0 + d}
        rows.append(
            _case(
                f"upper_active_{index}",
                {"a": lo["a"], "b": lo["b"]},
                {"a": 1.0, "b": -a},
                0.01,
                lo,
                hi,
            )
        )
    return rows


def control_cases() -> list[dict[str, Any]]:
    """Legal and infeasible controls with explicit expected semantics."""
    box_lo = {"a": 0.8, "b": 0.8}
    box_hi = {"a": 1.2, "b": 1.2}
    return [
        _case("zero_gradient", {"a": 0.1, "b": 1.4}, {"a": 0.0, "b": 0.0}, 0.01, box_lo, box_hi),
        _case("inside_band", {"a": 1.001, "b": 1.0}, {"a": 2.0, "b": -1.0}, 0.01, box_lo, box_hi),
        _case(
            "infeasible_upper",
            {"a": 1.15, "b": 1.15},
            {"a": 1.0, "b": 1.0},
            0.01,
            {"a": 1.10, "b": 1.10},
            {"a": 1.20, "b": 1.20},
        ),
        _case(
            "infeasible_lower",
            {"a": 0.85, "b": 0.85},
            {"a": 1.0, "b": 1.0},
            0.01,
            {"a": 0.80, "b": 0.80},
            {"a": 0.90, "b": 0.90},
        ),
        _case("zero_tolerance", {"a": 0.1, "b": 1.4}, {"a": 1.0, "b": -2.0}, 0.0, box_lo, box_hi),
        _case("upper_simple", {"a": 1.2, "b": 1.2}, {"a": 1.0, "b": 1.0}, 0.01, box_lo, box_hi),
        _case("lower_simple", {"a": 0.8, "b": 0.8}, {"a": 1.0, "b": 1.0}, 0.01, box_lo, box_hi),
        _case(
            "fixed_width_dimension",
            {"a": 1.2, "b": 1.2},
            {"a": 0.0, "b": -2.0},
            0.01,
            {"a": 1.0, "b": 0.8},
            {"a": 1.0, "b": 1.2},
        ),
    ]


def _random_feasible_cases(count: int = RANDOM_CASES) -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    rows: list[dict[str, Any]] = []
    attempts = 0
    while len(rows) < count:
        attempts += 1
        if attempts > 100 * count:
            raise RuntimeError("could not generate the requested feasible cases")
        n = rng.choice([2, 3, 4, 7])
        names = [f"x{i}" for i in range(n)]
        lo = {name: rng.uniform(0.5, 0.95) for name in names}
        hi = {name: rng.uniform(1.05, 1.5) for name in names}
        x = {name: rng.uniform(lo[name] - 0.5, hi[name] + 0.5) for name in names}
        gv = {name: rng.uniform(-20.0, 20.0) for name in names}
        tol = rng.uniform(0.001, 0.05)
        vmin = 1.0 + sum(
            gv[name] * ((lo[name] if gv[name] >= 0.0 else hi[name]) - 1.0) for name in names
        )
        vmax = 1.0 + sum(
            gv[name] * ((hi[name] if gv[name] >= 0.0 else lo[name]) - 1.0) for name in names
        )
        if vmin > 1.0 + tol or vmax < 1.0 - tol:
            continue
        rows.append(_case(f"random_{len(rows):03d}", x, gv, tol, lo, hi))
    return rows


def scipy_reference(case: dict[str, Any]) -> dict[str, float]:
    """Independent Euclidean projection via a generic constrained optimiser."""
    from scipy.optimize import Bounds, LinearConstraint, minimize

    names = list(case["x"])
    x0 = [float(case["x"][name]) for name in names]
    gradient = [float(case["gv"][name]) for name in names]
    offset = 1.0 - sum(gradient)
    constraint = LinearConstraint(
        [gradient],
        [1.0 - case["tol"] - offset],
        [1.0 + case["tol"] - offset],
    )
    result = minimize(
        lambda z: 0.5 * sum((z[i] - x0[i]) ** 2 for i in range(len(names))),
        x0,
        jac=lambda z: z - x0,
        method="SLSQP",
        bounds=Bounds([case["lo"][name] for name in names], [case["hi"][name] for name in names]),
        constraints=[constraint],
        options={"ftol": 1.0e-14, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"reference optimisation failed: {result.message}")
    return {name: float(result.x[i]) for i, name in enumerate(names)}


def _expected_control(case: dict[str, Any]) -> dict[str, float]:
    explicit = {
        "inside_band": {"a": 1.001, "b": 1.0},
        "upper_simple": {"a": 1.005, "b": 1.005},
        "lower_simple": {"a": 0.995, "b": 0.995},
        "fixed_width_dimension": {"a": 1.0, "b": 1.005},
    }
    if case["name"] in explicit:
        return explicit[case["name"]]
    return _box_projection(case["x"], case["lo"], case["hi"])


def _measure(case: dict[str, Any], implementation) -> dict[str, Any]:
    before = copy.deepcopy(case)
    projected = implementation(
        case["x"], case["gv"], case["tol"], case["lo"], case["hi"]
    )
    if case != before:
        raise AssertionError(f"projection mutated its input for {case['name']}")
    volume = _volume(projected, case["gv"])
    residual = _residual(projected, case["gv"], case["tol"])
    box_ok = all(
        case["lo"][name] - 1.0e-12 <= projected[name] <= case["hi"][name] + 1.0e-12
        for name in projected
    )
    return {
        "name": case["name"],
        "projected": projected,
        "volume": volume,
        "residual": residual,
        "box_ok": box_ok,
        "band_ok": residual <= BAND_RTOL,
    }


def run_audit(mode: str) -> dict[str, Any]:
    if mode not in {"baseline", "fixed"}:
        raise ValueError(f"unknown mode {mode!r}")
    implementation = legacy_project_volume if mode == "baseline" else project_volume
    feasible_cases = deterministic_cases() + _random_feasible_cases()
    feasible_rows = []
    for case in feasible_cases:
        row = _measure(case, implementation)
        row["legacy"] = _measure(case, legacy_project_volume)
        if mode == "fixed":
            reference = scipy_reference(case)
            row["reference"] = reference
            row["reference_max_coord_diff"] = max(
                abs(row["projected"][name] - reference[name]) for name in reference
            )
        feasible_rows.append(row)

    controls = []
    for case in control_cases():
        row = _measure(case, implementation)
        expected = _expected_control(case)
        row["expected"] = expected
        row["matches_expected"] = all(
            abs(row["projected"][name] - expected[name]) <= 1.0e-12 for name in expected
        )
        controls.append(row)

    deterministic = feasible_rows[: len(deterministic_cases())]
    random_rows = feasible_rows[len(deterministic_cases()) :]
    legacy_defects = sum(row["legacy"]["residual"] > 1.0e-3 for row in deterministic)
    fixed_band_pass = sum(row["band_ok"] and row["box_ok"] for row in feasible_rows)
    reference_max = (
        max(row["reference_max_coord_diff"] for row in feasible_rows)
        if mode == "fixed"
        else None
    )
    controls_pass = sum(row["matches_expected"] for row in controls)
    summary = {
        "deterministic_cases": len(deterministic),
        "random_cases": len(random_rows),
        "legacy_defect_cases": legacy_defects,
        "fixed_feasible_pass": fixed_band_pass,
        "fixed_feasible_total": len(feasible_rows),
        "reference_max_coord_diff": reference_max,
        "controls_pass": controls_pass,
        "controls_total": len(controls),
        "max_fixed_residual": max(row["residual"] for row in feasible_rows),
    }
    if mode == "baseline":
        summary["defect_reproduced"] = legacy_defects >= 6
        summary["passed"] = summary["defect_reproduced"]
    else:
        summary["passed"] = (
            legacy_defects >= 6
            and fixed_band_pass == len(feasible_rows)
            and reference_max <= REFERENCE_ATOL
            and controls_pass == len(controls)
        )
    return {
        "task_key": TASK_KEY,
        "mode": mode,
        "config": {
            "seed": SEED,
            "random_cases": RANDOM_CASES,
            "band_rtol": BAND_RTOL,
            "reference_atol": REFERENCE_ATOL,
        },
        "summary": summary,
        "feasible_cases": feasible_rows,
        "controls": controls,
    }


def verify_payload(payload: dict[str, Any], mode: str) -> list[str]:
    """Recompute the verdict from raw rows rather than trusting summary flags."""
    errors: list[str] = []
    if payload.get("task_key") != TASK_KEY or payload.get("mode") != mode:
        errors.append("identity")
    rows = payload.get("feasible_cases", [])
    controls = payload.get("controls", [])
    cases = deterministic_cases() + _random_feasible_cases()
    control_inventory = control_cases()
    if len(rows) != len(cases) or len(controls) != len(control_inventory):
        errors.append("row_count")
        return errors

    implementation = legacy_project_volume if mode == "baseline" else project_volume
    legacy_defects = 0
    fixed_pass = 0
    residuals = []
    reference_diffs = []
    for row, case in zip(rows, cases):
        if row.get("name") != case["name"]:
            errors.append(f"name:{case['name']}")
        expected = implementation(
            case["x"], case["gv"], case["tol"], case["lo"], case["hi"]
        )
        projected = row.get("projected", {})
        if set(projected) != set(expected) or any(
            abs(projected[name] - expected[name]) > 1.0e-12 for name in expected
        ):
            errors.append(f"projection:{case['name']}")
        volume = _volume(projected, case["gv"])
        residual = _residual(projected, case["gv"], case["tol"])
        box_ok = all(
            case["lo"][name] - 1.0e-12 <= projected[name] <= case["hi"][name] + 1.0e-12
            for name in projected
        )
        band_ok = residual <= BAND_RTOL
        if abs(float(row.get("volume", math.nan)) - volume) > 1.0e-12:
            errors.append(f"volume:{case['name']}")
        if abs(float(row.get("residual", math.nan)) - residual) > 1.0e-12:
            errors.append(f"residual:{case['name']}")
        if row.get("box_ok") is not box_ok or row.get("band_ok") is not band_ok:
            errors.append(f"flags:{case['name']}")
        fixed_pass += int(box_ok and band_ok)
        residuals.append(residual)

        legacy = _measure(case, legacy_project_volume)
        stored_legacy = row.get("legacy", {})
        if abs(float(stored_legacy.get("residual", math.nan)) - legacy["residual"]) > 1.0e-12:
            errors.append(f"legacy:{case['name']}")
        if case in deterministic_cases() and legacy["residual"] > 1.0e-3:
            legacy_defects += 1

        if mode == "fixed":
            reference = row.get("reference", {})
            if set(reference) != set(projected):
                errors.append(f"reference_shape:{case['name']}")
                reference_diffs.append(math.inf)
            else:
                diff = max(abs(projected[name] - reference[name]) for name in reference)
                reference_diffs.append(diff)
                if abs(float(row.get("reference_max_coord_diff", math.nan)) - diff) > 1.0e-15:
                    errors.append(f"reference_diff:{case['name']}")

    controls_pass = 0
    for row, case in zip(controls, control_inventory):
        expected = _expected_control(case)
        projected = row.get("projected", {})
        matches = set(projected) == set(expected) and all(
            abs(projected[name] - expected[name]) <= 1.0e-12 for name in expected
        )
        if row.get("name") != case["name"] or row.get("matches_expected") is not matches:
            errors.append(f"control:{case['name']}")
        controls_pass += int(matches)

    reference_max = max(reference_diffs) if reference_diffs else None
    if mode == "baseline":
        ok = legacy_defects >= 6
    else:
        ok = (
            legacy_defects >= 6
            and fixed_pass == len(rows)
            and reference_max <= REFERENCE_ATOL
            and controls_pass == len(controls)
        )
    summary = payload.get("summary", {})
    expected_summary = {
        "passed": ok,
        "legacy_defect_cases": legacy_defects,
        "fixed_feasible_pass": fixed_pass,
        "fixed_feasible_total": len(rows),
        "controls_pass": controls_pass,
        "controls_total": len(controls),
        "max_fixed_residual": max(residuals),
    }
    if mode == "fixed":
        expected_summary["reference_max_coord_diff"] = reference_max
    for key, value in expected_summary.items():
        stored = summary.get(key)
        if isinstance(value, float):
            if not isinstance(stored, (int, float)) or abs(stored - value) > 1.0e-12:
                errors.append(key)
        elif stored != value:
            errors.append(key)
    return errors


def serialize(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        f"# {TASK_KEY} volume projection audit",
        "",
        f"- Mode: `{payload['mode']}`",
        f"- Deterministic feasible cases: {summary['deterministic_cases']}",
        f"- Random feasible cases: {summary['random_cases']}",
        f"- Historical defect cases (residual > 1e-3): {summary['legacy_defect_cases']}",
        f"- Audited implementation feasible cases: {summary['fixed_feasible_pass']}/{summary['fixed_feasible_total']}",
        f"- Maximum audited residual: {summary['max_fixed_residual']:.3e}",
        f"- Controls matching expected semantics: {summary['controls_pass']}/{summary['controls_total']}",
    ]
    if payload["mode"] == "fixed":
        lines.append(
            f"- Maximum coordinate difference vs independent reference: "
            f"{summary['reference_max_coord_diff']:.3e}"
        )
    verdict = (
        f"Defect reproduced: {'YES' if summary['passed'] else 'NO'}"
        if payload["mode"] == "baseline"
        else f"Overall: {'PASS' if summary['passed'] else 'FAIL'}"
    )
    lines.extend(["", verdict, ""])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "fixed"], default="fixed")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        if args.output is None or not args.output.is_file():
            parser.error("--check requires an existing --output JSON file")
        payload = json.loads(args.output.read_text(encoding="utf-8"))
        errors = verify_payload(payload, args.mode)
        if errors:
            print(json.dumps({"passed": False, "errors": errors}, sort_keys=True))
            return 1
        print(json.dumps({"passed": True, "errors": []}, sort_keys=True))
        return 0
    payload = run_audit(args.mode)
    text = serialize(payload)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(text if args.output is None else render_markdown(payload))
    return 0 if payload["summary"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
