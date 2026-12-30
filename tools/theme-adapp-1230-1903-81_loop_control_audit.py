#!/usr/bin/env python3
"""Reproduce and audit the SUBOFF shape-loop control contract.

The ``before`` phase is intended to run against the historical implementation.  The
``after`` phase runs against the repaired implementation.  ``check`` compares the two
raw records and fails unless every predeclared invalid case is rejected before the
first evaluator call and every valid numerical control is unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import tempfile
from pathlib import Path
from typing import Any

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_shape_opt import (
    HULL_PARAMS,
    Evaluator,
    LoopOptions,
    run_loop,
)

TASK_KEY = "theme-adapp-1230-1903-81"
ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION = Path(inspect.getfile(run_loop)).resolve()
INVALID_COUNT = 28
VALID_COUNT = 12


class CountingEvaluator:
    """Count calls while delegating every evaluation to the real solver evaluator."""

    def __init__(self, inner: Evaluator) -> None:
        self.inner = inner
        self.calls = 0

    def __call__(self, mode: str, **kwargs: Any) -> dict[str, Any]:
        self.calls += 1
        return self.inner(mode, **kwargs)


def _base_options(**changes: Any) -> dict[str, Any]:
    # ``iters=0`` keeps the historical invalid-input probe to one real gradient
    # evaluation; validation must still happen before that evaluation.
    out = {
        "iters": 0,
        "window": 1,
        "alpha0": 0.02,
        "backtracks": 1,
        "tol_volume": 0.01,
        "bound": 0.10,
        "c1": 1.0e-4,
        "margin": 0.95,
        "lam_rel": 10.0,
        "active": HULL_PARAMS,
        "x_start": None,
        "lam": None,
    }
    out.update(changes)
    return out


def invalid_cases() -> list[dict[str, Any]]:
    specs: list[tuple[str, dict[str, Any]]] = [
        ("iters_negative", {"iters": -1}),
        ("iters_boolean", {"iters": True}),
        ("window_zero", {"window": 0}),
        ("alpha_zero", {"alpha0": 0.0}),
        ("alpha_negative", {"alpha0": -0.1}),
        ("alpha_nan", {"alpha0": math.nan}),
        ("backtracks_negative", {"backtracks": -1}),
        ("volume_tolerance_zero", {"tol_volume": 0.0}),
        ("volume_tolerance_negative", {"tol_volume": -0.01}),
        ("volume_tolerance_nan", {"tol_volume": math.nan}),
        ("bound_zero", {"bound": 0.0}),
        ("bound_one", {"bound": 1.0}),
        ("bound_nan", {"bound": math.nan}),
        ("armijo_c1_zero", {"c1": 0.0}),
        ("armijo_c1_one", {"c1": 1.0}),
        ("projection_margin_zero", {"margin": 0.0}),
        ("projection_margin_above_one", {"margin": 1.1}),
        ("relative_penalty_negative", {"lam_rel": -1.0}),
        ("fixed_penalty_negative", {"lam": -1.0}),
        ("fixed_penalty_nan", {"lam": math.nan}),
        ("active_empty", {"active": ()}),
        ("active_unknown", {"active": ("unknown",)}),
        ("active_string", {"active": "r_over_l"}),
        ("resume_nan", {"x_start": {n: math.nan for n in DIFF_PARAM_NAMES}}),
        ("resume_outside_box", {"x_start": {n: 1.2 for n in DIFF_PARAM_NAMES}}),
        ("resume_missing_key", {"x_start": {n: 1.0 for n in DIFF_PARAM_NAMES[:-1]}}),
        ("theta_nonpositive", {}),
        ("reference_negative_penalty", {}),
    ]
    return [{"name": name, "options": _base_options(**opts)} for name, opts in specs]


def valid_cases() -> list[dict[str, Any]]:
    specs: list[tuple[str, str, dict[str, Any]]] = [
        ("fp64_default", "float64", {"iters": 1, "window": 1, "backtracks": 1}),
        ("fp32_default", "float32", {"iters": 1, "window": 1, "backtracks": 1}),
        ("fp64_geometry_only", "float64", {"iters": 0, "window": 1}),
        ("fp32_geometry_only", "float32", {"iters": 0, "window": 1}),
        (
            "fp64_active_subset",
            "float64",
            {"iters": 0, "window": 1, "active": ("r_over_l", "l_over_d_mult")},
        ),
        (
            "fp32_active_list",
            "float32",
            {"iters": 0, "window": 1, "active": list(HULL_PARAMS)},
        ),
        (
            "fp64_resume",
            "float64",
            {"iters": 0, "window": 1, "x_start": {n: 1.0 for n in DIFF_PARAM_NAMES}},
        ),
        (
            "fp32_resume",
            "float32",
            {"iters": 0, "window": 1, "x_start": {n: 1.0 for n in DIFF_PARAM_NAMES}},
        ),
        ("fp64_zero_penalty", "float64", {"iters": 0, "window": 1, "lam": 0.0}),
        ("fp32_fixed_penalty", "float32", {"iters": 0, "window": 1, "lam": 0.1}),
        ("fp64_margin", "float64", {"iters": 0, "window": 1, "margin": 0.8}),
        ("fp32_armijo", "float32", {"iters": 0, "window": 1, "c1": 1.0e-3}),
    ]
    return [{"name": name, "dtype": dtype, "options": opts} for name, dtype, opts in specs]


def _error_record(exc: BaseException) -> dict[str, str]:
    return {"type": type(exc).__name__, "message": str(exc)}


def _result_summary(out: dict[str, Any]) -> dict[str, Any]:
    hist = out.get("history", [])
    return {
        "history_len": len(hist),
        "stop": out.get("stop"),
        "accepted": [r.get("accepted") for r in hist],
        "J": [r.get("J") for r in hist],
        "cs": [r.get("cs") for r in hist],
        "dv": [r.get("dv") for r in hist],
        "all_finite": all(
            math.isfinite(float(r.get(k, math.nan)))
            for r in hist
            for k in ("J", "cs", "dv", "grad_norm")
        ),
    }


def _strip_timing(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: _strip_timing(v)
            for k, v in value.items()
            if k not in {"threads", "numactl", "peak_rss_mb_max"}
            and not k.endswith("_s")
        }
    if isinstance(value, list):
        return [_strip_timing(v) for v in value]
    if isinstance(value, tuple):
        return [_strip_timing(v) for v in value]
    return value


def _canonical(value: Any) -> str:
    return json.dumps(_strip_timing(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _run_invalid(
    case: dict[str, Any],
    evaluator: CountingEvaluator,
    theta0: dict[str, float],
    ref0: dict[str, float],
) -> dict[str, Any]:
    evaluator.calls = 0
    record: dict[str, Any] = {"name": case["name"], "calls": 0}
    theta = dict(theta0)
    ref = dict(ref0)
    if case["name"] == "theta_nonpositive":
        theta["r_over_l"] = 0.0
    if case["name"] == "reference_negative_penalty":
        ref["lam"] = -1.0
    try:
        opts = LoopOptions(**case["options"])
    except BaseException as exc:  # the audit records the historical exception type
        record["stage"] = "construct"
        record["error"] = _error_record(exc)
        record["contract_rejected"] = isinstance(exc, ValueError) and evaluator.calls == 0
        return record
    try:
        out = run_loop(evaluator, theta, ref, opts)
    except BaseException as exc:  # the audit records the historical exception type
        record["stage"] = "run"
        record["error"] = _error_record(exc)
        record["contract_rejected"] = isinstance(exc, ValueError) and evaluator.calls == 0
    else:
        record["stage"] = "returned"
        record["result"] = _result_summary(out)
        record["contract_rejected"] = False
    record["calls"] = evaluator.calls
    return record


def _penalty_sign_probe(
    base: Evaluator,
    theta0: dict[str, float],
    ref0: dict[str, float],
    phase: str,
) -> dict[str, Any]:
    """Use one real perturbed geometry to expose a reversed volume-penalty sign."""
    x_start = {name: 1.05 for name in DIFF_PARAM_NAMES}
    if phase == "after":
        evaluator = CountingEvaluator(base)
        try:
            opts = LoopOptions(iters=0, window=1, lam=-1.0, x_start=x_start)
            run_loop(evaluator, theta0, ref0, opts)
        except ValueError as exc:
            return {
                "negative_penalty_rejected": True,
                "calls": evaluator.calls,
                "error": _error_record(exc),
            }
        return {"negative_penalty_rejected": False, "calls": evaluator.calls}

    rows: dict[str, Any] = {}
    for label, lam in (("positive", 1.0), ("negative", -1.0)):
        evaluator = CountingEvaluator(base)
        opts = LoopOptions(iters=0, window=1, lam=lam, x_start=x_start)
        out = run_loop(evaluator, theta0, ref0, opts)
        rec = out["history"][0]
        rows[label] = {
            "J": rec["J"],
            "cs": rec["cs"],
            "dv": rec["dv"],
            "calls": evaluator.calls,
        }
    pos, neg = rows["positive"], rows["negative"]
    rows.update(
        {
            "negative_penalty_rejected": False,
            "sign_inverted": neg["J"] < pos["J"] and abs(neg["dv"]) > 1.0e-6,
            "positive_residual": pos["J"] - pos["cs"] - pos["dv"] ** 2,
            "negative_residual": neg["J"] - neg["cs"] + neg["dv"] ** 2,
        }
    )
    return rows


def _run_valid(
    case: dict[str, Any],
    inner: Evaluator,
    theta0: dict[str, float],
    ref0: dict[str, float],
) -> dict[str, Any]:
    cfg = {
        "L": 12.0,
        "n_steps": 1,
        "device": "cpu",
        "dtype": case["dtype"],
        "init": "rest",
        "checkpoint": True,
    }
    ev = Evaluator(cfg, 1, inner.out_dir, threads=2, bind="none")
    counting = CountingEvaluator(ev)
    opts = LoopOptions(**case["options"])
    out = run_loop(counting, theta0, ref0, opts)
    numeric = _strip_timing(out)
    canonical = _canonical(out)
    return {
        "name": case["name"],
        "dtype": case["dtype"],
        "calls": counting.calls,
        "numeric_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "numeric": numeric,
    }


def run_phase(phase: str, out_path: Path) -> dict[str, Any]:
    if phase not in {"before", "after"}:
        raise ValueError("phase must be 'before' or 'after'")
    with tempfile.TemporaryDirectory() as tmp:
        base_cfg = {
            "L": 12.0,
            "n_steps": 1,
            "device": "cpu",
            "dtype": "float64",
            "init": "rest",
            "checkpoint": True,
        }
        base = Evaluator(base_cfg, 1, tmp, threads=2, bind="none")
        geometry = base("geometry", grad=True)
        theta0 = geometry["theta"]
        ref0 = {"V0": geometry["volume"], "S_ref": geometry["wetted_area"], "lam": 0.0}
        invalid_eval = CountingEvaluator(base)
        invalid = [_run_invalid(c, invalid_eval, theta0, ref0) for c in invalid_cases()]
        penalty_probe = _penalty_sign_probe(base, theta0, ref0, phase)
        valid = [_run_valid(c, base, theta0, ref0) for c in valid_cases()]
    payload = {
        "task_key": TASK_KEY,
        "phase": phase,
        "implementation_sha256": hashlib.sha256(IMPLEMENTATION.read_bytes()).hexdigest(),
        "invalid_count": len(invalid),
        "invalid_contract_rejected": sum(bool(r["contract_rejected"]) for r in invalid),
        "invalid_returned": sum(r["stage"] == "returned" for r in invalid),
        "invalid_post_eval_errors": sum(
            r["stage"] == "run" and r["calls"] > 0 for r in invalid
        ),
        "invalid": invalid,
        "penalty_sign_probe": penalty_probe,
        "valid_count": len(valid),
        "valid": valid,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def check(before_path: Path, after_path: Path, out_path: Path) -> dict[str, Any]:
    before = json.loads(before_path.read_text(encoding="utf-8"))
    after = json.loads(after_path.read_text(encoding="utf-8"))
    b_names = [r["name"] for r in before["invalid"]]
    a_names = [r["name"] for r in after["invalid"]]
    b_valid = {r["name"]: r for r in before["valid"]}
    a_valid = {r["name"]: r for r in after["valid"]}
    valid_names = sorted(b_valid)
    checks = {
        "invalid_names_identical": b_names == a_names,
        "before_at_least_20_not_contract_rejected": before["invalid_contract_rejected"] <= 8,
        "after_28_of_28_contract_rejected": after["invalid_contract_rejected"] == INVALID_COUNT,
        "after_zero_evaluator_calls_on_invalid": all(r["calls"] == 0 for r in after["invalid"]),
        "valid_names_identical": valid_names == sorted(a_valid),
        "valid_count_12": len(valid_names) == VALID_COUNT,
        "valid_numerics_identical": all(
            b_valid[n]["numeric_sha256"] == a_valid[n]["numeric_sha256"] for n in valid_names
        ),
        "implementation_changed": before["implementation_sha256"] != after["implementation_sha256"],
        "before_penalty_sign_inverted": before["penalty_sign_probe"].get("sign_inverted") is True,
        "after_negative_penalty_rejected": after["penalty_sign_probe"].get("negative_penalty_rejected")
        is True,
    }
    mismatches = [
        {"name": n, "before": b_valid[n]["numeric_sha256"], "after": a_valid[n]["numeric_sha256"]}
        for n in valid_names
        if b_valid[n]["numeric_sha256"] != a_valid[n]["numeric_sha256"]
    ]
    result = {
        "task_key": TASK_KEY,
        "checks": checks,
        "pass": all(checks.values()),
        "before_contract_rejected": before["invalid_contract_rejected"],
        "after_contract_rejected": after["invalid_contract_rejected"],
        "valid_identical": sum(
            b_valid[n]["numeric_sha256"] == a_valid[n]["numeric_sha256"] for n in valid_names
        ),
        "mismatches": mismatches,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("before", "after"))
    ap.add_argument("--before", type=Path)
    ap.add_argument("--after", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.phase:
        payload = run_phase(args.phase, args.out)
        print(
            json.dumps(
                {
                    "phase": args.phase,
                    "invalid_contract_rejected": payload["invalid_contract_rejected"],
                    "invalid_returned": payload["invalid_returned"],
                    "invalid_post_eval_errors": payload["invalid_post_eval_errors"],
                    "valid_count": payload["valid_count"],
                    "out": str(args.out),
                },
                ensure_ascii=False,
            )
        )
        return 0
    if not args.before or not args.after:
        ap.error("--before and --after are required when --phase is omitted")
    result = check(args.before, args.after, args.out)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
