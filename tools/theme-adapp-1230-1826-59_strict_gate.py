#!/usr/bin/env python3
"""Cumulative semantic gate for the collision-path AD/FD evidence bundle.

The repaired harness validator rejects non-finite values, missing cases and the
original 15 adversarial mutations.  This module adds the residual contract:
top-level run metadata, per-case grid/step/tolerance metadata, numeric type
checks (bool is not a number), required diagnostic fields, and the scalar
Richardson/roundoff/relative-error identities that make a bundle internally
consistent.  It never changes the predeclared numerical tolerances.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "examples" / "theme-adapp-1230-1152-55_ad_fd_harness.py"
TASK_KEY = "theme-adapp-1230-1826-59"
GRID = (3, 3, 3)
SCHEMA = "ad-fd-harness-residual-strict-gate/v1"
MUTATION_NAMES = (
    "task_key",
    "seed",
    "tau",
    "fd_reference_step",
    "fd_steps",
    "tolerances",
    "roundoff_safety",
    "grid",
    "fd_step",
    "case_fd_reference_step",
    "tolerance",
    "n_components",
    "gf_atol_negative",
    "gf_rtol_wrong",
    "gf_max_scaled_bool",
    "gf_same_dtype_negative",
    "gf_fd_same_negative",
    "gt_atol_wrong",
    "gt_rtol_wrong",
    "gt_max_scaled_bool",
    "gt_fd_max_abs_wrong",
    "gt_abs_diff_inconsistent",
    "gt_richardson_inconsistent",
    "gt_truncation_inconsistent",
    "gt_same_dtype_rel_inconsistent",
    "gt_roundoff_negative",
    "gt_inert_inconsistent",
    "missing_grid",
    "missing_n_components",
    "missing_tau_fd_richardson",
    "missing_task_key",
    "missing_seed",
    "missing_tau",
    "missing_fd_steps",
    "missing_tolerances",
    "missing_roundoff_safety",
)

_GF_REQUIRED = (
    "n_components",
    "reference",
    "ad_fd_max_rel",
    "ad_fd_same_dtype_max_rel",
    "fd_same_dtype_fd64_max_rel",
    "atol",
    "rtol",
    "max_scaled_error",
    "gated",
    "pass",
)
_GT_REQUIRED = (
    "reference",
    "ad_fd_max_rel",
    "ad_fd_abs_diff",
    "atol",
    "rtol",
    "max_scaled_error",
    "ad_max_abs",
    "fd_max_abs",
    "fd_centered",
    "fd_half",
    "fd_richardson",
    "fd_roundoff",
    "fd_truncation_estimate",
    "fd_same_dtype_richardson",
    "fd_same_dtype_fd64_max_rel",
    "inert",
    "gated",
    "pass",
)


def load_harness():
    spec = importlib.util.spec_from_file_location("ad_fd_harness_residual", HARNESS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _require_mapping(value, context):
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be an object")
    return value


def _require_key(mapping, key, context):
    if key not in mapping:
        raise ValueError(f"missing {context}.{key}")
    return mapping[key]


def _number(value, context, *, nonnegative=False, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context} must be a number, not {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{context} must be finite")
    if nonnegative and result < 0.0:
        raise ValueError(f"{context} must be non-negative")
    if positive and result <= 0.0:
        raise ValueError(f"{context} must be positive")
    return result


def _integer(value, context, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context} must be an integer, not {type(value).__name__}")
    if positive and value <= 0:
        raise ValueError(f"{context} must be positive")
    return value


def _exact(actual, expected, context):
    if actual != expected:
        raise ValueError(f"{context} mismatch: {actual!r} != {expected!r}")


def _close(actual, expected, context, *, rel_tol=1e-12, abs_tol=1e-15):
    if not math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol):
        raise ValueError(f"{context} mismatch: {actual!r} != {expected!r}")


def _relative(numerator, denominator, context):
    if denominator > 0.0:
        return numerator / denominator
    if numerator == 0.0:
        return 0.0
    raise ValueError(f"{context} is nonzero with zero reference magnitude")


def validate_results(results, harness=None):
    """Validate the original bundle plus all residual semantic identities."""
    h = harness or load_harness()
    _require_mapping(results, "results")
    try:
        h.validate_results(results)
    except ValueError:
        raise
    except Exception as exc:  # fail closed on type errors in the legacy gate
        raise ValueError(f"legacy validator raised {type(exc).__name__}: {exc}") from exc

    _exact(_require_key(results, "task_key", "results"), h.TASK_KEY, "task_key")
    seed = _integer(_require_key(results, "seed", "results"), "seed")
    _exact(seed, h.SEED, "seed")
    tau = _number(_require_key(results, "tau", "results"), "tau", positive=True)
    _exact(tau, float(h.TAU), "tau")

    fd_steps = _require_mapping(_require_key(results, "fd_steps", "results"), "fd_steps")
    if set(fd_steps) != set(h.FD_STEPS):
        raise ValueError("fd_steps keys mismatch")
    for dtype, expected in h.FD_STEPS.items():
        actual = _number(fd_steps[dtype], f"fd_steps.{dtype}", positive=True)
        _exact(actual, float(expected), f"fd_steps.{dtype}")

    fd_reference_step = _number(
        _require_key(results, "fd_reference_step", "results"),
        "fd_reference_step",
        positive=True,
    )
    _exact(fd_reference_step, float(h.FD_REFERENCE_STEP), "fd_reference_step")

    tolerances = _require_mapping(_require_key(results, "tolerances", "results"), "tolerances")
    if set(tolerances) != set(h.TOLERANCES):
        raise ValueError("tolerances keys mismatch")
    for dtype, expected in h.TOLERANCES.items():
        actual = _number(tolerances[dtype], f"tolerances.{dtype}", positive=True)
        _exact(actual, float(expected), f"tolerances.{dtype}")

    safety = _number(
        _require_key(results, "roundoff_safety", "results"),
        "roundoff_safety",
        positive=True,
    )
    _exact(safety, float(h.ROUNDOFF_SAFETY), "roundoff_safety")

    cases = results.get("cases")
    if not isinstance(cases, list):
        raise ValueError("cases must be a list")
    grids = []
    for index, case in enumerate(cases):
        context = f"cases[{index}]"
        _require_mapping(case, context)
        path = _require_key(case, "path", context)
        dtype = _require_key(case, "dtype", context)
        if path not in h.PATHS or dtype not in h.DTYPES:
            raise ValueError(f"unexpected case identity at {context}")

        grid_value = _require_key(case, "grid", context)
        if not isinstance(grid_value, list) or len(grid_value) != 3:
            raise ValueError(f"{context}.grid must contain three integers")
        grid = tuple(_integer(v, f"{context}.grid[{i}]", positive=True) for i, v in enumerate(grid_value))
        grids.append(grid)

        fd_step = _number(_require_key(case, "fd_step", context), f"{context}.fd_step", positive=True)
        _exact(fd_step, float(h.FD_STEPS[dtype]), f"{context}.fd_step")
        case_ref_step = _number(
            _require_key(case, "fd_reference_step", context),
            f"{context}.fd_reference_step",
            positive=True,
        )
        _exact(case_ref_step, float(h.FD_REFERENCE_STEP), f"{context}.fd_reference_step")
        tolerance = _number(
            _require_key(case, "tolerance", context),
            f"{context}.tolerance",
            positive=True,
        )
        _exact(tolerance, float(h.TOLERANCES[dtype]), f"{context}.tolerance")

        gf = _require_mapping(_require_key(case, "grad_f", context), f"{context}.grad_f")
        for key in _GF_REQUIRED:
            _require_key(gf, key, f"{context}.grad_f")
        _exact(gf["reference"], "fd64", f"{context}.grad_f.reference")
        n_components = _integer(gf["n_components"], f"{context}.grad_f.n_components", positive=True)
        _exact(n_components, 19 * math.prod(grid), f"{context}.grad_f.n_components")
        gf_rel = _number(gf["ad_fd_max_rel"], f"{context}.grad_f.ad_fd_max_rel", nonnegative=True)
        gf_same = _number(
            gf["ad_fd_same_dtype_max_rel"],
            f"{context}.grad_f.ad_fd_same_dtype_max_rel",
            nonnegative=True,
        )
        gf_fd_same = _number(
            gf["fd_same_dtype_fd64_max_rel"],
            f"{context}.grad_f.fd_same_dtype_fd64_max_rel",
            nonnegative=True,
        )
        gf_atol = _number(gf["atol"], f"{context}.grad_f.atol", positive=True)
        gf_rtol = _number(gf["rtol"], f"{context}.grad_f.rtol", positive=True)
        gf_scaled = _number(gf["max_scaled_error"], f"{context}.grad_f.max_scaled_error", nonnegative=True)
        _exact(gf_rtol, float(h.TOLERANCES[dtype]), f"{context}.grad_f.rtol")
        if gf_rel > h.TOLERANCES[dtype] or gf_scaled > 1.0:
            raise ValueError(f"{context}.grad_f exceeds its predeclared gate")
        if gf["gated"] is not True or gf["pass"] is not True:
            raise ValueError(f"{context}.grad_f is not gated and passing")
        if dtype == "float64":
            _close(gf_same, gf_rel, f"{context}.grad_f.ad_fd_same_dtype_max_rel")
            _exact(gf_fd_same, 0.0, f"{context}.grad_f.fd_same_dtype_fd64_max_rel")

        gt = _require_mapping(_require_key(case, "grad_tau", context), f"{context}.grad_tau")
        for key in _GT_REQUIRED:
            _require_key(gt, key, f"{context}.grad_tau")
        _exact(gt["reference"], "fd64-richardson", f"{context}.grad_tau.reference")
        gt_rel = _number(gt["ad_fd_max_rel"], f"{context}.grad_tau.ad_fd_max_rel", nonnegative=True)
        gt_diff = _number(gt["ad_fd_abs_diff"], f"{context}.grad_tau.ad_fd_abs_diff", nonnegative=True)
        gt_atol = _number(gt["atol"], f"{context}.grad_tau.atol", positive=True)
        gt_rtol = _number(gt["rtol"], f"{context}.grad_tau.rtol", positive=True)
        gt_scaled = _number(gt["max_scaled_error"], f"{context}.grad_tau.max_scaled_error", nonnegative=True)
        ad_max_abs = _number(gt["ad_max_abs"], f"{context}.grad_tau.ad_max_abs", nonnegative=True)
        fd_max_abs = _number(gt["fd_max_abs"], f"{context}.grad_tau.fd_max_abs", nonnegative=True)
        fd_centered = _number(gt["fd_centered"], f"{context}.grad_tau.fd_centered")
        fd_half = _number(gt["fd_half"], f"{context}.grad_tau.fd_half")
        fd_richardson = _number(gt["fd_richardson"], f"{context}.grad_tau.fd_richardson")
        fd_roundoff = _number(gt["fd_roundoff"], f"{context}.grad_tau.fd_roundoff", nonnegative=True)
        fd_truncation = _number(
            gt["fd_truncation_estimate"],
            f"{context}.grad_tau.fd_truncation_estimate",
            nonnegative=True,
        )
        fd_same = _number(gt["fd_same_dtype_richardson"], f"{context}.grad_tau.fd_same_dtype_richardson")
        fd_same_rel = _number(
            gt["fd_same_dtype_fd64_max_rel"],
            f"{context}.grad_tau.fd_same_dtype_fd64_max_rel",
            nonnegative=True,
        )
        _exact(gt_rtol, float(h.TOLERANCES[dtype]), f"{context}.grad_tau.rtol")
        if gt_scaled > 1.0:
            raise ValueError(f"{context}.grad_tau exceeds its predeclared gate")
        if gt["gated"] is not True or gt["pass"] is not True or gt["inert"] is not False:
            raise ValueError(f"{context}.grad_tau is not gated, passing and non-inert")

        _close(fd_max_abs, abs(fd_richardson), f"{context}.grad_tau.fd_max_abs")
        _close(gt_rel, _relative(gt_diff, fd_max_abs, f"{context}.grad_tau.ad_fd_max_rel"),
               f"{context}.grad_tau.ad_fd_max_rel")
        expected_atol = fd_roundoff + h.ROUNDOFF_SAFETY * float(
            torch.finfo(torch_dtype(dtype)).eps
        ) * max(1.0, abs(fd_richardson))
        _close(gt_atol, expected_atol, f"{context}.grad_tau.atol")
        denominator = gt_atol + gt_rtol * fd_max_abs
        if denominator <= 0.0:
            raise ValueError(f"{context}.grad_tau has non-positive scaled denominator")
        _close(gt_scaled, gt_diff / denominator, f"{context}.grad_tau.max_scaled_error")
        _close(fd_richardson, (4.0 * fd_half - fd_centered) / 3.0,
               f"{context}.grad_tau.fd_richardson")
        _close(fd_truncation, abs(fd_half - fd_centered) / 3.0,
               f"{context}.grad_tau.fd_truncation_estimate")
        _close(fd_same_rel, _relative(abs(fd_same - fd_richardson), fd_max_abs,
                                      f"{context}.grad_tau.fd_same_dtype_fd64_max_rel"),
               f"{context}.grad_tau.fd_same_dtype_fd64_max_rel")
        expected_inert = bool(ad_max_abs == 0.0 and fd_max_abs > gt_atol)
        _exact(gt["inert"], expected_inert, f"{context}.grad_tau.inert")
        plus_ad = abs(fd_richardson + gt_diff)
        minus_ad = abs(fd_richardson - gt_diff)
        if not (
            math.isclose(ad_max_abs, plus_ad, rel_tol=1e-12, abs_tol=1e-15)
            or math.isclose(ad_max_abs, minus_ad, rel_tol=1e-12, abs_tol=1e-15)
        ):
            raise ValueError(f"{context}.grad_tau.ad_max_abs is inconsistent with fd_richardson and ad_fd_abs_diff")
        if dtype == "float64":
            _close(fd_same, fd_richardson, f"{context}.grad_tau.fd_same_dtype_richardson")
            _exact(fd_same_rel, 0.0, f"{context}.grad_tau.fd_same_dtype_fd64_max_rel")

    if len(set(grids)) != 1:
        raise ValueError("all cases must use the same grid")
    return True


def torch_dtype(dtype_name):
    import torch

    return torch.float64 if dtype_name == "float64" else torch.float32


def mutation_cases(canonical):
    def case(results):
        return next(
            item
            for item in results["cases"]
            if item["path"] == "mrt_eager" and item["dtype"] == "float32"
        )

    mutations = []

    def add(name, fn):
        mutations.append((name, fn))

    add("task_key", lambda r: r.__setitem__("task_key", "wrong"))
    add("seed", lambda r: r.__setitem__("seed", 1))
    add("tau", lambda r: r.__setitem__("tau", 0.9))
    add("fd_reference_step", lambda r: r.__setitem__("fd_reference_step", 1e-5))
    add("fd_steps", lambda r: r["fd_steps"].__setitem__("float32", 1e-2))
    add("tolerances", lambda r: r["tolerances"].__setitem__("float64", 1e-3))
    add("roundoff_safety", lambda r: r.__setitem__("roundoff_safety", 0.0))
    add("grid", lambda r: case(r).__setitem__("grid", [2, 2, 2]))
    add("fd_step", lambda r: case(r).__setitem__("fd_step", 1e-2))
    add("case_fd_reference_step", lambda r: case(r).__setitem__("fd_reference_step", 1e-5))
    add("tolerance", lambda r: case(r).__setitem__("tolerance", 1e-2))
    add("n_components", lambda r: case(r)["grad_f"].__setitem__("n_components", 1))
    add("gf_atol_negative", lambda r: case(r)["grad_f"].__setitem__("atol", -1.0))
    add("gf_rtol_wrong", lambda r: case(r)["grad_f"].__setitem__("rtol", 1e-2))
    add("gf_max_scaled_bool", lambda r: case(r)["grad_f"].__setitem__("max_scaled_error", True))
    add("gf_same_dtype_negative", lambda r: case(r)["grad_f"].__setitem__("ad_fd_same_dtype_max_rel", -1.0))
    add("gf_fd_same_negative", lambda r: case(r)["grad_f"].__setitem__("fd_same_dtype_fd64_max_rel", -1.0))
    add("gt_atol_wrong", lambda r: case(r)["grad_tau"].__setitem__("atol", 1.0))
    add("gt_rtol_wrong", lambda r: case(r)["grad_tau"].__setitem__("rtol", 1e-2))
    add("gt_max_scaled_bool", lambda r: case(r)["grad_tau"].__setitem__("max_scaled_error", True))
    add("gt_fd_max_abs_wrong", lambda r: case(r)["grad_tau"].__setitem__("fd_max_abs", 1.0))
    add("gt_abs_diff_inconsistent", lambda r: case(r)["grad_tau"].__setitem__("ad_fd_abs_diff", 0.0))
    add("gt_richardson_inconsistent", lambda r: case(r)["grad_tau"].__setitem__("fd_richardson", 1.0))
    add("gt_truncation_inconsistent", lambda r: case(r)["grad_tau"].__setitem__("fd_truncation_estimate", 1.0))
    add("gt_same_dtype_rel_inconsistent", lambda r: case(r)["grad_tau"].__setitem__("fd_same_dtype_fd64_max_rel", 1.0))
    add("gt_roundoff_negative", lambda r: case(r)["grad_tau"].__setitem__("fd_roundoff", -1.0))
    add("gt_inert_inconsistent", lambda r: case(r)["grad_tau"].__setitem__("ad_max_abs", 0.0))
    add("missing_grid", lambda r: case(r).pop("grid"))
    add("missing_n_components", lambda r: case(r)["grad_f"].pop("n_components"))
    add("missing_tau_fd_richardson", lambda r: case(r)["grad_tau"].pop("fd_richardson"))
    add("missing_task_key", lambda r: r.pop("task_key"))
    add("missing_seed", lambda r: r.pop("seed"))
    add("missing_tau", lambda r: r.pop("tau"))
    add("missing_fd_steps", lambda r: r.pop("fd_steps"))
    add("missing_tolerances", lambda r: r.pop("tolerances"))
    add("missing_roundoff_safety", lambda r: r.pop("roundoff_safety"))

    altered_cases = []
    for name, mutate in mutations:
        altered = copy.deepcopy(canonical)
        mutate(altered)
        altered_cases.append((name, altered))
    return altered_cases


def _bundle_hash(bundle):
    payload = json.dumps(bundle, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def legal_controls(h, canonical):
    reordered = copy.deepcopy(canonical)
    reordered["cases"] = list(reversed(reordered["cases"]))
    roundtrip = json.loads(json.dumps(canonical, ensure_ascii=False))
    small = h.run_all((2, 2, 2))
    existing_path = ROOT / "docs" / "theme-adapp-1230-1152-55" / "results.json"
    existing = json.loads(existing_path.read_text(encoding="utf-8"))
    return (
        ("canonical", canonical),
        ("reordered_cases", reordered),
        ("json_roundtrip", roundtrip),
        ("real_2x2x2_rerun", small),
        ("existing_4x4x4_bundle", existing),
    )


def run_audit(h=None):
    h = h or load_harness()
    canonical = h.run_all(GRID)
    h.validate_results(canonical)
    validate_results(canonical, h)

    mutation_results = []
    for name, altered in mutation_cases(canonical):
        try:
            h.validate_results(altered)
        except Exception:
            legacy_accepted = False
            legacy_reason = "rejected"
        else:
            legacy_accepted = True
            legacy_reason = "accepted"
        try:
            validate_results(altered, h)
        except ValueError as exc:
            strict_rejected = True
            strict_reason = str(exc)
        else:
            strict_rejected = False
            strict_reason = "accepted"
        mutation_results.append({
            "name": name,
            "legacy_accepted": legacy_accepted,
            "legacy_reason": legacy_reason,
            "strict_rejected": strict_rejected,
            "strict_reason": strict_reason,
        })

    control_results = []
    for name, bundle in legal_controls(h, canonical):
        try:
            validate_results(bundle, h)
        except ValueError as exc:
            accepted = False
            reason = str(exc)
        else:
            accepted = True
            reason = "accepted"
        control_results.append({
            "name": name,
            "accepted": accepted,
            "reason": reason,
            "bundle_sha256": _bundle_hash(bundle),
            "results": bundle,
        })

    summary = {
        "canonical_cases": len(canonical["cases"]),
        "canonical_all_gated_pass": canonical["all_gated_pass"],
        "mutations_total": len(mutation_results),
        "legacy_false_accepts": sum(row["legacy_accepted"] for row in mutation_results),
        "strict_rejections": sum(row["strict_rejected"] for row in mutation_results),
        "legal_controls_total": len(control_results),
        "legal_controls_accepted": sum(row["accepted"] for row in control_results),
        "harness_sha256": hashlib.sha256(HARNESS.read_bytes()).hexdigest(),
    }
    ok = (
        summary["canonical_all_gated_pass"] is True
        and summary["legacy_false_accepts"] == summary["mutations_total"]
        and summary["strict_rejections"] == summary["mutations_total"]
        and summary["legal_controls_accepted"] == summary["legal_controls_total"]
    )
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "grid": list(GRID),
        "summary": summary,
        "ok": bool(ok),
        "canonical": canonical,
        "mutations": mutation_results,
        "legal_controls": control_results,
    }


def _display_path(path):
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return path.name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="return nonzero unless every audit gate holds")
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / TASK_KEY / "results.json")
    args = parser.parse_args(argv)
    audit = run_audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"ok": audit["ok"], "output": _display_path(args.output), **audit["summary"]}, indent=2))
    if args.check and not audit["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
