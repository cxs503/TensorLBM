#!/usr/bin/env python3
"""Adversarial audit for the collision-path AD/FD harness.

Reproduces two false-accept modes in the legacy gate and validates the repaired
FP64-reference gate.  The audit is intentionally independent of the harness's
``pass`` fields for the legacy counterexample: it recomputes the FP32 centred
finite difference and the old ``10*eps/h`` bound from raw loss evaluations.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "examples" / "theme-adapp-1230-1152-55_ad_fd_harness.py"
TASK_KEY = "theme-adapp-1230-1453-37"
GRID = (3, 3, 3)
MUTATION_NAMES = (
    "schema", "aggregate_false", "duplicate_case", "missing_case",
    "wrong_reference", "ungated_state", "inert_tau", "state_scaled_over_one",
    "tau_scaled_over_one", "nan_metric", "inf_metric", "wrong_path",
    "wrong_dtype", "state_relative_over_tol", "tau_pass_false",
)


def load_harness():
    spec = importlib.util.spec_from_file_location("ad_fd_harness", HARNESS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def legacy_counterexamples(h):
    rows = []
    for path in h.PATHS:
        f, probe = h.make_state(GRID, torch.float32)
        fn = h.path_fn(path)
        _, ad = h.ad_gradients(fn, f, probe, h.TAU, torch.float32)
        step = h.FD_STEPS["float32"]
        fd = h.fd_gradient_tau(fn, f, probe, h.TAU, step)
        eps = float(torch.finfo(torch.float32).eps)
        legacy_atol = 10.0 * eps / step
        legacy_rtol = h.TOLERANCES["float32"]
        legacy_bound = legacy_atol + legacy_rtol * abs(float(fd))
        corrupted = float(fd) + 0.5 * abs(float(fd))
        legacy_accept = abs(corrupted - float(fd)) <= legacy_bound

        f64 = f.to(torch.float64)
        probe64 = probe.to(torch.float64)
        reference = h.fd_tau_reference(fn, f64, probe64, h.TAU, h.FD_REFERENCE_STEP)["richardson"]
        strict_atol = (
            h.ROUNDOFF_SAFETY
            * float(torch.finfo(torch.float32).eps)
            * max(1.0, abs(reference))
            + h.fd_tau_reference(fn, f64, probe64, h.TAU, h.FD_REFERENCE_STEP)["roundoff"]
        )
        strict_bound = strict_atol + h.TOLERANCES["float32"] * abs(reference)
        strict_reject = abs(corrupted - reference) > strict_bound
        rows.append({
            "path": path,
            "dtype": "float32",
            "ad": float(ad),
            "fd32_centered": float(fd),
            "fd64_richardson": reference,
            "legacy_atol": legacy_atol,
            "legacy_rtol": legacy_rtol,
            "legacy_bound": legacy_bound,
            "legacy_max_accept_relative_error": legacy_bound / abs(float(fd)),
            "corrupted_ad": corrupted,
            "corruption_relative_to_fd32": 0.5,
            "legacy_accepts_corruption": bool(legacy_accept),
            "strict_bound": strict_bound,
            "strict_rejects_corruption": bool(strict_reject),
        })
    return rows


def mutation_cases(canonical):
    def case(results, path="mrt_eager", dtype="float32"):
        return next(c for c in results["cases"] if c["path"] == path and c["dtype"] == dtype)

    mutations = []

    def add(name, fn):
        mutations.append((name, fn))

    add("schema", lambda r: r.__setitem__("schema", "ad-fd-harness/v1"))
    add("aggregate_false", lambda r: r.__setitem__("all_gated_pass", False))
    add("duplicate_case", lambda r: r["cases"].append(copy.deepcopy(r["cases"][0])))
    add("missing_case", lambda r: r["cases"].pop())
    add("wrong_reference", lambda r: case(r)["grad_f"].__setitem__("reference", "fd32"))
    add("ungated_state", lambda r: case(r)["grad_f"].__setitem__("gated", False))
    add("inert_tau", lambda r: case(r)["grad_tau"].__setitem__("inert", True))
    add("state_scaled_over_one", lambda r: case(r)["grad_f"].__setitem__("max_scaled_error", 1.000001))
    add("tau_scaled_over_one", lambda r: case(r)["grad_tau"].__setitem__("max_scaled_error", 1.000001))
    add("nan_metric", lambda r: case(r)["grad_tau"].__setitem__("ad_fd_max_rel", float("nan")))
    add("inf_metric", lambda r: case(r)["grad_f"].__setitem__("ad_fd_max_rel", float("inf")))
    add("wrong_path", lambda r: case(r).__setitem__("path", "not_a_path"))
    add("wrong_dtype", lambda r: case(r).__setitem__("dtype", "float16"))
    add("state_relative_over_tol", lambda r: case(r)["grad_f"].__setitem__("ad_fd_max_rel", 1.0))
    add("tau_pass_false", lambda r: case(r)["grad_tau"].__setitem__("pass", False))

    out = []
    for name, mutate in mutations:
        altered = copy.deepcopy(canonical)
        mutate(altered)
        out.append((name, altered))
    return out


def run_audit(h):
    canonical = h.run_all(GRID)
    h.validate_results(canonical)
    legacy = legacy_counterexamples(h)
    mutations = mutation_cases(canonical)
    mutation_results = []
    for name, altered in mutations:
        try:
            h.validate_results(altered)
        except ValueError as exc:
            mutation_results.append({"name": name, "rejected": True, "reason": str(exc)})
        else:
            mutation_results.append({"name": name, "rejected": False, "reason": "accepted"})

    reordered = copy.deepcopy(canonical)
    reordered["cases"] = list(reversed(reordered["cases"]))
    h.validate_results(reordered)
    controls = [
        {"name": "canonical", "accepted": True},
        {"name": "reordered_cases", "accepted": True},
    ]
    fp32 = [c for c in canonical["cases"] if c["dtype"] == "float32"]
    summary = {
        "canonical_cases": len(canonical["cases"]),
        "canonical_all_gated_pass": canonical["all_gated_pass"],
        "legacy_accepts_50pct_count": sum(r["legacy_accepts_corruption"] for r in legacy),
        "strict_rejects_50pct_count": sum(r["strict_rejects_corruption"] for r in legacy),
        "legacy_min_max_accept_relative_error": min(r["legacy_max_accept_relative_error"] for r in legacy),
        "legacy_max_max_accept_relative_error": max(r["legacy_max_accept_relative_error"] for r in legacy),
        "ad32_fd64_max_relative_error": max(c["grad_tau"]["ad_fd_max_rel"] for c in fp32),
        "fd32_fd64_max_relative_error": max(c["grad_tau"]["fd_same_dtype_fd64_max_rel"] for c in fp32),
        "mutations_total": len(mutation_results),
        "mutations_rejected": sum(r["rejected"] for r in mutation_results),
        "legal_controls_total": len(controls),
        "legal_controls_accepted": sum(r["accepted"] for r in controls),
    }
    ok = (
        summary["canonical_all_gated_pass"]
        and summary["legacy_accepts_50pct_count"] == len(h.PATHS)
        and summary["strict_rejects_50pct_count"] == len(h.PATHS)
        and summary["mutations_rejected"] == summary["mutations_total"]
        and summary["legal_controls_accepted"] == summary["legal_controls_total"]
        and all(math.isfinite(v) for v in (
            summary["legacy_min_max_accept_relative_error"],
            summary["legacy_max_max_accept_relative_error"],
            summary["ad32_fd64_max_relative_error"],
            summary["fd32_fd64_max_relative_error"],
        ))
    )
    return {
        "schema": "ad-fd-harness-adversarial-audit/v1",
        "task_key": TASK_KEY,
        "grid": list(GRID),
        "summary": summary,
        "ok": bool(ok),
        "canonical": canonical,
        "legacy_counterexamples": legacy,
        "mutations": mutation_results,
        "legal_controls": controls,
    }


def _display_path(path):
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return path.name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="return nonzero unless every audit gate holds")
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / TASK_KEY / f"{TASK_KEY}_results.json")
    args = parser.parse_args(argv)
    h = load_harness()
    audit = run_audit(h)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": audit["ok"], "output": _display_path(args.output), **audit["summary"]}, indent=2))
    if args.check and not audit["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
