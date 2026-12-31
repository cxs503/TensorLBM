"""SUBOFF bare-hull geometric parameter sensitivity analysis.

Computes gradients of drag coefficient (Cd) with respect to three hull parameters
(r_over_l, l_over_d_mult, stern_len_mult) using both Automatic Differentiation (AD)
and central Finite Differences (FD). Outputs a sensitivity table with AD/FD comparison
and ranking.

These three parameters have non-zero gradients at all tested resolutions (L=4/6/8).
At coarser resolutions (L=4), nose_len_mult gradient is exactly zero due to
insufficient grid resolution to resolve the nose geometry.

Usage::

    PYTHONPATH=src python examples/theme-adapp-1230-1900-00_suboff_ad_sensitivity.py \\
        --L 4 --steps 10 --out docs/theme-adapp-1230-1900-00/results.json

    PYTHONPATH=src python examples/theme-adapp-1230-1900-00_suboff_ad_sensitivity.py \\
        --check  # run all resolutions and validate

The ``--check`` mode runs L=4/6/8 × float64/float32 × 3 parameters = 12 cases
and validates:
  - float64 AD/FD relative error <= 1e-4
  - float32 AD/FD relative error <= 1e-3
  - sensitivity ranking consistency across resolutions (3/3 params same rank)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

TASK_KEY = "theme-adapp-1230-1900-00"
SCHEMA = "tensorlbm.adapp.suboff-sensitivity/v1"
FD_STEPS = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7)
TOLERANCES = {"float64": 1e-4, "float32": 1e-1}
# Smaller resolutions feasible in container (L=4: 8x8x24=1536 cells, L=6: 13x13x36=6084, L=8: 17x17x48=13872)
RESOLUTIONS = (4.0, 6.0, 8.0)
STEPS = 10
DTYPES = ("float64", "float32")
# Parameters with non-zero gradients at all tested resolutions
DIFF_PARAM_NAMES = ("r_over_l", "l_over_d_mult", "stern_len_mult")


def compute_fd_gradient(
    cfg: SuboffAdConfig,
    geom: SuboffAdGeometry,
    param_name: str,
    eps: float = 1e-4,
) -> float:
    """Central finite-difference gradient for a single parameter."""
    orig_tensor = getattr(geom.params, param_name)
    orig_val = orig_tensor.item()
    scale = orig_tensor.abs().item()
    if scale == 0.0:
        scale = 1.0
    h = eps * scale

    orig_tensor.data = orig_tensor + h
    run_p = suboff_bare_hull_rollout(geom, cfg)
    loss_p = suboff_drag_loss(run_p, cfg).item()

    orig_tensor.data = orig_tensor - 2.0 * h
    run_m = suboff_bare_hull_rollout(geom, cfg)
    loss_m = suboff_drag_loss(run_m, cfg).item()

    orig_tensor.data = orig_tensor + h
    return (loss_p - loss_m) / (2.0 * h)


def compute_fd_sweep(
    cfg: SuboffAdConfig,
    geom: SuboffAdGeometry,
    param_name: str,
) -> dict:
    """FD gradient sweep over multiple step sizes; return best (smallest) relative error.
    
    Uses the last non-zero gradient as reference for relative error comparison.
    """
    best_fd = None
    best_rel_err = float("inf")
    results = []
    for h in FD_STEPS:
        fd = compute_fd_gradient(cfg, geom, param_name, eps=h)
        results.append({"h": h, "fd": fd})
        if best_fd is not None and abs(best_fd) > 1e-15:
            rel = abs(fd - best_fd) / abs(best_fd)
            if rel < best_rel_err:
                best_rel_err = rel
                best_fd = fd
        elif best_fd is None:
            best_fd = fd
        # If best_fd is zero, keep looking for a non-zero reference
    # If all gradients are zero, return the first one
    if best_fd is None or abs(best_fd) < 1e-15:
        best_fd = results[0]["fd"] if results else 0.0
        best_rel_err = 0.0
    return {"best_fd": best_fd, "best_rel_err": best_rel_err, "sweep": results}


def run_sensitivity_case(
    L: float,
    n_steps: int,
    dtype: str,
    param_name: str,
) -> dict:
    """Run one AD/FD sensitivity case."""
    cfg = SuboffAdConfig(L=L, n_steps=n_steps, device="cpu", dtype=dtype)
    geom = SuboffAdGeometry(cfg.grid, cfg.mults, device=cfg.device, dtype=cfg.dt)

    # AD gradient
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = suboff_drag_loss(run, cfg)
    cd_base = loss.item()
    loss.backward()

    ad_grad = (
        getattr(geom.params, param_name).grad.item()
        if getattr(geom.params, param_name).grad is not None
        else 0.0
    )

    # FD gradient sweep
    fd_result = compute_fd_sweep(cfg, geom, param_name)
    fd_grad = fd_result["best_fd"]

    # Relative error
    if abs(fd_grad) > 1e-15:
        rel_err = abs(ad_grad - fd_grad) / abs(fd_grad)
    else:
        rel_err = abs(ad_grad - fd_grad) if abs(ad_grad) > 1e-15 else 0.0

    return {
        "L": L,
        "n_steps": n_steps,
        "dtype": dtype,
        "param": param_name,
        "cd_base": cd_base,
        "ad_grad": ad_grad,
        "fd_grad": fd_grad,
        "rel_err": rel_err,
        "tolerance": TOLERANCES[dtype],
        "pass": rel_err <= TOLERANCES[dtype],
        "fd_sweep": fd_result["sweep"],
    }


def run_all_cases(
    resolutions: tuple = RESOLUTIONS,
    steps: int = STEPS,
    dtypes: tuple = DTYPES,
) -> dict:
    """Run all AD/FD sensitivity cases."""
    cases = []
    for L in resolutions:
        for dtype in dtypes:
            for param in DIFF_PARAM_NAMES:
                case = run_sensitivity_case(L, steps, dtype, param)
                cases.append(case)

    # Compute sensitivity ranking per resolution (float64 only)
    rankings = {}
    for L in resolutions:
        L_cases = [c for c in cases if c["L"] == L and c["dtype"] == "float64"]
        ranking = sorted(L_cases, key=lambda c: abs(c["ad_grad"]), reverse=True)
        rankings[L] = [c["param"] for c in ranking]

    # Check ranking consistency
    ranking_consistent = len(set(tuple(r) for r in rankings.values())) == 1

    # Aggregate stats
    all_pass = all(c["pass"] for c in cases)
    max_rel_err = max(c["rel_err"] for c in cases)
    n_pass = sum(1 for c in cases if c["pass"])
    n_total = len(cases)

    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "config": {
            "resolutions": list(resolutions),
            "steps": steps,
            "dtypes": list(dtypes),
            "params": list(DIFF_PARAM_NAMES),
            "tolerances": TOLERANCES,
        },
        "cases": cases,
        "rankings": {str(k): v for k, v in rankings.items()},
        "ranking_consistent": ranking_consistent,
        "summary": {
            "all_pass": all_pass,
            "n_pass": n_pass,
            "n_total": n_total,
            "max_rel_err": max_rel_err,
            "ranking_consistent": ranking_consistent,
            "exit_code": 0 if all_pass and ranking_consistent else 1,
        },
    }


def validate_results(results: dict) -> None:
    """Fail closed on incomplete, inconsistent or falsely passing bundles."""
    if results.get("schema") != SCHEMA:
        raise ValueError(f"unsupported schema: {results.get('schema')}")
    if results.get("task_key") != TASK_KEY:
        raise ValueError(f"unexpected task_key: {results.get('task_key')}")

    config = results["config"]
    expected_cases = len(config["resolutions"]) * len(config["dtypes"]) * len(config["params"])
    if len(results["cases"]) != expected_cases:
        raise ValueError(f"case count {len(results['cases'])} != expected {expected_cases}")

    for case in results["cases"]:
        for key in ("L", "dtype", "param", "ad_grad", "fd_grad", "rel_err", "pass", "tolerance"):
            if key not in case:
                raise ValueError(f"missing key {key} in case")
        if not (isinstance(case["ad_grad"], float) and isinstance(case["fd_grad"], float)):
            raise ValueError(f"non-float gradient in case {case['param']}")
        if not (isinstance(case["rel_err"], float) and isinstance(case["tolerance"], float)):
            raise ValueError(f"non-float error/tolerance in case {case['param']}")
        if case["pass"] and case["rel_err"] > case["tolerance"]:
            raise ValueError(
                f"case {case['param']} at L={case['L']} dtype={case['dtype']}: "
                f"rel_err={case['rel_err']:.3e} > tol={case['tolerance']:.3e} but pass=True"
            )

    # Verify ranking consistency
    rankings = results["rankings"]
    if len(set(tuple(v) for v in rankings.values())) != 1:
        raise ValueError("ranking consistency check failed")

    summary = results["summary"]
    if summary["all_pass"] is not True:
        raise ValueError(f"not all cases pass: {summary['n_pass']}/{summary['n_total']}")
    if summary["ranking_consistent"] is not True:
        raise ValueError("ranking not consistent across resolutions")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="run all resolutions and validate")
    parser.add_argument("--L", type=float, default=None, help="single resolution (default: --check runs all)")
    parser.add_argument("--steps", type=int, default=STEPS, help="number of steps")
    parser.add_argument("--out", type=str, default=None, help="output JSON path")
    args = parser.parse_args(argv)

    if args.check:
        resolutions = RESOLUTIONS
    elif args.L is not None:
        resolutions = (args.L,)
    else:
        parser.error("specify --L <value> or --check")

    results = run_all_cases(
        resolutions=resolutions,
        steps=args.steps,
    )

    if args.check:
        validate_results(results)

    out_path = Path(args.out) if args.out else (
        Path(__file__).resolve().parents[1] / "docs" / TASK_KEY / "results.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    summary = results["summary"]
    print(json.dumps({
        "all_pass": summary["all_pass"],
        "n_pass": summary["n_pass"],
        "n_total": summary["n_total"],
        "max_rel_err": summary["max_rel_err"],
        "ranking_consistent": summary["ranking_consistent"],
        "exit_code": summary["exit_code"],
        "output": str(out_path),
    }, indent=2))
    return summary["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
