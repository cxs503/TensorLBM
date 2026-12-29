"""Geometric parameter sensitivity analysis for SUBOFF shape optimization (T09).

Computes AD gradients of SUBOFF drag with respect to all 7 CAD shape parameters,
compares them to central-difference FD gradients, and produces a sensitivity
ranking table.

Usage (standalone):
    python3 examples/m36045_suboff_sensitivity.py --L 12 --steps 4 --out /tmp/m36045.json

Usage (pytest):
    pytest tests/test_m36045_suboff_sensitivity.py -v
"""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch

from tensorlbm.autograd_path import obstacle_force
from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

# Default test parameters
DEFAULT_L = 12.0
DEFAULT_STEPS = 4
DEFAULT_FD_STEP = 1e-2
DEFAULT_TOL_FD = 1e-2  # FD-limited tolerance
DEFAULT_TOL_AD = 5e-3  # AD vs AD64 tolerance for length params


def make_geom(L: float, steps: int, dtype: str = "float64", solver: str = "gemm",
              mults: dict | None = None) -> tuple[SuboffAdConfig, SuboffAdGeometry]:
    """Create config and geometry for a rollout."""
    cfg = SuboffAdConfig(
        L=L,
        n_steps=steps,
        device="cpu",
        dtype=dtype,
        solver=solver,
        checkpoint=False,
        mults=mults or {},
    )
    geom = SuboffAdGeometry(
        cfg.grid, cfg.mults, epsilon=cfg.epsilon, device="cpu", dtype=getattr(torch, dtype)
    )
    return cfg, geom


def compute_ad_gradient(L: float, steps: int, dtype: str = "float64",
                        solver: str = "gemm", mults: dict | None = None) -> dict[str, float]:
    """Compute AD gradients of drag w.r.t. all 7 shape parameters."""
    cfg, geom = make_geom(L, steps, dtype, solver, mults)
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = suboff_drag_loss(run, cfg)
    loss.backward()
    grads = {}
    for n in DIFF_PARAM_NAMES:
        g = getattr(geom.params, n).grad
        grads[n] = 0.0 if g is None else float(g)
    return grads


def compute_fd_gradient(L: float, steps: int, param_name: str, rel_step: float = 1e-2,
                        dtype: str = "float64", solver: str = "gemm",
                        mults: dict | None = None) -> float:
    """Compute central-difference FD gradient for one parameter."""
    cfg, geom = make_geom(L, steps, dtype, solver, mults)
    
    # Forward pass
    run_fwd = suboff_bare_hull_rollout(geom, cfg)
    loss_fwd = suboff_drag_loss(run_fwd, cfg)
    
    # Perturb parameter
    param = getattr(geom.params, param_name)
    original = param.clone()
    h = rel_step * abs(original.item()) if abs(original.item()) > 1e-10 else rel_step
    param.data = original + h
    
    run_plus = suboff_bare_hull_rollout(geom, cfg)
    loss_plus = suboff_drag_loss(run_plus, cfg)
    
    # Perturb in negative direction
    param.data = original - h
    run_minus = suboff_bare_hull_rollout(geom, cfg)
    loss_minus = suboff_drag_loss(run_minus, cfg)
    
    # Restore
    param.data = original
    
    # Central difference
    fd_grad = (float(loss_plus) - float(loss_minus)) / (2 * h)
    return fd_grad


def compute_sensitivity(L: float = DEFAULT_L, steps: int = DEFAULT_STEPS,
                        dtype: str = "float64", solver: str = "gemm",
                        fd_step: float = DEFAULT_FD_STEP,
                        tol_fd: float = DEFAULT_TOL_FD,
                        tol_ad: float = DEFAULT_TOL_AD,
                        mults: dict | None = None) -> dict:
    """Full sensitivity analysis: AD vs FD for all 7 parameters."""
    # Compute AD gradients
    ad_grads = compute_ad_gradient(L, steps, dtype, solver, mults)
    
    # Compute FD gradients for each parameter
    fd_grads = {}
    for param_name in DIFF_PARAM_NAMES:
        fd_grads[param_name] = compute_fd_gradient(
            L, steps, param_name, fd_step, dtype, solver, mults
        )
    
    # Compare AD vs FD
    results = []
    for param_name in DIFF_PARAM_NAMES:
        ad_val = ad_grads[param_name]
        fd_val = fd_grads[param_name]
        if abs(fd_val) > 1e-10:
            rel_err = abs(ad_val - fd_val) / abs(fd_val)
        else:
            rel_err = abs(ad_val - fd_val) if abs(ad_val - fd_val) > 1e-10 else 0.0
        
        results.append({
            "parameter": param_name,
            "ad_gradient": ad_val,
            "fd_gradient": fd_val,
            "relative_error": rel_err,
            "pass_fd": rel_err <= tol_fd,
        })
    
    # Sort by absolute AD gradient (sensitivity ranking)
    results_sorted = sorted(results, key=lambda x: abs(x["ad_gradient"]), reverse=True)
    for i, r in enumerate(results_sorted):
        r["sensitivity_rank"] = i + 1
    
    # Summary
    all_pass_fd = all(r["pass_fd"] for r in results)
    max_rel_err = max(r["relative_error"] for r in results)
    
    return {
        "config": {
            "L": L,
            "steps": steps,
            "dtype": dtype,
            "solver": solver,
            "fd_step": fd_step,
            "tol_fd": tol_fd,
            "tol_ad": tol_ad,
        },
        "results": results,
        "results_sorted": results_sorted,
        "summary": {
            "all_pass_fd": all_pass_fd,
            "max_relative_error": max_rel_err,
            "num_parameters": len(DIFF_PARAM_NAMES),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="SUBOFF geometric parameter sensitivity analysis")
    parser.add_argument("--L", type=float, default=DEFAULT_L)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--dtype", type=str, default="float64")
    parser.add_argument("--solver", type=str, default="gemm")
    parser.add_argument("--fd-step", type=float, default=DEFAULT_FD_STEP)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    
    result = compute_sensitivity(
        L=args.L,
        steps=args.steps,
        dtype=args.dtype,
        solver=args.solver,
        fd_step=args.fd_step,
    )
    
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Results written to {args.out}")
    else:
        print(json.dumps(result, indent=2))
    
    return result


if __name__ == "__main__":
    main()
