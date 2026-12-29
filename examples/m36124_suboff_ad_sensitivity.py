"""Geometric parameter sensitivity analysis for SUBOFF bare-hull drag.

Computes gradients of drag coefficient (Cd) with respect to four hull parameters
(r_over_l, l_over_d_mult, nose_len_mult, stern_len_mult) using both Automatic
Differentiation (AD) and Finite Differences (FD). Outputs a sensitivity table
with AD/FD comparison.

Usage:
    PYTHONPATH=src python examples/m36124_suboff_ad_sensitivity.py \
        --L 12 --steps 50 --out docs/evidence/ad_opt1/m36124_sensitivity.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)


def compute_fd_gradient(
    cfg: SuboffAdConfig,
    geom: SuboffAdGeometry,
    param_name: str,
    eps: float = 1e-4,
) -> float:
    """Compute finite-difference gradient for a single parameter."""
    # Save original value
    orig_tensor = getattr(geom.params, param_name)
    orig_val = orig_tensor.item()

    # Forward perturbation
    orig_tensor.data = orig_tensor + eps
    run_p = suboff_bare_hull_rollout(geom, cfg)
    loss_p = suboff_drag_loss(run_p, cfg).item()

    # Backward perturbation
    orig_tensor.data = orig_tensor - 2.0 * eps
    run_m = suboff_bare_hull_rollout(geom, cfg)
    loss_m = suboff_drag_loss(run_m, cfg).item()

    # Restore original value
    orig_tensor.data = orig_tensor + eps

    # Central difference
    fd_grad = (loss_p - loss_m) / (2.0 * eps)
    return fd_grad


def run_sensitivity_analysis(
    L: float = 12.0,
    n_steps: int = 50,
    eps_fd: float = 1e-4,
    out_path: str = "",
) -> dict:
    """Run AD and FD sensitivity analysis."""
    print(f"Starting sensitivity analysis: L={L}, steps={n_steps}", flush=True)

    # Configuration
    cfg = SuboffAdConfig(
        L=L,
        n_steps=n_steps,
        re=1000.0,
        u_in=0.06,
        rho0=1.0,
        epsilon=0.5,
        device="cpu",
        dtype="float64",
        solver="gemm",
        init="rest",
        weight_mode="sdf",
        checkpoint=False,  # Disable checkpoint for small grid to save memory
    )

    # Baseline geometry
    geom = SuboffAdGeometry(cfg.grid, mults={}, device="cpu", dtype=torch.float64)

    # Baseline run
    print("Running baseline...", flush=True)
    run_base = suboff_bare_hull_rollout(geom, cfg)
    loss_base = suboff_drag_loss(run_base, cfg)
    cd_base = loss_base.item()
    print(f"Baseline Cd: {cd_base:.6f}", flush=True)

    # AD Gradients
    print("Computing AD gradients...", flush=True)
    loss_base.backward()
    ad_grads = {}
    for name in DIFF_PARAM_NAMES:
        grad_val = (
            float(getattr(geom.params, name).grad)
            if getattr(geom.params, name).grad is not None
            else 0.0
        )
        ad_grads[name] = grad_val
        print(f"  AD grad {name}: {grad_val:.6e}", flush=True)

    # FD Gradients
    print("Computing FD gradients...", flush=True)
    fd_grads = {}
    for name in DIFF_PARAM_NAMES:
        fd_grad = compute_fd_gradient(cfg, geom, name, eps_fd)
        fd_grads[name] = fd_grad
        print(f"  FD grad {name}: {fd_grad:.6e}", flush=True)

    # Comparison
    results = {
        "L": L,
        "n_steps": n_steps,
        "cd_base": cd_base,
        "eps_fd": eps_fd,
        "ad_grads": ad_grads,
        "fd_grads": fd_grads,
        "relative_errors": {},
        "sensitivity_ranking_ad": [],
        "sensitivity_ranking_fd": [],
    }

    for name in DIFF_PARAM_NAMES:
        ad_g = ad_grads[name]
        fd_g = fd_grads[name]
        if abs(fd_g) > 1e-10:
            rel_err = abs(ad_g - fd_g) / abs(fd_g)
        else:
            rel_err = abs(ad_g - fd_g) if abs(ad_g) > 1e-10 else 0.0
        results["relative_errors"][name] = rel_err
        print(f"  Rel error {name}: {rel_err:.6e}", flush=True)

    # Ranking by absolute sensitivity
    results["sensitivity_ranking_ad"] = sorted(
        DIFF_PARAM_NAMES, key=lambda k: abs(ad_grads[k]), reverse=True
    )
    results["sensitivity_ranking_fd"] = sorted(
        DIFF_PARAM_NAMES, key=lambda k: abs(fd_grads[k]), reverse=True
    )

    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {out_path}", flush=True)

    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=float, default=12.0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--eps-fd", type=float, default=1e-4)
    ap.add_argument("--out", type=str, default="docs/evidence/ad_opt1/m36124_sensitivity.json")
    args = ap.parse_args()

    results = run_sensitivity_analysis(
        L=args.L,
        n_steps=args.steps,
        eps_fd=args.eps_fd,
        out_path=args.out,
    )

    # Print summary
    print("\n=== Sensitivity Ranking (AD) ===")
    for i, name in enumerate(results["sensitivity_ranking_ad"]):
        print(f"  {i + 1}. {name}: {results['ad_grads'][name]:.6e}")

    print("\n=== AD vs FD Relative Errors ===")
    max_err = 0.0
    for name, err in results["relative_errors"].items():
        print(f"  {name}: {err:.6e}")
        max_err = max(max_err, err)

    print(f"\nMax relative error: {max_err:.6e}")
    if max_err < 0.05:
        print("PASS: All relative errors < 5%")
    else:
        print("FAIL: Some relative errors >= 5%")
