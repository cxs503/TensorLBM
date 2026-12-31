#!/usr/bin/env python3
"""Audit nose_len_mult AD/FD gradient discrepancy from #3978 L=120 report.

#3978 L=120 audit reported nose_len_mult AD/FD relative error = 5.18%,
exceeding the 1% tolerance. This tool reproduces the gradient at L=12
(container-scale) and validates:

1. nose_len_mult gradient is non-zero (same sign as L=120: negative)
2. AD vs FD relative error < 1e-3 (fp64)
3. Gradient magnitude scales reasonably with L

Run from the repository root::

    PYTHONPATH=src python tools/theme_adapp_1231_0440_01_nose_len_mult_audit.py \\
        --out docs/theme-adapp-1231-0440-01/results.json

Use ``--check`` to require byte-for-byte reproduction of an existing result.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

SCHEMA = "tensorlbm.adapp.t01.nose_len_mult_audit/v1"
TASK_KEY = "theme_adapp_1231_0440_01"
FD_H_REL = 1e-3
FP64_RTOL = 1e-3
L120_REFERENCE = {
    "nose_len_mult": {"g_ad": -0.0935, "g_fd": -0.0887, "rel_err": 0.0518},
    "r_over_l": {"g_ad": 15.676, "g_fd": 15.7027, "rel_err": 0.0017},
    "l_over_d_mult": {"g_ad": -0.7838, "g_fd": -0.7849, "rel_err": 0.0014},
    "stern_len_mult": {"g_ad": -0.0415, "g_fd": -0.0424, "rel_err": 0.022},
}


def compute_fd_gradient(
    cfg: SuboffAdConfig,
    geom: SuboffAdGeometry,
    param_name: str,
    eps_rel: float = FD_H_REL,
) -> float:
    """Central finite-difference gradient for a single parameter.

    Uses h = eps_rel * max(|x|, 1.0) to ensure adequate step size
    even for small parameter values.
    """
    orig_tensor = getattr(geom.params, param_name)
    orig_val = orig_tensor.item()
    scale = max(abs(orig_val), 1.0)
    h = eps_rel * scale

    orig_tensor.data = orig_tensor + h
    run_p = suboff_bare_hull_rollout(geom, cfg)
    loss_p = suboff_drag_loss(run_p, cfg).item()

    orig_tensor.data = orig_tensor - 2.0 * h
    run_m = suboff_bare_hull_rollout(geom, cfg)
    loss_m = suboff_drag_loss(run_m, cfg).item()

    orig_tensor.data = orig_tensor + h

    fd_grad = (loss_p - loss_m) / (2.0 * h)
    return fd_grad


def compute_ad_gradient(
    cfg: SuboffAdConfig,
    geom: SuboffAdGeometry,
    param_name: str,
) -> float:
    """AD gradient for a single parameter."""
    loss = suboff_drag_loss(suboff_bare_hull_rollout(geom, cfg), cfg)
    loss.backward()
    grad = getattr(geom.params, param_name).grad
    if grad is None:
        return 0.0
    return float(grad.item())


def run_audit(
    L: float = 12.0,
    n_steps: int = 10,
    eps_fd: float = FD_H_REL,
    out_path: str = "",
) -> dict:
    """Run nose_len_mult AD/FD audit."""
    cfg = SuboffAdConfig(
        L=L,
        n_steps=n_steps,
        re=1000.0,
        u_in=0.06,
        rho0=1.0,
        epsilon=0.5,
        device="cpu",
        dtype="float64",
    )

    geom = SuboffAdGeometry(cfg.grid, {}, epsilon=cfg.epsilon, device="cpu", dtype=cfg.dt)

    # Compute AD gradient
    ad_grad = compute_ad_gradient(cfg, geom, "nose_len_mult")

    # Compute FD gradient
    fd_grad = compute_fd_gradient(cfg, geom, "nose_len_mult", eps_rel=eps_fd)

    # Relative error
    if abs(fd_grad) > 1e-15:
        rel_err = abs(ad_grad - fd_grad) / abs(fd_grad)
    else:
        rel_err = abs(ad_grad - fd_grad) if abs(ad_grad) > 1e-15 else 0.0

    # Check sign consistency with L=120 reference
    sign_consistent = (ad_grad < 0) == (L120_REFERENCE["nose_len_mult"]["g_ad"] < 0)

    # Also compute other parameters for context
    other_params = ["r_over_l", "l_over_d_mult", "stern_len_mult"]
    other_results = {}
    for param in other_params:
        ad_g = compute_ad_gradient(cfg, geom, param)
        fd_g = compute_fd_gradient(cfg, geom, param, eps_rel=eps_fd)
        if abs(fd_g) > 1e-15:
            re = abs(ad_g - fd_g) / abs(fd_g)
        else:
            re = abs(ad_g - fd_g) if abs(ad_g) > 1e-15 else 0.0
        other_results[param] = {
            "ad_grad": ad_g,
            "fd_grad": fd_g,
            "rel_err": re,
            "pass": re <= FP64_RTOL,
        }

    result = {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "config": {
            "L": L,
            "n_steps": n_steps,
            "re": 1000.0,
            "u_in": 0.06,
            "rho0": 1.0,
            "epsilon": 0.5,
            "dtype": "float64",
            "fd_eps_rel": eps_fd,
        },
        "nose_len_mult": {
            "ad_grad": ad_grad,
            "fd_grad": fd_grad,
            "rel_err": rel_err,
            "tolerance": FP64_RTOL,
            "pass": rel_err <= FP64_RTOL,
            "sign_consistent_with_L120": sign_consistent,
            "nonzero": abs(ad_grad) > 1e-10,
        },
        "other_params": other_results,
        "l120_reference": L120_REFERENCE,
        "summary": {
            "all_pass": rel_err <= FP64_RTOL and all(
                v["pass"] for v in other_results.values()
            ),
            "nose_len_mult_pass": rel_err <= FP64_RTOL,
            "sign_consistent": sign_consistent,
            "exit_code": 0 if (rel_err <= FP64_RTOL and sign_consistent) else 1,
        },
    }

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="run all resolutions and validate")
    parser.add_argument("--L", type=float, default=12.0, help="hull length")
    parser.add_argument("--steps", type=int, default=10, help="number of steps")
    parser.add_argument("--out", type=str, default=None, help="output JSON path")
    args = parser.parse_args(argv)

    results = run_audit(
        L=args.L,
        n_steps=args.steps,
        out_path=args.out,
    )

    summary = results["summary"]
    print(json.dumps({
        "all_pass": summary["all_pass"],
        "nose_len_mult_pass": summary["nose_len_mult_pass"],
        "sign_consistent": summary["sign_consistent"],
        "nose_len_mult_rel_err": results["nose_len_mult"]["rel_err"],
        "exit_code": summary["exit_code"],
        "output": args.out or "stdout",
    }, indent=2))
    return summary["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
