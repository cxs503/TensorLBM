"""Geometric parameter sensitivity analysis for SUBOFF bare-hull drag (T09).

Runs AD/FD cross-validation for 7 hull parameters and checks relative error ≤5%.
"""

from __future__ import annotations

import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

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
    orig_tensor = getattr(geom.params, param_name)
    _unused_orig_val = orig_tensor.item()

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


@pytest.mark.parametrize("L", [12.0])
@pytest.mark.parametrize("n_steps", [50])
@pytest.mark.parametrize("eps_fd", [1e-4])
def test_suboff_ad_fd_sensitivity(L: float, n_steps: int, eps_fd: float) -> None:
    """Run AD and FD sensitivity analysis and check relative error ≤5%."""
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
        checkpoint=False,
    )

    geom = SuboffAdGeometry(cfg.grid, mults={}, device="cpu", dtype=torch.float64)

    # Baseline run
    run_base = suboff_bare_hull_rollout(geom, cfg)
    loss_base = suboff_drag_loss(run_base, cfg)
    cd_base = loss_base.item()

    # AD Gradients
    loss_base.backward()
    ad_grads = {}
    for name in DIFF_PARAM_NAMES:
        grad_val = (
            float(getattr(geom.params, name).grad)
            if getattr(geom.params, name).grad is not None
            else 0.0
        )
        ad_grads[name] = grad_val

    # FD Gradients
    fd_grads = {}
    for name in DIFF_PARAM_NAMES:
        fd_grad = compute_fd_gradient(cfg, geom, name, eps_fd)
        fd_grads[name] = fd_grad

    # Comparison
    relative_errors = {}
    for name in DIFF_PARAM_NAMES:
        ad_g = ad_grads[name]
        fd_g = fd_grads[name]
        if abs(fd_g) > 1e-10:
            rel_err = abs(ad_g - fd_g) / abs(fd_g)
        else:
            rel_err = abs(ad_g - fd_g) if abs(ad_g) > 1e-10 else 0.0
        relative_errors[name] = rel_err

    # Check relative error ≤5%
    max_rel_err = max(relative_errors.values())
    assert max_rel_err <= 0.05, f"Max relative error {max_rel_err:.6e} exceeds 5%"

    # Save results
    results = {
        "L": L,
        "n_steps": n_steps,
        "cd_base": cd_base,
        "eps_fd": eps_fd,
        "ad_grads": ad_grads,
        "fd_grads": fd_grads,
        "relative_errors": relative_errors,
        "sensitivity_ranking_ad": sorted(
            DIFF_PARAM_NAMES, key=lambda k: abs(ad_grads[k]), reverse=True
        ),
        "sensitivity_ranking_fd": sorted(
            DIFF_PARAM_NAMES, key=lambda k: abs(fd_grads[k]), reverse=True
        ),
    }

    out_path = "docs/evidence/ad_opt1/m37883_sensitivity.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # Site gate check
    sys.path.insert(0, "/root/tp-agent")
    import site_gate as sg

    for fname in [out_path]:
        if os.path.exists(fname):
            assert sg.scan_strict(open(fname, encoding="utf-8").read()) == []


if __name__ == "__main__":
    test_suboff_ad_fd_sensitivity(12.0, 50, 1e-4)
    print("PASS")
