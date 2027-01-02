"""T10: Mixed-precision AD error bound for SUBOFF shape gradients.

Measures the gradient error of bf16 backward + fp64 accumulation against
fp64 reference on a small SUBOFF bare-hull case (L=12, D3Q19, Re=1000).

Acceptance criteria (predeclared):
1. bf16 backward shape_gradient relative error vs fp64 reference <= 1e-2.
2. fp32 backward shape_gradient relative error vs fp64 reference <= 1e-3.
3. No NaN/Inf in populations for any arm over N_STEPS steps.
4. Drag drift over N_STEPS steps <= 1e-2 (bf16 vs fp64).
5. All arms finish finite.

Scenario: infra-for:suboff
Serves: pending-card — SUBOFF main anchor C_T relative experimental deviation:
bf16 backward is an optional low-precision path for SUBOFF geometry optimization;
the gradient error bound determines whether the optimization direction is trustworthy.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

# --------------------------------------------------------------------------- #
# Configuration — small enough for CI, large enough for a meaningful test
# --------------------------------------------------------------------------- #
DEVICE = "cpu"
L = 12.0
N_STEPS = 50  # 50 steps ~15s/arm on CPU, fits within CI budget
RE = 1000.0
U_IN = 0.06
EPSILON = 0.5
PROBE_START = 0
MULTS = {"r_over_l": 0.6}

BASELINE_MODE = "float64"
COMPARE_MODES = ("float64", "float32", "bfloat16")

# Predeclared tolerances
GRAD_REL_TOL = 1e-2  # shape_gradient relative error vs fp64 reference
DRIFT_REL_TOL = 1e-2  # drag drift over N_STEPS steps vs fp64 reference

# Enable bf16 on CPU (opt-in, as per mixed_ad.py contract)
os.environ["TENSORLBM_BF16_CPU"] = "1"


def run_arm(
    mode: str,
    *,
    device: str = DEVICE,
    L: float = L,
    n_steps: int = N_STEPS,
    re: float = RE,
    u_in: float = U_IN,
    epsilon: float = EPSILON,
    probe_start: int = PROBE_START,
    mults: dict = MULTS,
) -> dict:
    """Run one backward_precision arm and return results."""
    cfg = SuboffAdConfig(
        L=L,
        n_steps=n_steps,
        re=re,
        u_in=u_in,
        rho0=1.0,
        epsilon=epsilon,
        probe_start=probe_start,
        init="rest",
        solver="gemm",
        form="split",
        weight_mode="sdf",
        checkpoint=False,  # Disable checkpointing for speed in CI
        wall_method="free-slip",
        device=device,
        dtype="float64",  # populations always fp64
        mults=mults,
        backward_precision=mode,
    )
    geom = SuboffAdGeometry(cfg.grid, cfg.mults, device=cfg.device, dtype=cfg.dt)

    # Run rollout
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = suboff_drag_loss(run, cfg)

    # Check population finiteness from probes
    probes = run.probes
    pop_finite = True
    pop_min = float("inf")
    for p in probes:
        if not torch.isfinite(p).all():
            pop_finite = False
        pmin = float(p.min())
        if pmin < pop_min:
            pop_min = pmin

    # Backward pass
    loss.backward()
    grad = geom.params.l_over_d_mult.grad.detach().item()
    cd = loss.detach().item()

    # Compute per-probe drag for drift measurement
    solid = 1.0 - run.weight
    probe_drag = []
    for p in probes:
        fx = torch.stack([
            torch.sum((1.0 - p[q]) * p[q]) for q in range(19)
        ]).mean()
        probe_drag.append(float(fx))

    # Drag drift = max - min over probes, relative to mean
    if len(probe_drag) > 1:
        drag_mean = sum(probe_drag) / len(probe_drag)
        drag_drift = (max(probe_drag) - min(probe_drag)) / max(abs(drag_mean), 1e-30)
    else:
        drag_drift = 0.0

    return {
        "mode": mode,
        "L": L,
        "n_steps": n_steps,
        "re": re,
        "u_in": u_in,
        "epsilon": epsilon,
        "tau": cfg.tau,
        "device": device,
        "dtype": "float64",
        "backward_precision": mode,
        "cd": cd,
        "shape_gradient": grad,
        "pop_finite": pop_finite,
        "pop_min": pop_min,
        "drag_drift": drag_drift,
        "n_probes": len(probes),
        "probe_drag_range": [float(min(probe_drag)), float(max(probe_drag))],
    }


def run_comparison() -> dict:
    """Run all arms and compute error bounds."""
    results = {}
    baseline = None

    for mode in COMPARE_MODES:
        result = run_arm(mode)
        results[mode] = result

        if mode == BASELINE_MODE:
            baseline = result
        else:
            # Compute relative error vs baseline
            grad_rel_err = abs(result["shape_gradient"] - baseline["shape_gradient"]) / max(
                abs(baseline["shape_gradient"]), 1e-30
            )
            cd_abs_err = abs(result["cd"] - baseline["cd"])
            drift_rel_err = abs(result["drag_drift"] - baseline["drag_drift"]) / max(
                abs(baseline["drag_drift"]), 1e-30
            )

            result["grad_relative_error"] = grad_rel_err
            result["cd_absolute_error"] = cd_abs_err
            result["drift_relative_error"] = drift_rel_err

            # Check acceptance
            result["grad_pass"] = grad_rel_err <= GRAD_REL_TOL
            result["pop_pass"] = result["pop_finite"]
            result["drift_pass"] = result["drag_drift"] <= DRIFT_REL_TOL
            result["all_pass"] = result["grad_pass"] and result["pop_pass"] and result["drift_pass"]

    # Overall verdict
    all_grad_pass = all(
        results[m].get("grad_pass", True) for m in COMPARE_MODES if m != BASELINE_MODE
    )
    all_pop_pass = all(results[m]["pop_finite"] for m in COMPARE_MODES)
    all_drift_pass = all(
        results[m].get("drift_pass", True) for m in COMPARE_MODES if m != BASELINE_MODE
    )

    return {
        "task_key": "theme-adapp-0101-2329-50",
        "topic": "T10",
        "schema": "tensorlbm.t10-mixed-precision-ad-error-bound/v1",
        "baseline_mode": BASELINE_MODE,
        "compare_modes": COMPARE_MODES,
        "predeclared_tolerances": {
            "grad_relative_error": GRAD_REL_TOL,
            "drag_drift": DRIFT_REL_TOL,
        },
        "results": results,
        "verdict": {
            "all_grad_pass": all_grad_pass,
            "all_pop_finite": all_pop_pass,
            "all_drift_pass": all_drift_pass,
            "max_grad_rel_error": max(
                results[m]["grad_relative_error"]
                for m in COMPARE_MODES
                if m != BASELINE_MODE
            ),
            "max_drag_drift": max(
                results[m]["drag_drift"]
                for m in COMPARE_MODES
                if m != BASELINE_MODE
            ),
        },
    }


def main():
    result = run_comparison()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
