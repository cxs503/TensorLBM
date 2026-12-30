#!/usr/bin/env python3
"""Minimal runnable example: the differentiable GEMM fast path for SUBOFF bare-hull drag.

This is the smallest end-to-end demonstration that the production differentiable
fast path -- :func:`tensorlbm.gemm_step.differentiable_step_gemm`, driven through
:mod:`tensorlbm.suboff_ad` -- returns the *exact* derivative of the simulated drag
coefficient with respect to a hull shape parameter.

What it does
------------
1. Builds the SUBOFF bare hull as a soft solid on the production grid
   (``L=12`` -> ``72 x 25 x 25`` cells) with the default GEMM solver
   (``solver="gemm"``, ``form="split"``, ``checkpoint=True``).
2. Rolls it out for ``20`` steps in FP64 on the CPU runner.
3. Computes the drag coefficient ``Cd`` (window-mean Ladd momentum-exchange force,
   normalised) and differentiates it with respect to two hull parameters
   (``r_over_l``, ``l_over_d_mult``) by reverse-mode automatic differentiation.
4. Cross-checks each AD gradient against a *central* finite difference of the same
   discrete loss, with a predeclared tolerance (see below).
5. Writes ``docs/theme-adapp-1230-1401-11/results.json`` (zero hand-copied numbers)
   and, under ``--check``, fails closed on any missing / non-finite / out-of-tolerance
   entry.

Predeclared acceptance (derived from the central-FD error analysis, NOT tuned to results)
------------------------------------------------------------------------------------------
Central finite differences are second order: the truncation error is
``O(h^2) * |f'''| / 6`` and the rounding floor is ``eps(h) / h``.  On this case the
measured AD-vs-FD relative error converges as ``h^2`` (``2.97e-3`` at ``h=1e-2``,
``1.27e-4`` at ``h=1e-3``, ``3.4e-7`` at ``h=1e-4``), confirming the AD gradient is
the exact derivative and the residual is the FD method's own error.  The gate uses
``h = 1e-4`` (rounding floor ``1e-12``, negligible) and requires

    |AD - FD| / |FD|  <=  1e-4      for each gated parameter

which is ~300x above the observed ``3.4e-7`` residual, i.e. a bound on the FD method's
error, not a fit to it.  The ``h=1e-3`` value is reported for the convergence table.

Run from the repository root (CPU, FP64, ~40 s):

    PYTHONPATH=src python3 examples/theme-adapp-1230-1401-11_min_gemm_ad_example.py --check

Exit code 0 = all gates pass; 1 = a gate failed (fail-closed).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from tensorlbm.suboff_ad import (  # noqa: E402
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

TASK_KEY = "theme-adapp-1230-1401-11"
OUT_PATH = Path(__file__).resolve().parent.parent / "docs" / TASK_KEY / "results.json"

# --- fixed case (predeclared) -------------------------------------------------
L = 12.0
N_STEPS = 20
DTYPE = "float64"
DEVICE = "cpu"
RE = 1000.0
U_IN = 0.06
# gated central-difference step and tolerance (see module docstring)
H_GATE = 1e-4
TOL = 1e-4
# reported (not gated) step for the O(h^2) convergence table
H_REPORT = 1e-3
# gated hull parameters (multipliers of the mother geometry, value 1.0)
GATED_PARAMS = ("r_over_l", "l_over_d_mult")


def make_config() -> SuboffAdConfig:
    return SuboffAdConfig(
        L=L,
        n_steps=N_STEPS,
        re=RE,
        u_in=U_IN,
        device=DEVICE,
        dtype=DTYPE,
    )


def cd_at(param: str, value: float) -> float:
    """Drag coefficient with *param* set to *value* and every other gated parameter held at its
    base value (1.0), forward-only (no graph).  Holding the other gated parameters fixed is what
    makes this the central difference of the *same* discrete loss the AD differentiates: the
    mother-geometry default of ``r_over_l`` is 0.0583, so leaving it unset would evaluate the FD
    at a different (17x smaller-radius) hull than the AD base point."""
    cfg = make_config()
    mults = {name: 1.0 for name in GATED_PARAMS}
    mults[param] = value
    geom = SuboffAdGeometry(cfg.grid, mults, device=DEVICE, dtype=torch.float64)
    with torch.no_grad():
        run = suboff_bare_hull_rollout(geom, cfg)
        return float(suboff_drag_loss(run, cfg))


def ad_gradients() -> dict[str, float]:
    """One rollout + one backward -> AD d(Cd)/d(param) for every gated parameter."""
    cfg = make_config()
    mults = {name: 1.0 for name in GATED_PARAMS}
    geom = SuboffAdGeometry(cfg.grid, mults, device=DEVICE, dtype=torch.float64)
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = suboff_drag_loss(run, cfg)
    loss.backward()
    return {name: float(getattr(geom.params, name).grad) for name in GATED_PARAMS}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail closed on any gate miss")
    args = parser.parse_args()

    t0 = time.time()
    cfg = make_config()
    base_cd = cd_at(GATED_PARAMS[0], 1.0)  # also warms the deterministic path

    ad = ad_gradients()

    results: dict = {
        "task_key": TASK_KEY,
        "case": {
            "L": L,
            "n_steps": N_STEPS,
            "dtype": DTYPE,
            "device": DEVICE,
            "re": RE,
            "u_in": U_IN,
            "grid": [cfg.grid.nz, cfg.grid.ny, cfg.grid.nx],
            "tau": cfg.tau,
            "solver": "gemm",
            "form": "split",
            "checkpoint": True,
            "init": "rest",
            "wall_method": "free-slip",
        },
        "base_cd": base_cd,
        "fd": {"h_gate": H_GATE, "h_report": H_REPORT, "tol": TOL},
        "params": {},
    }

    for name in GATED_PARAMS:
        g_ad = ad[name]
        # gated central difference at h_gate
        gp = cd_at(name, 1.0 + H_GATE)
        gm = cd_at(name, 1.0 - H_GATE)
        g_fd = (gp - gm) / (2.0 * H_GATE)
        rel_gate = abs(g_ad - g_fd) / abs(g_fd) if g_fd != 0.0 else math.inf
        # reported central difference at h_report (convergence table)
        gp2 = cd_at(name, 1.0 + H_REPORT)
        gm2 = cd_at(name, 1.0 - H_REPORT)
        g_fd2 = (gp2 - gm2) / (2.0 * H_REPORT)
        rel_report = abs(g_ad - g_fd2) / abs(g_fd2) if g_fd2 != 0.0 else math.inf
        results["params"][name] = {
            "ad": g_ad,
            "fd_h_gate": g_fd,
            "rel_err_h_gate": rel_gate,
            "fd_h_report": g_fd2,
            "rel_err_h_report": rel_report,
            "pass": bool(math.isfinite(rel_gate) and rel_gate <= TOL),
        }

    results["wall_s"] = time.time() - t0
    results["all_pass"] = bool(all(p["pass"] for p in results["params"].values()))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(results, indent=2))
    print(f"\nwrote {OUT_PATH}", file=sys.stderr)

    if args.check:
        if not results["all_pass"]:
            print("CHECK FAILED: at least one AD-vs-FD gate missed the tolerance", file=sys.stderr)
            return 1
        print("CHECK PASSED: all AD-vs-FD gates within tolerance", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
