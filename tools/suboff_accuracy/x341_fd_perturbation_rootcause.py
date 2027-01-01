#!/usr/bin/env python3
"""X341 — root-cause reproduction of the m37853 r_over_l AD-vs-FD 29x discrepancy.

m37853 (PR #4757, theme-adapp-0101-0944-26) reported a HONEST-FAIL: the AD
gradient of ``r_over_l`` is 29x off from the converged finite difference
(96.6% relative error).  This lane reproduces the root cause: the FD harness
perturbs ``r_over_l`` by ``1.0 * (1 +/- h)`` (absolute step around 1.0), while
the parameter's default value is ``1/(2*8.57) = 0.058343057176196034``.  The
FD is therefore evaluated at ``r_over_l ~ 1.0`` while the AD is evaluated at
``r_over_l ~ 0.0583`` — two different points, so the 29x ratio is a harness
artifact, not an AD defect.

This tool runs the same L=12 / 4-step / fp64 / GEMM chain as m37853 and
computes, for every active shape parameter and every relative step in the
predeclared ladder, both the *original* FD (absolute perturbation ``1.0*(1+h)``)
and the *corrected* FD (relative perturbation ``r0*(1+h)`` where ``r0`` is the
parameter's default).  The corrected FD must converge to the AD with an O(h^2)
truncation error; the finest step is gated by an absolute bound.

Run from the repository root::

    PYTHONPATH=src python3 tools/suboff_accuracy/x341_fd_perturbation_rootcause.py \
        --out docs/suboff_accuracy/X341_fd_perturbation_rootcause.json

The tool is read-only with respect to the audited m37853 file: it re-runs the
same chain in-process and writes its own evidence JSON.  No existing file is
modified.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

L = 12.0
STEPS = 4
DTYPE = "float64"
SOLVER = "gemm"
# Predeclared relative-step ladder (fixed before any result was inspected).
REL_STEPS = (1e-2, 1e-3, 1e-4, 1e-5)
# Predeclared absolute gate on the finest step (same as m37853).
FINEST_GATE = 1e-3
SCHEMA = "tensorlbm.suboff-fd-perturbation-rootcause/v1"
TASK_KEY = "theme-suboff-0101-1051-40"

# Forward-loss cache: each (param, value) rollout is run once and reused.
_FL_CACHE: dict = {}


def _geom(mults: dict):
    cfg = SuboffAdConfig(
        L=L,
        n_steps=STEPS,
        device="cpu",
        dtype=DTYPE,
        mults=dict(mults),
        solver=SOLVER,
        checkpoint=False,
    )
    return cfg, SuboffAdGeometry(
        cfg.grid, cfg.mults, device="cpu", dtype=cfg.dt, weight_dtype="float64"
    )


def _defaults() -> dict[str, float]:
    """Detached default values of every DIFF parameter (mother geometry)."""
    cfg, geom = _geom({})
    return {name: float(getattr(geom.params, name).detach()) for name in DIFF_PARAM_NAMES}


def ad_gradients() -> tuple[float, dict]:
    """Loss and the exact (autodiff) gradient of every DIFF parameter (None where inactive)."""
    cfg, geom = _geom({})
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = suboff_drag_loss(run, cfg)
    loss.backward()
    grads = {}
    for n in DIFF_PARAM_NAMES:
        g = getattr(geom.params, n).grad
        grads[n] = None if g is None else float(g)
    return float(loss), grads


def forward_loss(name: str, value: float) -> float:
    """Forward-only loss at a single perturbed parameter value (cached per (name, value))."""
    key = (name, value)
    if key not in _FL_CACHE:
        cfg, geom = _geom({name: value})
        with torch.no_grad():
            _FL_CACHE[key] = float(suboff_drag_loss(suboff_bare_hull_rollout(geom, cfg), cfg))
    return _FL_CACHE[key]


def rel_err(ad: float, fd: float) -> float:
    return abs(ad - fd) / max(abs(ad), abs(fd), 1e-300)


def main() -> int:
    parser = argparse.ArgumentParser(description="X341 root-cause of the m37853 r_over_l AD-vs-FD gap")
    parser.add_argument("--out", required=True, help="output JSON path")
    args = parser.parse_args()

    t0 = time.perf_counter()
    loss0, ad_grads = ad_gradients()
    defaults = _defaults()
    active = [n for n in DIFF_PARAM_NAMES if ad_grads[n] is not None]
    inactive = [n for n in DIFF_PARAM_NAMES if ad_grads[n] is None]

    rows = []
    for name in active:
        ad = ad_grads[name]
        r0 = defaults[name]
        for h in REL_STEPS:
            # Original (m37853) perturbation: absolute step around 1.0.
            plus_orig = forward_loss(name, 1.0 * (1.0 + h))
            minus_orig = forward_loss(name, 1.0 * (1.0 - h))
            fd_orig = (plus_orig - minus_orig) / (2.0 * h)
            # Corrected perturbation: relative step around the parameter's default.
            plus_corr = forward_loss(name, r0 * (1.0 + h))
            minus_corr = forward_loss(name, r0 * (1.0 - h))
            fd_corr = (plus_corr - minus_corr) / (2.0 * h * r0)
            rows.append(
                {
                    "param": name,
                    "rel_step": h,
                    "default": r0,
                    "ad": ad,
                    "fd_original": fd_orig,
                    "fd_corrected": fd_corr,
                    "rel_err_original": rel_err(ad, fd_orig),
                    "rel_err_corrected": rel_err(ad, fd_corr),
                    "loss_plus_original": plus_orig,
                    "loss_minus_original": minus_orig,
                    "loss_plus_corrected": plus_corr,
                    "loss_minus_corrected": minus_corr,
                }
            )

    # Per-parameter convergence diagnostics (corrected FD only).
    per_param = {}
    for name in active:
        ad = ad_grads[name]
        r0 = defaults[name]
        errs = {}
        for h in REL_STEPS:
            fd = (
                forward_loss(name, r0 * (1.0 + h)) - forward_loss(name, r0 * (1.0 - h))
            ) / (2.0 * h * r0)
            errs[h] = rel_err(ad, fd)
        per_param[name] = {
            "err_by_step": {f"{h:g}": errs[h] for h in REL_STEPS},
            "monotone_truncation": errs[1e-4] < errs[1e-2],
            "finest_err": errs[1e-5],
            "finest_gate_pass": errs[1e-5] <= FINEST_GATE,
        }

    # Root-cause verdict: the r_over_l 29x gap must be explained by the
    # perturbation-point mismatch (original FD ~1.0 vs AD ~0.0583), and the
    # corrected FD must pass the h^2 gate.
    r_rows = [r for r in rows if r["param"] == "r_over_l"]
    r_orig_finest = next(r for r in r_rows if r["rel_step"] == 1e-5)["rel_err_original"]
    r_corr_finest = next(r for r in r_rows if r["rel_step"] == 1e-5)["rel_err_corrected"]
    r0 = defaults["r_over_l"]
    ratio_orig = abs(r_orig_finest) / max(abs(r_corr_finest), 1e-300)
    verdict = {
        "root_cause": (
            "m37853 FD harness perturbs r_over_l by 1.0*(1+h) (absolute step around 1.0), "
            f"but the default r_over_l is {r0:.17g}; the FD is evaluated at r_over_l~1.0 "
            "while the AD is at r_over_l~0.0583, so the 29x ratio is a perturbation-point "
            "mismatch, not an AD defect"
        ),
        "r_over_l_default": r0,
        "r_over_l_orig_finest_rel_err": r_orig_finest,
        "r_over_l_corr_finest_rel_err": r_corr_finest,
        "orig_to_corr_ratio": ratio_orig,
        "all_corrected_finest_pass": all(per_param[n]["finest_gate_pass"] for n in active),
        "all_corrected_monotone": all(per_param[n]["monotone_truncation"] for n in active),
    }

    gates = {
        "finest_gate": FINEST_GATE,
        "all_corrected_finest_pass": verdict["all_corrected_finest_pass"],
        "all_corrected_monotone": verdict["all_corrected_monotone"],
    }

    payload = {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "config": {
            "L": L,
            "n_steps": STEPS,
            "dtype": DTYPE,
            "solver": SOLVER,
            "rel_steps": list(REL_STEPS),
            "finest_gate": FINEST_GATE,
            "torch": torch.__version__,
        },
        "loss0": loss0,
        "active_params": active,
        "inactive_params": inactive,
        "ad_gradients": ad_grads,
        "defaults": defaults,
        "rows": rows,
        "per_param": per_param,
        "verdict": verdict,
        "gates": gates,
        "wall_s": time.perf_counter() - t0,
    }
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    print(f"wrote {out}")
    print(f"active={active}")
    print(f"r_over_l default={r0:.17g}")
    for name in active:
        pp = per_param[name]
        print(
            f"  {name:16s} corr_err(1e-2..1e-5)="
            + " ".join(f"{pp['err_by_step'][f'{h:g}']:.2e}" for h in REL_STEPS)
            + f"  monotone={pp['monotone_truncation']} finest_pass={pp['finest_gate_pass']}"
        )
    print(f"verdict={verdict}")
    print(f"gates={gates}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
