"""FD h^2 convergence verification of the SUBOFF bare-hull AD shape gradients (AD_APP T01-followup).

Task key: theme-adapp-0101-0944-26

The merged SUBOFF differentiable chain (:mod:`tensorlbm.suboff_ad`) is the gradient source of the
geometry-optimisation confirmation run.  Existing tests compare the AD gradient against a central
finite difference at a *single* step, which cannot distinguish "the AD gradient is the exact
derivative" from "the AD gradient happens to equal the FD artefact of one particular step".  This
tool re-runs the L=12 bare-hull rollout (GEMM solver, float64, 4 steps, rest initial field) and,
for every active shape parameter and every relative step in a predeclared ladder, records the
relative error ``|AD - FD| / max(|AD|, |FD|)``.  A central difference has an O(h^2) truncation
error, so in the truncation-dominated regime the error must fall as the step is refined; the
finest step is additionally gated by an absolute bound.  Every number is written to a JSON file
(zero manual transcription) so the result is reproducible with one command.

Run from the repository root::

    PYTHONPATH=src python3 tools/theme-adapp-0101-0944-26_suboff_fd_h2.py \
        --out docs/evidence/theme-adapp-0101-0944-26/results.json

The active bare-hull parameters are the four whose gradient is non-None (the three appendage
parameters sail_scale / fin_scale / sail_x_mult are not used by the bare hull and carry a None
gradient; they are reported as such and excluded from the gates).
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
# Predeclared absolute gate on the finest step.
FINEST_GATE = 1e-3
SCHEMA = "tensorlbm.suboff-fd-h2-convergence/v1"
TASK_KEY = "theme-adapp-0101-0944-26"

# Forward-loss cache: each (param, value) rollout is run once and reused by both the row table
# and the per-parameter convergence diagnostics.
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
    parser = argparse.ArgumentParser(description="FD h^2 convergence of SUBOFF AD shape gradients")
    parser.add_argument("--out", required=True, help="output JSON path")
    args = parser.parse_args()

    t0 = time.perf_counter()
    loss0, ad_grads = ad_gradients()
    active = [n for n in DIFF_PARAM_NAMES if ad_grads[n] is not None]
    inactive = [n for n in DIFF_PARAM_NAMES if ad_grads[n] is None]

    rows = []
    for name in active:
        ad = ad_grads[name]
        for h in REL_STEPS:
            plus = forward_loss(name, 1.0 * (1.0 + h))
            minus = forward_loss(name, 1.0 * (1.0 - h))
            fd = (plus - minus) / (2.0 * h)  # base multiplier is 1.0, so abs step = h
            rows.append(
                {
                    "param": name,
                    "rel_step": h,
                    "ad": ad,
                    "fd": fd,
                    "loss_plus": plus,
                    "loss_minus": minus,
                    "rel_err": rel_err(ad, fd),
                }
            )

    # Per-parameter convergence diagnostics (reuse the cached rollouts).
    per_param = {}
    for name in active:
        ad = ad_grads[name]
        errs = {}
        for h in REL_STEPS:
            fd = (forward_loss(name, 1.0 * (1.0 + h)) - forward_loss(name, 1.0 * (1.0 - h))) / (2.0 * h)
            errs[h] = rel_err(ad, fd)
        per_param[name] = {
            "err_by_step": {f"{h:g}": errs[h] for h in REL_STEPS},
            "monotone_truncation": errs[1e-4] < errs[1e-2],
            "finest_err": errs[1e-5],
            "finest_gate_pass": errs[1e-5] <= FINEST_GATE,
        }

    gates = {
        "finest_gate": FINEST_GATE,
        "all_finest_pass": all(per_param[n]["finest_gate_pass"] for n in active),
        "all_monotone_truncation": all(per_param[n]["monotone_truncation"] for n in active),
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
        "rows": rows,
        "per_param": per_param,
        "gates": gates,
        "wall_s": time.perf_counter() - t0,
    }
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    print(f"wrote {out}")
    print(f"active={active}")
    for name in active:
        pp = per_param[name]
        print(
            f"  {name:16s} err(1e-2..1e-5)="
            + " ".join(f"{pp['err_by_step'][f'{h:g}']:.2e}" for h in REL_STEPS)
            + f"  monotone={pp['monotone_truncation']} finest_pass={pp['finest_gate_pass']}"
        )
    print(f"gates={gates}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
