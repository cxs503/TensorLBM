#!/usr/bin/env python3
"""Workload for the platform TensorBench evaluation loop (mission m29563).

Prints **one JSON document** on stdout (the ``json_stdout`` convention of
``tools/tensorbench_eval``) that carries the *reference* values (closed form,
computed here -- not hand-copied) next to the *measured* values of the fused
push-pull kernel, so the platform can recompute the ref/got/error itself.

Document layout::

    {"benchmark": ..., "metrics": {"<name>": <number>, ...}}

Metric names used by the spec (see the mission record):

* ``tg_ux_peak_ref`` / ``tg_ux_peak_got`` -- analytic vs computed peak |u_x| of
  the Taylor-Green decay at the end of the run;
* ``tg_uy_peak_ref`` / ``tg_uy_peak_got`` -- the same for |u_y|;
* ``nu_ref`` / ``nu_got`` -- the prescribed viscosity vs the viscosity inverted
  from the kinetic-energy decay.

Usage::

    PYTHONPATH=src python3 benchmarks/verified/fused_push_pull_aa_pattern/evidence/m29563/bench_stdout.py
"""

from __future__ import annotations

import json
import math
import pathlib
import sys

import torch

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.fused_push_pull import (  # noqa: E402
    FusedPushPullStepper,
    equilibrium_upstream,
    taylor_green_fields,
)
from tensorlbm.solver import collide_bgk, stream  # noqa: E402

NU = 1.0 / 6.0
TAU = 3.0 * NU + 0.5
U_MAX = 0.02


def run_fused(f0: torch.Tensor, steps: int) -> torch.Tensor:
    st = FusedPushPullStepper(f0, TAU)
    for _ in range(steps):
        st.step()
    return st.fields()


def run_ab(f0: torch.Tensor, steps: int) -> torch.Tensor:
    f = f0.clone()
    for _ in range(steps):
        f = stream(collide_bgk(f, TAU))
    return f


def macroscopic(f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from tensorlbm.d2q9 import C

    rho = f.sum(dim=0)
    c = C.to(f.device)
    ux = (f * c[:, 0].view(9, 1, 1)).sum(dim=0) / rho
    uy = (f * c[:, 1].view(9, 1, 1)).sum(dim=0) / rho
    return rho, ux, uy


def main() -> int:
    torch.set_grad_enabled(False)
    n, steps = 64, 480
    rho0, ux0, uy0 = taylor_green_fields(n, n, u_max=U_MAX, nu=NU, t=0)
    f0 = equilibrium_upstream(rho0, ux0, uy0)

    f_fu = run_fused(f0, steps)
    rho, ux, uy = macroscopic(f_fu)
    _, ux_ref, uy_ref = taylor_green_fields(n, n, u_max=U_MAX, nu=NU, t=steps)

    # viscosity inverted from the kinetic-energy decay E(t) = E0 exp(-4 nu k^2 t)
    e0 = float((ux0**2 + uy0**2).sum())
    e1 = float((ux**2 + uy**2).sum())
    k = 2.0 * math.pi / n
    nu_inv = n * n * math.log(e0 / e1) / (16.0 * math.pi**2 * steps)

    # AB reference (textbook ordering) for the same initial state
    f_ab = run_ab(f0, steps)
    rho_ab, ux_ab, uy_ab = macroscopic(f_ab)

    doc = {
        "benchmark": "XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN",
        "case": "2d_taylor_green_decay_d2q9_bgk_fused_push_pull",
        "grid": n,
        "steps": steps,
        "nu": NU,
        "tau": TAU,
        "u_max": U_MAX,
        "metrics": {
            "tg_ux_peak_ref": float(ux_ref.abs().max()),
            "tg_ux_peak_got": float(ux.abs().max()),
            "tg_uy_peak_ref": float(uy_ref.abs().max()),
            "tg_uy_peak_got": float(uy.abs().max()),
            "nu_ref": NU,
            "nu_got": nu_inv,
            "tg_ux_lu2_got": float(
                ((ux - ux_ref) ** 2).sum() ** 0.5 / ((ux_ref**2).sum() ** 0.5)
            ),
            "mass_drift_rel_got": abs(float(rho.sum()) - float(rho0.sum())) / float(rho0.sum()),
            "ab_vs_fused_ux_max_abs": float((ux - ux_ab).abs().max()),
            "ab_vs_fused_rho_max_abs": float((rho - rho_ab).abs().max()),
        },
    }
    print(json.dumps(doc, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
