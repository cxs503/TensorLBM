#!/usr/bin/env python3
"""Referee run: fused push-pull D3Q19 vs the repo AB path, on 3-D Taylor-Green.

Anchor ``XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN`` -- round-2 extension of the 2-D
referee (``benchmarks/verified/fused_push_pull_aa_pattern``) to the lattice the
3-D solver uses, so the "no streamed field" step is validated in three
dimensions against a closed-form reference.

Reference (external anchor): the single-mode Taylor-Green / Taylor-Green vortex
Stokes solution of :class:`tensorlbm.xval_mpi_ghost_fused.case.TGV`, whose
decay exponent is the *discrete* lattice Laplacian eigenvalue
``nu * 6 (1 - cos k)`` (3-D: ``3 nu k^2`` in the continuum limit), i.e.

    u_x =  U0 sin(kx) cos(ky) cos(kz) e^{-nu |lap| t}
    u_y = -U0 cos(kx) sin(ky) cos(kz) e^{-nu |lap| t},   u_z = 0

(Krueger et al. 2016, ch. 13 `taylor_green_eval`; the 3-D mode and its
decay exponent are the ones pinned by
``tests/test_xval_mpi_ghost_fused_tgv_reference.py:120`` -- the 2-D exponent
``2 nu k^2`` is the documented round-1 mistake of that anchor.)

Arms (all float64, same IC, same step count, periodic):
  * ``ab``                  -- textbook AB, ``stream3d_gather(collide_bgk3d(f))``
  * ``fused_push_pull``     -- this mission's :func:`fused_push_pull_step3d`,
                               one pass, ``C . S``
  * ``ref_pull_collide``    -- ``collide_bgk3d(stream3d_gather(f))``, the
                               reference for the fused arm (same operator order)
  * controls                -- ``control_tau_bias`` (analytic reference scored
                               with tau +25%) and ``control_mirror`` (initial
                               field mirrored in x): both must blow the 15% gate

Run:  python benchmarks/verified/fused_push_pull_aa_pattern_3d/run.py
      python benchmarks/verified/fused_push_pull_aa_pattern_3d/run.py --quick
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import torch

from tensorlbm.fused_push_pull3d import fused_push_pull_step3d
from tensorlbm.solver3d import collide_bgk3d, macroscopic3d, stream3d_gather
from tensorlbm.xval_mpi_ghost_fused.case import TGV

OUT = pathlib.Path(__file__).resolve().parent
GATE = 0.15   # owner precision standard
TARGET = 0.03  # stricter self-imposed target
U0 = 0.02
TAU = 0.65
DTYPE = torch.float64


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    den = float((b * b).sum()) ** 0.5
    return float(((a - b) ** 2).sum()) ** 0.5 / den if den > 0 else float("nan")


def velocity_error(f: torch.Tensor, case: TGV, t: float) -> dict:
    """Relative L2 of (ux,uy,uz) against the analytic mode at time t."""
    rho, ux, uy, uz = macroscopic3d(f)
    ax, ay, az = case.analytic_velocity(t)
    num = torch.cat([ux.flatten(), uy.flatten(), uz.flatten()])
    ref = torch.cat([ax.flatten(), ay.flatten(), az.flatten()])
    u_norm = float(torch.linalg.vector_norm(num))
    ref_norm = float(torch.linalg.vector_norm(ref))
    lam = -math.log(max(u_norm / case_norm0(case), 1e-300)) / t if t > 0 else float("nan")
    rate = case.viscous_rate
    return {
        "ux_rel_l2": rel_l2(ux, ax),
        "measured_decay_rate": lam,
        "rate_excess_rel": (lam - rate) / rate if rate else float("nan"),
        "dispersion_c": ((lam - rate) / rate / case.k**2) if rate else float("nan"),
        "uy_rel_l2": rel_l2(uy, ay),
        "u_rel_l2": float(torch.linalg.vector_norm(num - ref)) / ref_norm,
        "u_norm": u_norm,
        "u_norm_ref": ref_norm,
        "amplitude_ratio": u_norm / ref_norm,
        "fitted_decay_rate": (-math.log(u_norm / case_norm0(case)) / t) if t > 0 else float("nan"),
        "analytic_decay_rate": case.viscous_rate,
    }


def case_norm0(case: TGV) -> float:
    """L2 norm of the initial velocity field.

    Computed directly on every call: the round-1 referee cached this by
    ``id(case)``, but ``id`` is a memory address that the allocator reuses
    after garbage collection, so every grid after the first silently scored
    against the first grid's norm (measured: n=24/n=32 fitted rates off by
    2.4x/2.2x).  The norm is one reduction over the IC -- negligible next to
    the step loop, and correctness beats the cache.
    """
    ux, uy, uz = case.initial_velocity()
    return float(torch.linalg.vector_norm(torch.cat([ux.flatten(), uy.flatten(), uz.flatten()])))


def make_case(n: int, u0: float, tau: float) -> TGV:
    return TGV(n=n, u0=u0, tau=tau, dtype=DTYPE)


def step_arm(f: torch.Tensor, tau: float, steps: int, kernel: str) -> torch.Tensor:
    for _ in range(steps):
        if kernel == "ab":
            f = stream3d_gather(collide_bgk3d(f, tau))
        elif kernel == "ref_pull_collide":
            f = collide_bgk3d(stream3d_gather(f), tau)
        elif kernel == "fused_push_pull":
            f = fused_push_pull_step3d(f, tau)
        else:  # pragma: no cover
            raise ValueError(kernel)
    return f


def mirror_x(f: torch.Tensor) -> torch.Tensor:
    """Control: mirror the field in x (roll by half a period), velocity sign flips."""
    return f.roll(shifts=(f.shape[-1] // 2,), dims=(3,)).clone()


def run_grid(n: int, steps: int, u0: float = U0, tau: float = TAU) -> dict:
    case = make_case(n, u0, tau)
    f0 = case.initial_field()
    mass0 = float(f0.sum())
    arms = {}
    states = {}
    for kernel in ("ab", "fused_push_pull", "ref_pull_collide"):
        t0 = time.perf_counter()
        f = step_arm(f0.clone(), tau, steps, kernel)
        wall = time.perf_counter() - t0
        states[kernel] = f
        rho, *_ = macroscopic3d(f)
        rec = {
            "kernel": kernel,
            "wall_s": wall,
            "mass_drift_rel": abs(float(rho.sum()) - mass0) / mass0,
            **velocity_error(f, case, float(steps)),
        }
        arms[kernel] = rec
    # scheme equivalence (operator order, not physics)
    fu = states["fused_push_pull"]
    extra = {
        "max_abs_fused_minus_pull_collide": float((fu - states["ref_pull_collide"]).abs().max()),
        "max_abs_fused_minus_ab": float((fu - states["ab"]).abs().max()),
        "vel_rel_l2_fused_vs_ab": rel_l2(*[x for x in [
            torch.cat([t.flatten() for t in macroscopic3d(fu)[1:]]),
            torch.cat([t.flatten() for t in macroscopic3d(states["ab"])[1:]]),
        ]]),
    }
    # controls on the fused arm
    fb = step_arm(f0.clone(), tau * 1.25, steps, "fused_push_pull")
    ctrl_tau = velocity_error(fb, case, float(steps))["u_rel_l2"]
    fm = step_arm(mirror_x(f0), tau, steps, "fused_push_pull")
    ctrl_mirror = velocity_error(fm, case, float(steps))["u_rel_l2"]
    return {
        "grid": n,
        "steps": steps,
        "u0": u0,
        "tau": tau,
        "nu": (tau - 0.5) / 3.0,
        "mach": u0 * math.sqrt(3.0),
        "re_k": case.re_k,
        "k": case.k,
        "analytic_decay_rate": case.viscous_rate,
        "decay_2d_wrong": 2.0 * case.nu * case.k**2,  # documented round-1 mistake
        "arms": arms,
        "equivalence": extra,
        "controls": {"tau_bias_25pct": ctrl_tau, "mirror_x": ctrl_mirror},
    }


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0)
    ladder = [(16, 80), (24, 180)] if args.quick else [(16, 80), (24, 180), (32, 320)]
    t_start = time.perf_counter()
    grids = [run_grid(n, steps) for n, steps in ladder]
    # amplitude sensitivity at the middle grid (nonlinearity knob)
    sens = [
        {
            "u0": u0,
            "re_k": make_case(24, u0, TAU).re_k,
            "u_rel_l2": run_grid(24, 180, u0=u0)["arms"]["fused_push_pull"]["u_rel_l2"],
        }
        for u0 in (0.01, 0.02)
    ] if not args.quick else []
    order = []
    for a, b in zip(grids, grids[1:]):
        e1 = a["arms"]["fused_push_pull"]["u_rel_l2"]
        e2 = b["arms"]["fused_push_pull"]["u_rel_l2"]
        if e1 > 0 and e2 > 0:
            order.append(math.log(e1 / e2) / math.log(b["grid"] / a["grid"]))
    result = {
        "anchor": "XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN",
        "mission": 19601,
        "gate": GATE,
        "target": TARGET,
        "env": {
            "torch": torch.__version__,
            "dtype": "float64",
            "threads": torch.get_num_threads(),
        },
        "reference": {
            "case": "single-mode 3-D Taylor-Green (Stokes) D3Q19, periodic",
            "decay_rate": "nu * 6(1-cos k)  [discrete lattice Laplacian eigenvalue]",
            "source": "tensorlbm.xval_mpi_ghost_fused.case.TGV; Krueger et al. 2016 ch.13 taylor_green_eval",
        },
        "grids": grids,
        "resolution_order_fused": order,
        "sensitivity_u0": sens,
        "wall_total_s": time.perf_counter() - t_start,
    }
    result["verdict"] = verdict(result)
    (OUT / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result["verdict"], indent=1))
    return result


def verdict(res: dict) -> dict:
    checks = {}
    ex = [g["arms"]["fused_push_pull"]["rate_excess_rel"] for g in res["grids"]]
    checks["rate_excess_monotone"] = all(a > b for a, b in zip(ex, ex[1:]))
    checks["rate_excess_finest_lt_3pct"] = ex[-1] < 0.03
    checks["dispersion_c_stable"] = (
        max(g["arms"]["fused_push_pull"]["dispersion_c"] for g in res["grids"])
        / min(g["arms"]["fused_push_pull"]["dispersion_c"] for g in res["grids"]) < 1.3
    )
    for g in res["grids"]:
        for k in ("ab", "fused_push_pull"):
            checks[f"gate|{k}|n{g['grid']}"] = g["arms"][k]["u_rel_l2"] < GATE
            checks[f"target|{k}|n{g['grid']}"] = g["arms"][k]["u_rel_l2"] < TARGET
        checks[f"mass|n{g['grid']}"] = max(
            g["arms"][k]["mass_drift_rel"] for k in ("ab", "fused_push_pull")
        ) < 1e-12
        checks[f"equiv|n{g['grid']}"] = g["equivalence"]["max_abs_fused_minus_pull_collide"] < 1e-13
        checks[f"control_tau|n{g['grid']}"] = g["controls"]["tau_bias_25pct"] > GATE
        checks[f"control_mirror|n{g['grid']}"] = g["controls"]["mirror_x"] > GATE
    return {
        "all_pass": all(checks.values()),
        "failed": [k for k, v in checks.items() if not v],
        "n_checks": len(checks),
    }


if __name__ == "__main__":
    main()
