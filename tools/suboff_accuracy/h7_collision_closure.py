#!/usr/bin/env python3
"""H7: collision-operator and turbulence-closure sensitivity of SUBOFF drag.

Same L=90 voxel grid, same bare-hull (S0 / AFF-1) geometry, same boundary, at
resolved Re 1e5 / 1e6:

  - collision: D3Q19 BGK / D3Q19 MRT / D3Q27 cumulant
  - closure:   Smagorinsky Cs in {0, 0.1, 0.16, 0.2} (Re 1e6 primary)

C_T is reported with the stationary three-piece (warmup flow-through,
half-window mean difference, 95% CI by flow-through blocks); a run that fails
the stationarity gate is marked ``stationary=false``.

Normalisation: C_T = (F_fric + F_pres) / (0.5 * rho * u_in^2 * S_analytic),
where S_analytic is the analytic bare-hull wetted area from the geometry
statistics (the same area convention as the Table-14 reference transcription;
the voxel staircase area is reported alongside for the record).

Usage:
    PYTHONPATH=src python3 tools/suboff_accuracy/h7_collision_closure.py \
        --collision mrt --re 1e6 --cs 0 --L 90 --steps 6000 --warmup 3000 \
        --out /tmp/h7_mrt_re6.json
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch

from tensorlbm.collision_d3q19_advanced import collide_bgk_d3q19
from tensorlbm.cumulant import collide_cumulant_d3q27
from tensorlbm.d3q19 import C as C19
from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
from tensorlbm.d3q27 import C as C27
from tensorlbm.d3q27 import W as W27
from tensorlbm.d3q27 import correct_mass27, equilibrium27, macroscopic27
from tensorlbm.solver3d import collide_mrt3d, correct_mass3d
from tensorlbm.suboff_cad import build_suboff_mask
from tensorlbm.suboff_resistance import _voxel_wetted_area
from tensorlbm.turbulence.turbulence import (
    collide_smagorinsky_bgk3d,
    collide_smagorinsky_mrt3d,
)

KAPPA = 0.41
B_CONST = 5.0

# D3Q19 velocity shifts (from C19, matching the reference solver ordering).
_C19_SHIFTS = [(int(C19[q, 0]), int(C19[q, 1]), int(C19[q, 2])) for q in range(19)]

# D3Q27 streaming shifts (nested cz/cy/cx, matching the reference solver).
_C27_SHIFTS = []
for cz in [-1, 0, 1]:
    for cy in [-1, 0, 1]:
        for cx in [-1, 0, 1]:
            _C27_SHIFTS.append((cx, cy, cz))


def stream19_roll(f: torch.Tensor) -> torch.Tensor:
    """D3Q19 streaming via torch.roll (pull scheme: shift by +c)."""
    out = torch.empty_like(f)
    for q in range(19):
        sx, sy, sz = _C19_SHIFTS[q]
        out[q] = torch.roll(f[q], shifts=(sz, sy, sx), dims=(0, 1, 2))
    return out


def stream27_roll(f: torch.Tensor) -> torch.Tensor:
    """D3Q27 streaming via torch.roll (pull scheme: shift by +c)."""
    out = torch.empty_like(f)
    for q in range(27):
        sx, sy, sz = _C27_SHIFTS[q]
        out[q] = torch.roll(f[q], shifts=(sz, sy, sx), dims=(0, 1, 2))
    return out


def far_field_bc_19(f, u_in=0.06):
    """Far-field BC for D3Q19 (inlet equilibrium, outlet copy, sides eq)."""
    nz, ny, nx = f.shape[1], f.shape[2], f.shape[3]
    rho1 = torch.ones(nz, ny, nx, dtype=f.dtype, device=f.device)
    feq = equilibrium3d(
        rho1, torch.full_like(rho1, u_in), torch.zeros_like(rho1), torch.zeros_like(rho1)
    )
    f = f.clone()
    f[:, :, :, 0] = feq[:, :, :, 0]
    f[:, :, :, -1] = f[:, :, :, -2]
    f[:, 0, :, :] = feq[:, 0, :, :]
    f[:, -1, :, :] = feq[:, -1, :, :]
    f[:, :, 0, :] = feq[:, :, 0, :]
    f[:, :, -1, :] = feq[:, :, -1, :]
    return f


def far_field_bc_27(f, u_in=0.06):
    """Far-field BC for D3Q27."""
    nz, ny, nx = f.shape[1], f.shape[2], f.shape[3]
    rho1 = torch.ones(nz, ny, nx, dtype=f.dtype, device=f.device)
    feq = equilibrium27(
        rho1, torch.full_like(rho1, u_in), torch.zeros_like(rho1), torch.zeros_like(rho1)
    )
    f = f.clone()
    f[:, :, :, 0] = feq[:, :, :, 0]
    f[:, :, :, -1] = f[:, :, :, -2]
    f[:, 0, :, :] = feq[:, 0, :, :]
    f[:, -1, :, :] = feq[:, -1, :, :]
    f[:, :, 0, :] = feq[:, :, 0, :]
    f[:, :, -1, :] = feq[:, :, -1, :]
    return f


def _wall_force_common(f, solid, nu, y_val, nq, cx, cy, cz, w, mac_fn):
    """Shared log-law wall-function body force + drag tractions.

    Returns (f_updated, drag_fric, drag_pres).  ``cx/cy/cz`` are the velocity
    lattice vectors (nq,1,1,1); ``w`` the Guo weights (nq,1,1,1).
    """
    device = f.device
    fluid = ~solid
    nbrs = torch.zeros_like(solid)
    for ax, sgn in [(2, 1), (2, -1), (1, 1), (1, -1), (0, 1), (0, -1)]:
        nbrs |= torch.roll(solid, sgn, dims=ax) & fluid
    near = nbrs

    rho, ux, uy, uz = mac_fn(f)
    u_mag = torch.sqrt(ux * ux + uy * uy + uz * uz).clamp(min=1e-12)
    u_tau = torch.sqrt(nu * u_mag / y_val).clamp(min=1e-12)
    y_plus = y_val * u_tau / nu
    turb = (y_plus > 11.6) & near
    if bool(turb.any()):
        ut = u_tau[turb].clone()
        um = u_mag[turb]
        for _ in range(8):
            lyp = torch.log(y_val * ut / nu)
            fv = ut * (lyp / KAPPA + B_CONST) - um
            fp = (lyp / KAPPA + B_CONST) + 1.0 / KAPPA
            ut = (ut - fv / fp.clamp(min=1e-10)).clamp(min=1e-12)
        u_tau[turb] = ut
    tau_w = u_tau * u_tau
    inv_umag = 1.0 / u_mag
    coef = -(tau_w / y_val) * near.to(f.dtype)
    fx = coef * (ux * inv_umag)
    fy = coef * (uy * inv_umag)
    fz = coef * (uz * inv_umag)

    cs2 = 1.0 / 3.0
    cu = cx * ux + cy * uy + cz * uz
    forcing = w * (1.0 + cu / cs2) * (cx * fx + cy * fy + cz * fz) / cs2
    f = f + forcing
    drag_fric = (tau_w * (ux * inv_umag) * near.to(f.dtype)).sum().item()
    p = (rho - 1.0) / 3.0
    sp = torch.roll(solid, 1, dims=2)
    sm = torch.roll(solid, -1, dims=2)
    drag_pres = (p * (sm.to(f.dtype) - sp.to(f.dtype)) * fluid.to(f.dtype)).sum().item()
    return f, drag_fric, drag_pres


def wall_function_19(f, solid, nu, y_val=0.5):
    """Log-law wall function for D3Q19 (Guo body force)."""
    c = C19.to(f.device).float()
    w19 = torch.tensor(
        [1 / 3] + [1 / 18] * 6 + [1 / 36] * 12,
        dtype=f.dtype,
        device=f.device,
    ).view(19, 1, 1, 1)
    return _wall_force_common(
        f, solid, nu, y_val, 19,
        c[:, 0].view(19, 1, 1, 1), c[:, 1].view(19, 1, 1, 1), c[:, 2].view(19, 1, 1, 1),
        w19, macroscopic3d,
    )


def wall_function_27(f, solid, nu, y_val=0.5):
    """Log-law wall function for D3Q27 (Guo body force)."""
    c = C27.to(f.device).float()
    w27 = W27.to(f.device).to(f.dtype).view(27, 1, 1, 1)
    return _wall_force_common(
        f, solid, nu, y_val, 27,
        c[:, 0].view(27, 1, 1, 1), c[:, 1].view(27, 1, 1, 1), c[:, 2].view(27, 1, 1, 1),
        w27, macroscopic27,
    )


def _make_collide(collision: str, tau: float, cs: float):
    """Return (collide_fn, lattice_name, nq)."""
    if collision == "bgk":
        return (lambda f: collide_bgk_d3q19(f, tau), "D3Q19 BGK", 19)
    if collision == "mrt":
        return (lambda f: collide_mrt3d(f, tau), "D3Q19 MRT", 19)
    if collision == "cumulant":
        return (lambda f: collide_cumulant_d3q27(f, tau), "D3Q27 cumulant", 27)
    if collision == "bgk_smag":
        return (lambda f: collide_smagorinsky_bgk3d(f, tau, C_s=cs), "D3Q19 BGK+Smag", 19)
    if collision == "mrt_smag":
        return (lambda f: collide_smagorinsky_mrt3d(f, tau, C_s=cs), "D3Q19 MRT+Smag", 19)
    if collision == "cumulant_smag":
        return (lambda f: collide_cumulant_d3q27(f, tau, C_s=cs), "D3Q27 cumulant+Smag", 27)
    raise ValueError(f"unknown collision {collision!r}")


def run_case(
    *,
    collision: str,
    re: float,
    cs: float,
    L: float,
    nx: int,
    ny: int,
    nz: int,
    u_in: float,
    n_steps: int,
    warmup: int,
    y_val: float = 0.5,
    device: str = "cpu",
    batch: str | None = None,
    procs: int | None = None,
    job_id: str | None = None,
    out: str | None = None,
) -> dict:
    """Run one H7 case and return the result dict (also written to *out*)."""
    dev = torch.device(device)
    nu_lat = u_in * L / re
    tau = 3.0 * nu_lat + 0.5
    collide_fn, op_name, nq = _make_collide(collision, tau, cs)

    cx_g, cy_g, cz_g = nx * 0.35, ny / 2.0, nz / 2.0
    solid, stats = build_suboff_mask(
        hull_type="bare_hull",
        nx=nx, ny=ny, nz=nz,
        cx=cx_g, cy=cy_g, cz=cz_g,
        length=L,
        device="cpu",
    )
    solid = solid.to(dev)
    S_analytic = float(stats["wetted_area_lu2"])
    S_voxel = _voxel_wetted_area(solid, 1.0)
    dyn_p_S = 0.5 * 1.0 * u_in**2 * S_analytic

    rho0 = torch.ones(nz, ny, nx, device=dev)
    ux0 = torch.full((nz, ny, nx), u_in, device=dev)
    ux0[solid] = 0
    if nq == 27:
        f = equilibrium27(rho0, ux0, torch.zeros_like(ux0), torch.zeros_like(ux0))
        stream = stream27_roll
        wall_fn = wall_function_27
        far_field = far_field_bc_27
        correct_mass = correct_mass27
    else:
        f = equilibrium3d(rho0, ux0, torch.zeros_like(ux0), torch.zeros_like(ux0))
        stream = stream19_roll
        wall_fn = wall_function_19
        far_field = far_field_bc_19
        correct_mass = correct_mass3d
    initial_mass = float(rho0.sum().item())

    flow_through_steps = nx / u_in
    print(
        f"{op_name} cs={cs}: Re={re:.0e} tau={tau:.6f} grid={nx}x{ny}x{nz} "
        f"cells={nx * ny * nz:,} ft={flow_through_steps:.0f} steps"
    )

    fric = []
    pres = []
    mass_drift_max = 0.0
    diverged_at = None
    t0 = time.time()
    t_step_total = 0.0
    for step in range(1, n_steps + 1):
        ts = time.time()
        f = collide_fn(f)
        f = stream(f)
        f, df, dp = wall_fn(f, solid, nu_lat, y_val=y_val)
        f = far_field(f, u_in=u_in)
        if step % 100 == 0:
            f = correct_mass(f, initial_mass)
            drift = abs(float(f.sum().item()) - initial_mass) / initial_mass
            mass_drift_max = max(mass_drift_max, drift)
        t_step_total += time.time() - ts
        if not math.isfinite(df) or not math.isfinite(dp):
            diverged_at = step
            break
        if step > warmup:
            fric.append(df)
            pres.append(dp)
        if step % 500 == 0 or step == n_steps:
            cf = sum(fric) / max(len(fric), 1) / dyn_p_S
            cp = sum(pres) / max(len(pres), 1) / dyn_p_S
            avg = t_step_total / step
            print(
                f"  step {step:4d}: Ct_f={cf:.5f} Ct_p={cp:.5f} Ct={cf + cp:.5f} "
                f"{avg * 1000:.0f}ms/step"
            )

    wall_s = time.time() - t0
    avg = t_step_total / max(step, 1)
    n_samples = len(fric)

    # --- stationary three-piece -------------------------------------------
    ct_f = sum(fric) / max(n_samples, 1) / dyn_p_S
    ct_p = sum(pres) / max(n_samples, 1) / dyn_p_S
    ct = ct_f + ct_p

    half_diff_pct = None
    ci95_pct = None
    n_blocks = None
    stationary = False
    if n_samples >= 8 and math.isfinite(ct) and ct > 0:
        half = n_samples // 2
        m1 = sum(fric[half:]) / max(len(fric[half:]), 1) / dyn_p_S
        m2 = sum(fric[:half]) / max(half, 1) / dyn_p_S
        half_diff_pct = abs(m1 - m2) / ct * 100.0
        # 95% CI by flow-through blocks (block = flow_through_steps samples)
        block = max(int(flow_through_steps), 1)
        n_blocks = n_samples // block
        if n_blocks >= 2:
            bmeans = []
            for b in range(n_blocks):
                seg = fric[b * block:(b + 1) * block]
                bmeans.append(sum(seg) / len(seg) / dyn_p_S)
            bm = torch.tensor(bmeans, dtype=torch.float64)
            mean_b = float(bm.mean())
            if n_blocks >= 8:
                se = float(bm.std(unbiased=True)) / math.sqrt(n_blocks)
                ci95_pct = 1.96 * se / mean_b * 100.0
            else:
                # small-sample t (conservative)
                se = float(bm.std(unbiased=True)) / math.sqrt(n_blocks)
                tcrit = 2.306 if n_blocks == 8 else 2.262  # ~8-9 dof
                ci95_pct = tcrit * se / mean_b * 100.0
        stationary = (
            half_diff_pct is not None
            and half_diff_pct <= 2.0
            and ci95_pct is not None
            and ci95_pct <= 1.0
        )

    result = {
        "schema": "suboff-acc/h7/v1",
        "collision": collision,
        "op_name": op_name,
        "nq": nq,
        "re": re,
        "cs": cs,
        "L": L,
        "grid": [nx, ny, nz],
        "cells_total": nx * ny * nz,
        "hull_cells_L": L,
        "u_in": u_in,
        "nu_lat": nu_lat,
        "tau": tau,
        "tau_minus_half": tau - 0.5,
        "steps": n_steps,
        "warmup": warmup,
        "flow_through_steps": flow_through_steps,
        "warmup_flow_through": warmup / flow_through_steps,
        "n_samples": n_samples,
        "C_T": ct,
        "C_T_fric": ct_f,
        "C_T_pres": ct_p,
        "ct_normalization": "analytic_bare_hull_wetted_area_lu2",
        "S_analytic_lu2": S_analytic,
        "S_voxel_lu2": S_voxel,
        "half_window_mean_diff_pct": half_diff_pct,
        "ci95_pct": ci95_pct,
        "ci95_n_blocks": n_blocks,
        "stationary": stationary,
        "mass_drift_max": mass_drift_max,
        "diverged_at": diverged_at,
        "s_per_step": avg,
        "wall_s": wall_s,
        "device": device,
        "batch": batch,
        "procs": procs,
        "job_id": job_id,
    }
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=1)
    print(
        f"RESULT {op_name} cs={cs} Re={re:.0e}: Ct={ct:.5f} "
        f"(f={ct_f:.5f} p={ct_p:.5f}) half_diff={half_diff_pct} "
        f"ci95={ci95_pct} stationary={stationary} drift={mass_drift_max:.2e} "
        f"diverged={diverged_at} wall_s={wall_s:.0f}"
    )
    return result


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collision", required=True,
                   choices=["bgk", "mrt", "cumulant", "bgk_smag", "mrt_smag", "cumulant_smag"])
    p.add_argument("--re", type=float, required=True)
    p.add_argument("--cs", type=float, default=0.0)
    p.add_argument("--L", type=float, default=90.0)
    p.add_argument("--nx", type=int, default=None)
    p.add_argument("--ny", type=int, default=None)
    p.add_argument("--nz", type=int, default=None)
    p.add_argument("--u-in", type=float, default=0.06)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--warmup", type=int, default=3000)
    p.add_argument("--y-val", type=float, default=0.5)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", default=None, help="node batch tag (slow/fast) from /proc/meminfo")
    p.add_argument("--procs", type=int, default=None, help="allocated cores")
    p.add_argument("--job-id", default=None, help="cluster job id")
    p.add_argument("--out", default=None)
    return p


if __name__ == "__main__":
    a = parser().parse_args()
    L = a.L
    nx = a.nx or int(round(2 * L))
    ny = a.ny or int(round(0.75 * L))
    nz = a.nz or int(round(0.75 * L))
    run_case(
        collision=a.collision,
        re=a.re,
        cs=a.cs,
        L=L,
        nx=nx, ny=ny, nz=nz,
        u_in=a.u_in,
        n_steps=a.steps,
        warmup=a.warmup,
        y_val=a.y_val,
        device=a.device,
        batch=a.batch,
        procs=a.procs,
        job_id=a.job_id,
        out=a.out,
    )
