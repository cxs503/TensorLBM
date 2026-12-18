"""LBM-SPHERE-RE1000-SN — 3D smooth-sphere drag at Re=1000 vs Schiller-Naumann.

Benchmark runner (benchmark 专项·验证 R1, anchor BENCH-LBM-SPHERE-RE1000-SN).

Physics: steady-in-the-mean 3D incompressible flow past a smooth sphere at
Re = U*D/nu = 1000 (edge of the Schiller-Naumann validity window, subcritical
regime with a fully developed vortex street).  Time-averaged drag coefficient

    C_D = F_x / (0.5*rho*U^2 * pi*D^2/4)

compared with the standard sphere-drag correlation

    C_D = 24/Re * (1 + 0.15*Re^0.687)   ->   0.4383 at Re=1000
    (Schiller & Naumann 1935, Z. Ver. Deutsch. Ing.-Ges. 77:318-320)

Caliber (repo-verified sphere chain, same as benchmarks/verified/sphere_re100):
  * lattice      D3Q19
  * collision    MRT (collide_mrt3d_low_memory)
  * wall         Bouzidi-Firdaouss-Lallemand interpolated bounce-back
                 (compute_q_sphere -> sub-cell q; bfl_boundary_link_indices
                 precompute; bfl_bounce_back_sparse) — smooth sub-cell wall
  * force        Ladd momentum exchange via per-link ledger
                 (bfl_force_ledger_sparse, laboratory frame, wall-adjacent
                 links only) — the pre-registered judgment observable
  * far field    Dirichlet clamp on the lateral faces (far_field_bc_3d),
                 non-equilibrium option on all faces (--treat noneq)
  * Re lock      tau = 0.5 + 3*u_lb*D/Re  (Re_eff = u_lb*D/nu_lb exactly)
  * averaging    last-20% sample-window mean (>= 5 shedding periods after
                 wake development when steps are long enough)

CPU/GPU agnostic: runs on torch.device('cpu') by default (no CUDA/SDAA
required); set W8A_DEV=cuda:0 / sdaa:0 to use an accelerator.

Usage:
    PYTHONPATH=src python benchmarks/LBM-SPHERE-RE1000-SN/run.py \
        --out runs/sphere_re1000_sn.json --D 40 --steps 40000 \
        --lat 4 --up 5 --down 10 --tau 0.506 --ulb 0.05 --sample 50
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from tensorlbm.bfl_common import (  # noqa: E402
    bfl_bounce_back_sparse,
    bfl_boundary_link_indices,
    bfl_force_ledger_sparse,
)
from tensorlbm.boundaries3d import (  # noqa: E402
    bounce_back_cells_3d,
    far_field_bc_3d,
)
from tensorlbm.external_open_boundary import (  # noqa: E402
    non_equilibrium_far_field_bc_3d,
)
from tensorlbm.interpolated_bc import compute_q_sphere  # noqa: E402
from tensorlbm.solver3d import (  # noqa: E402
    collide_mrt3d_low_memory,
    correct_mass3d,
    stream3d_roll,
)

DEV = os.environ.get("W8A_DEV", "cpu")


def cd_ref_family(re: float) -> float:
    """Schiller-Naumann sphere drag correlation (evaluated, not transcribed)."""
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def build_domain(D: int, lat: float, up: float, down: float) -> tuple[int, int, int]:
    """Domain in lattice cells: (up+down)*D in x (flow dir), 2*lat*D in y/z."""
    nx = int(round((up + down) * D))
    ny = int(round(2 * lat * D))
    nz = int(round(2 * lat * D))
    return nz, ny, nx


def run_case(
    out_path: str,
    D: int,
    steps: int,
    lat: float,
    up: float,
    down: float,
    tau: float,
    ulb: float,
    treat: str,
    sample: int,
    cv_tail: int = 0,
    seed: int = 0,
) -> dict:
    """Run the Re=1000 BFL sphere chain and return the result dict."""
    torch.manual_seed(seed)
    dev = torch.device(DEV)
    nz, ny, nx = build_domain(D, lat, up, down)
    nu_lb = (tau - 0.5) / 3.0
    re_eff = ulb * D / nu_lb
    R_lb = 0.5 * D
    dpS = 0.5 * ulb**2 * math.pi * R_lb**2
    cx_lb = up * D
    cy_lb = lat * D
    cz_lb = lat * D

    # ---- solid mask (repo BFL convention: solid cells inside R, matching
    #      compute_q_sphere's fluid/solid classification dist<=R^2) ----
    zz, yy, xx = torch.meshgrid(
        torch.arange(nz, device=dev),
        torch.arange(ny, device=dev),
        torch.arange(nx, device=dev),
        indexing="ij",
    )
    r2 = (xx - cx_lb) ** 2 + (yy - cy_lb) ** 2 + (zz - cz_lb) ** 2
    solid = r2 < R_lb**2
    del zz, yy, xx, r2
    n_solid = int(solid.sum().item())

    # ---- BFL wall: sub-cell q + boundary link precompute ----
    bfl_mask, bfl_q = compute_q_sphere(nx, ny, nz, cx_lb, cy_lb, cz_lb, R_lb, dev)
    n_links = int(bfl_mask[1:].sum().item())
    links = bfl_boundary_link_indices(bfl_mask, bfl_q, lattice="D3Q19")
    if links.n_links != n_links or links.n_wrapped != 0:
        raise RuntimeError(
            f"link precompute mismatch: {links.n_links} vs {n_links}, wrapped={links.n_wrapped}"
        )
    q_min = float(links.link_q.min().item())
    q_max = float(links.link_q.max().item())
    del bfl_mask, bfl_q

    # ---- initial condition: uniform stream at rest density ----
    from tensorlbm.solver3d import equilibrium3d_low_memory

    rho = torch.full((nz, ny, nx), 1.0, dtype=torch.float32, device=dev)
    ux = torch.full((nz, ny, nx), ulb, dtype=torch.float32, device=dev)
    uy = torch.zeros_like(ux)
    uz = torch.zeros_like(ux)
    f = equilibrium3d_low_memory(rho, ux, uy, uz)
    del rho, ux, uy, uz

    # ---- boundary conditions ----
    bc_config = {"far_field_faces": ["y-", "y+", "z-", "z+"], "periodic_faces": []}
    far_field_fn = functools.partial(far_field_bc_3d, bc_config=bc_config)
    collide = lambda ff: collide_mrt3d_low_memory(ff, tau=tau)
    stream_fn = stream3d_roll

    target_mass = float(f.sum().item())
    initial_mass = target_mass
    sm = solid.unsqueeze(0).expand_as(f)
    solid_idx = solid.reshape(-1).nonzero(as_tuple=True)[0]

    hist = []
    finite = True
    diverged_at = None
    sample_set = set(range(sample, steps + 1, sample))
    t0 = time.time()
    for step in range(1, steps + 1):
        # NoDynamics bookkeeping: restore pre-collision values at solid cells
        f_solid_pre = f.reshape(19, -1)[:, solid_idx]
        f = collide(f)
        f.reshape(19, -1)[:, solid_idx] = f_solid_pre
        del f_solid_pre
        f = bounce_back_cells_3d(f, solid)
        f_pre_stream = f.clone()
        f = stream_fn(f)
        if treat == "noneq":
            f = non_equilibrium_far_field_bc_3d(
                f,
                u_in=ulb,
                faces=("x-", "x+", "y-", "y+", "z-", "z+"),
            )
        else:
            f = far_field_fn(f, ulb)
        force3, _ = bfl_force_ledger_sparse(f, f_pre_stream, links)
        f = bfl_bounce_back_sparse(f, f_pre_stream, links)
        if step in sample_set:
            cd = float(force3[0].item()) / dpS
            cl = float(force3[1].item()) / dpS
            cs = float(force3[2].item()) / dpS
            hist.append(
                {
                    "step": step,
                    "cd": cd,
                    "cl": cl,
                    "cs": cs,
                    "mass": float(f.sum().item()),
                }
            )
        del f_pre_stream
        if step % 200 == 0:
            f = correct_mass3d(f, target_mass)
        if step % 500 == 0 and not bool(torch.isfinite(f).all()):
            finite = False
            diverged_at = step
            break
        if step % 2000 == 0:
            el = time.time() - t0
            print(
                f"step {step}/{steps} ({el:.0f}s, {el / step * 1000:.0f} ms/step)",
                flush=True,
            )

    # ---- post-processing: last-20% window mean ----
    n_win = max(1, len(hist) // 5)
    win = hist[-n_win:] if hist else []
    cd_mean = sum(h["cd"] for h in win) / len(win) if win else float("nan")
    cd_prev = (
        sum(h["cd"] for h in hist[-2 * n_win : -n_win]) / n_win
        if len(hist) >= 2 * n_win
        else float("nan")
    )
    drift_pct = (cd_mean - cd_prev) / cd_prev * 100.0 if cd_prev and cd_prev != 0 else float("nan")
    cd_std = (sum((h["cd"] - cd_mean) ** 2 for h in win) / len(win)) ** 0.5 if win else float("nan")
    cl_mean = sum(h["cl"] for h in win) / len(win) if win else float("nan")
    cs_mean = sum(h["cs"] for h in win) / len(win) if win else float("nan")
    mass_drift_ppm = (float(f.sum().item()) - initial_mass) / initial_mass * 1e6 if finite else None

    cd_ref = cd_ref_family(re_eff)
    rel_err = (cd_mean - cd_ref) / cd_ref if cd_ref else float("nan")

    meta = {
        "case": "LBM-SPHERE-RE1000-SN",
        "D": D,
        "lat": lat,
        "up": up,
        "down": down,
        "domain_lu": [nz, ny, nx],
        "tau": tau,
        "u_lb": ulb,
        "nu_lb": nu_lb,
        "re_eff": re_eff,
        "re_target": 1000.0,
        "steps": steps if finite else diverged_at,
        "diverged": not finite,
        "dpS": dpS,
        "R_lb": R_lb,
        "center_lu": [cz_lb, cy_lb, cx_lb],
        "blockage_pct": math.pi * R_lb**2 / (ny * nz) * 100.0,
        "bfl_links": n_links,
        "n_solid": n_solid,
        "q_min": q_min,
        "q_max": q_max,
        "cd_ref": cd_ref,
        "cd_ref_source": "Schiller-Naumann 24/Re*(1+0.15*Re^0.687) at Re=1000",
        "cd_mean": cd_mean,
        "cd_prev": cd_prev,
        "drift_pct": drift_pct,
        "cd_std": cd_std,
        "cl_mean": cl_mean,
        "cs_mean": cs_mean,
        "rel_err": rel_err,
        "rel_err_pct": rel_err * 100.0,
        "mass_drift_ppm": mass_drift_ppm,
        "n_window": n_win,
        "window_steps": [win[0]["step"], win[-1]["step"]] if win else None,
        "device": str(dev),
        "wall_s": time.time() - t0,
        "seed": seed,
    }
    result = {"meta": meta, "history": hist}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=2)
    print("written", out_path)
    print(
        f"Cd_mean={cd_mean:.6f}  ref={cd_ref:.6f}  rel_err={rel_err * 100:+.3f}%  "
        f"drift={drift_pct:+.4f}%  n_win={n_win}"
    )
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--D", type=int, default=40)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--lat", type=float, default=4.0)
    ap.add_argument("--up", type=float, default=5.0)
    ap.add_argument("--down", type=float, default=10.0)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--ulb", type=float, default=0.05)
    ap.add_argument("--treat", choices=["hard", "noneq"], default="hard")
    ap.add_argument("--sample", type=int, default=50)
    ap.add_argument("--cv_tail", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.tau is None:
        args.tau = 0.5 + 3.0 * args.ulb * args.D / 1000.0
    try:
        run_case(
            args.out,
            args.D,
            args.steps,
            args.lat,
            args.up,
            args.down,
            args.tau,
            args.ulb,
            args.treat,
            args.sample,
            args.cv_tail,
            args.seed,
        )
    except Exception as exc:
        import traceback

        print("RUN FAILED:", exc, flush=True)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
