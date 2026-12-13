#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN-REFINED — 球绕流阻力 Schiller-Naumann 阶梯 (Re=10/50/100).

One-click reproduce runner for the 3-arm drag ladder.  Reuses the TensorLBM
library public entrances only (no kernel is reimplemented here):

  * geometry   : parametric sphere, voxelised solid mask (GeneralSimEngine)
  * wall       : Bouzidi-Firdaouss-Lallemand interpolated (sub-cell smooth)
                 bounce-back  ->  removes the doubly-curved staircase bias
  * collision  : MRT (collide_mrt3d_low_memory)
  * far field  : free-stream Dirichlet inlet (x-), zero-gradient outlet (x+),
                 free-stream on the lateral faces (y±, z±)
  * force      : BFL per-link momentum ledger, LABORATORY frame
                 (bfl_force_ledger_sparse) — the pre-registered observable
  * mass       : correct_mass3d every 200 steps (drift control)

Why this configuration (root-cause notes from the failed round m31890):
  1. The previous round measured the force as ``2 * sum_q c_q f_q`` over ALL
     solid nodes (interior included).  Interior solid nodes carry stale
     populations in a bounce-back scheme, so the measured force is biased.
     The lab-frame BFL ledger sums only the fluid->solid boundary links.
  2. The previous round used U0=0.625 at Re=100 (Ma~1.1, supersonic) which
     breaks the incompressible LBM pressure field.  Here U0 is kept <= 0.1
     (Ma <= 0.17) by scaling nu per arm (Re = U0*D/nu held exactly).
  3. The previous round's 25M-cell domain was infeasible on CPU.  Here the
     domain is 7D lateral (1.6% area blockage, same as the in-repo verified
     Re=100 register) at D=20 -> 3.1M cells, ~1 s/step.

Reference (pre-registered, see case.json):
    Cd_ref(Re) = 24/Re * (1 + 0.15*Re**0.687)   (Schiller-Naumann 1933)
    Cd_ref(10)=4.151066  Cd_ref(50)=1.538096  Cd_ref(100)=1.091731

Usage (one-click reproduce, all three arms):
    PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-SN-REFINED/run.py \
        --Re 10,50,100 --out runs/sphere_drag_sn_refined.json
Single arm:
    PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-SN-REFINED/run.py \
        --Re 100 --out runs/sphere_drag_sn_refined_re100.json
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

# ---- device: CPU by default (this cluster is loong64, no CUDA); GPU opt-in ----
_DEV = os.environ.get("W8A_DEV", "cpu")
if not torch.cuda.is_available() and _DEV.startswith("cuda"):
    _DEV = "cpu"
os.environ["W8A_DEV"] = _DEV

# Ensure src is on path (repo-root relative, robust to cwd)
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from tensorlbm.bfl_common import (  # noqa: E402
    bfl_bounce_back_sparse,
    bfl_boundary_link_indices,
    bfl_force_ledger_sparse,
)
from tensorlbm.boundaries3d import (  # noqa: E402
    bounce_back_cells_3d,
    far_field_bc_3d,
)
from tensorlbm.general_sim import (  # noqa: E402
    CollisionModel,
    ForceMethod,
    GeneralSimConfig,
    GeneralSimEngine,
    GeometryConfig,
    GeometrySource,
    LatticeModel,
    OutputConfig,
    OutputFormat,
    PhysicsConfig,
    SolverConfig,
    WallTreatment,
)
from tensorlbm.interpolated_bc import compute_q_sphere  # noqa: E402
from tensorlbm.solver3d import (  # noqa: E402
    collide_mrt3d_low_memory,
    correct_mass3d,
    stream3d_roll,
)

# ---- CPU safety: no-op the CUDA-only bookkeeping when running on CPU ----
if not torch.cuda.is_available():
    torch.cuda.empty_cache = lambda: None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Per-arm lattice parameters.  Re = U0*D/nu is held exactly; U0 is kept <= 0.1
# (Ma <= 0.17) so the incompressible LBM pressure field stays valid.  nu is
# scaled per arm (higher nu at low Re) so the advective time D/U0 — and hence
# the step count to reach steady state — stays within the cluster time cap.
# ---------------------------------------------------------------------------
D_FIXED = 20
LAT, UP, DOWN = 3.0, 3.0, 4.0  # domain = (UP+1+DOWN)*D x (LAT+1+LAT)*D x (LAT+1+LAT)*D

# Re -> (nu, U0, steps).  steps ~= 10 * (D/U0)  (advective time across sphere).
ARM_PARAMS = {
    # steps ~= 7-9 * (D/U0) (advective time across the sphere); sized so each
    # arm fits the 2 h cluster cap at the measured ~1.8 s/step (3.1M cells).
    10: {"nu": 0.08, "U0": 0.04, "steps": 3600},
    50: {"nu": 0.04, "U0": 0.10, "steps": 2000},
    100: {"nu": 0.02, "U0": 0.10, "steps": 3600},
}


def cd_ref_family(re: float) -> float:
    """Schiller-Naumann drag correlation (pre-registered reference family)."""
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def build_engine_config(D: int, lat: float, up: float, down: float) -> GeneralSimConfig:
    """Sphere-in-box geometry, D3Q19, BFL wall, momentum-exchange force."""
    pad = (up, down, lat, lat, lat, lat)
    return GeneralSimConfig(
        name=f"lbm_sphere_sn_refined_D{D}",
        geometry=GeometryConfig(
            source=GeometrySource.PARAMETRIC_SPHERE,
            sphere_radius=0.5,
            sphere_center=(0.0, 0.0, 0.0),
        ),
        physics=PhysicsConfig(
            density=1000.0,
            viscosity=1.0e-6,
            inlet_velocity=1.0e-4,
            reference_length=1.0,
        ),
        solver=SolverConfig(
            lattice=LatticeModel.D3Q19,
            collision=CollisionModel.MRT,
            resolution=D,
            domain_padding=pad,
            max_steps=10,
            snapshot_interval=10**9,
            force_sample_interval=50,
            device=torch.device(_DEV),
            wall_treatment=WallTreatment.BOUNCE_BACK,
            mass_correction=True,
            mass_correction_interval=200,
            force_method=ForceMethod.MOMENTUM_EXCHANGE,
            mem_variant="wet_node",
        ),
        output=OutputConfig(
            directory="out",
            formats=[OutputFormat.NPY],
            save_macroscopic=False,
            save_forces=True,
        ),
    )


def run_arm(
    *,
    Re: int,
    D: int,
    steps: int,
    lat: float,
    up: float,
    down: float,
    nu: float,
    ulb: float,
    sample: int = 50,
    window_frac: float = 0.20,
    verbose: bool = True,
    save_field: str | None = None,
) -> tuple[dict, list]:
    """Run a single Re arm.  Returns (meta, history)."""
    cfg = build_engine_config(D, lat, up, down)
    engine = GeneralSimEngine(cfg)
    engine.setup()

    tau = 3.0 * nu + 0.5
    re_eff = ulb * D / nu
    R_lb = cfg.geometry.sphere_radius / (cfg.physics.reference_length / cfg.solver.resolution)
    dpS = 0.5 * ulb**2 * math.pi * R_lb**2  # dynamic-pressure reference area
    solid = engine.solid
    nz, ny, nx = solid.shape
    dx = cfg.physics.reference_length / cfg.solver.resolution
    cx_lb = (cfg.geometry.sphere_center[0] - engine.domain_phys[0]) / dx
    cy_lb = (cfg.geometry.sphere_center[1] - engine.domain_phys[2]) / dx
    cz_lb = (cfg.geometry.sphere_center[2] - engine.domain_phys[4]) / dx
    dev = torch.device(_DEV)

    # BFL interpolated smooth wall (fractional-distance q field)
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

    # main loop (library entrances only)
    bc_config = {"far_field_faces": ["y-", "y+", "z-", "z+"], "periodic_faces": []}
    far_field_fn = functools.partial(far_field_bc_3d, bc_config=bc_config)
    collide = lambda f: collide_mrt3d_low_memory(f, tau=tau)  # noqa: E731

    f = engine.f.clone()
    engine.f = None  # memory trim
    target_mass = float(f.sum().item())
    initial_mass = target_mass
    hist = []
    finite = True
    diverged_at = None
    sample_set = set(range(sample, steps + 1, sample))
    solid_idx = solid.reshape(-1).nonzero(as_tuple=True)[0]
    t0 = time.time()

    for step in range(1, steps + 1):
        # NoDynamics bookkeeping: preserve pre-collision values at solid cells
        f_solid_pre = f.reshape(19, -1)[:, solid_idx]
        f = collide(f)
        f.reshape(19, -1)[:, solid_idx] = f_solid_pre
        del f_solid_pre
        f = bounce_back_cells_3d(f, solid)
        f_pre_stream = f.clone()
        f = stream3d_roll(f)
        f = far_field_fn(f, ulb)
        force3, _ = bfl_force_ledger_sparse(f, f_pre_stream, links, force_frame="laboratory")
        f = bfl_bounce_back_sparse(f, f_pre_stream, links)
        if step in sample_set:
            hist.append(
                {
                    "step": step,
                    "cd": float(force3[0].item()) / dpS,
                    "cl": float(force3[1].item()) / dpS,
                    "cs": float(force3[2].item()) / dpS,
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
        if verbose and step % 1000 == 0:
            el = time.time() - t0
            print(
                f"  [Re={Re}] step {step}/{steps} ({el:.0f}s, {el / step * 1000:.0f} ms/step)",
                flush=True,
            )

    # ---- observable: window-mean Cd over the last `window_frac` of samples ----
    n_win = max(1, int(len(hist) * window_frac))
    win = hist[-n_win:]
    cd_window = sum(e["cd"] for e in win) / len(win)
    cd_prev = (
        sum(e["cd"] for e in hist[-2 * n_win : -n_win]) / n_win if len(hist) >= 2 * n_win else None
    )
    drift_pct = (cd_window - cd_prev) / cd_prev * 100.0 if cd_prev else None
    cd_ref = cd_ref_family(re_eff)
    err_pct = (cd_window - cd_ref) / cd_ref * 100.0

    meta = {
        "case": "LBM-SPHERE-DRAG-SN-REFINED",
        "route": "bfl",
        "collision": "mrt",
        "kernel": "sparse",
        "Re_target": Re,
        "D": D,
        "lat": lat,
        "up": up,
        "down": down,
        "tau": tau,
        "u_lb": ulb,
        "nu_lb": nu,
        "ma": ulb / math.sqrt(1.0 / 3.0),
        "re_eff": re_eff,
        "steps": steps if finite else diverged_at,
        "diverged": not finite,
        "domain_lu": [nz, ny, nx],
        "dpS": dpS,
        "R_lb": R_lb,
        "center_lu": [cz_lb, cy_lb, cx_lb],
        "blockage_area": math.pi * R_lb**2 / (ny * nz),
        "bfl_links": n_links,
        "q_min": q_min,
        "q_max": q_max,
        "cd_ref": cd_ref,
        "cd_window": cd_window,
        "cd_prev_window": cd_prev,
        "drift_pct": drift_pct,
        "n_samples": len(hist),
        "n_window": n_win,
        "err_pct": err_pct,
        "within_tol": abs(err_pct) <= 8.0,
        "mass_drift_ppm": (
            (float(f.sum().item()) - initial_mass) / initial_mass * 1e6 if finite else None
        ),
        "wall_s": time.time() - t0,
    }
    if save_field is not None:
        # macroscopic (rho, u) from the final distribution, for report figures
        from tensorlbm.d3q19 import macroscopic3d

        rho, ux, uy, uz = macroscopic3d(f)
        torch.save(
            {
                "rho": rho.cpu(),
                "ux": ux.cpu(),
                "uy": uy.cpu(),
                "uz": uz.cpu(),
                "solid": solid.cpu(),
                "Re": Re,
                "u_lb": ulb,
                "nu_lb": nu,
            },
            save_field,
        )
        if verbose:
            print(f"  saved field -> {save_field}", flush=True)

    if verbose:
        drift_str = "n/a" if drift_pct is None else f"{drift_pct:+.3f}%"
        print(
            f"[Re={Re}]  re_eff={re_eff:.3f}  Cd_window={cd_window:.6f}  "
            f"Cd_ref={cd_ref:.6f}  err={err_pct:+.3f}%  "
            f"within_8pct={abs(err_pct) <= 8.0}  drift={drift_str}",
            flush=True,
        )
    return meta, hist


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="runs/sphere_drag_sn_refined.json", help="output JSON path")
    ap.add_argument("--Re", default="10,50,100", help="comma-separated Re list")
    ap.add_argument("--D", type=int, default=D_FIXED)
    ap.add_argument("--steps", type=int, default=None, help="override steps for all arms")
    ap.add_argument("--lat", type=float, default=LAT)
    ap.add_argument("--up", type=float, default=UP)
    ap.add_argument("--down", type=float, default=DOWN)
    ap.add_argument("--sample", type=int, default=50)
    ap.add_argument("--window_frac", type=float, default=0.20)
    ap.add_argument("--save-field", default=None, help="save final (rho,u) field to this .pt path")
    args = ap.parse_args()

    re_list = [int(r) for r in args.Re.split(",") if r.strip()]
    out = {"case": "LBM-SPHERE-DRAG-SN-REFINED", "arms": {}}
    for Re in re_list:
        p = ARM_PARAMS[Re]
        steps = args.steps if args.steps is not None else p["steps"]
        print(f"=== Running Re={Re}  (nu={p['nu']}, U0={p['U0']}, steps={steps}) ===", flush=True)
        meta, hist = run_arm(
            Re=Re,
            D=args.D,
            steps=steps,
            lat=args.lat,
            up=args.up,
            down=args.down,
            nu=p["nu"],
            ulb=p["U0"],
            sample=args.sample,
            window_frac=args.window_frac,
            save_field=args.save_field,
        )
        out["arms"][f"Re{Re}"] = {"meta": meta, "history": hist}

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"written {args.out}", flush=True)


if __name__ == "__main__":
    main()
