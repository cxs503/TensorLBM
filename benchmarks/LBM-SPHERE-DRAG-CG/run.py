#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-CG — sphere drag C_D(Re) vs the Clift-Gauvin correlation.

Reuses the TensorLBM library (GeneralSimEngine + BFL interpolated boundary +
wet-node momentum-exchange ledger).  No kernel is reimplemented here — only
library public entrances are called (grep rule: no collide/stream/equilibrium/
bounce/zou_he/far_field definitions in this file).

Physical target:  uniform flow past a sphere at Re = 10 / 50 / 100 / 200
(sub-critical, steady axisymmetric wake).  Observable = total drag coefficient
    Cd = Fx / (1/2 rho U^2 pi R^2)
measured on the BFL per-link momentum ledger (laboratory frame), window-mean
over the last `window_frac` of sampled steps.

Reference (Clift-Gauvin, Clift, Grace & Weber 1978, Ch. 2 sphere-drag chart):
    Cd = 24/Re (1 + 0.1315 Re^(0.82 - 0.05 log10 Re))
    -- the repo's established cross-reference form, see
    benchmarks/verified/sphere_re100/result.json -> cross_references.clift_gauvin
    (= 1.1092345787735252 at Re = 100).

One-click reproduce::

    PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-CG/run.py \
        --Re 10,50,100,200 --D 20 --out artifacts/LBM-SPHERE-DRAG-CG/results.json

Writes ``<out>/results.json`` (zero-hand-copy source for the verdict) and
per-case ``<out>/case_<tag>.json`` (meta + force history).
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

# ---- device: default CPU (this cluster is loong64, no CUDA); GPU opt-in ----
_DEV = os.environ.get("W8A_DEV", "cpu")
if not torch.cuda.is_available() and _DEV.startswith("cuda"):
    _DEV = "cpu"
os.environ["W8A_DEV"] = _DEV

from tensorlbm.bfl_common import (  # noqa: E402
    bfl_bounce_back_sparse,
    bfl_boundary_link_indices,
    bfl_force_ledger_sparse,
)
from tensorlbm.bfl_d3q19 import bouzidi_bounce_back_d3q19  # noqa: E402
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
    collide_bgk3d,
    collide_mrt3d_low_memory,
    correct_mass3d,
    stream3d,
    stream3d_roll,
)

# ---- CPU safety: no-op the CUDA-only bookkeeping when running on CPU ----
if not torch.cuda.is_available():
    torch.cuda.empty_cache = lambda: None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Reference: Clift-Gauvin correlation (Clift, Grace & Weber 1978, Ch. 2)
#   Cd = 24/Re (1 + 0.1315 Re^(0.82 - 0.05 log10 Re))
# This is the repo's established cross-reference form (used in
# benchmarks/d3q27_activation/run_sphere_compare.py and
# benchmarks/verified/sphere_re100/verify.py).  It is the standard
# "Clift-Gauvin" drag curve for a smooth sphere in a uniform stream.
# ---------------------------------------------------------------------------
def cd_clift_gauvin(re: float) -> float:
    """Clift-Gauvin sphere-drag correlation (dimensionless C_D)."""
    return 24.0 / re * (1.0 + 0.1315 * re ** (0.82 - 0.05 * math.log10(re)))


def cd_schiller_naumann(re: float) -> float:
    """Schiller-Naumann (1933) — cross-check only, not the scoring reference."""
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def build_engine_config(D: int, lat: float, up: float, down: float) -> GeneralSimConfig:
    """Sphere-in-box geometry, D3Q19, BFL wall, wet-node MEM (library config)."""
    pad = (up, down, lat, lat, lat, lat)
    return GeneralSimConfig(
        name=f"lbm_sphere_drag_cg_D{D}",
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
            formats=[],
            save_macroscopic=False,
            save_forces=True,
        ),
    )


def make_collider(kind: str, tau: float):
    """Library collision entrances only (BGK / MRT)."""
    if kind == "bgk":
        return lambda f: collide_bgk3d(f, tau=tau)
    if kind == "mrt":
        return lambda f: collide_mrt3d_low_memory(f, tau=tau)
    raise ValueError(f"unknown collision {kind}")


def run_case(
    out_path: str,
    *,
    re: float,
    D: int,
    steps: int,
    lat: float,
    up: float,
    down: float,
    ulb: float,
    collision: str,
    kernel: str,
    sample: int = 50,
    window_frac: float = 0.20,
    save_field: bool = False,
) -> dict:
    """Run one sphere-drag case at a given Re and write a results JSON."""
    # Lattice viscosity from the Re definition:  Re = u_lb * D / nu_lb
    nu_lb = ulb * D / re
    tau = 0.5 + 3.0 * nu_lb
    cfg = build_engine_config(D, lat, up, down)
    engine = GeneralSimEngine(cfg)
    engine.setup()

    re_eff = ulb * D / nu_lb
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
    if kernel == "sparse":
        links = bfl_boundary_link_indices(bfl_mask, bfl_q, lattice="D3Q19")
        if links.n_links != n_links or links.n_wrapped != 0:
            raise RuntimeError(
                f"link precompute mismatch: {links.n_links} vs {n_links}, wrapped={links.n_wrapped}"
            )
        q_min = float(links.link_q.min().item())
        q_max = float(links.link_q.max().item())
        del bfl_mask, bfl_q
    else:
        links = None
        q_min = float(bfl_q[1:][bfl_mask[1:]].min().item())
        q_max = float(bfl_q[1:][bfl_mask[1:]].max().item())
        del bfl_q

    # main loop (library entrances only)
    bc_config = {"far_field_faces": ["y-", "y+", "z-", "z+"], "periodic_faces": []}
    far_field_fn = functools.partial(far_field_bc_3d, bc_config=bc_config)
    collide = make_collider(collision, tau)
    stream_fn = stream3d_roll if os.environ.get("W8A_STREAM", "roll") == "roll" else stream3d

    f = engine.f.clone()
    engine.f = None  # memory trim
    target_mass = float(f.sum().item())
    initial_mass = target_mass
    hist = []
    finite = True
    diverged_at = None
    sample_set = set(range(sample, steps + 1, sample))
    sm = solid.unsqueeze(0).expand_as(f)
    solid_idx = solid.reshape(-1).nonzero(as_tuple=True)[0]
    t0 = time.time()

    for step in range(1, steps + 1):
        if kernel == "sparse":
            # NoDynamics bookkeeping: preserve pre-collision values at solid cells
            f_solid_pre = f.reshape(19, -1)[:, solid_idx]
            f = collide(f)
            f.reshape(19, -1)[:, solid_idx] = f_solid_pre
            del f_solid_pre
        else:
            f_pre = f.clone()
            f = collide(f)
            for q in range(f.shape[0]):
                f[q] = torch.where(sm[q], f_pre[q], f[q])
            del f_pre
        f = bounce_back_cells_3d(f, solid)
        f_pre_stream = f.clone()
        f = stream_fn(f)
        f = far_field_fn(f, ulb)
        if kernel == "sparse":
            force3, _ = bfl_force_ledger_sparse(f, f_pre_stream, links)
            f = bfl_bounce_back_sparse(f, f_pre_stream, links)
        else:
            f, force3 = bouzidi_bounce_back_d3q19(
                f, f_pre_stream, bfl_mask, bfl_q, return_force=True
            )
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
        if step % 2000 == 0:
            el = time.time() - t0
            print(f"  step {step}/{steps} ({el:.0f}s, {el / step * 1000:.0f} ms/step)", flush=True)

    # ---- optional: save the final macroscopic field (report figure) ----
    if save_field and finite:
        from tensorlbm.d3q19 import macroscopic3d
        rho, ux, uy, uz = macroscopic3d(f)
        npz = os.path.join(os.path.dirname(os.path.abspath(out_path)), "final_field.npz")
        import numpy as _np
        _np.savez_compressed(
            npz,
            rho=rho.cpu().numpy(),
            ux=ux.cpu().numpy(),
            uy=uy.cpu().numpy(),
            uz=uz.cpu().numpy(),
            solid=solid.cpu().numpy(),
        )
        meta["field_npz"] = npz

    # ---- observable: window-mean Cd over the last `window_frac` of samples ----
    n_win = max(1, int(len(hist) * window_frac))
    win = hist[-n_win:]
    cd_window = sum(e["cd"] for e in win) / len(win)
    cd_prev = (
        sum(e["cd"] for e in hist[-2 * n_win : -n_win]) / n_win if len(hist) >= 2 * n_win else None
    )
    drift_pct = (cd_window - cd_prev) / cd_prev * 100.0 if cd_prev else None
    cd_ref_cg = cd_clift_gauvin(re_eff)
    cd_ref_sn = cd_schiller_naumann(re_eff)
    err_pct_cg = (cd_window - cd_ref_cg) / cd_ref_cg * 100.0
    err_pct_sn = (cd_window - cd_ref_sn) / cd_ref_sn * 100.0

    meta = {
        "case": "LBM-SPHERE-DRAG-CG",
        "route": "bfl",
        "collision": collision,
        "kernel": kernel,
        "D": D,
        "lat": lat,
        "up": up,
        "down": down,
        "tau": tau,
        "u_lb": ulb,
        "nu_lb": nu_lb,
        "re_eff": re_eff,
        "steps": steps if finite else diverged_at,
        "diverged": not finite,
        "domain_lu": [nz, ny, nx],
        "dpS": dpS,
        "R_lb": R_lb,
        "center_lu": [cz_lb, cy_lb, cx_lb],
        "blockage": math.pi * R_lb**2 / (ny * nz),
        "bfl_links": n_links,
        "q_min": q_min,
        "q_max": q_max,
        "cd_ref_clift_gauvin": cd_ref_cg,
        "cd_ref_schiller_naumann": cd_ref_sn,
        "cd_window": cd_window,
        "cd_prev_window": cd_prev,
        "drift_pct": drift_pct,
        "n_window": n_win,
        "err_pct_cg": err_pct_cg,
        "err_pct_sn": err_pct_sn,
        "within_5pct_cg": abs(err_pct_cg) <= 5.0,
        "mass_drift_ppm": (
            (float(f.sum().item()) - initial_mass) / initial_mass * 1e6 if finite else None
        ),
        "wall_s": time.time() - t0,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump({"meta": meta, "history": hist}, fh, indent=2)
    print(
        f"  Re={re_eff:.3f}  D={D}  Cd_window={cd_window:.6f}  "
        f"Cd_ref_CG={cd_ref_cg:.6f}  err_CG={err_pct_cg:+.3f}%  "
        f"within_5pct={abs(err_pct_cg) <= 5.0}",
        flush=True,
    )
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--Re", default="10,50,100,200", help="comma-separated Re list")
    ap.add_argument("--D", type=int, default=20, help="lattice cells across the diameter")
    ap.add_argument("--steps", type=int, default=None, help="override steps for all cases")
    ap.add_argument("--lat", type=float, default=3.0)
    ap.add_argument("--up", type=float, default=3.0)
    ap.add_argument("--down", type=float, default=4.0)
    ap.add_argument("--ulb", type=float, default=0.05, help="lattice inlet velocity")
    ap.add_argument("--collision", choices=["bgk", "mrt"], default="mrt")
    ap.add_argument("--kernel", choices=["dense", "sparse"], default="sparse")
    ap.add_argument("--sample", type=int, default=50)
    ap.add_argument("--window_frac", type=float, default=0.20)
    ap.add_argument("--out", default="artifacts/LBM-SPHERE-DRAG-CG/results.json")
    ap.add_argument("--smoke", action="store_true", help="tiny 200-step Re=100 D=8 pipeline check")
    ap.add_argument("--save-field", action="store_true", help="save final macroscopic field (report figure)")
    args = ap.parse_args()

    if args.smoke:
        res_list = [100.0]
        steps = 200
        D = 8
    else:
        res_list = [float(x) for x in args.Re.split(",") if x.strip()]
        D = args.D
        # per-Re step budget: higher Re needs a longer wake-fill / convergence window
        default_steps = {10: 4000, 50: 6000, 100: 8000, 200: 10000}

    out_root = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_root, exist_ok=True)
    results = []
    for re in res_list:
        tag = f"re{re:g}_D{D}"
        steps = args.steps if args.steps is not None else (
            200 if args.smoke else default_steps.get(int(round(re)), 8000)
        )
        print(f"=== LBM-SPHERE-DRAG-CG {tag} steps={steps} ===", flush=True)
        case_out = os.path.join(out_root, f"case_{tag}.json")
        rec = run_case(
            case_out,
            re=re,
            D=D,
            steps=steps,
            lat=args.lat,
            up=args.up,
            down=args.down,
            ulb=args.ulb,
            collision=args.collision,
            kernel=args.kernel,
            sample=args.sample,
            window_frac=args.window_frac,
            save_field=args.save_field,
        )
        results.append(rec)

    payload = {
        "benchmark": "LBM-SPHERE-DRAG-CG",
        "anchor": "CAP-SPHERE-RESISTANCE",
        "reference": "Clift-Gauvin (Clift, Grace & Weber 1978) Cd = 24/Re (1 + 0.1315 Re^(0.82-0.05 log10 Re))",
        "tolerance_pct": 5.0,
        "smoke": bool(args.smoke),
        "cases": results,
    }
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"results -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
