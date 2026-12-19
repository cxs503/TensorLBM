#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN-RE25 — 球绕流 Re=25 阻力系数（Schiller-Naumann 对标）一键复现 runner.

Uniform flow past a sphere, Re = U*D/nu = 25 (steady, axisymmetric, low-Re regime).
Observable = total drag coefficient  Cd = Fx / (0.5 * rho * U^2 * pi * R^2),
read off the BFL per-link momentum ledger (laboratory frame) as the mean over
the last `window_frac` of the sampled steps.

Reference (pre-registered in case.json):
    Cd_ref(Re=25) = 24/25 * (1 + 0.15 * 25^0.687) = 2.2744597
    (Schiller & Naumann 1933, Eq. (1); cross-checks: S-N(0.681)=2.2493,
     Clift & Gauvin (1972) composite = 2.2749)

Reuses the TensorLBM library only (GeneralSimEngine setup + BFL sparse kernels);
no kernel is re-implemented here.

Checkpoint/resume (R3, m33117): the 360x360x400 spec-tier run exceeds the
single-job wall-clock budget on the shared GPU, so the runner supports
``--checkpoint`` (periodic state dump) and ``--resume`` (continue from a dump).
The checkpoint stores the full distribution ``f`` (CPU copy), the step counter,
the force history and the mass bookkeeping; resuming rebuilds the identical
engine/BFL-link geometry and continues the loop, so the concatenated history is
bit-identical to a single uninterrupted run.

Usage (one-click reproduce):
    PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-SN-RE25/run.py \
        --out runs/LBM-SPHERE-DRAG-SN-RE25/results.json
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import time

import torch

# ---- device: CUDA when present (GPU node), otherwise CPU ----
_DEV = os.environ.get("W8A_DEV", "cuda" if torch.cuda.is_available() else "cpu")
if not torch.cuda.is_available() and _DEV.startswith("cuda"):
    _DEV = "cpu"
os.environ["W8A_DEV"] = _DEV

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
    collide_bgk3d,
    collide_mrt3d_low_memory,
    correct_mass3d,
    stream3d_roll,
)


def cd_ref_family(re: float) -> float:
    """Schiller-Naumann (1933) drag correlation."""
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def build_engine_config(D: int, lat: float, up: float, down: float) -> GeneralSimConfig:
    pad = (up, down, lat, lat, lat, lat)
    return GeneralSimConfig(
        name=f"lbm_sphere_re25_D{D}",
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


def make_collider(kind: str, tau: float):
    """Library collision entrances only (BGK per spec; MRT available for cross-check)."""
    if kind == "bgk":
        return lambda f: collide_bgk3d(f, tau=tau)
    if kind == "mrt":
        return lambda f: collide_mrt3d_low_memory(f, tau=tau)
    raise ValueError(f"unknown collision {kind}")


def run_case(
    out_path: str,
    *,
    D: int,
    steps: int,
    lat: float,
    up: float,
    down: float,
    tau: float,
    ulb: float,
    collision: str = "bgk",
    sample: int = 10,
    window_frac: float = 0.20,
    tol: float = 0.08,
    resume: str | None = None,
    checkpoint: str | None = None,
    checkpoint_interval: int = 10000,
) -> dict:
    """Run the Re=25 sphere case and write a results JSON (meta + force history).

    ``resume``: path to a checkpoint (``torch.save`` dict with ``f``/``step``/
    ``hist``/``target_mass``/``initial_mass``); the loop continues from
    ``step+1`` with the identical engine/BFL geometry.
    ``checkpoint``: path to write periodic state dumps (every
    ``checkpoint_interval`` steps, overwriting the same file).
    """
    cfg = build_engine_config(D, lat, up, down)
    engine = GeneralSimEngine(cfg)
    engine.setup()

    nu_lb = (tau - 0.5) / 3.0
    re_eff = ulb * D / nu_lb
    R_lb = cfg.geometry.sphere_radius / (cfg.physics.reference_length / cfg.solver.resolution)
    dpS = 0.5 * ulb**2 * math.pi * R_lb**2  # dynamic pressure x reference area
    solid = engine.solid
    nz, ny, nx = solid.shape
    dx = cfg.physics.reference_length / cfg.solver.resolution
    cx_lb = (cfg.geometry.sphere_center[0] - engine.domain_phys[0]) / dx
    cy_lb = (cfg.geometry.sphere_center[1] - engine.domain_phys[2]) / dx
    cz_lb = (cfg.geometry.sphere_center[2] - engine.domain_phys[4]) / dx
    dev = torch.device(_DEV)

    # BFL interpolated smooth wall (fractional-distance q field) + sparse link list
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
    collide = make_collider(collision, tau)

    # ---- state: fresh start or resume from checkpoint -------
    if resume:
        ckpt = torch.load(resume, map_location="cpu", weights_only=False)
        f = ckpt["f"].to(dev)
        start_step = int(ckpt["step"]) + 1
        hist = list(ckpt["hist"])
        target_mass = float(ckpt["target_mass"])
        initial_mass = float(ckpt["initial_mass"])
        if start_step > steps:
            raise ValueError(f"resume step {ckpt['step']} >= requested steps {steps}")
        print(
            f"[resume] {resume}: step={ckpt['step']} n_hist={len(hist)} "
            f"target_mass={target_mass:.1f} -> continue at {start_step}",
            flush=True,
        )
    else:
        f = engine.f.clone()
        engine.f = None  # memory trim
        target_mass = float(f.sum().item())
        initial_mass = target_mass
        hist = []
        start_step = 1

    finite = True
    diverged_at = None
    sample_set = set(range(sample, steps + 1, sample))
    solid_idx = solid.reshape(-1).nonzero(as_tuple=True)[0]
    t0 = time.time()
    print(
        f"[setup] dev={_DEV} domain(nz,ny,nx)={nz},{ny},{nx} D={D} tau={tau} "
        f"u_lb={ulb} nu_lb={nu_lb:.6g} re_eff={re_eff:.4f} bfl_links={n_links} "
        f"q=[{q_min:.4f},{q_max:.4f}] start={start_step}",
        flush=True,
    )

    for step in range(start_step, steps + 1):
        # NoDynamics bookkeeping: preserve pre-collision values at solid cells
        f_solid_pre = f.reshape(19, -1)[:, solid_idx]
        f = collide(f)
        f.reshape(19, -1)[:, solid_idx] = f_solid_pre
        del f_solid_pre
        f = bounce_back_cells_3d(f, solid)
        f_pre_stream = f.clone()
        f = stream3d_roll(f)
        f = far_field_fn(f, ulb)
        force3, _ = bfl_force_ledger_sparse(f, f_pre_stream, links)
        f = bfl_bounce_back_sparse(f, f_pre_stream, links)
        if step in sample_set:
            cd = float(force3[0].item()) / dpS
            cl = float(force3[1].item()) / dpS
            cs = float(force3[2].item()) / dpS
            mass = float(f.sum().item())
            hist.append({"step": step, "cd": cd, "cl": cl, "cs": cs, "mass": mass})
            # stdout ledger line -> recoverable from the job log even if the job is killed
            print(f"S {step} {cd:.8f} {cl:.8f} {cs:.8f} {mass:.1f}", flush=True)
        del f_pre_stream
        if step % 200 == 0:
            f = correct_mass3d(f, target_mass)
        if step % 500 == 0 and not bool(torch.isfinite(f).all()):
            finite = False
            diverged_at = step
            break
        if checkpoint and step % checkpoint_interval == 0:
            os.makedirs(os.path.dirname(os.path.abspath(checkpoint)), exist_ok=True)
            torch.save(
                {
                    "f": f.detach().cpu(),
                    "step": step,
                    "hist": hist,
                    "target_mass": target_mass,
                    "initial_mass": initial_mass,
                },
                checkpoint,
            )
            print(f"[checkpoint] saved {checkpoint} at step {step}", flush=True)
        if step % 1000 == 0:
            el = time.time() - t0
            print(f"step {step}/{steps} ({el:.0f}s, {el / step * 1000:.1f} ms/step)", flush=True)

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
        "case": "LBM-SPHERE-DRAG-SN-RE25",
        "anchor": "BENCH-LBM-SPHERE-DRAG-SN-RE25",
        "route": "bfl",
        "collision": collision,
        "kernel": "sparse",
        "device": _DEV,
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
        "sample_every": sample,
        "n_samples": len(hist),
        "window_frac": window_frac,
        "n_window": n_win,
        "cd_ref": cd_ref,
        "cd_window": cd_window,
        "cd_prev_window": cd_prev,
        "drift_pct": drift_pct,
        "err_pct": err_pct,
        "tol_rel": tol,
        "within_tol": abs(err_pct) <= tol * 100.0,
        "cl_mean_window": sum(e["cl"] for e in win) / len(win),
        "cs_mean_window": sum(e["cs"] for e in win) / len(win),
        "mass_drift_ppm": (
            (float(f.sum().item()) - initial_mass) / initial_mass * 1e6 if finite else None
        ),
        "wall_s": time.time() - t0,
        "resumed_from": resume,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump({"meta": meta, "history": hist}, fh, indent=2)
    print(f"written {out_path}")
    print(
        f"D={D}  re_eff={re_eff:.3f}  Cd_window={cd_window:.6f}  "
        f"Cd_ref={cd_ref:.6f}  err={err_pct:+.3f}%  "
        f"within_tol={abs(err_pct) <= tol * 100.0}  ({meta['wall_s']:.0f}s)"
    )
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--D", type=int, default=40)
    ap.add_argument("--Re", type=float, default=25.0)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--lat", type=float, default=4.0)
    ap.add_argument("--up", type=float, default=4.0)
    ap.add_argument("--down", type=float, default=5.0)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--ulb", type=float, default=0.0125)
    ap.add_argument("--collision", choices=["bgk", "mrt"], default="bgk")
    ap.add_argument("--sample", type=int, default=10)
    ap.add_argument("--window_frac", type=float, default=0.20)
    ap.add_argument("--tol", type=float, default=0.08)
    ap.add_argument("--resume", default=None, help="checkpoint path to resume from")
    ap.add_argument("--checkpoint", default=None, help="checkpoint path to write")
    ap.add_argument("--checkpoint-interval", type=int, default=10000)
    ap.add_argument(
        "--quick", action="store_true", help="small-domain smoke check (not the verdict tier)"
    )
    args = ap.parse_args()

    # Re anchor: tau = 0.5 + 3*nu_lb, nu_lb = u_lb*D/Re  (D3Q19)
    if args.tau is None:
        args.tau = 0.5 + 3.0 * args.ulb * args.D / args.Re
    if args.quick:
        args.lat, args.up, args.down = 1.5, 1.5, 2.0
        args.steps = min(args.steps, 4000)
    run_case(
        args.out,
        D=args.D,
        steps=args.steps,
        lat=args.lat,
        up=args.up,
        down=args.down,
        tau=args.tau,
        ulb=args.ulb,
        collision=args.collision,
        sample=args.sample,
        window_frac=args.window_frac,
        tol=args.tol,
        resume=args.resume,
        checkpoint=args.checkpoint,
        checkpoint_interval=args.checkpoint_interval,
    )


if __name__ == "__main__":
    main()
