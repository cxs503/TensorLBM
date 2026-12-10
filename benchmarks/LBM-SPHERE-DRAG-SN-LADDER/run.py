#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN-LADDER — 3D sphere drag vs the Schiller-Naumann / Clift
correlation ladder (Re = 10 / 50 / 100), one-click reproduce.

Anchor: BENCH-LBM-SPHERE-DRAG-SN-LADDER (mission 30774, round 1).

Solver chain (reuses the repo's verified W8-A BFL sparse route — no kernel is
reimplemented here, only library public entrances are called):
  * lattice D3Q19, collision MRT (``collide_mrt3d_low_memory``)
  * wall: Bouzidi interpolated (sub-cell smooth) bounce-back
    (``compute_q_sphere`` + ``bfl_bounce_back_sparse``)
  * force: BFL per-link momentum ledger — ``force_frame="laboratory"``
    (``bfl_force_ledger_sparse``) = PRIMARY observable (per spec);
    ``force_frame="wall"`` = cross-check (the wall frame is the BFL
    interpolation-correction term, which is ~10x smaller and is NOT the
    drag observable — it is kept only to expose the transparent-wall
    background in every run)
  * far-field BC on the four lateral faces (``far_field_bc_3d``)

Arms (spec ``params.arms``):
  * Re=10 : D=40, ladder box pad=1.5 (4D, transverse blockage 25 %), 3500 steps
  * Re=50 : D=40, ladder box pad=1.5 (4D, transverse blockage 25 %), 6000 steps
  * Re=100: D=40, SCORED arm = verified sphere_re100 geometry
            (lateral 3D, upstream 3D, downstream 4D, blockage 1.6 %), 12000 steps

Lattice params (spec ``nu_lb_rule``):  u_lb = 0.05, nu_lb = u_lb*D/Re,
tau = 0.5 + 3*nu_lb  ->  Re=10 tau=1.10, Re=50 tau=0.62, Re=100 tau=0.56.

Observable:  Cd = Fx / (0.5*u_lb^2 * pi*R_lb^2), window-mean over the LAST
100 samples (one sample every 10 steps).  An arm is SCORED only if the window
mean is stable to < 0.5 % (drift vs the preceding 100-sample window) AND
>= 200 samples were collected (spec ``statistical_convergence``).

Reference (pre-registered, see case.json):  Cd_ref(Re) = 24/Re*(1+0.15*Re^0.687)
  Re=10 -> 4.151065940489262   Re=50 -> 1.5380955536986358
  Re=100 -> 1.0917310910948732   (S-N 0.681 = 1.06852, Clift-Gauvin = 1.10923)
Tolerance: rel_tol = 0.08 (8 %) on Cd, max over the ladder.

Pre-declared fallback (spec ``predeclared_fallback``):  if the cluster 2 h hard
cap is hit, the arm is downgraded to report-only with the partial-step history
as evidence and the case is recorded as honest-FAIL.  The reference values and
the tolerance are NEVER relaxed.  To make the partial history recoverable, the
force ledger is flushed to ``<out>.partial.json`` every ``--flush`` steps.

Usage (one-click reproduce, all three arms):
    PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-SN-LADDER/run.py \
        --out runs/sphere_drag_sn_ladder.json
Single arm (for separate cluster jobs):
    PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-SN-LADDER/run.py \
        --arm 100 --out runs/sphere_drag_sn_ladder_re100.json
Tiny pipeline check (NOT a verdict tier):
    PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-SN-LADDER/run.py --smoke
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

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

# ---- device: CPU by default (the cluster is loong64, no CUDA); GPU opt-in ----
_DEV = os.environ.get("LADDER_DEV", "cpu")
if not torch.cuda.is_available() and _DEV.startswith("cuda"):
    _DEV = "cpu"
os.environ["LADDER_DEV"] = _DEV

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
    stream3d,
    stream3d_roll,
)

# ---- CPU safety: no-op the CUDA-only bookkeeping when running on CPU ----
if not torch.cuda.is_available():
    torch.cuda.empty_cache = lambda: None  # type: ignore[assignment]


# --------------------------------------------------------------------------- #
# reference family (pre-registered)
# --------------------------------------------------------------------------- #
def cd_ref_family(re: float) -> float:
    """Schiller-Naumann (1933) drag correlation, exponent 0.687 (primary anchor)."""
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def cd_ref_cross(re: float) -> dict:
    """Cross references (disclosure, not scoring): S-N 0.681 and Clift-Gauvin."""
    return {
        "schiller_naumann_0681": 24.0 / re * (1.0 + 0.15 * re**0.681),
        "clift_gauvin": 24.0 / re * (1.0 + 0.1315 * re**0.72),
    }


# --------------------------------------------------------------------------- #
# arm table (spec params.arms)
# --------------------------------------------------------------------------- #
# domain: "ladder" = pad 1.5 on all six faces (4D box);
#         "verified" = lat 3D / up 3D / down 4D (the W8-A verified geometry).
ARMS = {
    10: {"D": 40, "steps": 3500, "domain": "ladder"},
    50: {"D": 40, "steps": 6000, "domain": "ladder"},
    100: {"D": 40, "steps": 12000, "domain": "verified"},
}
U_LB = 0.05


def arm_tau(re: float, d: int) -> float:
    """tau = 0.5 + 3*nu_lb with nu_lb = u_lb*D/Re (spec nu_lb_rule)."""
    nu_lb = U_LB * d / re
    return 0.5 + 3.0 * nu_lb


def arm_pad(domain: str):
    """6-tuple domain padding in units of D, order (x-, x+, y-, y+, z-, z+).

    Flow is in +x (upstream x-, downstream x+).  'ladder' -> 1.5D all faces
    (4D box); 'verified' -> up 3D / down 4D streamwise, lat 3D lateral.
    """
    if domain == "ladder":
        return (1.5, 1.5, 1.5, 1.5, 1.5, 1.5)
    if domain == "verified":
        return (3.0, 4.0, 3.0, 3.0, 3.0, 3.0)
    raise ValueError(f"unknown domain {domain}")


# --------------------------------------------------------------------------- #
# engine setup (library entrances only)
# --------------------------------------------------------------------------- #
def build_engine_config(re: float, d: int, domain: str) -> GeneralSimConfig:
    pad = arm_pad(domain)
    return GeneralSimConfig(
        name=f"lbm_sphere_drag_sn_ladder_re{re:g}_d{d}",
        geometry=GeometryConfig(
            source=GeometrySource.PARAMETRIC_SPHERE,
            sphere_radius=0.5,
            sphere_center=(0.0, 0.0, 0.0),
        ),
        physics=PhysicsConfig(
            density=1000.0,
            viscosity=1.0e-6,
            inlet_velocity=U_LB,
            reference_length=1.0,
        ),
        solver=SolverConfig(
            lattice=LatticeModel.D3Q19,
            collision=CollisionModel.MRT,
            resolution=d,
            domain_padding=pad,
            max_steps=10,
            snapshot_interval=10**9,
            force_sample_interval=10,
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


# --------------------------------------------------------------------------- #
# one arm
# --------------------------------------------------------------------------- #
def run_arm(
    out_path: str,
    *,
    re: float,
    d: int,
    steps: int,
    domain: str,
    sample: int = 10,
    window: int = 100,
    flush: int = 1000,
    stability_pct: float = 0.5,
    min_samples: int = 200,
) -> dict:
    cfg = build_engine_config(re, d, domain)
    engine = GeneralSimEngine(cfg)
    engine.setup()

    tau = arm_tau(re, d)
    nu_lb = (tau - 0.5) / 3.0
    re_eff = U_LB * d / nu_lb
    R_lb = cfg.geometry.sphere_radius / (cfg.physics.reference_length / cfg.solver.resolution)
    dpS = 0.5 * U_LB**2 * math.pi * R_lb**2  # dynamic-pressure reference area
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
    stream_fn = stream3d_roll if os.environ.get("LADDER_STREAM", "roll") == "roll" else stream3d

    f = engine.f.clone()
    engine.f = None  # memory trim
    target_mass = float(f.sum().item())
    initial_mass = target_mass
    hist = []
    finite = True
    diverged_at = None
    sample_set = set(range(sample, steps + 1, sample))
    solid_idx = solid.reshape(-1).nonzero(as_tuple=True)[0]
    partial_path = os.path.abspath(out_path) + ".partial.json"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    t0 = time.time()

    def _flush_partial(done: bool) -> None:
        payload = {
            "arm": f"Re{re:g}",
            "steps_done": step,
            "steps_requested": steps,
            "complete": done,
            "diverged": not finite,
            "history": hist,
        }
        tmp = partial_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(payload, fh)
        os.replace(tmp, partial_path)

    step = 0
    for step in range(1, steps + 1):
        # NoDynamics bookkeeping: preserve pre-collision values at solid cells
        f_solid_pre = f.reshape(19, -1)[:, solid_idx]
        f = collide(f)
        f.reshape(19, -1)[:, solid_idx] = f_solid_pre
        del f_solid_pre
        f = bounce_back_cells_3d(f, solid)
        f_pre_stream = f.clone()
        f = stream_fn(f)
        f = far_field_fn(f, U_LB)
        force_lab, _ = bfl_force_ledger_sparse(f, f_pre_stream, links, force_frame="laboratory")
        force_wall, _ = bfl_force_ledger_sparse(f, f_pre_stream, links, force_frame="wall")
        f = bfl_bounce_back_sparse(f, f_pre_stream, links)
        if step in sample_set:
            hist.append(
                {
                    "step": step,
                    "cd": float(force_lab[0].item()) / dpS,
                    "cd_wall": float(force_wall[0].item()) / dpS,
                    "cl": float(force_wall[1].item()) / dpS,
                    "cs": float(force_wall[2].item()) / dpS,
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
        if step % flush == 0:
            _flush_partial(done=False)
            el = time.time() - t0
            print(
                f"[Re{re:g}] step {step}/{steps} ({el:.0f}s, {el / step * 1000:.0f} ms/step, "
                f"n_samples={len(hist)})",
                flush=True,
            )

    _flush_partial(done=finite and step >= steps)

    # ---- observable: window-mean Cd over the last `window` samples ----
    n = len(hist)
    win = hist[-window:] if n >= window else hist
    cd_window = sum(e["cd"] for e in win) / len(win)
    if n >= 2 * window:
        prev = hist[-2 * window : -window]
        cd_prev = sum(e["cd"] for e in prev) / len(prev)
        drift_pct = (cd_window - cd_prev) / cd_prev * 100.0
    else:
        cd_prev = None
        drift_pct = None
    cd_ref = cd_ref_family(re_eff)
    err_pct = (cd_window - cd_ref) / cd_ref * 100.0
    rel_error = abs(cd_window - cd_ref) / cd_ref

    # scoring gate (spec statistical_convergence)
    stable = drift_pct is not None and abs(drift_pct) < stability_pct
    enough = n >= min_samples
    scored = stable and enough and finite and step >= steps

    meta = {
        "case": "LBM-SPHERE-DRAG-SN-LADDER",
        "arm": f"Re{re:g}",
        "route": "bfl_sparse_mrt",
        "collision": "MRT",
        "kernel": "sparse",
        "domain": domain,
        "D": d,
        "tau": tau,
        "u_lb": U_LB,
        "nu_lb": nu_lb,
        "re_eff": re_eff,
        "steps_requested": steps,
        "steps_done": step if finite else diverged_at,
        "diverged": not finite,
        "domain_lu": [nz, ny, nx],
        "total_cells": int(nz * ny * nx),
        "dpS": dpS,
        "R_lb": R_lb,
        "center_lu": [cz_lb, cy_lb, cx_lb],
        "blockage": math.pi * R_lb**2 / (ny * nz),
        "bfl_links": n_links,
        "q_min": q_min,
        "q_max": q_max,
        "sample_interval": sample,
        "window": window,
        "n_samples": n,
        "cd_ref": cd_ref,
        "cd_ref_cross": cd_ref_cross(re_eff),
        "cd_window": cd_window,
        "cd_wall_window": sum(e["cd_wall"] for e in win) / len(win)
        if "cd_wall" in win[0]
        else None,
        "cd_prev_window": cd_prev,
        "drift_pct": drift_pct,
        "stable": stable,
        "enough_samples": enough,
        "scored": scored,
        "err_pct": err_pct,
        "rel_error": rel_error,
        "within_tol": rel_error <= 0.08,
        "mass_drift_ppm": (
            (float(f.sum().item()) - initial_mass) / initial_mass * 1e6 if finite else None
        ),
        "wall_s": round(time.time() - t0, 1),
        "ms_per_step": round((time.time() - t0) / max(step, 1) * 1000.0, 3),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump({"meta": meta, "history": hist}, fh, indent=2)
    print(f"written {out_path}", flush=True)
    print(
        f"Re={re:g}  re_eff={re_eff:.3f}  Cd_window={cd_window:.6f}  "
        f"Cd_ref={cd_ref:.6f}  err={err_pct:+.3f}%  "
        f"drift={drift_pct if drift_pct is None else round(drift_pct, 4)}%  "
        f"n_samples={n}  scored={scored}  within_8pct={rel_error <= 0.08}",
        flush=True,
    )
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="output JSON path (all arms) or per-arm")
    ap.add_argument(
        "--arm", type=int, default=None, help="run a single arm: 10/50/100 (default all)"
    )
    ap.add_argument("--steps", type=int, default=None, help="override steps for the arm(s)")
    ap.add_argument("--sample", type=int, default=10, help="force sample interval (spec: 10)")
    ap.add_argument("--window", type=int, default=100, help="scoring window in samples (spec: 100)")
    ap.add_argument(
        "--flush", type=int, default=1000, help="partial-history flush interval (steps)"
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="tiny 300-step Re=10 pipeline check (NOT a verdict tier)",
    )
    args = ap.parse_args()

    if args.smoke:
        meta = run_arm(
            args.out,
            re=10.0,
            d=40,
            steps=300,
            domain="ladder",
            sample=args.sample,
            window=args.window,
            flush=100,
        )
        return 0 if meta["diverged"] is False else 1

    if args.arm is not None:
        if args.arm not in ARMS:
            ap.error("--arm must be one of 10/50/100")
        spec = ARMS[args.arm]
        steps = args.steps or spec["steps"]
        run_arm(
            args.out,
            re=float(args.arm),
            d=spec["D"],
            steps=steps,
            domain=spec["domain"],
            sample=args.sample,
            window=args.window,
            flush=args.flush,
        )
        return 0

    # all arms -> per-arm files + one combined results file at <out>
    metas = []
    for re in (10, 50, 100):
        spec = ARMS[re]
        steps = args.steps or spec["steps"]
        per_arm = f"{os.path.abspath(args.out)}.re{re}.json"
        m = run_arm(
            per_arm,
            re=float(re),
            d=spec["D"],
            steps=steps,
            domain=spec["domain"],
            sample=args.sample,
            window=args.window,
            flush=args.flush,
        )
        metas.append(m)
    with open(os.path.abspath(args.out), "w") as fh:
        json.dump({"benchmark": "LBM-SPHERE-DRAG-SN-LADDER", "arms": metas}, fh, indent=2)
    print(f"combined -> {os.path.abspath(args.out)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
