"""LBM-SPHERE-DRAG-SN-RE100 — 球绕流 Re=100 阻力系数（Schiller-Naumann 对标）一键复现 runner.

Reuses the TensorLBM library (GeneralSimEngine + BFL interpolated boundary +
wet-node momentum-exchange ledger).  No kernel is reimplemented here — only
library public entrances are called (grep rule: no collide/stream/equilibrium/
bounce/zou_he/far_field definitions in this file).

Physical target:  uniform flow past a sphere, Re = U·D/ν = 100 (sub-critical,
steady axisymmetric wake).  Observable = total drag coefficient
    Cd = Fx / (½ρU²·πR²)
measured on the BFL per-link momentum ledger (laboratory frame), window-mean
over the last `window_frac` of sampled steps.

Reference (pre-registered, see case.json):
    Cd_ref(Re=100) = 24/100·(1 + 0.15·100^0.687) = 1.0917310910948732
    (Schiller–Naumann 1933; cross: S-N(0.681)=1.06852, Clift–Gauvin=1.10923)

Design-param audit (from case.json):  the machine-entered tau=0.55 / u_in=0.02 /
nu_lb=0.002 do NOT combine to Re=100 (they give Re=48 or Re=400).  Per the
mission rule "设计值有误以核对值为准", this runner anchors Re=100 and uses the
repo-verified lattice params:  u_lb=0.05, D=40→tau=0.56 (nu=0.02),
D=60→tau=0.59 (nu=0.03), big domain lat3.0/up3.0/down4.0 (blockage 1.6%).
A `--quick` mode (small domain, fewer steps) is provided for CPU/CI
reproducibility checks; it is NOT the verdict tier.

Usage (one-click reproduce):
    PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-SN-RE100/run.py \
        --D 40 --out runs/sphere_re100_D40.json
    PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-SN-RE100/run.py \
        --D 60 --out runs/sphere_re100_D60.json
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

# ---- device: CPU by default (this cluster is loong64, no CUDA); GPU opt-in ----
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


def cd_ref_family(re: float) -> float:
    """Schiller–Naumann drag correlation (pre-registered reference family)."""
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def build_engine_config(D: int, lat: float, up: float, down: float) -> GeneralSimConfig:
    """Sphere-in-box geometry, D3Q19, BFL wall, wet-node MEM (library config)."""
    pad = (up, down, lat, lat, lat, lat)
    return GeneralSimConfig(
        name=f"lbm_sphere_re100_D{D}",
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
    """Library collision entrances only (BGK per spec; MRT for the verified tier)."""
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
    collision: str,
    kernel: str,
    sample: int = 50,
    window_frac: float = 0.20,
    treat: str = "hard",
) -> dict:
    """Run the Re=100 sphere case and write a results JSON (meta + force history)."""
    cfg = build_engine_config(D, lat, up, down)
    engine = GeneralSimEngine(cfg)
    engine.setup()

    nu_lb = (tau - 0.5) / 3.0
    re_eff = ulb * D / nu_lb
    R_lb = cfg.geometry.sphere_radius / (
        cfg.physics.reference_length / cfg.solver.resolution
    )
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
                f"link precompute mismatch: {links.n_links} vs {n_links}, "
                f"wrapped={links.n_wrapped}"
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
            print(f"step {step}/{steps} ({el:.0f}s, {el/step*1000:.0f} ms/step)", flush=True)

    # ---- observable: window-mean Cd over the last `window_frac` of samples ----
    n_win = max(1, int(len(hist) * window_frac))
    win = hist[-n_win:]
    cd_window = sum(e["cd"] for e in win) / len(win)
    cd_prev = (
        sum(e["cd"] for e in hist[-2 * n_win : -n_win]) / n_win
        if len(hist) >= 2 * n_win
        else None
    )
    drift_pct = (cd_window - cd_prev) / cd_prev * 100.0 if cd_prev else None
    cd_ref = cd_ref_family(re_eff)
    err_pct = (cd_window - cd_ref) / cd_ref * 100.0

    meta = {
        "case": "LBM-SPHERE-DRAG-SN-RE100",
        "route": "bfl",
        "collision": collision,
        "kernel": kernel,
        "treat": treat,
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
        "cd_ref": cd_ref,
        "cd_window": cd_window,
        "cd_prev_window": cd_prev,
        "drift_pct": drift_pct,
        "n_window": n_win,
        "err_pct": err_pct,
        "within_tol": abs(err_pct) <= 8.0,
        "mass_drift_ppm": (
            (float(f.sum().item()) - initial_mass) / initial_mass * 1e6 if finite else None
        ),
        "wall_s": time.time() - t0,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump({"meta": meta, "history": hist}, fh, indent=2)
    print(f"written {out_path}")
    print(
        f"D={D}  re_eff={re_eff:.3f}  Cd_window={cd_window:.6f}  "
        f"Cd_ref={cd_ref:.6f}  err={err_pct:+.3f}%  "
        f"within_8pct={abs(err_pct) <= 8.0}"
    )
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--D", type=int, default=40)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--lat", type=float, default=3.0)
    ap.add_argument("--up", type=float, default=3.0)
    ap.add_argument("--down", type=float, default=4.0)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--ulb", type=float, default=0.05)
    ap.add_argument("--collision", choices=["bgk", "mrt"], default="bgk")
    ap.add_argument("--kernel", choices=["dense", "sparse"], default="sparse")
    ap.add_argument("--sample", type=int, default=50)
    ap.add_argument("--window_frac", type=float, default=0.20)
    ap.add_argument("--quick", action="store_true", help="small-domain CPU/CI check (not verdict tier)")
    args = ap.parse_args()

    # Re=100 anchor: tau = 3·u_lb·D/Re + 0.5  (D3Q19 nu=(tau-0.5)/3)
    if args.tau is None:
        args.tau = 3.0 * args.ulb * args.D / 100.0 + 0.5
    if args.quick:
        # 2.5D×2.5D×2.5D box — fast CPU smoke, NOT the verdict tier
        args.lat, args.up, args.down = 1.25, 1.25, 1.25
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
        kernel=args.kernel,
        sample=args.sample,
        window_frac=args.window_frac,
    )


if __name__ == "__main__":
    main()
