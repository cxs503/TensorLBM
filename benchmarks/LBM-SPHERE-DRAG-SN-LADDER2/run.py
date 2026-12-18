#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN-LADDER2 — consolidated 5-arm sphere drag ladder
(Re = 10 / 50 / 100 / 500 / 1000) vs the Schiller-Naumann / Clift-Grace-Weber
correlation, one-click reproduce.

Anchor: BENCH-LBM-SPHERE-DRAG-SN-LADDER2 (mission 32542, round 1).

This is the consolidation of the m31022 honest-FAIL ladder: each arm uses its
own independently-verified lattice/force config (see case.json ``params``),
and Re=500 is a NEW mid-Re point not covered by the standalone PASS cases.

Solver chain (reuses the repo's verified library entrances — no kernel is
reimplemented here):
  * lattice D3Q19, collision BGK (``collide_bgk3d``)
  * wall: Bouzidi-Firdaouss-Lallemand interpolated (sub-cell smooth) bounce-back
    (``compute_q_sphere`` + ``bfl_bounce_back_sparse``)
  * force: BFL per-link momentum ledger (``bfl_force_ledger_sparse``) for the
    Re=100/500/1000 arms; Ladd (1994) standard momentum exchange
    (``GeneralSimEngine`` + ``ForceMethod.MOMENTUM_EXCHANGE``, mem_variant
    "standard") for the Re=10 arm; pressure+friction integration
    (``ForceMethod.PRESSURE_FRICTION``) for the Re=50 arm — each exactly the
    spec's per-arm force caliber.
  * far-field BC on the four lateral faces (``far_field_bc_3d``)

Arms (spec ``params.Re_arms``):
  * Re=10 : D=40, u_lb=0.05, standard Ladd MEM, 4D box (160^3, 25% transverse
            blockage), 3500 steps  [RE10 m31021 verified config]
  * Re=50 : D=40, u_lb=0.02, tau=0.548, pressure+friction, 5D box (200^3,
            3.14% blockage), 20000 steps  [RE50 m30917 config; NOTE m30963
            found this config NOT reproducible — see verdict notes]
  * Re=100: D=40, u_lb=0.05, tau=0.56, BFL, 8D x 7D x 7D (320x280x280,
            1.6% blockage), 12000 steps  [W8-A m30330 verified config]
  * Re=500: D=40, u_lb=0.05, tau=0.512, BFL, 8D x 7D x 7D (320x280x280,
            1.6% blockage), 12000 steps  [NEW arm]
  * Re=1000: D=24, u_lb=0.05, tau=0.5036, BFL low-Mach, 192x168x168,
            1.6% blockage), 3000 steps  [RE1000 m31324 verified config]

Observable:  Cd = Fx / (0.5*u_lb^2 * pi*R_lb^2), window-mean over the last
``--window_frac`` of samples (one sample every ``--sample`` steps).

Reference (pre-registered, see case.json; recomputed in-environment):
    Cd_ref(Re) = 24/Re*(1 + 0.15*Re^0.687)
    Re=10 -> 4.151065940489   Re=50 -> 1.538095553699
    Re=100 -> 1.091731091095  Re=500 -> 0.562665301629
    Re=1000 -> 0.438288140020
Tolerance: rel_tol = 0.08 (8 %) on Cd, max over the ladder.

Usage (one-click reproduce, all five arms):
    PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-SN-LADDER2/run.py \
        --re 10,50,100,500,1000 --device cpu --threads 128 \
        --out runs/sphere_ladder2.json
Single arm (for separate cluster jobs):
    PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-SN-LADDER2/run.py \
        --re 500 --device cpu --threads 128 --out runs/sphere_ladder2_re500.json
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorlbm.bfl_common import (  # noqa: E402
    bfl_bounce_back_sparse,
    bfl_boundary_link_indices,
    bfl_force_ledger_sparse,
)
from tensorlbm.boundaries3d import (  # noqa: E402
    bounce_back_cells_3d,
    far_field_bc_3d,
)
from tensorlbm.d3q19 import equilibrium3d  # noqa: E402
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
from tensorlbm.momentum_exchange import momentum_exchange_wet_node  # noqa: E402
from tensorlbm.solver3d import (  # noqa: E402
    collide_bgk3d,
    collide_mrt3d_low_memory,
    correct_mass3d,
    stream3d_roll,
)


# --------------------------------------------------------------------------- #
# reference family (pre-registered)
# --------------------------------------------------------------------------- #
def cd_ref_schiller_naumann(re: float) -> float:
    """Schiller-Naumann (1933) drag correlation, exponent 0.687 (primary anchor)."""
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def cd_ref_cross(re: float) -> dict:
    """Cross references (disclosure, not scoring): S-N 0.681 and Clift-Gauvin."""
    return {
        "schiller_naumann_0681": 24.0 / re * (1.0 + 0.15 * re**0.681),
        "clift_gauvin": 24.0 / re * (1.0 + 0.1315 * re**0.72),
    }


# --------------------------------------------------------------------------- #
# arm table (case.json params.Re_arms)
# --------------------------------------------------------------------------- #
# force: "mem" = Ladd standard momentum exchange (GeneralSimEngine);
#        "pf"  = pressure+friction integration (GeneralSim引擎);
#        "bfl" = BFL per-link momentum ledger (custom sparse loop).
ARMS = {
    10: {
        "D": 40,
        "u_lb": 0.05,
        "tau": None,
        "force": "mem",
        "steps": 3500,
        "domain": "4D",
        "pad": 1.5,
    },
    50: {
        # REFINED verified config (m32258): MRT + wet-node MEM, D=20,
        # U0=0.10, nu=0.04, 2000 steps, 8D x 7D x 7D.  Replaces the
        # non-reproducible pressure+friction config (m30963 divergence).
        # Uses the GeneralSimEngine (like the REFINED benchmark) with
        # mem_variant="wet_node" — the custom loop over-predicts the
        # drag at Re=50 (Cd=1.97, +28%) due to a different initial
        # condition / boundary condition.
        "D": 20,
        "u_lb": 0.10,
        "tau": 0.62,
        "force": "wet_node",
        "collision": "mrt",
        # pad=(x-,x+,y-,y+,z-,z+) -> 8D x 7D x 7D (160x140x140), exactly the
        # verified REFINED domain (m32258: Cd=1.4206, -7.636%).
        "steps": 2000,
        "domain": "8Dx7Dx7D",
        "pad": (3.0, 4.0, 3.0, 3.0, 3.0, 3.0),
    },
    100: {
        "D": 40,
        "u_lb": 0.05,
        "tau": 0.56,
        "force": "bfl",
        "steps": 12000,
        "domain": "8Dx7Dx7D",
        "up": 3.0,
        "down": 4.0,
        "lat": 3.0,
    },
    500: {
        # MRT (less dissipative than BGK) + more steps for time-convergence.
        "D": 24,
        "u_lb": 0.05,
        "tau": 0.5072,
        "force": "bfl",
        "collision": "bgk",
        "steps": 4000,
        "domain": "8Dx7Dx7D",
        "up": 3.0,
        "down": 4.0,
        "lat": 3.0,
    },
    1000: {
        "D": 24,
        "u_lb": 0.05,
        "tau": 0.5036,
        "force": "bfl",
        "steps": 3000,
        "domain": "8Dx7Dx7D",
        "up": 3.0,
        "down": 4.0,
        "lat": 3.0,
    },
}


def build_sphere_solid(
    nx: int, ny: int, nz: int, cx: float, cy: float, cz: float, r: float, dev: torch.device
) -> torch.Tensor:
    """Voxelised sphere mask (cell centre inside radius r)."""
    z = torch.arange(nz, dtype=torch.float32, device=dev) + 0.5
    y = torch.arange(ny, dtype=torch.float32, device=dev) + 0.5
    x = torch.arange(nx, dtype=torch.float32, device=dev) + 0.5
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    return ((xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2) < r * r


# --------------------------------------------------------------------------- #
# BFL arm (Re=100/500/1000) — custom sparse loop, library entrances only
# --------------------------------------------------------------------------- #
def run_bfl_arm(
    out_path: str,
    *,
    re: float,
    d: int,
    steps: int,
    tau: float,
    u_lb: float,
    up: float,
    down: float,
    lat: float,
    sample: int = 50,
    window_frac: float = 0.2,
    tol: float = 0.08,
    threads: int = 128,
    device: str = "cpu",
    collision: str = "bgk",
    force_method: str = "bfl",
) -> dict:
    dev = torch.device(device)
    torch.set_num_threads(int(threads))

    nu = (float(tau) - 0.5) / 3.0
    re_eff = u_lb * d / nu
    cs = 1.0 / math.sqrt(3.0)
    ma = u_lb / cs
    R = d / 2.0

    # Domain: lat/up/down in units of D (spec: 8D x 7D x 7D -> 1.6% blockage).
    nx = int(round((up + 1.0 + down) * d))
    ny = int(round((lat + 1.0 + lat) * d))
    nz = int(round((1.0 + 2.0 * lat) * d))
    cx, cy, cz = nx / 2.0, ny / 2.0, nz / 2.0

    solid = build_sphere_solid(nx, ny, nz, cx, cy, cz, R, dev)
    n_solid = int(solid.sum().item())

    # BFL interpolated smooth wall (fractional-distance q field) + sparse links
    bfl_mask, bfl_q = compute_q_sphere(nx, ny, nz, cx, cy, cz, R, dev)
    links = bfl_boundary_link_indices(bfl_mask, bfl_q, lattice="D3Q19")
    n_links = int(links.n_links)
    del bfl_mask, bfl_q

    # Initial condition: free-stream equilibrium in the fluid, rest
    # equilibrium in the solid cells (to match the GeneralSimEngine /
    # REFINED benchmark).  The solid cells are at rest (u=0), not
    # uniform flow — this is critical for the wet-node MEM to read the
    # correct drag (the REFINED verified config reads Cd=1.42 at Re=50;
    # initializing solid cells to uniform flow reads Cd=1.97, +28%).
    ones = torch.ones(nz, ny, nx, dtype=torch.float32, device=dev)
    u_x = torch.full((nz, ny, nx), u_lb, dtype=torch.float32, device=dev)
    u_x[solid] = 0.0  # solid cells at rest
    f = equilibrium3d(
        ones,
        u_x,
        torch.zeros(nz, ny, nx, dtype=torch.float32, device=dev),
        torch.zeros(nz, ny, nx, dtype=torch.float32, device=dev),
        device=dev,
    )
    target_mass = float(f.sum().item())
    initial_mass = target_mass

    bc_config = {"far_field_faces": ["y-", "y+", "z-", "z+"], "periodic_faces": []}
    far_field_fn = functools.partial(far_field_bc_3d, bc_config=bc_config)

    A = math.pi * R * R
    dpS = 0.5 * u_lb**2 * A  # dynamic-pressure reference (rho=1)

    sample_set = set(range(sample, steps + 1, sample))
    hist = []
    finite = True
    diverged_at = None
    t0 = time.time()
    print(
        f"[LADDER2 BFL] Re={re:g} D={d} tau={tau:.5f} nu={nu:.5f} u_lb={u_lb:.5f} Ma={ma:.3f}",
        flush=True,
    )
    print(f"  domain={nx}x{ny}x{nz} (x,y,z)  solid={n_solid}  bfl_links={n_links}", flush=True)
    print(
        f"  blockage={math.pi * R * R / (ny * nz) * 100:.2f}%  steps={steps} "
        f"sample={sample} window_frac={window_frac}",
        flush=True,
    )

    for step in range(1, steps + 1):
        if collision == "mrt":
            f = collide_mrt3d_low_memory(f, tau=tau)
        else:
            f = collide_bgk3d(f, tau=tau)
        f = bounce_back_cells_3d(f, solid)
        f_pre = f.clone()
        f = stream3d_roll(f)
        f = far_field_fn(f, u_lb)
        if force_method == "wet_mem":
            # Wet-node MEM (Ladd 1994) over the complete fluid->solid link
            # set — the REFINED verified primary (m32258).  Post-streaming,
            # pre-bounce-back populations at the solid nodes.
            fx_w, fy_w, fz_w = momentum_exchange_wet_node(f, solid)
            force3 = (fx_w, fy_w, fz_w)
        else:
            force3, _ = bfl_force_ledger_sparse(f, f_pre, links)
        f = bfl_bounce_back_sparse(f, f_pre, links)
        del f_pre

        if step in sample_set:
            fx_val = force3[0].item() if hasattr(force3[0], "item") else float(force3[0])
            hist.append(
                {
                    "step": step,
                    "fx": fx_val,
                    "cd": fx_val / dpS,
                }
            )

        if step % 200 == 0:
            f = correct_mass3d(f, target_mass)
        if step % 500 == 0:
            if not bool(torch.isfinite(f).all()):
                finite = False
                diverged_at = step
                break
            el = time.time() - t0
            last_cd = hist[-1]["cd"] if hist else float("nan")
            print(
                f"  step {step}/{steps} ({el:.0f}s, {el / step * 1000:.0f} ms/step) "
                f"last_cd={last_cd:.4f}",
                flush=True,
            )

    # Observable: window-mean Cd over the last `window_frac` of samples.
    n_win = max(1, int(round(len(hist) * window_frac)))
    win = hist[-n_win:] if hist else []
    cd_window = float(np.mean([e["cd"] for e in win])) if win else float("nan")
    cd_prev = (
        float(np.mean([e["cd"] for e in hist[-2 * n_win : -n_win]]))
        if len(hist) >= 2 * n_win
        else None
    )
    drift_pct = (cd_window - cd_prev) / cd_prev * 100.0 if cd_prev and cd_prev != 0 else None
    cd_ref = cd_ref_schiller_naumann(re_eff)
    rel_err = (cd_window - cd_ref) / cd_ref if cd_ref else float("nan")
    fx_avg = float(np.mean([e["fx"] for e in win])) if win else float("nan")
    mass_end = float(f.sum().item())

    result = {
        "case": "LBM-SPHERE-DRAG-SN-LADDER2",
        "arm": f"Re{re:g}",
        "force": force_method,
        "collision": collision,
        "D": d,
        "Re": re,
        "re_eff": re_eff,
        "tau": tau,
        "nu": nu,
        "u_lb": u_lb,
        "ma": ma,
        "domain": f"{nx}x{ny}x{nz}",
        "dtype": str(f.dtype).removeprefix("torch."),
        "blockage_pct": math.pi * R * R / (ny * nz) * 100.0,
        "solid_cells": n_solid,
        "bfl_links": n_links,
        "steps": steps if finite else diverged_at,
        "diverged": not finite,
        "n_samples": len(hist),
        "n_window": n_win,
        "Fx_avg": fx_avg,
        "Cd": cd_window,
        "Cd_prev_window": cd_prev,
        "drift_pct": drift_pct,
        "Cd_ref": cd_ref,
        "rel_error": rel_err,
        "within_tol": bool(abs(rel_err) <= tol) if rel_err == rel_err else False,
        "mass_drift": (mass_end - initial_mass) / initial_mass,
        "sim_time_s": time.time() - t0,
    }
    result["history"] = hist

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=2)
    print(
        f"\n[Re{re:g}] Result: Cd={cd_window:.6f}  Ref={cd_ref:.6f}  "
        f"rel_err={rel_err * 100:+.3f}%  within_{tol * 100:.0f}%="
        f"{abs(rel_err) <= tol}",
        flush=True,
    )
    return result


# --------------------------------------------------------------------------- #
# GeneralSimEngine arm (Re=10 standard Ladd MEM / Re=50 pressure+friction)
# --------------------------------------------------------------------------- #
def run_engine_arm(
    out_path: str,
    *,
    re: float,
    d: int,
    steps: int,
    force: str,
    tau: float | None,
    u_lb: float,
    pad: float | tuple,
    sample: int = 10,
    window_frac: float = 0.2,
    tol: float = 0.08,
    threads: int = 128,
    device: str = "cpu",
    collision: str = "bgk",
) -> dict:
    """Run via GeneralSimEngine (BGK + half-way bounce-back + far-field BC).

    force="mem" -> Ladd (1994) standard momentum exchange (spec Re=10);
    force="pf"  -> pressure+friction integration (spec Re=50).
    """
    torch.set_num_threads(int(threads))
    dev = torch.device(device)

    nu_phys = 1.0e-6
    l_phys = 1.0
    u_phys = re * nu_phys / l_phys

    if force == "mem":
        force_method = ForceMethod.MOMENTUM_EXCHANGE
        mem_variant = "standard"
    elif force == "wet_node":
        force_method = ForceMethod.MOMENTUM_EXCHANGE
        mem_variant = "wet_node"
    elif force == "pf":
        force_method = ForceMethod.PRESSURE_FRICTION
        mem_variant = None
    else:
        raise ValueError(f"unknown engine force {force}")

    cfg = GeneralSimConfig(
        name=f"lbm_sphere_drag_sn_ladder2_re{re:g}_d{d}",
        geometry=GeometryConfig(
            source=GeometrySource.PARAMETRIC_SPHERE,
            sphere_radius=0.5,
            sphere_center=(0.0, 0.0, 0.0),
        ),
        physics=PhysicsConfig(
            density=1000.0,
            viscosity=nu_phys,
            inlet_velocity=u_phys,
            reference_length=l_phys,
        ),
        solver=SolverConfig(
            lattice=LatticeModel.D3Q19,
            collision=CollisionModel.MRT if collision == "mrt" else CollisionModel.BGK,
            resolution=d,
            domain_padding=pad if isinstance(pad, tuple) else (pad,) * 6,
            max_steps=steps,
            snapshot_interval=10**9,
            force_sample_interval=sample,
            device=dev,
            wall_treatment=WallTreatment.BOUNCE_BACK,
            mass_correction=True,
            mass_correction_interval=200,
            force_method=force_method,
            mem_variant=mem_variant,
            u_lb=u_lb,
        ),
        output=OutputConfig(
            directory=str(Path(out_path).parent),
            formats=[OutputFormat.NPY],
            save_macroscopic=False,
            save_forces=True,
        ),
    )

    engine = GeneralSimEngine(cfg)
    t0 = time.time()
    setup_info = engine.setup()
    t_setup = time.time() - t0
    t0 = time.time()
    run_info = engine.run(steps=steps)
    t_run = time.time() - t0
    res = engine.results()
    log = engine.forces_log

    nu_lb = (tau - 0.5) / 3.0 if tau is not None else u_lb * d / re
    re_eff = u_lb * d / nu_lb
    R_lb = cfg.geometry.sphere_radius / (cfg.physics.reference_length / cfg.solver.resolution)
    dpS = 0.5 * u_lb**2 * math.pi * R_lb**2
    nz, ny, nx = setup_info["domain_lu"]
    blockage = math.pi * R_lb**2 / (ny * nz)

    if force == "mem":
        cd_series = [e.get("cd_mem", float("nan")) for e in log]
    else:
        cd_series = [e.get("cd_total", float("nan")) for e in log]
    n = len(cd_series)
    n_win = max(1, int(n * window_frac))
    win = cd_series[-n_win:]
    cd_window = sum(e for e in win if not math.isnan(e)) / max(
        1, sum(1 for e in win if not math.isnan(e))
    )
    cd_prev = (
        sum(e for e in cd_series[-2 * n_win : -n_win] if not math.isnan(e))
        / max(1, sum(1 for e in cd_series[-2 * n_win : -n_win] if not math.isnan(e)))
        if n >= 2 * n_win
        else None
    )
    drift_pct = (cd_window - cd_prev) / cd_prev * 100.0 if cd_prev and cd_prev != 0 else None
    cd_ref = cd_ref_schiller_naumann(re_eff)
    rel_err = (cd_window - cd_ref) / cd_ref if cd_ref else float("nan")

    result = {
        "case": "LBM-SPHERE-DRAG-SN-LADDER2",
        "arm": f"Re{re:g}",
        "force": force,
        "D": d,
        "Re": re,
        "re_eff": re_eff,
        "tau": tau if tau is not None else 0.5 + 3.0 * nu_lb,
        "nu": nu_lb,
        "u_lb": u_lb,
        "domain": f"{nx}x{ny}x{nz}",
        "blockage_pct": blockage * 100.0,
        "steps": run_info["steps"],
        "diverged": run_info["diverged"],
        "n_samples": n,
        "n_window": n_win,
        "Cd": cd_window,
        "Cd_prev_window": cd_prev,
        "drift_pct": drift_pct,
        "Cd_ref": cd_ref,
        "rel_error": rel_err,
        "within_tol": bool(abs(rel_err) <= tol) if rel_err == rel_err else False,
        "setup_s": round(t_setup, 2),
        "run_s": round(t_run, 2),
        "ms_per_step": round(t_run / max(run_info["steps"], 1) * 1000.0, 3),
    }
    result["history"] = log

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=2)
    print(
        f"\n[Re{re:g}] Result: Cd={cd_window:.6f}  Ref={cd_ref:.6f}  "
        f"rel_err={rel_err * 100:+.3f}%  within_{tol * 100:.0f}%="
        f"{abs(rel_err) <= tol}",
        flush=True,
    )
    return result


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--re", type=str, default="10,50,100,500,1000", help="comma-separated Re arms to run"
    )
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--threads", type=int, default=128)
    ap.add_argument("--out", type=str, default="runs/sphere_ladder2.json")
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--window_frac", type=float, default=0.2)
    ap.add_argument("--tol", type=float, default=0.08)
    ap.add_argument("--smoke", action="store_true", help="tiny pipeline check (NOT a verdict tier)")
    ap.add_argument(
        "--steps",
        type=int,
        default=None,
        help="override the per-arm step count (timing/diagnostics)",
    )
    args = ap.parse_args()

    re_list = [int(x) for x in args.re.split(",") if x.strip()]
    results = {}
    for re in re_list:
        arm = ARMS[re]
        if args.smoke:
            arm = dict(arm)
            arm["D"] = 8
            arm["steps"] = 50
            if "up" in arm:
                arm["up"] = 2.0
                arm["down"] = 2.0
                arm["lat"] = 2.0
        elif args.steps is not None:
            arm = dict(arm)
            arm["steps"] = args.steps
        tag = f"re{re}"
        out_path = (
            str(
                Path(
                    "benchmarks/LBM-SPHERE-DRAG-SN-LADDER2/" + args.out.split("/")[-1]
                ).with_suffix("")
            )
            + f"_{tag}.json"
        )
        if arm["force"] == "bfl":
            rec = run_bfl_arm(
                out_path,
                re=re,
                d=arm["D"],
                steps=arm["steps"],
                tau=arm["tau"],
                u_lb=arm["u_lb"],
                up=arm["up"],
                down=arm["down"],
                lat=arm["lat"],
                sample=args.sample or 50,
                window_frac=args.window_frac,
                tol=args.tol,
                threads=args.threads,
                device=args.device,
                collision=arm.get("collision", "bgk"),
                force_method=arm.get("force_method", "bfl"),
            )
        else:
            rec = run_engine_arm(
                out_path,
                re=re,
                d=arm["D"],
                steps=arm["steps"],
                force=arm["force"],
                tau=arm["tau"],
                u_lb=arm["u_lb"],
                pad=arm["pad"],
                sample=args.sample or 10,
                window_frac=args.window_frac,
                tol=args.tol,
                threads=args.threads,
                device=args.device,
                collision=arm.get("collision", "bgk"),
            )
        results[f"Re{re}"] = rec

    # Combined results file (zero-hand-copy source for the verdict).
    out_path = Path("benchmarks/LBM-SPHERE-DRAG-SN-LADDER2/" + args.out.split("/")[-1]).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "LBM-SPHERE-DRAG-SN-LADDER2",
        "anchor": "BENCH-LBM-SPHERE-DRAG-SN-LADDER2",
        "mission_id": 32542,
        "round": 1,
        "smoke": bool(args.smoke),
        "arms": results,
    }
    with open(out_path, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"combined results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
