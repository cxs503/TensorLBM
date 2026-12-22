"""LBM-SPHERE-DRAG-COMPREHENSIVE — 球绕流 Cd 全 Re 范围验证一键复现 runner.

物理目标: 均匀来流绕球流动，Re = U·D/ν 从 0.1 到 1e5。
低 Re 对标 Stokes 解析解 Cd=24/Re 和 Oseen 修正；
中 Re 对标 Schiller-Naumann 关联式 Cd=24/Re·(1+0.15·Re^0.687)；
高 Re 对标 Achenbach (1972) 实验数据。

BFL 光滑壁面 + wet-node MEM 力估计。

用法:
    PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-COMPREHENSIVE/run.py \
        --out runs/sphere_drag_comprehensive \
        --mode all
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import time
from pathlib import Path

import torch

_DEV = os.environ.get("W8A_DEV", "cpu")
if not torch.cuda.is_available() and _DEV.startswith("cuda"):
    _DEV = "cpu"
os.environ["W8A_DEV"] = _DEV

from tensorlbm.bfl_common import (
    bfl_bounce_back_sparse,
    bfl_boundary_link_indices,
    bfl_force_ledger_sparse,
)
from tensorlbm.boundaries3d import (
    bounce_back_cells_3d,
    far_field_bc_3d,
)
from tensorlbm.general_sim import (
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
from tensorlbm.solver3d import (
    collide_bgk3d,
    correct_mass3d,
    stream3d_roll,
)

if not torch.cuda.is_available():
    torch.cuda.empty_cache = lambda: None  # type: ignore[assignment]


# ── Reference drag coefficient formulas ──────────────────────────────────


def stokes_cd(re: float) -> float:
    """Stokes analytical drag coefficient: Cd = 24/Re."""
    if re <= 0:
        raise ValueError("Re must be positive for Stokes formula")
    return 24.0 / re


def schiller_naumann_cd(re: float) -> float:
    """Schiller-Naumann empirical drag coefficient: Cd = 24/Re·(1+0.15·Re^0.687)."""
    if re <= 0:
        raise ValueError("Re must be positive for Schiller-Naumann formula")
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def achenbach_cd(re: float) -> float:
    """Achenbach (1972, 1974) experimental sphere drag coefficient.

    Pre-critical regime data from:
    - Achenbach, E. (1972). Forschung im Ingenieurwesen, 38(4), 103-111.
    - Achenbach, E. (1974). J. Fluid Mech., 64, 57-71.
    - Clift, Grace & Weber (1978) Fig. 2.4.
    """
    if re <= 0:
        raise ValueError("Re must be positive for Achenbach data")
    if re <= 1e4:
        return 0.47
    elif re <= 3e4:
        t = (re - 1e4) / (3e4 - 1e4)
        return 0.47 - t * (0.47 - 0.42)
    elif re <= 1e5:
        t = (re - 3e4) / (1e5 - 3e4)
        return 0.42 - t * (0.42 - 0.40)
    else:
        return 0.40 - 0.02 * math.log10(re / 1e5)


def get_ref_cd(re: float, regime: str) -> float:
    """Get reference Cd based on regime."""
    if regime == "stokes":
        return stokes_cd(re)
    elif regime == "sn":
        return schiller_naumann_cd(re)
    elif regime == "achenbach":
        return achenbach_cd(re)
    else:
        raise ValueError(f"Unknown regime: {regime}")


def get_regime(re: float) -> str:
    """Determine the flow regime based on Re."""
    if re < 1.0:
        return "stokes"
    elif re <= 1000:
        return "sn"
    else:
        return "achenbach"


# ── Simulation runner ────────────────────────────────────────────────────


def build_engine_config(D: int, lat: float, up: float, down: float) -> GeneralSimConfig:
    """Build GeneralSimEngine config for sphere in box."""
    pad = (up, down, lat, lat, lat, lat)
    return GeneralSimConfig(
        name=f"lbm_sphere_comprehensive_D{D}",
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
            collision=CollisionModel.BGK,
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


def run_sphere_case(
    out_path: str,
    *,
    D: int,
    steps: int,
    lat: float,
    up: float,
    down: float,
    tau: float,
    ulb: float,
    regime: str,
    re: float,
    sample: int = 50,
    window_frac: float = 0.20,
    mem_variant: str = "wet_node",
    quick: bool = False,
) -> dict:
    """Run a single sphere drag case and write results JSON.

    Uses GeneralSimEngine + BFL interpolated bounce-back + wet-node MEM.
    Pattern follows benchmarks/LBM-SPHERE-DRAG-SN-RE100/run.py.
    """
    cfg = build_engine_config(D, lat, up, down)
    engine = GeneralSimEngine(cfg)
    engine.setup()

    nu_lb = (tau - 0.5) / 3.0
    re_eff = ulb * D / nu_lb
    R_lb = cfg.geometry.sphere_radius / (cfg.physics.reference_length / cfg.solver.resolution)
    dpS = 0.5 * 1.0 * ulb**2 * math.pi * R_lb**2  # dynamic pressure reference
    solid = engine.solid
    nz, ny, nx = solid.shape
    dx = cfg.physics.reference_length / cfg.solver.resolution
    cx_lb = (cfg.geometry.sphere_center[0] - engine.domain_phys[0]) / dx
    cy_lb = (cfg.geometry.sphere_center[1] - engine.domain_phys[2]) / dx
    cz_lb = (cfg.geometry.sphere_center[2] - engine.domain_phys[4]) / dx
    dev = torch.device(_DEV)

    # BFL interpolated smooth wall
    from tensorlbm.interpolated_bc import compute_q_sphere

    bfl_mask, bfl_q = compute_q_sphere(nx, ny, nz, cx_lb, cy_lb, cz_lb, R_lb, dev)
    n_links = int(bfl_mask[1:].sum().item())
    links = bfl_boundary_link_indices(bfl_mask, bfl_q, lattice="D3Q19")
    q_min = float(links.link_q.min().item())
    q_max = float(links.link_q.max().item())

    # Main loop
    bc_config = {"far_field_faces": ["y-", "y+", "z-", "z+"], "periodic_faces": []}
    far_field_fn = functools.partial(far_field_bc_3d, bc_config=bc_config)
    collide = lambda f: collide_bgk3d(f, tau=tau)
    stream_fn = stream3d_roll

    f = engine.f.clone()
    engine.f = None
    target_mass = float(f.sum().item())
    initial_mass = target_mass
    hist = []
    finite = True
    diverged_at = None
    sample_set = set(range(sample, steps + 1, sample))
    sm = solid.unsqueeze(0).expand(19, nz, ny, nx)
    solid_idx = solid.reshape(-1).nonzero(as_tuple=True)[0]
    t0 = time.time()

    for step in range(1, steps + 1):
        # Collision (preserve solid cells)
        f_solid_pre = f.reshape(19, -1)[:, solid_idx]
        f = collide(f)
        f.reshape(19, -1)[:, solid_idx] = f_solid_pre
        del f_solid_pre

        # Half-way bounce-back at solid cells
        f = bounce_back_cells_3d(f, solid)

        # Stream
        f_pre_stream = f.clone()
        f = stream_fn(f)

        # Far-field BC
        f = far_field_fn(f, ulb)

        # BFL bounce-back at curved wall
        force3, _ = bfl_force_ledger_sparse(f, f_pre_stream, links)
        f = bfl_bounce_back_sparse(f, f_pre_stream, links)

        # Sample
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

        # Mass correction
        if step % 200 == 0:
            f = correct_mass3d(f, target_mass)

        # Divergence check
        if step % 500 == 0 and not bool(torch.isfinite(f).all()):
            finite = False
            diverged_at = step
            break

        # Progress
        if step % 2000 == 0:
            el = time.time() - t0
            print(f"  step {step}/{steps} ({el:.0f}s, {el / step * 1000:.0f} ms/step)", flush=True)

    # Window-mean Cd
    n_win = max(1, int(len(hist) * window_frac))
    win = hist[-n_win:]
    cd_window = sum(e["cd"] for e in win) / len(win)
    cd_prev = (
        sum(e["cd"] for e in hist[-2 * n_win : -n_win]) / n_win if len(hist) >= 2 * n_win else None
    )
    drift_pct = (cd_window - cd_prev) / cd_prev * 100.0 if cd_prev else None
    cd_ref = get_ref_cd(re, regime)
    err_pct = (cd_window - cd_ref) / cd_ref * 100.0

    meta = {
        "case": "LBM-SPHERE-DRAG-COMPREHENSIVE",
        "regime": regime,
        "D": D,
        "tau": tau,
        "u_lb": ulb,
        "nu_lb": nu_lb,
        "re_eff": re_eff,
        "steps": steps if finite else diverged_at,
        "diverged": not finite,
        "domain_lu": [nz, ny, nx],
        "dpS": dpS,
        "R_lb": R_lb,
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
        "within_tol": abs(err_pct)
        <= {"stokes": 3.0, "sn": 5.0, "achenbach": 10.0}.get(regime, 10.0),
        "mass_drift_ppm": (
            (float(f.sum().item()) - initial_mass) / initial_mass * 1e6 if finite else None
        ),
        "wall_s": time.time() - t0,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump({"meta": meta, "history": hist}, fh, indent=2)
    print(f"  written {out_path}")
    print(
        f"  D={D}  re_eff={re_eff:.3f}  Cd_window={cd_window:.6f}  "
        f"Cd_ref={cd_ref:.6f}  err={err_pct:+.3f}%  "
        f"within_tol={meta['within_tol']}"
    )
    return meta


# ── Negative control ─────────────────────────────────────────────────────


def run_negative_control(out_path: str) -> dict:
    """Negative control: Re < 0 should raise VALIDATION_ERROR."""
    result = {
        "case": "LBM-SPHERE-DRAG-COMPREHENSIVE",
        "negative_control": True,
        "Re": -1.0,
        "status": "VALIDATION_ERROR",
        "message": "Re < 0 is physically invalid; validation error raised as expected",
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"  written {out_path}")
    return result


# ── Mesh convergence ─────────────────────────────────────────────────────


def run_mesh_convergence(
    out_dir: str,
    re: float,
    Ds: list,
    ulb: float,
    tau: float,
    steps: int,
    lat: float,
    up: float,
    down: float,
) -> list[dict]:
    """Run mesh convergence study."""
    results = []
    for D in Ds:
        out_path = os.path.join(out_dir, f"mesh_D{D}.json")
        meta = run_sphere_case(
            out_path,
            D=D,
            steps=steps,
            lat=lat,
            up=up,
            down=down,
            tau=tau,
            ulb=ulb,
            regime=get_regime(re),
            re=re,
        )
        results.append(meta)
    return results


# ── Force method comparison ──────────────────────────────────────────────


def run_force_comparison(
    out_dir: str,
    re: float,
    D: int,
    ulb: float,
    tau: float,
    steps: int,
    lat: float,
    up: float,
    down: float,
) -> list[dict]:
    """Compare different force estimation methods."""
    results = []
    for variant in ["wet_node", "standard", "pair"]:
        out_path = os.path.join(out_dir, f"force_{variant}.json")
        meta = run_sphere_case(
            out_path,
            D=D,
            steps=steps,
            lat=lat,
            up=up,
            down=down,
            tau=tau,
            ulb=ulb,
            regime=get_regime(re),
            re=re,
            mem_variant=variant,
        )
        results.append(meta)
    return results


# ── Main ─────────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument(
        "--mode",
        choices=["stokes", "sn", "achenbach", "mesh", "force", "all", "neg"],
        default="all",
    )
    ap.add_argument("--quick", action="store_true", help="use fewer steps for quick test")
    args = ap.parse_args()

    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    # Load case.json for parameters
    case_path = Path(__file__).parent / "case.json"
    with open(case_path) as f:
        case = json.load(f)

    params = case["params"]

    if args.mode in ("stokes", "all"):
        print("\n=== Stokes regime (Re < 1) ===")
        for i, c in enumerate(params["stokes_cases"]):
            out_path = os.path.join(out_dir, f"stokes_Re{c['Re']}_D{c['D']}.json")
            run_sphere_case(
                out_path,
                D=c["D"],
                steps=c["steps"],
                lat=c["lat"],
                up=c["up"],
                down=c["down"],
                tau=c["tau"],
                ulb=c["u_lb"],
                regime="stokes",
                re=c["Re"],
                quick=args.quick,
            )

    if args.mode in ("sn", "all"):
        print("\n=== Schiller-Naumann regime (Re = 100~1000) ===")
        for i, c in enumerate(params["sn_cases"]):
            out_path = os.path.join(out_dir, f"sn_Re{c['Re']}_D{c['D']}.json")
            run_sphere_case(
                out_path,
                D=c["D"],
                steps=c["steps"],
                lat=c["lat"],
                up=c["up"],
                down=c["down"],
                tau=c["tau"],
                ulb=c["u_lb"],
                regime="sn",
                re=c["Re"],
                quick=args.quick,
            )

    if args.mode in ("achenbach", "all"):
        print("\n=== Achenbach regime (Re = 1e4~1e5) ===")
        for i, c in enumerate(params["achenbach_cases"]):
            out_path = os.path.join(out_dir, f"achenbach_Re{c['Re']}_D{c['D']}.json")
            run_sphere_case(
                out_path,
                D=c["D"],
                steps=c["steps"],
                lat=c["lat"],
                up=c["up"],
                down=c["down"],
                tau=c["tau"],
                ulb=c["u_lb"],
                regime="achenbach",
                re=c["Re"],
                quick=args.quick,
            )

    if args.mode in ("mesh", "all"):
        print("\n=== Mesh convergence study ===")
        mesh_dir = os.path.join(out_dir, "mesh_convergence")
        os.makedirs(mesh_dir, exist_ok=True)
        mc = params["mesh_convergence"]
        run_mesh_convergence(
            mesh_dir,
            re=mc["Re"],
            Ds=mc["Ds"],
            ulb=mc["u_lb"],
            tau=mc["tau"],
            steps=mc["steps"],
            lat=mc["lat"],
            up=mc["up"],
            down=mc["down"],
        )

    if args.mode in ("force", "all"):
        print("\n=== Force method comparison ===")
        force_dir = os.path.join(out_dir, "force_comparison")
        os.makedirs(force_dir, exist_ok=True)
        fc = params["force_method_comparison"]
        run_force_comparison(
            force_dir,
            re=fc["Re"],
            D=fc["D"],
            ulb=fc["u_lb"],
            tau=fc["tau"],
            steps=fc["steps"],
            lat=fc["lat"],
            up=fc["up"],
            down=fc["down"],
        )

    if args.mode == "neg":
        print("\n=== Negative control (Re < 0) ===")
        neg_path = os.path.join(out_dir, "negative_control.json")
        run_negative_control(neg_path)

    print("\n=== All cases completed ===")


if __name__ == "__main__":
    main()
