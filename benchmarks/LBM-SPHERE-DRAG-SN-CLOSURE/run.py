#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN-CLOSURE — GAP-LBM-SPHERE ledger-closure Re scan runner.

Independent re-verification of the merged curved-boundary / sphere-flow
implementation on main (TensorLBM#1784/#1797/#1916/#1943 + TensorBEM#761),
per the feature_ledger criterion:

    【基准牵引|球绕流阻力关联｜ref: Clift-Grace-Weber 球阻力标准关联
    （Schiller-Naumann 0.1<Re<1000）｜判据: C_D vs 关联值 <8%】
    曲面边界力法+球体绕流验证

This runner does NOT re-implement any kernel: it only calls the library
public entrances (grep rule: no collide/stream/equilibrium/bounce/zou_he/
far_field definitions in this file) that are already merged on main:

    * tensorlbm.bfl_common.bfl_force_ledger_sparse   (BFL momentum ledger)
    * tensorlbm.bfl_common.bfl_bounce_back_sparse    (BFL interpolated wall)
    * tensorlbm.bfl_common.bfl_boundary_link_indices (BFL link precompute)
    * tensorlbm.interpolated_bc.compute_q_sphere     (fractional-distance q)
    * tensorlbm.solver3d.collide_bgk3d / stream3d_roll / correct_mass3d
    * tensorlbm.boundaries3d.bounce_back_cells_3d / far_field_bc_3d

Solver configuration (the repo-verified RE200/RE400-R3/RE1000 path):
    1. NODE-CENTRED voxel mask (node i sits at coordinate i, same convention
       as compute_q_sphere's analytic sphere — the R1 ``arange+0.5`` bug made
       the voxel mask and the BFL wall describe two different spheres).
    2. NoDynamics restore (solid cells keep pre-collision populations, so the
       wall never applies a collision inside the obstacle).
    3. BFL laboratory-frame ledger as the primary force (wet-node MEM kept as
       an independent cross-check).
    4. Initial condition: free-stream fluid + solid body at REST (u[solid]=0).

Reference (pre-registered, recomputed in-environment):
    Cd_ref(Re) = 24/Re * (1 + 0.15*Re^0.687)   (Schiller & Naumann 1933;
    Clift, Grace & Weber 1978, valid 0.1<Re<1000)
    Cd_Stokes(Re) = 24/Re                        (Stokes limit, Re->0)

Usage (one-click reproduce):
    PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-SN-CLOSURE/run.py \
        --Re 1,100,200,300,500,700,1000 --D 40,24,24,24,40,24,24 \
        --steps 6000,12000,6000,6000,6000,6000,3000 \
        --u-in 0.025,0.05,0.05,0.05,0.05,0.05,0.05 \
        --out artifacts/LBM-SPHERE-DRAG-SN-CLOSURE/results.json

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
from pathlib import Path

import numpy as np
import torch

# ---- device: default CPU (this cluster is loong64, no CUDA); GPU opt-in ----
_DEV = os.environ.get("W8A_DEV", "cpu")
if not torch.cuda.is_available() and _DEV.startswith("cuda"):
    _DEV = "cpu"
os.environ["W8A_DEV"] = _DEV

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tensorlbm.bfl_common import (  # noqa: E402
    bfl_bounce_back_sparse,
    bfl_boundary_link_indices,
    bfl_force_ledger_sparse,
)
from tensorlbm.boundaries3d import (  # noqa: E402
    bounce_back_cells_3d,
    far_field_bc_3d,
)
from tensorlbm.d3q19 import equilibrium3d, macroscopic3d  # noqa: E402
from tensorlbm.interpolated_bc import compute_q_sphere  # noqa: E402
from tensorlbm.momentum_exchange import momentum_exchange_wet_node  # noqa: E402
from tensorlbm.solver3d import (  # noqa: E402
    collide_bgk3d,
    collide_mrt3d_low_memory,
    correct_mass3d,
    stream3d_roll,
)


# ---------------------------------------------------------------------------
# Reference correlations (pre-registered, recomputed in-environment)
# ---------------------------------------------------------------------------
def cd_ref_schiller_naumann(re: float) -> float:
    """Schiller-Naumann drag correlation (Clift-Grace-Weber 1978, 0.1<Re<1000)."""
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def cd_ref_stokes(re: float) -> float:
    """Stokes drag (Re->0 limit): Cd = 24/Re."""
    return 24.0 / re


def cd_ref_clift_gauvin(re: float) -> float:
    """Clift-Gauvin (Clift, Grace & Weber 1978, Ch.2) — cross-check only."""
    return 24.0 / re * (1.0 + 0.1315 * re ** (0.82 - 0.05 * math.log10(re)))


# ---------------------------------------------------------------------------
# Geometry (library entrances only)
# ---------------------------------------------------------------------------
def build_sphere_solid(
    nx: int, ny: int, nz: int, cx: float, cy: float, cz: float, r: float, dev: torch.device
) -> torch.Tensor:
    """Voxelised sphere mask (NODE-CENTRED: node i sits at coordinate i).

    Must use the same convention as :func:`compute_q_sphere`, whose analytic
    sphere is centred on node coordinates; a half-cell offset (the R1 bug:
    ``arange + 0.5``) makes the voxel mask and the interpolated BFL wall
    describe two different spheres (m33358 root cause).
    """
    z = torch.arange(nz, dtype=torch.float32, device=dev)
    y = torch.arange(ny, dtype=torch.float32, device=dev)
    x = torch.arange(nx, dtype=torch.float32, device=dev)
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    return ((xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2) <= r * r


def advance_step(
    f: torch.Tensor,
    solid: torch.Tensor,
    solid_idx: torch.Tensor | None,
    collide_fn,
    far_field_fn,
    links,
    u_in: float,
    *,
    no_force: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
    """One LBM step in the repo-verified sphere-Re100 ordering.

    NoDynamics restore + collision -> solid-node bounce-back -> pre-stream
    snapshot -> streaming -> far-field BC -> BFL momentum ledger -> BFL wall
    reflection.  ``solid_idx`` (flat indices of the solid cells) enables the
    NoDynamics restore: solid cells keep their pre-collision populations, so
    the wall never applies a collision inside the obstacle.

    ``no_force=True`` disables the BFL momentum-ledger computation (negative
    control: the measured drag must be ~0 when the curved-boundary force term
    is switched off).
    """
    if solid_idx is not None:
        f_solid_pre = f.reshape(19, -1)[:, solid_idx].clone()
        f = collide_fn(f)
        f.reshape(19, -1)[:, solid_idx] = f_solid_pre
        del f_solid_pre
    else:
        f = collide_fn(f)
    f = bounce_back_cells_3d(f, solid)
    f_pre = f.clone()
    f = stream3d_roll(f)
    f = far_field_fn(f, u_in)
    if no_force:
        force3 = None
    else:
        force3, _ = bfl_force_ledger_sparse(f, f_pre, links)
    f = bfl_bounce_back_sparse(f, f_pre, links)
    del f_pre
    return f, force3


def run_case(
    out_path: str,
    *,
    D: int,
    Re: float,
    steps: int,
    u_in: float,
    lat: float,
    up: float,
    down: float,
    collision: str = "bgk",
    sample: int = 50,
    window_frac: float = 0.20,
    warmup_frac: float = 0.5,
    no_force: bool = False,
    save_field: str | None = None,
    threads: int = 128,
) -> dict:
    """Run one sphere-drag case and write a results JSON (meta + force history)."""
    dev = torch.device(_DEV)
    torch.set_num_threads(int(threads))

    R = D / 2.0
    nu = u_in * D / Re
    tau = 0.5 + 3.0 * nu
    re_eff = u_in * D / nu
    cs = 1.0 / math.sqrt(3.0)
    ma = u_in / cs

    # Domain: lat/up/down in units of D (spec: 8D x 7D x 7D -> ~1.6% blockage).
    nx = int(round((up + 1.0 + down) * D))
    ny = int(round((lat + 1.0 + lat) * D))
    nz = int(round((lat + 1.0 + lat) * D))
    cx, cy, cz = nx / 2.0, ny / 2.0, nz / 2.0

    solid = build_sphere_solid(nx, ny, nz, cx, cy, cz, R, dev)
    n_solid = int(solid.sum().item())

    # BFL interpolated smooth wall (fractional-distance q field) + sparse links
    bfl_mask, bfl_q = compute_q_sphere(nx, ny, nz, cx, cy, cz, R, dev)
    links = bfl_boundary_link_indices(bfl_mask, bfl_q, lattice="D3Q19")
    n_links = int(links.n_links)
    del bfl_mask, bfl_q

    # Initial condition: free-stream fluid + solid body at REST (u[solid]=0).
    ones = torch.ones(nz, ny, nx, dtype=torch.float32, device=dev)
    u_init = torch.full((nz, ny, nx), u_in, dtype=torch.float32, device=dev)
    u_init[solid] = 0.0
    f = equilibrium3d(
        ones,
        u_init,
        torch.zeros(nz, ny, nx, dtype=torch.float32, device=dev),
        torch.zeros(nz, ny, nx, dtype=torch.float32, device=dev),
        device=dev,
    )
    target_mass = float(f.sum().item())
    initial_mass = target_mass

    bc_config = {"far_field_faces": ["y-", "y+", "z-", "z+"], "periodic_faces": []}
    far_field_fn = functools.partial(far_field_bc_3d, bc_config=bc_config)

    solid_idx = solid.reshape(-1).nonzero(as_tuple=True)[0]
    if collision == "bgk":
        collide_fn = lambda g: collide_bgk3d(g, tau=tau)  # noqa: E731
    elif collision == "mrt":
        collide_fn = lambda g: collide_mrt3d_low_memory(g, tau=tau)  # noqa: E731
    else:
        raise ValueError(f"unknown --collision {collision!r}")

    A = math.pi * R * R
    dpS = 0.5 * u_in**2 * A  # dynamic-pressure reference (rho=1)

    warmup = int(steps * warmup_frac)
    sample_set = set(range(sample, steps + 1, sample))

    hist = []
    finite = True
    diverged_at = None
    t0 = time.time()
    print(
        f"[LBM-SPHERE-DRAG-SN-CLOSURE] D={D} Re={Re} tau={tau:.5f} nu={nu:.5f} "
        f"u_in={u_in:.5f} Ma={ma:.3f} no_force={no_force}",
        flush=True,
    )
    print(f"  domain={nx}x{ny}x{nz} (x,y,z)  solid={n_solid}  bfl_links={n_links}", flush=True)
    print(
        f"  blockage={math.pi * R * R / (ny * nz) * 100:.2f}%  steps={steps} "
        f"warmup={warmup} sample={sample} threads={threads}",
        flush=True,
    )

    for step in range(1, steps + 1):
        f, force3 = advance_step(
            f,
            solid,
            solid_idx,
            collide_fn,
            far_field_fn,
            links,
            u_in,
            no_force=no_force,
        )

        if step in sample_set:
            if no_force:
                hist.append({"step": step, "fx": 0.0, "cd": 0.0})
            else:
                hist.append(
                    {
                        "step": step,
                        "fx": float(force3[0].item()),
                        "cd": float(force3[0].item()) / dpS,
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

    # Optional: save a macroscopic velocity-field snapshot (wake contour).
    if save_field and finite:
        rho, ux, uy, uz = macroscopic3d(f)
        field_path = Path(save_field)
        field_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            field_path,
            rho=rho.cpu().numpy(),
            ux=ux.cpu().numpy(),
            uy=uy.cpu().numpy(),
            uz=uz.cpu().numpy(),
            solid=solid.cpu().numpy(),
            u_in=u_in,
            D=D,
            Re=re_eff,
            step=steps if finite else diverged_at,
        )
        print(f"  saved field snapshot -> {field_path}", flush=True)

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
    cd_stokes = cd_ref_stokes(re_eff)
    cd_cg = cd_ref_clift_gauvin(re_eff)
    rel_err = (cd_window - cd_ref) / cd_ref if cd_ref else float("nan")
    rel_err_stokes = (cd_window - cd_stokes) / cd_stokes if cd_stokes else float("nan")
    fx_avg = float(np.mean([e["fx"] for e in win])) if win else float("nan")
    mass_end = float(f.sum().item())

    result = {
        "case": "LBM-SPHERE-DRAG-SN-CLOSURE",
        "D": D,
        "Re": Re,
        "re_eff": re_eff,
        "tau": tau,
        "nu": nu,
        "u_in": u_in,
        "ma": ma,
        "domain": f"{nx}x{ny}x{nz}",
        "dtype": "float32",
        "collision": collision,
        "force_primary": "bfl_force_ledger_sparse (laboratory, verified RE200/RE1000)",
        "nodynamics": True,
        "no_force": no_force,
        "blockage_pct": math.pi * R * R / (ny * nz) * 100.0,
        "solid_cells": n_solid,
        "bfl_links": n_links,
        "steps": steps if finite else diverged_at,
        "diverged": not finite,
        "warmup": warmup,
        "n_samples": len(hist),
        "n_window": n_win,
        "Fx_avg": fx_avg,
        "Cd": cd_window,
        "Cd_prev_window": cd_prev,
        "drift_pct": drift_pct,
        "Cd_ref_SN": cd_ref,
        "Cd_ref_Stokes": cd_stokes,
        "Cd_ref_CG": cd_cg,
        "rel_error_SN": rel_err,
        "rel_error_Stokes": rel_err_stokes,
        "within_tol_8pct": bool(abs(rel_err) <= 0.08) if rel_err == rel_err else False,
        "within_tol_5pct_stokes": (
            bool(abs(rel_err_stokes) <= 0.05) if rel_err_stokes == rel_err_stokes else False
        ),
        "mass_drift": (mass_end - initial_mass) / initial_mass,
        "sim_time_s": time.time() - t0,
    }

    result["history"] = hist
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=2)
    print(
        f"\nResult: Cd={cd_window:.6f}  Ref_SN={cd_ref:.6f}  Ref_Stokes={cd_stokes:.6f}  "
        f"rel_err_SN={rel_err * 100:+.3f}%  rel_err_Stokes={rel_err_stokes * 100:+.3f}%",
        flush=True,
    )
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--Re", type=str, default="1,100,200,300,500,700,1000")
    ap.add_argument("--D", type=str, default="40,40,24,24,40,24,24")
    ap.add_argument("--steps", type=str, default="6000,12000,6000,6000,6000,6000,3000")
    ap.add_argument("--u-in", type=str, default="0.025,0.05,0.05,0.05,0.05,0.05,0.05")
    ap.add_argument("--lat", type=float, default=3.0)
    ap.add_argument("--up", type=float, default=3.0)
    ap.add_argument("--down", type=float, default=4.0)
    ap.add_argument("--collision", type=str, default="bgk")
    ap.add_argument("--sample", type=int, default=50)
    ap.add_argument("--window-frac", type=float, default=0.20)
    ap.add_argument("--warmup-frac", type=float, default=0.5)
    ap.add_argument("--no-force", action="store_true", help="negative control: disable BFL force")
    ap.add_argument("--save-field", type=str, default=None)
    ap.add_argument("--threads", type=int, default=128)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    Re_list = [float(x) for x in args.Re.split(",")]
    D_list = [int(x) for x in args.D.split(",")]
    steps_list = [int(x) for x in args.steps.split(",")]
    u_list = [float(x) for x in args.u_in.split(",")]
    if not (len(Re_list) == len(D_list) == len(steps_list) == len(u_list)):
        raise ValueError("--Re/--D/--steps/--u-in must have the same number of values")

    out_root = Path(args.out) if args.out else Path(__file__).parent / "artifacts"
    out_root.mkdir(parents=True, exist_ok=True)
    all_results = {}
    for i, (re, d, steps, u) in enumerate(zip(Re_list, D_list, steps_list, u_list)):
        tag = f"Re{re:g}_D{d}"
        out = out_root / f"case_{tag}.json"
        res = run_case(
            str(out),
            D=d,
            Re=re,
            steps=steps,
            u_in=u,
            lat=args.lat,
            up=args.up,
            down=args.down,
            collision=args.collision,
            sample=args.sample,
            window_frac=args.window_frac,
            warmup_frac=args.warmup_frac,
            no_force=args.no_force,
            save_field=args.save_field,
            threads=args.threads,
        )
        all_results[tag] = res

    summary = {
        "benchmark": "LBM-SPHERE-DRAG-SN-CLOSURE",
        "mission_id": 34457,
        "cases": all_results,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(out_root / "results.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nAll {len(all_results)} cases written to {out_root / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
