#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN-RE200 benchmark runner (benchmark 专项·验证 R1).

3D smooth-sphere drag at Re=200 vs Schiller-Naumann / Clift-Grace-Weber
correlation (subcritical regime, 0.1<Re<1000).

Physics: uniform incompressible flow past a fixed sphere, Re = U*D/nu = 200.
Observable: total drag coefficient

    Cd = Fx / (0.5*rho*U^2 * pi*R^2)

measured with the repo-verified BFL (Boundary Force Ledger) momentum-exchange
kernel (tensorlbm.bfl_common.bfl_force_ledger_sparse) on a D3Q19 BGK lattice
with a Bouzidi-Firdaouss-Lallemand interpolated smooth wall, in a low-blockage
(8D x 7D x 7D, ~1.6%) free-stream domain.

Reference (pre-registered, see case.json; recomputed in-environment):
    Cd_ref(Re=200) = 24/200*(1 + 0.15*200^0.687) = 0.8056146866904639
    (Schiller & Naumann 1933; Clift, Grace & Weber 1978, p. 93 Table 3.2)

Lattice-parameter note: the spec's D=40/Re=200/tau=0.53/u_in=0.05 is
self-consistent (nu=(tau-0.5)/3=0.01, Re=u*D/nu=200, Ma=0.0866 < 0.1, low
Mach).  The runner accepts --tau/--ulb overrides for sensitivity sweeps but
defaults to the spec values.

Round-2 (m33017) solver fixes, both inherited from the repo-verified
sphere Re=100 path (benchmarks/verified/sphere_re100/run.py):
  * the voxel solid mask is NODE-CENTRED (node i sits at coordinate i), the
    same convention as compute_q_sphere's analytic sphere.  The previous
    runner used a cell-centre mask (i + 0.5), which described a sphere shifted
    by half a cell along the (1,1,1) diagonal relative to the BFL wall
    (26% of BFL boundary links pointed into nodes the mask called fluid);
  * solid cells do not collide (NoDynamics restore), again as in the verified
    path, so the populations returned by the wall come from the pre-collision
    state instead of a spurious collision inside the obstacle.

Usage (one-click reproduce, per case.json suggested_command):
    PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-SN-RE200/run.py \
        --D 40 --Re 200 --steps 20000 --device cpu --threads 128 \
        --out runs/sphere_drag_sn_re200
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
from tensorlbm.solver3d import (  # noqa: E402
    collide_bgk3d,
    collide_mrt3d_low_memory,
    correct_mass3d,
    stream3d_roll,
)


def cd_ref_schiller_naumann(re: float) -> float:
    """Schiller-Naumann drag correlation (pre-registered reference)."""
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def build_sphere_solid(
    nx: int, ny: int, nz: int, cx: float, cy: float, cz: float, r: float, dev: torch.device
) -> torch.Tensor:
    """Voxelised sphere mask (NODE-CENTRED: node i sits at coordinate i).

    Must use the same convention as :func:`compute_q_sphere`, whose analytic
    sphere is centred on node coordinates; a half-cell offset (the R1 bug:
    ``arange + 0.5``) makes the voxel mask and the interpolated BFL wall
    describe two different spheres.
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
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """One LBM step in the repo-verified sphere-Re100 ordering.

    NoDynamics restore + collision -> solid-node bounce-back -> pre-stream
    snapshot -> streaming -> far-field BC -> BFL momentum ledger -> BFL wall
    reflection.  ``solid_idx`` (flat indices of the solid cells) enables the
    NoDynamics restore: solid cells keep their pre-collision populations, so
    the wall never applies a collision inside the obstacle.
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
    force3, _ = bfl_force_ledger_sparse(f, f_pre, links)
    f = bfl_bounce_back_sparse(f, f_pre, links)
    del f_pre
    return f, force3


def run_case(args) -> dict:
    dev = torch.device(args.device)
    torch.set_num_threads(int(args.threads))

    D = args.D
    Re = args.Re
    steps = args.steps
    R = D / 2.0

    # Lattice params: spec is self-consistent (D=40/Re=200/tau=0.53/u=0.05).
    # --ulb override locks a low-Mach inlet at the same Re (nu = u*D/Re).
    if args.ulb is not None:
        u_in = float(args.ulb)
        nu = u_in * D / Re
        tau = 0.5 + 3.0 * nu
    else:
        tau = args.tau if args.tau is not None else 0.53
        nu = (float(tau) - 0.5) / 3.0
        u_in = Re * nu / D
    re_eff = u_in * D / nu
    cs = 1.0 / math.sqrt(3.0)
    ma = u_in / cs

    # Domain: lat/up/down in units of D (spec: 8D x 7D x 7D -> 1.6% blockage).
    nx = int(round((args.up + 1.0 + args.down) * D))
    ny = int(round((args.lat + 1.0 + args.lat) * D))
    nz = int(round((args.lat + 1.0 + args.lat) * D))
    cx, cy, cz = nx / 2.0, ny / 2.0, nz / 2.0

    solid = build_sphere_solid(nx, ny, nz, cx, cy, cz, R, dev)
    n_solid = int(solid.sum().item())

    # BFL interpolated smooth wall (fractional-distance q field) + sparse links
    bfl_mask, bfl_q = compute_q_sphere(nx, ny, nz, cx, cy, cz, R, dev)
    links = bfl_boundary_link_indices(bfl_mask, bfl_q, lattice="D3Q19")
    n_links = int(links.n_links)
    del bfl_mask, bfl_q

    # Initial condition: uniform flow (equilibrium) everywhere.
    ones = torch.ones(nz, ny, nx, dtype=torch.float32, device=dev)
    f = equilibrium3d(
        ones,
        torch.full((nz, ny, nx), u_in, dtype=torch.float32, device=dev),
        torch.zeros(nz, ny, nx, dtype=torch.float32, device=dev),
        torch.zeros(nz, ny, nx, dtype=torch.float32, device=dev),
        device=dev,
    )
    target_mass = float(f.sum().item())
    initial_mass = target_mass

    bc_config = {"far_field_faces": ["y-", "y+", "z-", "z+"], "periodic_faces": []}
    far_field_fn = functools.partial(far_field_bc_3d, bc_config=bc_config)

    solid_idx = solid.reshape(-1).nonzero(as_tuple=True)[0]
    if args.collision == "bgk":
        collide_fn = lambda g: collide_bgk3d(g, tau=tau)  # noqa: E731
    elif args.collision == "mrt":
        collide_fn = lambda g: collide_mrt3d_low_memory(g, tau=tau)  # noqa: E731
    else:
        raise ValueError(f"unknown --collision {args.collision!r}")

    A = math.pi * R * R
    dpS = 0.5 * u_in**2 * A  # dynamic-pressure reference (rho=1)

    warmup = int(steps * args.warmup_frac)
    sample = max(1, args.sample)
    sample_set = set(range(sample, steps + 1, sample))

    hist = []
    finite = True
    diverged_at = None
    t0 = time.time()
    print(
        f"[LBM-SPHERE-DRAG-SN-RE200] D={D} Re={Re} tau={tau:.5f} nu={nu:.5f} u_in={u_in:.5f} Ma={ma:.3f}",
        flush=True,
    )
    print(f"  domain={nx}x{ny}x{nz} (x,y,z)  solid={n_solid}  bfl_links={n_links}", flush=True)
    print(
        f"  blockage={math.pi * R * R / (ny * nz) * 100:.2f}%  steps={steps} "
        f"warmup={warmup} sample={sample}",
        flush=True,
    )

    for step in range(1, steps + 1):
        f, force3 = advance_step(
            f,
            solid,
            solid_idx if args.nodynamics else None,
            collide_fn,
            far_field_fn,
            links,
            u_in,
        )

        if step in sample_set:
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
    if args.save_field and finite:
        rho, ux, uy, uz = macroscopic3d(f)
        field_path = Path(args.save_field)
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
    n_win = max(1, int(round(len(hist) * args.window_frac)))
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
        "case": "LBM-SPHERE-DRAG-SN-RE200",
        "round": 2,
        "D": D,
        "Re": Re,
        "re_eff": re_eff,
        "tau": tau,
        "nu": nu,
        "u_in": u_in,
        "ma": ma,
        "domain": f"{nx}x{ny}x{nz}",
        "dtype": str(f.dtype).removeprefix("torch."),
        "blockage_pct": math.pi * R * R / (ny * nz) * 100.0,
        "solid_cells": n_solid,
        "solid_mask": "node_centred (aligned with compute_q_sphere)",
        "nodynamics": bool(args.nodynamics),
        "collision": args.collision,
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
        "Cd_ref": cd_ref,
        "rel_error": rel_err,
        "within_tol": bool(abs(rel_err) <= args.tol) if rel_err == rel_err else False,
        "mass_drift": (mass_end - initial_mass) / initial_mass,
        "sim_time_s": time.time() - t0,
    }

    result["history"] = hist
    out_path = Path(args.out) if args.out else Path(__file__).parent / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=2)
    print(
        f"\nResult: Cd={cd_window:.6f}  Ref={cd_ref:.6f}  "
        f"rel_err={rel_err * 100:+.3f}%  within_{args.tol * 100:.0f}%="
        f"{abs(rel_err) <= args.tol}",
        flush=True,
    )
    print(f"Drag tolerance only: {'within' if abs(rel_err) <= args.tol else 'outside'}", flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--D", type=int, default=40)
    ap.add_argument("--Re", type=int, default=200)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument(
        "--tau", type=float, default=None, help="lattice relaxation time (default 0.53, spec)"
    )
    ap.add_argument(
        "--ulb",
        type=float,
        default=None,
        help="override inlet velocity (low-Mach variant; nu=u*D/Re, tau=0.5+3*nu)",
    )
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--threads", type=int, default=128)
    ap.add_argument(
        "--lat", type=float, default=3.0, help="lateral padding in units of D (spec: 3 -> 7D box)"
    )
    ap.add_argument(
        "--up", type=float, default=3.0, help="upstream padding in units of D (spec: 3)"
    )
    ap.add_argument(
        "--down", type=float, default=4.0, help="downstream padding in units of D (spec: 4)"
    )
    ap.add_argument(
        "--collision",
        type=str,
        default="bgk",
        choices=("bgk", "mrt"),
        help="collision operator (spec: bgk; mrt for sensitivity only)",
    )
    ap.add_argument(
        "--nodynamics",
        type=int,
        default=1,
        help="1 = solid cells do not collide (verified-path NoDynamics restore)",
    )
    ap.add_argument("--warmup_frac", type=float, default=0.5)
    ap.add_argument("--window_frac", type=float, default=0.3)
    ap.add_argument("--sample", type=int, default=50)
    ap.add_argument("--tol", type=float, default=0.08)
    ap.add_argument("--out", type=str, default=None, help="output json path (default: this dir)")
    ap.add_argument(
        "--save-field",
        type=str,
        default=None,
        help="optional path to save a macroscopic velocity-field snapshot (.npz)",
    )
    args = ap.parse_args()
    run_case(args)


if __name__ == "__main__":
    main()
