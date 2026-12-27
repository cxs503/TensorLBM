"""Write the P0/P1 evidence files of the block-refinement prototype.

Every number in ``docs/evidence/amr_p1/*.json`` is produced by this script;
nothing is transcribed by hand.  Usage::

    PYTHONPATH=src python examples/amr_block_evidence.py equivalence
    PYTHONPATH=src python examples/amr_block_evidence.py conservation
    PYTHONPATH=src python examples/amr_block_evidence.py convergence
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from tensorlbm.amr_block import (
    BlockAMR,
    BlockAMRConfig,
    Box,
    collide_bgk,
    convective_tau,
    d3q19_equilibrium,
    d3q19_moments,
    stream_pull,
)

OUT = Path(__file__).resolve().parents[1] / "docs" / "evidence" / "amr_p1"


def tg(shape, dx, t, nu, u0=0.02, origin=(0.0, 0.0, 0.0), with_density=False, length=None):
    nz, ny, nx = shape
    z = origin[0] + (torch.arange(nz, dtype=torch.float64) + 0.5) * dx
    y = origin[1] + (torch.arange(ny, dtype=torch.float64) + 0.5) * dx
    x = origin[2] + (torch.arange(nx, dtype=torch.float64) + 0.5) * dx
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    if length is None:
        length = nx * dx
    k = 2.0 * math.pi / length
    decay = math.exp(-3.0 * nu * k * k * t)
    u = torch.stack(
        [
            u0 * torch.sin(k * xx) * torch.cos(k * yy) * torch.cos(k * zz) * decay,
            -u0 * torch.cos(k * xx) * torch.sin(k * yy) * torch.cos(k * zz) * decay,
            torch.zeros_like(xx),
        ]
    )
    if not with_density:
        return u
    p = (
        0.25
        * u0
        * u0
        * (torch.cos(2 * k * xx) + torch.cos(2 * k * yy))
        * torch.cos(k * zz) ** 2
        * decay
        * decay
    )
    return u, 1.0 + 3.0 * p


def equilibrium(u, rho):
    return d3q19_equilibrium(rho, u * rho)


def velocity(f):
    rho, j = d3q19_moments(f)
    return torch.stack([j[d] / rho for d in range(3)])


def setup(nc, box, tau_c, dtype, conservation="target_bookkeeping"):
    u_c, rho_c = tg((nc, nc, nc), 1.0, 0.0, 0.0, with_density=True, length=float(nc))
    amr = BlockAMR(
        equilibrium(u_c, rho_c).to(dtype),
        BlockAMRConfig(box=box, tau_coarse=tau_c, conservation=conservation),
    )
    bz, by, bx = box.shape
    origin = (float(box.z0), float(box.y0), float(box.x0))
    u_f, rho_f = tg(
        (2 * bz, 2 * by, 2 * bx), 0.5, 0.0, 0.0, origin=origin, with_density=True, length=float(nc)
    )
    amr.set_fine_state(equilibrium(u_f, rho_f).to(dtype))
    return amr


def run_equivalence(steps=20, nc=8, tau_c=0.8):
    tau_f = convective_tau(tau_c)
    u_f, rho_f = tg((2 * nc, 2 * nc, 2 * nc), 0.5, 0.0, 0.0, with_density=True, length=float(nc))
    u_c, rho_c = tg((nc, nc, nc), 1.0, 0.0, 0.0, with_density=True, length=float(nc))
    fine0 = equilibrium(u_f, rho_f)
    coarse0 = equilibrium(u_c, rho_c)
    out = {}
    for mode in ("fine_periodic", "coarse_interp"):
        amr = BlockAMR(
            coarse0,
            BlockAMRConfig(box=Box(0, nc, 0, nc, 0, nc), tau_coarse=tau_c, ghost_mode=mode),
        )
        amr.set_fine_state(fine0)
        ref = fine0.clone()
        for _ in range(steps):
            amr.step()
            for _ in range(2):
                ref = stream_pull(collide_bgk(ref, tau_f), periodic=(True, True, True))
        diff = float((amr.fine[:, 1:-1, 1:-1, 1:-1] - ref).abs().max())
        out[mode] = {
            "max_abs_population_difference_vs_uniform_fine": diff,
            "min_population": amr.ledger.min_population,
        }
    return {"steps": steps, "coarse_cells": nc**3, "fine_cells": (2 * nc) ** 3, "modes": out}


def run_conservation(steps=60, nc=16, tau_c=0.8):
    box = Box(4, 12, 4, 12, 4, 12)
    results = {}
    for label, dtype, mode in (
        ("float64_target_bookkeeping", torch.float64, "target_bookkeeping"),
        ("float32_target_bookkeeping", torch.float32, "target_bookkeeping"),
        ("float64_none", torch.float64, "none"),
        ("float64_link_flux", torch.float64, "link_flux"),
    ):
        amr = setup(nc, box, tau_c, dtype, conservation=mode)
        for _ in range(steps):
            amr.step()
        diag = amr.diagnostics()
        u = amr.composite_velocity()
        results[label] = {
            "max_rel_step_drift": diag["max_rel_step_drift"],
            "max_abs_step_drift": diag["max_abs_step_drift"],
            "raw_interface_mass_defect": diag["raw_interface_mass_defect"],
            "min_population": diag["min_population"],
            "final_max_velocity": float(u.abs().max()),
        }
    exact = float(
        tg((nc, nc, nc), 1.0, float(steps), (tau_c - 0.5) / 3.0, length=float(nc)).abs().max()
    )
    return {
        "steps": steps,
        "coarse_cells": nc**3,
        "box": [4, 12, 4, 12, 4, 12],
        "exact_max_velocity": exact,
        "runs": results,
    }


def run_convergence(steps=50, tau_c=0.8):
    tau_f = convective_tau(tau_c)
    rows = []
    for nc, box in ((16, Box(4, 12, 4, 12, 4, 12)), (24, Box(6, 18, 6, 18, 6, 18))):
        t0 = time.time()
        amr = setup(nc, box, tau_c, torch.float64)
        ref = equilibrium(
            *tg((2 * nc, 2 * nc, 2 * nc), 0.5, 0.0, 0.0, with_density=True, length=float(nc))
        )
        for _ in range(steps):
            amr.step()
            for _ in range(2):
                ref = stream_pull(collide_bgk(ref, tau_f), periodic=(True, True, True))
        b = box
        sub = ref[:, 2 * b.z0 : 2 * b.z1, 2 * b.y0 : 2 * b.y1, 2 * b.x0 : 2 * b.x1]
        block = amr.fine[:, 1:-1, 1:-1, 1:-1]
        u_block = velocity(block)
        u_ref = velocity(sub)
        rows.append(
            {
                "coarse_cells": nc**3,
                "block_coarse_cells": box.cells,
                "block_fine_cells": 8 * box.cells,
                "steps": steps,
                "rel_velocity_difference_block_vs_uniform_fine": float(
                    (u_block - u_ref).abs().max() / u_ref.abs().max()
                ),
                "max_abs_density_difference": float((block.sum(0) - sub.sum(0)).abs().max()),
                "max_rel_step_drift": amr.diagnostics()["max_rel_step_drift"],
                "wall_seconds": time.time() - t0,
            }
        )
    return {"steps": steps, "rows": rows}


def run_poiseuille(steps=400, height=8, tau_c=0.8, g=1e-4):
    """Body-force channel flow with a refined block (steady, non-decaying).

    Walls sit on the outer y faces of the domain (link-wise bounce-back), the
    other two directions are periodic.  The block is either centred in the
    channel or touching the lower wall, which exercises the wall-ghost rule.
    """
    tau_f = convective_tau(tau_c)
    nu_c = (tau_c - 0.5) / 3.0
    nu_f = (tau_f - 0.5) / 3.0
    nx, nz = 4, 4

    def exact_profile(n, dx):
        y = (torch.arange(n, dtype=torch.float64) + 0.5) * dx
        return (g / (2.0 * nu_c)) * y * (height - y)

    def state(n, dx, dtype, nz_=nz, nx_=nx):
        prof = exact_profile(n, dx).to(dtype)
        u = torch.zeros((3, nz_, n, nx_), dtype=dtype)
        u[0] = prof.reshape(1, n, 1)
        rho = torch.ones((nz_, n, nx_), dtype=dtype)
        return equilibrium(u, rho)

    rows = []
    for label, box in (
        ("centred", Box(0, nz, height // 4, 3 * height // 4, 0, nx)),
        ("wall", Box(0, nz, 0, height // 2, 0, nx)),
    ):
        amr = BlockAMR(
            state(height, 1.0, torch.float64),
            BlockAMRConfig(
                box=box,
                tau_coarse=tau_c,
                periodic=(True, False, True),
                coarse_force=torch.zeros((3, nz, height, nx), dtype=torch.float64).index_put_(
                    (torch.tensor([0]),), torch.full((1, nz, height, nx), g, dtype=torch.float64)
                ),
                # the lattice acceleration scales with dt: g_f = g_c / 2
                fine_force=torch.zeros(
                    (3, 2 * box.shape[0] + 2, 2 * box.shape[1] + 2, 2 * box.shape[2] + 2),
                    dtype=torch.float64,
                ).index_put_(
                    (torch.tensor([0]),),
                    torch.full(
                        (1, 2 * box.shape[0] + 2, 2 * box.shape[1] + 2, 2 * box.shape[2] + 2),
                        0.5 * g,
                        dtype=torch.float64,
                    ),
                ),
                conservation="target_bookkeeping",
            ),
        )
        bz, by, bx = box.shape
        inner = state(2 * by, 0.5, torch.float64)
        # the fine block spans the whole x/z extent, so its profile is the
        # fine-resolution channel profile sampled on the block
        y_f = box.y0 + (torch.arange(2 * by, dtype=torch.float64) + 0.5) * 0.5
        prof_f = (g / (2.0 * nu_c)) * y_f * (height - y_f)
        u_f = torch.zeros((3, 2 * bz, 2 * by, 2 * bx), dtype=torch.float64)
        u_f[0] = prof_f.reshape(1, 2 * by, 1)
        rho_f = torch.ones((2 * bz, 2 * by, 2 * bx), dtype=torch.float64)
        amr.set_fine_state(equilibrium(u_f, rho_f))
        for _ in range(steps):
            amr.step()
        coarse_ref = state(height, 1.0, torch.float64)
        fine_ref = state(2 * height, 0.5, torch.float64, nz_=2 * nz, nx_=2 * nx)
        force_c = torch.zeros((3, nz, height, nx), dtype=torch.float64)
        force_c[0] = g
        force_f = torch.zeros((3, 2 * nz, 2 * height, 2 * nx), dtype=torch.float64)
        force_f[0] = 0.5 * g  # lattice acceleration scales with dt
        for _ in range(steps):
            coarse_ref = stream_pull(
                collide_bgk(coarse_ref, tau_c, force=force_c),
                periodic=(True, False, True),
            )
            for _ in range(2):
                fine_ref = stream_pull(
                    collide_bgk(fine_ref, tau_f, force=force_f), periodic=(True, False, True)
                )
        b = box
        sub = fine_ref[:, :, 2 * b.y0 : 2 * b.y1, :]  # (19, 2nz, 2by, 2nx)
        u_comp = velocity(amr.fine[:, 1:-1, 1:-1, 1:-1])[0]
        u_fine = velocity(sub)[0]
        u_coarse = velocity(coarse_ref)[0]
        exact_f = prof_f.reshape(1, 2 * by, 1).expand_as(u_fine)
        exact_c = exact_profile(height, 1.0).reshape(1, height, 1).expand_as(u_coarse)
        u_coarse_block = u_coarse[:, b.y0 : b.y1, :]
        exact_c_block = exact_c[:, b.y0 : b.y1, :]
        rows.append(
            {
                "placement": label,
                "block": [box.z0, box.z1, box.y0, box.y1, box.x0, box.x1],
                "steps": steps,
                "block_rel_l2_error": float(((u_comp - exact_f) ** 2).sum() / (exact_f**2).sum())
                ** 0.5,
                "uniform_fine_rel_l2_error": float(
                    ((u_fine - exact_f) ** 2).sum() / (exact_f**2).sum()
                )
                ** 0.5,
                "uniform_coarse_rel_l2_error": float(
                    ((u_coarse_block - exact_c_block) ** 2).sum() / (exact_c_block**2).sum()
                )
                ** 0.5,
                "max_rel_step_drift": amr.diagnostics()["max_rel_step_drift"],
                "min_population": amr.ledger.min_population,
            }
        )
    return {"steps": steps, "height": height, "tau_coarse": tau_c, "body_force": g, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "what", choices=("equivalence", "conservation", "convergence", "poiseuille")
    )
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.what == "equivalence":
        payload = run_equivalence()
    elif args.what == "conservation":
        payload = run_conservation()
    elif args.what == "poiseuille":
        payload = run_poiseuille()
    else:
        payload = run_convergence()
    payload["threads"] = args.threads
    path = OUT / f"{args.what}.json"
    path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
