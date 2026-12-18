#!/usr/bin/env python3
"""LBM-SCALAR-DIFFUSION-GAUSSIAN - one-click benchmark runner.

Transient passive-scalar diffusion of a compact Gaussian blob in a quiescent
(u = 0) periodic 2-D field.  With u = 0 the scalar obeys the heat equation

    dC/dt = nu_s * laplacian(C)

whose second moment grows linearly in time (heat kernel):

    sigma^2(t) = <(x - <x>)^2> = sigma0^2 + 2 * nu_s * t

so the linear-fit slope of sigma^2(t) must equal 2 * nu_s (per diffusing
dimension).  Reference for nu_s = 0.05: slope = 0.1 cell^2/step.

Reuses the D2Q5 BGK scalar LBM from ``tensorlbm.scalar_transport`` (no new
solver is introduced).  Streaming is a periodic roll, so the domain is
periodic by construction.

SPEC CONSISTENCY NOTE
---------------------
The design spec lists both ``nu_s = 0.05`` and ``tau_s = 0.8``.  Under the
repo LBM convention ``D = (tau - 1/2)/3`` these are inconsistent
(``tau_s = 0.8`` would imply ``D = 0.1``).  The reference value 0.1 is
anchored to ``nu_s = 0.05`` (slope = 2*nu_s), so by default this runner sets
the lattice diffusivity to ``nu_s`` (``tau = 3*nu_s + 1/2 = 0.65``).  Pass
``--tau`` explicitly to override (e.g. the spec's literal ``--tau 0.8``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tensorlbm.scalar_transport import (  # noqa: E402
    scalar_collision,
    scalar_equilibrium,
    scalar_macroscopic,
    scalar_stream,
    tau_from_diffusivity,
)


def make_blob(L: int, sigma0: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Compact 2-D Gaussian blob centred in the periodic domain, mass = 1."""
    x = torch.arange(L, device=device, dtype=torch.float64)
    xx, yy = torch.meshgrid(x, x, indexing="ij")
    c0 = torch.exp(-0.5 * ((xx - L / 2.0) ** 2 + (yy - L / 2.0) ** 2) / (sigma0**2))
    c0 = c0 / c0.sum()  # normalise total mass to 1
    return c0.to(dtype)


def _variance_along(c: torch.Tensor, dim: int) -> float:
    """Mass-weighted variance <(coord-<coord>)^2> along ``dim`` (float64)."""
    cd = c.double()
    mass = cd.sum()
    n = c.shape[dim]
    coord = torch.arange(n, device=c.device, dtype=torch.float64)
    # move the measured axis to last for a clean outer product
    cm = cd.movedim(dim, -1)
    mean = (cm.sum(dim=tuple(range(cm.dim() - 1))) * coord).sum() / mass
    var = (cm * (coord.view((1,) * (cm.dim() - 1) + (-1,)) - mean) ** 2).sum() / mass
    return float(var.item())


def run_case(
    L: int,
    nu: float,
    tau: float,
    sigma0: float,
    n_steps: int,
    sample_every: int,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict:
    dev = torch.device(device)
    ux = torch.zeros((L, L), device=dev, dtype=dtype)
    uy = torch.zeros((L, L), device=dev, dtype=dtype)
    c0 = make_blob(L, sigma0, dev, dtype)
    g = scalar_equilibrium(c0, ux, uy)  # u=0 -> g_i = w_i * c0

    mass0 = float(g.sum().item())

    times = [0]
    varx = [_variance_along(c0, dim=1)]  # x is axis 1 of (ny, nx)
    vary = [_variance_along(c0, dim=0)]  # y is axis 0

    for step in range(1, n_steps + 1):
        c = scalar_macroscopic(g)
        g = scalar_collision(g, c, ux, uy, tau)
        g = scalar_stream(g)
        if step % sample_every == 0:
            c = scalar_macroscopic(g)
            times.append(step)
            varx.append(_variance_along(c, dim=1))
            vary.append(_variance_along(c, dim=0))

    mass1 = float(g.sum().item())

    t = np.asarray(times, dtype=float)
    vx = np.asarray(varx, dtype=float)
    vy = np.asarray(vary, dtype=float)
    slope_x = float(np.polyfit(t, vx, 1)[0])
    slope_y = float(np.polyfit(t, vy, 1)[0])

    return {
        "L": L,
        "nu": nu,
        "tau": tau,
        "D_lattice": (tau - 0.5) / 3.0,
        "sigma0": sigma0,
        "n_steps": n_steps,
        "sample_every": sample_every,
        "times": times,
        "var_x": varx,
        "var_y": vary,
        "slope_x": slope_x,
        "slope_y": slope_y,
        "slope_total": slope_x + slope_y,
        "mass0": mass0,
        "mass1": mass1,
        "mass_rel_error": abs(mass1 - mass0) / mass0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--L", type=int, default=128)
    ap.add_argument("--nu", type=float, default=0.05, help="scalar diffusivity nu_s")
    ap.add_argument(
        "--tau", type=float, default=None, help="relaxation time; default = 3*nu + 0.5 (matches nu)"
    )
    ap.add_argument("--sigma0", type=float, default=2.0)
    ap.add_argument("--n-steps", type=int, default=4000)
    ap.add_argument("--sample-every", type=int, default=200)
    ap.add_argument("--out", type=str, default="runs/lbm_scalar_diffusion_gaussian")
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    tau = args.tau if args.tau is not None else tau_from_diffusivity(args.nu)
    ref_slope = 2.0 * args.nu  # heat-kernel slope of the x-variance

    t0 = time.time()
    res = run_case(args.L, args.nu, tau, args.sigma0, args.n_steps, args.sample_every, args.device)
    res["wall_s"] = round(time.time() - t0, 2)

    rel_err = abs(res["slope_x"] - ref_slope) / ref_slope
    res["ref_slope"] = ref_slope
    res["rel_error"] = rel_err
    res["pass"] = bool(rel_err <= 0.05)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.json", "w") as f:
        json.dump(res, f, indent=2)

    print(
        json.dumps(
            {
                "slope_x": res["slope_x"],
                "slope_y": res["slope_y"],
                "ref_slope": ref_slope,
                "rel_error": rel_err,
                "pass": res["pass"],
                "mass_rel_error": res["mass_rel_error"],
                "wall_s": res["wall_s"],
                "out": str(out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
