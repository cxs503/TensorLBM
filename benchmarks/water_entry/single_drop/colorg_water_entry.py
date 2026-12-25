#!/usr/bin/env python3
"""Coarse-band (n<=80) water-entry probe with the two-PDF partial-density
colour-gradient (Latva-Kokko / Rothman-Keller) model at a water/air-like
density ratio (1000).

This is a *feasibility* probe: it answers "does the model survive a 1000:1
density contrast in a dynamic (falling-drop) setting, and in which
direction does the penetration depth go relative to the DE ctrl baseline?"

The DE ctrl baseline (free-surface LBM, flag-based topology) is
``1.435220 D @ 11.0906 ms (abs) / 10.5433 (pc)``; the experimental anchor
is ``1.857434 D @ 10.394 ms (pc)``.  The window is ``24.005 ms``.

The tank has periodic sides and impermeable top and bottom links.
Only the source-tagged metric separates drop material from the initial
pool. It is uncalibrated. Signed partial PDFs fail the feasibility probe.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from tensorlbm.boundary.boundaries import bounce_back_stream, solid_source_mask
from tensorlbm.color_gradient_two_pdf import (
    advance_tagged_two_pdf,
    advance_two_pdf,
    colorgradient_two_pdf_step,
    two_pdf_macros,
)
from tensorlbm.d2q9 import equilibrium
from tensorlbm.material_depth import material_penetration


def init_water_entry(
    ny: int,
    nx: int,
    n_cells: int,
    gap: float,
    rho_a0: float,
    rho_b0: float,
    width: float,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Initialise a 2-D water-entry geometry.

    Row 0 is the top, row ny-1 is the bottom.  The pool occupies the bottom
    ``pool_depth`` fraction of the domain; the drop is a circle of heavy
    fluid centred at ``cy`` (row index) above the pool surface ``y0``.

    Returns ``(f, g, y0, cy)``.
    """
    y = torch.arange(ny, dtype=torch.float64, device=dev).view(ny, 1)
    x = torch.arange(nx, dtype=torch.float64, device=dev).view(1, nx)
    y0 = int(round(0.7 * ny))  # pool surface at 70% of the domain height (from top)
    cy = y0 - int(round((gap + 0.5) * n_cells))  # drop centre (above the pool)
    r = n_cells / 2.0
    dy = (y - cy)
    dx = (x - nx / 2.0 + 0.5)
    dist = torch.sqrt(dy**2 + dx**2)
    drop = 0.5 * (1.0 - torch.tanh((dist - r) / max(width, 1e-6)))
    pool = 0.5 * (1.0 - torch.tanh((y0 - y) / max(width, 1e-6)))
    frac_a = torch.maximum(drop, pool)
    rho_a = frac_a * rho_a0
    rho_b = (1.0 - frac_a) * rho_b0
    z = torch.zeros((ny, nx), dtype=torch.float64, device=dev)
    f = equilibrium(rho_a, z, z, dev)
    g = equilibrium(rho_b, z, z, dev)
    return f, g, float(y0), float(cy)


def _tank_transport(wall):
    """Reflect at fluid links once and exclude inactive wall storage."""
    solid_src = solid_source_mask(wall)

    def move(pdf):
        return bounce_back_stream(pdf, wall, solid_src)

    def clear_walls(pdf):
        return pdf.masked_fill(wall.unsqueeze(0), 0.0)

    return move, clear_walls


def _invalid_pdfs(a, b):
    """Locate the first failed collision without changing its populations."""
    total = a + b
    if bool((torch.isfinite(total) & (a >= 0) & (b >= 0)).all()):
        return None
    failures = {}
    for name, pdf in (("a", a), ("b", b), ("total", total)):
        bad = ~torch.isfinite(pdf)
        if bool(bad.any()):
            index = bad.nonzero()[0].tolist()
            failures[name] = {"nonfinite_qyx": index}
        elif bool((pdf < 0).any()):
            index = [int(i) for i in torch.unravel_index(pdf.argmin(), pdf.shape)]
            failures[name] = {"minimum": float(pdf.min()), "qyx": index}
    return failures


def run_water_entry(
    n_cells: int,
    rho_a0: float,
    rho_b0: float,
    nu_a: float,
    nu_b: float,
    A: float,
    beta: float,
    gy: float,
    gap: float,
    steps: int,
    width: float = 4.0,
    dev: torch.device | None = None,
    sample_every: int = 10,
    tagged_probe: bool = False,
    recolor: str = "iso",
) -> dict:
    """Run a 2-D water-entry probe and measure the penetration depth."""
    if dev is None:
        dev = torch.device("cpu")
    ny = int(round(3.0 * n_cells))  # domain height = 3 * drop diameter
    nx = int(round(4.0 * n_cells))  # domain width = 4 * drop diameter
    f, g, y0, cy = init_water_entry(
        ny, nx, n_cells, gap, rho_a0, rho_b0, width, dev
    )
    wall = torch.zeros((ny, nx), dtype=torch.bool, device=dev)
    wall[[0, -1], :] = True
    move, clear_walls = _tank_transport(wall)
    f, g = clear_walls(f), clear_walls(g)
    m_a0, m_b0 = float(f.sum()), float(g.sum())
    if steps < 1 or sample_every < 1:
        raise ValueError("steps and sample_every must be positive")
    diagnostics = {
        "boundary": "periodic_x_halfway_bounce_back_y",
        "recolor": recolor,
        "pdf_failure": None,
    }

    tag = None
    tag_hist = []
    tag_failure = None
    if tagged_probe:
        y = torch.arange(ny, device=dev, dtype=f.dtype).view(ny, 1)
        x = torch.arange(nx, device=dev, dtype=f.dtype).view(1, nx)
        # Explicit initial source convention: geometric drop core, above pool.
        core = ((y-cy)**2 + (x-nx/2+.5)**2 <= (n_cells/2)**2) & (y < y0) & ~wall
        tag = f * core.unsqueeze(0)
        tag_hist.append({"step": 0, **material_penetration(tag.sum(0), surface=y0, diameter=n_cells, solid=wall)})

    depth_hist = []
    u_max_hist = []
    nan_step = None
    max_depth = 0.0
    max_depth_step = 0

    def collision(f, g):
        a, b = colorgradient_two_pdf_step(
            f, g, nu_a=nu_a, nu_b=nu_b, A=A, beta=beta,
            gx=0.0, gy=gy, solid_mask=wall, recolor=recolor,
        )
        failed = _invalid_pdfs(a, b)
        if failed:
            diagnostics["pdf_failure"] = {
                "step": step, "stage": "post_collision", "populations": failed,
                "pre_collision_u_max": spurious_current(f, g),
            }
            raise ValueError("nonfinite or negative post-collision PDFs")
        return a, b

    for step in range(1, steps + 1):
        try:
            if tagged_probe:
                f, g, tag = advance_tagged_two_pdf(
                    f, g, tag, collision=collision, streaming=move, boundary=clear_walls,
                )
            else:
                f, g = advance_two_pdf(
                    f, g, collision=collision, streaming=move, boundary=clear_walls,
                )
        except ValueError as exc:
            if diagnostics["pdf_failure"] is not None:
                if any("nonfinite_qyx" in detail for detail in
                       diagnostics["pdf_failure"]["populations"].values()):
                    nan_step = step
                break
            if tagged_probe:
                tag_failure = {"step": step, "reason": str(exc)}
                break
            raise
        if not bool(torch.isfinite(f).all() and torch.isfinite(g).all()):
            nan_step = step
            break
        if tagged_probe and (step % sample_every == 0 or step == steps):
            tag_hist.append({"step": step, **material_penetration(tag.sum(0), surface=y0, diameter=n_cells, solid=wall)})
        if step % sample_every == 0:
            rho_a, rho_b, rho, phi, ux, uy = two_pdf_macros(f, g)
            # penetration depth: max row index of the heavy phase below y0
            heavy = (rho_a > 0.5 * rho_a0) & ~wall
            below = heavy & (torch.arange(ny, device=dev).view(ny, 1) > y0)
            if bool(below.any()):
                max_row = int(below.any(dim=1).nonzero()[-1, 0])
                depth = (max_row - y0) / n_cells  # in units of D
                depth_hist.append((step, depth))
                if depth > max_depth:
                    max_depth = depth
                    max_depth_step = step
            u_max_hist.append((step, spurious_current(f, g)))

    if diagnostics["pdf_failure"] is not None or tag_failure is not None or nan_step is not None:
        return {
            **diagnostics,
            "tagged_probe": tagged_probe, "tag_failure": tag_failure,
            "tag_history": tag_hist, "physical_validation": False,
            "stable": False, "nan_step": nan_step,
            "n_cells": n_cells, "rho_a0": rho_a0, "rho_b0": rho_b0,
            "density_ratio": rho_a0 / rho_b0,
            "nu_a": nu_a, "nu_b": nu_b, "A": A, "beta": beta,
            "gy": gy, "gap": gap, "steps": steps, "width": width,
        }

    rho_a, rho_b, rho, phi, ux, uy = two_pdf_macros(f, g)
    return {
        **diagnostics,
        "stable": True,
        "tagged_probe": tagged_probe,
        "tag_history": tag_hist,
        "tag_failure": None,
        "physical_validation": False,
        "tag_metric_definition": "99% quantile of submerged tagged core mass; not calibrated to experiment",
        "nan_step": None,
        "n_cells": n_cells,
        "rho_a0": rho_a0, "rho_b0": rho_b0,
        "density_ratio": rho_a0 / rho_b0,
        "nu_a": nu_a, "nu_b": nu_b, "A": A, "beta": beta,
        "gy": gy, "gap": gap, "steps": steps, "width": width,
        "ny": ny, "nx": nx,
        "y0": y0, "cy": cy,
        "max_depth_D": max_depth,
        "penetration_metric_valid": False,
        "penetration_metric_limitation": "Deepest heavy row includes the initial pool and cannot measure drop penetration.",
        "max_depth_step": max_depth_step,
        "u_max": spurious_current(f, g),
        "u_max_hist": u_max_hist,
        "depth_hist": depth_hist,
        "phi_range": [float(phi.min().item()), float(phi.max().item())],
        "min_rho_a": float(rho_a[~wall].min().item()),
        "min_rho_b": float(rho_b[~wall].min().item()),
        "mass_drift_a_per_step": abs(float(f.sum()) - m_a0) / steps,
        "mass_drift_b_per_step": abs(float(g.sum()) - m_b0) / steps,
    }


def spurious_current(f: torch.Tensor, g: torch.Tensor) -> float:
    _ra, _rb, _rho, _phi, ux, uy = two_pdf_macros(f, g)
    return float(torch.sqrt(ux**2 + uy**2).max().item())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cells", type=int, default=40)
    ap.add_argument("--rho-a0", type=float, default=1000.0)
    ap.add_argument("--rho-b0", type=float, default=1.0)
    ap.add_argument("--nu-a", type=float, default=5.0)
    ap.add_argument("--nu-b", type=float, default=5.0)
    ap.add_argument("--A", type=float, default=0.0)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--gy", type=float, default=1e-4)
    ap.add_argument("--gap", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--width", type=float, default=4.0)
    ap.add_argument("--tagged-probe", action="store_true")
    ap.add_argument("--recolor", choices=("iso", "bounded_iso"), default="iso")
    ap.add_argument("--out", type=str, default="")
    a = ap.parse_args()

    dev = torch.device("cpu")
    t0 = time.perf_counter()
    r = run_water_entry(
        a.n_cells, a.rho_a0, a.rho_b0, a.nu_a, a.nu_b,
        a.A, a.beta, a.gy, a.gap, a.steps, a.width, dev,
        tagged_probe=a.tagged_probe, recolor=a.recolor,
    )
    r["wall_s"] = time.perf_counter() - t0
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1, default=str))
        print(f"wrote {a.out}")
    print(json.dumps({k: v for k, v in r.items() if k not in ("depth_hist", "u_max_hist")}, indent=1, default=str))
    return 1 if a.tagged_probe and not r['stable'] else 0


if __name__ == "__main__":
    raise SystemExit(main())
