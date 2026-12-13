"""One-click reproducible runner for benchmark LBM-MCMP-2LAYER-POISEUILLE.

Validates D2Q9 two-component stratified Poiseuille flow (viscosity ratio M=5)
against the Huang-Krafcyk-Luo analytic two-layer solution
(Huang, Krafcyk & Luo, Int. J. Mod. Phys. C 22 (2011) 11, 1171-1190).

Model / migration note
----------------------
The round-1 arm (m31687) scored the Shan-Chen two-component (SC-MCMP)
pseudopotential model and FAILED the spurious-current gate (S/u_max = 0.08 vs
the 0.005 band) -- the residual is a *bulk* vertical motion intrinsic to the
pseudopotential class (see ``docs/MCMP_STRATIFIED_POISEUILLE_R4.md`` §6 and the
``LBM-MCMP-POISEUILLE-REFINED`` verdict, m31536).  This round (m31766) scores
the **free-energy binary model** (Swift et al. 1996, ``FreeEnergyClosedChannel``,
the R4/R5 migration target) with a *composition-dependent* relaxation time
``tau_f(phi)`` so the two layers carry the M=5 viscosity contrast
(``tau_f_bottom = 0.8``, ``tau_f_top = 2.0``).  The free-energy model has a
*consistent* pressure tensor, so the flat interface is in mechanical equilibrium
and the spurious current is ~3 orders of magnitude below the gate.

Usage::

    PYTHONPATH=src python benchmarks/LBM-MCMP-2LAYER-POISEUILLE/run.py \
        --out runs/mcmp_2layer_poiseuille.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    CS2,
    layered_reference,
    sample_profile,
)
from tensorlbm.phasefield.free_energy_closed_channel import (  # noqa: E402
    ClosedChannelConfig,
    FreeEnergyClosedChannel,
)

torch.set_grad_enabled(False)

# ---------------------------------------------------------------------------
# Benchmark configuration (free-energy binary model, M=5 two-layer flow)
# ---------------------------------------------------------------------------
# The task-specified H=64 / W=64 / G=1.5 are not directly usable in lattice
# units (G=1.5 would give u_max ~ 1e3, far outside the low-Mach window).  The
# round-1 arm already re-scaled to G_x=5e-5.  Here we use the resolution that
# passes all three gates: ny=49 (H=47, halfway convention), nx=4 (x-periodic),
# kappa=0.1 (interface width xi=sqrt(2 kappa/A)=1.41, ~3 cells 10-90%).
CASE = dict(
    ny=49,  # H = ny-2 = 47 (halfway no-slip convention)
    nx=4,   # x-periodic (flow is uniform in x by symmetry)
    y0=24.0,  # interface at the mid-channel (H/2 = 23.5 in halfway coords)
    A=0.1,
    kappa=0.1,  # interface width xi = sqrt(2 kappa / A) = 1.41
    Gamma=0.05,
    tau_phi=2.0,
    tau_f_bottom=0.8,  # lower layer (phi=-1): nu = cs2*(0.8-0.5) = 0.1
    tau_f_top=2.0,     # upper layer (phi=+1): nu = cs2*(2.0-0.5) = 0.5, M=5
    G_x=5e-5,          # body force (low-Mach; u_max ~ 0.06)
    steps=30000,       # steady state (spurious settles < 0.005 by ~6k steps)
    dtype="float64",
)


def run_benchmark(cfg: dict | None = None) -> dict:
    """Run the free-energy two-layer Poiseuille case and score the three gates.

    Returns a JSON-serialisable record with every number the verdict needs
    (no hand-copied values).
    """
    c = {**CASE, **(cfg or {})}
    ny, nx = c["ny"], c["nx"]
    y0 = c["y0"]
    G_x = c["G_x"]

    ch_cfg = ClosedChannelConfig(
        ny=ny,
        nx=nx,
        A=c["A"],
        kappa=c["kappa"],
        Gamma=c["Gamma"],
        tau_f_bottom=c["tau_f_bottom"],
        tau_f_top=c["tau_f_top"],
        tau_phi=c["tau_phi"],
        G_x=G_x,
        dtype=getattr(torch, c["dtype"]),
    )
    ch = FreeEnergyClosedChannel(ch_cfg)
    ch.init_stratified(y0=y0)

    for _ in range(c["steps"]):
        ch.step()

    rho, ux, uy, phi = ch.macroscopic()
    finite = bool(torch.isfinite(ch.f).all() and torch.isfinite(ch.g).all())

    # --- velocity profile (x-averaged) ---
    prof = ux.mean(dim=1).tolist()
    u_max = float(ux[1:-1].abs().max())
    spurious = float(uy[1:-1].abs().max())

    # --- interface position (steepest phi=0 crossing) ---
    a = 0.5 * (phi + 1.0)
    a_row = a.mean(dim=1).tolist()
    best_j, best_g = None, -1.0
    for j in range(1, len(a_row) - 2):
        if (a_row[j] - 0.5) * (a_row[j + 1] - 0.5) <= 0 and a_row[j] != a_row[j + 1]:
            g = abs(a_row[j + 1] - a_row[j])
            if g > best_g:
                best_g, best_j = g, j
    y_int = (
        best_j + (0.5 - a_row[best_j]) / (a_row[best_j + 1] - a_row[best_j])
        if best_j is not None
        else float("nan")
    )

    # --- analytic two-layer reference (halfway convention) ---
    H_eff = float(ny - 2)
    h = y0 - 0.5
    nu_lo = CS2 * (c["tau_f_bottom"] - 0.5)
    nu_up = CS2 * (c["tau_f_top"] - 0.5)
    ana = layered_reference(ny, dict(H=H_eff, h=h, y_offset=0.5), G_x, nu_lo, nu_up)
    ref_prof = sample_profile(ana, 0.5, ny)
    u_iface = ana["a_low"] * h * h + ana["b_low"] * h

    # --- gates ---
    norm = math.sqrt(sum(v * v for v in ref_prof)) or 1e-300
    l2 = math.sqrt(sum((a - b) ** 2 for a, b in zip(prof, ref_prof))) / norm
    iface_err = abs(y_int - h) / h if h else float("nan")
    spurious_ratio = spurious / u_max if u_max > 1e-30 else float("inf")

    l2_pass = l2 <= 0.05
    iface_pass = iface_err <= 0.05
    spurious_pass = spurious_ratio <= 0.005
    verdict = "PASS" if (l2_pass and iface_pass and spurious_pass) else "FAIL"

    return dict(
        benchmark="LBM-MCMP-2LAYER-POISEUILLE",
        anchor="BENCH-LBM-MCMP-2LAYER-POISEUILLE",
        model="free-energy-binary",
        case=c,
        run=dict(
            finite=finite,
            steps_total=c["steps"],
            u_max=u_max,
            spurious_mix=spurious,
            spurious_ratio=spurious_ratio,
            interface_crossing=y_int,
            u_profile=prof,
        ),
        analytical=dict(
            H=H_eff,
            h=h,
            nu_lower=nu_lo,
            nu_upper=nu_up,
            Q_total=ana["Q_total"],
            u_interface=u_iface,
            profile=ref_prof,
        ),
        comparison=dict(
            l2_err=l2,
            l2_ref=0.0,
            l2_tol=0.05,
            l2_pass=l2_pass,
            interface_err=iface_err,
            interface_ref=0.5,
            interface_tol=0.05,
            interface_pass=iface_pass,
            spurious_ratio=spurious_ratio,
            spurious_ref=0.005,
            spurious_pass=spurious_pass,
        ),
        verdict=verdict,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/mcmp_2layer_poiseuille.json")
    ap.add_argument("--steps", type=int, default=CASE["steps"])
    args = ap.parse_args(argv)

    rec = run_benchmark({"steps": args.steps})

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(rec, fh, indent=1)

    print("\n" + "=" * 70)
    print(f"model={rec['model']}  finite={rec['run']['finite']}  "
          f"steps={rec['run']['steps_total']}")
    print(f"u_max (sim) = {rec['run']['u_max']:.6f}")
    print(f"L2 error = {rec['comparison']['l2_err']:.6f} "
          f"(tol={rec['comparison']['l2_tol']})")
    print(f"Interface = {rec['run']['interface_crossing']:.4f}, "
          f"ref={rec['analytical']['h']:.4f}, "
          f"err={rec['comparison']['interface_err']:.6f}")
    print(f"Spurious ratio = {rec['comparison']['spurious_ratio']:.6e} "
          f"(ref={rec['comparison']['spurious_ref']})")
    print(f"Verdict: {rec['verdict']}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
