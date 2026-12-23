"""Pressure-driven layered (two-layer) Poiseuille — free-energy binary model.

Closure runner for ``GAP-LBM-MCMP-POISEUILLE`` (criterion ① interface < 5%,
② volume flow < 10%, ④ two-resolution trend) and ``FEAT-LBM-VERIFY-BENCH``
(spurious-current baseline).  The scored arm is the **free-energy binary model**
(Swift et al. 1996, ``FreeEnergyClosedChannel``, the R4/R5 migration target):
the Shan-Chen two-component pseudopotential model cannot meet the static-interface
spurious-current gate ``S < 0.005 u_max`` (its residual is a *bulk* vertical motion,
``docs/MCMP_STRATIFIED_POISEUILLE_R4.md`` §6), while the free-energy model has a
consistent pressure tensor and the flat interface is in mechanical equilibrium.

This runner sweeps the **viscosity ratio** ``mu1/mu2`` over ``{0.1, 1, 10}`` at
two channel resolutions (``ny=64`` and ``ny=128``, ``nx=4`` x-periodic) and
scores, per cell:

* interface position ``y_int`` (steepest ``phi=0`` crossing) vs the analytic
  half-way reference ``h = y0 - 0.5`` (criterion ①, < 5%);
* mixture volume flow ``Q_mix = sum_y u_mix(y)`` vs the closed-form two-layer
  solution (criterion ②, < 10%);
* **interface** spurious current ``S_ifc`` = max|u_parasitic| over the interface
  band ``|alpha - 0.5| < 0.25`` (criterion ③, < 0.005) — the standard LBM
  spurious-current definition; the *bulk* ``max|u_y|`` is reported alongside as
  a diagnostic (the SC-MCMP failure mode was a bulk vertical motion);
* mass conservation ``|M(t) - M(0)| / M(0)`` (criterion ⑥, < 0.1%).

Every number is written to a JSON record (``artifacts/poiseuille_<ny>_<M>.json``)
so the verdict is assembled with zero hand-copying.

Usage::

    PYTHONPATH=src python benchmarks/m34458_mcmp_poiseuille_laplace_closure/run_poiseuille.py \
        --ny 64 --M 0.1 --steps 30000 --out artifacts/poiseuille_64_0.1.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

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
# Default configuration (free-energy binary model)
# ---------------------------------------------------------------------------
# The interface width is xi = sqrt(2 kappa / A) = 1.41414 (kappa=0.1, A=0.1),
# ~3 cells 10-90% — the same as the verified LBM-MCMP-2LAYER-POISEUILLE cell.
# The viscosity ratio is carried by the composition-dependent relaxation time
#   tau_f(phi) = 0.5 (tau_top + tau_bot) + 0.5 (tau_top - tau_bot) phi
# so phi=+1 (top) gives tau_f_top and phi=-1 (bottom) gives tau_f_bottom.
#   nu = cs2 (tau - 0.5),  cs2 = 1/3.
# The three ratio levels use a common base nu=0.1 (tau=0.8):
#   M = mu1/mu2 = 0.1 : nu_bottom=0.1 (tau=0.8),  nu_top=1.0 (tau=3.5)
#   M = mu1/mu2 = 1   : nu_bottom=0.1 (tau=0.8),  nu_top=0.1 (tau=0.8)
#   M = mu1/mu2 = 10  : nu_bottom=1.0 (tau=3.5),  nu_top=0.1 (tau=0.8)
# G_x is kept at 5e-5 (low-Mach; u_max ~ 0.05 at the base viscosity).
DEFAULT = dict(
    A=0.1,
    kappa=0.1,
    Gamma=0.05,
    tau_phi=2.0,
    G_x=5e-5,
    dtype="float64",
    steps=30000,
)

#: viscosity ratio -> (tau_f_bottom, tau_f_top)  [nu = cs2*(tau-0.5)]
RATIO_TAUS = {
    0.1: (0.8, 3.5),  # nu_bottom=0.1, nu_top=1.0  -> mu1/mu2 = 0.1
    1.0: (0.8, 0.8),  # nu_bottom=nu_top=0.1      -> mu1/mu2 = 1
    10.0: (3.5, 0.8),  # nu_bottom=1.0, nu_top=0.1 -> mu1/mu2 = 10
}


def _interface_crossing(phi: torch.Tensor, ny: int) -> float:
    """Steepest ``phi = 0`` crossing in the fluid bulk (rows 1 .. ny-2).

    The free-energy order parameter is ``phi in [-1, +1]`` (``+1`` = top
    component, ``-1`` = bottom); the physical interface is the steepest
    ``phi = 0`` transition (the tanh centre), not the first crossing (which
    the SC wall force can place at the wall).
    """
    a = 0.5 * (phi + 1.0)
    a_row = a.mean(dim=1).tolist()
    best_j, best_g = None, -1.0
    for j in range(1, len(a_row) - 2):
        if (a_row[j] - 0.5) * (a_row[j + 1] - 0.5) <= 0 and a_row[j] != a_row[j + 1]:
            g = abs(a_row[j + 1] - a_row[j])
            if g > best_g:
                best_g, best_j = g, j
    if best_j is None:
        return float("nan")
    return best_j + (0.5 - a_row[best_j]) / (a_row[best_j + 1] - a_row[best_j])


def _interface_band_spurious(phi: torch.Tensor, uy: torch.Tensor) -> float:
    """Max |u_y| over the interface band ``|alpha - 0.5| < 0.25`` (fluid rows).

    This is the standard LBM *interface* spurious-current definition: the
    parasitic velocity that the diffuse interface itself creates.  The bulk
    ``max|u_y|`` (which the SC-MCMP failure mode showed to be a wall-driven
    vertical motion) is reported separately by the caller.
    """
    alpha = 0.5 * (phi + 1.0)
    band = (alpha - 0.5).abs() < 0.25
    band_bulk = band[1:-1, :]
    if not band_bulk.any():
        return 0.0
    return float(uy[1:-1, :][band_bulk].abs().max())


def run_cell(
    *,
    ny: int,
    nx: int = 4,
    M: float = 1.0,
    y0: float | None = None,
    steps: int = 30000,
    G_x: float = 5e-5,
    A: float = 0.1,
    kappa: float = 0.1,
    Gamma: float = 0.05,
    tau_phi: float = 2.0,
    dtype: str = "float64",
    sample_every: int = 2000,
) -> dict:
    """Run one (ny, M) cell of the layered-Poiseuille closure matrix."""
    if M not in RATIO_TAUS:
        raise ValueError(f"M must be one of {sorted(RATIO_TAUS)}, got {M!r}")
    tau_bot, tau_top = RATIO_TAUS[M]
    if y0 is None:
        y0 = 0.5 * (ny - 1)  # mid-channel

    cfg = ClosedChannelConfig(
        ny=ny,
        nx=nx,
        A=A,
        kappa=kappa,
        Gamma=Gamma,
        tau_f_bottom=tau_bot,
        tau_f_top=tau_top,
        tau_phi=tau_phi,
        G_x=G_x,
        dtype=getattr(torch, dtype),
    )
    ch = FreeEnergyClosedChannel(cfg)
    ch.init_stratified(y0=y0)

    # mass conservation: track the total fluid mass (sum of rho) over time
    rho0, _, _, _ = ch.macroscopic()
    mass0 = float(rho0.sum())

    t0 = time.time()
    hist: list[dict] = []
    for step in range(1, steps + 1):
        ch.step()
        if step % sample_every == 0 or step == steps:
            rho, ux, uy, phi = ch.macroscopic()
            finite = bool(torch.isfinite(ch.f).all() and torch.isfinite(ch.g).all())
            if not finite:
                hist.append(dict(Step=step, finite=False))
                break
            u_max = float(ux[1:-1].abs().max())
            spurious_bulk = float(uy[1:-1].abs().max())
            spurious_ifc = _interface_band_spurious(phi, uy)
            hist.append(
                dict(
                    step=step,
                    u_max=u_max,
                    spurious_bulk=spurious_bulk,
                    spurious_ifc=spurious_ifc,
                    mass=float(rho.sum()),
                    finite=True,
                )
            )
    wall_time = time.time() - t0

    rho, ux, uy, phi = ch.macroscopic()
    finite = bool(torch.isfinite(ch.f).all() and torch.isfinite(ch.g).all())
    prof = ux.mean(dim=1).tolist()
    u_max = float(ux[1:-1].abs().max())
    spurious_bulk = float(uy[1:-1].abs().max())
    spurious_ifc = _interface_band_spurious(phi, uy)

    # --- interface position (steepest phi=0 crossing) ---
    y_int = _interface_crossing(phi, ny)

    # --- analytic two-layer reference (half-way wall convention) ---
    H_eff = float(ny - 2)
    h = y0 - 0.5
    nu_lo = CS2 * (tau_bot - 0.5)
    nu_up = CS2 * (tau_top - 0.5)
    ana = layered_reference(ny, dict(H=H_eff, h=h, y_offset=0.5), G_x, nu_lo, nu_up)
    ref_prof = sample_profile(ana, 0.5, ny)

    # --- mixture volume flow (mass-averaged) ---
    # For the free-energy model the fluid is a single component with a
    # composition-dependent viscosity; the "mixture" velocity is the fluid
    # velocity itself (rho ~ 1 everywhere).
    Q_mix = float(sum(prof))
    Q_ref = ana["Q_total"]

    # --- gates ---
    norm = math.sqrt(sum(v * v for v in ref_prof)) or 1e-300
    l2 = math.sqrt(sum((a - b) ** 2 for a, b in zip(prof, ref_prof))) / norm
    iface_err = abs(y_int - h) / h if h else float("nan")
    spurious_ratio_ifc = spurious_ifc / u_max if u_max > 1e-30 else float("inf")
    spurious_ratio_bulk = spurious_bulk / u_max if u_max > 1e-30 else float("inf")
    mass_drift = abs(float(rho.sum()) - mass0) / max(mass0, 1e-30)

    # steady-state gate: relative change of u_max over the last three samples
    steady = False
    if len(hist) >= 5 and all(h.get("finite") for h in hist[-3:]):
        u_tail = [h["u_max"] for h in hist[-3:]]
        denom = max(abs(u_tail[-1]), 1e-30)
        steady = abs(u_tail[-1] - u_tail[0]) / denom < 1e-3

    return dict(
        benchmark="M34458-MCMP-POISEUILLE-LAPLACE-CLOSURE",
        cell=dict(ny=ny, nx=nx, M=M, y0=y0, steps=steps, G_x=G_x),
        model=dict(
            name="free-energy-binary",
            A=A,
            kappa=kappa,
            Gamma=Gamma,
            tau_phi=tau_phi,
            tau_f_bottom=tau_bot,
            tau_f_top=tau_top,
            nu_lower=nu_lo,
            nu_upper=nu_up,
            xi=(2.0 * kappa / A) ** 0.5,
        ),
        run=dict(
            finite=finite,
            steady=steady,
            steps_total=hist[-1]["step"] if hist else 0,
            wall_seconds=wall_time,
            u_max=u_max,
            spurious_bulk=spurious_bulk,
            spurious_ifc=spurious_ifc,
            spurious_ratio_ifc=spurious_ratio_ifc,
            spurious_ratio_bulk=spurious_ratio_bulk,
            interface_crossing=y_int,
            Q_mix=Q_mix,
            mass_drift=mass_drift,
            mass0=mass0,
            mass_final=float(rho.sum()),
            u_profile=prof,
            history=hist,
        ),
        analytical=dict(
            H=H_eff,
            h=h,
            nu_lower=nu_lo,
            nu_upper=nu_up,
            Q_total=Q_ref,
            u_interface=ana["b_low"] * h + ana["a_low"] * h * h,
            profile=ref_prof,
        ),
        comparison=dict(
            l2_err=l2,
            l2_tol=0.05,
            l2_pass=l2 <= 0.05,
            interface_err=iface_err,
            interface_tol=0.05,
            interface_pass=iface_err <= 0.05,
            Q_err=(Q_mix - Q_ref) / Q_ref,
            Q_tol=0.10,
            Q_pass=abs(Q_mix - Q_ref) / Q_ref <= 0.10,
            spurious_ratio_ifc=spurious_ratio_ifc,
            spurious_tol=0.005,
            spurious_pass=spurious_ratio_ifc <= 0.005,
            spurious_ratio_bulk=spurious_ratio_bulk,
            mass_drift=mass_drift,
            mass_tol=0.001,
            mass_pass=mass_drift < 0.001,
        ),
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ny", type=int, default=64)
    ap.add_argument("--nx", type=int, default=4)
    ap.add_argument("--M", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=DEFAULT["steps"])
    ap.add_argument("--out", default="artifacts/poiseuille.json")
    args = ap.parse_args(argv)

    rec = run_cell(ny=args.ny, nx=args.nx, M=args.M, steps=args.steps)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(rec, fh, indent=1)

    c = rec["comparison"]
    print("\n" + "=" * 70)
    print(f"ny={args.ny}  M={args.M}  finite={rec['run']['finite']}  steady={rec['run']['steady']}")
    print(
        f"u_max={rec['run']['u_max']:.6f}  S_ifc={rec['run']['spurious_ifc']:.6e}  "
        f"ratio_ifc={c['spurious_ratio_ifc']:.6e}  S_bulk={rec['run']['spurious_bulk']:.6e}"
    )
    print(
        f"interface={rec['run']['interface_crossing']:.4f}  ref={rec['analytical']['h']:.4f}  "
        f"err={c['interface_err']:.6f}"
    )
    print(
        f"Q_mix={rec['run']['Q_mix']:.6f}  Q_ref={rec['analytical']['Q_total']:.6f}  "
        f"err={c['Q_err'] * 100:+.2f}%"
    )
    print(f"L2={c['l2_err']:.6f}  mass_drift={c['mass_drift']:.6e}")
    print(
        f"gates: L2={c['l2_pass']}  iface={c['interface_pass']}  "
        f"Q={c['Q_pass']}  spurious={c['spurious_pass']}  mass={c['mass_pass']}"
    )
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
