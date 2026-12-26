"""Benchmark runner: MCMP two-layer stratified Poiseuille (LBM-MCMP-POISEUILLE-2LAYER-REF).

One-click reproduction of the benchmark case declared in ``case.json``:

    PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-2LAYER-REF/run.py \
        --M 1,3,5 --H 32 --f 0.5,0.25 --out runs/mcmp_poiseuille_sweep.json

Reuses the verified TensorLBM infrastructure (no new solver code):

* ``benchmarks/verified/mcmp_stratified_poiseuille/run_sweep.py::run_case``
  -- the SC-MCMP D2Q9 runner (collide_sc_two_component + stream +
  post-streaming bounce-back),
* ``benchmarks/verified/mcmp_stratified_poiseuille/analytic.py``
  -- the closed-form two-layer Poiseuille reference (Huang, Krafcyk, Luo 2011,
  Eq.15-18) with the mixture viscosity rule.

Reference convention (pre-declared, see case.json):
  * half-way wall convention: H = ny - 2, no-slip planes at y = 0 and y = H,
    lattice rows sampled at y = j - 0.5;
  * mixture viscosity rule: nu_layer = rho_heavy*nu1 + rho_light*nu2
    (continuum limit of the co-moving two-component BGK model);
  * the reference is evaluated at the simulation's *steady-state* interface
    position h_meas (the alpha=0.5 crossing, row-index minus 0.5), because the
    two-layer closed form is a function of the interface position and the
    SC model does not hold the interface exactly at the initial row.  The
    design value h_design = f*H is reported alongside.

Metrics per (M, f) cell:
  * Q_total  -- mixture volume flow rate sum_y u_mix(y)   [primary, 10% gate]
  * u_max    -- max |u_mix| over fluid rows
  * h_meas   -- steady-state interface position (fraction of H reported)
  * S/u_max  -- spurious-current ratio (informational, 0.005 threshold)
  * phi_contrast, steady, finite -- gates
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "benchmarks", "verified", "mcmp_stratified_poiseuille"))

from analytic import (  # noqa: E402
    compute_tau_upper,
    layer_viscosities,
    layered_reference,
    sample_profile,
)
from run_sweep import run_case  # noqa: E402


def reference_at(
    ny: int,
    H: float,
    h: float,
    G_x: float,
    M: float,
    rho_heavy: float,
    rho_light: float,
    tau_lower: float,
) -> dict:
    """Two-layer reference (mixture rule) at interface position ``h`` (wall coords)."""
    tau_upper = compute_tau_upper(tau_lower, M)
    nu_low, nu_up = layer_viscosities(tau_lower, tau_upper, rho_heavy, rho_light, "mixture")
    ref = layered_reference(ny, dict(H=H, h=h, y_offset=0.5), G_x, nu_low, nu_up)
    prof = sample_profile(ref, 0.5, ny)
    return dict(
        h=h,
        nu_lower=nu_low,
        nu_upper=nu_up,
        tau_upper=tau_upper,
        Q_total=ref["Q_total"],
        Q_lower=ref["Q_lower"],
        Q_upper=ref["Q_upper"],
        u_max=max(prof),
        profile=prof,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--M", default="1,3,5", help="viscosity ratios, comma list")
    p.add_argument("--H", type=float, default=32.0, help="effective channel height (half-way)")
    p.add_argument("--f", default="0.5,0.25", help="interface positions as fraction of H")
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--Gx", type=float, default=5e-5)
    p.add_argument("--G12", type=float, default=-2.5)
    p.add_argument("--tau-lower", type=float, default=1.0)
    p.add_argument("--rho-heavy", type=float, default=0.7)
    p.add_argument("--rho-light", type=float, default=0.3)
    p.add_argument("--width", type=float, default=3.0, help="tanh interface width")
    p.add_argument("--u-eq", default="viscous", choices=["self", "mixture", "viscous"])
    p.add_argument("--force-scheme", default="guo", choices=["shift", "guo"])
    p.add_argument("--wall-mode", default="mirror", choices=["dry", "mirror"])
    p.add_argument("--nx", type=int, default=4)
    p.add_argument("--out", default=os.path.join(_HERE, "runs", "mcmp_poiseuille_sweep.json"))
    args = p.parse_args()

    H = float(args.H)
    ny = int(round(H)) + 2  # half-way: H = ny - 2
    cells = []
    for M in [float(x) for x in args.M.split(",")]:
        for f in [float(x) for x in args.f.split(",")]:
            half = int(round(f * ny))
            h_design = f * H
            print(f"=== M={g(M)} f={g(f)} ny={ny} half={half} h_design={h_design} ===", flush=True)
            rec = run_case(
                ny=ny,
                nx=args.nx,
                half=half,
                tau_lower=args.tau_lower,
                tau_upper=compute_tau_upper(args.tau_lower, M),
                G_x=args.Gx,
                steps=args.steps,
                G_12=args.G12,
                u_eq=args.u_eq,
                force_scheme=args.force_scheme,
                rho_heavy=args.rho_heavy,
                rho_light=args.rho_light,
                interface_width=args.width,
                mode="two_phase",
                wall_mode=args.wall_mode,
            )
            if rec.get("interrupted"):
                print(f"!! M={g(M)} f={g(f)} interrupted at step {rec['step']}", flush=True)
                cells.append(dict(M=M, f=f, interrupted=True, step=rec["step"]))
                continue

            h_meas = float(rec["interface_crossing"]) - 0.5  # row-index -> wall coords
            ref_meas = reference_at(
                ny, H, h_meas, args.Gx, M, args.rho_heavy, args.rho_light, args.tau_lower
            )
            ref_design = reference_at(
                ny, H, h_design, args.Gx, M, args.rho_heavy, args.rho_light, args.tau_lower
            )

            Q = float(rec["Q_mix"])
            umax = float(rec["u_max_mix"])
            spurious = float(rec["spurious_mix"])
            cell = dict(
                M=M,
                f=f,
                ny=ny,
                half=half,
                h_design=h_design,
                h_meas=h_meas,
                f_meas=h_meas / H,
                finite=bool(rec["finite"]),
                steady=bool(rec["steady"]),
                phi_contrast=float(rec["phi_contrast"]),
                stratified=bool(rec["stratified"]),
                Q_total=Q,
                u_max=umax,
                spurious_ratio=spurious / umax if umax > 0 else float("nan"),
                mass_drift_1=float(rec["mass_drift_1"]),
                mass_drift_2=float(rec["mass_drift_2"]),
                ref_at_h_meas=dict(
                    Q_total=ref_meas["Q_total"],
                    u_max=ref_meas["u_max"],
                    Q_lower=ref_meas["Q_lower"],
                    Q_upper=ref_meas["Q_upper"],
                    nu_lower=ref_meas["nu_lower"],
                    nu_upper=ref_meas["nu_upper"],
                ),
                ref_at_h_design=dict(
                    Q_total=ref_design["Q_total"],
                    u_max=ref_design["u_max"],
                ),
                rel_error_Q_vs_hmeas=(Q - ref_meas["Q_total"]) / ref_meas["Q_total"],
                rel_error_umax_vs_hmeas=(umax - ref_meas["u_max"]) / ref_meas["u_max"],
                rel_error_Q_vs_hdesign=(Q - ref_design["Q_total"]) / ref_design["Q_total"],
                rel_error_umax_vs_hdesign=(umax - ref_design["u_max"]) / ref_design["u_max"],
                u_profile_mix=rec["u_profile_mix"],
                ref_profile_at_hmeas=ref_meas["profile"],
                runtime=rec["runtime"],
            )
            cells.append(cell)
            print(
                f"   Q={Q:.6f} (ref@h_meas {ref_meas['Q_total']:.6f}, err {cell['rel_error_Q_vs_hmeas']:+.2%}; "
                f"ref@h_design {ref_design['Q_total']:.6f}, err {cell['rel_error_Q_vs_hdesign']:+.2%}) "
                f"u_max={umax:.6f} (err {cell['rel_error_umax_vs_hmeas']:+.2%}) "
                f"h_meas={h_meas:.3f} (design {h_design}) steady={rec['steady']} phi={rec['phi_contrast']:.2f}",
                flush=True,
            )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(
            dict(
                case="LBM-MCMP-POISEUILLE-2LAYER-REF",
                config=dict(
                    H=H,
                    ny=ny,
                    M=[float(x) for x in args.M.split(",")],
                    f=[float(x) for x in args.f.split(",")],
                    G_x=args.Gx,
                    G_12=args.G12,
                    steps=args.steps,
                    tau_lower=args.tau_lower,
                    rho_heavy=args.rho_heavy,
                    rho_light=args.rho_light,
                    interface_width=args.width,
                    u_eq=args.u_eq,
                    force_scheme=args.force_scheme,
                    wall_mode=args.wall_mode,
                    nx=args.nx,
                ),
                cells=cells,
            ),
            fh,
            indent=1,
        )
    print(f"wrote {args.out}", flush=True)


def g(x: float) -> str:
    """Compact float formatting for logs."""
    return f"{x:g}"


if __name__ == "__main__":
    main()
