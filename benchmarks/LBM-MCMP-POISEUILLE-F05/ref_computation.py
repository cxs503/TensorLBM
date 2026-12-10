"""Step-0 reference computation for benchmark LBM-MCMP-POISEUILLE-F05.

Independently computes the closed-form two-layer (stratified) Poiseuille
references for the symmetric M=1 case, in lattice units (rho=1, cs^2=1/3).

Physics (Huang, Krafcyk & Luo 2011, Eq. 15-18):
  Two immiscible layers, lower 0<=y<=h with nu_lower, upper h<=y<=H with
  nu_upper, both driven by a uniform body force G_x per unit mixture volume,
  no-slip at y=0 and y=H, velocity and shear stress continuous at y=h:

      u_i'' = -G/nu_i
      u_lower(0)=0, u_upper(H)=0
      u_lower(h)=u_upper(h),  nu_lower u_lower'(h) = nu_upper u_upper'(h)

  For M=1 (nu_lower=nu_upper=nu) this reduces to the single-layer parabola
      u(y) = G/(2 nu) * y * (H - y)
  with u_max = G H^2/(8 nu) at y=H/2 and Q_total = G H^3/(12 nu).

Wall convention (the key correction vs the design refs):
  The design refs assumed H = ny-1 = 32.  The in-repo wall_calibration
  control (single-phase Poiseuille through the *identical*
  collision/streaming/bounce-back path, see
  benchmarks/verified/mcmp_stratified_poiseuille/result.json, cell
  walls_ny33_tau1) measures the no-slip planes at the half-way position,
  i.e. H = ny-2 = 31 for ny=33 (u_max error 0.056% at H=31 vs 6.2% at H=32).
  The verified H=31 is used here.

Usage::

    python benchmarks/LBM-MCMP-POISEUILLE-F05/ref_computation.py
        --out benchmarks/LBM-MCMP-POISEUILLE-F05/ref.json
"""

from __future__ import annotations

import argparse
import json
import os

CS2 = 1.0 / 3.0


def case1_mcmp(
    G_x: float = 5e-05,
    ny: int = 33,
    H: float | None = None,
    M: float = 1.0,
    f: float = 0.5,
    tau_lower: float = 1.0,
    spurious_threshold: float = 0.005,
) -> dict:
    """Closed-form references for the symmetric (M=1, f=0.5) case."""
    H = float(ny - 2) if H is None else float(H)  # verified half-way convention
    nu_lower = CS2 * (tau_lower - 0.5)
    nu_upper = M * nu_lower
    h = f * H

    # Generic two-layer closed form (degenerates to the parabola for M=1).
    a_low = -G_x / (2.0 * nu_lower)
    a_up = -G_x / (2.0 * nu_upper)
    k = nu_upper / nu_lower
    b_up = (a_up * (h * h - H * H) - a_low * h * h) / (H - h + k * h)
    b_low = k * b_up
    c_up = -a_up * H * H - b_up * H

    def u(y: float) -> float:
        if y <= h:
            return a_low * y * y + b_low * y
        return a_up * y * y + b_up * y + c_up

    # Peak location: for M=1 the parabola peaks at y=H/2=h; in general the
    # peak is in the more viscous layer.  For M=1 both coincide with h.
    y_peak = h if M == 1.0 else (h if nu_lower >= nu_upper else H - h)
    u_max = u(y_peak)
    u_interface = u(h)
    Q_total = (
        G_x * H**3 / (12.0 * nu_lower)
        if M == 1.0
        else (
            a_low * h**3 / 3.0
            + b_low * h**2 / 2.0
            + a_up * (H**3 - h**3) / 3.0
            + b_up * (H * H - h * h) / 2.0
            + c_up * (H - h)
        )
    )

    # Self-consistency: the M=1 closed form must equal the parabola values.
    u_max_parabola = G_x * H * H / (8.0 * nu_lower)
    Q_parabola = G_x * H**3 / (12.0 * nu_lower)
    assert abs(u_max - u_max_parabola) < 1e-12, (u_max, u_max_parabola)
    assert abs(Q_total - Q_parabola) < 1e-12, (Q_total, Q_parabola)

    return dict(
        case="LBM-MCMP-POISEUILLE-F05",
        params=dict(
            G_x=G_x,
            ny=ny,
            H=H,
            M=M,
            f=f,
            tau_lower=tau_lower,
            nu_lower=nu_lower,
            nu_upper=nu_upper,
            h=h,
        ),
        refs=dict(
            u_max=u_max,
            Q_total=Q_total,
            u_interface=u_interface,
            interface_position=f,
            spurious_current_threshold=spurious_threshold,
        ),
        profile=[u(float(j)) for j in range(ny)],
        wall_convention="half-way, H = ny-2 (verified by wall_calibration control)",
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref.json")
    )
    args = ap.parse_args(argv)
    rec = case1_mcmp()
    with open(args.out, "w") as fh:
        json.dump(rec, fh, indent=1)
    r = rec["refs"]
    print(f"H={rec['params']['H']:g}  nu={rec['params']['nu_lower']:.6f}")
    print(f"u_max={r['u_max']:.6f}  Q_total={r['Q_total']:.6f}  u_interface={r['u_interface']:.6f}")
    print(
        f"interface_position={r['interface_position']}  spurious_threshold={r['spurious_current_threshold']}"
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
