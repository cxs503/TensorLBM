"""Command line entry points for the Model H entry solver.

Examples
--------
``python -m tensorlbm.modelh_entry.cli laplace``
``python -m tensorlbm.modelh_entry.cli hydrostatic``
``python -m tensorlbm.modelh_entry.cli piston --rows 6 --steps 2000``
``python -m tensorlbm.modelh_entry.cli closure --v0 0.20 --tag fr02``

Each command prints the numbers the case is supposed to prove and optionally
writes a JSON record with ``--out``.
"""

from __future__ import annotations

import argparse
import os

from .benchmarks import closure_case, dump, hydrostatic_case, laplace_case, piston_case
from .benchmarks3d import bubble_rise3d, hydrostatic_case3d, laplace_case3d, piston_case3d


def _cmd_laplace(args) -> None:
    rows = []
    print("R   eta  dp/(sigma/R)  max|u|", flush=True)
    for radius, eta in [(16, 4), (16, 3), (16, 2), (8, 3), (32, 3)]:
        r = laplace_case(radius, eta, steps=args.steps)
        rows.append(r)
        print("%3d %3d   %8.4f   %9.2e" % (r.radius, r.eta, r.ratio, r.max_speed), flush=True)
    if args.out:
        dump(rows, args.out)


def _cmd_hydrostatic(args) -> None:
    r = hydrostatic_case(steps=args.steps)
    for k, um, ur, vg in zip(r.steps, r.max_speed, r.rms_speed, r.gas_volume):
        print("k=%4d |u|max=%.2e |u|rms=%.2e Vgas=%.2f" % (k, um, ur, vg), flush=True)
    if args.out:
        dump(r, args.out)


def _cmd_piston(args) -> None:
    r = piston_case(rows=args.rows, lid_velocity=args.speed, steps=args.steps)
    print("      t    lid   V_gas    rho_g    p_EOS  p0V0/V  ratio  u_bulk     Mg", flush=True)
    for p in r.points:
        print(
            "%7.1f %6.2f %7.2f %8.5f %8.5f %8.5f %6.3f %8.4f %8.2f"
            % (
                p.t,
                p.lid,
                p.gas_volume,
                p.rho_g,
                p.p_eos,
                r.p0 * r.v0 / p.gas_volume,
                p.ratio,
                p.bulk_speed,
                p.gas_mass,
            ),
            flush=True,
        )
    print(
        "V/V0=%.3f  p/p0=%.3f  gas mass drift %.4f%%"
        % (r.points[-1].gas_volume / r.v0, r.points[-1].p_eos / r.p0, r.mass_drift_percent),
        flush=True,
    )
    if args.out:
        dump(r, args.out)


def _cmd_closure(args) -> None:
    r = closure_case(v0=args.v0, max_steps=args.steps, verbose=True)
    print(
        "V0=%.2f  Fr=%.2f We=%.1f Bo=%.1f  D=%.0f" % (r.v0, r.fr, r.we, r.bo, r.diameter),
        flush=True,
    )
    print(
        "prediction: h_p/d=%.2f (h_p=%.1f)  t_p=%.0f"
        % (r.hp_prediction / r.diameter, r.hp_prediction, r.tp_prediction),
        flush=True,
    )
    if r.t_close is None:
        print("no closure detected in %d steps" % args.steps, flush=True)
    else:
        print(
            "closure: t=%.1f  h_p=%.1f (%.2f d)  V=%.1f  p=%.3f p0"
            % (r.t_close, r.h_close, r.h_over_d, r.pocket_volume, r.pocket_pressure_ratio),
            flush=True,
        )
    for rec in r.trace[-8:]:
        print(rec, flush=True)
    if args.out:
        dump(r, args.out)


def _cmd_laplace3d(args) -> None:
    rows = []
    print("R   eta    n   dp/(2 sigma/R)   max|u|", flush=True)
    for radius, eta in [(12, 3), (12, 2), (10, 2)]:
        r = laplace_case3d(radius, eta, steps=args.steps, n=int(6 * radius + 30))
        rows.append(r)
        print(
            "%3d %3d %4d   %10.4f   %9.2e" % (r.radius, r.eta, r.nx, r.ratio, r.max_speed),
            flush=True,
        )
    if args.out:
        dump(rows, args.out)


def _cmd_hydrostatic3d(args) -> None:
    r = hydrostatic_case3d(steps=args.steps)
    for k, um, ur, vg in zip(r.steps, r.max_speed, r.rms_speed, r.gas_volume):
        print("k=%4d |u|max=%.2e |u|rms=%.2e Vgas=%.2f" % (k, um, ur, vg), flush=True)
    if args.out:
        dump(r, args.out)


def _cmd_piston3d(args) -> None:
    r = piston_case3d(side=args.side, lid_velocity=args.speed, steps=args.steps)
    print("      t    lid   V_gas    rho_g    p_EOS  p0V0/V  ratio  u_bulk     Mg", flush=True)
    for p in r.points:
        print(
            "%7.1f %6.2f %7.2f %8.5f %8.5f %8.5f %6.3f %8.4f %8.2f"
            % (
                p.t,
                p.lid,
                p.gas_volume,
                p.rho_g,
                p.p_eos,
                r.p0 * r.v0 / p.gas_volume,
                p.ratio,
                p.bulk_speed,
                p.gas_mass,
            ),
            flush=True,
        )
    print(
        "V/V0=%.3f  p/p0=%.3f  gas mass drift %.4f%%"
        % (r.points[-1].gas_volume / r.v0, r.points[-1].p_eos / r.p0, r.mass_drift_percent),
        flush=True,
    )
    if args.out:
        dump(r, args.out)


def _cmd_bubble3d(args) -> None:
    r = bubble_rise3d(radius=args.radius, steps=args.steps, every=args.every)
    print(
        "R=%.1f  dt=%.2f  liquid drift %.4f%%  gas drift %.4f%%"
        % (r.radius, r.dt, r.liquid_drift_percent, r.gas_drift_percent),
        flush=True,
    )
    for p in r.points:
        print(
            "t=%6.1f  zc=%7.3f  vz=%+.5f  V=%.2f  Mg=%.3f  p/p0=%.4f"
            % (p.t, p.zc, p.vz, p.volume, p.gas_mass, p.p_ratio),
            flush=True,
        )
    if args.out:
        dump(r, args.out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("laplace")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_laplace)

    p = sub.add_parser("hydrostatic")
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_hydrostatic)

    p = sub.add_parser("piston")
    p.add_argument("--rows", type=int, default=6)
    p.add_argument("--speed", type=float, default=0.06)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_piston)

    p = sub.add_parser("closure")
    p.add_argument("--v0", type=float, default=0.20)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_closure)

    p = sub.add_parser("laplace3d")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_laplace3d)

    p = sub.add_parser("hydrostatic3d")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_hydrostatic3d)

    p = sub.add_parser("piston3d")
    p.add_argument("--side", type=int, default=6)
    p.add_argument("--speed", type=float, default=0.06)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_piston3d)

    p = sub.add_parser("bubble3d")
    p.add_argument("--radius", type=float, default=6.0)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_bubble3d)

    args = ap.parse_args(argv)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    args.func(args)


if __name__ == "__main__":
    main()
