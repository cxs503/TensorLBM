"""X104: C_T(Re) ladder + form-factor consistency across Table 14 bare-hull points.

Pure-math diagnostic (no solver step, no remote job).  Zero hand-copying: every
experimental point, the ITTC-1957 friction line, and the analytic bare-hull
wetted area are imported from the repository at runtime.

Scope
-----
The frozen SUBOFF accuracy protocol (PROTOCOL §1) fixes the primary anchor at
Re_L = 1.1647e7 with C_T_exp = 0.003142 (Liu & Huang 1998, Table 14, point at
5.92 kn).  The benchmark case (``benchmarks/LBM-SUBOFF-BENCH/case.json``)
pre-declares alternative A3 as a *diagnostic only*: the LBM supplies the form
factor (1+k) while the ITTC-1957 line supplies C_F at the anchor Re.  Whether
that hybrid path is trustworthy over a Re range depends on the form factor
(1+k) = C_T / C_F being approximately constant across the measured speeds.

This tool builds the experimental-side ladder: for each of the six transcribed
bare-hull Table 14 points it computes

    V   = speed_knots * 0.514444            [m/s]
    Re  = V * L / nu                         [-]
    C_T = F / (0.5 * rho * V^2 * S)          [-]
    C_F = 0.075 / (log10(Re) - 2)^2         [-]   (ITTC-1957)
    (1+k) = C_T / C_F                        [-]

and reports the form-factor consistency (median, spread, per-point deviation
from the median) plus a parametric sensitivity of (1+k) to +/-1 % force and
speed perturbations.  It is a diagnostic, not a substitute for the primary
anchor, and it makes no physical-accuracy claim about the solver.

Constants
---------
``rho_water`` defaults to the repository value used by
``examples/suboff_experimental_resistance.py`` (998.2 kg/m^3).  ``nu_water``
defaults to the value *implied by the frozen primary anchor* (Re_L = 1.1647e7
at 5.92 kn), i.e. nu = V*L/Re ~= 1.139e-6 m^2/s, so that the main-anchor form
factor reproduces the protocol reference (1+k) = 1.075.  The repository
default (1.004e-6 m^2/s, ~20 C water) gives a higher Re and a higher absolute
form factor; the form-factor *consistency* diagnostic (the spread across
points) is robust to this uniform viscosity choice, and the per-point Re is
reported so the convention is auditable.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from tensorlbm.suboff_cad import suboff_analytic_wetted_area
from tensorlbm.suboff_reference_data import (
    SUBOFF_TOW_TANK_RESISTANCE_TABLE14,
    compute_ittc1957_cf,
)

# Frozen protocol constants (PROTOCOL §1 / SP0).  These are the *reference*
# values the ladder is checked against; they are not re-derived here.
MODEL_LENGTH_M = 4.356
RHO_WATER_DEFAULT = 998.2
PRIMARY_ANCHOR_SPEED_KNOTS = 5.92
PRIMARY_ANCHOR_CT_REF = 0.003142
PRIMARY_ANCHOR_RE_REF = 1.1647e7
FORM_FACTOR_REF = 1.075
KNOT_TO_MPS = 0.514444
# Viscosity implied by the frozen primary anchor (Re = V*L/nu at 5.92 kn).
# Derived, not hand-copied: the protocol fixes Re_L=1.1647e7 at 5.92 kn, which
# pins nu.  The repository default (1.004e-6 m^2/s, ~20 C water) gives a higher
# Re and a higher absolute form factor; the *consistency* (spread) diagnostic is
# robust to this uniform choice, and the per-point Re is reported so the
# convention is auditable.
NU_ANCHOR = PRIMARY_ANCHOR_SPEED_KNOTS * KNOT_TO_MPS * MODEL_LENGTH_M / PRIMARY_ANCHOR_RE_REF
NU_WATER_DEFAULT = NU_ANCHOR


@dataclass(frozen=True)
class LadderPoint:
    """One experimental point mapped onto the C_T(Re) / form-factor ladder."""

    speed_knots: float
    resistance_n: float
    speed_mps: float
    re: float
    c_t: float
    c_f: float
    form_factor: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def analytic_wetted_area_m2(
    length_m: float = MODEL_LENGTH_M, samples: int = 200_001
) -> float:
    """Analytic bare-hull wetted area in m^2 (appendages excluded)."""
    return suboff_analytic_wetted_area(length=length_m, samples=samples)


def _point_ladder(
    speed_knots: float,
    resistance_n: float,
    rho_water: float,
    nu_water: float,
    length_m: float,
    s_m2: float,
) -> LadderPoint:
    if min(rho_water, nu_water, length_m, s_m2) <= 0.0:
        raise ValueError("physical constants must be positive")
    v = speed_knots * KNOT_TO_MPS
    re = v * length_m / nu_water
    c_t = resistance_n / (0.5 * rho_water * v * v * s_m2)
    c_f = compute_ittc1957_cf(re)
    form_factor = c_t / c_f
    return LadderPoint(speed_knots, resistance_n, v, re, c_t, c_f, form_factor)


def build_ladder(
    rho_water: float = RHO_WATER_DEFAULT,
    nu_water: float = NU_WATER_DEFAULT,
    length_m: float = MODEL_LENGTH_M,
    samples: int = 200_001,
) -> list[LadderPoint]:
    """Build the C_T(Re) / form-factor ladder for the bare-hull Table 14 points."""
    s_m2 = analytic_wetted_area_m2(length_m, samples)
    points: list[LadderPoint] = []
    for p in SUBOFF_TOW_TANK_RESISTANCE_TABLE14:
        if p.hull_type != "bare_hull":
            continue
        points.append(
            _point_ladder(p.speed_knots, p.resistance_n, rho_water, nu_water, length_m, s_m2)
        )
    points.sort(key=lambda q: q.speed_knots)
    return points


def form_factor_stats(points: Sequence[LadderPoint]) -> dict[str, float]:
    """Median / spread / per-point deviation of the form factor (1+k)."""
    if not points:
        raise ValueError("no ladder points")
    ffs = [p.form_factor for p in points]
    med = statistics.median(ffs)
    return {
        "n_points": float(len(ffs)),
        "median": med,
        "mean": statistics.fmean(ffs),
        "min": min(ffs),
        "max": max(ffs),
        "spread_max_minus_min": max(ffs) - min(ffs),
        "max_abs_dev_from_median_pct": max(abs(f - med) for f in ffs) / med * 100.0,
        "std": statistics.pstdev(ffs),
    }


def main_anchor_check(
    points: Sequence[LadderPoint],
    ct_ref: float = PRIMARY_ANCHOR_CT_REF,
    speed_knots: float = PRIMARY_ANCHOR_SPEED_KNOTS,
) -> dict[str, float]:
    """Compare the computed primary-anchor C_T against the frozen reference."""
    anchor = min(points, key=lambda p: abs(p.speed_knots - speed_knots))
    if abs(anchor.speed_knots - speed_knots) > 0.02:
        raise ValueError("no Table 14 point at the primary anchor speed")
    rel_err_pct = (anchor.c_t - ct_ref) / ct_ref * 100.0
    return {
        "speed_knots": anchor.speed_knots,
        "c_t_computed": anchor.c_t,
        "c_t_ref": ct_ref,
        "rel_err_pct": rel_err_pct,
        "re_computed": anchor.re,
        "re_ref": PRIMARY_ANCHOR_RE_REF,
        "within_5pct": abs(rel_err_pct) <= 5.0,
    }


def form_factor_sensitivity(
    points: Sequence[LadderPoint],
    rho_water: float = RHO_WATER_DEFAULT,
    nu_water: float = NU_WATER_DEFAULT,
    length_m: float = MODEL_LENGTH_M,
    samples: int = 200_001,
    force_pct: float = 1.0,
    speed_pct: float = 1.0,
) -> list[dict[str, float]]:
    """Parametric sensitivity of (1+k) to +/-force_pct % force and speed.

    The transcribed Table 14 points carry no experimental uncertainty, so this
    is a *parametric* (not statistical) propagation: each point's form factor is
    re-evaluated with F and V perturbed by +/- the given percentages and the
    resulting (1+k) range is reported.  It quantifies how much measurement
    noise at the stated level would move the form factor.
    """
    s_m2 = analytic_wetted_area_m2(length_m, samples)
    out: list[dict[str, float]] = []
    for p in points:
        base = p.form_factor
        ffs: list[float] = [base]
        for f_sign in (-1.0, +1.0):
            for v_sign in (-1.0, +1.0):
                f_pert = p.resistance_n * (1.0 + f_sign * force_pct / 100.0)
                v_pert = p.speed_mps * (1.0 + v_sign * speed_pct / 100.0)
                re_pert = v_pert * length_m / nu_water
                c_t_pert = f_pert / (0.5 * rho_water * v_pert * v_pert * s_m2)
                c_f_pert = compute_ittc1957_cf(re_pert)
                ffs.append(c_t_pert / c_f_pert)
        out.append(
            {
                "speed_knots": p.speed_knots,
                "form_factor_base": base,
                "form_factor_min": min(ffs),
                "form_factor_max": max(ffs),
                "form_factor_range_pct": (max(ffs) - min(ffs)) / base * 100.0,
            }
        )
    return out


def build_report(
    rho_water: float = RHO_WATER_DEFAULT,
    nu_water: float = NU_WATER_DEFAULT,
    length_m: float = MODEL_LENGTH_M,
    samples: int = 200_001,
    force_pct: float = 1.0,
    speed_pct: float = 1.0,
) -> dict[str, object]:
    points = build_ladder(rho_water, nu_water, length_m, samples)
    stats = form_factor_stats(points)
    anchor = main_anchor_check(points)
    sens = form_factor_sensitivity(
        points, rho_water, nu_water, length_m, samples, force_pct, speed_pct
    )
    return {
        "schema": "x104-ct-re-ladder/v1",
        "lane": "X104",
        "task_key": "theme-suboff-1229-2149-39",
        "inputs": {
            "rho_water_kg_m3": rho_water,
            "nu_water_m2_s": nu_water,
            "length_m": length_m,
            "wetted_area_m2": analytic_wetted_area_m2(length_m, samples),
            "n_bare_hull_points": len(points),
            "source": "tensorlbm.suboff_reference_data.SUBOFF_TOW_TANK_RESISTANCE_TABLE14",
            "cf_source": "tensorlbm.suboff_reference_data.compute_ittc1957_cf",
            "area_source": "tensorlbm.suboff_cad.suboff_analytic_wetted_area",
        },
        "points": [p.to_dict() for p in points],
        "form_factor_stats": stats,
        "main_anchor": anchor,
        "form_factor_sensitivity": sens,
        "form_factor_ref": FORM_FACTOR_REF,
        "notes": [
            "Diagnostic only (case.json alternative A3); not a substitute for the primary anchor.",
            "Frozen primary anchor Re=1.1647e7 implies nu~1.139e-6 m2/s; per-point Re is reported so the viscosity convention is auditable.",
            "Form-factor consistency (spread) is robust to a uniform viscosity choice.",
        ],
    }


def _check(report: dict[str, object]) -> int:
    """Return 0 if the ladder is internally consistent, else 1."""
    points = report["points"]
    if len(points) != 6:
        print(f"FAIL: expected 6 bare-hull points, got {len(points)}")
        return 1
    for p in points:
        for key in ("re", "c_t", "c_f", "form_factor"):
            if not math.isfinite(p[key]) or p[key] <= 0.0:
                print(f"FAIL: non-finite/non-positive {key} at {p['speed_knots']} kn")
                return 1
    anchor = report["main_anchor"]
    if not anchor["within_5pct"]:
        print(
            f"FAIL: primary-anchor C_T rel err {anchor['rel_err_pct']:.3f}% "
            f"exceeds 5% gate"
        )
        return 1
    stats = report["form_factor_stats"]
    if not math.isfinite(stats["median"]) or stats["median"] <= 0.0:
        print("FAIL: non-finite form-factor median")
        return 1
    print(
        "PASS: 6 points finite; primary-anchor C_T rel err "
        f"{anchor['rel_err_pct']:.3f}% (<=5%); form-factor median "
        f"{stats['median']:.4f}, spread {stats['spread_max_minus_min']:.4f}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", type=Path, default=None, help="write report JSON here")
    ap.add_argument("--check", action="store_true", help="run consistency checks")
    ap.add_argument("--rho-water", type=float, default=RHO_WATER_DEFAULT)
    ap.add_argument("--nu-water", type=float, default=NU_WATER_DEFAULT)
    ap.add_argument("--force-pct", type=float, default=1.0)
    ap.add_argument("--speed-pct", type=float, default=1.0)
    args = ap.parse_args(argv)

    report = build_report(
        rho_water=args.rho_water,
        nu_water=args.nu_water,
        force_pct=args.force_pct,
        speed_pct=args.speed_pct,
    )
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(f"wrote {args.json}")
    if args.check:
        return _check(report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
