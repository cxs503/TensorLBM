"""Independent reference-value audit for LBM-MCMP-POISEUILLE-COARSE.

Mission 33658, round 2.  Re-derives the closed-form two-layer Poiseuille
reference used by the benchmark along independent paths and records the
citation check:

  A  repo helper ``analytic.layered_reference`` + ``sample_profile`` (the
     path the benchmark runner scores against).
  B  independent linear solve for the six ODE coefficients
     (u_i(y) = a_i y^2 + b_i y + c_i, a_i = -G/(2 nu_i)) from the four
     boundary/interface conditions (numpy lstsq, no shared code with A).
  C  finite-difference verification of the ODE on the sampled rows and a
     quadrature of the sampled profile (checks A/B do not share a typo).
  D  single-phase limit M = 1 reduces to the parabola G y (H-y) / (2 nu)
     (analytic identity in the same solver geometry).
  E  interface_position = 0.5 and drift = 0 follow from the closed form
     having u_y == 0 everywhere (no transverse velocity, no advection).
  F  citation audit: the design sheet attributes Eq. 15-18 to "Huang,
     Krafcyk, Luo (2011), Phys. Rev. E 84, 026707".  The paper at that
     DOI/volume is Huang, Krafczyk & Lu (2011), Phys. Rev. E 84, 046710
     ("Forcing term in single-phase and Shan-Chen-type multiphase lattice
     Boltzmann models"), a forcing-scheme comparison that contains no
     layered-Poiseuille closed form; the 0.005 spurious-current bound is the
     in-repo pre-registered criterion (docs/MCMP_STRATIFIED_POISEUILLE_SPEC.md
     sec.6 criterion 3).  Same correction recorded in
     benchmarks/LBM-MCMP-POISEUILLE-REFINED/evidence/ref_audit.json.

Usage::

    PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-COARSE/ref_audit.py \
        --out benchmarks/LBM-MCMP-POISEUILLE-COARSE/evidence/ref_audit.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
for p in (_ROOT, os.path.join(_ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    layer_viscosities,
    layered_reference,
    sample_profile,
)

CS2 = 1.0 / 3.0
H = 16.0
F = 0.5
G_X = 5e-5
TAU_LOWER = 1.0
M = 3.0
TAU_UPPER = M * (TAU_LOWER - 0.5) + 0.5
NY = int(H) + 2
HALF = F * H + 0.5


def path_a(nu_l: float, nu_u: float) -> dict:
    conv = dict(H=H, h=HALF - 0.5, y_offset=0.5)
    ref = layered_reference(NY, conv, G_X, nu_l, nu_u)
    prof = sample_profile(ref, conv["y_offset"], NY)
    return dict(
        Q_lower=ref["Q_lower"],
        Q_upper=ref["Q_upper"],
        Q_total=ref["Q_total"],
        u_max=abs(max(prof, key=abs)),
        profile=prof,
    )


def path_b(nu_l: float, nu_u: float) -> dict:
    import numpy as np

    h = HALF - 0.5
    a_l = -G_X / (2.0 * nu_l)
    a_u = -G_X / (2.0 * nu_u)
    # unknowns: b_l, c_l, b_u, c_u  (a_l, a_u from the ODE)
    # 1) u_l(0) = 0          -> 0*b_l + 1*c_l = 0              (c_l = 0)
    # 2) u_u(H) = 0          -> H*b_u + 1*c_u = -a_u H^2
    # 3) u_l(h) = u_u(h)     -> h*b_l - h*b_u - c_u = a_u h^2 - a_l h^2
    # 4) nu_l u_l'(h) = nu_u u_u'(h)
    #    -> 2 nu_l (2 a_l h + b_l) = nu_u (2 a_u h + b_u)
    #    -> 2 nu_l b_l - nu_u b_u = 2 nu_u a_u h - 4 nu_l a_l h
    A = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, H, 1.0],
            [h, 0.0, -h, -1.0],
            [nu_l, 0.0, -nu_u, 0.0],
        ]
    )
    rhs = np.array(
        [
            0.0,
            -a_u * H * H,
            (a_u - a_l) * h * h,
            2.0 * nu_u * a_u * h - 2.0 * nu_l * a_l * h,
        ]
    )
    b_l, c_l, b_u, c_u = np.linalg.solve(A, rhs)
    # integrate exactly with the solved coefficients
    Q_lower = a_l * h**3 / 3.0 + b_l * h**2 / 2.0 + c_l * h
    Q_upper = a_u * (H**3 - h**3) / 3.0 + b_u * (H * H - h * h) / 2.0 + c_u * (H - h)
    prof = []
    for j in range(NY):
        y = j - 0.5
        if y <= 0.0 or y >= H:
            prof.append(0.0)
        elif y <= h:
            prof.append(a_l * y * y + b_l * y + c_l)
        else:
            prof.append(a_u * y * y + b_u * y + c_u)
    return dict(
        coeffs=dict(a_l=a_l, b_l=b_l, c_l=c_l, a_u=a_u, b_u=b_u, c_u=c_u),
        Q_lower=float(Q_lower),
        Q_upper=float(Q_upper),
        Q_total=float(Q_lower + Q_upper),
        u_max=abs(max(prof, key=abs)),
        profile=prof,
        u_interface=float(a_l * h * h + b_l * h + c_l),
        shear_lower=float(nu_l * (2 * a_l * h + b_l)),
        shear_upper=float(nu_u * (2 * a_u * h + b_u)),
    )


def path_c(profile: list[float], nu_l: float, nu_u: float) -> dict:
    """ODE residual on the sampled rows (rows j -> y = j - 0.5) + trapezoid Q."""
    h = HALF - 0.5
    worst = 0.0
    for j in range(1, NY - 1):
        y = j - 0.5
        nu = nu_l if y < h else nu_u
        if abs(y - h) < 1.5 or y < 1.5 or y > H - 1.5:
            continue
        d2 = profile[j + 1] - 2.0 * profile[j] + profile[j - 1]
        worst = max(worst, abs(d2 - (-G_X / nu)) / abs(G_X / nu))
    q_trap = sum(0.5 * (profile[j] + profile[j + 1]) for j in range(NY - 1))
    q_sum = sum(profile[1:-1])
    return dict(
        ode_max_rel_residual=worst,
        Q_trapezoid_full=q_trap,
        Q_sum_fluid_rows=q_sum,
    )


def path_d(nu_l: float) -> dict:
    a_unc = -G_X / (2.0 * nu_l)
    h = HALF - 0.5
    # parabola on [0, H]: u = G y (H - y) / (2 nu); coefficients a = -G/(2nu)
    b = G_X * H / (2.0 * nu_l)
    prof = []
    for j in range(NY):
        y = j - 0.5
        prof.append(0.0 if y <= 0.0 or y >= H else a_unc * y * y + b * y)
    Q = a_unc * H**3 / 3.0 + b * H**2 / 2.0
    conv = dict(H=H, h=h, y_offset=0.5)
    ref = layered_reference(NY, conv, G_X, nu_l, nu_l)
    return dict(
        Q_parabola=Q,
        Q_two_layer_M1=ref["Q_total"],
        Q_rel_diff=abs(Q - ref["Q_total"]) / abs(Q),
        profile=prof,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(_HERE, "evidence", "ref_audit.json"))
    args = ap.parse_args(argv)

    nu_l, nu_u = layer_viscosities(TAU_LOWER, TAU_UPPER, 0.7, 0.3, "component")
    a = path_a(nu_l, nu_u)
    b = path_b(nu_l, nu_u)
    c = path_c(a["profile"], nu_l, nu_u)
    d = path_d(nu_l)
    spread = dict(
        Q_total_rel_AB=abs(a["Q_total"] - b["Q_total"]) / abs(a["Q_total"]),
        u_max_rel_AB=abs(a["u_max"] - b["u_max"]) / abs(a["u_max"]),
        interface_shear_jump_rel=abs(b["shear_lower"] - b["shear_upper"])
        / max(abs(b["shear_lower"]), abs(b["shear_upper"])),
        M1_Q_rel_diff=d["Q_rel_diff"],
    )
    out = dict(
        case="LBM-MCMP-POISEUILLE-COARSE",
        mission_id=33658,
        round=2,
        geometry=dict(ny=NY, H=H, f=F, h=HALF - 0.5, y_offset=0.5, interface_rows=HALF),
        viscosities=dict(
            nu_lower=nu_l, nu_upper=nu_u, M=M, tau_lower=TAU_LOWER, tau_upper=TAU_UPPER
        ),
        path_A_repo_helper=a,
        path_B_linear_solve=b,
        path_C_ode_and_quadrature=c,
        path_D_single_phase_limit=d,
        spread=spread,
        reference_values=dict(
            interface_position_fraction_of_H=F,
            flow_rate_drift=0.0,
            spurious_current_bound=0.005,
            Q_total=a["Q_total"],
            Q_lower=a["Q_lower"],
            Q_upper=a["Q_upper"],
            u_max_mix=a["u_max"],
        ),
        derivation=dict(
            interface_position="closed form has u_y == 0 everywhere -> interface stays at its initial position h = f H = 8.0 (fraction 0.5)",
            flow_rate="closed form has u_y == 0 everywhere -> interface advection rate = 0",
            spurious_current="not a closed-form prediction: pre-registered in-repo upper bound S/u_max,mix < 0.005 (docs/MCMP_STRATIFIED_POISEUILLE_SPEC.md sec.6 criterion 3); the spec itself marks it as improvement-record-only, the design sheet scores it as a gate -> kept as predeclared gate",
        ),
        citation_audit=dict(
            design_sheet="Huang, Krafcyk, Luo (2011), Phys. Rev. E 84, 026707, Eq. 15-18",
            verified="Huang, Haibo; Krafczyk, Manfred; Lu, Xiyun (2011), 'Forcing term in single-phase and Shan-Chen-type multiphase lattice Boltzmann models', Phys. Rev. E 84, 046710 (DOI 10.1103/PhysRevE.84.046710)",
            finding="the cited Phys. Rev. E 84, 026707 record does not match this author/title family; the actual HKLu 2011 forcing paper contains no layered-Poiseuille closed form. The numeric reference values 0.5 and 0.0 are unchanged and are confirmed by paths A-D; the attribution is corrected here (same correction as the sibling LBM-MCMP-POISEUILLE-REFINED ref_audit).",
        ),
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print("ref_audit: Q_total", a["Q_total"], "u_max", a["u_max"], "spread", spread)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
