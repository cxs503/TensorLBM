"""One-click reproducible runner for benchmark LBM-MCMP-POISEUILLE-COARSE.

MCMP (Shan-Chen two-component) stratified Poiseuille, coarse channel H=16,
symmetric interface f=0.5, viscosity ratio M=3, driven by a uniform body
force, compared against the closed-form two-layer analytic solution.

Reuses the verified TensorLBM harness
``benchmarks/verified/mcmp_stratified_poiseuille/`` -- ``run_sweep.run_case``
for the driven arm (collide_sc_two_component + stream + post-streaming
bounce-back + Guo/shift force) and ``analytic.py`` for the closed form.  This
benchmark re-implements no solver code; it pins the case parameters and the
reference comparison.

Geometry / conventions (declared, matching the case spec):
  * half-way wall convention: no-slip planes half a cell outside the wall
    rows, H = ny - 2 = 16, row j sits at wall coordinate y = j - 0.5.
  * float tanh centre: half = f*H + 0.5 = 8.5 (row coordinates), i.e. the
    interface sits at wall coordinate y = 8.0 = f*H exactly mid-channel.
  * per-component viscosity rule: nu_lower = cs^2 (tau_lower - 1/2) = 1/6,
    nu_upper = M * nu_lower = 1/2  =>  tau_upper = M*(tau_lower-1/2)+1/2 = 2.

Reference quantities (verified against the repo closed form, see case.json):
  1. interface_position = 0.5 (fraction of H): the closed form has u_y == 0,
     so the interface stays at its initial fraction f of H.
  2. flow_rate (interface drift) = 0: no interface advection in steady
     stratified Poiseuille.  ref = 0 => absolute predeclared band
     |drift_fraction| <= 0.05 (ledger criterion |dy_int| < 5%).
  3. spurious_current S/u_max,mix < 0.005: one-sided upper bound (the ref
     value IS the threshold; spec doc sec.4/6 criterion 3).

Scored model = Shan-Chen MCMP (``--model mcmp``, default; pinned by case.json).
The free-energy binary model (``--model free_energy``) is a non-scored
model-swap diagnostic (see ``diagnostics.py::d4_free_energy``).

Usage (scored arm)::

    PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-COARSE/run.py \
        --model mcmp --M 3 --H 16 --f 0.5 --steps 5000 \
        --out runs/mcmp_poiseuille_coarse.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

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
from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import (  # noqa: E402
    _interface_crossing,
    _profile,
    run_case,
)

torch.set_grad_enabled(False)

# ---- default case parameters (case.json / mission spec) -------------------
H = 16.0  # effective channel height, half-way convention H = ny-2
NX = 4
F = 0.5  # interface fraction
M = 3.0  # viscosity ratio nu_upper / nu_lower
G_X = 5e-5
G_12 = -2.5
RHO_HEAVY = 0.7
RHO_LIGHT = 0.3
TAU_LOWER = 1.0
INTERFACE_WIDTH = 3.0
WALL_MODE = "mirror"  # neutral-wetting wall (no artificial SC wall force)
U_EQ = "self"
FORCE_SCHEME = "shift"
SC_FORM = "standard"

REL_TOL = 0.05  # interface_position relative tolerance
DRIFT_BAND = 0.05  # |drift_fraction| <= 5% of H (ref = 0)
SPURIOUS_BOUND = 0.005  # S / u_max,mix upper bound

MISSION_ID = 33658
ROUND = 2


def initial_interface_crossing(ny: int, nx: int, half: float, width: float) -> float:
    """alpha=0.5 crossing of the *initial* profile, same discretisation as
    ``run_sweep._init_fields`` and the same interpolation as the final
    measurement -- the drift is then a like-for-like difference."""
    ys = torch.arange(ny, dtype=torch.float32).view(ny, 1).expand(ny, nx)
    alpha = 0.5 * (1.0 - torch.tanh((ys - float(half)) / float(width)))
    return _interface_crossing(_profile(alpha, nx).clamp(0.0, 1.0))


def run_mcmp(
    steps: int = 5000,
    H: float = H,
    M: float = M,
    f: float = F,
    nx: int = NX,
    u_eq: str = U_EQ,
    force_scheme: str = FORCE_SCHEME,
    wall_mode: str = WALL_MODE,
) -> dict:
    """Run the scored Shan-Chen MCMP arm and evaluate the predeclared gates."""
    ny = int(H) + 2  # 18 rows for H=16
    half = f * H + 0.5  # 8.5, float tanh centre (rows)
    tau_lower = TAU_LOWER
    tau_upper = M * (tau_lower - 0.5) + 0.5  # 2.0 -> nu_upper = M*nu_lower

    nu_lower, nu_upper = layer_viscosities(tau_lower, tau_upper, RHO_HEAVY, RHO_LIGHT, "component")
    # half-way convention with the spec's float tanh centre: the interface
    # sits at wall coordinate h = half - 0.5 = f*H (NOT wall_conventions(ny),
    # which assumes the integer centre ny//2).
    conv = dict(H=H, h=half - 0.5, y_offset=0.5)
    ref = layered_reference(ny, conv, G_X, nu_lower, nu_upper)
    ref_profile = sample_profile(ref, conv["y_offset"], ny)
    ref_umax_mix = max(abs(v) for v in ref_profile)

    crossing0 = initial_interface_crossing(ny, nx, half, INTERFACE_WIDTH)

    rec = run_case(
        ny=ny,
        nx=nx,
        half=half,
        tau_lower=tau_lower,
        tau_upper=tau_upper,
        G_x=G_X,
        steps=steps,
        G_12=G_12,
        u_eq=u_eq,
        force_scheme=force_scheme,
        rho_heavy=RHO_HEAVY,
        rho_light=RHO_LIGHT,
        interface_width=INTERFACE_WIDTH,
        mode="two_phase",
        wall_mode=wall_mode,
        sc_form=SC_FORM,
    )

    crossing_f = float(rec["interface_crossing"])
    frac_final = (crossing_f - 0.5) / H
    drift_rows = crossing_f - crossing0
    drift_frac = drift_rows / H
    drift_rate = drift_rows / steps
    s_ratio = (
        float(rec["spurious_mix"]) / float(rec["u_max_mix"])
        if float(rec["u_max_mix"]) > 0
        else float("inf")
    )

    # ---- predeclared gates (case.json tolerance.predeclared_gates) --------
    gates: dict = {}
    gates["validity"] = dict(
        finite=bool(rec["finite"]),
        stratified=bool(rec.get("stratified", False)),
        steady=bool(rec["steady"]),
        phi_contrast=rec.get("phi_contrast"),
        pass_=bool(rec["finite"]) and bool(rec.get("stratified", False)) and bool(rec["steady"]),
    )
    err_ifc = abs(frac_final - f) / f
    gates["interface_position"] = dict(
        got_fraction=frac_final,
        ref=f,
        rel_error=err_ifc,
        tol=REL_TOL,
        pass_=err_ifc <= REL_TOL,
    )
    gates["flow_rate_drift"] = dict(
        got_fraction=drift_frac,
        got_rows=drift_rows,
        got_rate_per_step=drift_rate,
        ref=0.0,
        abs_band=DRIFT_BAND,
        pass_=abs(drift_frac) <= DRIFT_BAND,
        note="ref=0 so a relative error is undefined; predeclared absolute band = ledger criterion |dy_int| < 5% of H",
    )
    gates["spurious_current"] = dict(
        got=s_ratio,
        S=rec["spurious_mix"],
        u_max_mix=rec["u_max_mix"],
        ref_bound=SPURIOUS_BOUND,
        pass_=s_ratio <= SPURIOUS_BOUND,
        note="one-sided upper bound: the ref value IS the threshold",
    )

    verdict = "PASS" if all(g["pass_"] for g in gates.values()) else "FAIL"

    return dict(
        mission_id=MISSION_ID,
        round=ROUND,
        benchmark="LBM-MCMP-POISEUILLE-COARSE",
        model="sc-mcmp",
        verdict=verdict,
        params=dict(
            ny=ny,
            nx=nx,
            H=H,
            half=half,
            f=f,
            M=M,
            tau_lower=tau_lower,
            tau_upper=tau_upper,
            nu_lower=nu_lower,
            nu_upper=nu_upper,
            G_x=G_X,
            G_12=G_12,
            steps=steps,
            rho_heavy=RHO_HEAVY,
            rho_light=RHO_LIGHT,
            interface_width=INTERFACE_WIDTH,
            wall_mode=wall_mode,
            u_eq=u_eq,
            force_scheme=force_scheme,
            sc_form=SC_FORM,
            lattice="D2Q9",
            collision="BGK",
            dtype="float32",
            device="cpu",
        ),
        wall_convention=dict(kind="halfway", H=H, h=conv["h"], y_offset=0.5),
        ref=dict(
            interface_position_fraction=f,
            flow_rate_drift=0.0,
            spurious_current_bound=SPURIOUS_BOUND,
            Q_total=ref["Q_total"],
            Q_lower=ref["Q_lower"],
            Q_upper=ref["Q_upper"],
            u_max_mix=ref_umax_mix,
            profile=ref_profile,
            source="closed-form two-layer Poiseuille (analytic.py layered_reference), halfway convention h=8.0, H=16",
        ),
        got=dict(
            interface_crossing_rows=crossing_f,
            interface_crossing_initial_rows=crossing0,
            interface_position_fraction=frac_final,
            drift_rows=drift_rows,
            drift_fraction=drift_frac,
            drift_rate_per_step=drift_rate,
            S=rec["spurious_mix"],
            u_max_mix=rec["u_max_mix"],
            S_over_umax_mix=s_ratio,
            Q_mix=rec["Q_mix"],
            Q_mix_rel_error=(rec["Q_mix"] - ref["Q_total"]) / ref["Q_total"],
            u_profile_mix=rec["u_profile_mix"],
            alpha_profile=rec["alpha_profile"],
            finite=bool(rec["finite"]),
            stratified=rec.get("stratified"),
            phi_contrast=rec.get("phi_contrast"),
            steady=bool(rec["steady"]),
            steps_total=rec["steps_total"],
            runtime=rec["runtime"],
        ),
        gates=gates,
        history=rec["history"],
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="LBM-MCMP-POISEUILLE-COARSE runner")
    ap.add_argument(
        "--model",
        default="mcmp",
        choices=["mcmp", "free_energy"],
        help="mcmp = scored Shan-Chen arm; free_energy = non-scored model-swap diagnostic",
    )
    ap.add_argument("--M", type=float, default=M)
    ap.add_argument("--H", type=float, default=H)
    ap.add_argument("--f", type=float, default=F)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--u-eq", default=U_EQ)
    ap.add_argument("--force-scheme", default=FORCE_SCHEME)
    ap.add_argument("--wall-mode", default=WALL_MODE)
    ap.add_argument("--out", default="runs/mcmp_poiseuille_coarse.json")
    args = ap.parse_args(argv)

    if args.model == "mcmp":
        out = run_mcmp(
            steps=args.steps,
            H=args.H,
            M=args.M,
            f=args.f,
            u_eq=args.u_eq,
            force_scheme=args.force_scheme,
            wall_mode=args.wall_mode,
        )
        verdict = out["verdict"]
        summary = {k: g["pass_"] for k, g in out["gates"].items()}
    else:
        # non-scored model-swap diagnostic (free-energy binary model); it does
        # not produce a scored PASS/FAIL for this case.
        if _HERE not in sys.path:
            sys.path.insert(0, _HERE)
        from diagnostics import d4_free_energy

        out = d4_free_energy(H=args.H, steps=args.steps)
        out["mission_id"] = MISSION_ID
        out["round"] = ROUND
        out["benchmark"] = "LBM-MCMP-POISEUILLE-COARSE"
        out["scored"] = False
        verdict = "DIAGNOSTIC"
        summary = {}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"verdict={verdict} -> {args.out}")
    for name, g in out.get("gates", {}).items():
        print(f"  gate {name}: {'PASS' if g['pass_'] else 'FAIL'} {g}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
