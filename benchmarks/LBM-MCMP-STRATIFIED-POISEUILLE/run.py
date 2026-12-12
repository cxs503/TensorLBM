"""One-click reproducible runner for benchmark LBM-MCMP-STRATIFIED-POISEUILLE.

Reuses the existing TensorLBM verified harness
``benchmarks/verified/mcmp_stratified_poiseuille/`` (``run_sweep.run_case``
for the driven arm, ``spurious_diagnostic.run`` for the static-control arm) --
same collision / streaming / bounce-back / Guo-force path.  This benchmark
does not re-implement the solver; it only pins the case parameters and the
reference comparison.

Reference verification (step 0 of the benchmark protocol):
  * The design references (u_interface=0.1152, u_max=0.12, Q_total=3.8016)
    are the closed-form two-layer Poiseuille solution under the *cell-centre*
    wall convention (H = ny-1 = 48, h = 24.0), reproduced here by
    ``benchmarks/verified/mcmp_stratified_poiseuille/analytic.py``
    (``layered_poiseuille(ny=49, half=24, G_x=5e-5, nu_lower=1/6,
    nu_upper=1/12, H=48)``).
  * The repo's own wall-calibration control experiment
    (``run_sweep.py --mode walls``; REPORT.md sec.2,
    docs/MCMP_STRATIFIED_POISEUILLE_SPEC.md sec.13 C1) measured that the
    post-streaming bounce-back path places the no-slip planes at the
    *half-way* position (H = ny-2 = 47): single-phase Poiseuille Q error is
    -6.18% under H=ny-1 vs -0.06% under H=ny-2 at ny=49.  The cell-centre
    reference is therefore not the geometry the simulation realises; the
    verified reference used for the verdict is the half-way convention
    (H = 47, h = 23.5), reported against the per-component viscosity rule
    (the design rule: nu_lower = cs^2 (tau_lower-1/2) = 1/6,
    nu_upper = cs^2 (tau_upper-1/2) = 1/12).

Two arms:
  * driven   -- G_x = 5e-5, 20000 steps: measures Q_mix, u_max_mix,
                u_interface (u_profile_mix at the interface row) and the
                interface position (alpha=0.5 crossing).
  * static   -- G_x = 0, 20000 steps: measures the spurious current
                S_ifc = max|u_ymix| in the interface band |alpha-0.5|<0.25
                (criterion 3 of GAP-LBM-MCMP-POISEUILLE).

Usage::

    PYTHONPATH=src python3 benchmarks/LBM-MCMP-STRATIFIED-POISEUILLE/run.py \
        --ny 49 --tau-lower 1.0 --tau-upper 0.75 --Gx 5e-5 --steps 20000 \
        --static-control --out runs/mcmp_stratified_poiseuille
"""

from __future__ import annotations

import argparse
import json
import math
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
    wall_conventions,
)
from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case  # noqa: E402
from benchmarks.verified.mcmp_stratified_poiseuille.spurious_diagnostic import (  # noqa: E402
    run as run_static,
)
from tensorlbm.phasefield.free_energy_closed_channel import (  # noqa: E402
    ClosedChannelConfig,
    FreeEnergyClosedChannel,
)

torch.set_grad_enabled(False)

# Fixed case parameters (same as the verified 2LAYER / POISEUILLE benchmarks)
G_12 = -2.5
U_EQ = "viscous"
FORCE_SCHEME = "guo"
RHO_HEAVY = 0.7
RHO_LIGHT = 0.3
INTERFACE_WIDTH = 3.0
NX = 4
WALL_MODE = "mirror"  # neutral-wetting wall (no artificial SC wall force)
SC_FORM = "standard"


def reference_matrix(
    ny: int,
    half: float,
    G_x: float,
    tau_lower: float,
    tau_upper: float,
) -> dict:
    """All (wall convention x viscosity rule) closed-form references.

    Each convention carries its own interface position ``h`` (the half-way
    convention sits at ``h = half - 0.5``, the cell-centre at ``h = half``);
    the interface position is *not* a free parameter of the comparison.

    ``u_interface`` is the reference velocity at the *interface row*
    (``y_abs = half``), i.e. ``sample_profile(...)[int(half)]`` -- the row the
    simulation's ``u_profile_mix`` is sampled at.  (``layered_poiseuille``'s
    ``u_interface`` is ``profile[int(floor(h))]``, which is one row off for the
    half-way convention's non-integer ``h``.)
    """
    out = {}
    for wall_tag, conv in wall_conventions(ny).items():
        for rule in ("component", "mixture"):
            nu_lo, nu_up = layer_viscosities(tau_lower, tau_upper, RHO_HEAVY, RHO_LIGHT, rule)
            ref = layered_reference(ny, conv, G_x, nu_lo, nu_up)
            prof = sample_profile(ref, conv["y_offset"], ny)
            out[f"{wall_tag}/{rule}"] = dict(
                H=conv["H"],
                h=conv["h"],
                y_offset=conv["y_offset"],
                nu_lower=nu_lo,
                nu_upper=nu_up,
                Q_total=ref["Q_total"],
                Q_lower=ref["Q_lower"],
                Q_upper=ref["Q_upper"],
                u_interface=prof[int(half)],
                u_max=max(prof),
                profile=prof,
            )
    return out


def run_free_energy(
    ny,
    nx,
    half,
    G_x,
    steps,
    tau_f,
    A=0.1,
    kappa=0.223456,
    Gamma=0.05,
    tau_phi=2.0,
    sample_every=1000,
):
    """Run the free-energy closed channel (driven or static) and return a record.

    This is the migration target (R4 sec.6 / R5): the free-energy binary model with a
    consistent pressure tensor holds the flat interface at mechanical equilibrium, so the
    spurious current decays (unlike the Shan-Chen plateau).
    """
    import math

    tanh_10_90 = 2.0 * math.atanh(0.8)
    xi_target = 4.645 / tanh_10_90
    kappa = 0.5 * A * xi_target**2
    cfg = ClosedChannelConfig(
        ny=ny,
        nx=nx,
        A=A,
        kappa=kappa,
        Gamma=Gamma,
        tau_f=tau_f,
        tau_phi=tau_phi,
        G_x=G_x,
        dtype=torch.float64,
    )
    ch = FreeEnergyClosedChannel(cfg)
    ch.init_stratified(y0=float(half))
    series = []
    for step in range(1, steps + 1):
        ch.step()
        if step % sample_every and step != steps:
            continue
        rho, ux, uy, phi = ch.macroscopic()
        finite = bool(torch.isfinite(ch.f).all() and torch.isfinite(ch.g).all())
        a = 0.5 * (phi + 1.0)
        a_row = a.mean(dim=1)
        in_band = (a - 0.5).abs() < 0.25
        uy_band = uy[in_band]
        S_ifc = float(uy_band.abs().max()) if uy_band.numel() else 0.0
        av = a_row.tolist()
        best_j, best_g = None, -1.0
        for j in range(1, len(av) - 2):
            if (av[j] - 0.5) * (av[j + 1] - 0.5) <= 0 and av[j] != av[j + 1]:
                g = abs(av[j + 1] - av[j])
                if g > best_g:
                    best_g, best_j = g, j
        y_int = (
            (best_j + (0.5 - av[best_j]) / (av[best_j + 1] - av[best_j]))
            if best_j is not None
            else float("nan")
        )
        Q = float(ux.mean(dim=1)[1:-1].sum())
        u_max = float(ux[1:-1].abs().max())
        u_ifc = float(ux.mean(dim=1)[int(half)])
        series.append(
            dict(step=step, Q=Q, u_max=u_max, u_ifc=u_ifc, S_ifc=S_ifc, y_int=y_int, finite=finite)
        )
        if not finite:
            break
    last = series[-1] if series else {}
    return dict(
        Q_mix=last.get("Q"),
        u_max_mix=last.get("u_max"),
        u_ifc=last.get("u_ifc"),
        S_ifc=last.get("S_ifc"),
        y_int=last.get("y_int"),
        finite=last.get("finite"),
        steps_total=last.get("step", 0),
        series=series,
    )


def run_free_energy_case(args) -> int:
    """Run the separately reported m31256 free-energy configuration."""
    half = float(args.ny // 2)
    driven = run_free_energy(args.ny, args.nx, half, args.Gx, args.steps, args.tau_f)
    static = (
        run_free_energy(args.ny, args.nx, half, 0.0, args.steps, args.tau_f)
        if args.static_control
        else None
    )
    ref = reference_matrix(args.ny, half, args.Gx, args.tau_lower, args.tau_upper)[
        "halfway/component"
    ]
    gates = {}
    for name, observed, expected, tolerance in (
        ("interface_position", driven["y_int"], half, 0.05),
        ("u_interface", driven["u_ifc"], ref["u_interface"], 0.10),
        ("u_max", driven["u_max_mix"], ref["u_max"], 0.10),
        ("Q_total", driven["Q_mix"], ref["Q_total"], 0.10),
    ):
        error = (
            abs((observed - expected) / expected)
            if observed is not None and math.isfinite(observed) and expected
            else None
        )
        gates[name] = dict(
            got=observed,
            ref=expected,
            rel_error=error,
            tol=tolerance,
            pass_=error is not None and error <= tolerance,
        )
    current = static["S_ifc"] if static else None
    threshold = 0.005 * driven["u_max_mix"]
    gates["spurious_current_S_ifc"] = dict(
        got=current,
        ref=0.0,
        threshold=threshold,
        pass_=current is not None and math.isfinite(current) and current < threshold,
    )
    arms = (driven, static) if static is not None else (driven,)
    if args.steps < 20000 or static is None:
        verdict = "INCOMPLETE"
    elif not all(arm["finite"] and arm["steps_total"] == args.steps for arm in arms) or not all(
        gate["pass_"] for gate in gates.values()
    ):
        verdict = "FAIL"
    else:
        verdict = "PASS"

    record = dict(
        benchmark="LBM-MCMP-STRATIFIED-POISEUILLE",
        model="free_energy",
        case=vars(args),
        driven=driven,
        static_control=static,
        reference=ref,
        gates=gates,
        verdict=verdict,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as output:
        json.dump(record, output, indent=2)
        output.write("\n")
    print(f"VERDICT: {verdict} ({args.out})")
    return 0 if verdict == "PASS" else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ny", type=int, default=49)
    ap.add_argument("--nx", type=int, default=NX)
    ap.add_argument("--tau-lower", type=float, default=1.0)
    ap.add_argument("--tau-upper", type=float, default=0.75)
    ap.add_argument("--tau-f", type=float, help="run the free-energy arm at this relaxation time")
    ap.add_argument("--Gx", type=float, default=5e-5)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument(
        "--static-control",
        action="store_true",
        help="also run the G_x=0 static-control arm (spurious current)",
    )
    ap.add_argument("--out", default="runs/mcmp_stratified_poiseuille.json")
    args = ap.parse_args(argv)
    if args.tau_f is not None:
        if args.steps < 1 or not math.isfinite(args.tau_f) or args.tau_f <= 0.5:
            ap.error("the free-energy arm requires positive steps and finite --tau-f > 0.5")
        return run_free_energy_case(args)

    ny = args.ny
    half = float(ny // 2)  # interface seeded at mid-channel (y_abs = ny//2)
    G_x = args.Gx

    # --- Driven arm ---
    rec = run_case(
        ny=ny,
        nx=args.nx,
        half=half,
        tau_lower=args.tau_lower,
        tau_upper=args.tau_upper,
        G_x=G_x,
        steps=args.steps,
        G_12=G_12,
        u_eq=U_EQ,
        force_scheme=FORCE_SCHEME,
        rho_heavy=RHO_HEAVY,
        rho_light=RHO_LIGHT,
        interface_width=INTERFACE_WIDTH,
        mode="two_phase",
        wall_mode=WALL_MODE,
        sc_form=SC_FORM,
    )
    if rec.get("interrupted"):
        print(f"DRIVEN INTERRUPTED at step {rec['step']}")
        return 3

    # --- Static-control arm (spurious current) ---
    static = None
    if args.static_control:
        srec = run_static(
            ny=ny,
            nx=args.nx,
            half=int(half),
            tau_lower=args.tau_lower,
            tau_upper=args.tau_upper,
            gx=0.0,
            g12=G_12,
            steps=args.steps,
            u_eq=U_EQ,
            force_scheme=FORCE_SCHEME,
            wall_mode=WALL_MODE,
            sc_form=SC_FORM,
            rho_heavy=RHO_HEAVY,
            rho_light=RHO_LIGHT,
            width=INTERFACE_WIDTH,
            sample_every=500,
        )
        s = srec["series"]
        tail = s[-1] if s else {}
        static = dict(
            steps_total=tail.get("ststep", 0),
            S_ifc=tail.get("S_ifc"),
            S_all=tail.get("S_all"),
            S_bulk=tail.get("S_bulk"),
            u_max_mix=tail.get("u_max_mix"),
            y_int=tail.get("y_int"),
            phi_contrast=tail.get("phi_contrast"),
            finite=tail.get("finite"),
            wall_time_s=srec.get("wall_time_s"),
        )

    # --- References (both conventions) ---
    refs = reference_matrix(ny, half, G_x, args.tau_lower, args.tau_upper)

    # --- Simulation observables ---
    Q_mix = rec["Q_mix"]
    u_max_mix = rec["u_max_mix"]
    u_ifc_sim = rec["u_profile_mix"][int(half)]  # u at the interface row (y_abs = half)
    ifc_crossing = rec["interface_crossing"]

    # --- Comparison ---
    comp = {}
    for tag, ref in refs.items():
        y_off = ref["y_offset"]
        # interface position in the convention's own coordinates
        ifc_rel = ifc_crossing - y_off
        comp[tag] = dict(
            Q_total_ref=ref["Q_total"],
            u_interface_ref=ref["u_interface"],
            u_max_ref=ref["u_max"],
            h_ref=ref["h"],
            err_Q_mix=(Q_mix - ref["Q_total"]) / ref["Q_total"],
            err_u_interface=(u_ifc_sim - ref["u_interface"]) / ref["u_interface"],
            err_u_max=(u_max_mix - ref["u_max"]) / ref["u_max"],
            err_interval_rel=(ifc_rel - ref["h"]) / ref["h"],
        )

    # --- Verdict gates (against the verified half-way/component reference) ---
    vref = refs["halfway/component"]
    tol_ifc = 0.05
    tol_Q = 0.10
    tol_u = 0.10
    S_ifc = static["S_ifc"] if static else None
    spurious_threshold = 0.005 * u_max_mix if u_max_mix > 1e-30 else 0.0

    err_ifc = abs(comp["halfway/component"]["err_interval_rel"])
    err_Q = abs(comp["halfway/component"]["err_Q_mix"])
    err_u = abs(comp["halfway/component"]["err_u_max"])
    err_u_ifc = abs(comp["halfway/component"]["err_u_interface"])
    spurious_ok = (S_ifc is not None) and (S_ifc < spurious_threshold)

    gates = dict(
        interface_position=dict(
            got=ifc_crossing,
            ref=24.0,
            rel_error=err_ifc,
            tol=tol_ifc,
            pass_=err_ifc <= tol_ifc,
            note="interface alpha=0.5 crossing (steepest-bulk) vs the seeded position y=24",
        ),
        u_interface=dict(
            got=u_ifc_sim,
            ref=vref["u_interface"],
            rel_error=err_u_ifc,
            tol=tol_u,
            pass_=err_u_ifc <= tol_u,
            note="u_profile_mix at the interface row vs half-way/component reference",
        ),
        u_max=dict(
            got=u_max_mix,
            ref=vref["u_max"],
            rel_error=err_u,
            tol=tol_u,
            pass_=err_u <= tol_u,
            note="max|u_mix| vs half-way/component reference",
        ),
        Q_total=dict(
            got=Q_mix,
            ref=vref["Q_total"],
            rel_error=err_Q,
            tol=tol_Q,
            pass_=err_Q <= tol_Q,
            note="Q_mix = sum_y u_mix vs half-way/component reference",
        ),
        spurious_current_S_ifc=dict(
            got=S_ifc,
            ref=0.0,
            rel_error=None,
            tol=spurious_threshold,
            pass_=spurious_ok,
            note="static-control max|u_ymix| in interface band |alpha-0.5|<0.25; "
            "gate S_ifc < 0.005*u_max_driven",
        ),
    )
    verdict = "PASS" if all(g["pass_"] for g in gates.values()) else "FAIL"

    record = dict(
        benchmark="LBM-MCMP-STRATIFIED-POISEUILLE",
        anchor="BENCH-LBM-MCMP-STRATIFIED-POISEUILLE",
        case=dict(
            ny=ny,
            nx=args.nx,
            half=half,
            tau_lower=args.tau_lower,
            tau_upper=args.tau_upper,
            G_x=G_x,
            steps=args.steps,
            G_12=G_12,
            u_eq=U_EQ,
            force_scheme=FORCE_SCHEME,
            rho_heavy=RHO_HEAVY,
            rho_light=RHO_LIGHT,
            interface_width=INTERFACE_WIDTH,
            wall_mode=WALL_MODE,
            sc_form=SC_FORM,
        ),
        run=dict(
            finite=rec["finite"],
            steady=rec["steady"],
            stratified=rec["stratified"],
            phi_contrast=rec["phi_contrast"],
            steps_total=rec["steps_total"],
            Q_mix=Q_mix,
            Q1=rec["Q1"],
            Q2=rec["Q2"],
            u_max_mix=u_max_mix,
            u_ifc_sim=u_ifc_sim,
            interface_crossing=ifc_crossing,
            spurious_mix=rec["spurious_mix"],
            u_profile_mix=rec["u_profile_mix"],
            runtime=rec["runtime"],
        ),
        static_control=static,
        references=refs,
        comparison=comp,
        gates=gates,
        verdict=verdict,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(record, fh, indent=1)

    print("\n" + "=" * 70)
    print(f"VERDICT: {verdict}")
    print(
        f"  finite={rec['finite']}  steady={rec['steady']}  "
        f"stratified={rec['stratified']}  phi_contrast={rec['phi_contrast']:.3f}"
    )
    print(
        f"  Q_mix (sim) = {Q_mix:.6f}   u_max_mix = {u_max_mix:.6f}   "
        f"u_ifc(row{int(half)}) = {u_ifc_sim:.6f}"
    )
    print(f"  interface_crossing = {ifc_crossing:.4f} (seeded at {half:.1f})")
    if static:
        print(f"  S_ifc (static) = {S_ifc:.6f}   threshold = {spurious_threshold:.6f}")
    for tag, c in comp.items():
        print(
            f"  vs {tag:22s}  Q_ref={c['Q_total_ref']:.6f}  "
            f"err_Q={c['err_Q_mix'] * 100:+.2f}%  "
            f"u_ifc_ref={c['u_interface_ref']:.6f}  err_u_ifc={c['err_u_interface'] * 100:+.2f}%  "
            f"u_max_ref={c['u_max_ref']:.6f}  err_u_max={c['err_u_max'] * 100:+.2f}%  "
            f"err_ifc={c['err_interval_rel'] * 100:+.2f}%"
        )
    print("=" * 70)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
