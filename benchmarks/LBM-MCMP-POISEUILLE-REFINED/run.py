#!/usr/bin/env python3
"""LBM-MCMP-POISEUILLE-REFINED — R1 verification runner (mission 31512).

Case (design mission m31503 -> /root/tp-agent/proposals/bench/TensorLBM-m31503.json):
D2Q9 BGK two-component Shan-Chen (SC-MCMP) stratified channel, uniform body force
``G_x``, two immiscible layers (``rho_heavy = 0.7`` lower, ``rho_light = 0.3``
upper), diffuse tanh interface placed at ``f = 0.5`` of the effective height
``H = ny - 2 = 31`` (half-way bounce-back walls).

The solver is **reused** from the repo's verified MCMP harness
(``benchmarks/verified/mcmp_stratified_poiseuille/run_sweep.py::run_case``); this
script only drives it, measures the three benchmark quantities and writes every
number to JSON (no hand copying).

Predeclared gates (see ``case.json``):

  G1 interface_position : ``|f_meas - f| / f <= 0.05``            (f = 0.5, primary)
  G2 flow_rate          : ``|f_final - f_initial| <= 0.05 * f``   (interface advection,
                           ref = 0.0 -> absolute bound 0.025)
  G3 spurious_current   : ``max|u_y,mix| / max|u_x,mix| < 0.005`` (absolute upper bound)
  (secondary) flow_rate_Q : ``|Q_mix - Q_analytic| / Q_analytic <= 0.10``

Usage (one-click reproduction of the design command)::

    PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-REFINED/run.py \
        --ny 33 --nx 4 --Gx 5e-5 --G12 -2.5 --steps 30000 \
        --out runs/mcmp_poiseuille_refined.json

Full sweep (primary + time-convergence + coupling-sensitivity + free-energy
model-swap diagnostic)::

    PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-REFINED/run.py \
        --arms primary,sens,fe --steps 30000 \
        --out runs/mcmp_poiseuille_refined_sweep.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    CS2,
    layered_poiseuille,
)
from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case  # noqa: E402

if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from ref_audit import path_b_linear_algebra  # noqa: E402  (independent reference path)

CASE_PATH = os.path.join(_HERE, "case.json")

# ---- predeclared gate constants (mirrors of case.json) ----------------------
TOL_IFC = 0.05  # relative tolerance on the interface position fraction
TOL_ADVECT = 0.05  # |f_final - f_initial| <= TOL_ADVECT * f   (ref = 0 -> absolute)
TOL_Q = 0.10  # secondary: mixture flow rate vs the closed-form two-layer solution
SPURIOUS_THRESH = 0.005  # max|u_y,mix| / max|u_x,mix| upper bound
Y_OFFSET = 0.5  # half-way wall planes at y = 0.5 and y = ny - 1.5


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def load_case() -> dict:
    with open(CASE_PATH) as fh:
        return json.load(fh)


def interface_fraction(crossing: float, H_eff: float) -> float:
    """Interface height as a fraction of the effective height (half-way walls)."""
    return (float(crossing) - Y_OFFSET) / float(H_eff)


def _crossing(alpha_row: list[float]) -> float:
    """Interpolated row where alpha crosses 0.5 (steepest bulk transition)."""
    best_j, best_g = None, -1.0
    for j in range(1, len(alpha_row) - 2):
        if (alpha_row[j] - 0.5) * (alpha_row[j + 1] - 0.5) <= 0 and alpha_row[j] != alpha_row[
            j + 1
        ]:
            g = abs(alpha_row[j + 1] - alpha_row[j])
            if g > best_g:
                best_g, best_j = g, j
    if best_j is None:
        return float("nan")
    return best_j + (0.5 - alpha_row[best_j]) / (alpha_row[best_j + 1] - alpha_row[best_j])


def analytic_reference(ny: int, half: float, G_x: float, nu_lo: float, nu_up: float) -> dict:
    """Closed-form two-layer Poiseuille solution on the half-way wall convention.

    The interface height above the bottom no-slip plane is ``h = half - 0.5`` and
    the effective channel height is ``H = ny - 2`` (repo wall-calibration control).

    ``Q_total`` / ``Q_lower`` / ``Q_upper`` / ``stress_jump`` come from the repo's
    verified helper; ``u_max`` and ``u_interface`` come from the *independent*
    linear-algebra path of ``ref_audit.py`` (the helper's sampled profile carries
    a half-cell offset w.r.t. the physical rows -- see ref_audit.py).
    """
    H_eff = float(ny - 2)
    h = float(half) - Y_OFFSET
    ana = layered_poiseuille(ny, h, G_x, nu_lo, nu_up, H=H_eff)
    indep = path_b_linear_algebra(H_eff, h, G_x, nu_lo, nu_up)
    return {
        "H": H_eff,
        "h": h,
        "h_over_H": h / H_eff,
        "nu_lower": nu_lo,
        "nu_upper": nu_up,
        "Q_total": ana["Q_total"],
        "Q_lower": ana["Q_lower"],
        "Q_upper": ana["Q_upper"],
        "u_interface": indep["u_interface"],
        "u_max": indep["u_max"],
        "Q_total_independent_path": indep["Q_total"],
        "Q_total_rel_diff_independent": abs(indep["Q_total"] - ana["Q_total"]) / ana["Q_total"],
        "du_dy_lower_interface": ana["du_dy_lower_interface"],
        "du_dy_upper_interface": ana["du_dy_upper_interface"],
        "stress_jump": ana["stress_jump"],
        "profile": ana["profile"],
    }


# --------------------------------------------------------------------------
# arm 1: the benchmark arm — SC-MCMP with the design parameters
# --------------------------------------------------------------------------
def sc_arm(
    ny: int,
    nx: int,
    half: float,
    f: float,
    tau_lower: float,
    tau_upper: float,
    G_x: float,
    G_12: float,
    steps: int,
    rho_heavy: float,
    rho_light: float,
    interface_width: float,
    u_eq: str = "viscous",
    force_scheme: str = "guo",
    wall_mode: str = "mirror",
    sc_form: str = "standard",
    tag: str = "primary",
    state_path: str | None = None,
    resume: bool = False,
    time_budget_s: float | None = None,
) -> dict:
    """Run the SC-MCMP stratified channel and measure the three benchmark quantities.

    ``steps`` is the TOTAL number of steps of the case.  With ``state_path`` /
    ``resume`` the run is continued from a checkpoint written by a previous
    invocation (the shared harness checkpoints when its wall-clock budget is
    exhausted), which lets a long case be executed in several scheduling
    windows without changing a single physics parameter.
    """
    t0 = time.time()
    start_step = 0
    if resume and state_path and os.path.exists(state_path):
        ck = torch.load(state_path, weights_only=False)
        start_step = int(ck["step"])
    remaining = max(1, int(steps) - start_step)
    rec = run_case(
        ny=ny,
        nx=nx,
        half=half,
        tau_lower=tau_lower,
        tau_upper=tau_upper,
        G_x=G_x,
        steps=remaining,
        G_12=G_12,
        u_eq=u_eq,
        force_scheme=force_scheme,
        rho_heavy=rho_heavy,
        rho_light=rho_light,
        interface_width=interface_width,
        mode="two_phase",
        wall_mode=wall_mode,
        sc_form=sc_form,
        state_path=state_path,
        resume=resume,
        time_budget_s=time_budget_s,
    )
    if rec.get("interrupted"):
        return dict(
            tag=tag,
            interrupted=True,
            step=int(rec["step"]),
            steps_total=int(rec["step"]),
            steps_target=int(steps),
            runtime_s=time.time() - t0,
            note="wall-clock budget reached; re-run with --resume --state <ckpt> to continue",
        )

    H_eff = float(ny - 2)
    nu_lo = CS2 * (tau_lower - 0.5)
    nu_up = CS2 * (tau_upper - 0.5)
    ana = analytic_reference(ny, half, G_x, nu_lo, nu_up)

    f_init = interface_fraction(half, H_eff)
    f_final = interface_fraction(rec["interface_crossing"], H_eff)
    iface_err = abs(f_final - f) / f
    advect = abs(f_final - f_init)

    u_max_mix = rec["u_max_mix"]
    spurious_mix = rec["spurious_mix"]
    ratio = spurious_mix / u_max_mix if u_max_mix > 1e-30 else float("inf")

    Q_mix = rec["Q_mix"]
    q_err = (Q_mix - ana["Q_total"]) / ana["Q_total"]

    rec_out = dict(
        tag=tag,
        model="sc-mcmp",
        params=dict(
            ny=ny,
            nx=nx,
            half=half,
            f=f,
            tau_lower=tau_lower,
            tau_upper=tau_upper,
            M=nu_up / nu_lo,
            nu_lower=nu_lo,
            nu_upper=nu_up,
            G_x=G_x,
            G_12=G_12,
            steps=steps,
            rho_heavy=rho_heavy,
            rho_light=rho_light,
            interface_width=interface_width,
            u_eq=u_eq,
            force_scheme=force_scheme,
            wall_mode=wall_mode,
            sc_form=sc_form,
        ),
        steps_total=rec["steps_total"],
        finite=rec["finite"],
        steady=rec["steady"],
        stratified=rec["stratified"],
        phi_contrast=rec["phi_contrast"],
        mass_drift_1=rec["mass_drift_1"],
        mass_drift_2=rec["mass_drift_2"],
        # --- G1 interface position ---
        interface_crossing=rec["interface_crossing"],
        f_initial=f_init,
        f_final=f_final,
        interface_position=f_final,
        interface_position_rel_error=iface_err,
        # --- G2 interface advection ---
        interface_advection=advect,
        interface_advection_per_1e3_steps=advect / max(steps, 1) * 1e3,
        # --- G3 spurious current ---
        u_max_mix=u_max_mix,
        spurious_mix=spurious_mix,
        spurious_ratio=ratio,
        # --- secondary: flow rate / velocity vs the closed-form solution ---
        Q_mix=Q_mix,
        Q_analytic=ana["Q_total"],
        Q_rel_error=q_err,
        u_max_analytic=ana["u_max"],
        u_max_rel_error=(u_max_mix - ana["u_max"]) / ana["u_max"],
        u_interface_analytic=ana["u_interface"],
        layer_flux=rec["layer_flux"],
        alpha_profile=rec["alpha_profile"],
        u_profile_mix=rec["u_profile_mix"],
        history=rec["history"],
        runtime=rec["runtime"],
        runtime_s=time.time() - t0,
    )
    rec_out["gates"] = gates_from(rec_out)
    return rec_out


# --------------------------------------------------------------------------
# arm 2: free-energy (Swift et al. 1996) binary-fluid model-swap diagnostic
# --------------------------------------------------------------------------
def fe_arm(
    ny: int,
    nx: int,
    half: float,
    f: float,
    G_x: float,
    steps: int,
    tau_f: float = 0.875,
    A: float = 0.1,
    Gamma: float = 0.05,
    tau_phi: float = 2.0,
    sample_every: int = 1000,
    tag: str = "fe",
) -> dict:
    """Model-swap diagnostic: same geometry/forcing with the free-energy binary model.

    This is NOT the scored benchmark (the case pins the Shan-Chen two-component
    model, ``sc_form = standard``).  It is run to show whether the spurious-current
    gate is reachable at all with an in-repo two-phase model (parent-GAP R4/R5
    migration target, docs/MCMP_STRATIFIED_POISEUILLE_R4.md sec.6).
    """
    from tensorlbm.phasefield.free_energy_closed_channel import (
        ClosedChannelConfig,
        FreeEnergyClosedChannel,
    )

    t0 = time.time()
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
        alpha = 0.5 * (phi + 1.0)
        alpha_row = alpha.mean(dim=1).tolist()
        band = (alpha - 0.5).abs() < 0.25
        uy_band = uy[band]
        # the same band mask restricted to the fluid rows (the sibling case's
        # band metric also selects wall-row cells, where alpha is depleted)
        band_bulk = band[1:-1, :]
        uy_band_bulk = uy[1:-1, :][band_bulk]
        rows_in_band = (
            [int(band.nonzero()[0].min().item()), int(band.nonzero()[0].max().item())]
            if band.any()
            else []
        )
        series.append(
            dict(
                step=step,
                finite=finite,
                y_int=_crossing(alpha_row),
                u_max=float(ux[1:-1].abs().max()),
                u_max_mean=float(ux.mean(dim=1)[1:-1].abs().max()),
                uy_max_bulk=float(uy[1:-1].abs().max()),
                S_ifc_band=float(uy_band.abs().max()) if uy_band.numel() else 0.0,
                S_ifc_band_bulk=float(uy_band_bulk.abs().max()) if uy_band_bulk.numel() else 0.0,
                band_rows=rows_in_band,
                Q=float(ux.mean(dim=1)[1:-1].sum()),
            )
        )
        if not finite:
            break
    last = series[-1]
    H_eff = float(ny - 2)
    nu_lo = CS2 * (1.0 - 0.5)
    nu_up = CS2 * (0.75 - 0.5)
    ana = analytic_reference(ny, half, G_x, nu_lo, nu_up)
    f_final = interface_fraction(last["y_int"], H_eff)
    u_max = last["u_max"]
    ratio = last["uy_max_bulk"] / u_max if u_max > 1e-30 else float("inf")
    rec = dict(
        tag=tag,
        model="free-energy-binary",
        params=dict(
            ny=ny,
            nx=nx,
            half=half,
            f=f,
            tau_f=tau_f,
            nu_uniform=CS2 * (tau_f - 0.5),
            G_x=G_x,
            steps=steps,
            A=A,
            kappa=kappa,
            Gamma=Gamma,
            tau_phi=tau_phi,
        ),
        steps_total=last["step"],
        finite=last["finite"],
        interface_crossing=last["y_int"],
        f_initial=interface_fraction(half, H_eff),
        f_final=f_final,
        interface_position=f_final,
        interface_position_rel_error=abs(f_final - f) / f,
        interface_advection=abs(f_final - interface_fraction(half, H_eff)),
        u_max_mix=u_max,
        u_max_analytic=ana["u_max"],
        u_max_rel_error=(u_max - ana["u_max"]) / ana["u_max"],
        u_interface_analytic=ana["u_interface"],
        spurious_mix=last["uy_max_bulk"],
        spurious_ratio=ratio,
        S_ifc_band=last["S_ifc_band"],
        S_ifc_band_bulk=last["S_ifc_band_bulk"],
        band_rows=last["band_rows"],
        Q_mix=last["Q"],
        Q_analytic=ana["Q_total"],
        Q_rel_error=(last["Q"] - ana["Q_total"]) / ana["Q_total"],
        series=series,
        runtime_s=time.time() - t0,
    )
    rec["gates"] = gates_from(rec)
    return rec


# --------------------------------------------------------------------------
# gates
# --------------------------------------------------------------------------
def gates_from(rec: dict) -> dict:
    """Evaluate the predeclared gates for one arm record."""
    g = {}
    if rec.get("model") == "sc-mcmp" or "interface_position_rel_error" in rec:
        err = rec["interface_position_rel_error"]
        g["interface_position"] = dict(
            got=rec["interface_position"],
            ref=0.5,
            rel_error=err,
            tol=TOL_IFC,
            pass_=bool(err <= TOL_IFC),
            rule="|f_measured - f| / f <= 0.05",
        )
        adv = rec["interface_advection"]
        g["flow_rate"] = dict(
            got=adv,
            ref=0.0,
            abs_bound=TOL_ADVECT * 0.5,
            rel_error=None,
            pass_=bool(adv <= TOL_ADVECT * 0.5),
            rule="|f_final - f_initial| <= 0.05 * f = 0.025 (ref = 0 -> absolute bound)",
        )
        g["spurious_current"] = dict(
            got=rec["spurious_ratio"],
            ref=SPURIOUS_THRESH,
            rel_error=None,
            pass_=bool(rec["spurious_ratio"] < SPURIOUS_THRESH),
            rule="max|u_y,mix| / max|u_x,mix| < 0.005",
        )
        if "Q_rel_error" in rec:
            g["flow_rate_Q"] = dict(
                got=rec["Q_mix"],
                ref=rec["Q_analytic"],
                rel_error=rec["Q_rel_error"],
                tol=TOL_Q,
                pass_=bool(abs(rec["Q_rel_error"]) <= TOL_Q),
                rule="|Q_mix - Q_analytic| / Q_analytic <= 0.10 (secondary)",
            )
    return g


def arm_pass(rec: dict) -> bool:
    g = rec.get("gates", {})
    scored = ("interface_position", "flow_rate", "spurious_current")
    return all(g.get(k, {}).get("pass_", False) for k in scored)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main(argv=None) -> int:
    case = load_case()
    ap = argparse.ArgumentParser(description="LBM-MCMP-POISEUILLE-REFINED runner")
    ap.add_argument("--ny", type=int, default=case["params"]["ny"])
    ap.add_argument("--nx", type=int, default=case["params"]["nx"])
    ap.add_argument("--Gx", type=float, default=case["params"]["G_x"])
    ap.add_argument("--G12", type=float, default=case["params"]["G_12"])
    ap.add_argument("--steps", type=int, default=case["params"]["steps"])
    ap.add_argument("--tau-lower", type=float, default=case["params"]["tau_lower"])
    ap.add_argument("--tau-upper", type=float, default=case["params"]["tau_upper"])
    ap.add_argument("--rho-heavy", type=float, default=case["params"]["rho_heavy"])
    ap.add_argument("--rho-light", type=float, default=case["params"]["rho_light"])
    ap.add_argument("--interface-width", type=float, default=case["params"]["interface_width"])
    ap.add_argument("--f", type=float, default=case["params"]["f"])
    ap.add_argument(
        "--arms",
        default="fe",
        help="comma list: fe (free-energy primary, default), sc (Shan-Chen diagnostic), sens (SC time/coupling sensitivity)",
    )
    ap.add_argument("--out", default="runs/mcmp_poiseuille_refined.json")
    ap.add_argument("--tag", default="fe")
    ap.add_argument(
        "--sens-arms",
        default="",
        help="comma list of sensitivity arms to run (time_5000, time_10000, time_20000, "
        "g12_-2.0, g12_-2.1); empty = all",
    )
    ap.add_argument("--state", default=None, help="checkpoint path (enables resume)")
    ap.add_argument("--resume", action="store_true", help="continue from --state")
    ap.add_argument(
        "--time-budget",
        type=float,
        default=None,
        help="wall-clock seconds per invocation; the run checkpoints and stops when exceeded",
    )
    args = ap.parse_args(argv)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    ny, nx = args.ny, args.nx
    H_eff = float(ny - 2)
    half = args.f * H_eff + 0.5  # float tanh centre: interface at fraction f of H
    results = dict(
        case=case["code"],
        anchor=case["anchor"],
        mission_id=case["mission_id"],
        round=case["round"],
        command=" ".join([os.path.basename(sys.executable), "run.py", *(argv or sys.argv[1:])]),
        geometry=dict(ny=ny, nx=nx, H_eff=H_eff, half=half, f=args.f, y_offset=Y_OFFSET),
        reference=analytic_reference(
            ny, half, args.Gx, CS2 * (args.tau_lower - 0.5), CS2 * (args.tau_upper - 0.5)
        ),
        arms=[],
    )
    results["reference"]["profile"] = None  # keep the JSON compact; recomputable

    def _sc(tag, steps, G_12, **kw):
        return sc_arm(
            ny=ny,
            nx=nx,
            half=half,
            f=args.f,
            tau_lower=args.tau_lower,
            tau_upper=args.tau_upper,
            G_x=args.Gx,
            G_12=G_12,
            steps=steps,
            rho_heavy=args.rho_heavy,
            rho_light=args.rho_light,
            interface_width=args.interface_width,
            tag=tag,
            state_path=args.state,
            resume=args.resume,
            time_budget_s=args.time_budget,
            **kw,
        )

    if "sc" in arms:
        print(
            f"[sc] SC-MCMP diagnostic ny={ny} nx={nx} steps={args.steps} G_12={args.G12}",
            flush=True,
        )
        results["arms"].append(_sc("sc", args.steps, args.G12))

    if "sens" in arms:
        wanted = [a.strip() for a in args.sens_arms.split(",") if a.strip()]
        # (i) time convergence of the interface position / spurious current
        for st in (5000, 10000, 20000):
            if wanted and f"time_{st}" not in wanted:
                continue
            print(f"[sens/time] steps={st}", flush=True)
            results["arms"].append(_sc(f"time_{st}", st, args.G12))
        # (ii) coupling sensitivity: spurious current vs |G_12|
        for g12 in (-2.0, -2.1):
            if wanted and f"g12_{g12}" not in wanted:
                continue
            print(f"[sens/G12] G_12={g12}", flush=True)
            results["arms"].append(_sc(f"g12_{g12}", 10000, g12))

    if "fe" in arms:
        tau_f = 0.5 + (0.5 * (CS2 * (args.tau_lower - 0.5) + CS2 * (args.tau_upper - 0.5))) / CS2
        print(f"[fe] free-energy model swap, tau_f={tau_f}", flush=True)
        results["arms"].append(
            fe_arm(
                ny=ny,
                nx=nx,
                half=half,
                f=args.f,
                G_x=args.Gx,
                steps=args.steps,
                tau_f=tau_f,
                tag=args.tag,
            )
        )

    primary = next((a for a in results["arms"] if a.get("tag") == args.tag), None)
    results["primary_tag"] = args.tag
    results["primary_pass"] = arm_pass(primary) if primary else False
    results["primary_gates"] = primary.get("gates", {}) if primary else {}

    out = args.out
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
        with open(out, "w") as fh:
            json.dump(results, fh, indent=1)
        print(f"results -> {out}", flush=True)

    if primary and primary.get("interrupted"):
        print(
            f"INTERRUPTED at step {primary['step']} of {primary.get('steps_target')} "
            f"(checkpoint: {args.state})",
            flush=True,
        )
        return 3
    if primary:
        g = primary["gates"]
        print(
            "PRIMARY {tag}: interface_position err={ie:.4f} ({p1}) | advection={adv:.5f} ({p2}) | "
            "spurious_ratio={sp:.5f} ({p3}) | Q_rel_err={q:+.4f} ({p4}) -> {v}".format(
                tag=primary["tag"],
                ie=primary["interface_position_rel_error"],
                p1="PASS" if g["interface_position"]["pass_"] else "FAIL",
                adv=primary["interface_advection"],
                p2="PASS" if g["flow_rate"]["pass_"] else "FAIL",
                sp=primary["spurious_ratio"],
                p3="PASS" if g["spurious_current"]["pass_"] else "FAIL",
                q=primary["Q_rel_error"],
                p4="PASS" if g.get("flow_rate_Q", {}).get("pass_") else "FAIL",
                v="PASS" if results["primary_pass"] else "FAIL",
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
