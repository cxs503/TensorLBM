"""Non-scored diagnostics for benchmark LBM-MCMP-POISEUILLE-COARSE.

Predeclared before inspecting their outputs, kept separate from the scored
verdict (case.json ``tolerance.stopping_rule``: one scored 5000-step run, no
parameter retry, no threshold adjustment).  These arms exist only to locate the
failure mechanism and to support the next-step recommendation:

  D1  force-scheme x equilibrium-velocity sensitivity (4 arms at 5000 steps):
      (viscous, guo) [R1 arm], (self, shift) [R2 arm], (self, guo),
      (viscous, shift).
  D2  time convergence of the R2 arm: interface crossing, S and Q sampled to
      20000 steps (is the 0.40-row offset an equilibrium offset or a drift?).
  D3  resolution sensitivity of the SC-MCMP arm: H=32 (ny=34), M=3, 5000 and
      10000 steps, same coupling G_12=-2.5.
  D4  model-swap diagnostic: free-energy binary model
      (tensorlbm.phasefield.free_energy_closed_channel) at the same coarse
      geometry H=16, G_x=5e-5, viscosity ratio M=3 (tau_f_bottom=1.0,
      tau_f_top=2.0), 5000 steps, float64.  NOT the scored model: the case
      pins Shan-Chen MCMP; this arm asks only whether the spurious-current
      gate is reachable at H=16 with an in-repo two-phase model.

Usage::

    PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-COARSE/diagnostics.py \
        --out runs/m33658_diagnostics.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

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
    run_case,
)

torch.set_grad_enabled(False)

CS2 = 1.0 / 3.0
G_X = 5e-5
G_12 = -2.5
F = 0.5
M = 3.0
TAU_LOWER = 1.0
RHO_HEAVY = 0.7
RHO_LIGHT = 0.3
INTERFACE_WIDTH = 3.0


def _sc_arm(
    H: float,
    steps: int,
    u_eq: str,
    force_scheme: str,
    wall_mode: str = "mirror",
    sc_form: str = "standard",
    nx: int = 4,
) -> dict:
    ny = int(H) + 2
    half = F * H + 0.5
    tau_upper = M * (TAU_LOWER - 0.5) + 0.5
    nu_l, nu_u = layer_viscosities(TAU_LOWER, tau_upper, RHO_HEAVY, RHO_LIGHT, "component")
    conv = dict(H=H, h=half - 0.5, y_offset=0.5)
    ref = layered_reference(ny, conv, G_X, nu_l, nu_u)
    ref_prof = sample_profile(ref, conv["y_offset"], ny)
    t0 = time.time()
    rec = run_case(
        ny=ny,
        nx=nx,
        half=half,
        tau_lower=TAU_LOWER,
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
        sc_form=sc_form,
    )
    if rec.get("interrupted"):
        return dict(
            u_eq=u_eq,
            force_scheme=force_scheme,
            H=H,
            steps=steps,
            interrupted=True,
            finite=rec.get("finite"),
        )
    crossing0 = F * H + 0.5
    crossing = float(rec["interface_crossing"])
    frac = (crossing - 0.5) / H
    drift_frac = (crossing - crossing0) / H
    u_max = float(rec["u_max_mix"])
    S = float(rec["spurious_mix"])
    return dict(
        u_eq=u_eq,
        force_scheme=force_scheme,
        wall_mode=wall_mode,
        sc_form=sc_form,
        H=H,
        ny=ny,
        steps=steps,
        finite=bool(rec["finite"]),
        stratified=rec.get("stratified"),
        steady=bool(rec["steady"]),
        phi_contrast=rec.get("phi_contrast"),
        interface_crossing=crossing,
        interface_fraction=frac,
        interface_rel_error=abs(frac - F) / F,
        drift_fraction=drift_frac,
        S=S,
        u_max_mix=u_max,
        S_over_umax=S / u_max if u_max > 1e-30 else float("inf"),
        Q_mix=rec["Q_mix"],
        Q_ref=ref["Q_total"],
        Q_rel_error=(rec["Q_mix"] - ref["Q_total"]) / ref["Q_total"],
        u_max_ref=max(abs(v) for v in ref_prof),
        u_profile_mix=rec["u_profile_mix"],
        u_profile_ref=ref_prof,
        alpha_profile=rec["alpha_profile"],
        wall_seconds=time.time() - t0,
    )


def d1_force_matrix(steps: int = 5000) -> dict:
    arms = []
    for u_eq, force_scheme in (
        ("viscous", "guo"),
        ("self", "shift"),
        ("self", "guo"),
        ("viscous", "shift"),
    ):
        print(f"D1 {u_eq}/{force_scheme} ...", flush=True)
        arm = _sc_arm(H=16.0, steps=steps, u_eq=u_eq, force_scheme=force_scheme)
        arm["tag"] = f"{u_eq}_{force_scheme}"
        arms.append(arm)
        print(
            f"   finite={arm['finite']} ifc_err={arm.get('interface_rel_error')} "
            f"S/umax={arm.get('S_over_umax')} Q_err={arm.get('Q_rel_error')}",
            flush=True,
        )
    return dict(description="u_eq x force_scheme at H=16, 5000 steps", arms=arms)


def d2_time_series(steps: int = 20000, chunk: int = 2500) -> dict:
    """R2 arm (self/shift) extended in time; interface/S/Q at chunk boundaries."""
    ny, nx, half = 18, 4, 8.5
    tau_upper = M * (TAU_LOWER - 0.5) + 0.5
    t0 = time.time()
    rec = run_case(
        ny=ny,
        nx=nx,
        half=half,
        tau_lower=TAU_LOWER,
        tau_upper=tau_upper,
        G_x=G_X,
        steps=steps,
        G_12=G_12,
        u_eq="self",
        force_scheme="shift",
        rho_heavy=RHO_HEAVY,
        rho_light=RHO_LIGHT,
        interface_width=INTERFACE_WIDTH,
        mode="two_phase",
        wall_mode="mirror",
        sc_form="standard",
        sample_every=chunk,
    )
    hist = [h for h in rec["history"] if h.get("finite")]
    return dict(
        description="R2 arm extended to 20000 steps (sampled every 2500)",
        steps=steps,
        finite=bool(rec["finite"]),
        steady=bool(rec["steady"]),
        interface_crossing=float(rec["interface_crossing"]),
        S=float(rec["spurious_mix"]),
        u_max_mix=float(rec["u_max_mix"]),
        S_over_umax=float(rec["spurious_mix"]) / float(rec["u_max_mix"]),
        Q_mix=rec["Q_mix"],
        history_tail=[
            {k: h.get(k) for k in ("step", "Q1", "Q2", "u_max", "spurious")} for h in hist[-4:]
        ],
        wall_seconds=time.time() - t0,
    )


def d3_resolution() -> dict:
    arms = []
    for H, steps in ((32.0, 5000), (32.0, 10000)):
        print(f"D3 H={H} steps={steps} ...", flush=True)
        arm = _sc_arm(H=H, steps=steps, u_eq="self", force_scheme="shift")
        arm["tag"] = f"H{int(H)}_{steps}"
        arms.append(arm)
        print(
            f"   finite={arm['finite']} ifc_err={arm['interface_rel_error']} "
            f"S/umax={arm['S_over_umax']} Q_err={arm['Q_rel_error']}",
            flush=True,
        )
    return dict(description="resolution sensitivity of SC-MCMP self/shift", arms=arms)


def _fe_crossing(alpha_row) -> float:
    a = alpha_row.tolist()
    best_j, best_grad = None, -1.0
    for j in range(1, len(a) - 2):
        if (a[j] - 0.5) * (a[j + 1] - 0.5) <= 0 and a[j] != a[j + 1]:
            g = abs(a[j + 1] - a[j])
            if g > best_grad:
                best_grad, best_j = g, j
    if best_j is None:
        return float("nan")
    t = (0.5 - a[best_j]) / (a[best_j + 1] - a[best_j])
    return best_j + t


def d4_free_energy(H: float = 16.0, steps: int = 5000) -> dict:
    from tensorlbm.phasefield.free_energy_closed_channel import (
        ClosedChannelConfig,
        FreeEnergyClosedChannel,
    )

    ny, nx = int(H) + 2, 4
    half = F * H + 0.5
    tau_bottom = TAU_LOWER
    tau_top = M * (TAU_LOWER - 0.5) + 0.5
    A, Gamma, tau_phi = 0.1, 0.05, 2.0
    # interface width matched to the SC-MCMP equilibrium coexistence profile
    # measured at G_12=-2.5 (width_tanh = 2.114, w_10_90 = 4.645, docs/
    # MCMP_STRATIFIED_POISEUILLE_R4.md / result_r4_probe.json).  The nominal
    # initial-profile scale 3.0 would give kappa=0.45, which is numerically
    # unstable at H=16 (linear-stability limit of the free-energy discrete
    # kernel), so the matched-equilibrium width is used instead.
    xi = 2.114
    kappa = 0.5 * A * xi * xi
    t0 = time.time()
    cfg = ClosedChannelConfig(
        ny=ny,
        nx=nx,
        A=A,
        kappa=kappa,
        Gamma=Gamma,
        tau_f=0.5 * (tau_top + tau_bottom),
        tau_f_top=tau_top,
        tau_f_bottom=tau_bottom,
        tau_phi=tau_phi,
        G_x=G_X,
        dtype=torch.float64,
    )
    ch = FreeEnergyClosedChannel(cfg)
    ch.init_stratified(y0=float(half))
    sample_every = 500
    series = []
    for step in range(1, steps + 1):
        ch.step()
        if step % sample_every and step != steps:
            continue
        rho, ux, uy, phi = ch.macroscopic()
        finite = bool(torch.isfinite(ch.f).all() and torch.isfinite(ch.g).all())
        alpha = 0.5 * (phi + 1.0)
        alpha_row = alpha.mean(dim=1)
        series.append(
            dict(
                step=step,
                finite=finite,
                y_int=_fe_crossing(alpha_row),
                u_max=float(ux[1:-1].abs().max()),
                uy_max_bulk=float(uy[1:-1].abs().max()),
                Q=float(ux.mean(dim=1)[1:-1].sum()),
            )
        )
        if not finite:
            break
    last = series[-1]
    nu_l, nu_u = layer_viscosities(tau_bottom, tau_top, RHO_HEAVY, RHO_LIGHT, "component")
    conv = dict(H=H, h=half - 0.5, y_offset=0.5)
    ref = layered_reference(ny, conv, G_X, nu_l, nu_u)
    ref_prof = sample_profile(ref, conv["y_offset"], ny)
    u_max_ref = max(abs(v) for v in ref_prof)
    crossing0 = half
    frac = (last["y_int"] - 0.5) / H
    ratio = last["uy_max_bulk"] / last["u_max"] if last["u_max"] > 1e-30 else float("inf")
    return dict(
        description="free-energy binary model-swap diagnostic, H=16, M=3, 5000 steps, float64",
        model="free-energy-binary",
        params=dict(
            ny=ny,
            nx=nx,
            H=H,
            half=half,
            A=A,
            kappa=kappa,
            xi=xi,
            Gamma=Gamma,
            tau_phi=tau_phi,
            tau_f_bottom=tau_bottom,
            tau_f_top=tau_top,
            G_x=G_X,
            steps=steps,
            dtype="float64",
        ),
        steps_total=last["step"],
        finite=all(s["finite"] for s in series),
        interface_crossing=last["y_int"],
        interface_fraction=frac,
        interface_rel_error=abs(frac - F) / F,
        drift_fraction=(last["y_int"] - crossing0) / H,
        S=last["uy_max_bulk"],
        u_max_mix=last["u_max"],
        S_over_umax=ratio,
        Q_mix=last["Q"],
        Q_ref=ref["Q_total"],
        Q_rel_error=(last["Q"] - ref["Q_total"]) / ref["Q_total"],
        u_max_ref=u_max_ref,
        u_max_rel_error=(last["u_max"] - u_max_ref) / u_max_ref,
        series=series[-3:],
        wall_seconds=time.time() - t0,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/m33658_diagnostics.json")
    ap.add_argument("--only", default=None, help="comma list of D1,D2,D3,D4")
    args = ap.parse_args(argv)
    only = set((args.only or "D1,D2,D3,D4").split(","))
    out = dict(
        G_X=G_X,
        G_12=G_12,
        F=F,
        M=M,
        tau_lower=TAU_LOWER,
        rho_heavy=RHO_HEAVY,
        rho_light=RHO_LIGHT,
        interface_width=INTERFACE_WIDTH,
    )
    if "D1" in only:
        out["D1"] = d1_force_matrix()
    if "D2" in only:
        print("D2 time series ...", flush=True)
        out["D2"] = d2_time_series()
    if "D3" in only:
        out["D3"] = d3_resolution()
    if "D4" in only:
        print("D4 free-energy model-swap ...", flush=True)
        try:
            out["D4"] = d4_free_energy()
            print(
                "   D4:",
                {
                    k: out["D4"].get(k)
                    for k in ("finite", "interface_rel_error", "S_over_umax", "Q_rel_error")
                },
                flush=True,
            )
        except Exception as exc:  # diagnostic only
            out["D4"] = dict(error=repr(exc))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
