"""One-click reproducible runner for benchmark LBM-MCMP-POISEUILLE-2LAYER.

Reuses the existing TensorLBM harness
``benchmarks/verified/mcmp_stratified_poiseuille/run_sweep.py`` (same
collision / streaming / bounce-back / Guo-force path) -- this benchmark does
not re-implement the solver, it only pins the case parameters and the
reference comparison.

Reference verification (step 0 of the benchmark protocol):
  * The design reference (Q_total = 1.1264, u_interface = 0.0512) is the
    closed-form two-layer solution under the *cell-centre* wall convention
    (H = ny-1 = 32, h = ny//2 = 16).
  * The repo's own wall-calibration control experiment
    (``run_sweep.py --mode walls``; REPORT.md sec.2,
    docs/MCMP_STRATIFIED_POISEUILLE_SPEC.md sec.13 C1) measured that the
    post-streaming bounce-back path places the no-slip planes at the
    *half-way* position (H = ny-2 = 31): single-phase Poiseuille Q error is
    -9.2% under H=ny-1 vs -0.12% under H=ny-2 at ny=33.  The cell-centre
    reference is therefore not the geometry the simulation realises.
  * The verified reference used for the verdict is the half-way convention
    (H = ny-2, h = ny//2 - 0.5), reported against BOTH viscosity rules
    (component = per-layer component viscosity, the design rule;
    mixture = density-weighted co-moving mean, the model's exact limit).

Usage::

    PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE-2LAYER/run.py \
        --out runs/mcmp_poiseuille_ny33.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    layer_viscosities,
    layered_poiseuille,
    wall_conventions,
)
from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case  # noqa: E402

torch.set_grad_enabled(False)

CASE = dict(
    ny=33,
    nx=4,
    half=16,
    tau_lower=1.0,
    tau_upper=0.75,
    G_x=5e-5,
    steps=30000,
    G_12=-2.5,
    u_eq="viscous",
    force_scheme="guo",
    rho_heavy=0.7,
    rho_light=0.3,
    interface_width=3.0,
    mode="two_phase",
    wall_mode="dry",
    sc_form="standard",
)


def reference_matrix(
    ny: int,
    half: int,
    G_x: float,
    tau_lower: float,
    tau_upper: float,
    rho_heavy: float,
    rho_light: float,
) -> dict:
    """All (wall convention x viscosity rule) closed-form references.

    Each convention carries its own interface position ``h`` (the half-way
    convention sits at ``h = half - 0.5``, the cell-centre at ``h = half``);
    the interface position is *not* a free parameter of the comparison.
    """
    out = {}
    for wall_tag, conv in wall_conventions(ny).items():
        for rule in ("component", "mixture"):
            nu_lo, nu_up = layer_viscosities(tau_lower, tau_upper, rho_heavy, rho_light, rule)
            ana = layered_poiseuille(ny, conv["h"], G_x, nu_lo, nu_up, H=conv["H"])
            out[f"{wall_tag}/{rule}"] = dict(
                H=conv["H"],
                h=conv["h"],
                nu_lower=nu_lo,
                nu_upper=nu_up,
                Q_total=ana["Q_total"],
                Q_lower=ana["Q_lower"],
                Q_upper=ana["Q_upper"],
                u_interface=ana["u_interface"],
            )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/mcmp_poiseuille_ny33.json")
    ap.add_argument("--steps", type=int, default=CASE["steps"])
    args = ap.parse_args(argv)

    rec = run_case(**{**CASE, "steps": args.steps})
    if rec.get("interrupted"):
        print(f"INTERRUPTED at step {rec['step']}")
        return 3

    refs = reference_matrix(
        rec["config"]["ny"],
        rec["config"]["half"],
        rec["config"]["G_x"],
        rec["config"]["tau_lower"],
        rec["config"]["tau_upper"],
        rec["config"]["rho_heavy"],
        rec["config"]["rho_light"],
    )

    Q_mix = rec["Q_mix"]
    u_ifc_sim = rec["u_profile_mix"][rec["config"]["half"]]
    comp = {}
    for tag, ref in refs.items():
        comp[tag] = dict(
            Q_total_ref=ref["Q_total"],
            u_interface_ref=ref["u_interface"],
            err_Q_mix=(Q_mix - ref["Q_total"]) / ref["Q_total"],
            err_u_interface=(u_ifc_sim - ref["u_interface"]) / ref["u_interface"],
        )

    record = dict(
        benchmark="LBM-MCMP-POISEUILLE-2LAYER",
        anchor="BENCH-LBM-MCMP-POISEUILLE-2LAYER",
        case=CASE,
        run=dict(
            finite=rec["finite"],
            steady=rec["steady"],
            steps_total=rec["steps_total"],
            Q_mix=Q_mix,
            Q1=rec["Q1"],
            Q2=rec["Q2"],
            u_max_mix=rec["u_max_mix"],
            spurious_mix=rec["spurious_mix"],
            phi_contrast=rec["phi_contrast"],
            stratified=rec["stratified"],
            interface_crossing=rec["interface_crossing"],
            trace_velocity_max=rec["trace_velocity_max"],
            u_profile_mix=rec["u_profile_mix"],
            runtime=rec["runtime"],
        ),
        references=refs,
        comparison=comp,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(record, fh, indent=1)

    print("\n" + "=" * 70)
    print(
        f"finite={rec['finite']}  steady={rec['steady']}  "
        f"stratified={rec['stratified']}  phi_contrast={rec['phi_contrast']:.3f}"
    )
    print(f"Q_mix (sim) = {Q_mix:.6f}")
    for tag, c in comp.items():
        print(
            f"  vs {tag:22s}  Q_ref={c['Q_total_ref']:.6f}  "
            f"err_Q={c['err_Q_mix'] * 100:+.2f}%  "
            f"u_ifc_ref={c['u_interface_ref']:.6f}  err_u={c['err_u_interface'] * 100:+.2f}%"
        )
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
