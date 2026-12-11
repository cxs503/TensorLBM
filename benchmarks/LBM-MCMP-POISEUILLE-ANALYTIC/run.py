"""One-click reproducible runner for benchmark LBM-MCMP-POISEUILLE-ANALYTIC.

MCMP (Shan-Chen two-component) layered Poiseuille: 18 cells =
3 M x 3 H x 2 f (M = 1, 3, 5; H = 32, 64, 96; f = 0.5, 0.25), 30000 steps,
D2Q9 BGK + Guo forcing, linear pseudopotential psi = rho, mirror
(neutral-wetting) walls, G_12 = -2.5.

Reuses the existing TensorLBM harness
``benchmarks/verified/mcmp_stratified_poiseuille/run_sweep.py`` (same
collision / streaming / bounce-back / Guo-force path) -- this benchmark does
not re-implement the solver, it only pins the sweep parameters and the
reference comparison.

Reference verification (step 0 of the benchmark protocol):
  * The anchor references (interface_position = f, flow_rate = 0, spurious
    < 0.005) come from the closed-form two-layer Poiseuille solution
    (Huang, Krafcyk & Luo 2011, Eq. 15-18): u_i'' = -G/nu_i per layer,
    u_lower(0) = 0, u_upper(H) = 0, velocity and shear stress continuous at
    the interface.  A flat diffuse interface in steady stratified Poiseuille
    flow must stay advected-free (interface-consistency requirement).
  * M-convention: nu_upper = M * nu_lower with nu = cs^2 (tau - 1/2), so
    tau_upper = 0.5 + M*(tau_lower - 0.5) (compute_tau_upper, cs^2 cancels;
    pinned by tests/test_mcmp_poiseuille_f05_tau_upper.py).
  * Wall convention: half-way (H = ny - 2), calibrated by the in-repo
    wall_calibration control (run_sweep.py --mode walls); the interface is
    placed at ``half = f*H + 0.5`` so its physical position is
    ``h = half - 0.5 = f*H``.

Gates (predeclared, from case.json):
  * interface_position : per cell |f_measured - f| / f <= 0.05 (rel_tol)
  * flow_rate          : per cell |f_final - f_initial| <= 0.05 * f
                         (interface advection rate ~ zero; ref = 0.0)
  * spurious_current   : per cell max|u_y,mix| / max|u_x,mix| < 0.005
                         (absolute upper bound, not a relative error)
  * flow_rate_Q        : per cell |Q_mix - Q_analytic| / Q_analytic <= 0.10
                         (secondary, closed-form two-layer Poiseuille)

Usage::

    PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-ANALYTIC/run.py \
        --model mcmp --M 1,3,5 --H 32,64,96 --f 0.5,0.25 --steps 30000 \
        --out runs/mcmp_poiseuille_analytic.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    CS2,
    compute_tau_upper,
    layered_poiseuille,
)
from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case  # noqa: E402

# Fixed case parameters (same as the verified 2LAYER / F05 / SYM benchmark)
G_X = 5e-05
G_12 = -2.5
U_EQ = "viscous"
FORCE_SCHEME = "guo"
RHO_HEAVY = 0.7
RHO_LIGHT = 0.3
TAU_LOWER = 1.0
INTERFACE_WIDTH = 3.0
NX = 4
STEPS_DEFAULT = 30000

# Predeclared gates (case.json)
TOL_IFC = 0.05          # interface_position rel_tol
TOL_Q = 0.10            # flow rate vs analytic (secondary)
SPURIOUS_THRESH = 0.005  # spurious current absolute upper bound


def _parse_list(s: str, cast=float) -> list:
    return [cast(x) for x in s.split(",") if x.strip()]


def run_cell(
    M: float,
    H: int,
    f: float,
    steps: int,
    out_dir: str,
) -> dict:
    """Run one cell of the (M, H, f) sweep and return the comparison record."""
    ny = H + 2  # half-way convention: H = ny - 2
    # half-way wall planes at y=0.5 and y=ny-1.5 -> physical interface at
    # h = half - 0.5;  half = f*H + 0.5 places it exactly at fraction f.
    half = f * H + 0.5  # tanh centre in row units (float, not rounded)
    # Correct M mapping: nu_upper = M * nu_lower (cs^2 cancels).
    tau_upper = compute_tau_upper(TAU_LOWER, M)

    tag = f"M{M:g}_H{H}_f{f:g}"
    cell_out = os.path.join(out_dir, f"{tag}.json")

    rec = run_case(
        ny=ny,
        nx=NX,
        half=half,
        tau_lower=TAU_LOWER,
        tau_upper=tau_upper,
        G_x=G_X,
        steps=steps,
        G_12=G_12,
        u_eq=U_EQ,
        force_scheme=FORCE_SCHEME,
        rho_heavy=RHO_HEAVY,
        rho_light=RHO_LIGHT,
        interface_width=INTERFACE_WIDTH,
        mode="two_phase",
        wall_mode="mirror",  # neutral-wetting wall (no artificial SC wall force)
        sc_form="standard",
    )
    if rec.get("interrupted"):
        print(f"  {tag}: INTERRUPTED at step {rec['step']}", flush=True)
        return dict(tag=tag, M=M, H=H, f=f, interrupted=True, step=rec["step"])

    # --- Interface position (half-way convention) ---
    H_eff = float(ny - 2)
    y_offset = 0.5
    initial_fraction = (half - y_offset) / H_eff
    final_fraction = (rec["interface_crossing"] - y_offset) / H_eff
    interface_position_error = abs(final_fraction - f) / f
    flow_rate_drift = abs(final_fraction - initial_fraction)

    # --- Spurious current (S / u_max,mix) ---
    u_max_mix = rec["u_max_mix"]
    spurious_mix = rec["spurious_mix"]
    spurious_ratio = spurious_mix / u_max_mix if u_max_mix > 1e-30 else float("inf")

    # --- Flow rate vs analytic (closed-form two-layer solution) ---
    nu_lo = CS2 * (TAU_LOWER - 0.5)
    nu_up = CS2 * (tau_upper - 0.5)
    h_analytic = half - y_offset
    ana = layered_poiseuille(ny, h_analytic, G_X, nu_lo, nu_up, H=H_eff)
    Q_mix = rec["Q_mix"]
    Q_error = (Q_mix - ana["Q_total"]) / ana["Q_total"]

    # --- Interface velocity vs analytic (secondary, for the report) ---
    u_profile_mix = rec["u_profile_mix"]
    u_interface = _interp(u_profile_mix, half)
    u_interface_error = (u_interface - ana["u_interface"]) / ana["u_interface"]

    cell = dict(
        tag=tag,
        M=M,
        H=H,
        f=f,
        ny=ny,
        half=half,
        tau_lower=TAU_LOWER,
        tau_upper=tau_upper,
        nu_lower=nu_lo,
        nu_upper=nu_up,
        steps_total=rec["steps_total"],
        finite=rec["finite"],
        steady=rec["steady"],
        stratified=rec["stratified"],
        phi_contrast=rec["phi_contrast"],
        # Interface position
        initial_fraction=initial_fraction,
        final_fraction=final_fraction,
        interface_crossing=rec["interface_crossing"],
        interface_position_error=interface_position_error,
        # Flow rate (interface drift / advection)
        flow_rate_drift=flow_rate_drift,
        # Spurious current
        u_max_mix=u_max_mix,
        spurious_mix=spurious_mix,
        spurious_ratio=spurious_ratio,
        # Flow rate vs analytic
        Q_mix=Q_mix,
        Q_analytic=ana["Q_total"],
        Q_error=Q_error,
        # Interface velocity vs analytic
        u_interface=u_interface,
        u_interface_analytic=ana["u_interface"],
        u_interface_error=u_interface_error,
        # Runtime
        runtime=rec["runtime"],
    )

    os.makedirs(out_dir, exist_ok=True)
    with open(cell_out, "w") as fh:
        json.dump(cell, fh, indent=1)

    print(
        f"  {tag}: finite={rec['finite']} stratified={rec['stratified']} "
        f"ifc_frac={final_fraction:.4f} (target {f}) "
        f"err_ifc={interface_position_error * 100:.2f}% "
        f"drift={flow_rate_drift:.5f} "
        f"spurious={spurious_ratio:.5f} "
        f"Q_err={Q_error * 100:+.2f}% "
        f"u_ifc_err={u_interface_error * 100:+.2f}%",
        flush=True,
    )
    return cell


def _interp(profile: list[float], y: float) -> float:
    """Linear interpolation of a row-indexed profile at float position y."""
    j = int(y)
    if j < 0 or j >= len(profile) - 1:
        return profile[min(max(j, 0), len(profile) - 1)]
    t = y - j
    return profile[j] * (1.0 - t) + profile[j + 1] * t


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mcmp", choices=["mcmp"])
    ap.add_argument("--M", default="1,3,5", help="viscosity ratios, comma-separated")
    ap.add_argument("--H", default="32,64,96", help="channel heights, comma-separated")
    ap.add_argument(
        "--f", default="0.5,0.25", help="interface positions (fraction of H), comma-separated"
    )
    ap.add_argument("--steps", type=int, default=STEPS_DEFAULT)
    ap.add_argument("--out", default="runs/mcmp_poiseuille_analytic.json")
    ap.add_argument("--shard", type=int, default=0, help="shard index (0-based)")
    ap.add_argument("--nshards", type=int, default=1, help="total shards")
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0=auto)")
    args = ap.parse_args(argv)
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    M_list = _parse_list(args.M, float)
    H_list = _parse_list(args.H, int)
    f_list = _parse_list(args.f, float)

    out_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "cells")
    # Build the full cell list, then shard it
    all_cells = [(M, H, f) for M in M_list for H in H_list for f in f_list]
    if args.nshards > 1:
        all_cells = [c for i, c in enumerate(all_cells) if i % args.nshards == args.shard]
    cells = []
    total = len(all_cells)
    idx = 0
    for M, H, f in all_cells:
        idx += 1
        print(f"[{idx}/{total}] M={M:g} H={H} f={f:g}", flush=True)
        cell = run_cell(M, H, f, args.steps, out_dir)
        cells.append(cell)

    # --- Aggregate verdict (four anchor gates) ---
    all_finite = all(c.get("finite", False) for c in cells)
    all_stratified = all(c.get("stratified", False) for c in cells)
    max_ifc_err = max(c["interface_position_error"] for c in cells if not c.get("interrupted"))
    max_drift = max(c["flow_rate_drift"] for c in cells if not c.get("interrupted"))
    max_spurious = max(c["spurious_ratio"] for c in cells if not c.get("interrupted"))
    max_Q_err = max(abs(c["Q_error"]) for c in cells if not c.get("interrupted"))
    max_u_ifc_err = max(abs(c["u_interface_error"]) for c in cells if not c.get("interrupted"))

    # Gate 1: interface position <= 5% (rel_tol, primary)
    ifc_pass = max_ifc_err <= TOL_IFC
    # Gate 2: flow rate (interface advection) ~ zero: |drift| <= 0.05 * f
    #   (the strictest cell is f=0.25 -> bound 0.0125)
    flow_pass = all(
        c["flow_rate_drift"] <= TOL_IFC * c["f"] for c in cells if not c.get("interrupted")
    )
    # Gate 3: spurious current < 0.005 (absolute upper bound)
    spurious_pass = max_spurious < SPURIOUS_THRESH
    # Gate 4: flow rate vs analytic <= 10% (secondary)
    q_pass = max_Q_err <= TOL_Q
    verdict = (
        "PASS"
        if (all_finite and all_stratified and ifc_pass and flow_pass and spurious_pass and q_pass)
        else "FAIL"
    )

    record = dict(
        benchmark="LBM-MCMP-POISEUILLE-ANALYTIC",
        anchor="BENCH-LBM-MCMP-POISEUILLE-ANALYTIC",
        model=args.model,
        sweep=dict(M=M_list, H=H_list, f=f_list),
        steps=args.steps,
        cells=cells,
        aggregate=dict(
            all_finite=all_finite,
            all_stratified=all_stratified,
            max_interface_position_error=max_ifc_err,
            max_flow_rate_drift=max_drift,
            max_spurious_ratio=max_spurious,
            max_Q_error=max_Q_err,
            max_u_interface_error=max_u_ifc_err,
            ifc_pass=ifc_pass,
            flow_pass=flow_pass,
            spurious_pass=spurious_pass,
            q_pass=q_pass,
            verdict=verdict,
        ),
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(record, fh, indent=1)

    print("\n" + "=" * 70)
    print(f"VERDICT: {verdict}")
    print(f"  all_finite={all_finite}  all_stratified={all_stratified}")
    print(f"  max interface_position_error = {max_ifc_err * 100:.2f}% (tol {TOL_IFC * 100:.0f}%)")
    print(f"  max flow_rate_drift          = {max_drift:.5f}")
    print(f"  max spurious_ratio           = {max_spurious:.5f} (threshold {SPURIOUS_THRESH})")
    print(f"  max |Q_error|                = {max_Q_err * 100:.2f}% (tol {TOL_Q * 100:.0f}%)")
    print(f"  max |u_interface_error|      = {max_u_ifc_err * 100:.2f}%")
    print("=" * 70)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
