"""One-click reproducible runner for benchmark LBM-MCMP-POISEUILLE-SYM-PROFILE.

SC-MCMP (Shan-Chen multi-component, ``collide_sc_two_component``) two-layer
stratified Poiseuille flow with the interface placed *symmetrically* at
f = 0.5 of the effective channel height.  Matrix: M in {1, 3, 5} x H in
{32, 64} = 6 cells, 30000 steps each, D2Q9 BGK + Guo forcing, linear
pseudopotential psi = rho, mirror (neutral-wetting) walls, G_12 = -2.5.

This is the "restrict to the symmetric f=0.5 case" refinement suggested by
the m30524 R3 verdict (the f=0.25 off-centre interface drifts ~40% due to SC
advection).  The primary gate is the relative L2 error of the full mixture
velocity profile against the closed-form two-layer Poiseuille solution
(Huang, Krafcyk & Luo 2011, Eq. 15-18/28).  The spurious transverse current
is a *diagnostic only*: the SC-MCMP pseudopotential class carries an
intrinsic O(0.2-0.7 u_max) spurious current at flat interfaces (m30524 /
m32323), so it is reported but not gated.

Reuses the existing TensorLBM harness
``benchmarks/verified/mcmp_stratified_poiseuille/run_sweep.py`` (same
collision / streaming / bounce-back / Guo-force path) -- this benchmark does
not re-implement the solver, it only pins the sweep parameters and the
reference comparison.

Reference verification (step 0 of the benchmark protocol):
  * The closed-form two-layer Poiseuille solution is implemented in
    ``benchmarks/verified/mcmp_stratified_poiseuille/analytic.py``
    (``layered_reference`` + ``sample_profile``), self-tested against the
    ODE in each layer and the interface continuity conditions
    (``python -m benchmarks.verified.mcmp_stratified_poiseuille.analytic``).
  * Viscosity rule: the spec pins ``nu_lower = cs^2 (tau_lower - 1/2) = 1/6``
    and ``nu_upper = M * nu_lower`` -- the per-component ("component") rule.
    The M mapping is ``compute_tau_upper`` (``tau_upper = 1/2 + M (tau_lower
    - 1/2)``; cs^2 cancels -- the historical F05-harness bug multiplied by
    cs^2 and is pinned by tests/test_mcmp_poiseuille_f05_tau_upper.py).
  * Wall convention: half-way (H = ny - 2), calibrated by the in-repo
    wall_calibration control (``run_sweep.py --mode walls``; m30524 Sec. 2:
    0.03-0.21% in u_max, 0.06-0.30% in Q over ny=25/33/49).  The interface
    is placed at ``half = f*H + 0.5`` (float tanh centre) so its physical
    position is ``h = half - 0.5 = f*H`` in the half-way coordinates.
  * The reference profile is sampled at the lattice rows with the half-way
    offset (``y = j - 0.5``), matching the no-slip planes at y = 0.5 and
    y = ny - 1.5.

Gate (predeclared, from case.json):
  * velocity_profile_L2: max over the 6 cells of
    sqrt(sum_j (u_mix,j - u_ref,j)^2) / sqrt(sum_j u_ref,j^2) <= 0.05

Diagnostics (reported, not gated):
  * spurious_current_ratio = max|u_ymix| / max|u_xmix|
  * interface_position_error = |f_measured - 0.5| / 0.5

Usage::

    PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-SYM-PROFILE/run.py \
        --M 1,3,5 --H 32,64 --f 0.5 --out runs/mcmp_sym_profile.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    compute_tau_upper,
    layer_viscosities,
    layered_reference,
    sample_profile,
)
from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case  # noqa: E402

# Fixed case parameters (spec; identical to the verified m30524/m30877 setup)
G_X = 5e-05
G_12 = -2.5
U_EQ = "viscous"
FORCE_SCHEME = "guo"
WALL_MODE = "mirror"
SC_FORM = "standard"
RHO_HEAVY = 0.7
RHO_LIGHT = 0.3
TAU_LOWER = 1.0
INTERFACE_WIDTH = 3.0
NX = 4
STEPS_DEFAULT = 50000

# Predeclared gate (case.json)
TOL_L2 = 0.05


def _parse_list(s: str, cast=float) -> list:
    return [cast(x) for x in s.split(",") if x.strip()]


def run_cell(M: float, H: int, f: float, steps: int, out_dir: str) -> dict:
    """Run one (M, H, f) cell and score the profile-L2 gate + diagnostics."""
    ny = H + 2  # half-way convention: H = ny - 2
    half = f * H + 0.5  # float tanh centre (spec: half = f*H + 0.5)
    tau_upper = compute_tau_upper(TAU_LOWER, M)  # nu_upper = M * nu_lower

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
        wall_mode=WALL_MODE,
        sc_form=SC_FORM,
    )
    if rec.get("interrupted"):
        print(f"  {tag}: INTERRUPTED at step {rec['step']}", flush=True)
        return dict(tag=tag, M=M, H=H, f=f, interrupted=True, step=rec["step"])

    # --- Reference: closed-form two-layer Poiseuille, half-way convention ---
    H_eff = float(ny - 2)
    h = half - 0.5  # physical interface position in half-way coordinates
    nu_lo, nu_up = layer_viscosities(TAU_LOWER, tau_upper, RHO_HEAVY, RHO_LIGHT, rule="component")
    ana = layered_reference(ny, dict(H=H_eff, h=h, y_offset=0.5), G_X, nu_lo, nu_up)
    ref_prof = sample_profile(ana, 0.5, ny)

    # --- Gate: relative L2 error of the mixture velocity profile ---
    sim_prof = rec["u_profile_mix"]
    norm = math.sqrt(sum(v * v for v in ref_prof)) or 1e-300
    l2 = math.sqrt(sum((a - b) ** 2 for a, b in zip(sim_prof, ref_prof))) / norm
    l2_pass = l2 <= TOL_L2

    # --- Diagnostics (not gated) ---
    u_max_mix = rec["u_max_mix"]
    spurious_mix = rec["spurious_mix"]
    spurious_ratio = spurious_mix / u_max_mix if u_max_mix > 1e-30 else float("inf")
    final_fraction = (rec["interface_crossing"] - 0.5) / H_eff
    interface_position_error = abs(final_fraction - f) / f

    # Flow rate (secondary diagnostic, same reference)
    Q_error = (rec["Q_mix"] - ana["Q_total"]) / ana["Q_total"]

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
        # Gate
        l2_err=l2,
        l2_tol=TOL_L2,
        l2_pass=l2_pass,
        Q_mix=rec["Q_mix"],
        Q_analytic=ana["Q_total"],
        Q_error=Q_error,
        # Diagnostics
        u_max_mix=u_max_mix,
        spurious_mix=spurious_mix,
        spurious_ratio=spurious_ratio,
        interface_crossing=rec["interface_crossing"],
        interface_fraction=final_fraction,
        interface_position_error=interface_position_error,
        # Profiles for the report (zero hand-copy)
        u_profile_sim=sim_prof,
        u_profile_ref=ref_prof,
        alpha_profile=rec["alpha_profile"],
        history=[
            dict(step=h["step"], Q=h["Q1"] + h["Q2"], u_max=h["u_max"], spurious=h["spurious"])
            for h in rec["history"]
        ],
        runtime=rec["runtime"],
    )

    os.makedirs(out_dir, exist_ok=True)
    with open(cell_out, "w") as fh:
        json.dump(cell, fh, indent=1)

    print(
        f"  {tag}: finite={rec['finite']} steady={rec['steady']} "
        f"stratified={rec['stratified']} "
        f"L2={l2 * 100:.3f}% (tol {TOL_L2 * 100:.0f}%, {'PASS' if l2_pass else 'FAIL'}) "
        f"Q_err={Q_error * 100:+.2f}% "
        f"ifc_frac={final_fraction:.4f} (err {interface_position_error * 100:.2f}%) "
        f"spurious={spurious_ratio:.4f}",
        flush=True,
    )
    return cell


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", default="1,3,5", help="viscosity ratios, comma-separated")
    ap.add_argument("--H", default="32,64", help="channel heights (H = ny-2), comma-separated")
    ap.add_argument(
        "--f", default="0.5", help="interface positions (fraction of H), comma-separated"
    )
    ap.add_argument("--steps", type=int, default=STEPS_DEFAULT)
    ap.add_argument("--out", default="runs/mcmp_sym_profile.json")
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
    all_cells = [(M, H, f) for M in M_list for H in H_list for f in f_list]
    if args.nshards > 1:
        all_cells = [c for i, c in enumerate(all_cells) if i % args.nshards == args.shard]
    cells = []
    total = len(all_cells)
    for idx, (M, H, f) in enumerate(all_cells, start=1):
        print(f"[{idx}/{total}] M={M:g} H={H} f={f:g}", flush=True)
        cells.append(run_cell(M, H, f, args.steps, out_dir))

    done = [c for c in cells if not c.get("interrupted")]
    all_finite = all(c.get("finite", False) for c in done)
    all_stratified = all(c.get("stratified", False) for c in done)
    max_l2 = max((c["l2_err"] for c in done), default=float("nan"))
    verdict = "PASS" if (done and all_finite and all_stratified and max_l2 <= TOL_L2) else "FAIL"

    summary = dict(
        benchmark="LBM-MCMP-POISEUILLE-SYM-PROFILE",
        anchor="BENCH-LBM-MCMP-POISEUILLE-SYM-PROFILE",
        model="SC-MCMP (collide_sc_two_component)",
        gate="velocity_profile_L2",
        tol=TOL_L2,
        max_l2_err=max_l2,
        all_finite=all_finite,
        all_stratified=all_stratified,
        n_cells=len(done),
        n_interrupted=len(cells) - len(done),
        cells=cells,
        verdict=verdict,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(summary, fh, indent=1)

    print("=" * 70)
    print(
        f"max L2 error = {max_l2:.6f} (tol={TOL_L2})  finite={all_finite} "
        f"stratified={all_stratified}  cells={len(done)}/{len(cells)}"
    )
    print(f"Verdict: {verdict}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
