"""One-click reproducible runner for benchmark LBM-MCMP-POISEUILLE.

Reuses the existing TensorLBM harness
``benchmarks/verified/mcmp_stratified_poiseuille/run_sweep.py`` (same
collision / streaming / bounce-back / Guo-force path) -- this benchmark does
not re-implement the solver, it only pins the sweep parameters and the
reference comparison.

Reference verification (step 0 of the benchmark protocol):
  * The design references (interface_position = 0.5, flow_rate = 0.0,
    spurious_current U_max = 0.005) come from Huang, Krafcyk, Luo (2011),
    Phys. Rev. E 84, 026707, Eq. 15-18 (two-layer Poiseuille analytic
    solution) and the stability analysis.
  * The repo's own wall-calibration control experiment
    (``run_sweep.py --mode walls``; REPORT.md sec.2,
    docs/MCMP_STRATIFIED_POISEUILLE_SPEC.md sec.13 C1) measured that the
    post-streaming bounce-back path places the no-slip planes at the
    *half-way* position (H = ny-2).  The interface position is therefore
    reported in the half-way convention (h = interface_crossing - 0.5,
    H = ny - 2).
  * The spurious current is measured as S/u_max,mix = max|u_y,mix| /
    max|u_x,mix| (spec doc sec.4 criterion 3), threshold 0.005.

R2 solver/case corrections (this round, m30524):
  * ``wall_mode="mirror"`` (neutral-wetting wall) instead of ``"dry"``.  The
    dry SC wall (``wall_psi=0``) contributes an O(|G_12| rho^2) artificial
    force on the first fluid row that wets the wall, drags the interface and
    drives a persistent transverse (spurious) current (see
    ``_mirror_wall_fill`` in ``tensorlbm/multiphase.py``).  The mirror fill is
    the physically neutral choice for a channel whose analytic reference
    assumes no wetting preference, and it is what the verified 2LAYER
    benchmark (``benchmarks/verified/mcmp_stratified_poiseuille``) used for
    its acceptance cells.
  * ``G_12 = -2.5`` (the spec value) instead of the R1 ``-1.5``.  The weaker
    coupling does not hold the interface against the body force: with
    ``G_12=-1.5`` the interface collapses (``phi_contrast`` drops below 0.5)
    even with the mirror wall.  ``-2.5`` is the value of the verified 2LAYER
    benchmark and keeps the interface stratified across the full sweep.
  * ``half = f*H + 0.5`` (float tanh centre) instead of
    ``int(round(f*H + 0.5))``.  In the half-way wall convention the physical
    interface position is ``h = half - 0.5``, so ``half = f*H + 0.5`` places
    the interface exactly at the target fraction ``f`` of the effective
    height ``H = ny-2`` (the integer-rounded form was off by ``0.5/H``, which
    alone is >5% of ``f=0.25`` at ``H=32``).

Usage::

    PYTHONPATH=src python benchmarks/LBM-MCMP-POISEUILLE/run.py \
        --model mcmp --M 1,3,5 --H 32,64,96 --f 0.5,0.25 \
        --out runs/mcmp_poiseuille_sweep.json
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
    layer_viscosities,
    layered_poiseuille,
)
from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import run_case  # noqa: E402

torch.set_grad_enabled(False)

# Fixed case parameters (same as the verified 2LAYER benchmark)
G_X = 5e-05
# G_12: SC coupling constant.  -2.5 is the spec value and the value of the
# verified 2LAYER benchmark; it keeps the interface stratified across the
# full H=32/64/96 sweep.  (R1 tried -1.5 to shrink the spurious current, but
# that coupling is too weak: the interface collapses even with the mirror
# wall.)
G_12 = -2.5
U_EQ = "viscous"
FORCE_SCHEME = "guo"
RHO_HEAVY = 0.7
RHO_LIGHT = 0.3
TAU_LOWER = 1.0
INTERFACE_WIDTH = 3.0
NX = 4
STEPS_DEFAULT = 30000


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
    tau_upper = 0.5 + M * CS2 * (TAU_LOWER - 0.5)  # nu_upper = M * nu_lower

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

    # --- Flow rate vs analytic (secondary, for completeness) ---
    nu_lo, nu_up = layer_viscosities(TAU_LOWER, tau_upper, RHO_HEAVY, RHO_LIGHT, "component")
    h_analytic = half - y_offset
    ana = layered_poiseuille(ny, h_analytic, G_X, nu_lo, nu_up, H=H_eff)
    Q_mix = rec["Q_mix"]
    Q_error = (Q_mix - ana["Q_total"]) / ana["Q_total"]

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
        # Flow rate (interface drift)
        flow_rate_drift=flow_rate_drift,
        # Spurious current
        u_max_mix=u_max_mix,
        spurious_mix=spurious_mix,
        spurious_ratio=spurious_ratio,
        # Flow rate vs analytic
        Q_mix=Q_mix,
        Q_analytic=ana["Q_total"],
        Q_error=Q_error,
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
        f"Q_err={Q_error * 100:+.2f}%",
        flush=True,
    )
    return cell


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mcmp", choices=["mcmp"])
    ap.add_argument("--M", default="1,3,5", help="viscosity ratios, comma-separated")
    ap.add_argument("--H", default="32,64,96", help="channel heights, comma-separated")
    ap.add_argument(
        "--f", default="0.5,0.25", help="interface positions (fraction of H), comma-separated"
    )
    ap.add_argument("--steps", type=int, default=STEPS_DEFAULT)
    ap.add_argument("--out", default="runs/mcmp_poiseuille_sweep.json")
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

    # --- Aggregate verdict ---
    tol = 0.05
    all_finite = all(c.get("finite", False) for c in cells)
    all_stratified = all(c.get("stratified", False) for c in cells)
    max_ifc_err = max(c["interface_position_error"] for c in cells if not c.get("interrupted"))
    max_drift = max(c["flow_rate_drift"] for c in cells if not c.get("interrupted"))
    max_spurious = max(c["spurious_ratio"] for c in cells if not c.get("interrupted"))
    max_Q_err = max(abs(c["Q_error"]) for c in cells if not c.get("interrupted"))

    # Gate: interface position error <= tol for all cells
    ifc_pass = max_ifc_err <= tol
    # Secondary: spurious current < 0.005
    spurious_pass = max_spurious < 0.005
    # Secondary: flow rate drift ~ 0 (no hard threshold in spec; report only)
    verdict = "PASS" if (all_finite and all_stratified and ifc_pass) else "FAIL"

    record = dict(
        benchmark="LBM-MCMP-POISEUILLE",
        anchor="BENCH-LBM-MCMP-POISEUILLE",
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
            ifc_pass=ifc_pass,
            spurious_pass=spurious_pass,
            verdict=verdict,
        ),
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(record, fh, indent=1)

    print("\n" + "=" * 70)
    print(f"VERDICT: {verdict}")
    print(f"  all_finite={all_finite}  all_stratified={all_stratified}")
    print(f"  max interface_position_error = {max_ifc_err * 100:.2f}% (tol {tol * 100:.0f}%)")
    print(f"  max flow_rate_drift          = {max_drift:.5f}")
    print(f"  max spurious_ratio           = {max_spurious:.5f} (threshold 0.005)")
    print(f"  max |Q_error|                = {max_Q_err * 100:.2f}%")
    print("=" * 70)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
