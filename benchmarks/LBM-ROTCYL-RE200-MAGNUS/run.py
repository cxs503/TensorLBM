#!/usr/bin/env python3
"""LBM-ROTCYL-RE200-MAGNUS — rotating cylinder at Re=200, Magnus lift.

Physics
-------
Two-dimensional incompressible flow past a circular cylinder that rotates
about its own axis with spin ratio ``alpha = Omega a / U`` (Re = 200,
laminar).  The rotating solid boundary injects tangential momentum through
the Ladd (1994) moving-wall bounce-back (``tensorlbm.rotating_cylinder``),
so the mean lift coefficient ``Cl`` is non-zero and grows with ``alpha``;
vortex shedding at ``alpha = 1`` turns into a steady flow at ``alpha = 2``
(shedding-suppression gate ``rms(Cl)/|mean(Cl)| < 0.05``).

Reference
---------
Mittal, S. & Kumar, B. (2003). "Flow past a rotating cylinder".
J. Fluid Mech. 476:303-334.  Re = 200 data points (registered in-repo at
``benchmarks/bench_accuracy.py:59-60``):
    ``Cl_mean(alpha=1) = 2.1``  (time-averaged, unsteady)
    ``Cl_mean(alpha=2) = 4.2``  (steady state)

Sign-convention note
--------------------
The in-repo ``RotatingCylinderConfig`` defines *positive* ``spin_ratio`` as
counter-clockwise rotation, which produces a *negative* (downward) ``Cl`` on
a +x free stream (the raw CCW-Magnus force; cf. ``docs/FLETTNER_ROTOR_SAIL_IN23_N03.md``
and ``tests/test_rotating_cylinder.py::test_magnus_lift_sign``).  The
Mittal & Kumar reference values are *positive* (upward) lift, i.e. the
clockwise-rotation branch.  To align the measured ``Cl`` with the reference
sign we therefore run with ``spin_ratio = -alpha`` (clockwise).  The
magnitude of the Magnus lift is unaffected by this choice (the flow is the
mirror image), and the shedding-suppression / two-grid-span gates are
sign-independent.

Implementation (library primitives only)
----------------------------------------
``run_rotating_cylinder`` (``tensorlbm.rotating_cylinder``) — the canonical
in-repo rotating-solid-boundary runner: MRT collision (``tau < 0.60``),
``stream``, Ladd momentum-exchange force (``compute_obstacle_forces``),
simple-channel inlet/outlet + top/bottom walls, then the moving-wall
bounce-back on the rotating cylinder surface.  This runner writes a
per-step ``forces.csv`` (``step, cd, cl``); the benchmark post-processes it
for the post-warmup window statistics.

Usage
-----
    PYTHONPATH=src python3 benchmarks/LBM-ROTCYL-RE200-MAGNUS/run.py \
        --re 200 --alpha 1,2 --radius 16,12 --u-in 0.05 --steps 26000 \
        --warmup 6000 --out runs/LBM-ROTCYL-RE200-MAGNUS/results.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from tensorlbm import (
    RotatingCylinderConfig,
    run_rotating_cylinder,
)


def run_case(
    *,
    alpha: float,
    radius: float,
    nx: int,
    ny: int,
    u_in: float,
    re: float,
    steps: int,
    warmup: int,
    threads: int,
    out_dir: Path,
) -> dict:
    """Run one (alpha, radius) case and return the post-warmup statistics.

    ``spin_ratio = -alpha`` (clockwise) so the measured ``Cl`` is positive,
    matching the Mittal & Kumar reference sign (see module docstring).
    """
    torch.set_num_threads(threads)
    diameter = 2.0 * radius
    nu = u_in * diameter / re
    tau = 3.0 * nu + 0.5

    cfg = (
        RotatingCylinderConfig(
            nx=nx,
            ny=ny,
            u_in=u_in,
            re=re,
            radius=radius,
            spin_ratio=-alpha,  # clockwise -> positive (upward) lift
            n_steps=steps,
            output_interval=max(1000, steps // 20),
            output_root=out_dir / "sim",
            run_name=f"alpha{alpha:g}_r{radius:g}",
            overwrite=True,
            device="cpu",
        )
    )
    t0 = time.perf_counter()
    run_dir = run_rotating_cylinder(cfg)
    elapsed = time.perf_counter() - t0

    # forces.csv: one row per step (1..n_steps), columns [step, cd, cl]
    forces = np.loadtxt(run_dir / "forces.csv", delimiter=",", skiprows=1)
    steps_arr = forces[:, 0].astype(int)
    cd = forces[:, 1]
    cl = forces[:, 2]

    # post-warmup window: rows [warmup : steps]  (0-indexed; row s-1 = step s)
    w0 = int(warmup)
    w1 = int(steps)
    assert len(cl) >= w1, "forces.csv shorter than expected"
    cl_win = cl[w0:w1]
    cd_win = cd[w0:w1]

    cl_mean = float(cl_win.mean())
    cd_mean = float(cd_win.mean())
    # rms of the *fluctuation* (Cl - Cl_mean), i.e. the unsteady amplitude
    cl_rms_fluct = float(np.sqrt(np.mean((cl_win - cl_mean) ** 2)))
    ratio = cl_rms_fluct / abs(cl_mean) if abs(cl_mean) > 1e-12 else float("nan")

    # drift: first vs second half of the window (convergence diagnostic)
    half = w0 + (w1 - w0) // 2
    cl_drift = (
        100.0 * abs(cl[half:w1].mean() - cl[w0:half].mean()) / abs(cl_mean)
        if (w1 - w0) > 10
        else float("nan")
    )

    return {
        "alpha": alpha,
        "radius": radius,
        "D": diameter,
        "nx": nx,
        "ny": ny,
        "blockage": diameter / ny,
        "Re": re,
        "u_in": u_in,
        "nu": nu,
        "tau": round(tau, 6),
        "collision": "MRT" if tau < 0.60 else "BGK",
        "spin_ratio_used": -alpha,
        "steps": steps,
        "warmup": w0,
        "window_steps": w1 - w0,
        "cl_mean": round(cl_mean, 6),
        "cd_mean": round(cd_mean, 6),
        "cl_rms_fluct": round(cl_rms_fluct, 6),
        "rms_over_mean": round(ratio, 6),
        "cl_drift_pct": round(cl_drift, 4) if math.isfinite(cl_drift) else None,
        "elapsed_s": round(elapsed, 1),
        "run_dir": str(run_dir),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description="Rotating cylinder Re=200, Magnus lift (Mittal & Kumar 2003)"
    )
    ap.add_argument("--case", default=str(Path(__file__).resolve().parent / "case.json"))
    ap.add_argument("--out", default="runs/LBM-ROTCYL-RE200-MAGNUS/results.json")
    ap.add_argument("--re", type=float, default=200.0)
    ap.add_argument("--alpha", default="1,2", help="comma-separated spin ratios (magnitude)")
    ap.add_argument("--radius", default="16,12", help="comma-separated cylinder radii (lattice)")
    ap.add_argument("--u-in", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=26000)
    ap.add_argument("--warmup", type=int, default=6000)
    ap.add_argument("--nx", type=int, default=600)
    ap.add_argument("--ny", type=int, default=180)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument(
        "--collision",
        default="mrt",
        choices=["mrt", "bgk"],
        help="accepted for spec compatibility; the runner auto-selects "
        "MRT for tau<0.60 (both tiers here) and BGK otherwise",
    )
    args = ap.parse_args(argv)

    alphas = [float(a) for a in args.alpha.split(",")]
    radii = [float(r) for r in args.radius.split(",")]

    out_path = Path(args.out)
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for alpha in alphas:
        for radius in radii:
            res = run_case(
                alpha=alpha,
                radius=radius,
                nx=args.nx,
                ny=args.ny,
                u_in=args.u_in,
                re=args.re,
                steps=args.steps,
                warmup=args.warmup,
                threads=args.threads,
                out_dir=out_dir,
            )
            results.append(res)
            print(json.dumps(res), flush=True)

    # ---- reference comparison (scored refs only) ----
    case = json.loads(Path(args.case).read_text())
    refs = {r["quantity"]: r for r in case["ref"]}
    tol = float(case["tolerance"]["rel_tol"])

    # group by alpha, fine tier (largest D) as the primary comparison
    by_alpha: dict[float, list[dict]] = {}
    for r in results:
        by_alpha.setdefault(r["alpha"], []).append(r)

    verdict_ref = {}
    verdict_got = {}
    verdict_err = {}
    verdict_pass = {}
    for alpha in sorted(by_alpha):
        runs = sorted(by_alpha[alpha], key=lambda r: -r["D"])
        fine = runs[0]  # largest D (fine tier)
        coarse = runs[1] if len(runs) > 1 else None
        qty = f"Cl_mean_alpha{alpha:g}"
        ref_val = float(refs[qty]["value"])
        got = fine["cl_mean"]
        err = abs(got - ref_val) / abs(ref_val)
        span = (
            abs(fine["cl_mean"] - coarse["cl_mean"]) / abs(fine["cl_mean"])
            if coarse is not None
            else float("nan")
        )
        verdict_ref[qty] = ref_val
        verdict_got[qty] = got
        verdict_err[qty] = round(err, 6)
        verdict_pass[qty] = bool(err <= tol)
        # gates
        gate_steady = bool(fine["rms_over_mean"] < 0.05) if alpha >= 2 else None
        gate_shed = bool(fine["rms_over_mean"] > 0.05) if alpha < 2 else None
        verdict_pass[f"gate_steady_alpha{alpha:g}"] = (
            gate_steady if gate_steady is not None else gate_shed
        )
        verdict_pass[f"two_grid_span_alpha{alpha:g}"] = bool(span < 0.05)

    overall = all(verdict_pass.values())
    verdict = {
        "mission_id": 32190,
        "round": 1,
        "verdict": "PASS" if overall else "FAIL",
        "ref": verdict_ref,
        "got": {k: verdict_got[k] for k in verdict_got},
        "rel_error": verdict_err,
        "tolerance": {"rel_tol": tol, "quantity": "Cl_mean"},
        "gates": {
            "two_grid_span_pct": {
                f"alpha{a:g}": round(
                    abs(
                        sorted(by_alpha[a], key=lambda r: -r["D"])[0]["cl_mean"]
                        - sorted(by_alpha[a], key=lambda r: -r["D"])[1]["cl_mean"]
                    )
                    / abs(sorted(by_alpha[a], key=lambda r: -r["D"])[0]["cl_mean"])
                    * 100,
                    3,
                )
                for a in by_alpha
                if len(by_alpha[a]) > 1
            },
            "rms_over_mean": {
                f"alpha{a:g}": sorted(by_alpha[a], key=lambda r: -r["D"])[0][
                    "rms_over_mean"
                ]
                for a in by_alpha
            },
        },
        "repro_cmd": (
            f"PYTHONPATH=src python3 benchmarks/LBM-ROTCYL-RE200-MAGNUS/run.py "
            f"--re {args.re:g} --alpha {args.alpha} --radius {args.radius} "
            f"--u-in {args.u_in:g} --steps {args.steps} --warmup {args.warmup} "
            f"--nx {args.nx} --ny {args.ny} --threads {args.threads} "
            f"--out {args.out}"
        ),
        "artifacts": [str(out_path), *[r["run_dir"] for r in results]],
        "notes": (
            "Sign convention: ran with spin_ratio = -alpha (clockwise) so the "
            "measured Cl is positive, matching the Mittal & Kumar reference sign "
            "(the in-repo rotating_cylinder.py defines positive spin_ratio as CCW "
            "-> negative Cl; cf. docs/FLETTNER_ROTOR_SAIL_IN23_N03.md). "
            "Magnitude comparison is unaffected."
        ),
    }
    out_path.write_text(json.dumps(verdict, indent=2))
    print(json.dumps(verdict, indent=2), flush=True)


if __name__ == "__main__":
    main()
