#!/usr/bin/env python3
"""Run LBM-BACKWARD-STEP-ARMALY (2D backward-facing step, Re=800) and compute x_r/H.

Caliber (Armaly, Durst, Pereira & Schonung 1983, JFM 127:473-496)
------------------------------------------------------------------
The benchmark reference value ``x_r/H = 6.3`` is the *measured* reattachment
length of Armaly et al. at ``Re = 800`` (Fig. 12), expressed in units of the
**downstream channel height** ``H = h_in + s`` (6.3 * H = 12.24 * s with the
Armaly expansion ratio 10.1/5.2 = 1.9423; the 2D numerical cluster Gartling /
Gresho / Keskar-Lyn / Grigoriev-Dargush at ER=2 gives 12.18-12.20 * s =
6.09-6.10 * H).  Armaly's experiment uses

* expansion ratio ``H_down / h_in = 10.1 mm / 5.2 mm = 1.9423`` (kept as the
  lattice ratio ``h_in : s = 52 : 49``),
* a fully developed (parabolic) inlet profile,
* ``Re = u_bar * D_h / nu`` with ``D_h = 2 * h_in`` (hydraulic diameter of the
  inlet channel).

The earlier round of this case ignored all three (uniform inlet, ER=1.25,
Re = u * s / nu = 800 -> tau = 0.5002 on a 6-cell step height), which made the
run both physically off-caliber and numerically unstable.  This driver delegates
the whole simulation to :func:`tensorlbm.bfs_armaly.run_armaly_case` (the single
source of truth for this benchmark) with the BGK collision required by the case
specification and a time-averaged wall-shear caliper for ``x_r/H``.

Geometry mapping
----------------
``--ny`` fixes the downstream channel height ``H_down = ny - 2`` fluid rows; the
lattice step height balances the Armaly ratio: ``h_in = round(H_down * 52/101)``,
``s = H_down - h_in``.  ``--nx`` is the total domain length; the upstream channel
is ``4 * h_in`` cells long, the rest is the downstream channel.  At Re=800 the
2D reattachment length is ~12 step heights, so the domain must leave at least
~25 step heights downstream of the step; shorter domains are rejected.

Outputs
-------
``<out>/result.json``  – summary with ``x_r_H`` (= x1_over_s), convergence and
                         mass-flux diagnostics, and the full library result.
The same summary is also copied to
``benchmarks/LBM-BACKWARD-STEP-ARMALY/results/<grid_tag>.json`` so the artefact
stays inside the git-tracked tree (``runs/`` is git-ignored and is dropped from
compute payloads).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.bfs_armaly import ArmalyConfig, run_armaly_case  # noqa: E402

#: Armaly 1983 lattice ratio h_in : s = 52 : 49 (H_down/h_in = 1.9423)
_RATIO_NUM, _RATIO_DEN = 52, 101


def grid_from_args(nx: int, ny: int) -> tuple[int, int, int]:
    """Return ``(hi, s, x_step)`` for the Armaly ratio on an ``nx x ny`` grid."""
    fluid_h = ny - 2
    if fluid_h < 6:
        raise SystemExit(f"ny={ny} too small: need at least 6 fluid rows")
    hi = max(2, int(round(fluid_h * _RATIO_NUM / _RATIO_DEN)))
    s = fluid_h - hi
    x_step = 4 * hi
    return hi, s, x_step


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run BFS benchmark and compute x_r/H")
    ap.add_argument("--nx", type=int, required=True)
    ap.add_argument("--ny", type=int, required=True)
    ap.add_argument("--Re", type=float, default=800.0)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--u-in", type=float, default=0.1, help="mean inlet velocity u_bar")
    ap.add_argument("--collision", default="bgk", choices=["bgk", "trt"])
    ap.add_argument(
        "--sponge-width-h",
        type=float,
        default=3.0,
        help="sponge width in outlet heights (default 3.0; the "
        "reattachment point must stay upstream of the sponge)",
    )
    ap.add_argument(
        "--avg-from", type=float, default=0.5, help="start fraction of the time-averaging window"
    )
    ap.add_argument("--steady-tol", type=float, default=5e-3)
    ap.add_argument(
        "--checkpoint-every",
        type=int,
        default=None,
        help="save/restore state every N steps so an interrupted "
        "run resumes (default: max(1000, steps//12); 0 disables)",
    )
    ap.add_argument("--tag", default="")
    ap.add_argument(
        "--threads",
        type=int,
        default=8,
        help="torch/OMP worker threads (default 8; set to the cores "
        "requested from the scheduler -- the host default "
        "oversubscribes the node when several jobs run together)",
    )
    args = ap.parse_args(argv)
    import torch  # noqa: PLC0415

    torch.set_num_threads(max(1, args.threads))

    hi, s, x_step = grid_from_args(args.nx, args.ny)
    H_down = hi + s
    downstream = args.nx - x_step
    # Geometry gate: the reattachment point at Re=800 sits at ~12.2 step heights
    # (Armaly 1983 Fig. 12: x_r/H_down = 6.3 -> 6.3 * 1.9423 = 12.24 s), and the
    # 3H = 6s sponge must start *downstream* of it so the measurement region is
    # unaffected.  1.5 s of extra margin is required as well.
    sponge_s = args.sponge_width_h * H_down / float(s)
    min_downstream_s = 12.5 + sponge_s + 1.5
    if downstream < min_downstream_s * s:
        raise SystemExit(
            f"nx={args.nx} leaves only {downstream / s:.1f} step heights downstream "
            f"of the step; require >= {min_downstream_s:.1f} s (reattachment 12.5 s + "
            f"sponge {sponge_s:.1f} s + 1.5 s margin) -> nx >= "
            f"{x_step + int(math.ceil(min_downstream_s * s))} for ny={args.ny}"
        )

    ckpt_every = (
        max(1000, args.steps // 12) if args.checkpoint_every is None else args.checkpoint_every
    )
    cfg = ArmalyConfig(
        re=args.Re,
        hi=hi,
        s=s,
        u_bar=args.u_in,
        l_over_h=downstream / float(H_down),
        up_over_hi=4.0,
        n_steps=args.steps,
        avg_from=args.avg_from,
        avg_stride=100,
        check_interval=max(1000, args.steps // 15),
        steady_tol=args.steady_tol,
        collision=args.collision,
        sponge_width_h=args.sponge_width_h,
        checkpoint_every=ckpt_every,
        tag=args.tag or f"bstep_re{int(round(args.Re))}_{args.nx}x{args.ny}",
    )

    print(
        f"Geometry: nx={args.nx} ny={args.ny} hi={hi} s={s} H_down={H_down} "
        f"ER={cfg.expansion_ratio:.4f} x_step={x_step} downstream={downstream} cells"
    )
    print(
        f"Physics: Re={args.Re} (Re=u_bar*2*h_in/nu) u_bar={args.u_in} "
        f"nu={cfg.nu:.5g} tau={cfg.tau:.5f} Mach={cfg.derived()['mach_inlet']:.3f} "
        f"collision={args.collision}"
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = run_armaly_case(cfg, out_dir=out_dir)
    res = out["result"]

    x_r_h = res["x1_over_s"]
    summary = {
        "x_r_H": x_r_h,
        "x_r_over_s": x_r_h,
        "x_r_over_H_down": res["x1_over_s"] * s / float(H_down)
        if res.get("x1_over_s") is not None
        else None,
        "x_r_reverse_extent": res.get("x1_over_s_reverse_extent"),
        "Re": args.Re,
        "Re_basis": "Re = u_bar * D_h / nu, D_h = 2 * h_in (Armaly 1983)",
        "expansion_ratio": cfg.expansion_ratio,
        "hi": hi,
        "s": s,
        "x_step": x_step,
        "nx": args.nx,
        "ny": args.ny,
        "grid": f"{args.nx}x{args.ny}",
        "steps": res.get("steps_run"),
        "steady_at_step": res.get("steady_at_step"),
        "n_averaged_samples": res.get("n_averaged_samples"),
        "average_window_steps": res.get("average_window_steps"),
        "mass_flux_rel_error": res.get("mass_flux_rel_error"),
        "tau": cfg.tau,
        "nu": cfg.nu,
        "u_bar": args.u_in,
        "collision": args.collision,
        "convergence_history": out.get("convergence_history", []),
        "library_result": out,
        "metadata_file": str(out_dir / "result.json"),
    }
    (out_dir / "result.json").write_text(json.dumps(summary, indent=2, default=str))

    # tracked copy so the result survives compute-payload harvesting
    results_dir = HERE / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    tag = f"re{int(round(args.Re))}_{args.nx}x{args.ny}"
    tracked = results_dir / f"{tag}.json"
    tracked.write_text(json.dumps(summary, indent=2, default=str))
    print(f"Result saved to {out_dir / 'result.json'} and {tracked}")

    if x_r_h is None or not np.isfinite(x_r_h):
        print("Failed to find a finite reattachment length.")
        return 1
    print(
        f"Reattachment length x_r/H = {x_r_h:.4f} (reverse extent "
        f"{summary['x_r_reverse_extent']:.4f}, mass flux err "
        f"{summary['mass_flux_rel_error']:.2e})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
