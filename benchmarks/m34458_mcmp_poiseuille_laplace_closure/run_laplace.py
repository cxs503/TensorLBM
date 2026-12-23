"""Young-Laplace static-droplet calibration — SC-MCMP two-component model.

Closure runner for ``FEAT-LBM-VERIFY-BENCH`` (Young-Laplace >= 3 sigma,
error < 5%) and ``GAP-LBM-MCMP-POISEUILLE`` criterion ③ (spurious-current
baseline table).  The droplet is the two-component Shan-Chen (SC-MCMP)
pseudopotential model (:func:`tensorlbm.mcmp_verification.simulate_static_droplet`
+ :func:`measure_laplace`), the same path the ``CASE-MCMP-LAPLACE`` case pool
scored.

The protocol (pre-registered in ``docs/CASE-MCMP-LAPLAPE.md``, not tuned after
the numbers were seen):

1. for each ``G_12`` (>= 3 levels) a large droplet fixes the coexistence
   densities (``estimate_coexistence``, planar geometry — curvature free);
2. for each radius of ``radii`` a droplet is initialised with those densities
   and relaxed until ``|u|_max`` plateaus;
3. ``sigma_i = Delta p_i R_i / (dims - 1)`` is measured per case (``dims=2``:
   a 2-D circular droplet obeys ``Delta p = sigma / R``);
4. a least-squares line ``Delta p = a (1/R) + b`` is fitted across the radius
   series; ``sigma_fit = a``;
5. **error metric**: ``err_i = |sigma_i - sigma_fit| / sigma_fit`` — the
   Laplace law is satisfied when the measured surface tension does not depend
   on the droplet radius.  ``PASS`` requires ``max_i err_i < 5%`` *and* all
   guardrails clean *and* ``|b|/a < 0.2``.

The spurious-current baseline (``S = |u|_max`` of the droplet at rest) is
reported per (grid x coupling) row so the ``网格 x sigma`` table is assembled
with zero hand-copying.

Usage::

    PYTHONPATH=src python benchmarks/m34458_mcmp_poiseuille_laplace_closure/run_laplace.py \
        --out artifacts/laplace.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tensorlbm.mcmp_verification import (  # noqa: E402
    young_laplace_calibration,
    spurious_current_benchmark,
)

torch.set_grad_enabled(False)

# ---------------------------------------------------------------------------
# Default configuration (SC-MCMP two-component model)
# ---------------------------------------------------------------------------
# The coupling window is the library's own guardrail map: G_12=-2.2 dissolves,
# G_12=-2.3 inverts, |G_12| >= 3.5 diverges (docs/CASE-MCMP-LAPLACE.md §3).
# The three levels used here are the same as the verified CASE-MCMP-LAPLACE
# case pool: -2.500, -2.750, -3.000.
DEFAULT = dict(
    G_values=[-2.500, -2.750, -3.000],
    radii=[12.0, 16.0, 20.0, 24.0],
    n=96,
    steps=8000,
    coexist_steps=8000,
    threshold=0.05,
    geometry="planar",
    dims=2,
)

#: spurious-current baseline table: (grid n, coupling G_12, radius)
SPURIOUS_ROWS = [
    dict(n=64, G_12=-2.500, radius=12.0),
    dict(n=64, G_12=-2.750, radius=12.0),
    dict(n=64, G_12=-3.000, radius=12.0),
    dict(n=96, G_12=-2.500, radius=16.0),
    dict(n=96, G_12=-2.750, radius=16.0),
    dict(n=96, G_12=-3.000, radius=16.0),
    dict(n=128, G_12=-2.500, radius=20.0),
    dict(n=128, G_12=-2.750, radius=20.0),
    dict(n=128, G_12=-3.000, radius=20.0),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/laplace.json")
    ap.add_argument("--n", type=int, default=DEFAULT["n"])
    ap.add_argument("--steps", type=int, default=DEFAULT["steps"])
    ap.add_argument("--coexist-steps", type=int, default=DEFAULT["coexist_steps"])
    ap.add_argument("--G", type=float, nargs="+", default=DEFAULT["G_values"])
    ap.add_argument("--radii", type=float, nargs="+", default=DEFAULT["radii"])
    ap.add_argument("--spurious-only", action="store_true",
                    help="run only the spurious-current baseline table")
    args = ap.parse_args(argv)

    if args.spurious_only:
        rec = spurious_current_benchmark(
            SPURIOUS_ROWS, steps=args.steps, n=args.n
        )
    else:
        rec = young_laplace_calibration(
            list(args.G),
            list(args.radii),
            n=args.n,
            steps=args.steps,
            coexist_steps=args.coexist_steps,
            threshold=DEFAULT["threshold"],
            geometry=DEFAULT["geometry"],
            dims=DEFAULT["dims"],
        )
        # append the spurious-current baseline table
        rec["spurious_baseline"] = spurious_current_benchmark(
            SPURIOUS_ROWS, steps=args.steps
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(rec, fh, indent=1)

    if not args.spurious_only:
        print("\n" + "=" * 70)
        print(f"Young-Laplace calibration: n={args.n}, G={list(args.G)}, "
              f"radii={list(args.radii)}")
        for lvl in rec["levels"]:
            print(f"  G_12={lvl['G_12']:.3f}  sigma_fit={lvl['sigma_fit']:.6f}  "
                  f"max_err={lvl['max_rel_err']:.4f}  pass={lvl['pass']}")
        print(f"overall pass={rec['pass']}")
        print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
