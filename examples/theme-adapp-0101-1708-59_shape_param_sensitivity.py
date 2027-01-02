#!/usr/bin/env python3
"""AD gradient sensitivity ranking for the SUBOFF shape-optimization geometry parameters.

Task: theme-adapp-0101-1708-59 (AD_APP T09).

Small-scale (L=12, D3Q19, fp64, <=40 steps) AD gradients of the windowed drag
objective w.r.t. the hull geometry multipliers exposed by
:mod:`tensorlbm.suboff_shape_opt`, cross-checked against central finite
differences.  The script writes a ranking table (parameter, baseline value,
AD gradient, FD gradient, relative error, dimensionless score, rank) to JSON
with zero hand-copied numbers, so the table answers "which parameters are most
worth optimizing" before the full-scale (L=120) geometry-optimization run.

Run from the repository root:

    PYTHONPATH=src python3 examples/theme-adapp-0101-1708-59_shape_param_sensitivity.py \
        --out docs/evidence/theme-adapp-0101-1708-59/sensitivity.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import tensorlbm.suboff_shape_opt as sopt  # noqa: E402

HULL_PARAMS = tuple(
    sopt.HULL_PARAMS
)  # ('r_over_l', 'l_over_d_mult', 'nose_len_mult', 'stern_len_mult')


def run_sensitivity(
    *,
    L: float = 12.0,
    n_steps: int = 40,
    params: tuple[str, ...] = HULL_PARAMS,
    h_rel: float = 1e-3,
    ref: dict[str, float] | None = None,
) -> dict:
    """AD vs central-FD gradient sensitivity of the drag objective w.r.t. *params*.

    Single rank, in-process, fp64.  Returns a dict with the per-parameter
    table and a machine-checkable verdict.
    """
    cfg = sopt.SuboffAdConfig(L=L, n_steps=n_steps, dtype="float64", device="cpu")
    nz = int(cfg.grid.nz)
    plan = sopt.ShardPlan(rank=0, world_size=1, z0=0, nzl=nz)
    ref = dict(ref or {"S_ref": 1.0, "V0": 1.0, "lam": 0.0})

    t0 = time.perf_counter()
    out_ad = sopt._objective(
        cfg,
        plan,
        None,
        "float64",
        theta=None,
        f0=None,
        n_steps=n_steps,
        ref=ref,
        want_grad=True,
    )
    ad_s = time.perf_counter() - t0
    base = {n: float(out_ad["theta"][n]) for n in params}
    ad_grad = {n: float(out_ad["grads"][n]) for n in params}
    j0 = float(out_ad["J"])

    rows = []
    for n in params:
        h = h_rel * max(abs(base[n]), 1e-9)
        tp = dict(base)
        tp[n] = base[n] + h
        tm = dict(base)
        tm[n] = base[n] - h
        t1 = time.perf_counter()
        jp = sopt._objective(
            cfg, plan, None, "float64", theta=tp, f0=None, n_steps=n_steps, ref=ref, want_grad=False
        )
        jm = sopt._objective(
            cfg, plan, None, "float64", theta=tm, f0=None, n_steps=n_steps, ref=ref, want_grad=False
        )
        fd_s = time.perf_counter() - t1
        fd_grad = (float(jp["J"]) - float(jm["J"])) / (2.0 * h)
        a, f = ad_grad[n], fd_grad
        rel_err = abs(a - f) / max(abs(a), abs(f), 1e-300)
        rows.append(
            {
                "param": n,
                "base": base[n],
                "fd_step": h,
                "ad_grad": a,
                "fd_grad": f,
                "rel_err": rel_err,
                "score": abs(a) * abs(base[n]),
                "fd_s": fd_s,
            }
        )

    order = sorted(rows, key=lambda r: r["score"], reverse=True)
    for rank, r in enumerate(order, start=1):
        r["rank"] = rank

    finite = all(r["ad_grad"] == r["ad_grad"] and abs(r["ad_grad"]) < 1e300 for r in rows)
    max_rel = max(r["rel_err"] for r in rows)
    return {
        "task_key": "theme-adapp-0101-1708-59",
        "config": {
            "L": L,
            "n_steps": n_steps,
            "dtype": "float64",
            "solver": cfg.solver,
            "form": cfg.form,
            "re": cfg.re,
            "u_in": cfg.u_in,
            "epsilon": cfg.epsilon,
            "grid": [int(cfg.grid.nx), int(cfg.grid.ny), int(cfg.grid.nz)],
            "ref": ref,
            "h_rel": h_rel,
        },
        "objective": {"J": j0, "cs": float(out_ad["cs"]), "volume": float(out_ad["volume"])},
        "rows": rows,
        "ranking": [r["param"] for r in order],
        "verdict": {
            "n_params": len(rows),
            "all_ad_finite": bool(finite),
            "max_ad_fd_rel_err": max_rel,
            "ad_fd_ok": bool(finite and max_rel <= 1e-4),
            "ad_s": ad_s,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--L", type=float, default=12.0)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--h-rel", type=float, default=1e-3)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)

    res = run_sensitivity(L=a.L, n_steps=a.steps, h_rel=a.h_rel)
    text = json.dumps(res, indent=2, ensure_ascii=False)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        print(f"wrote {a.out}")
    print(text)
    return 0 if res["verdict"]["ad_fd_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
