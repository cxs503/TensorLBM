#!/usr/bin/env python3
"""AD gradient probe for the flow parameter (Reynolds number) through the full differentiable SUBOFF chain.

Task: theme-adapp-0102-1327-76 (AD_APP T11 extension).

The production differentiable SUBOFF chain (D3Q19, GEMM differentiable step, windowed drag
objective) already *declares* that the physical parameters ``re`` / ``u_in`` may be tensor-valued
(``SuboffAdConfig.__post_init__`` accepts them with ``allow_tensor=True``), but no probe had ever
checked that the autograd graph actually survives the ``tau -> collision -> force -> objective``
path.  This script closes that gap:

1. it differentiates the windowed drag objective w.r.t. the Reynolds number ``re`` (the kinematic
   viscosity) with AD and checks the gradient is finite and non-zero;
2. it cross-checks the AD gradient against a centred finite difference (``h_rel = 1e-3``) and
   gates the relative error at ``<= 1e-4`` (FP64, single process, CPU);
3. it merges the ``re`` row into the T09 (theme-adapp-0101-1708-59) four-geometry-multiplier
   sensitivity ranking, using the same dimensionless score ``|dJ/dtheta| * theta0`` so the flow
   parameter is directly comparable with the geometry parameters;
4. it writes a machine-readable JSON with zero hand-copied numbers.

The loss construction mirrors :func:`tensorlbm.suboff_shape_opt._objective` exactly (same
``cs + lam * dv**2`` windowed drag coefficient, same ``s_ref`` / ``v0`` / ``lam`` reference), so
the ``re`` row is on the identical objective as the geometry rows.

Run from the repository root:

    PYTHONPATH=src python3 examples/theme-adapp-0102-1327-76_flow_param_sensitivity.py \
        --out docs/evidence/theme-adapp-0102-1327-76/flow_param_sensitivity.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch  # noqa: E402

import tensorlbm.suboff_shape_opt as sopt  # noqa: E402
from tensorlbm.suboff_ad import SuboffAdConfig, SuboffAdGeometry  # noqa: E402
from tensorlbm.suboff_ad_shard import sharded_rollout  # noqa: E402

HULL_PARAMS = tuple(
    sopt.HULL_PARAMS
)  # ('r_over_l', 'l_over_d_mult', 'nose_len_mult', 'stern_len_mult')
RE0 = 1000.0  # base Reynolds number (SuboffAdConfig default)


def _cfg_kwargs(L: float, n_steps: int) -> dict:
    return dict(
        L=L,
        n_steps=n_steps,
        dtype="float64",
        device="cpu",
        solver="gemm",
        form="split",
        init="rest",
        wall_method="free-slip",
        checkpoint=True,
    )


def _rollout_loss(re_value, cfg_kw: dict, plan, n_steps: int, ref: dict):
    """Mirror of ``sopt._objective`` loss construction; ``re_value`` may be a leaf tensor.

    Returns ``(loss, cfg)``.  The loss is the windowed drag coefficient
    ``cs + lam * dv**2`` with the same reference as ``_objective``.
    """
    cfg = SuboffAdConfig(re=re_value, **cfg_kw)
    geom = SuboffAdGeometry(
        cfg.grid.slab(plan.z0, plan.nzl),
        {},
        epsilon=cfg.epsilon,
        device=cfg.device,
        dtype=cfg.dt,
    )
    s_ref = float(ref.get("S_ref", 1.0))
    v0 = float(ref.get("V0", 1.0))
    lam = float(ref.get("lam", 0.0))
    with torch.enable_grad():
        run = sharded_rollout(cfg, plan, None, n_steps=n_steps, geom=geom, f0=None, sdf_dtype=None)
        vol = sopt._volume(run.weight, None)
        fx_loc = torch.stack(run.fx_local).mean()
        cs = fx_loc / (0.5 * cfg.rho0 * cfg.u_in**2 * s_ref)
        dv = (vol - v0) / v0
        loss = cs + lam * dv * dv
        if run.w_touch is not None:
            loss = loss + run.w_touch
    return loss, cfg


def _geometry_rows(cfg_kw: dict, plan, n_steps: int, ref: dict, h_rel: float) -> tuple[list, dict]:
    """The four geometry-multiplier rows, computed exactly as T09 (via ``sopt._objective``)."""
    cfg = SuboffAdConfig(**cfg_kw)
    out_ad = sopt._objective(
        cfg, plan, None, "float64", theta=None, f0=None, n_steps=n_steps, ref=ref, want_grad=True
    )
    base = {n: float(out_ad["theta"][n]) for n in HULL_PARAMS}
    ad_grad = {n: float(out_ad["grads"][n]) for n in HULL_PARAMS}
    rows = []
    for n in HULL_PARAMS:
        h = h_rel * max(abs(base[n]), 1e-9)
        tp = dict(base)
        tp[n] = base[n] + h
        tm = dict(base)
        tm[n] = base[n] - h
        jp = sopt._objective(
            cfg, plan, None, "float64", theta=tp, f0=None, n_steps=n_steps, ref=ref, want_grad=False
        )
        jm = sopt._objective(
            cfg, plan, None, "float64", theta=tm, f0=None, n_steps=n_steps, ref=ref, want_grad=False
        )
        fd_grad = (float(jp["J"]) - float(jm["J"])) / (2.0 * h)
        a, f = ad_grad[n], fd_grad
        rel_err = abs(a - f) / max(abs(a), abs(f), 1e-300)
        rows.append(
            {
                "param": n,
                "kind": "geometry",
                "base": base[n],
                "fd_step": h,
                "ad_grad": a,
                "fd_grad": f,
                "rel_err": rel_err,
                "score": abs(a) * abs(base[n]),
            }
        )
    return rows, {
        "J": float(out_ad["J"]),
        "cs": float(out_ad["cs"]),
        "volume": float(out_ad["volume"]),
    }


def run_probe(
    *,
    L: float = 12.0,
    n_steps: int = 20,
    h_rel: float = 1e-3,
    re0: float = RE0,
) -> dict:
    """AD vs centred-FD gradient of the windowed drag objective w.r.t. ``re``, plus the merged table."""
    cfg_kw = _cfg_kwargs(L, n_steps)
    nz = int(SuboffAdConfig(L=L, n_steps=n_steps, dtype="float64", device="cpu").grid.nz)
    plan = sopt.ShardPlan(rank=0, world_size=1, z0=0, nzl=nz)
    ref = {"S_ref": 1.0, "V0": 1.0, "lam": 0.0}

    # --- AD gradient w.r.t. re (leaf tensor) ---
    re_leaf = torch.tensor(float(re0), dtype=torch.float64, requires_grad=True)
    t0 = time.perf_counter()
    loss, cfg = _rollout_loss(re_leaf, cfg_kw, plan, n_steps, ref)
    g_re = torch.autograd.grad(loss, re_leaf, retain_graph=False)[0]
    ad_s = time.perf_counter() - t0
    J0 = float(loss.detach())
    ad_grad = float(g_re)

    # --- centred finite difference w.r.t. re ---
    h = h_rel * re0
    Jp, _ = _rollout_loss(re0 + h, cfg_kw, plan, n_steps, ref)
    Jm, _ = _rollout_loss(re0 - h, cfg_kw, plan, n_steps, ref)
    fd_grad = (float(Jp) - float(Jm)) / (2.0 * h)
    rel_err = abs(ad_grad - fd_grad) / max(abs(ad_grad), abs(fd_grad), 1e-300)

    re_row = {
        "param": "re",
        "kind": "flow",
        "base": float(re0),
        "fd_step": h,
        "ad_grad": ad_grad,
        "fd_grad": fd_grad,
        "rel_err": rel_err,
        "score": abs(ad_grad) * abs(re0),
    }

    # --- geometry rows (T09 path) for the merged ranking ---
    geom_rows, objective = _geometry_rows(cfg_kw, plan, n_steps, ref, h_rel)
    rows = geom_rows + [re_row]
    order = sorted(rows, key=lambda r: r["score"], reverse=True)
    for rank, r in enumerate(order, start=1):
        r["rank"] = rank

    finite = all(r["ad_grad"] == r["ad_grad"] and abs(r["ad_grad"]) < 1e300 for r in rows)
    re_finite = re_row["ad_grad"] == re_row["ad_grad"] and abs(re_row["ad_grad"]) < 1e300
    re_nonzero = abs(re_row["ad_grad"]) > 0.0
    max_rel = max(r["rel_err"] for r in rows)
    return {
        "task_key": "theme-adapp-0102-1327-76",
        "config": {
            "L": L,
            "n_steps": n_steps,
            "dtype": "float64",
            "solver": cfg.solver,
            "form": cfg.form,
            "re": float(re0),
            "u_in": cfg.u_in,
            "epsilon": cfg.epsilon,
            "grid": [int(cfg.grid.nx), int(cfg.grid.ny), int(cfg.grid.nz)],
            "ref": ref,
            "h_rel": h_rel,
        },
        "objective": objective,
        "re_probe": {
            "J_at_re0": J0,
            "J_plus": float(Jp),
            "J_minus": float(Jm),
            "ad_grad": ad_grad,
            "fd_grad": fd_grad,
            "rel_err": rel_err,
            "ad_s": ad_s,
        },
        "rows": rows,
        "ranking": [r["param"] for r in order],
        "verdict": {
            "n_params": len(rows),
            "all_ad_finite": bool(finite),
            "re_ad_finite": bool(re_finite),
            "re_ad_nonzero": bool(re_nonzero),
            "re_ad_fd_rel_err": rel_err,
            "max_ad_fd_rel_err": max_rel,
            "ad_fd_ok": bool(finite and max_rel <= 1e-4),
            "re_gate_ok": bool(re_finite and re_nonzero and rel_err <= 1e-4),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--L", type=float, default=12.0)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--h-rel", type=float, default=1e-3)
    ap.add_argument("--re0", type=float, default=RE0)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    res = run_probe(L=args.L, n_steps=args.steps, h_rel=args.h_rel, re0=args.re0)
    text = json.dumps(res, indent=2)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
        print(f"wrote {args.out}")
    print(text)
    v = res["verdict"]
    ok = v["re_gate_ok"] and v["ad_fd_ok"]
    print(
        f"verdict: re_gate_ok={v['re_gate_ok']} ad_fd_ok={v['ad_fd_ok']} "
        f"re_rel_err={v['re_ad_fd_rel_err']:.3e} ranking={res['ranking']}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
