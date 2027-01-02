#!/usr/bin/env python3
"""h-convergence verification of AD vs FD gradients for the differentiable SUBOFF drag chain.

Task: theme-adapp-0102-1448-78 (AD_APP T11-ext-hconv).

The merged T11-ext (m38226) verified AD vs centred-FD at a single ``h_rel = 1e-3``.
This script extends that to an **h-scan**: for each of the five parameters (Reynolds
number ``re`` + the four hull geometry multipliers ``r_over_l`` / ``l_over_d_mult`` /
``nose_len_mult`` / ``stern_len_mult``) it computes

1. the AD gradient of the windowed drag objective ``J = cs + lam * dv**2``
   (``differentiable_step_gemm`` full chain, fp64, single process, CPU);
2. the centred-FD gradient at ``h_rel = [1e-2, 1e-3, 1e-4]`` (10x-spaced);
3. the Richardson ratio ``R = |FD(1e-2) - FD(1e-3)| / |FD(1e-3) - FD(1e-4)|`` — for a
   centred FD whose truncation error is ``O(h^2)`` this ratio is ~100 (10x spacing);
4. the AD-vs-FD relative error at the reference step ``h_rel = 1e-3``,
   gated at ``<= 1e-4`` (the same gate as m38226).

A single-point h check cannot distinguish "the AD gradient is correct" from "the FD
happens to agree at that one h"; the h-convergence (FD error scaling as h^2 and AD
matching the converged value) is the evidence that the AD gradient is usable for
SUBOFF geometry / flow-parameter optimisation.

Run from the repository root:

    PYTHONPATH=src python3 examples/theme-adapp-0102-1448-78_hconv_sensitivity.py \
        --out docs/evidence/theme-adapp-0102-1448-78/hconv.json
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
H_RELS = (1e-2, 1e-3, 1e-4)  # 10x-spaced h-scan: centred-FD O(h^2) error scales ~100x per decade
GATE_REL_ERR = 1e-4  # AD-vs-FD gate at the smallest reliable h (same as m38226)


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

    Same loss (windowed drag coefficient ``cs + lam * dv**2``) and same reference as
    ``_objective``, so the ``re`` row is on the identical objective as the geometry rows.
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


def _re_ad_grad(cfg_kw: dict, plan, n_steps: int, ref: dict, re0: float) -> tuple[float, float]:
    """AD gradient of the windowed drag objective w.r.t. ``re`` (leaf tensor)."""
    re_leaf = torch.tensor(float(re0), dtype=torch.float64, requires_grad=True)
    loss, _ = _rollout_loss(re_leaf, cfg_kw, plan, n_steps, ref)
    g = torch.autograd.grad(loss, re_leaf, retain_graph=False)[0]
    return float(g), float(loss.detach())


def _re_fd(cfg_kw: dict, plan, n_steps: int, ref: dict, re0: float, h_rel: float) -> float:
    """Centred-FD gradient of the objective w.r.t. ``re`` at relative step ``h_rel``."""
    h = h_rel * re0
    Jp, _ = _rollout_loss(re0 + h, cfg_kw, plan, n_steps, ref)
    Jm, _ = _rollout_loss(re0 - h, cfg_kw, plan, n_steps, ref)
    return (float(Jp) - float(Jm)) / (2.0 * h)


def _geom_ad_grads(cfg_kw: dict, plan, n_steps: int, ref: dict) -> tuple[dict, dict]:
    """AD gradients of the objective w.r.t. the four hull multipliers (T09 path)."""
    cfg = SuboffAdConfig(**cfg_kw)
    out = sopt._objective(
        cfg, plan, None, "float64", theta=None, f0=None, n_steps=n_steps, ref=ref, want_grad=True
    )
    base = {n: float(out["theta"][n]) for n in HULL_PARAMS}
    return {n: float(out["grads"][n]) for n in HULL_PARAMS}, base


def _geom_fd(
    cfg_kw: dict, plan, n_steps: int, ref: dict, base: dict, name: str, h_rel: float
) -> float:
    """Centred-FD gradient of the objective w.r.t. one hull multiplier at relative step ``h_rel``."""
    cfg = SuboffAdConfig(**cfg_kw)
    h = h_rel * max(abs(base[name]), 1e-9)
    tp = dict(base)
    tp[name] = base[name] + h
    tm = dict(base)
    tm[name] = base[name] - h
    jp = sopt._objective(
        cfg, plan, None, "float64", theta=tp, f0=None, n_steps=n_steps, ref=ref, want_grad=False
    )
    jm = sopt._objective(
        cfg, plan, None, "float64", theta=tm, f0=None, n_steps=n_steps, ref=ref, want_grad=False
    )
    return (float(jp["J"]) - float(jm["J"])) / (2.0 * h)


def _scan_param(
    name: str,
    kind: str,
    ad_grad: float,
    fd_fn,
    base: float,
) -> dict:
    """FD h-scan for one parameter: FD at each h_rel, Richardson ratios, AD-vs-FD at the smallest h."""
    fds = []
    for h_rel in H_RELS:
        fds.append(fd_fn(h_rel))
    # Richardson ratios: R_i = |FD(h_i) - FD(h_{i+1})| / |FD(h_{i+1}) - FD(h_{i+2})|
    ratios = []
    for i in range(len(fds) - 2):
        num = abs(fds[i] - fds[i + 1])
        den = abs(fds[i + 1] - fds[i + 2])
        ratios.append(float(num / den) if den > 0 else float("inf"))
    h_small = H_RELS[-1]
    fd_small = fds[-1]
    rel_err = abs(ad_grad - fd_small) / max(abs(ad_grad), abs(fd_small), 1e-300)
    return {
        "param": name,
        "kind": kind,
        "base": base,
        "ad_grad": ad_grad,
        "fd_scan": [{"h_rel": h, "fd_grad": f} for h, f in zip(H_RELS, fds)],
        "richardson_ratios": ratios,
        "h_small": h_small,
        "fd_small": fd_small,
        "rel_err": rel_err,
        "score": abs(ad_grad) * abs(base),
    }


def run_probe(
    *,
    L: float = 12.0,
    n_steps: int = 20,
    re0: float = RE0,
) -> dict:
    """h-convergence scan of AD vs FD gradients for the five-parameter SUBOFF drag chain."""
    cfg_kw = _cfg_kwargs(L, n_steps)
    nz = int(SuboffAdConfig(L=L, n_steps=n_steps, dtype="float64", device="cpu").grid.nz)
    plan = sopt.ShardPlan(rank=0, world_size=1, z0=0, nzl=nz)
    ref = {"S_ref": 1.0, "V0": 1.0, "lam": 0.0}

    # --- re row ---
    t0 = time.perf_counter()
    re_ad, J0 = _re_ad_grad(cfg_kw, plan, n_steps, ref, re0)
    re_row = _scan_param(
        "re", "flow", re_ad, lambda h: _re_fd(cfg_kw, plan, n_steps, ref, re0, h), re0
    )
    re_s = time.perf_counter() - t0

    # --- geometry rows ---
    t0 = time.perf_counter()
    geom_ad, base = _geom_ad_grads(cfg_kw, plan, n_steps, ref)
    geom_rows = []
    for n in HULL_PARAMS:
        geom_rows.append(
            _scan_param(
                n,
                "geometry",
                geom_ad[n],
                lambda h, n=n: _geom_fd(cfg_kw, plan, n_steps, ref, base, n, h),
                base[n],
            )
        )
    geom_s = time.perf_counter() - t0

    rows = geom_rows + [re_row]
    order = sorted(rows, key=lambda r: r["score"], reverse=True)
    for rank, r in enumerate(order, start=1):
        r["rank"] = rank

    finite = all(r["ad_grad"] == r["ad_grad"] and abs(r["ad_grad"]) < 1e300 for r in rows)
    max_rel = max(r["rel_err"] for r in rows)
    # h^2 convergence: every Richardson ratio in [50, 200] (centred FD, O(h^2) truncation, 10x spacing)
    h2_ok = all(50.0 <= r <= 200.0 for row in rows for r in row["richardson_ratios"])
    return {
        "task_key": "theme-adapp-0102-1448-78",
        "config": {
            "L": L,
            "n_steps": n_steps,
            "dtype": "float64",
            "solver": "gemm",
            "form": "split",
            "re": float(re0),
            "u_in": float(SuboffAdConfig(**cfg_kw).u_in),
            "epsilon": float(SuboffAdConfig(**cfg_kw).epsilon),
            "grid": [
                int(SuboffAdConfig(**cfg_kw).grid.nx),
                int(SuboffAdConfig(**cfg_kw).grid.ny),
                int(SuboffAdConfig(**cfg_kw).grid.nz),
            ],
            "ref": ref,
            "h_rels": list(H_RELS),
            "gate_rel_err": GATE_REL_ERR,
        },
        "objective": {"J_at_re0": J0},
        "rows": rows,
        "ranking": [r["param"] for r in order],
        "verdict": {
            "n_params": len(rows),
            "all_ad_finite": bool(finite),
            "max_ad_fd_rel_err": max_rel,
            "ad_fd_ok": bool(finite and max_rel <= GATE_REL_ERR),
            "h2_convergence_ok": bool(h2_ok),
            "re_s": re_s,
            "geom_s": geom_s,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--L", type=float, default=12.0)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--re0", type=float, default=RE0)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    res = run_probe(L=args.L, n_steps=args.steps, re0=args.re0)
    text = json.dumps(res, indent=2)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
        print(f"wrote {args.out}")
    print(text)
    v = res["verdict"]
    ok = v["ad_fd_ok"] and v["h2_convergence_ok"]
    print(
        f"verdict: ad_fd_ok={v['ad_fd_ok']} h2_convergence_ok={v['h2_convergence_ok']} "
        f"max_rel_err={v['max_ad_fd_rel_err']:.3e} ranking={res['ranking']}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
