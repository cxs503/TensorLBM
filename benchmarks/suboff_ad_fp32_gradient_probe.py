#!/usr/bin/env python3
"""ADW32-1 probe: float32 autodiff of the SUBOFF shape parameters against finite differences.

Site-neutral reproduction / mechanism / verification driver for the float32 length-parameter
gradient deviation of :mod:`tensorlbm.suboff_ad`.  Every number it prints comes from a real
rollout on the calling machine; nothing is tabulated.

Subcommands
-----------
``repro``      AD32 / AD64 / FD32 (two steps) / FD64 table + weight-saturation statistics.
``mechanism``  precision-bisection experiments H0-H4 (which path, which arithmetic).
``verify``     fixed map vs legacy map: gradients, forward history, AD step time.

Examples
--------
``python benchmarks/suboff_ad_fp32_gradient_probe.py repro --L 12 --steps 4 --solvers gemm eager``
``python benchmarks/suboff_ad_fp32_gradient_probe.py mechanism --L 12 --steps 4 --solver eager``
``python benchmarks/suboff_ad_fp32_gradient_probe.py verify --L 12 --steps 4 --solvers gemm eager``
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time

import torch

from tensorlbm.diff_voxelize import (
    _SUBOFF_L_FT,
    DIFF_PARAM_NAMES,
    DiffParams,
    suboff_component_sdfs,
)
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
    suboff_fluid_weight,
)

# The bare hull has a non-zero shape gradient only for these four axes.
ACTIVE = ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")
LENGTHY = ("l_over_d_mult", "nose_len_mult", "stern_len_mult")
# run options shared by every subcommand (set from the command line)
OPTS = {"checkpoint": False, "params": ACTIVE, "radial": True, "fp64_legacy": True}


# --------------------------------------------------------------------------- #
# building blocks
# --------------------------------------------------------------------------- #
def build(dtype, mults, L, steps, solver, *, checkpoint=False, **cfg_kw):
    """Config + geometry of one run; ``dtype`` is a torch dtype or its name."""
    name = dtype if isinstance(dtype, str) else str(dtype).replace("torch.", "")
    geom_kw = cfg_kw.pop("geom_kw", {})
    cfg = SuboffAdConfig(
        L=L,
        n_steps=steps,
        device="cpu",
        dtype=name,
        mults=dict(mults),
        solver=solver,
        checkpoint=checkpoint or OPTS["checkpoint"],
        **cfg_kw,
    )
    geom = SuboffAdGeometry(cfg.grid, cfg.mults, device=cfg.device, dtype=cfg.dt, **geom_kw)
    return cfg, geom


def run_loss(dtype, mults, L, steps, solver, *, grad=False, **kw):
    """Loss (and parameter gradients when ``grad``) of one rollout."""
    cfg, geom = build(dtype, mults, L, steps, solver, **kw)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    t0 = time.perf_counter()
    with ctx:
        run = suboff_bare_hull_rollout(geom, cfg)
        loss = suboff_drag_loss(run, cfg)
    fwd_s = time.perf_counter() - t0
    g = None
    bwd_s = None
    if grad:
        t1 = time.perf_counter()
        loss.backward()
        bwd_s = time.perf_counter() - t1
        g = {}
        for n in DIFF_PARAM_NAMES:
            v = getattr(geom.params, n).grad
            g[n] = None if v is None else float(v)
    loss_val = float(loss)
    w = run.weight.detach()
    del run, loss
    gc.collect()
    return loss_val, g, w, fwd_s, bwd_s


def fx_history(dtype, mults, L, steps, solver, **kw):
    """Per-probe drag force ``fx`` of a no-grad rollout (the forward trajectory)."""
    cfg, geom = build(dtype, mults, L, steps, solver, **kw)
    with torch.no_grad():
        run = suboff_bare_hull_rollout(geom, cfg)
        solid = 1.0 - run.weight
        from tensorlbm.autograd_path import obstacle_force

        return [float(obstacle_force(p, solid)[0]) for p in run.probes]


def rel(a, b):
    """Relative deviation of *a* from *b* (None when undefined)."""
    if a is None or b is None or b == 0.0:
        return None
    return abs(a - b) / abs(b)


def weight_stats(L):
    """Soft-band / saturation census of the float32 and float64 weight maps."""
    out = {}
    ws, gs = {}, {}
    for name, dt in (("fp32", torch.float32), ("fp64", torch.float64)):
        cfg, geom = build(dt, {}, L, 1, "eager")
        w = geom.fluid_weight()
        ws[name] = w.detach().double()
        gs[name] = {
            n: float(
                torch.autograd.grad(
                    w, getattr(geom.params, n), grad_outputs=torch.ones_like(w), retain_graph=True
                )[0]
            )
            for n in ACTIVE
        }
    w32, w64 = ws["fp32"], ws["fp64"]
    out["cells"] = int(w64.numel())
    for name, w in (("fp32", w32), ("fp64", w64)):
        out[f"soft_cells_{name}"] = int(((w > 0) & (w < 1)).sum())
        out[f"exact_one_{name}"] = int((w == 1).sum())
        out[f"exact_zero_{name}"] = int((w == 0).sum())
    out["soft_in_fp64_saturated_in_fp32"] = int(
        ((w64 > 0) & (w64 < 1) & ((w32 == 0) | (w32 == 1))).sum()
    )
    out["cells_weight_diff_gt_1e-6"] = int(((w32 - w64).abs() > 1e-6).sum())
    out["max_abs_weight_diff"] = float((w32 - w64).abs().max())
    out["d_sum_w"] = gs
    return out


def grad_table(solver, L, steps, eps_list, *, fd64=True, **kw):
    """AD32 / AD64 / FD32 / FD64 for the active parameters of one solver."""
    rows = []
    l32, ad32, w32, f32, b32 = run_loss(torch.float32, {}, L, steps, solver, grad=True, **kw)
    l64, ad64, w64, f64, b64 = run_loss(torch.float64, {}, L, steps, solver, grad=True, **kw)
    fd32 = {e: {} for e in eps_list}
    fd64 = {}
    for e in eps_list:
        for name in ACTIVE:
            lp, _, _, _, _ = run_loss(torch.float32, {name: 1.0 + e}, L, steps, solver, **kw)
            lm, _, _, _, _ = run_loss(torch.float32, {name: 1.0 - e}, L, steps, solver, **kw)
            fd32[e][name] = (lp - lm) / (2.0 * e)
    if fd64:
        e = eps_list[-1]
        for name in ACTIVE:
            lp, _, _, _, _ = run_loss(torch.float64, {name: 1.0 + e}, L, steps, solver, **kw)
            lm, _, _, _, _ = run_loss(torch.float64, {name: 1.0 - e}, L, steps, solver, **kw)
            fd64[name] = (lp - lm) / (2.0 * e)
    for name in DIFF_PARAM_NAMES:
        row = {
            "solver": solver,
            "param": name,
            "ad32": ad32[name],
            "ad64": ad64[name],
            "rel_ad32_vs_ad64": rel(ad32[name], ad64[name]),
        }
        for e in eps_list:
            row[f"fd32_{e:g}"] = fd32[e].get(name)
            row[f"rel_ad32_vs_fd32_{e:g}"] = rel(ad32[name], fd32[e].get(name))
            row[f"rel_ad64_vs_fd32_{e:g}"] = rel(ad64[name], fd32[e].get(name))
        if fd64:
            row[f"fd64_{eps_list[-1]:g}"] = fd64.get(name)
            row[f"rel_ad64_vs_fd64_{eps_list[-1]:g}"] = rel(ad64[name], fd64.get(name))
        rows.append(row)
    meta = {
        "solver": solver,
        "loss_fp32": l32,
        "loss_fp64": l64,
        "rel_loss_fp32_vs_fp64": rel(l32, l64),
        "fwd_s_fp32": f32,
        "bwd_s_fp32": b32,
        "fwd_s_fp64": f64,
        "bwd_s_fp64": b64,
    }
    return rows, meta


# --------------------------------------------------------------------------- #
# subcommands
# --------------------------------------------------------------------------- #
def cmd_repro(a):
    out = {
        "task": "ADW32-1",
        "subcommand": "repro",
        "L": a.L,
        "steps": a.steps,
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
    }
    cfg, _ = build(torch.float32, {}, a.L, 1, "eager")
    out["grid_nz_ny_nx"] = [cfg.grid.nz, cfg.grid.ny, cfg.grid.nx]
    out["cells"] = cfg.grid.nz * cfg.grid.ny * cfg.grid.nx
    out["weight_stats"] = weight_stats(a.L)
    print("== weight stats " + json.dumps(out["weight_stats"]), flush=True)
    out["tables"], out["meta"] = {}, {}
    for solver in a.solvers:
        rows, meta = grad_table(solver, a.L, a.steps, a.eps, fd64=not a.no_fd64)
        out["tables"][solver] = rows
        out["meta"][solver] = meta
        print(f"== solver={solver} L={a.L} steps={a.steps}", flush=True)
        for r in rows:
            if r["param"] not in ACTIVE:
                continue
            print(json.dumps(r), flush=True)
    dump(out, a.out)
    print("PROBE_DONE", flush=True)


# --------------------------------------------------------------------------- #
# mechanism: precision bisection of the weight map
# --------------------------------------------------------------------------- #
BINS = (
    (-1e9, -30.0),
    (-30.0, -16.6),
    (-16.6, -8.0),
    (-8.0, -4.0),
    (-4.0, -2.0),
    (-2.0, -1.0),
    (-1.0, 0.0),
    (0.0, 1.0),
    (1.0, 2.0),
    (2.0, 4.0),
    (4.0, 8.0),
    (8.0, 16.6),
    (16.6, 30.0),
    (30.0, 1e9),
)


def _plain_map(dt, L, mults=None):
    """Plain (no straight-through) weight map of dtype *dt* with its own leaves."""
    cfg, geom = build(dt, mults or {}, L, 1, "eager")
    w = suboff_fluid_weight(cfg.grid, geom.params, cfg.epsilon, device=geom.device, dtype=dt)
    return w, geom.params, cfg


def _ratio(dt, L, mults=None):
    cfg, geom = build(dt, mults or {}, L, 1, "eager")
    sdf = suboff_component_sdfs(
        grid=cfg.grid, params=geom.params, smooth_k=0.01, device=geom.device, dtype=dt
    )["hull"]
    return sdf / (float(_SUBOFF_L_FT) / float(cfg.grid.length)) / cfg.epsilon


def _upstream(dtype, L, steps, solver):
    """``d(loss)/d(w)`` of a field-mode rollout (the weight is a detached leaf)."""
    cfg, geom = build(dtype, {}, L, steps, solver, weight_mode="field")
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = suboff_drag_loss(run, cfg)
    loss.backward()
    return float(loss), run.weight.grad.detach()


def _vjp(w, params, name, g):
    return float(
        torch.autograd.grad(w, getattr(params, name), grad_outputs=g, retain_graph=True)[0]
    )


def _cellwise_tangent(dt, name, L):
    """Per-cell ``d(w)/d(name)`` of the plain map in dtype *dt* (forward-mode AD)."""
    from torch.func import jvp

    cfg, geom = build(dt, {}, L, 1, "eager")
    base = {n: getattr(geom.params, n).detach() for n in DIFF_PARAM_NAMES}
    tang = {n: torch.tensor(1.0 if n == name else 0.0, dtype=dt) for n in DIFF_PARAM_NAMES}

    def f(d):
        return suboff_fluid_weight(
            cfg.grid, DiffParams(**d), cfg.epsilon, device=geom.device, dtype=dt
        )

    _, dw = jvp(f, (base,), (tang,))
    return dw.detach(), cfg


def _tip_singularity(L):
    """Stern-tip cell of the tail profile: argument of the softened square root in both dtypes."""
    out = {}
    for tag, dt in (("fp32", torch.float32), ("fp64", torch.float64)):
        cfg, geom = build(dt, {}, L, 1, "eager")
        g = cfg.grid
        x_tip = int(round(g.cx + g.length / 2.0))
        xx = torch.tensor([float(x_tip)], dtype=dt)
        ftlu = float(_SUBOFF_L_FT) / float(g.length)
        x_var = (xx - (g.cx - g.length / 2.0)) * ftlu * geom.params.l_over_d_mult
        from tensorlbm.diff_voxelize import _HULL_NODES_FT, _pw_map_t, _variant_nodes_t

        xm = _pw_map_t(x_var, _variant_nodes_t(geom.params), _HULL_NODES_FT)
        x_ft = xm / float(_SUBOFF_L_FT) * float(_SUBOFF_L_FT)
        arg = 3.2 * x_ft - 44.733333
        val = 1.0 - arg * arg
        from tensorlbm.diff_voxelize import _EPS_SQRT

        val_c = torch.clamp(val, min=0.0)
        out[tag] = {
            "x_tip": x_tip,
            "x_ft": float(x_ft),
            "arg_3.2x_minus_44.733333": float(arg),
            "val": float(val),
            "sqrt_derivative": float(0.5 / torch.sqrt(val_c + _EPS_SQRT)),
            "d_val_d_x": float(-2.0 * arg * 3.2),
        }
    return out


def _reverse_profile(dt, L):
    """Largest intermediate gradients of the reverse pass through the plain map (upstream g = 1)."""
    from torch.overrides import TorchFunctionMode

    cfg, geom = build(dt, {}, L, 1, "eager")
    p = geom.params
    recs = []

    class Prof(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)

            def reg(t):
                if (
                    isinstance(t, torch.Tensor)
                    and t.is_floating_point()
                    and t.requires_grad
                    and t.numel() > 1
                ):

                    def hook(g, fn=getattr(func, "__name__", str(func))):
                        recs.append((fn, float(g.abs().max()), float(g.abs().sum())))

                    t.register_hook(hook)

            if isinstance(out, torch.Tensor):
                reg(out)
            elif isinstance(out, (tuple, list)):
                for t in out:
                    reg(t)
            return out

    with Prof():
        w = suboff_fluid_weight(cfg.grid, p, cfg.epsilon, device=geom.device, dtype=dt)
    grads = torch.autograd.grad(
        w,
        [getattr(p, n) for n in DIFF_PARAM_NAMES],
        grad_outputs=torch.ones_like(w),
        allow_unused=True,
    )
    by_max = max(recs, key=lambda r: r[1])
    by_sum = max(recs, key=lambda r: r[2])
    return {
        "max_abs_intermediate_grad": by_max[1],
        "op_of_max_abs": by_max[0],
        "max_sum_abs_intermediate_grad": by_sum[2],
        "op_of_max_sum_abs": by_sum[0],
        "leaf_l_over_d": float(grads[DIFF_PARAM_NAMES.index("l_over_d_mult")]),
        "leaf_stern": float(grads[DIFF_PARAM_NAMES.index("stern_len_mult")]),
    }


def _segment_masks(dt, L):
    from tensorlbm.diff_voxelize import (
        _BOW_END_FT,
        _HULL_NODES_FT,
        _MID_END_FT,
        _STERN_END_FT,
        _pw_map_t,
        _variant_nodes_t,
    )

    cfg, geom = build(dt, {}, L, 1, "eager")
    g = cfg.grid
    xx = torch.arange(g.nx, dtype=dt)
    ftlu = float(_SUBOFF_L_FT) / float(g.length)
    x_var = (xx - (g.cx - g.length / 2.0)) * ftlu * geom.params.l_over_d_mult
    xm = _pw_map_t(x_var, _variant_nodes_t(geom.params), _HULL_NODES_FT)
    xi = xm / float(_SUBOFF_L_FT)
    length_ft = float(_SUBOFF_L_FT)
    bow_end, mid_end, stern_end = (
        _BOW_END_FT / length_ft,
        _MID_END_FT / length_ft,
        _STERN_END_FT / length_ft,
    )
    return {
        "bow": (xi >= 0.0) & (xi < bow_end),
        "mid": (xi >= bow_end) & (xi <= mid_end),
        "taper": (xi > mid_end) & (xi <= stern_end),
        "tail": (xi > stern_end) & (xi <= 1.0),
        "outside": (xi < 0.0) | (xi > 1.0),
    }


def cmd_mechanism(a):
    L, steps, solver = a.L, a.steps, a.solver
    out = {
        "task": "ADW32-1",
        "subcommand": "mechanism",
        "L": L,
        "steps": steps,
        "solver": solver,
        "torch": torch.__version__,
    }
    # --- upstream fields (H4) ------------------------------------------------
    l32, g32 = _upstream(torch.float32, L, steps, solver)
    l64, g64 = _upstream(torch.float64, L, steps, solver)
    d = (g32.double() - g64).abs()
    out["h4_upstream"] = {
        "loss_fp32": l32,
        "loss_fp64": l64,
        "rel_loss": rel(l32, l64),
        "rel_l2_g32_vs_g64": float(d.norm() / g64.norm()),
        "rel_l1_g32_vs_g64": float(d.sum() / g64.abs().sum()),
        "max_abs_diff_over_max_abs_g64": float(d.max() / g64.abs().max()),
        "g64_abs_max": float(g64.abs().max()),
        "g64_nonzero_cells": int((g64 != 0).sum()),
        "g32_nonzero_cells": int((g32 != 0).sum()),
    }
    # --- maps and bisection --------------------------------------------------
    w32, p32, cfg = _plain_map(torch.float32, L)
    w64, p64, _ = _plain_map(torch.float64, L)
    r32 = _ratio(torch.float32, L).detach()
    r64 = _ratio(torch.float64, L).detach()
    soft32 = (w32.detach() > 0) & (w32.detach() < 1)
    soft64 = (w64.detach() > 0) & (w64.detach() < 1)
    rows = []
    for name in ACTIVE:
        v_32_32 = _vjp(w32, p32, name, g32)
        v_64_64 = _vjp(w64, p64, name, g64)
        v_64_32 = _vjp(w64, p64, name, g32.double())
        v_32_64 = _vjp(w32, p32, name, g64.float())
        rows.append(
            {
                "experiment": "bisection",
                "solver": solver,
                "param": name,
                "ad32_chain32_up32": v_32_32,
                "ad64_chain64_up64": v_64_64,
                "chain64_up32": v_64_32,
                "chain32_up64": v_32_64,
                "rel_ad32_vs_ad64": rel(v_32_32, v_64_64),
                "rel_chain64_up32_vs_ad64": rel(v_64_32, v_64_64),
                "rel_chain32_up64_vs_ad64": rel(v_32_64, v_64_64),
                "rel_chain32_up64_vs_ad32": rel(v_32_64, v_32_32),
            }
        )
        print(json.dumps(rows[-1]), flush=True)
    out["bisection"] = rows
    # --- per-|phi| bin table and bow/stern cancellation ----------------------
    xx = torch.arange(cfg.grid.nx)
    half_up = (xx < cfg.grid.cx).view(1, 1, -1).expand_as(w64)
    half_dn = ~half_up
    table = []
    for name in LENGTHY:
        for lo, hi in BINS:
            m = (r64 >= lo) & (r64 < hi)
            n = int(m.sum())
            if n == 0:
                continue
            row = {
                "param": name,
                "ratio_lo": lo,
                "ratio_hi": hi,
                "cells": n,
                "soft_cells_fp32": int((m & soft32).sum()),
                "soft_cells_fp64": int((m & soft64).sum()),
                "chain32_up32": _vjp(w32, p32, name, g32 * m.float()),
                "chain64_up64": _vjp(w64, p64, name, g64 * m.double()),
                "chain64_up32": _vjp(w64, p64, name, g32.double() * m.double()),
            }
            row["fp32_minus_fp64_chain"] = row["chain32_up32"] - row["chain64_up64"]
            table.append(row)
            print(json.dumps(row), flush=True)
        canc = {}
        for tag, m in (
            ("upstream_half", half_up),
            ("downstream_half", half_dn),
            ("all", torch.ones_like(m)),
        ):
            canc[tag] = {
                "chain32_up32": _vjp(w32, p32, name, g32 * m.float()),
                "chain64_up64": _vjp(w64, p64, name, g64 * m.double()),
                "chain64_up32": _vjp(w64, p64, name, g32.double() * m.double()),
            }
        up, dn = canc["upstream_half"]["chain64_up64"], canc["downstream_half"]["chain64_up64"]
        canc["cancellation_factor_fp64"] = (abs(up) + abs(dn)) / max(
            abs(canc["all"]["chain64_up64"]), 1e-300
        )
        canc["experiment"] = "cancellation"
        canc["solver"] = solver
        canc["param"] = name
        out.setdefault("cancellation", []).append(canc)
        print(json.dumps(canc), flush=True)
    out["bin_table"] = table
    # --- H3: branch flips of the piecewise profile ---------------------------
    m32, m64 = _segment_masks(torch.float32, L), _segment_masks(torch.float64, L)
    band = r64.abs() < 16.6
    flips = {}
    for k in m64:
        x = m32[k] ^ m64[k]
        flips[k] = {"cells": int(x.sum()), "cells_in_band": int((x & band).sum())}
    out["h3_branch_flips"] = flips
    print(json.dumps({"experiment": "h3_branch_flips", "solver": solver, **flips}), flush=True)
    # --- H3b: cells whose float32 tangent differs from the float64 tangent ----
    census = []
    for name in LENGTHY:
        d32, cfg = _cellwise_tangent(torch.float32, name, L)
        d64, _ = _cellwise_tangent(torch.float64, name, L)
        diff = (d32.double() - d64).abs()
        big = diff > 1e-3
        xs = big.any(0).any(0).nonzero().flatten().tolist()
        census.append(
            {
                "param": name,
                "cells_diff_gt_1e-3": int(big.sum()),
                "x_columns": xs,
                "max_abs_diff": float(diff.max()),
                "sum_abs_diff": float(diff.sum()),
                "sum_fp32_tangent": float(d32.double().sum()),
                "sum_fp64_tangent": float(d64.sum()),
                "sum_abs_fp64_tangent": float(d64.abs().sum()),
            }
        )
        print(
            json.dumps({"experiment": "h3_tangent_mismatch", "solver": solver, **census[-1]}),
            flush=True,
        )
    out["h3_tangent_mismatch"] = census
    out["tip_singularity"] = _tip_singularity(L)
    out["reverse_profile"] = {
        "fp32": _reverse_profile(torch.float32, L),
        "fp64": _reverse_profile(torch.float64, L),
    }
    print(
        json.dumps({"experiment": "reverse_profile", "solver": solver, **out["reverse_profile"]}),
        flush=True,
    )
    print(
        json.dumps({"experiment": "tip_singularity", "solver": solver, **out["tip_singularity"]}),
        flush=True,
    )
    # --- H1: cells the float32 map saturates but the float64 map keeps -------
    sat_only = soft64 & (~soft32)
    out["h1_saturation"] = {
        "cells": int(sat_only.sum()),
        "max_abs_ratio_fp64": float(r64[sat_only].abs().max()) if bool(sat_only.any()) else None,
        "contribution_l_over_d_chain64_up64": _vjp(
            w64, p64, "l_over_d_mult", g64.double() * sat_only.double()
        ),
        "contribution_stern_chain64_up64": _vjp(
            w64, p64, "stern_len_mult", g64.double() * sat_only.double()
        ),
    }
    print(
        json.dumps({"experiment": "h1_saturation", "solver": solver, **out["h1_saturation"]}),
        flush=True,
    )
    dump(out, a.out)
    print("PROBE_DONE", flush=True)


# --------------------------------------------------------------------------- #
# verify: fixed map vs legacy map
# --------------------------------------------------------------------------- #
def cmd_verify(a):
    L, steps = a.L, a.steps
    from tensorlbm.suboff_cad import SuboffConfig

    out = {
        "task": "ADW32-1",
        "subcommand": "verify",
        "L": L,
        "steps": steps,
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
    }
    legacy = {"geom_kw": {"weight_dtype": None}}
    fixed = {"geom_kw": {"weight_dtype": "float64"}}
    for solver in a.solvers:
        block = {"solver": solver}
        l_leg, ad_leg, _, f_leg, b_leg = run_loss(
            torch.float32, {}, L, steps, solver, grad=True, **legacy
        )
        l_fix, ad_fix, _, f_fix, b_fix = run_loss(
            torch.float32, {}, L, steps, solver, grad=True, **fixed
        )
        if OPTS["fp64_legacy"]:
            l_64l, ad_64l, _, _, _ = run_loss(
                torch.float64, {}, L, steps, solver, grad=True, **legacy
            )
        else:
            l_64l, ad_64l = float("nan"), {n: float("nan") for n in DIFF_PARAM_NAMES}
        l_64f, ad_64f, _, _, _ = run_loss(torch.float64, {}, L, steps, solver, grad=True, **fixed)
        rows = []
        for name in ACTIVE:
            base = float(getattr(SuboffConfig(), name))
            row = {
                "solver": solver,
                "param": name,
                "ad32_legacy": ad_leg[name],
                "ad32_fixed": ad_fix[name],
                "ad64": ad_64f[name],
                "rel_ad32_legacy_vs_ad64": rel(ad_leg[name], ad_64f[name]),
                "rel_ad32_fixed_vs_ad64": rel(ad_fix[name], ad_64f[name]),
                "rel_ad64_fixed_vs_legacy": rel(ad_64f[name], ad_64l[name])
                if OPTS["fp64_legacy"]
                else None,
            }
            for e in a.eps if name in OPTS["params"] else ():
                fd = {}
                for tag, val in (("p", base * (1.0 + e)), ("m", base * (1.0 - e))):
                    fd[tag] = run_loss(torch.float32, {name: val}, L, steps, solver, **fixed)[0]
                row[f"fd32_{e:g}"] = (fd["p"] - fd["m"]) / (2.0 * e * base)
                row[f"rel_ad32_fixed_vs_fd32_{e:g}"] = rel(ad_fix[name], row[f"fd32_{e:g}"])
            rows.append(row)
            print(json.dumps(row), flush=True)
        block["rows"] = rows
        block["loss_fp32_legacy"] = l_leg
        block["loss_fp32_fixed"] = l_fix
        block["rel_loss_fp32_fixed_vs_legacy"] = rel(l_fix, l_leg)
        block["rel_loss_fp64_fixed_vs_legacy"] = rel(l_64f, l_64l) if OPTS["fp64_legacy"] else None
        out.setdefault("blocks", {})[solver] = block
        dump(out, a.out)  # keep the completed solver block even if a later one fails
        h_leg = fx_history(torch.float32, {}, L, steps, solver, **legacy)
        h_fix = fx_history(torch.float32, {}, L, steps, solver, **fixed)
        block["fx_history_legacy"] = h_leg
        block["fx_history_fixed"] = h_fix
        block["max_rel_fx_history_diff"] = max(rel(x, y) for x, y in zip(h_fix, h_leg))
        t_leg, t_fix = [], []
        for _ in range(max(a.repeat, 0)):
            _, _, _, f1, b1 = run_loss(torch.float32, {}, L, steps, solver, grad=True, **legacy)
            _, _, _, f2, b2 = run_loss(torch.float32, {}, L, steps, solver, grad=True, **fixed)
            t_leg.append(f1 + b1)
            t_fix.append(f2 + b2)
        if a.repeat <= 0:  # no timing loop: time the first autodiff rollouts instead
            t_leg, t_fix = [f_leg + b_leg], [f_fix + b_fix]
        block["ad_step_time_source"] = "repeat loop (min)" if a.repeat > 0 else "first AD run"
        block["ad_step_s_legacy_min"] = min(t_leg)
        block["ad_step_s_fixed_min"] = min(t_fix)
        block["ad_step_s_legacy_all"] = t_leg
        block["ad_step_s_fixed_all"] = t_fix
        block["rel_ad_step_time_fixed_vs_legacy"] = min(t_fix) / min(t_leg)
        # the loss normalisation divides by r_over_l through a plain float copy: the r_over_l
        # gradient of the autograd path omits the d(1/r)/dr term.  FD of the raw force shows it.
        cfg0, _ = build(torch.float32, {}, L, steps, solver)
        n0 = 0.5 * cfg0.rho0 * cfg0.u_in**2 * math.pi * 2.0 * cfg0.r_over_l * cfg0.L * cfg0.L
        base = float(getattr(SuboffConfig(), "r_over_l"))
        e = a.eps[0]
        fx = {}
        for tag, val in (("p", base * (1.0 + e)), ("m", base * (1.0 - e))):
            cd, _, _, _, _ = run_loss(torch.float32, {"r_over_l": val}, L, steps, solver, **fixed)
            cfgv, _ = build(torch.float32, {"r_over_l": val}, L, steps, solver)
            nv = 0.5 * cfgv.rho0 * cfgv.u_in**2 * math.pi * 2.0 * cfgv.r_over_l * cfgv.L * cfgv.L
            fx[tag] = cd * nv
        fd_fx = (fx["p"] - fx["m"]) / (2.0 * e * base) if OPTS["radial"] else float("nan")
        block["radial_normalisation_check"] = {
            "fd_d_fx_d_r_over_l": fd_fx,
            "ad_d_fx_d_r_over_l_fp64": ad_64f["r_over_l"] * n0,
            "rel": rel(ad_64f["r_over_l"] * n0, fd_fx),
            "cd_over_r_over_l": l_64f / base,
        }
        print(
            json.dumps(
                {
                    k: v
                    for k, v in block.items()
                    if k not in ("rows", "fx_history_legacy", "fx_history_fixed")
                }
            ),
            flush=True,
        )
        out["blocks"][solver] = block
        dump(out, a.out)
    print("PROBE_DONE", flush=True)


# --------------------------------------------------------------------------- #
# render: inject the tables of docs/suboff_ad_fp32_gradient.md from the JSON evidence
# --------------------------------------------------------------------------- #
def _load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _fmt(v, nd=6):
    if v is None:
        return "n/a"
    if isinstance(v, str):
        return v
    if isinstance(v, bool):
        return str(v)
    av = abs(v)
    if av != 0.0 and (av < 1e-3 or av >= 1e5):
        return f"{v:.3e}"
    return f"{v:.{nd}g}"


def _pct(v):
    return "n/a" if v is None else f"{100.0 * v:.3g}%"


def _row(cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _table(header, rows):
    return "\n".join([_row(header), _row(["---"] * len(header))] + [_row(r) for r in rows])


def _verify_rows(block, params=ACTIVE):
    return [r for r in block["rows"] if r["param"] in params]


def _table_repro(ev):
    rows = []
    ver = _load(os.path.join(ev, "verify_L12.json"))
    rep = _load(os.path.join(ev, "repro_L12.json"))
    for solver in ver["blocks"]:
        blk = ver["blocks"][solver]
        for r in _verify_rows(blk):
            rows.append(
                [
                    solver,
                    r["param"],
                    _fmt(r["ad32_legacy"]),
                    _fmt(r["ad32_fixed"]),
                    _fmt(r["ad64"]),
                    _fmt(r.get("fd32_0.01")),
                    _fmt(r.get("fd32_0.001")),
                    _pct(r["rel_ad32_legacy_vs_ad64"]),
                    _pct(r["rel_ad32_fixed_vs_ad64"]),
                    _pct(r.get("rel_ad32_fixed_vs_fd32_0.01")),
                    _pct(r.get("rel_ad32_fixed_vs_fd32_0.001")),
                ]
            )
    ws = rep["weight_stats"]
    head = [
        "solver",
        "parameter",
        "AD32 legacy",
        "AD32 fixed",
        "AD64",
        "FD32 h=1e-2",
        "FD32 h=1e-3",
        "AD32 legacy vs AD64",
        "AD32 fixed vs AD64",
        "AD32 fixed vs FD32 h=1e-2",
        "AD32 fixed vs FD32 h=1e-3",
    ]
    out = _table(head, rows)
    out += (
        "\n\n`r_over_l`: the finite difference of `Cd` contains the `-Cd / r_over_l` term of the "
        "normalisation, which is outside the autograd graph (section 7); the gradient of the raw "
        "force agrees with its finite difference to 1.5e-4 (L = 12)."
    )
    out += (
        "\n\nWeight census at L=12 (cells = %d): soft band 0<w<1 FP32 %d / FP64 %d; "
        "soft in FP64 but exactly saturated in FP32 %d; max |w32-w64| = %s.\n"
        % (
            ws["cells"],
            ws["soft_cells_fp32"],
            ws["soft_cells_fp64"],
            ws["soft_in_fp64_saturated_in_fp32"],
            _fmt(ws["max_abs_weight_diff"]),
        )
    )
    return out


def _table_bisection(ev):
    rows = []
    for f in ("mechanism_L12.json", "mechanism_L12_gemm.json"):
        d = _load(os.path.join(ev, f))
        for r in d["bisection"]:
            rows.append(
                [
                    d["solver"],
                    r["param"],
                    _fmt(r["ad32_chain32_up32"]),
                    _fmt(r["chain32_up64"]),
                    _fmt(r["chain64_up32"]),
                    _fmt(r["ad64_chain64_up64"]),
                    _pct(r["rel_ad32_vs_ad64"]),
                    _pct(r["rel_chain32_up64_vs_ad64"]),
                    _pct(r["rel_chain64_up32_vs_ad64"]),
                ]
            )
    head = [
        "solver",
        "parameter",
        "chain32 up32 (= AD32)",
        "chain32 up64",
        "chain64 up32",
        "chain64 up64 (= AD64)",
        "AD32 vs AD64",
        "chain32 up64 vs AD64",
        "chain64 up32 vs AD64",
    ]
    return _table(head, rows)


def _table_bins(ev, param="stern_len_mult"):
    d = _load(os.path.join(ev, "mechanism_L12.json"))
    rows = []
    for r in d["bin_table"]:
        if r["param"] != param or r["cells"] == 0:
            continue
        lo, hi = r["ratio_lo"], r["ratio_hi"]
        name = f"[{lo:g}, {hi:g})" if abs(hi) < 1e8 else f"[{lo:g}, inf)"
        rows.append(
            [
                name,
                r["cells"],
                r["soft_cells_fp32"],
                r["soft_cells_fp64"],
                _fmt(r["chain32_up32"]),
                _fmt(r["chain64_up64"]),
                _fmt(r["chain64_up32"]),
                _fmt(r["fp32_minus_fp64_chain"]),
            ]
        )
    head = [
        "phi/eps bin",
        "cells",
        "soft FP32",
        "soft FP64",
        "chain32 up32",
        "chain64 up64",
        "chain64 up32",
        "FP32 - FP64",
    ]
    return f"Parameter `{param}`, solver eager, L=12, 4 steps.\n\n" + _table(head, rows)


def _table_tangent(ev):
    d = _load(os.path.join(ev, "mechanism_L12.json"))
    rows = []
    for r in d["h3_tangent_mismatch"]:
        rows.append(
            [
                r["param"],
                r["cells_diff_gt_1e-3"],
                ",".join(str(x) for x in r["x_columns"]),
                _fmt(r["max_abs_diff"]),
                _fmt(r["sum_abs_diff"]),
                _fmt(r["sum_fp32_tangent"]),
                _fmt(r["sum_fp64_tangent"]),
            ]
        )
    head = [
        "parameter",
        "cells with abs diff > 1e-3",
        "x columns",
        "max abs diff",
        "sum abs diff",
        "sum dw32",
        "sum dw64",
    ]
    tip = d["tip_singularity"]
    extra = (
        "\n\nStern-tip argument `val = 1 - (3.2 x_ft - 44.733333)^2` at the tip plane x = %d: "
        "FP32 val = %s (sqrt derivative %s, d val/dx = %s); FP64 val = %s (sqrt derivative %s). "
        "Reverse pass of the plain map (upstream g = 1): largest intermediate gradient FP32 %s "
        "(sum |g| %s), FP64 %s (sum |g| %s).\n"
        % (
            tip["fp32"]["x_tip"],
            _fmt(tip["fp32"]["val"]),
            _fmt(tip["fp32"]["sqrt_derivative"]),
            _fmt(tip["fp32"]["d_val_d_x"]),
            _fmt(tip["fp64"]["val"]),
            _fmt(tip["fp64"]["sqrt_derivative"]),
            _fmt(d["reverse_profile"]["fp32"]["max_abs_intermediate_grad"]),
            _fmt(d["reverse_profile"]["fp32"]["max_sum_abs_intermediate_grad"]),
            _fmt(d["reverse_profile"]["fp64"]["max_abs_intermediate_grad"]),
            _fmt(d["reverse_profile"]["fp64"]["max_sum_abs_intermediate_grad"]),
        )
    )
    return _table(head, rows) + extra


def _table_remote(ev):
    import glob

    rows, times = [], []
    for f in sorted(glob.glob(os.path.join(ev, "remote_L*.json"))):
        d = _load(f)
        for solver, blk in d.get("blocks", {}).items():
            for r in _verify_rows(blk):
                rows.append(
                    [
                        _fmt(d["L"], 4),
                        d["steps"],
                        solver,
                        r["param"],
                        _fmt(r["ad32_legacy"]),
                        _fmt(r["ad32_fixed"]),
                        _fmt(r["ad64"]),
                        _fmt(r.get("fd32_0.01")),
                        _fmt(r.get("fd32_0.001")),
                        _pct(r["rel_ad32_legacy_vs_ad64"]),
                        _pct(r["rel_ad32_fixed_vs_ad64"]),
                        _pct(r.get("rel_ad32_fixed_vs_fd32_0.01")),
                        _pct(r.get("rel_ad32_fixed_vs_fd32_0.001")),
                    ]
                )
            times.append(
                [
                    _fmt(d["L"], 4),
                    d["steps"],
                    solver,
                    _fmt(blk["ad_step_s_legacy_min"], 4),
                    _fmt(blk["ad_step_s_fixed_min"], 4),
                    _pct(blk["rel_ad_step_time_fixed_vs_legacy"] - 1.0),
                    _fmt(blk["max_rel_fx_history_diff"]),
                    _fmt(max((r["rel_ad64_fixed_vs_legacy"] or 0.0) for r in _verify_rows(blk))),
                ]
            )
    head = [
        "L",
        "steps",
        "solver",
        "parameter",
        "AD32 legacy",
        "AD32 fixed",
        "AD64",
        "FD32 h=1e-2",
        "FD32 h=1e-3",
        "legacy vs AD64",
        "fixed vs AD64",
        "fixed vs FD32 h=1e-2",
        "fixed vs FD32 h=1e-3",
    ]
    head2 = [
        "L",
        "steps",
        "solver",
        "AD run s legacy",
        "AD run s fixed",
        "overhead",
        "max rel fx history diff",
        "max rel AD64 fixed vs legacy",
    ]
    return _table(head, rows) + "\n\n" + _table(head2, times)


def _table_timing(ev):
    rows = []
    d = _load(os.path.join(ev, "verify_L12.json"))
    for solver, blk in d["blocks"].items():
        rows.append(
            [
                "container, 4 threads",
                _fmt(d["L"], 4),
                d["steps"],
                solver,
                _fmt(blk["ad_step_s_legacy_min"], 4),
                _fmt(blk["ad_step_s_fixed_min"], 4),
                _pct(blk["rel_ad_step_time_fixed_vs_legacy"] - 1.0),
                _fmt(blk["max_rel_fx_history_diff"]),
                _fmt(max((r["rel_ad64_fixed_vs_legacy"] or 0.0) for r in _verify_rows(blk))),
            ]
        )
    head = [
        "machine",
        "L",
        "steps",
        "solver",
        "AD run s legacy",
        "AD run s fixed",
        "overhead",
        "max rel fx history diff",
        "max rel AD64 fixed vs legacy",
    ]
    return _table(head, rows)


RENDERERS = {
    "repro": _table_repro,
    "bisection": _table_bisection,
    "bins_stern": _table_bins,
    "tangent": _table_tangent,
    "remote": _table_remote,
    "timing": _table_timing,
}


def cmd_render(a):
    with open(a.doc, encoding="utf-8") as fh:
        text = fh.read()
    for name, fn in RENDERERS.items():
        begin, end = f"<!-- BEGIN table:{name} -->", f"<!-- END table:{name} -->"
        if begin not in text or end not in text:
            print(f"skip {name}: marker missing", flush=True)
            continue
        i, j = text.index(begin), text.index(end)
        text = text[: i + len(begin)] + "\n" + fn(a.evidence) + "\n" + text[j:]
        print(f"rendered {name}", flush=True)
    with open(a.doc, "w", encoding="utf-8") as fh:
        fh.write(text)


def dump(obj, path):
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2, sort_keys=True)
            fh.write("\n")
        print(f"wrote {path}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("repro", "mechanism", "verify"):
        s = sub.add_parser(name)
        s.add_argument("--L", type=float, default=12.0)
        s.add_argument("--steps", type=int, default=4)
        s.add_argument("--solvers", nargs="+", default=["gemm", "eager"])
        s.add_argument("--solver", default="eager")
        s.add_argument("--eps", nargs="+", type=float, default=[1e-2, 1e-3])
        s.add_argument("--threads", type=int, default=4)
        s.add_argument("--out", default="")
        s.add_argument("--no-fd64", action="store_true")
        s.add_argument("--repeat", type=int, default=3)
        s.add_argument("--checkpoint", action="store_true", help="gradient checkpointing per step")
        s.add_argument("--params", nargs="+", default=list(ACTIVE), help="FD parameters of verify")
        s.add_argument(
            "--no-radial", action="store_true", help="skip the r_over_l normalisation check"
        )
        s.add_argument(
            "--skip-fp64-legacy", action="store_true", help="skip the legacy float64 rollout"
        )
    r = sub.add_parser("render", help="inject the doc tables from the JSON evidence")
    r.add_argument("--doc", default="docs/suboff_ad_fp32_gradient.md")
    r.add_argument("--evidence", default="docs/evidence/adw32")
    a = p.parse_args(argv)
    if a.cmd == "render":
        cmd_render(a)
        return 0
    torch.set_num_threads(a.threads)
    OPTS["checkpoint"] = bool(a.checkpoint)
    OPTS["params"] = tuple(a.params)
    OPTS["radial"] = not a.no_radial
    OPTS["fp64_legacy"] = not a.skip_fp64_legacy
    if a.cmd == "repro":
        cmd_repro(a)
    elif a.cmd == "mechanism":
        cmd_mechanism(a)
    else:
        cmd_verify(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
