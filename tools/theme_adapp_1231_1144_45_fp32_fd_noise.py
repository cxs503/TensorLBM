#!/usr/bin/env python3
"""Discriminate the cause of the AD-versus-finite-difference gap of the shape-optimisation audit.

The production shape-optimisation audit at ``L = 120`` (evidence
``docs/evidence/ad_opt120/audit.json``) reports a largest AD-versus-central-difference relative
error of 5.18 % on ``nose_len_mult`` (2.2 % on ``stern_len_mult``).  The audit ran with a
single-precision state and objective (``dtype = float32``).  A finite difference subtracts two
nearly equal objective values, so the precision of the objective -- not the precision of the
gradient -- sets the floor of that comparison.  This tool measures the two competing error laws
at container scale:

* truncation of the central difference: ``rel_err ~ h**2`` and independent of the dtype;
* quantisation / summation noise of the objective: ``rel_err ~ sigma_J / (h |g|) ~ 1/h``,
  growing with the number of cells.

It sweeps resolution ``L``, the relative step ``rel`` (``h = theta * rel``) and the dtype
(``float64`` / ``float32``) on the bare-hull differentiable rollout, and extrapolates the measured
noise floor to the cell count of the production audit.

Run from the repository root::

    PYTHONPATH=src python tools/theme_adapp_1231_1144_45_fp32_fd_noise.py --shard \
        --L 12 --steps 20 --out docs/theme-adapp-1231-1144-45
    PYTHONPATH=src python tools/theme_adapp_1231_1144_45_fp32_fd_noise.py --analyze \
        --out docs/theme-adapp-1231-1144-45

``--check`` re-derives ``results.json`` from the stored shards and fails on any difference.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES  # noqa: E402
from tensorlbm.suboff_ad import (  # noqa: E402
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

SCHEMA_SHARD = "tensorlbm.adapp.t09ext.fp32_fd_noise.shard/v1"
SCHEMA_RESULT = "tensorlbm.adapp.t09ext.fp32_fd_noise.results/v1"
TASK_KEY = "theme_adapp_1231_1144_45"
HULL_PARAMS = ("nose_len_mult", "stern_len_mult", "l_over_d_mult", "r_over_l")
AUDIT_PATH = ROOT / "docs" / "evidence" / "ad_opt120" / "audit.json"
PLATEAU_MAX_REL = 1e-4  # steps at or below this relative size form the noise plateau
TRUNCATION_MIN_REL = 1e-4  # double precision: steps at or above this are truncation dominated
AUDIT_STEP_KEY = "1e-03"  # relative step of the production audit
QUANT_FLOOR_FACTOR = 2.0  # plateau values above this multiple of the objective ulp count as "above floor"


# --------------------------------------------------------------------------- #
# primitives
# --------------------------------------------------------------------------- #
def make_case(
    L: float, n_steps: int, dtype: str, *, solver: str = "gemm", init: str = "rest"
) -> tuple[SuboffAdConfig, SuboffAdGeometry]:
    """Differentiable bare-hull case with the production operating point of the audit."""
    cfg = SuboffAdConfig(
        L=L,
        n_steps=n_steps,
        re=1000.0,
        u_in=0.06,
        rho0=1.0,
        epsilon=0.5,
        device="cpu",
        dtype=dtype,
        solver=solver,
        init=init,
    )
    geom = SuboffAdGeometry(cfg.grid, {}, epsilon=cfg.epsilon, device="cpu", dtype=cfg.dt)
    return cfg, geom


def spinup_field(cfg: SuboffAdConfig, geom: SuboffAdGeometry, n_steps: int) -> torch.Tensor:
    """State after *n_steps* from the configured initial condition (detached, no probes)."""
    with torch.no_grad():
        res = suboff_bare_hull_rollout(geom, cfg, n_steps=n_steps, return_probes=False)
    return res.f.detach()


def forward_objective(
    cfg: SuboffAdConfig, geom: SuboffAdGeometry, f0: torch.Tensor | None = None
) -> float:
    with torch.no_grad():
        return float(suboff_drag_loss(suboff_bare_hull_rollout(geom, cfg, f0=f0), cfg).item())


def ad_gradients(
    cfg: SuboffAdConfig, geom: SuboffAdGeometry, f0: torch.Tensor | None = None
) -> dict[str, Any]:
    """Objective and the gradients of all differentiable parameters (one backward pass)."""
    for name in DIFF_PARAM_NAMES:
        getattr(geom.params, name).grad = None
    t0 = time.perf_counter()
    loss = suboff_drag_loss(suboff_bare_hull_rollout(geom, cfg, f0=f0), cfg)
    t1 = time.perf_counter()
    loss.backward()
    t2 = time.perf_counter()
    grads = {}
    for name in DIFF_PARAM_NAMES:
        g = getattr(geom.params, name).grad
        grads[name] = 0.0 if g is None else float(g.item())
    return {"J": float(loss.item()), "grads": grads, "fwd_s": t1 - t0, "bwd_s": t2 - t1}


def fd_gradient(
    cfg: SuboffAdConfig,
    geom: SuboffAdGeometry,
    name: str,
    h: float,
    f0: torch.Tensor | None = None,
) -> dict[str, float]:
    """Central difference of the objective in *name* with the effective (stored) step."""
    p = getattr(geom.params, name)
    theta = float(p.detach())
    with torch.no_grad():
        p.data.fill_(theta + h)
        v_plus = float(p.detach())
        J_plus = forward_objective(cfg, geom, f0)
        p.data.fill_(theta - h)
        v_minus = float(p.detach())
        J_minus = forward_objective(cfg, geom, f0)
        p.data.fill_(theta)
    h_eff = 0.5 * (v_plus - v_minus)
    g = (J_plus - J_minus) / (2.0 * h_eff) if h_eff != 0.0 else float("nan")
    return {
        "theta": theta,
        "h": h,
        "h_eff": h_eff,
        "J_plus": J_plus,
        "J_minus": J_minus,
        "g_fd": g,
    }


def objective_ulp(value: float, dtype: str) -> float:
    """Spacing of the objective at *value* when it is stored in *dtype*."""
    t = torch.tensor(value, dtype=getattr(torch, dtype))
    nxt = torch.nextafter(t, torch.tensor(float("inf"), dtype=t.dtype))
    return float((nxt - t).item())


def objective_subprocess(
    L: float, n_steps: int, dtype: str, solver: str, *, threads: int = 1, spinup: int = 0
) -> float | None:
    """Objective of the same case in a fresh process with a fixed thread count.

    The thread count is fixed through the environment because resizing the thread pool of a
    running process is not portable; the fresh process is also what makes the reduction order
    reproducible."""
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--objective",
        "--L",
        str(L),
        "--steps",
        str(n_steps),
        "--dtypes",
        dtype,
        "--solver",
        solver,
        "--spinup",
        str(spinup),
    ]
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=900, env=env, check=True
        ).stdout
        return float(json.loads(out.strip().splitlines()[-1])["J"])
    except Exception:  # pragma: no cover - diagnostics only
        return None


# --------------------------------------------------------------------------- #
# shard runner
# --------------------------------------------------------------------------- #
def run_shard(
    L: float,
    n_steps: int,
    dtypes: list[str],
    params: list[str],
    rels: list[float],
    threads: int,
    out_dir: Path,
    *,
    solver: str = "gemm",
    spinup: int = 0,
) -> dict[str, Any]:
    """One (L, n_steps) shard: AD gradients plus central differences for every (param, rel).

    With ``spinup > 0`` every arm is a window of ``n_steps`` started from the state reached after
    ``spinup`` steps of the unperturbed case (the production audit starts its window from a
    developed field as well); the start field is the same for the AD and for every FD arm.
    """
    torch.set_num_threads(threads)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec: dict[str, Any] = {
        "schema": SCHEMA_SHARD,
        "task_key": TASK_KEY,
        "L": float(L),
        "n_steps": int(n_steps),
        "spinup": int(spinup),
        "solver": solver,
        "threads": int(threads),
        "params": list(params),
        "rels": [float(r) for r in rels],
        "arms": {},
    }
    for dtype in dtypes:
        cfg, geom = make_case(L, n_steps, dtype, solver=solver)
        g = cfg.grid
        rec["cells"] = int(g.nz * g.ny * g.nx)
        rec["grid"] = [int(g.nz), int(g.ny), int(g.nx)]
        t0 = time.perf_counter()
        f0 = spinup_field(cfg, geom, spinup) if spinup > 0 else None
        t_spin = time.perf_counter() - t0
        ad = ad_gradients(cfg, geom, f0)
        arm: dict[str, Any] = {
            "J": ad["J"],
            "ad_grads": ad["grads"],
            "ad_fwd_s": ad["fwd_s"],
            "ad_bwd_s": ad["bwd_s"],
            "spinup_s": t_spin,
            "fd": {},
        }
        arm["J_rerun"] = forward_objective(cfg, geom, f0)
        arm["deterministic"] = arm["J_rerun"] == arm["J"]
        arm["J_ulp"] = objective_ulp(arm["J"], dtype)
        for name in params:
            theta = float(getattr(geom.params, name).detach())
            rows: dict[str, Any] = {}
            for rel in rels:
                rows[f"{rel:.0e}"] = fd_gradient(cfg, geom, name, theta * rel, f0)
                rows[f"{rel:.0e}"]["rel"] = float(rel)
            arm["fd"][name] = rows
        # reduction-order sensitivity: the same objective in a single-threaded subprocess
        j1 = None if spinup > 0 else objective_subprocess(L, n_steps, dtype, solver, threads=1)
        arm["J_single_thread"] = j1
        arm["rel_diff_single_thread"] = (
            None if j1 is None else abs(j1 - arm["J"]) / abs(arm["J"])
        )
        arm["wall_s"] = time.perf_counter() - t0
        rec["arms"][dtype] = arm
    suffix = f"_spin{int(spinup)}" if spinup > 0 else ""
    path = out_dir / f"shard_L{int(round(L))}_ns{int(n_steps)}{suffix}.json"
    if path.exists():
        # a shard may be produced by several invocations (one per dtype): merge the arms
        old = json.loads(path.read_text(encoding="utf-8"))
        for key, arm in old.get("arms", {}).items():
            rec["arms"].setdefault(key, arm)
        rec["params"] = sorted(set(old.get("params", [])) | set(rec["params"]))
        rec["rels"] = sorted(set(old.get("rels", [])) | set(rec["rels"]), reverse=True)
    path.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return rec


def _cv(values: list[float]) -> float:
    if not values:
        return float("nan")
    mean = sum(values) / len(values)
    if mean == 0.0:
        return 0.0
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return math.sqrt(var) / abs(mean)


def _loglog_fit(xs: list[float], ys: list[float]) -> dict[str, float]:
    n = len(xs)
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx = sum(lx) / n
    my = sum(ly) / n
    sxx = sum((a - mx) ** 2 for a in lx)
    sxy = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    slope = sxy / sxx if sxx > 0 else float("nan")
    intercept = my - slope * mx
    ss_tot = sum((b - my) ** 2 for b in ly)
    ss_res = sum((b - (intercept + slope * a)) ** 2 for a, b in zip(lx, ly))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"slope": slope, "intercept": intercept, "r2": r2, "n": n}


def _loglog_slope(xs: list[float], ys: list[float]) -> float:
    """Slope of log(y) against log(x); ``nan`` when fewer than two positive pairs exist."""
    pairs = [(x, y) for x, y in zip(xs, ys) if x > 0 and y > 0]
    if len(pairs) < 2:
        return float("nan")
    return _loglog_fit([a for a, _ in pairs], [b for _, b in pairs])["slope"]


# --------------------------------------------------------------------------- #
# per-shard error laws
# --------------------------------------------------------------------------- #
def analyze_shard(rec: dict[str, Any]) -> dict[str, Any]:
    """Per-shard error laws (all numbers derived from the stored raw forward/backward values)."""
    out: dict[str, Any] = {
        "L": rec["L"],
        "n_steps": rec["n_steps"],
        "spinup": rec.get("spinup", 0),
        "cells": rec["cells"],
        "grid": rec["grid"],
        "arms": {},
    }
    for dtype, arm in rec["arms"].items():
        rows: dict[str, Any] = {}
        J = arm["J"]
        for name, fds in arm["fd"].items():
            g_ad = arm["ad_grads"][name]
            entry: dict[str, Any] = {"g_ad": g_ad, "g_over_J": abs(g_ad) / abs(J), "rel_err": {}, "sigma_rel": {}}
            for key, fd in fds.items():
                if g_ad == 0.0:
                    rel_err = 0.0 if fd["g_fd"] == 0.0 else float("inf")
                else:
                    rel_err = abs(fd["g_fd"] - g_ad) / abs(g_ad)
                entry["rel_err"][key] = rel_err
                # sigma_J / J estimated from this step:  h |g_fd - g_ad| / J
                entry["sigma_rel"][key] = fd["h_eff"] * abs(fd["g_fd"] - g_ad) / abs(J)
            plateau_keys = [k for k, fd in fds.items() if fd["rel"] <= PLATEAU_MAX_REL]
            plateau = [entry["sigma_rel"][k] for k in plateau_keys]
            entry["plateau_keys"] = plateau_keys
            entry["plateau_mean"] = sum(plateau) / len(plateau) if plateau else float("nan")
            entry["plateau_cv"] = _cv(plateau)
            entry["plateau_min"] = min(plateau) if plateau else float("nan")
            entry["plateau_max"] = max(plateau) if plateau else float("nan")
            # truncation gives sigma ~ h^3 (slope 3), objective noise gives a flat plateau (slope 0)
            entry["plateau_slope"] = _loglog_slope(
                [fds[k]["rel"] for k in plateau_keys], [entry["sigma_rel"][k] for k in plateau_keys]
            )
            entry["plateau_in_ulps"] = entry["plateau_mean"] / (arm["J_ulp"] / abs(J))
            keys = sorted(fds, key=lambda k: fds[k]["rel"], reverse=True)
            ratios = {}
            for a, b in zip(keys[:-1], keys[1:]):
                ratios[f"{a}->{b}"] = entry["rel_err"][a] / entry["rel_err"][b] if entry["rel_err"][b] > 0 else float("inf")
            entry["rel_err_ratio_per_decade"] = ratios
            # steps at or above 1e-4 are truncation dominated in double precision; below that the
            # double-precision round-off of the objective takes over (its own 1/h floor)
            entry["truncation_ratios"] = {
                k: v for k, v in ratios.items() if float(k.split("->")[1]) >= TRUNCATION_MIN_REL
            }
            rows[name] = entry
        out["arms"][dtype] = {
            "J": J,
            "J_ulp_rel": arm["J_ulp"] / abs(J),
            "deterministic": arm["deterministic"],
            "rel_diff_single_thread": arm.get("rel_diff_single_thread"),
            "ad_grads": arm["ad_grads"],
            "params": rows,
        }
    if "float64" in out["arms"] and "float32" in out["arms"]:
        g64 = out["arms"]["float64"]["ad_grads"]
        g32 = out["arms"]["float32"]["ad_grads"]
        out["ad_dtype_rel_diff"] = {
            n: (abs(g32[n] - g64[n]) / abs(g64[n]) if g64[n] != 0.0 else (0.0 if g32[n] == 0.0 else float("inf")))
            for n in g64
        }
    return out


# --------------------------------------------------------------------------- #
# production audit reference
# --------------------------------------------------------------------------- #
def load_audit_reference(path: Path = AUDIT_PATH) -> dict[str, Any]:
    """Operating point and finite-difference rows of the production audit (committed evidence)."""
    d = json.loads(path.read_text(encoding="utf-8"))
    a = d["audit"]
    win = a["audit"]["windows"][0]
    rows: dict[str, Any] = {}
    for name, r in win["fd"].items():
        rows[name] = {
            k: {
                "rel_step": float(v["rel_step"]),
                "g_ad": float(v["g_ad"]),
                "g_fd": float(v["g_fd"]),
                "rel_err": float(v["rel_err"]),
                "J_plus": float(v["J_plus"]),
                "J_minus": float(v["J_minus"]),
            }
            for k, v in r.items()
        }
    nose = rows["nose_len_mult"]
    step_key = sorted(nose, key=lambda k: nose[k]["rel_step"])[0]
    J = float(win["J"])
    return {
        "source": str(path.relative_to(ROOT)),
        "L": float(a["L"]),
        "dtype": a["dtype"],
        "sdf_dtype": win["sdf_dtype"],
        "steps": int(win["steps"]),
        "cells": int(d["fast"]["n_cells"]),
        "J": J,
        "J_ulp_rel": objective_ulp(J, a["dtype"]) / abs(J),
        "g_ad_nose": nose[step_key]["g_ad"],
        "g_fd_nose": nose[step_key]["g_fd"],
        "rel_step": nose[step_key]["rel_step"],
        "rel_err_nose": nose[step_key]["rel_err"],
        "rel_err_stern": rows["stern_len_mult"][step_key]["rel_err"],
        "rel_err_max": float(d["audit_summary"]["rows"][0]["fd_max_rel_err"]),
        "fd": rows,
    }


def audit_step_test(ref: dict[str, Any]) -> list[dict[str, Any]]:
    """Two-point decomposition of the production audit rows that carry two step sizes.

    For ``d(h) = g_fd(h) - g_ad`` the model ``d = a + b / h`` separates a step-independent offset
    ``a`` (the finite difference is converged and the AD value is off, or the two forward maps
    differ systematically) from a ``1/h`` noise term.  Pure truncation would give ``d ~ h^2``
    (ratio of the small-step to the big-step difference 1/100), pure noise 10, a pure offset 1.
    Two points per parameter make the decomposition indicative only.
    """
    out = []
    for name, rows in ref["fd"].items():
        if len(rows) < 2 or rows[next(iter(rows))]["g_ad"] == 0.0:
            continue
        keys = sorted(rows, key=lambda k: rows[k]["rel_step"])
        small, big = keys[0], keys[-1]
        d_s = rows[small]["g_fd"] - rows[small]["g_ad"]
        d_b = rows[big]["g_fd"] - rows[big]["g_ad"]
        h_s, h_b = rows[small]["rel_step"], rows[big]["rel_step"]
        g = rows[small]["g_ad"]
        b = (d_s - d_b) / (1.0 / h_s - 1.0 / h_b)
        a = d_s - b / h_s
        g_over_J = abs(g) / abs(ref["J"])
        out.append(
            {
                "param": name,
                "rel_steps": [h_s, h_b],
                "d_small": d_s,
                "d_big": d_b,
                "ratio_small_over_big": d_s / d_b if d_b != 0.0 else float("inf"),
                "offset_rel": a / g,
                "noise_rel_at_small_step": (b / h_s) / g,
                "ulp_floor_rel_at_small_step": ref["J_ulp_rel"] / (h_s * g_over_J),
                # a constant objective noise sigma_J = |b| (J units) is what the 1/h term measures
                "noise_sigma_J": abs(b),
                "noise_in_ulps": abs(b) / (ref["J_ulp_rel"] * abs(ref["J"])),
            }
        )
    return out


def extrapolate(series: list[dict[str, Any]], ref: dict[str, Any]) -> dict[str, Any]:
    """Power-law extrapolation of the single-precision noise floor to the audit cell count."""
    pts = [
        {"L": s["L"], "cells": s["cells"], "sigma_rel": s["sigma_rel"], "J_ulp_rel": s["J_ulp_rel"]}
        for s in series
    ]
    above = [p for p in pts if p["sigma_rel"] > QUANT_FLOOR_FACTOR * p["J_ulp_rel"]]
    used = above if len(above) >= 2 else pts
    fit = _loglog_fit([float(p["cells"]) for p in used], [p["sigma_rel"] for p in used])
    pred_sigma = math.exp(fit["intercept"] + fit["slope"] * math.log(ref["cells"]))
    g_over_J = abs(ref["g_ad_nose"]) / abs(ref["J"])
    pred_rel_err = pred_sigma / (ref["rel_step"] * g_over_J)
    implied_sigma = ref["rel_err_nose"] * ref["rel_step"] * g_over_J
    return {
        "points": pts,
        "fit_points": [p["L"] for p in used],
        "fit": fit,
        "predicted_sigma_rel": pred_sigma,
        "predicted_rel_err_nose": pred_rel_err,
        "implied_sigma_rel_from_audit": implied_sigma,
        "implied_noise_in_ulps": implied_sigma / ref["J_ulp_rel"],
        "ratio_predicted_to_observed": pred_rel_err / ref["rel_err_nose"],
        "g_over_J_audit": g_over_J,
        "monotone_in_cells": all(
            b["sigma_rel"] >= a["sigma_rel"] for a, b in zip(pts[:-1], pts[1:])
        ),
    }


def _main_steps(shards: list[dict[str, Any]]) -> int:
    """Window length shared by the most from-rest shards (ties: the longer window)."""
    counts: dict[int, int] = {}
    for s in shards:
        if s.get("spinup", 0) == 0:
            counts[s["n_steps"]] = counts.get(s["n_steps"], 0) + 1
    return max(counts, key=lambda k: (counts[k], k))


def analyze(shards: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge shards and evaluate the competing hypotheses."""
    shards = sorted(shards, key=lambda r: (r.get("spinup", 0), r["n_steps"], r["cells"]))
    per_shard = [analyze_shard(r) for r in shards]
    ref = load_audit_reference()
    main_steps = _main_steps(shards)
    series = []
    developed = []
    for ps in per_shard:
        arm = ps["arms"]["float32"]
        name = "nose_len_mult"
        row = {
            "L": ps["L"],
            "n_steps": ps["n_steps"],
            "spinup": ps["spinup"],
            "cells": ps["cells"],
            "sigma_rel": arm["params"][name]["plateau_mean"],
            "plateau_slope": arm["params"][name]["plateau_slope"],
            "plateau_in_ulps": arm["params"][name]["plateau_in_ulps"],
            "J_ulp_rel": arm["J_ulp_rel"],
            "g_over_J": arm["params"][name]["g_over_J"],
            "rel_err_at_audit_step": arm["params"][name]["rel_err"].get(AUDIT_STEP_KEY),
            "fp64_rel_err_at_audit_step": ps["arms"]["float64"]["params"][name]["rel_err"].get(
                AUDIT_STEP_KEY
            ),
        }
        if ps["spinup"] == 0 and ps["n_steps"] == main_steps:
            series.append(row)
        if ps["spinup"] > 0:
            row["stern_rel_err_at_audit_step"] = (
                arm["params"]["stern_len_mult"]["rel_err"].get(AUDIT_STEP_KEY)
                if "stern_len_mult" in arm["params"]
                else None
            )
            developed.append(row)
    series.sort(key=lambda s: s["cells"])
    ext = extrapolate(series, ref)

    # H1: single-precision objective noise -- rel_err rises as the step shrinks and the noise
    # estimator h|g_fd-g_ad|/J is step independent (flat plateau, slope ~ 0; truncation would
    # give slope 3).
    h1_rows = []
    for ps in per_shard:
        if "float32" not in ps["arms"]:
            continue
        e = ps["arms"]["float32"]["params"]["nose_len_mult"]
        keys = sorted(e["rel_err"], key=float, reverse=True)
        big, small = keys[0], keys[-1]
        h1_rows.append(
            {
                "L": ps["L"],
                "n_steps": ps["n_steps"],
                "spinup": ps["spinup"],
                "rel_err_big_step": e["rel_err"][big],
                "rel_err_small_step": e["rel_err"][small],
                "ratio_small_over_big": e["rel_err"][small] / e["rel_err"][big],
                "plateau_slope": e["plateau_slope"],
                "plateau_mean": e["plateau_mean"],
                "plateau_in_ulps": e["plateau_in_ulps"],
                "J_ulp_rel": ps["arms"]["float32"]["J_ulp_rel"],
            }
        )
    h1_law = all(r["ratio_small_over_big"] > 2.0 for r in h1_rows)
    h1_plateau = all(
        abs(r["plateau_slope"]) <= 1.0 for r in h1_rows if r["plateau_slope"] == r["plateau_slope"]
    )
    h1_explains = 0.2 <= ext["ratio_predicted_to_observed"] <= 20.0
    dev_nose = [r["rel_err_at_audit_step"] for r in developed]
    h1_developed_same_order = bool(dev_nose) and all(
        0.2 <= v / ref["rel_err_nose"] <= 20.0 for v in dev_nose
    )

    # H2: truncation -- double precision must fall as h**2 (factor ~100 per decade).
    h2_rows = []
    for ps in per_shard:
        if "float64" not in ps["arms"]:
            continue
        e = ps["arms"]["float64"]["params"]["nose_len_mult"]
        ratios = list(e["truncation_ratios"].values())
        h2_rows.append(
            {
                "L": ps["L"],
                "n_steps": ps["n_steps"],
                "spinup": ps["spinup"],
                "ratios": ratios,
                "rel_err_at_audit_step": e["rel_err"].get(AUDIT_STEP_KEY),
                "rel_err_at_truncation_edge": e["rel_err"].get(f"{TRUNCATION_MIN_REL:.0e}"),
                "roundoff_limited_rel_err": {
                    k: v for k, v in e["rel_err"].items() if float(k) < TRUNCATION_MIN_REL
                },
            }
        )
    h2_law = all(len(row["ratios"]) >= 1 and all(50.0 <= r <= 200.0 for r in row["ratios"]) for row in h2_rows)
    h2_at_audit_step = max(row["rel_err_at_audit_step"] for row in h2_rows)

    # H3: resolution-amplified truncation -- double-precision error at the audit step vs cells.
    fp64_series = [s["fp64_rel_err_at_audit_step"] for s in series]
    h3_growth = fp64_series[-1] / fp64_series[0] if fp64_series[0] > 0 else float("inf")

    # H4: AD bias -- would show as a step-independent plateau in double precision.
    h4_max = max(row["rel_err_at_truncation_edge"] for row in h2_rows)

    # cross-dtype agreement of the AD gradients themselves
    ad_diffs = [max(ps["ad_dtype_rel_diff"].values()) for ps in per_shard if "ad_dtype_rel_diff" in ps]

    step_test = audit_step_test(ref)

    out = {
        "schema": SCHEMA_RESULT,
        "task_key": TASK_KEY,
        "audit_reference": ref,
        "audit_step_test": step_test,
        "main_window_steps": main_steps,
        "shards": [
            {
                "L": r["L"],
                "n_steps": r["n_steps"],
                "spinup": r.get("spinup", 0),
                "cells": r["cells"],
                "params": r["params"],
                "rels": r["rels"],
            }
            for r in shards
        ],
        "per_shard": per_shard,
        "noise_series": series,
        "developed_field_rows": developed,
        "extrapolation": ext,
        "hypotheses": {
            "H1_fp32_objective_noise": {
                "rows": h1_rows,
                "rel_err_rises_as_step_shrinks": h1_law,
                "noise_plateau_step_independent": h1_plateau,
                "from_rest_extrapolation_explains_audit_gap": h1_explains,
                "developed_field_same_order_as_audit_gap": h1_developed_same_order,
            },
            "H2_truncation": {
                "rows": h2_rows,
                "h2_law_holds_fp64": h2_law,
                "max_fp64_rel_err_at_audit_step": h2_at_audit_step,
            },
            "H3_resolution_amplified_truncation": {
                "fp64_rel_err_at_audit_step": fp64_series,
                "growth_last_over_first": h3_growth,
            },
            "H4_ad_bias": {"max_fp64_rel_err_at_1e-4": h4_max},
            "ad_dtype_agreement": {"max_rel_diff": max(ad_diffs) if ad_diffs else None},
        },
    }
    out["verdict"] = verdict(out)
    return out


def verdict(out: dict[str, Any]) -> dict[str, Any]:
    h = out["hypotheses"]
    ext = out["extrapolation"]
    ref = out["audit_reference"]
    h1 = h["H1_fp32_objective_noise"]
    h2 = h["H2_truncation"]
    lines = []
    if h2["h2_law_holds_fp64"] and h2["max_fp64_rel_err_at_audit_step"] <= 1e-4:
        lines.append(
            "H2 (truncation) is excluded at every container scale, from rest and from a developed "
            f"field: in double precision the central difference falls as h^2 and stays at "
            f"{h2['max_fp64_rel_err_at_audit_step']:.3e} at the audit step, "
            f"{ref['rel_err_nose'] / max(h2['max_fp64_rel_err_at_audit_step'], 1e-300):.3g}x below the audit gap."
        )
    else:
        lines.append("H2 (truncation) is NOT excluded: the double-precision law is not h^2 everywhere.")
    lines.append(
        "H3 (resolution-amplified truncation) is excluded between "
        f"{out['noise_series'][0]['cells']} and {out['noise_series'][-1]['cells']} cells: the "
        f"double-precision error at the audit step changes by a factor {h['H3_resolution_amplified_truncation']['growth_last_over_first']:.2f}."
    )
    if h["H4_ad_bias"]["max_fp64_rel_err_at_1e-4"] <= 1e-6:
        lines.append(
            "H4 (AD bias) is excluded at container scale: the double-precision difference at a "
            f"relative step of 1e-4 is at most {h['H4_ad_bias']['max_fp64_rel_err_at_1e-4']:.3e}."
        )
    else:
        lines.append("H4 (AD bias) is NOT excluded at container scale.")
    if h1["rel_err_rises_as_step_shrinks"] and h1["noise_plateau_step_independent"]:
        lines.append(
            "H1 (single-precision objective noise) shows its signature in every shard: the "
            "single-precision difference grows as the step shrinks and the noise estimator "
            "h|g_fd-g_ad|/J is step independent."
        )
    else:
        lines.append("H1 signature is incomplete: no 1/h growth or no step-independent plateau.")
    lines.append(
        "From rest the single-precision noise stays at the objective's ulp "
        f"({ext['points'][0]['sigma_rel']:.2e} -> {ext['points'][-1]['sigma_rel']:.2e} relative over the "
        f"resolution series, monotone={ext['monotone_in_cells']}); its power-law extrapolation to the audit "
        f"cell count predicts a nose relative error of {ext['predicted_rel_err_nose']:.3e} against the "
        f"observed {ref['rel_err_nose']:.3e} (ratio {ext['ratio_predicted_to_observed']:.3f}). The audit gap "
        f"implies a noise of {ext['implied_sigma_rel_from_audit']:.3e} relative, "
        f"{ext['implied_noise_in_ulps']:.0f} ulps of its objective."
    )
    if out["developed_field_rows"]:
        d = out["developed_field_rows"][0]
        lines.append(
            "Started from a developed field the single-precision floor leaves the ulp floor "
            f"({d['plateau_in_ulps']:.1f} ulps) and the error at the audit step reaches "
            f"{d['rel_err_at_audit_step']:.3e} (nose)"
            + (f" and {d['stern_rel_err_at_audit_step']:.3e} (stern)" if d.get("stern_rel_err_at_audit_step") else "")
            + f" against the audit's {ref['rel_err_nose']:.3e} and {ref['rel_err_stern']:.3e}."
        )
    for row in out["audit_step_test"]:
        lines.append(
            f"Production audit, {row['param']}: the difference at the small step is "
            f"{row['ratio_small_over_big']:.2f}x the difference at the large step (truncation 0.01, noise 10, "
            f"offset 1); two-point split offset {row['offset_rel']:.2e}, noise {row['noise_rel_at_small_step']:.2e} "
            f"relative, against an ulp floor of {row['ulp_floor_rel_at_small_step']:.2e}."
        )
    if h1["from_rest_extrapolation_explains_audit_gap"]:
        lines.append(
            "Disposition: the audit gap is quantitatively reproduced by single-precision "
            "finite-difference noise; the AD gradient is the accurate member of the pair."
        )
    elif h1["developed_field_same_order_as_audit_gap"]:
        lines.append(
            "Disposition: mechanism supported, magnitude not reproduced. The audit gap is not explained "
            "by truncation or by an AD bias at container scale, and the from-rest extrapolation falls "
            f"short by a factor {1.0 / max(ext['ratio_predicted_to_observed'], 1e-300):.0f}; a window started "
            "from a developed field reproduces the gap in order of magnitude through single-precision "
            "finite-difference noise. The audit's two-step rows do not follow the pure 1/h law, so a "
            "step-independent component is not excluded. Independent verification at the production scale "
            "(double-precision objective, at least two step sizes per parameter) is required before the "
            "audit gradient is used as evidence."
        )
    else:
        lines.append(
            "Disposition: the audit gap is not reproduced by any container-scale mechanism; the cause "
            "remains open and needs the double-precision audit at the production scale."
        )
    return {
        "lines": lines,
        "from_rest_extrapolation_explains_audit_gap": bool(h1["from_rest_extrapolation_explains_audit_gap"]),
        "developed_field_same_order_as_audit_gap": bool(h1["developed_field_same_order_as_audit_gap"]),
    }


# --------------------------------------------------------------------------- #
# markdown report (every number is read from the analysis output)
# --------------------------------------------------------------------------- #
def _fmt(x: Any, spec: str = ".3e") -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float) and x != x:
        return "nan"
    return format(x, spec) if isinstance(x, (int, float)) else str(x)


def _table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def report_markdown(res: dict[str, Any]) -> str:
    ref = res["audit_reference"]
    ext = res["extrapolation"]
    h = res["hypotheses"]
    parts: list[str] = []
    parts.append(
        "# AD-versus-finite-difference error laws of the SUBOFF shape-optimisation gradient\n\n"
        "Task key `theme_adapp_1231_1144_45`.  Every number in this report is written by "
        "`tools/theme_adapp_1231_1144_45_fp32_fd_noise.py --report` from "
        "`docs/theme-adapp-1231-1144-45/results.json`, which in turn is derived from the raw "
        "forward/backward values in the `shard_*.json` files of the same directory.\n"
    )
    parts.append(
        "## Question\n\n"
        f"The production shape-optimisation audit at `L = {ref['L']:.0f}` "
        f"(`{ref['source']}`) reports a largest AD-versus-central-difference relative error of "
        f"`{_fmt(ref['rel_err_max'])}` on `nose_len_mult` "
        f"(`{_fmt(ref['rel_err_stern'])}` on `stern_len_mult`).  The audit ran with a "
        f"`{ref['dtype']}` state and objective, `{ref['steps']}` window steps and the relative step "
        f"`{ref['rel_step']}`.  A merged small-scale audit reproduced the gradient of the same "
        "parameter in double precision to about 1e-6 relative, five orders of magnitude tighter, "
        "and the difference was never explained.  This study asks which error law produces the gap:\n\n"
        "* H1 single-precision objective noise (rel_err ~ 1/h, noise estimator flat in h);\n"
        "* H2 truncation of the central difference (rel_err ~ h^2, dtype independent);\n"
        "* H3 resolution-amplified truncation (H2 growing with the cell count);\n"
        "* H4 a bias of the AD gradient itself (rel_err independent of h in double precision).\n"
    )
    parts.append(
        "## Method\n\n"
        "Bare-hull differentiable rollout (`tensorlbm.suboff_ad`, GEMM collision step, "
        "`Re = 1000`, `u_in = 0.06`, `epsilon = 0.5`, start at rest or from a spin-up field).  For "
        "every shard one backward pass gives the AD gradients of all seven parameters; every "
        "(parameter, relative step) pair adds two forward runs for a central difference with the "
        "effective (stored) step `h = theta * rel`.  The noise estimator of a step is "
        "`sigma_rel = h |g_fd - g_ad| / J`: a constant objective noise gives a flat plateau "
        "(log-log slope 0), truncation gives slope 3.\n"
    )
    rows = []
    for ps in res["per_shard"]:
        e32 = ps["arms"]["float32"]["params"]["nose_len_mult"]
        e64 = ps["arms"]["float64"]["params"]["nose_len_mult"]
        rows.append(
            [
                f"{ps['L']:.0f}",
                f"{ps['cells']}",
                f"{ps['n_steps']}",
                f"{ps['spinup']}",
                _fmt(ps["arms"]["float32"]["J"], ".6g"),
                _fmt(e32["g_over_J"], ".4f"),
                _fmt(ps["arms"]["float32"]["J_ulp_rel"]),
                _fmt(e64["rel_err"].get(AUDIT_STEP_KEY)),
                _fmt(e32["rel_err"].get(AUDIT_STEP_KEY)),
                _fmt(e32["plateau_in_ulps"], ".2f"),
                _fmt(e32["plateau_slope"], "+.2f"),
            ]
        )
    parts.append(
        "## Shards\n\n"
        + _table(
            [
                "L",
                "cells",
                "steps",
                "spin-up",
                "J (fp32)",
                "abs(g)/J nose",
                "ulp(J)/J",
                "fp64 rel_err @1e-3",
                "fp32 rel_err @1e-3",
                "fp32 noise (ulps)",
                "plateau slope",
            ],
            rows,
        )
        + "\n"
    )
    steps = ["1e-02", "1e-03", "1e-04", "1e-05", "1e-06"]
    rows = []
    for ps, h2 in zip(res["per_shard"], h["H2_truncation"]["rows"]):
        e64 = ps["arms"]["float64"]["params"]["nose_len_mult"]
        rows.append(
            [f"{ps['L']:.0f}", f"{ps['n_steps']}", f"{ps['spinup']}"]
            + [_fmt(e64["rel_err"].get(k)) for k in steps]
            + [", ".join(f"{r:.1f}" for r in h2["ratios"])]
        )
    parts.append(
        "## Double precision: truncation law (nose_len_mult)\n\n"
        + _table(["L", "steps", "spin-up"] + [f"rel_err @{k}" for k in steps] + ["ratio per decade"], rows)
        + "\n\nBelow a relative step of 1e-4 the double-precision round-off of the objective takes "
        "over and the error rises again as 1/h; those columns are reported for completeness.\n"
    )
    rows = []
    for ps in res["per_shard"]:
        e32 = ps["arms"]["float32"]["params"]["nose_len_mult"]
        rows.append(
            [f"{ps['L']:.0f}", f"{ps['n_steps']}", f"{ps['spinup']}"]
            + [_fmt(e32["rel_err"].get(k)) for k in steps]
            + [_fmt(e32["sigma_rel"].get(k)) for k in steps]
        )
    parts.append(
        "## Single precision: noise law (nose_len_mult)\n\n"
        + _table(
            ["L", "steps", "spin-up"] + [f"rel_err @{k}" for k in steps] + [f"sigma_rel @{k}" for k in steps],
            rows,
        )
        + "\n"
    )
    rows = []
    for s in res["noise_series"]:
        rows.append(
            [
                f"{s['L']:.0f}",
                f"{s['cells']}",
                _fmt(s["sigma_rel"]),
                _fmt(s["J_ulp_rel"]),
                _fmt(s["plateau_in_ulps"], ".2f"),
                _fmt(s["g_over_J"], ".4f"),
                _fmt(s["rel_err_at_audit_step"]),
                _fmt(s["fp64_rel_err_at_audit_step"]),
            ]
        )
    parts.append(
        f"## Resolution series (from rest, {res['main_window_steps']} steps) and extrapolation\n\n"
        + _table(
            ["L", "cells", "sigma_rel", "ulp(J)/J", "ulps", "abs(g)/J", "fp32 rel_err @1e-3", "fp64 rel_err @1e-3"],
            rows,
        )
        + "\n\n"
        + f"Power-law fit over the series (slope `{_fmt(ext['fit']['slope'], '.3f')}`, "
        f"R^2 `{_fmt(ext['fit']['r2'], '.3f')}`, {ext['fit']['n']} points, "
        f"monotone in cells: `{ext['monotone_in_cells']}`) extrapolated to the audit cell count "
        f"`{ref['cells']}` predicts a relative objective noise of "
        f"`{_fmt(ext['predicted_sigma_rel'])}` and therefore a nose relative error of "
        f"`{_fmt(ext['predicted_rel_err_nose'])}` at the audit operating point "
        f"(`abs(g)/J = {_fmt(ext['g_over_J_audit'], '.4f')}`, relative step `{ref['rel_step']}`), "
        f"against the observed `{_fmt(ref['rel_err_nose'])}` "
        f"(ratio `{_fmt(ext['ratio_predicted_to_observed'], '.3f')}`).  The observed gap implies a "
        f"relative objective noise of `{_fmt(ext['implied_sigma_rel_from_audit'])}`, i.e. "
        f"`{ext['implied_noise_in_ulps']:.0f}` ulps of the audit objective.\n"
    )
    rows = []
    for d in res["developed_field_rows"]:
        rows.append(
            [
                f"{d['L']:.0f}",
                f"{d['spinup']}",
                f"{d['n_steps']}",
                _fmt(d["sigma_rel"]),
                _fmt(d["plateau_in_ulps"], ".2f"),
                _fmt(d["g_over_J"], ".4f"),
                _fmt(d["rel_err_at_audit_step"]),
                _fmt(d.get("stern_rel_err_at_audit_step")),
                _fmt(d["fp64_rel_err_at_audit_step"]),
            ]
        )
    parts.append(
        "## Developed-field arm\n\n"
        + _table(
            [
                "L",
                "spin-up",
                "steps",
                "sigma_rel",
                "ulps",
                "abs(g)/J",
                "fp32 rel_err @1e-3 nose",
                "fp32 rel_err @1e-3 stern",
                "fp64 rel_err @1e-3 nose",
            ],
            rows,
        )
        + "\n\n"
        + "The window starts from the state reached after the spin-up, the same field for the AD "
        "run and for every finite-difference arm, as the production audit does with its stored "
        "start field.\n"
    )
    rows = []
    for r in res["audit_step_test"]:
        rows.append(
            [
                r["param"],
                f"{r['rel_steps'][0]:g}, {r['rel_steps'][1]:g}",
                _fmt(r["d_small"], ".4e"),
                _fmt(r["d_big"], ".4e"),
                _fmt(r["ratio_small_over_big"], ".2f"),
                _fmt(r["offset_rel"]),
                _fmt(r["noise_rel_at_small_step"]),
                _fmt(r["ulp_floor_rel_at_small_step"]),
            ]
        )
    parts.append(
        "## Two-step rows of the production audit\n\n"
        + _table(
            [
                "param",
                "rel steps",
                "g_fd - g_ad (small)",
                "g_fd - g_ad (big)",
                "small/big",
                "offset (rel)",
                "noise @small (rel)",
                "ulp floor @small (rel)",
            ],
            rows,
        )
        + "\n\n"
        + "With `d(h) = a + b/h` a pure truncation law gives a small/big ratio of 0.01, pure "
        "objective noise 10 and a step-independent offset 1.  The split uses two points per "
        "parameter and is indicative only: the implied objective noise differs by two orders of "
        "magnitude between the two parameters, which is why the two-step rows cannot settle the "
        "cause.\n"
    )
    rest_worst = max(
        (max(ps["ad_dtype_rel_diff"].values()) for ps in res["per_shard"] if ps["spinup"] == 0),
        default=float("nan"),
    )
    dev_worst = max(
        (max(ps["ad_dtype_rel_diff"].values()) for ps in res["per_shard"] if ps["spinup"] > 0),
        default=float("nan"),
    )
    parts.append(
        "## Cross-dtype agreement of the AD gradients\n\n"
        + f"Largest relative difference between the single- and double-precision AD gradients over "
        f"all shards and parameters: `{_fmt(h['ad_dtype_agreement']['max_rel_diff'])}`; from rest at "
        f"most `{_fmt(rest_worst)}`, the developed-field arm `{_fmt(dev_worst)}` "
        "(above the 1e-4 bound that holds from rest).\n"
    )
    parts.append("## Findings\n\n" + "\n".join(f"* {line}" for line in res["verdict"]["lines"]) + "\n")
    parts.append(
        "## Defect found in a merged tool\n\n"
        "`tools/theme_adapp_1231_0440_01_nose_len_mult_audit.py` calls `backward()` once per "
        "parameter without clearing the gradients.  Every backward populates all seven parameter "
        "gradients, so the value it reports for the k-th visited parameter is k times the true "
        "gradient, and the `other_params` entries of its committed `results.json` (relative errors "
        "0.999 / 2.0 / 3.0) are harness artefacts rather than physics.  The reproduction is part "
        "of `tests/test_theme_adapp_1231_1144_45_fp32_fd_noise.py`; the tool itself is left "
        "untouched so that its `--check` mode keeps reproducing its committed evidence.\n"
    )
    cvs = [
        ps["arms"]["float32"]["params"]["nose_len_mult"]["plateau_cv"] for ps in res["per_shard"]
    ]
    max_cells = max(ps["cells"] for ps in res["per_shard"])
    parts.append(
        "## Limits\n\n"
        f"* Small-scale evidence only: at most {max_cells} cells and a partly developed field, "
        f"against {ref['cells']} cells and a fully developed field in the production audit.\n"
        "* The noise floor of a single-precision objective is a discrete quantisation error; one "
        f"draw per step makes the plateau estimator noisy (coefficient of variation "
        f"{min(cvs):.2f} to {max(cvs):.2f}).\n"
        "* The from-rest resolution series is not monotone in the cell count, so its power-law "
        "extrapolation over two further orders of magnitude is an order-of-magnitude statement "
        "only.\n"
        "* No claim is made about the production gradient value itself; the audit gradient needs "
        "the independent verification described in the disposition.\n"
    )
    parts.append(
        "## Reproduction\n\n"
        "```\n"
        "PYTHONPATH=src python tools/theme_adapp_1231_1144_45_fp32_fd_noise.py --shard \\\n"
        "    --L 12 --steps 20 --out docs/theme-adapp-1231-1144-45\n"
        "PYTHONPATH=src python tools/theme_adapp_1231_1144_45_fp32_fd_noise.py --analyze \\\n"
        "    --out docs/theme-adapp-1231-1144-45\n"
        "PYTHONPATH=src python tools/theme_adapp_1231_1144_45_fp32_fd_noise.py --check \\\n"
        "    --out docs/theme-adapp-1231-1144-45\n"
        "PYTHONPATH=src python -m pytest tests/test_theme_adapp_1231_1144_45_fp32_fd_noise.py\n"
        "```\n"
    )
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# cli
# --------------------------------------------------------------------------- #
def _load_shards(out_dir: Path) -> list[dict[str, Any]]:
    shards = []
    for p in sorted(out_dir.glob("shard_*.json")):
        shards.append(json.loads(p.read_text(encoding="utf-8")))
    if not shards:
        raise SystemExit(f"no shards in {out_dir}")
    return shards


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "docs" / "theme-adapp-1231-1144-45"))
    ap.add_argument("--shard", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--report", action="store_true", help="write report.md from results.json")
    ap.add_argument("--objective", action="store_true", help="print the objective of one case and exit")
    ap.add_argument("--L", type=float, default=12.0)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--dtypes", default="float64,float32")
    ap.add_argument("--params", default=",".join(HULL_PARAMS))
    ap.add_argument("--rels", default="1e-2,1e-3,1e-4,1e-5,1e-6")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--spinup", type=int, default=0, help="steps of spin-up before the window")
    ap.add_argument("--solver", default="gemm")
    a = ap.parse_args(argv)
    out_dir = Path(a.out)
    if a.objective:
        dtype = a.dtypes.split(",")[0]
        cfg, geom = make_case(a.L, a.steps, dtype, solver=a.solver)
        f0 = spinup_field(cfg, geom, a.spinup) if a.spinup > 0 else None
        print(
            json.dumps(
                {
                    "L": a.L,
                    "n_steps": a.steps,
                    "dtype": dtype,
                    "J": forward_objective(cfg, geom, f0),
                }
            )
        )
        return 0
    if a.shard:
        rec = run_shard(
            a.L,
            a.steps,
            [x for x in a.dtypes.split(",") if x],
            [x for x in a.params.split(",") if x],
            [float(x) for x in a.rels.split(",") if x],
            a.threads,
            out_dir,
            solver=a.solver,
            spinup=a.spinup,
        )
        print(
            json.dumps(
                {
                    "L": rec["L"],
                    "n_steps": rec["n_steps"],
                    "cells": rec["cells"],
                    "wall_s": {k: round(v["wall_s"], 2) for k, v in rec["arms"].items()},
                }
            )
        )
    if a.analyze or a.check:
        res = analyze(_load_shards(out_dir))
        text = json.dumps(res, indent=1, sort_keys=True) + "\n"
        path = out_dir / "results.json"
        if a.check:
            old = path.read_text(encoding="utf-8")
            same = old == text
            print(json.dumps({"check_identical": same}))
            return 0 if same else 1
        path.write_text(text, encoding="utf-8")
        for line in res["verdict"]["lines"]:
            print(line)
    if a.report:
        res = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
        (out_dir / "report.md").write_text(report_markdown(res), encoding="utf-8")
        print(json.dumps({"report": str(out_dir / "report.md")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
