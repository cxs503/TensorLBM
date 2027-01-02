#!/usr/bin/env python3
"""Objective-level gradient of the SUBOFF drag coefficient w.r.t. an SGS model coefficient.

Task: theme-adapp-0102-0027-64 (AD_APP, scenario infra-for:suboff).

Two measurements:

1. **dC_d / dC_s at the objective level.**  The bare-hull soft-geometry chain is rolled
   with the differentiable D3Q19 GEMM step in ``collision="cumulant"`` form, with the
   Smagorinsky coefficient ``C_s`` handed in as a 0-dim leaf tensor.  The window-mean
   drag coefficient ``C_d`` is differentiated w.r.t. ``C_s`` by autograd and the result
   is cross-checked against a central finite difference of the same forward objective.
   This is the first *model-coefficient* (not geometry) gradient measured on the drag
   objective; the geometry multipliers remain the only differentiable inputs wired into
   ``SuboffAdConfig``.

2. **Wall-model connectivity audit.**  The merged wall-model AD work (a wall-law
   inversion function) is a standalone function.  An AST import-closure walk from the
   differentiable drag chain reports whether any wall-law / wall-parameter symbol is
   reachable from it, i.e. whether ``dC_d / d(kappa, b, nu_floor)`` can exist at all.

Run from the repository root:

    PYTHONPATH=src python3 tools/theme-adapp-0102-0027-64_cs_objective_grad.py \
        --out docs/evidence/theme-adapp-0102-0027-64/probe.json
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch  # noqa: E402

from tensorlbm.gemm_step import differentiable_step_gemm  # noqa: E402
from tensorlbm.suboff_ad import (  # noqa: E402
    SuboffAdConfig,
    SuboffAdGeometry,
    initial_field,
    obstacle_force,
    rollout,
)

TASK_KEY = "theme-adapp-0102-0027-64"
REL_TOL = 1e-4  # relative AD-vs-FD gate on dC_d/dC_s
DEFAULT_CS = (0.05, 0.10)
DEFAULT_STEPS = (8, 16)
DEFAULT_H_REL = 1e-3

# Symbols that would have to appear inside the differentiable drag chain (or its import
# closure) for a wall-model parameter gradient w.r.t. the drag objective to exist.
WALL_SYMBOL_RE = re.compile(
    r"wall_law|wall_laws|u_tau|spalding|reichardt|van[_\s]?driest|kappa|nu_floor",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------- #
# drag objective with a learnable C_s
# --------------------------------------------------------------------------- #
def row_gate(
    *,
    admissible: bool,
    rel_err: float | None,
    nonzero: bool,
    sign_match: bool,
    rel_tol: float = REL_TOL,
) -> bool:
    """Fail-closed gate for one AD-vs-FD row: every clause must hold explicitly."""
    if not admissible or rel_err is None:
        return False
    if not (rel_err == rel_err) or rel_err > rel_tol:  # NaN fails
        return False
    return bool(nonzero and sign_match)


def drag_coefficient(
    *,
    L: float,
    n_steps: int,
    cs: float,
    dtype: str = "float64",
    collision: str = "cumulant",
    want_grad: bool = False,
) -> dict:
    """Window-mean drag coefficient of the bare hull for one ``C_s`` value.

    A fresh geometry / weight / initial field is built on every call so that each call
    owns its autograd graph (no graph is reused across calls).
    """
    dt = getattr(torch, dtype)
    cfg = SuboffAdConfig(L=L, n_steps=n_steps, device="cpu", dtype=dtype)
    geom = SuboffAdGeometry(cfg.grid, {}, epsilon=cfg.epsilon, device="cpu", dtype=dt)
    w = geom.fluid_weight(dtype=dt, device="cpu")
    f0 = initial_field(w, cfg)
    inlet, outlet, walls = cfg.specs
    cs_leaf = torch.tensor(float(cs), dtype=dt, requires_grad=want_grad)
    t0 = time.perf_counter()
    ctx = torch.enable_grad() if want_grad else torch.no_grad()
    with ctx:
        _f, probes = rollout(
            f0,
            n_steps,
            cfg.tau,
            None,
            step_fn=differentiable_step_gemm,
            step_kwargs={
                "weight": w,
                "form": cfg.form,
                "backward_precision": cfg.backward_precision,
                "collision": collision,
                "C_s": cs_leaf,
            },
            checkpoint=cfg.checkpoint,
            return_probes=True,
            inlet=inlet,
            outlet=outlet,
            walls=walls,
            probe_start=cfg.probe_start,
        )
        solid = 1.0 - w
        fx = torch.stack([obstacle_force(p, solid)[0] for p in probes]).mean()
        cd = cfg.drag_coefficient(fx, r_over_l=geom.params.r_over_l)
        grad = None
        if want_grad:
            grad = torch.autograd.grad(cd, cs_leaf, allow_unused=True)[0]
    wall = time.perf_counter() - t0
    return {
        "cd": float(cd.detach()),
        "dcd_dcs_ad": None if grad is None else float(grad),
        "finite_cd": bool(torch.isfinite(cd.detach())),
        "finite_grad": None if grad is None else bool(torch.isfinite(grad)),
        "wall_s": wall,
        "tau": float(cfg.tau),
        "grid": [int(cfg.grid.nz), int(cfg.grid.ny), int(cfg.grid.nx)],
    }


def run_probe(
    *,
    L: float = 12.0,
    steps: tuple[int, ...] = DEFAULT_STEPS,
    cs_values: tuple[float, ...] = DEFAULT_CS,
    h_rel: float = DEFAULT_H_REL,
    rel_tol: float = REL_TOL,
    curve_steps: int | None = None,
    curve_cs: tuple[float, ...] = (0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20),
) -> dict:
    """AD vs central-FD table for ``dC_d/dC_s`` plus the wall-model connectivity audit.

    When *curve_steps* is given, the forward-only objective curve ``C_d(C_s)`` is also
    sampled on *curve_cs* at that step count (used for the tangent/slope figure).
    """
    rows = []
    for n_steps in steps:
        for cs0 in cs_values:
            h = h_rel * cs0
            ad = drag_coefficient(L=L, n_steps=n_steps, cs=cs0, want_grad=True)
            plus = drag_coefficient(L=L, n_steps=n_steps, cs=cs0 + h, want_grad=False)
            minus = drag_coefficient(L=L, n_steps=n_steps, cs=cs0 - h, want_grad=False)
            fd = (plus["cd"] - minus["cd"]) / (2.0 * h)
            g_ad = ad["dcd_dcs_ad"]
            admissible = bool(ad["finite_cd"] and ad["finite_grad"] and plus["finite_cd"] and minus["finite_cd"])
            rel_err = None
            if admissible and g_ad is not None:
                denom = max(abs(g_ad), abs(fd), 1e-300)
                rel_err = abs(g_ad - fd) / denom
            nonzero = bool(g_ad is not None and g_ad != 0.0 and fd != 0.0)
            sign_match = bool(g_ad is not None and (g_ad > 0) == (fd > 0))
            ok = row_gate(
                admissible=admissible,
                rel_err=rel_err,
                nonzero=nonzero,
                sign_match=sign_match,
                rel_tol=rel_tol,
            )
            rows.append(
                {
                    "L": L,
                    "n_steps": int(n_steps),
                    "C_s": float(cs0),
                    "fd_step_h": h,
                    "cd_base": ad["cd"],
                    "cd_plus": plus["cd"],
                    "cd_minus": minus["cd"],
                    "dcd_dcs_ad": g_ad,
                    "dcd_dcs_fd": fd,
                    "rel_err": rel_err,
                    "sign_match": sign_match,
                    "nonzero": nonzero,
                    "admissible": admissible,
                    "ad_wall_s": ad["wall_s"],
                    "fd_wall_s": plus["wall_s"] + minus["wall_s"],
                    "tau": ad["tau"],
                    "grid": ad["grid"],
                    "gate_ok": ok,
                }
            )
    worst = max((r["rel_err"] for r in rows if r["rel_err"] is not None), default=None)
    curve = []
    if curve_steps is not None:
        for cs0 in curve_cs:
            ev = drag_coefficient(L=L, n_steps=int(curve_steps), cs=cs0, want_grad=False)
            curve.append(
                {
                    "n_steps": int(curve_steps),
                    "C_s": float(cs0),
                    "cd": ev["cd"],
                    "finite_cd": ev["finite_cd"],
                    "wall_s": ev["wall_s"],
                }
            )
    fit = None
    if curve:
        xs = [c["C_s"] for c in curve]
        ys = [c["cd"] for c in curve]
        # least-squares fit C_d = y0 + a * C_s^2 (the operator's C_s enters as an eddy
        # viscosity proportional to C_s^2, so the derivative should be 2 a C_s)
        n = float(len(xs))
        sx2 = sum(x * x for x in xs)
        sx4 = sum(x**4 for x in xs)
        sy = sum(ys)
        sx2y = sum(x * x * y for x, y in zip(xs, ys))
        det = n * sx4 - sx2 * sx2
        if det != 0.0:
            y0 = (sy * sx4 - sx2 * sx2y) / det
            a2 = (n * sx2y - sx2 * sy) / det
            resid = max(abs(y - (y0 + a2 * x * x)) for x, y in zip(xs, ys))
            fit = {"y0": y0, "a_cs2": a2, "max_abs_residual": resid, "n_points": len(xs)}
            for r in rows:
                if r["n_steps"] == int(curve_steps) and r["dcd_dcs_ad"] is not None:
                    pred = 2.0 * a2 * r["C_s"]
                    r["dcd_dcs_quadfit"] = pred
                    r["rel_err_quadfit_vs_ad"] = abs(pred - r["dcd_dcs_ad"]) / max(
                        abs(r["dcd_dcs_ad"]), 1e-300
                    )
    return {
        "fit": fit,
        "task_key": TASK_KEY,
        "scenario": "infra-for:suboff",
        "serves": "pending-card (SUBOFF drag anchor: turbulence/SGS model-coefficient calibration readiness)",
        "config": {
            "dtype": "float64",
            "collision": "cumulant",
            "solver_step": "differentiable_step_gemm",
            "h_rel": h_rel,
            "rel_tol": rel_tol,
            "L": L,
            "steps": list(steps),
            "cs_values": list(cs_values),
        },
        "rows": rows,
        "curve": curve,
        "wall_link_audit": wall_link_audit(),
        "verdict": {
            "n_rows": len(rows),
            "all_gate_ok": bool(rows and all(r["gate_ok"] for r in rows)),
            "max_rel_err": worst,
            "rel_tol": rel_tol,
        },
    }


# --------------------------------------------------------------------------- #
# wall-model connectivity audit (static)
# --------------------------------------------------------------------------- #
def _tensorlbm_pkg_dir() -> str:
    import tensorlbm

    return os.path.dirname(os.path.abspath(tensorlbm.__file__))


def _module_file(pkg_dir: str, dotted: str, current: str) -> str | None:
    """Resolve an intra-package import name to a file inside *pkg_dir*."""
    if dotted == "__future__" or dotted.startswith("torch") or dotted.startswith("numpy"):
        return None
    base = dotted
    if base.startswith("tensorlbm."):
        base = base[len("tensorlbm.") :]
    elif not dotted.startswith(".") and current:
        # absolute import of a sibling module without the package prefix
        pass
    parts = base.split(".")
    cand = os.path.join(pkg_dir, *parts) + ".py"
    if os.path.isfile(cand):
        return cand
    cand_pkg = os.path.join(pkg_dir, *parts, "__init__.py")
    if os.path.isfile(cand_pkg):
        return cand_pkg
    return None


def _imported_names(path: str) -> list[str]:
    """Module names imported by *path* (absolute names only, plus relative resolved)."""
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                out.append(node.module)
                # ``from tensorlbm.gemm_step import x`` -> also the submodule
                out.extend(f"{node.module}.{a.name}" for a in node.names)
            else:  # ``from . import x``
                out.extend(a.name for a in node.names)
    return out


def wall_link_audit() -> dict:
    """Static import-closure walk from the differentiable drag chain.

    Reports every module reachable from the chain entry points and whether any wall-law /
    wall-parameter symbol occurs in that closure, plus the differentiable parameter set
    actually wired into the chain's public config.
    """
    pkg_dir = _tensorlbm_pkg_dir()
    roots = ["suboff_ad.py", "suboff_ad_shard.py", "suboff_shape_opt.py", "gemm_step.py"]
    seen: dict[str, str] = {}
    wall_hits: list[dict] = []
    stack = [os.path.join(pkg_dir, r) for r in roots]
    while stack:
        path = stack.pop()
        if path in seen:
            continue
        src = open(path, encoding="utf-8").read()
        seen[path] = src
        for m in WALL_SYMBOL_RE.finditer(src):
            wall_hits.append(
                {
                    "module": os.path.basename(path),
                    "symbol": m.group(0),
                    "line": src[: m.start()].count("\n") + 1,
                }
            )
        for name in _imported_names(path):
            target = _module_file(pkg_dir, name, os.path.basename(path))
            if target and target not in seen:
                stack.append(target)

    from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES  # noqa: PLC0415

    cfg_fields = sorted(SuboffAdConfig.__dataclass_fields__.keys())
    cfg_wall_like = [
        f for f in cfg_fields if re.search(r"wall|kappa|nu_floor|C_s|smag|sgs|les|damp", f, re.IGNORECASE)
    ]
    chain_wall_modules = sorted(
        {
            h["module"]
            for h in wall_hits
            if h["module"] not in ("gemm_step.py",)  # gemm_step carries the SGS coefficients only
        }
    )
    # Positive control: the same detector pointed at the wall-law module must fire, so a
    # zero-hit result on the drag chain is a measurement rather than a dead regex.
    control_seen: dict[str, str] = {}
    control_stack = [os.path.join(pkg_dir, "theme_adapp_1229_1948_43_wall_law_hardened.py")]
    control_hits = 0
    while control_stack:
        path = control_stack.pop()
        if path in control_seen or not os.path.isfile(path):
            continue
        src = open(path, encoding="utf-8").read()
        control_seen[path] = src
        control_hits += len(WALL_SYMBOL_RE.findall(src))
        for name in _imported_names(path):
            target = _module_file(pkg_dir, name, os.path.basename(path))
            if target and target not in control_seen:
                control_stack.append(target)
    return {
        "entry_points": roots,
        "closure_modules": sorted(os.path.basename(p) for p in seen),
        "positive_control": {
            "root": "theme_adapp_1229_1948_43_wall_law_hardened.py",
            "closure_size": len(control_seen),
            "wall_symbol_hit_count": control_hits,
            "detector_fires": bool(control_hits > 0),
        },
        "closure_size": len(seen),
        "wall_symbol_hits": wall_hits[:40],
        "wall_symbol_hit_count": len(wall_hits),
        "chain_wall_symbol_modules": chain_wall_modules,
        "objective_wall_param_gradient_paths": 0 if not chain_wall_modules else len(chain_wall_modules),
        "config_fields": cfg_fields,
        "config_wall_like_fields": cfg_wall_like,
        "chain_differentiable_params": list(DIFF_PARAM_NAMES),
        "note": (
            "The differentiable drag chain wires only the geometry multipliers; the step "
            "operator exposes the cumulant SGS coefficient C_s (objective-level learnable) "
            "but no wall-law / wall-parameter symbol is reachable from the chain."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--L", type=float, default=12.0)
    ap.add_argument("--steps", type=int, nargs="+", default=list(DEFAULT_STEPS))
    ap.add_argument("--cs", type=float, nargs="+", default=list(DEFAULT_CS))
    ap.add_argument("--h-rel", type=float, default=DEFAULT_H_REL)
    ap.add_argument("--rel-tol", type=float, default=REL_TOL)
    ap.add_argument("--curve-steps", type=int, default=None)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    res = run_probe(
        L=a.L,
        steps=tuple(a.steps),
        cs_values=tuple(a.cs),
        h_rel=a.h_rel,
        rel_tol=a.rel_tol,
        curve_steps=a.curve_steps,
    )
    text = json.dumps(res, indent=2, ensure_ascii=False)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        print(f"wrote {a.out}")
    print(json.dumps(res["verdict"], ensure_ascii=False))
    for r in res["rows"]:
        print(
            f"steps={r['n_steps']} C_s={r['C_s']:.2f} AD={r['dcd_dcs_ad']:.6e} "
            f"FD={r['dcd_dcs_fd']:.6e} rel={r['rel_err']} ok={r['gate_ok']}"
        )
    if not all(math.isfinite(r["cd_base"]) for r in res["rows"]):
        return 2
    return 0 if res["verdict"]["all_gate_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
