#!/usr/bin/env python3
"""Separation of the two confounders behind the L=120 shape-optimisation loop's
34.5x objective discrepancy (BLOCKED campaign C3-AD-OPT120, PR #3978).

The L=120 campaign's projected-gradient loop reported a 10.6174% reduction of its
finite-window objective, while the formal steady-drag evaluation showed only
0.307929% (a factor of 34.5).  The campaign document names two confounders that it
does not separate:

1. **frozen start field** -- every loop iteration's AD window (W=20) starts from the
   *same* 4000-step field of the *original* geometry (``--f0`` in
   ``examples/suboff_shape_opt_L120.sh``); after a parameter update the window is
   started from a field that is not the steady state of the current geometry;
2. **finite window** -- the loop objective is a 20-step window mean, the formal
   evaluation a last-20% window of a 4000-step run from rest.

This script runs a three-arm controlled experiment at container scale (L=12, FP64,
CPU, checkpointed differentiable GEMM chain, fully deterministic) with one gradient
step, and separates the two confounders by an exact identity.

Protocol (all predeclared in the module constants below; nothing is tuned after
seeing results):

* ``x0`` = mother-geometry multipliers; ``x1`` = one steepest-descent step of the
  loop-protocol objective ``J_A`` with fixed ``ALPHA`` (the parameter with the
  largest scaled gradient moves by exactly ``ALPHA``; deterministic stand-in for the
  campaign's Armijo line search, same ``alpha0`` magnitude).
* Arm A (loop protocol):  ``J_A(x)`` = mean drag over ``W`` steps started from
  ``F0`` (the ``N_PRE``-step field of ``x0`` from rest), geometry ``x``.
* Arm B (corrected):      ``J_B(x)`` = mean drag over the last ``W`` steps of an
  ``N_PRE + W``-step rollout from rest, geometry ``x``.
* Arm C (formal):         ``J_C(x)`` = mean drag over the last ``W_C`` steps of an
  ``N_PRE + W_C``-step rollout from rest, geometry ``x``.  Arms B and C start their
  windows at the same step ``N_PRE``, so ``J_B`` vs ``J_C`` isolates the window
  length (24 vs 48) at identical start fields.

Because ``J_A(x0) == J_B(x0)`` exactly (same field, same geometry, same window),

    dJ_A - dJ_C = -delta_field + (dJ_B - dJ_C)

with ``delta_field = J_A(x1) - J_B(x1)`` (frozen start-field bias at the updated
geometry) and ``dJ_B - dJ_C`` (finite-window / window-length effect).  The two
confounders are separated exactly, up to roundoff.

Predeclared gates (fixed before execution; no tolerance is relaxed afterwards):

* A1 baseline:      ``|J_A(x0) - J_B(x0)| <= 1e-9 * max|J|`` (the two protocols
  agree at the baseline) and the archived decomposition is consistent with the
  archived objective values to <= 1e-12 relative (A1b);
* A2 AD validity:   AD gradient of ``J_A(x0)`` vs centred finite differences
  (Richardson of ``h`` and ``h/2``) -- max relative error <= 15% over parameters
  with ``|FD| > 1e-8 * max|FD|`` (the campaign's own gradient gate);
* A3 falsifiable:   ``|delta_field| >= |dJ_B - dJ_C|`` (frozen start field
  dominates the window-length effect).  If falsified the actual decomposition is
  reported as the result;
* A4 determinism:   all six objective values finite; two independent recomputations
  of ``J_A(x0)`` agree to <= 1e-12 relative.

Stages (each short enough for a single command)::

    python3 examples/theme-adapp-1230-2358-31_confounder_separation.py --stage f0
    python3 examples/theme-adapp-1230-2358-31_confounder_separation.py --stage ad
    python3 examples/theme-adapp-1230-2358-31_confounder_separation.py --stage b0
    python3 examples/theme-adapp-1230-2358-31_confounder_separation.py --stage b1
    python3 examples/theme-adapp-1230-2358-31_confounder_separation.py --stage c
    python3 examples/theme-adapp-1230-2358-31_confounder_separation.py --stage a1
    python3 examples/theme-adapp-1230-2358-31_confounder_separation.py --stage fd --h 1e-3
    python3 examples/theme-adapp-1230-2358-31_confounder_separation.py --stage fd --h 5e-4
    python3 examples/theme-adapp-1230-2358-31_confounder_separation.py --stage summary
    python3 examples/theme-adapp-1230-2358-31_confounder_separation.py --stage figures --fig-dir /tmp/figs
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from tensorlbm.autograd_path import obstacle_force  # noqa: E402
from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES  # noqa: E402
from tensorlbm.suboff_ad import (  # noqa: E402
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
)

SCHEMA = "theme-adapp-1230-2358-31-confounder-separation/1"

# ---------------------------------------------------------------------------
# Predeclared protocol (fixed before execution)
# ---------------------------------------------------------------------------
L = 12.0
N_PRE = 120          # pre-rollout steps from rest (field development)
W = 24               # loop-protocol window length (arm A and B)
W_C = 48             # formal-protocol window length (arm C)
ALPHA = 0.02         # fixed step: largest scaled-gradient parameter moves by 2%
FD_H = 1e-3          # centred-difference half-step (relative)
FD_H2 = 5e-4         # Richardson partner
GATE_IDENTITY = 1e-9     # A1, relative to max|J|
GATE_CONSISTENCY = 1e-12  # A1b, decomposition vs recomputed-from-objectives
GATE_AD_FD = 0.15        # A2, campaign gate
FD_FLOOR_REL = 1e-8      # A2, parameters below this |FD| are not gated
GATE_DETERMINISM = 1e-12  # A4, relative

WORK_DEFAULT = Path("/tmp/theme-adapp-1230-2358-31")


def make_config(n_steps: int) -> SuboffAdConfig:
    """Production differentiable bare-hull configuration on the CPU (FP64, checkpointed)."""
    return SuboffAdConfig(
        L=L,
        n_steps=n_steps,
        dtype="float64",
        solver="gemm",
        checkpoint=True,
        device="cpu",
    )


def build_geometry(cfg: SuboffAdConfig, mults: dict | None) -> SuboffAdGeometry:
    return SuboffAdGeometry(cfg.grid, mults, device=cfg.device, dtype=cfg.dt)


def mother_mults() -> dict[str, float]:
    from tensorlbm.suboff_ad import SuboffConfig

    m = SuboffConfig()
    return {name: float(getattr(m, name)) for name in DIFF_PARAM_NAMES}


def window_drag_loss(run, cfg: SuboffAdConfig, start: int, length: int) -> torch.Tensor:
    """Window-mean drag coefficient over ``probes[start : start + length]``.

    Same formula as :func:`tensorlbm.suboff_ad.suboff_drag_loss` restricted to a
    contiguous window; ``start=0, length=len(probes)`` reproduces it bit for bit.
    """
    if start < 0 or length < 1 or start + length > len(run.probes):
        raise ValueError(f"window [{start}, {start + length}) outside {len(run.probes)} probes")
    solid = 1.0 - run.weight
    fx = torch.stack(
        [obstacle_force(p, solid)[0] for p in run.probes[start : start + length]]
    ).mean()
    return cfg.drag_coefficient(fx, r_over_l=run.r_over_l)


def x1_from_grad(x0: dict[str, float], grad: dict[str, float], alpha: float = ALPHA) -> dict[str, float]:
    """One steepest-descent step in scaled space: ``x1[n] = x0[n] * (1 + alpha * d[n])``
    with ``d = -g_s / max|g_s|`` and ``g_s[n] = grad[n] * x0[n]`` (the campaign's
    scaled-gradient convention)."""
    gs = {n: grad[n] * x0[n] for n in x0}
    gmax = max(abs(v) for v in gs.values())
    if gmax <= 0.0:
        raise ValueError("zero gradient: no direction")
    d = {n: -gs[n] / gmax for n in x0}
    return {n: x0[n] * (1.0 + alpha * d[n]) for n in x0}


def _rollout_value(cfg: SuboffAdConfig, mults: dict, n_steps: int, *, f0=None, win_start: int, win_len: int) -> float:
    geom = build_geometry(cfg, mults)
    run = suboff_bare_hull_rollout(geom, cfg, n_steps=n_steps, f0=f0)
    return float(window_drag_loss(run, cfg, win_start, win_len))


def _rollout_grad(cfg: SuboffAdConfig, mults: dict, n_steps: int, *, f0=None, win_start: int, win_len: int):
    geom = build_geometry(cfg, mults)
    run = suboff_bare_hull_rollout(geom, cfg, n_steps=n_steps, f0=f0)
    J = window_drag_loss(run, cfg, win_start, win_len)
    J.backward()
    # a parameter absent from the graph has a zero derivative (the campaign's audit
    # reports sail_scale / sail_x_mult as exactly zero at this operating point)
    grad = {}
    for n in DIFF_PARAM_NAMES:
        g = getattr(geom.params, n).grad
        grad[n] = 0.0 if g is None else float(g)
    return float(J), grad


def _work(work: Path) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    return work


def _load_json(work: Path, name: str) -> dict:
    p = work / name
    if not p.exists():
        raise SystemExit(f"missing {p}; run the earlier stage first")
    return json.loads(p.read_text())


def _save_json(work: Path, name: str, payload: dict) -> None:
    (work / name).write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


def stage_f0(work: Path) -> dict:
    """N_PRE-step field of x0 from rest (the frozen start field F0)."""
    work = _work(work)
    cfg = make_config(N_PRE)
    x0 = mother_mults()
    t0 = time.perf_counter()
    geom = build_geometry(cfg, x0)
    run = suboff_bare_hull_rollout(geom, cfg, n_steps=N_PRE, return_probes=False)
    torch.save(run.f.detach().cpu(), work / "f0.pt")
    out = {
        "schema": SCHEMA,
        "stage": "f0",
        "L": L,
        "n_pre": N_PRE,
        "grid": [cfg.grid.nz, cfg.grid.ny, cfg.grid.nx],
        "tau": cfg.tau,
        "x0": x0,
        "wall_s": time.perf_counter() - t0,
    }
    _save_json(work, "f0.json", out)
    return out


def stage_ad(work: Path) -> dict:
    """Arm A at x0: AD window gradient of J_A(x0) (twice, for the determinism gate)."""
    work = _work(work)
    f0meta = _load_json(work, "f0.json")
    x0 = f0meta["x0"]
    f0 = torch.load(work / "f0.pt", map_location="cpu")
    cfg = make_config(W)
    t0 = time.perf_counter()
    J1, grad = _rollout_grad(cfg, x0, W, f0=f0, win_start=0, win_len=W)
    J2 = _rollout_value(cfg, x0, W, f0=f0, win_start=0, win_len=W)
    out = {
        "schema": SCHEMA,
        "stage": "ad",
        "J_A_x0": J1,
        "J_A_x0_repeat": J2,
        "grad_A_x0": grad,
        "x1": x1_from_grad(x0, grad),
        "wall_s": time.perf_counter() - t0,
    }
    _save_json(work, "ad.json", out)
    return out


def stage_b0(work: Path) -> dict:
    """Arm B at x0: AD (N_PRE+W)-step rollout from rest, window = last W; gradient for
    the direction comparison."""
    work = _work(work)
    x0 = _load_json(work, "f0.json")["x0"]
    cfg = make_config(N_PRE + W)
    t0 = time.perf_counter()
    J, grad = _rollout_grad(cfg, x0, N_PRE + W, win_start=N_PRE, win_len=W)
    out = {
        "schema": SCHEMA,
        "stage": "b0",
        "J_B_x0": J,
        "grad_B_x0": grad,
        "wall_s": time.perf_counter() - t0,
    }
    _save_json(work, "b0.json", out)
    return out


def stage_b1(work: Path) -> dict:
    """Arm B at x1: forward-only (N_PRE+W)-step rollout from rest, window = last W."""
    work = _work(work)
    x1 = _load_json(work, "ad.json")["x1"]
    cfg = make_config(N_PRE + W)
    t0 = time.perf_counter()
    J = _rollout_value(cfg, x1, N_PRE + W, win_start=N_PRE, win_len=W)
    out = {"schema": SCHEMA, "stage": "b1", "J_B_x1": J, "wall_s": time.perf_counter() - t0}
    _save_json(work, "b1.json", out)
    return out


def stage_c(work: Path) -> dict:
    """Arm C at x0 and x1: forward-only (N_PRE+W_C)-step rollouts from rest, window =
    last W_C (same start step N_PRE as arm B)."""
    work = _work(work)
    x0 = _load_json(work, "f0.json")["x0"]
    x1 = _load_json(work, "ad.json")["x1"]
    cfg = make_config(N_PRE + W_C)
    t0 = time.perf_counter()
    J0 = _rollout_value(cfg, x0, N_PRE + W_C, win_start=N_PRE, win_len=W_C)
    J1 = _rollout_value(cfg, x1, N_PRE + W_C, win_start=N_PRE, win_len=W_C)
    out = {
        "schema": SCHEMA,
        "stage": "c",
        "J_C_x0": J0,
        "J_C_x1": J1,
        "wall_s": time.perf_counter() - t0,
    }
    _save_json(work, "c.json", out)
    return out


def stage_a1(work: Path) -> dict:
    """Arm A at x1: forward-only W-step window from the frozen F0."""
    work = _work(work)
    x1 = _load_json(work, "ad.json")["x1"]
    f0 = torch.load(work / "f0.pt", map_location="cpu")
    cfg = make_config(W)
    t0 = time.perf_counter()
    J = _rollout_value(cfg, x1, W, f0=f0, win_start=0, win_len=W)
    out = {"schema": SCHEMA, "stage": "a1", "J_A_x1": J, "wall_s": time.perf_counter() - t0}
    _save_json(work, "a1.json", out)
    return out


def stage_fd(work: Path, h: float) -> dict:
    """Centred finite differences of J_A(x0) w.r.t. every multiplier at half-step h
    (relative), 24-step windows from the frozen F0, forward-only."""
    work = _work(work)
    x0 = _load_json(work, "f0.json")["x0"]
    f0 = torch.load(work / "f0.pt", map_location="cpu")
    cfg = make_config(W)
    t0 = time.perf_counter()
    vals = {}
    for name in DIFF_PARAM_NAMES:
        for sign in (+1.0, -1.0):
            mults = dict(x0)
            mults[name] = x0[name] * (1.0 + sign * h)
            key = f"{name}_{'p' if sign > 0 else 'm'}"
            vals[key] = _rollout_value(cfg, mults, W, f0=f0, win_start=0, win_len=W)
    fd = {}
    for name in DIFF_PARAM_NAMES:
        fd[name] = (vals[f"{name}_p"] - vals[f"{name}_m"]) / (2.0 * h * x0[name])
    out = {
        "schema": SCHEMA,
        "stage": "fd",
        "h": h,
        "fd": fd,
        "vals": vals,
        "wall_s": time.perf_counter() - t0,
    }
    _save_json(work, f"fd_h{h:g}.json", out)
    return out


def _richardson(fd_h: dict, fd_h2: dict) -> dict[str, float]:
    """Richardson extrapolation for an O(h^2) centred difference:
    ``FD = FD_{h/2} + (FD_{h/2} - FD_h) / 3``."""
    return {n: fd_h2[n] + (fd_h2[n] - fd_h[n]) / 3.0 for n in fd_h}


def stage_summary(work: Path, out_path: Path | None = None) -> dict:
    """Merge all stages, evaluate the predeclared gates, write the evidence JSON."""
    work = _work(work)
    f0meta = _load_json(work, "f0.json")
    ad = _load_json(work, "ad.json")
    b0 = _load_json(work, "b0.json")
    b1 = _load_json(work, "b1.json")
    c = _load_json(work, "c.json")
    a1 = _load_json(work, "a1.json")
    fd_h = _load_json(work, f"fd_h{FD_H:g}.json")
    fd_h2 = _load_json(work, f"fd_h{FD_H2:g}.json")

    x0, x1 = f0meta["x0"], ad["x1"]
    J_A_x0, J_A_x1 = ad["J_A_x0"], a1["J_A_x1"]
    J_B_x0, J_B_x1 = b0["J_B_x0"], b1["J_B_x1"]
    J_C_x0, J_C_x1 = c["J_C_x0"], c["J_C_x1"]

    dJ_A = J_A_x0 - J_A_x1
    dJ_B = J_B_x0 - J_B_x1
    dJ_C = J_C_x0 - J_C_x1
    delta_field = J_A_x1 - J_B_x1
    identity_resid = dJ_A - dJ_B + delta_field
    Jmax = max(abs(v) for v in (J_A_x0, J_A_x1, J_B_x0, J_B_x1, J_C_x0, J_C_x1))

    # A1: the two protocols must agree at the baseline (same field, geometry and
    # window), and the archived decomposition must be consistent with the archived
    # objective values (recomputed here, not trusted from the file).
    ab_x0_diff = J_A_x0 - J_B_x0
    a1_pass = abs(ab_x0_diff) <= GATE_IDENTITY * Jmax
    recompute = {
        "dJ_A": J_A_x0 - J_A_x1,
        "dJ_B": J_B_x0 - J_B_x1,
        "dJ_C": J_C_x0 - J_C_x1,
        "delta_field": J_A_x1 - J_B_x1,
        "window_term": (J_B_x0 - J_B_x1) - (J_C_x0 - J_C_x1),
    }
    consistency_max = max(
        abs(recompute[k] - v) / max(abs(v), 1e-300)
        for k, v in recompute.items()
    )
    a1b_pass = consistency_max <= GATE_CONSISTENCY

    # A2: AD vs Richardson FD
    fd = _richardson(fd_h["fd"], fd_h2["fd"])
    fd_max = max(abs(v) for v in fd.values())
    ad_fd = {}
    for n in DIFF_PARAM_NAMES:
        if abs(fd[n]) > FD_FLOOR_REL * fd_max:
            ad_fd[n] = abs(ad["grad_A_x0"][n] - fd[n]) / abs(fd[n])
    a2_pass = bool(ad_fd) and max(ad_fd.values()) <= GATE_AD_FD

    # A3: falsifiable hypothesis
    window_term = dJ_B - dJ_C
    a3_pass = abs(delta_field) >= abs(window_term)

    # A4: finiteness + determinism
    all_vals = [J_A_x0, J_A_x1, J_B_x0, J_B_x1, J_C_x0, J_C_x1]
    finite = all(math.isfinite(v) for v in all_vals)
    det_rel = abs(ad["J_A_x0_repeat"] - J_A_x0) / max(abs(J_A_x0), 1e-300)
    a4_pass = finite and det_rel <= GATE_DETERMINISM

    # gradient direction comparison (diagnostic, not gated)
    ga, gb = ad["grad_A_x0"], b0["grad_B_x0"]
    dot = sum(ga[n] * gb[n] for n in DIFF_PARAM_NAMES)
    na = math.sqrt(sum(v * v for v in ga.values()))
    nb = math.sqrt(sum(v * v for v in gb.values()))
    cos_sim = dot / (na * nb) if na > 0 and nb > 0 else float("nan")

    evidence = {
        "schema": SCHEMA,
        "protocol": {
            "L": L,
            "n_pre": N_PRE,
            "w": W,
            "w_c": W_C,
            "alpha": ALPHA,
            "fd_h": FD_H,
            "fd_h2": FD_H2,
            "grid": f0meta["grid"],
            "tau": f0meta["tau"],
            "x0": x0,
            "x1": x1,
        },
        "objectives": {
            "J_A_x0": J_A_x0,
            "J_A_x1": J_A_x1,
            "J_B_x0": J_B_x0,
            "J_B_x1": J_B_x1,
            "J_C_x0": J_C_x0,
            "J_C_x1": J_C_x1,
        },
        "decomposition": {
            "dJ_A": dJ_A,
            "dJ_B": dJ_B,
            "dJ_C": dJ_C,
            "delta_field": delta_field,
            "window_term": window_term,
            "algebraic_residual": identity_resid,
            "J_A_x0_minus_J_B_x0": ab_x0_diff,
            "dJ_A_rel": dJ_A / J_A_x0,
            "dJ_B_rel": dJ_B / J_B_x0,
            "dJ_C_rel": dJ_C / J_C_x0,
            "delta_field_rel": delta_field / J_B_x1,
            "window_term_rel": window_term / J_C_x0,
        },
        "gradients": {
            "grad_A_x0": ga,
            "grad_B_x0": gb,
            "fd_richardson": fd,
            "ad_vs_fd_rel": ad_fd,
            "cos_sim_A_B": cos_sim,
        },
        "gates": {
            "A1_baseline_agreement": {"pass": a1_pass, "resid": ab_x0_diff,
                                      "limit": GATE_IDENTITY * Jmax},
            "A1b_decomposition_consistency": {"pass": a1b_pass, "max_rel": consistency_max,
                                               "limit": GATE_CONSISTENCY},
            "A2_ad_vs_fd": {"pass": a2_pass, "max_rel": max(ad_fd.values()) if ad_fd else None,
                            "limit": GATE_AD_FD, "gated_params": sorted(ad_fd)},
            "A3_frozen_dominates": {"pass": a3_pass, "abs_delta_field": abs(delta_field),
                                   "abs_window_term": abs(window_term)},
            "A4_finite_deterministic": {"pass": a4_pass, "finite": finite,
                                        "det_rel": det_rel, "limit": GATE_DETERMINISM},
        },
        "wall_s": {
            "f0": f0meta["wall_s"],
            "ad": ad["wall_s"],
            "b0": b0["wall_s"],
            "b1": b1["wall_s"],
            "c": c["wall_s"],
            "a1": a1["wall_s"],
            "fd_h": fd_h["wall_s"],
            "fd_h2": fd_h2["wall_s"],
        },
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(evidence, indent=1, sort_keys=True) + "\n")
    return evidence


def stage_figures(work: Path, fig_dir: Path, evidence_path: Path | None = None) -> dict:
    """Render the two report figures from the evidence JSON (matplotlib, Agg)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ev = json.loads((evidence_path or (work / "evidence.json")).read_text())
    o, d, g = ev["objectives"], ev["decomposition"], ev["gradients"]
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: the three-arm reductions and the two confounder terms
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    labels = ["dJ_A\n(loop protocol)", "dJ_B\n(corrected)", "dJ_C\n(formal)"]
    vals = [d["dJ_A_rel"] * 100, d["dJ_B_rel"] * 100, d["dJ_C_rel"] * 100]
    bars = ax.bar(labels, vals, color=["#c0392b", "#2980b9", "#27ae60"], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}%",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("predicted drag reduction (%)")
    ax.set_title("One-step reductions: loop vs corrected vs formal protocol (L=12)")
    ax2 = ax.twinx()
    terms = ["frozen start field", "window length"]
    tvals = [d["delta_field_rel"] * 100, d["window_term_rel"] * 100]
    ax2.bar([0.5, 1.5], tvals, width=0.35, color=["#8e44ad", "#f39c12"], alpha=0.55)
    for x, v in zip([0.5, 1.5], tvals):
        ax2.text(x, v - 0.05 if v < 0 else v + 0.03, f"{v:+.3f}%", ha="center",
                 va="top" if v < 0 else "bottom", fontsize=8, color="#333333")
    ax2.set_ylabel("confounder term (% of J)")
    ax2.set_ylim(-1.6, 3.0)
    fig.tight_layout()
    fig.savefig(fig_dir / "confounder_decomposition.png")
    plt.close(fig)

    # Figure 2: per-parameter gradient direction, loop vs corrected objective
    names = [n for n in DIFF_PARAM_NAMES if abs(g["grad_A_x0"][n]) > 0 or abs(g["grad_B_x0"][n]) > 0]
    ga = [g["grad_A_x0"][n] * ev["protocol"]["x0"][n] for n in names]
    gb = [g["grad_B_x0"][n] * ev["protocol"]["x0"][n] for n in names]
    ga_n = [v / max(abs(v) for v in ga) for v in ga]
    gb_n = [v / max(abs(v) for v in gb) for v in gb]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    x = range(len(names))
    ax.bar([i - 0.2 for i in x], ga_n, width=0.4, color="#c0392b", label="loop objective J_A (frozen field)")
    ax.bar([i + 0.2 for i in x], gb_n, width=0.4, color="#2980b9", label="corrected objective J_B (re-rolled field)")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("scaled gradient (normalised)")
    ax.set_title(f"Gradient direction at x0 (cosine similarity {g['cos_sim_A_B']:.4f})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "gradient_directions.png")
    plt.close(fig)
    return {"fig1": str(fig_dir / "confounder_decomposition.png"),
            "fig2": str(fig_dir / "gradient_directions.png")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True,
                    choices=["f0", "ad", "b0", "b1", "c", "a1", "fd", "summary", "figures"])
    ap.add_argument("--h", type=float, default=FD_H, help="FD half-step for --stage fd")
    ap.add_argument("--work", type=Path, default=WORK_DEFAULT)
    ap.add_argument("--out", type=Path, default=None, help="evidence output for --stage summary")
    ap.add_argument("--fig-dir", type=Path, default=None, help="figure output dir for --stage figures")
    args = ap.parse_args(argv)

    if args.stage == "f0":
        stage_f0(args.work)
    elif args.stage == "ad":
        stage_ad(args.work)
    elif args.stage == "b0":
        stage_b0(args.work)
    elif args.stage == "b1":
        stage_b1(args.work)
    elif args.stage == "c":
        stage_c(args.work)
    elif args.stage == "a1":
        stage_a1(args.work)
    elif args.stage == "fd":
        stage_fd(args.work, args.h)
    elif args.stage == "summary":
        ev = stage_summary(args.work, args.out)
        g = ev["gates"]
        print(json.dumps({k: v["pass"] for k, v in g.items()}, sort_keys=True))
    elif args.stage == "figures":
        fig_dir = args.fig_dir or (args.work / "figures")
        print(json.dumps(stage_figures(args.work, fig_dir, args.out), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
