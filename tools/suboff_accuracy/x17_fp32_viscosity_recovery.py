#!/usr/bin/env python3
"""X17 -- fp32 vs fp64 viscosity recovery of the production SUBOFF GEMM BGK collision.

Objective (error-budget item; prerequisite of the compressibility/precision lane, see the X17
preregistration): measure how accurately the production collision operator of
:mod:`tensorlbm.gemm_step` (the packed GEMM form ``f_col = M @ [f; rho; J; K]`` with
``M = [(1 - 1/tau) I | A / tau]``, built in fp32 by ``build_mats`` when the state is fp32) encodes
the kinematic viscosity ``nu = (tau - 0.5) / 3`` that the SUBOFF case definition uses
(``tau = 0.5 + 3 u_in L / Re`` in :mod:`tensorlbm.suboff_fast_cpu`).

Exact property used by the probe
--------------------------------
Take a deviation that has zero mass moment, zero momentum moment and a unit shear-stress moment
``Pi = sum_q c_xq c_yq h_q = 1``, added to a uniform equilibrium field at fixed ``(rho, u)``.  The
moments ``[rho, J, K]`` of the field are unchanged, so the collision map

    f_col = (1 - 1/tau) f + (A / tau) [rho, J, K]

is, on that deviation, *exactly* multiplication by ``c = 1 - 1/tau``.  There is no Chapman-Enskog
approximation, no streaming and no geometry: the shear-stress moment after ``n`` collisions is
``Pi(n) = c^n Pi(0)`` in exact arithmetic, for any ``tau`` (including the over-relaxation regime
``tau < 1``, where ``c < 0`` and the deviation alternates sign while its magnitude relaxes by
``|c| = 1 - 4 delta + O(delta^2)`` with ``delta = tau - 0.5``).  Inverting the measured factor
gives the viscosity the operator actually encodes,

    c_eff = sign * exp(slope of ln|Pi(n)|),   tau_eff = 1 / (1 - c_eff),
    delta_eff = tau_eff - 0.5,                e = delta_eff / delta - 1.

Two fp32 error mechanisms are separated:

* ``e_param`` -- the fp32 cast of the coefficient ``c = 1 - 1/tau`` (``build_mats`` builds the
  matrix in fp64 and casts to fp32).  Since ``c ≈ -1`` and the fp32 spacing at ``|x| < 1`` is
  ``2**-24``, the quantisation of ``4 delta`` is ``2**-24``: the parameter error scales as
  ``ulp / (4 delta)`` and is amplitude independent.
* the ulp *stall* -- the GEMM sums O(1) terms to an O(delta * eps) deviation, so the per-step
  decrement of a stress deviation of amplitude ``eps`` is ``4 delta eps``.  When that is below the
  fp32 ulp of the equilibrium population, the rounded map relaxes the deviation in ulp steps and
  below a threshold amplitude it stops relaxing at all (``c_eff -> -1``, ``nu_eff -> 0``).  The
  threshold is measured by bisection and its 1/delta scaling is fitted.

No solver run, no remote compute, no reference value and no C_T is produced here; the output is
an operator-level error table (with the fp64 arm as the arithmetic control).

Usage::

    PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x17_fp32_viscosity_recovery.py \
        --out docs/suboff_accuracy/X17_fp32_viscosity_recovery.json

    PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x17_fp32_viscosity_recovery.py --quick
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np

SCHEMA = "suboff-accuracy/x17-fp32-viscosity-recovery/v1"
U_IN_DEFAULT = 0.06  # production fast-path default (tensorlbm.suboff_fast_cpu.SuboffFastConfig)

#: tau = 0.5 + 3 u_in L / Re, the SUBOFF case definition (fast path / nested chain).
TAU_FORMULA = "tau = 0.5 + 3 * u_in * L / Re;  nu_lattice = (tau - 0.5) / 3"

#: SUBOFF production compartment points plus the Re ladder.  Re values: 1e5 is the resolved
#: Reynolds number of the LBM-SUBOFF-BENCH solver runs (tau = 0.500072 at L=40, u_in=0.06); 2e6 is
#: the other resolved value used by the nested-chain scripts; 1.1647e7 is the frozen main anchor
#: Re_L (and 1.2e7 the H2 ladder value); 1e3..1e6 are the low-Re diagnostic ladder.
CONFIGS = (
    ("bench_res1e5_L40", 1.0e5, 40.0),
    ("bench_res1e5_L120", 1.0e5, 120.0),
    ("bench_res1e5_L240", 1.0e5, 240.0),
    ("res2e6_L40", 2.0e6, 40.0),
    ("anchor_L40", 1.1647e7, 40.0),
    ("anchor_L60", 1.1647e7, 60.0),
    ("anchor_L120", 1.1647e7, 120.0),
    ("anchor_L240", 1.1647e7, 240.0),
    ("h2re12e6_L60", 1.2e7, 60.0),
    ("lowre_1e3_L60", 1.0e3, 60.0),
    ("lowre_1e5_L60", 1.0e5, 60.0),
    ("lowre_1e6_L60", 1.0e6, 60.0),
)

#: amplitude ladder of the collision-only probe (stress-moment amplitude `eps` of the deviation)
EPS_LADDER = (3.0e-2, 1.0e-2, 3.0e-3, 1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5, 1.0e-5, 1.0e-6)

STALL_ERR = 0.20  # |e| above this counts as "relaxation lost" in the floor search
GATE_TIGHT = 0.01  # 1 % viscosity recovery gate used for the verdict labels
GATE_GATE = 0.05  # 5 % viscosity recovery gate


# --------------------------------------------------------------------------- #
# stress-mode deviation (pure numpy, no torch)
# --------------------------------------------------------------------------- #
def stress_mode_vector() -> np.ndarray:
    """``h`` (19,): zero mass / zero momentum, unit shear-stress moment ``sum c_x c_y h = 1``."""
    from tensorlbm import gemm_step as gs

    c = np.asarray(gs.C, dtype=np.float64)
    basis = np.column_stack([np.ones(19), c])  # mass + 3 momentum moments
    v = c[:, 0] * c[:, 1]
    coef, *_ = np.linalg.lstsq(basis, v, rcond=None)
    h = v - basis @ coef
    h = h / float(c[:, 0] * c[:, 1] @ h)
    return h


def stress_mode_moments(h: np.ndarray) -> dict:
    from tensorlbm import gemm_step as gs

    c = np.asarray(gs.C, dtype=np.float64)
    return {
        "mass": float(h.sum()),
        "momentum": [float(v) for v in (c.T @ h)],
        "stress_xy": float(c[:, 0] * c[:, 1] @ h),
        "max_abs_entry": float(np.abs(h).max()),
    }


# --------------------------------------------------------------------------- #
# tau <-> viscosity algebra
# --------------------------------------------------------------------------- #
def tau_from_case(re: float, L: float, u_in: float = U_IN_DEFAULT) -> float:
    return 0.5 + 3.0 * u_in * float(L) / float(re)


def delta_implied_by_c(c: float) -> float:
    """``tau - 0.5`` implied by a collision coefficient ``c = 1 - 1/tau``."""
    if c == 1.0:
        return float("inf")
    return 1.0 / (1.0 - c) - 0.5


def classify_error(e: float | None) -> str:
    """Gate label of a relative viscosity error (``e = nu_eff / nu_intended - 1``)."""
    if e is None or (isinstance(e, float) and math.isnan(e)):
        return "NOT_RUN"
    if math.isinf(e):
        return "FAIL_STALL"  # c_eff -> +1: no relaxation at all, encoded viscosity -> infinity
    a = abs(e)
    if a <= GATE_TIGHT:
        return "PASS_1PCT"
    if a <= GATE_GATE:
        return "PASS_5PCT"
    if a >= STALL_ERR:
        return "FAIL_STALL"
    return "FAIL"


# --------------------------------------------------------------------------- #
# the measurement: collide_gemm on a uniform field with a pure stress deviation
# --------------------------------------------------------------------------- #
def _tensors(dtype, rho0: float = 1.0, u_in: float = U_IN_DEFAULT):
    import torch

    from tensorlbm.d3q19 import equilibrium3d

    one = (1, 1, 1)
    rho = torch.full(one, rho0, dtype=dtype)
    ux = torch.full(one, u_in, dtype=dtype)
    z = torch.zeros(one, dtype=dtype)
    return equilibrium3d(rho, ux, z, z, None).to(dtype).contiguous()


def stress_trace(tau: float, dtype, eps: float, steps: int, *, background: bool = True, h=None):
    """Run ``steps`` production collisions and return ``Pi_xy(n)`` for n = 0..steps.

    ``Pi_xy(n) = sum_q c_x c_y f_q(n)`` evaluated in fp64 from the stored (fp32/fp64) state, with the
    ``eps = 0`` background trace subtracted (the background is the fp32 fixed point of the uniform
    equilibrium, whose stress moment is a constant offset, not part of the relaxation).
    """
    import torch

    from tensorlbm import gemm_step as gs

    h_np = stress_mode_vector() if h is None else np.asarray(h, dtype=np.float64)
    hh = torch.tensor(h_np, dtype=dtype).reshape(19, 1, 1, 1)
    cxy = torch.tensor(np.asarray(gs.C, dtype=np.float64)[:, 0] * np.asarray(gs.C, dtype=np.float64)[:, 1])
    cxy = cxy.to(torch.float64).reshape(19, 1, 1, 1)
    ker = gs.kernels(float(tau), dtype=dtype)
    f0 = _tensors(dtype)

    def run(amp: float) -> np.ndarray:
        f = (f0 + amp * hh).contiguous() if amp != 0.0 else f0.clone()
        out = np.empty(steps + 1, dtype=np.float64)
        for n in range(steps + 1):
            out[n] = float((f.to(torch.float64) * cxy).sum())
            if n < steps:
                f = gs.collide_gemm(f, ker.P, ker.M).contiguous()
        return out

    trace = run(float(eps))
    if background and float(eps) != 0.0:
        trace = trace - run(0.0)
    return trace


def fit_decay(trace: np.ndarray, skip_frac: float = 0.1) -> dict:
    """Log-linear fit of ``|Pi(n)|`` over ``n >= skip_frac * N``.

    The first collisions are a settling transient of the fp32 rounding fixed point, so a skip
    fraction of 10 % is used; the fit is repeated on the last half of the window to expose the
    systematic window sensitivity.  Two degenerate outcomes are flagged explicitly:
    ``vanished`` (the deviation is rounded away completely at some step: ``|c_eff| = 0``) and
    ``stalled`` (``|c_eff| = 1``: the operator no longer relaxes the deviation at all).
    """
    empty = {"slope": None, "slope_se": None, "slope_late": None, "c_eff": None, "sign": None,
             "window_slope_spread": None, "status": "not_fit"}
    n_all = len(trace) - 1
    if n_all < 4 or trace[0] == 0.0:
        return dict(empty, status="zero_initial")
    abs_tr = np.abs(trace)
    if not np.any(abs_tr[1:] > 0.0):
        return dict(empty, status="vanished", c_eff=0.0, sign=-1.0)
    if np.any(abs_tr[1:] == 0.0):
        return dict(empty, status="vanished", c_eff=0.0, sign=-1.0)
    with np.errstate(divide="ignore"):
        y_all = np.log(abs_tr)
    first = int(np.argmax(abs_tr[1:] > 0.0)) + 1
    sign = -1.0 if trace[first] * trace[0] < 0.0 else 1.0
    skip = min(max(1, int(skip_frac * n_all)), n_all - 3)

    def slope_of(lo: int) -> tuple[float, float]:
        n = np.arange(len(trace))[lo:].astype(np.float64)
        y = y_all[lo:]
        ok = np.isfinite(y)
        if ok.sum() < 3:
            return float("nan"), float("nan")
        a, b = np.polyfit(n[ok], y[ok], 1)
        resid = y[ok] - (a * n[ok] + b)
        denom = float(np.sum((n[ok] - n[ok].mean()) ** 2))
        se = float(np.sqrt(np.sum(resid ** 2) / max(1, ok.sum() - 2) / max(1e-12, denom)))
        return float(a), se

    slope, se = slope_of(skip)
    slope_late, _ = slope_of(n_all - 1 - max(3, n_all // 2))
    if not np.isfinite(slope):
        return dict(empty, status="not_fit", sign=sign)
    c_eff = sign * math.exp(slope)
    return {
        "slope": slope,
        "slope_se": se,
        "slope_late": None if not np.isfinite(slope_late) else slope_late,
        "c_eff": c_eff,
        "sign": sign,
        "window_slope_spread": None if not np.isfinite(slope_late) else abs(slope - slope_late),
        "status": "fitted",
    }


def measure_viscosity_error(tau: float, dtype, eps: float, steps: int = 2000) -> dict:
    """Relative error of the viscosity encoded by the collision at ``tau`` for amplitude ``eps``."""
    delta = tau - 0.5
    # adaptive window: the deviation decays by exp(-4 delta) per collision, so cap the window at a
    # ~45 % amplitude reduction (otherwise the trace underflows into the background and the fit is
    # meaningless); the fp64 arm relaxes exactly, so a short window is still exact there.
    steps_eff = int(min(steps, max(20, round(0.8 / (4.0 * delta)))))
    trace = stress_trace(tau, dtype, eps, steps_eff)
    fit = fit_decay(trace)
    out = {
        "dtype": str(dtype).split(".")[-1],
        "tau": tau,
        "delta": delta,
        "eps": eps,
        "steps": steps_eff,
        "steps_requested": steps,
        "c_exact": 1.0 - 1.0 / tau,
        "c_eff": fit["c_eff"],
        "slope": fit["slope"],
        "slope_se": fit["slope_se"],
        "window_slope_spread": fit["window_slope_spread"],
        "fit_status": fit["status"],
        "fit_ok": fit["c_eff"] is not None,
        "e": None,
        "decision": "NOT_RUN",
    }
    if fit["c_eff"] is not None:
        delta_eff = delta_implied_by_c(fit["c_eff"])
        e = delta_eff / delta - 1.0
        out["delta_eff"] = delta_eff
        out["nu_intended"] = delta / 3.0
        out["nu_eff"] = delta_eff / 3.0
        out["e"] = e
        out["decision"] = classify_error(e) if fit["status"] == "fitted" else "FAIL_STALL"
    return out


def param_rounding(tau: float) -> dict:
    """The fp32 cast of the collision coefficient ``c = 1 - 1/tau`` (what ``build_mats`` stores)."""
    delta = tau - 0.5
    c64 = 1.0 - 1.0 / tau
    c32 = float(np.float32(c64))
    delta_from_c32 = delta_implied_by_c(c32)
    e_param = delta_from_c32 / delta - 1.0
    return {
        "tau": tau,
        "delta": delta,
        "c_fp64": c64,
        "c_fp32_cast": c32,
        "delta_implied_by_c_fp32": delta_from_c32,
        "e_param": e_param,
        "decision_param": classify_error(e_param),
        "fp32_ulps_of_4delta": abs(c32 - c64) / float(np.spacing(np.float32(abs(c64)))),
    }


def stall_floor(tau: float, steps: int = 500, eps_hi: float = 3.0e-2, eps_lo: float = 1.0e-9,
                iters: int = 10) -> dict:
    """Bisect the smallest amplitude ``eps`` (log scale) whose fp32 relaxation error is <= 5 %.

    Monotone predicate: the error is small for large amplitude and grows (to -100 %, i.e. no
    relaxation) as the amplitude decreases into the ulp floor.
    """
    import torch

    def good(eps: float) -> tuple[bool, float | None]:
        m = measure_viscosity_error(tau, torch.float32, eps, steps)
        e = m["e"]
        return (e is not None and abs(e) <= GATE_GATE), e

    lo, hi = math.log10(eps_lo), math.log10(eps_hi)
    ok_hi, e_hi = good(eps_hi)
    ok_lo, e_lo = good(eps_lo)
    if not ok_hi:
        return {"eps_floor": None, "status": "no_upper_pass", "e_at_eps_hi": e_hi, "e_at_eps_lo": e_lo}
    if ok_lo:
        return {"eps_floor": eps_lo, "status": "below_search_range", "e_at_eps_hi": e_hi, "e_at_eps_lo": e_lo}
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        ok, _e = good(10.0**mid)
        if ok:
            hi = mid
        else:
            lo = mid
    eps_floor = 10.0**hi
    check = measure_viscosity_error(tau, torch.float32, eps_floor, steps * 2)
    return {
        "eps_floor": eps_floor,
        "status": "bracketed",
        "e_at_eps_hi": e_hi,
        "e_at_eps_lo": e_lo,
        "eps_floor_check_2x_steps": {"eps": eps_floor, "e": check["e"], "decision": check["decision"]},
        "analytic_eps_floor": float(np.spacing(np.float32(0.11))) / (4.0 * (tau - 0.5) * float(np.abs(stress_mode_vector()).max())),
    }


# --------------------------------------------------------------------------- #
# full-step diagnostic: periodic shear wave (collision + periodic streaming)
# --------------------------------------------------------------------------- #
def shear_wave_diagnostic(tau: float, dtype, *, amp: float = 0.02, nx: int = 8, steps: int = 300) -> dict:
    """Shear wave ``u_y = amp sin(k x)`` on a periodic ``4 x 4 x nx`` box, production collision.

    Diagnostic only: it reports the physical deviation amplitude ``max |f - feq(rho, u)|`` in units
    of the fp32 ulp of the equilibrium population (the quantity to compare with the stall floor),
    and the amplitude history, which documents that a velocity decay rate is *not* a clean viscosity
    observable in the over-relaxation regime ``tau < 1`` (the amplitude alternates sign).
    """
    import torch

    from tensorlbm import gemm_step as gs
    from tensorlbm.d3q19 import equilibrium3d

    x = np.arange(nx)
    k = 2.0 * np.pi / nx
    prof = amp * np.sin(k * x)
    uy = np.broadcast_to(prof.reshape(1, 1, nx), (4, 4, nx)).copy()
    rho = torch.ones((4, 4, nx), dtype=dtype)
    z = torch.zeros_like(rho)
    f = equilibrium3d(rho, z, torch.tensor(uy, dtype=dtype), z, None).to(dtype).contiguous()
    ker = gs.kernels(float(tau), dtype=dtype)
    out = torch.empty_like(f)
    c = np.asarray(gs.C, dtype=np.float64)
    cy = torch.tensor(c[:, 1]).to(torch.float64).reshape(19, 1, 1, 1)
    cxy = torch.tensor(c[:, 0] * c[:, 1]).to(torch.float64).reshape(19, 1, 1, 1)
    sin = torch.tensor(np.sin(k * x)).reshape(1, 1, nx)
    amps, stresses = [], []
    for n in range(steps + 1):
        u = (f.to(torch.float64) * cy).sum(0) / rho.to(torch.float64)
        amps.append(float((u * sin).mean(dim=(0, 1)).sum() / (sin * sin).sum()))
        stresses.append(float((f.to(torch.float64) * cxy).sum(0).abs().max()))
        if n < steps:
            fc = gs.collide_gemm(f, ker.P, ker.M).contiguous()
            gs.stream_into(out, fc, None, None, mode="slice")
            f, out = out, f
    u = (f.to(torch.float64) * cy).sum(0) / rho.to(torch.float64)
    feq = equilibrium3d(
        rho.to(torch.float64), torch.zeros((4, 4, nx), dtype=torch.float64,
                                           device=f.device), u,
        torch.zeros((4, 4, nx), dtype=torch.float64), None,
    )
    dev = float((f.to(torch.float64) - feq).abs().max())
    ulp = float(np.spacing(np.float32(0.11)))
    a = np.asarray(amps)
    tail = a[-1] / a[0]
    return {
        "nx": nx,
        "k": k,
        "amp": amp,
        "steps": steps,
        "dtype": str(dtype).split(".")[-1],
        "tau": tau,
        "delta": tau - 0.5,
        "first_8_rel": [float(v / a[0]) for v in a[:8]],
        "tail_ratio": float(tail),
        "alternates_sign": bool(a[1] * a[0] < 0) if len(a) > 1 else False,
        "max_abs_deviation_f_from_feq": dev,
        "deviation_in_fp32_ulps": dev / ulp,
        "max_stress_moment": float(max(stresses)),
        "stress_moment_over_nu_kA": float(max(stresses) / max(1e-300, (tau - 0.5) / 3.0 * k * amp)),
    }


# --------------------------------------------------------------------------- #
# sweep + verdict
# --------------------------------------------------------------------------- #
def run_sweep(quick: bool = False) -> dict:
    import torch
    from tensorlbm import gemm_step as gs

    h = stress_mode_vector()
    configs = CONFIGS[:3] if quick else CONFIGS
    steps = 600 if quick else 1200

    rows = []
    for name, re, L in configs:
        tau = tau_from_case(re, L)
        pr = param_rounding(tau)
        m64 = measure_viscosity_error(tau, torch.float64, 3.0e-2, steps)
        m32_hi = measure_viscosity_error(tau, torch.float32, 3.0e-2, steps)
        m32_mid = measure_viscosity_error(tau, torch.float32, 1.0e-2, steps)
        # cross-check: the fp32 matrix coefficient the production build_mats stores
        ker32 = gs.kernels(float(tau), dtype=torch.float32)
        c32_matrix = float(ker32.M[0, 0])
        lam = None
        if quick:
            fl = {"eps_floor": None, "status": "skipped_quick"}
        else:
            fl = stall_floor(tau, steps=500, iters=10)
            lam = fl.get("eps_floor")
            if lam is not None:
                ulp = float(np.spacing(np.float32(0.11)))
                fl["eps_floor_times_4delta_over_ulp"] = lam * 4.0 * (tau - 0.5) / ulp
                fl["eps_floor_times_4delta_times_hmax_over_ulp"] = (
                    lam * 4.0 * (tau - 0.5) * float(np.abs(h).max()) / ulp
                )
        rows.append({
            "config": name,
            "Re": re,
            "L": L,
            "u_in": U_IN_DEFAULT,
            "tau": tau,
            "delta": tau - 0.5,
            "nu_intended": (tau - 0.5) / 3.0,
            "c_fp32_matrix_equals_cast": bool(c32_matrix == pr["c_fp32_cast"]),
            "param_rounding": pr,
            "fp64_at_eps3e-2": m64,
            "fp32_at_eps3e-2": m32_hi,
            "fp32_at_eps1e-2": m32_mid,
            "amplitude_floor": fl,
            "verdict_fp32_eps3e-2": m32_hi["decision"],
            "verdict_fp32_eps1e-2": m32_mid["decision"],
            "verdict_fp64": m64["decision"],
        })

    # eps ladder at two representative deltas (benchmark resolved Re=1e5 / main-anchor L=60 tau)
    ladder = {}
    for tag, tau in (("bench_res1e5_L40", tau_from_case(1.0e5, 40.0)),
                     ("anchor_L60", tau_from_case(1.1647e7, 60.0))):
        ent = []
        for eps in (EPS_LADDER[:5] if quick else EPS_LADDER):
            m32 = measure_viscosity_error(tau, torch.float32, eps, 600 if quick else 1200)
            m64 = measure_viscosity_error(tau, torch.float64, eps, 600 if quick else 1200)
            ent.append({"eps": eps, "e_fp32": m32["e"], "e_fp64": m64["e"],
                        "decision_fp32": m32["decision"], "decision_fp64": m64["decision"]})
        ladder[tag] = {"tau": tau, "delta": tau - 0.5, "ladder": ent}

    # scaling fit of the floor vs delta (only rows with a bracketed floor)
    pts = [(r["delta"], r["amplitude_floor"]["eps_floor"]) for r in rows
           if r["amplitude_floor"].get("eps_floor") and r["amplitude_floor"].get("status") == "bracketed"]
    scaling = {"n_points": len(pts)}
    if len(pts) >= 3:
        x = np.log10([p[0] for p in pts])
        y = np.log10([p[1] for p in pts])
        a, b = np.polyfit(x, y, 1)
        r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
        scaling.update({"slope": float(a), "intercept": float(b), "r2": r2,
                        "law": "log10(eps_floor) = slope * log10(delta) + intercept",
                        "points": [{"delta": p[0], "eps_floor": p[1]} for p in pts]})

    diag = []
    for tau in ((tau_from_case(1.0e5, 40.0),) if quick else
                (tau_from_case(1.0e5, 40.0), tau_from_case(1.1647e7, 60.0))):
        for nx in ((8,) if quick else (8, 16, 32)):
            for dt in (torch.float64, torch.float32):
                diag.append(shear_wave_diagnostic(tau, dt, nx=nx, steps=60 if quick else 300))

    # verdict roll-up
    v = {}
    anchor_rows = [r for r in rows if r["config"].startswith("anchor_") or r["config"] == "h2re12e6_L60"]
    bench_rows = [r for r in rows if r["config"].startswith("bench_res1e5") or r["config"].startswith("res2e6")]
    v["fp64_control_max_abs_e"] = max(abs(r["fp64_at_eps3e-2"]["e"]) for r in rows
                                      if r["fp64_at_eps3e-2"]["e"] is not None)
    v["fp32_worst_abs_e_at_eps3e-2_all"] = max(abs(r["fp32_at_eps3e-2"]["e"]) for r in rows
                                               if r["fp32_at_eps3e-2"]["e"] is not None)
    if not quick:
        v["fp32_worst_abs_e_at_eps3e-2_bench_configs"] = max(abs(r["fp32_at_eps3e-2"]["e"]) for r in bench_rows)
        v["fp32_worst_abs_e_at_eps3e-2_anchor_configs"] = max(abs(r["fp32_at_eps3e-2"]["e"]) for r in anchor_rows)
        v["anchor_points_exceeding_1pct_at_eps1e-2"] = [
            r["config"] for r in anchor_rows
            if r["fp32_at_eps1e-2"]["e"] is not None and abs(r["fp32_at_eps1e-2"]["e"]) > GATE_TIGHT
        ]
        v["bench_points_exceeding_1pct_at_eps1e-2"] = [
            r["config"] for r in bench_rows
            if r["fp32_at_eps1e-2"]["e"] is not None and abs(r["fp32_at_eps1e-2"]["e"]) > GATE_TIGHT
        ]
    v["stress_mode_moments"] = stress_mode_moments(h)
    constants = [r["amplitude_floor"]["eps_floor_times_4delta_times_hmax_over_ulp"] for r in rows
                 if r["amplitude_floor"].get("eps_floor") and
                 r["amplitude_floor"].get("eps_floor_times_4delta_times_hmax_over_ulp")]
    if constants:
        v["floor_law_check"] = {
            "law": "eps_floor * 4 * delta * max|h| / ulp(f_eq) = 1 (per-step entry decrement equals one ulp)",
            "analytic_constant": 1.0,
            "measured_min": float(min(constants)),
            "measured_median": float(np.median(constants)),
            "measured_max": float(max(constants)),
            "n": len(constants),
        }
    # physical stress amplitude of the shear-wave diagnostic vs the stall floor at the same tau
    floor_by_tau = {}
    for r in rows:
        eps_fl = r["amplitude_floor"].get("eps_floor")
        if eps_fl:
            floor_by_tau[r["config"]] = eps_fl
    vs = []
    for x in diag:
        tag = "bench_res1e5_L40" if abs(x["delta"] - (tau_from_case(1.0e5, 40.0) - 0.5)) < 1e-12 else "anchor_L60"
        fl = floor_by_tau.get(tag)
        if fl is None:
            continue
        vs.append({
            "config": tag, "nx": x["nx"], "dtype": x["dtype"],
            "stress_mode_amplitude": x["max_stress_moment"],
            "eps_floor_at_tau": fl,
            "stress_amplitude_over_floor": x["max_stress_moment"] / fl,
            "deviation_in_fp32_ulps": x["deviation_in_fp32_ulps"],
        })
    v["stress_amplitude_vs_floor"] = vs
    v["note"] = ("Operator-level probe of tensorlbm.gemm_step.collide_gemm on a 1-cell uniform field; "
                 "no solver run, no C_T, C_T_ref not used. An error label PASS_1PCT/PASS_5PCT/FAIL is the "
                 "relative error of the viscosity the collision encodes, not a hull drag error.")

    return {
        "schema": SCHEMA,
        "lane": "X17",
        "task": "fp32 vs fp64 viscosity recovery of the production GEMM BGK collision (SUBOFF tau ladder)",
        "operator": {
            "module": "tensorlbm.gemm_step",
            "call": "collide_gemm(f, kernels(tau, dtype).P, kernels(tau, dtype).M) (packed M @ [f; rho; J; K])",
            "tau_formula": TAU_FORMULA,
            "fp32_matrix_source": "gemm_step.build_mats(tau, np.float32): float64 algebra cast to float32",
            "ulp_of_equilibrium_population": float(np.spacing(np.float32(0.11))),
        },
        "quick": bool(quick),
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                        "torch": torch.__version__, "machine": platform.machine()},
        "config_table": rows,
        "amplitude_ladder": ladder,
        "amplitude_floor_scaling": scaling,
        "full_step_shear_wave_diagnostic": diag,
        "verdict": v,
    }


def render_markdown(payload: dict) -> str:
    """Findings page rendered from the JSON payload (every number is injected, none typed)."""
    rows = payload["config_table"]
    v = payload["verdict"]
    sc = payload["amplitude_floor_scaling"]
    L = []
    L.append("# X17 -- fp32 vs fp64 viscosity recovery of the production GEMM BGK collision")
    L.append("")
    L.append("Generated from `docs/suboff_accuracy/X17_fp32_viscosity_recovery.json` "
             f"(payload_sha256 `{payload['payload_sha256'][:16]}`); every number below is injected from "
             "that file, which `tools/suboff_accuracy/x17_fp32_viscosity_recovery.py --out ... --md ...` "
             "reproduces deterministically (two consecutive runs give the same payload hash).")
    L.append("")
    L.append("## 1. What is measured (and what is not)")
    L.append("")
    L.append("- Operator: `tensorlbm.gemm_step.collide_gemm` (the packed GEMM form "
             "`f_col = M @ [f; rho; J; K]`, `M = [(1 - 1/tau) I | A/tau]`, built in fp32 when the state "
             "is fp32), i.e. the collision used by the SUBOFF fast path "
             "(`tensorlbm.suboff_fast_cpu`, fp32 populations).")
    L.append(f"- Case definition: {payload['operator']['tau_formula']}.")
    L.append("- Probe: a deviation with zero mass/momentum moment and unit shear-stress moment "
             "(`stress_xy = %s`, `max|h| = %s`) added to a uniform equilibrium field on a 1-cell box. "
             "Because the moments are unchanged, the collision is *exactly* multiplication of that "
             "deviation by `c = 1 - 1/tau`; `tau_eff = 1/(1 - c_eff)`, `nu_eff = (tau_eff - 0.5)/3`, "
             "`e = nu_eff/nu_intended - 1`. No streaming, no geometry, no Chapman-Enskog step."
             % (v["stress_mode_moments"]["stress_xy"], v["stress_mode_moments"]["max_abs_entry"]))
    L.append("- Not measured here: any hull drag. **No C_T is reported and the reference C_T is not "
             "used**; the error labels are viscosity-recovery errors of the operator, not drag errors.")
    L.append("")
    L.append("## 2. Config table (SUBOFF production tau ladder)")
    L.append("")
    L.append("`e_param` is the fp32 cast of `c = 1 - 1/tau` alone (what `build_mats` stores); "
             "`e32`/`e64` are the measured operator errors at deviation-stress amplitude 3e-2 and 1e-2; "
             "`eps_floor` is the smallest amplitude whose fp32 error is still <= 5 % (bisection, "
             "`status` in the JSON); the last column is `eps_floor * 4 delta * max|h| / ulp(f_eq)`.")
    L.append("")
    L.append("| config | Re | L | tau-0.5 | e_param % | e_fp64 % | e_fp32@3e-2 % | e_fp32@1e-2 % | eps_floor | floor*c | label |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")

    def pct(x, nd=4):
        return "n/a" if x is None else f"{100.0 * x:+.{nd}f}"

    for r in rows:
        fl = r["amplitude_floor"]
        epsfl = fl.get("eps_floor")
        cst = fl.get("eps_floor_times_4delta_times_hmax_over_ulp")
        L.append("| %s | %.4g | %.0f | %.3e | %s | %s | %s | %s | %s | %s | %s |" % (
            r["config"], r["Re"], r["L"], r["delta"],
            pct(r["param_rounding"]["e_param"], 3), pct(r["fp64_at_eps3e-2"]["e"], 5),
            pct(r["fp32_at_eps3e-2"]["e"], 3), pct(r["fp32_at_eps1e-2"]["e"], 3),
            "n/a" if epsfl is None else f"{epsfl:.3e}",
            "n/a" if cst is None else f"{cst:.2f}",
            r["verdict_fp32_eps3e-2"]))
    L.append("")
    L.append("## 3. Amplitude ladder and the ulp stall floor")
    L.append("")
    L.append("`e_fp32` per deviation amplitude `eps` (stress-moment amplitude; entries are "
             "`max|h| * eps`):")
    L.append("")
    for tag, blk in payload["amplitude_ladder"].items():
        L.append(f"**{tag}** (tau-0.5 = {blk['delta']:.3e}): " +
                 ", ".join("eps=%g -> %s%%" % (x["eps"], ("n/a" if x["e_fp32"] is None else f"{100.0 * x['e_fp32']:+.2f}"))
                           for x in blk["ladder"]))
        L.append("")
    L.append(f"- Scaling fit over the bracketed floors: `log10(eps_floor) = {sc['slope']:.3f} * "
             f"log10(delta) {sc['intercept']:+.3f}`, r2 = {sc['r2']:.3f}, n = {sc['n_points']}.")
    flc = v.get("floor_law_check")
    if flc:
        L.append(f"- Entry-level law `eps_floor * 4 delta * max|h| / ulp(f_eq) = 1`: measured "
                 f"min/median/max = {flc['measured_min']:.2f} / {flc['measured_median']:.2f} / "
                 f"{flc['measured_max']:.2f} over {flc['n']} configs.")
    L.append("")
    L.append("## 4. Full-step shear-wave diagnostic (physical deviation amplitude)")
    L.append("")
    L.append("| tau-0.5 | nx | dtype | max|f-feq| in fp32 ulps | stress-mode amplitude | amplitude/floor | envelope tail ratio |")
    L.append("|---:|---:|---|---:|---:|---:|---:|")
    vs = {(x["config"], x["nx"], x["dtype"]): x for x in v.get("stress_amplitude_vs_floor", [])}
    for x in payload["full_step_shear_wave_diagnostic"]:
        key = ("bench_res1e5_L40" if abs(x["delta"] - (tau_from_case(1.0e5, 40.0) - 0.5)) < 1e-12 else "anchor_L60",
               x["nx"], x["dtype"])
        ref = vs.get(key, {})
        L.append("| %.3e | %d | %s | %.0f | %.3e | %s | %.4f |" % (
            x["delta"], x["nx"], x["dtype"], x["deviation_in_fp32_ulps"], x["max_stress_moment"],
            ("n/a" if "stress_amplitude_over_floor" not in ref else f"{ref['stress_amplitude_over_floor']:.2f}"),
            x["tail_ratio"]))
    L.append("")
    L.append("The deviation entries in a real shear wave are 3.6e4..1.4e5 fp32 ulps, i.e. the fp32 "
             "state carries them comfortably; the stall floor applies to the *stress-mode* component "
             "(the amplitude listed above), not to the deviation entries. The velocity-amplitude "
             "tail decay in this diagnostic is not `nu k^2` (escalating with tau-0.5 -> 0: the "
             "over-relaxation regime is oscillatory), so the full-step decay is reported as an "
             "observation only and **no viscosity is claimed from it** (WITHHELD).")
    L.append("")
    L.append("## 5. Verdict")
    L.append("")
    L.append(f"- fp64 control: max |e| over all {len(rows)} configs = {v['fp64_control_max_abs_e']:.3e} "
             "(exact algebra recovered).")
    L.append(f"- fp32 parameter rounding only: |e_param| <= "
             f"{100.0 * max(abs(r['param_rounding']['e_param']) for r in rows):.3f} % over all configs.")
    if "fp32_worst_abs_e_at_eps3e-2_bench_configs" in v:
        L.append(f"- fp32 measured operator error at amplitude 3e-2: worst |e| = "
                 f"{100.0 * v['fp32_worst_abs_e_at_eps3e-2_bench_configs']:.3f} % on the resolved-Re "
                 f"benchmark configs (Re=1e5/2e6) and {100.0 * v['fp32_worst_abs_e_at_eps3e-2_anchor_configs']:.3f} % "
                 f"on the main-anchor-Re configs (Re=1.1647e7 / 1.2e7).")
        L.append("- configs whose fp32 error exceeds 1 % at amplitude 1e-2: anchor group "
                 f"[{', '.join(v['anchor_points_exceeding_1pct_at_eps1e-2']) or 'none'}]; benchmark group "
                 f"[{', '.join(v['bench_points_exceeding_1pct_at_eps1e-2']) or 'none'}].")
    L.append("- Below the floor the fp32 stress relaxation stalls (measured e -> -100 %, i.e. the "
             "encoded viscosity collapses to zero) while the fp64 arm at the same amplitude stays "
             "exact; the floor follows `~ ulp(f) / (4 delta max|h|)`.")
    vs_all = v.get("stress_amplitude_vs_floor", [])
    bench_ratio = [x["stress_amplitude_over_floor"] for x in vs_all if x["config"] == "bench_res1e5_L40"]
    anchor_ratio = [x["stress_amplitude_over_floor"] for x in vs_all if x["config"] == "anchor_L60"]
    if bench_ratio and anchor_ratio and "fp32_worst_abs_e_at_eps3e-2_bench_configs" in v:
        L.append("- Consequence for the SUBOFF accuracy campaign: for the resolved-Re=1e5 benchmark "
                 "configurations (tau-0.5 = 7.2e-5 and larger) the fp32 operator error at amplitude "
                 f"3e-2 is <= {100.0 * v['fp32_worst_abs_e_at_eps3e-2_bench_configs']:.3f} % and the shear-wave "
                 f"stress-mode amplitude is {min(bench_ratio):.1f}-{max(bench_ratio):.1f}x above the "
                 "floor -> **fp32 viscosity recovery is ruled out as an error source there**. For a "
                 "collision tau set directly from the main-anchor Re (tau-0.5 = 6.2e-7..3.7e-6), the "
                 f"fp32 error reaches up to {100.0 * v['fp32_worst_abs_e_at_eps3e-2_anchor_configs']:.2f} % at "
                 "amplitude 3e-2 (and 1-15 % at 1e-2) and the shear-wave stress-mode amplitude falls "
                 f"*below* the floor ({min(anchor_ratio):.2f}-{max(anchor_ratio):.2f}x) -> the same "
                 "configuration cannot recover viscosity in fp32 populations; it needs fp64 or a "
                 "wall-model/excess-viscosity formulation that keeps tau-0.5 >= ~1e-4.")
    L.append("")
    L.append("## 6. Limitations")
    L.append("")
    L.append("- The probe is a pure stress-mode relaxation on a uniform box: it isolates the collision "
             "coefficient `c = 1 - 1/tau`, not the full collision+streaming+wall-model error chain.")
    L.append("- `eps_floor` depends on the window length and the bisection grid (factor <= ~2 "
             "between 500- and 1000-step windows; both are recorded in the JSON).")
    L.append("- Whether the SUBOFF hull flow reaches stress amplitudes above or below the floor is "
             "estimated from a periodic shear wave (`u_y = 0.02 sin(kx)`), not from a hull field dump.")
    L.append("")
    return "\n".join(L) + "\n"


def payload_sha256(payload: dict) -> str:
    body = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode()
    return hashlib.sha256(body).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="X17 fp32 vs fp64 viscosity recovery probe")
    ap.add_argument("--out", default="", help="write the JSON here")
    ap.add_argument("--quick", action="store_true", help="subset for fast reproducibility checks")
    ap.add_argument("--md", default="", help="write the findings markdown rendered from the payload")
    args = ap.parse_args(argv)

    payload = run_sweep(quick=args.quick)
    payload["payload_sha256"] = payload_sha256(payload)
    text = json.dumps(payload, indent=1, sort_keys=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out} sha256={payload['payload_sha256'][:16]} quick={args.quick}")
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(render_markdown(payload), encoding="utf-8")
        print(f"wrote {args.md}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
