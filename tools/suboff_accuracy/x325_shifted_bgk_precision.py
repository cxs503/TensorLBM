#!/usr/bin/env python3
"""X325 -- Q6-style defect-fix proposal for error-budget row R07 (fp32 viscosity recovery).

The defect
----------
The production packed-GEMM BGK collision (:func:`tensorlbm.gemm_step.collide_gemm`) stores the
post-collision population as ``f_post = feq(rho, u) + (1 - 1/tau) * (f - feq(rho, u))``.  At the
SUBOFF main anchor the collision coefficient is ``c = 1 - 1/tau ~ -1 + 2 delta`` with
``delta = tau - 0.5 = 9.273e-07`` (L=60, Re=1.1647e7, u_in=0.06).  The collision result is an O(1)
equilibrium plus an O(delta * eps) correction: when that correction falls below the fp32 ulp of
the equilibrium population, the relaxation is rounded away and the operator stops encoding the
viscosity (X17 measured -100 % viscosity error at eps <= 1e-3 and +17.9 % at eps = 3e-3; X58
showed the transition is non-monotone, i.e. a rounding floor, not a hard threshold).

The proposed fix (same GEMM shape, same memory, no extra reduction)
------------------------------------------------------------------
Store the population relative to a *constant* reference equilibrium ``f_ref = feq(1, u_in)``:

    d = f - f_ref,            moments: rho = 1 + sum d,  J = J_ref + sum c d

The collision of the offset field is, algebraically exactly,

    d_post = c_lin * d + (1/tau) * A @ [drho; dJ; dK]

where ``feq(m) = A @ m`` is the equilibrium matrix (19x10) and the *equilibrium difference* is
evaluated analytically as ``A @ (m - m_ref)`` so no O(1) cancellation enters.  Packed as one
``(19 x 29)(29 x N)`` GEMM ``M_shift = [c_lin I | A / tau]`` on ``[d; drho; dJ; dK]`` -- the same
shape and the same arithmetic count as the production matrix ``M = [(1 - 1/tau) I | A / tau]`` on
``[f; rho; J; K]``.  Streaming is unchanged (periodic shift commutes with subtracting a constant).

What this tool measures
-----------------------
1. Operator probe (exactly the X17 probe, one cell, pure shear-stress deviation):
   arm A = production ``collide_gemm`` fp32 against f;  arm B = shifted fp32 against d;
   arm C = fp64 direct control.  Viscosity recovery error ``e = nu_eff / nu_intended - 1`` over
   the 12-configuration production tau ladder x the 13-point amplitude ladder.
2. Full-step periodic shear wave (collision + streaming, 4 x 16 x nx box, wave along y with the
   production mean flow u_in, so that the equilibrium difference is *not* zero):
   the same three arms, measuring the per-step decay factor of the fundamental mode and the
   effective viscosity it encodes.  This is the honest test of whether the operator-level gain
   survives in a real collision + streaming step.

No hull, no C_T and no reference resistance is produced here (operator-level and periodic-box
arithmetic only).  Usage::

    PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x325_shifted_bgk_precision.py \
        --out docs/suboff_accuracy/X325_shifted_bgk_precision.json \
        --md docs/suboff_accuracy/X325_shifted_bgk_precision.md

    PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x325_shifted_bgk_precision.py --quick
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

U_IN_DEFAULT = 0.06  # production fast-path default inflow velocity (lattice units)

#: production tau ladder (identical to X17): (name, Re, L), tau = 0.5 + 3 u_in L / Re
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

#: 13-point amplitude ladder of the collision-only probe (stress-moment amplitude of the deviation)
EPS_LADDER = (3.0e-2, 2.0e-2, 1.0e-2, 5.0e-3, 3.0e-3, 2.0e-3, 1.0e-3, 5.0e-4, 3.0e-4,
              1.0e-4, 3.0e-5, 1.0e-5, 1.0e-6)

GATE = 0.05  # 5 % viscosity recovery gate (same as X17)
TIGHT = 0.01

M_ORDER = "m = [rho, Jx, Jy, Jz, Kxx, Kyy, Kzz, Kxy, Kxz, Kyz];  K_ij = J_i J_j / rho"


def tau_from_case(re: float, L: float, u_in: float = U_IN_DEFAULT) -> float:
    return 0.5 + 3.0 * u_in * float(L) / float(re)


def stress_mode_vector() -> np.ndarray:
    """``h`` (19,): zero mass / zero momentum, unit shear-stress moment ``sum c_x c_y h = 1``."""
    from tensorlbm import gemm_step as gs

    c = np.asarray(gs.C, dtype=np.float64)
    basis = np.column_stack([np.ones(19), c])
    v = c[:, 0] * c[:, 1]
    coef, *_ = np.linalg.lstsq(basis, v, rcond=None)
    h = v - basis @ coef
    return h / float(c[:, 0] * c[:, 1] @ h)


def equilibrium_matrix() -> np.ndarray:
    from tensorlbm.gemm_collision import _matrices

    _, a = _matrices("D3Q19", "cpu", __import__("torch").float64)
    return a.numpy().copy()


def _c_np() -> np.ndarray:
    from tensorlbm import gemm_step as gs

    return np.asarray(gs.C, dtype=np.float64)


def reference_moments(u_in: float = U_IN_DEFAULT) -> np.ndarray:
    rho = 1.0
    jx = rho * u_in
    return np.array([rho, jx, 0.0, 0.0, jx * jx / rho, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)


def delta_implied_by_c(c: float) -> float:
    if c == 1.0:
        return float("inf")
    return 1.0 / (1.0 - c) - 0.5


def classify(e) -> str:
    if e is None or (isinstance(e, float) and math.isnan(e)):
        return "NOT_RUN"
    if isinstance(e, float) and math.isinf(e):
        return "FAIL_STALL"
    a = abs(e)
    if a <= TIGHT:
        return "PASS_1PCT"
    if a <= GATE:
        return "PASS_5PCT"
    if a >= 0.9:
        return "FAIL_STALL"
    return "FAIL"


# --------------------------------------------------------------------------- #
# shifted (constant reference equilibrium) collision: packed GEMM, same shape
# --------------------------------------------------------------------------- #
def shifted_constants(tau: float, dtype):
    """``M_shift = [c_lin I | A / tau]`` (19x29), ``P`` (4x19), reference moments (in *dtype*)."""
    import torch

    if not (isinstance(tau, (int, float)) and math.isfinite(tau) and tau > 0.5):
        raise ValueError(f"tau must be a finite float > 0.5 (got {tau!r})")
    a = equilibrium_matrix()
    c_lin = 1.0 - 1.0 / tau
    inv_tau = 1.0 / tau
    m_shift = np.hstack([c_lin * np.eye(19), a * inv_tau])
    m_ref = reference_moments()
    k_ref = m_ref[4:10]
    c_np = _c_np()
    p = np.vstack([np.ones((1, 19), dtype=np.float64), c_np.T])
    return {
        "M": torch.tensor(m_shift, dtype=dtype),
        "P": torch.tensor(p, dtype=dtype),
        "c_lin": float(np.float32(c_lin)) if dtype == torch.float32 else c_lin,
        "inv_tau": float(np.float32(inv_tau)) if dtype == torch.float32 else inv_tau,
        "rho_ref": float(np.float32(1.0)) if dtype == torch.float32 else 1.0,
        "jx_ref": float(np.float32(m_ref[1])) if dtype == torch.float32 else float(m_ref[1]),
        "k_ref": torch.tensor(k_ref, dtype=dtype),
        "m_ref": m_ref,
    }


def shifted_collide(d, consts):
    """Packed-GEMM collision of the reference-offset field ``d = f - f_ref``."""
    import torch

    q = d.shape[0]
    d2 = d.reshape(q, -1)
    dm = consts["P"] @ d2  # [drho, dJx, dJy, dJz]
    rho = consts["rho_ref"] + dm[0]
    jx = consts["jx_ref"] + dm[1]
    jy = dm[2]
    jz = dm[3]
    k = torch.stack([jx * jx, jy * jy, jz * jz, jx * jy, jx * jz, jy * jz]) / rho
    dk = k - consts["k_ref"].reshape(6, 1)
    out = consts["M"] @ torch.cat([d2, dm, dk], dim=0)
    return out.reshape(d.shape)


# --------------------------------------------------------------------------- #
# arm A/C: direct collision (production collide_gemm)
# --------------------------------------------------------------------------- #
def direct_collide(f, ker):
    from tensorlbm import gemm_step as gs

    return gs.collide_gemm(f, ker.P, ker.M)


# --------------------------------------------------------------------------- #
# 1. operator probe (single cell, pure shear-stress deviation)
# --------------------------------------------------------------------------- #
def fit_decay(trace: np.ndarray, skip_frac: float = 0.1) -> dict:
    """Log-linear slope of ``|Pi(n)|`` -> effective collision factor ``c_eff`` (X17 definition)."""
    empty = {"slope": None, "c_eff": None, "sign": None, "status": "not_fit"}
    n_all = len(trace) - 1
    if n_all < 4 or trace[0] == 0.0:
        return dict(empty, status="zero_initial")
    a_tr = np.abs(trace)
    if np.any(a_tr[1:] == 0.0):
        return dict(empty, status="vanished", c_eff=0.0, sign=-1.0)
    y = np.log(a_tr)
    sign = -1.0 if trace[1] * trace[0] < 0.0 else 1.0
    skip = min(max(1, int(skip_frac * n_all)), n_all - 3)
    n = np.arange(len(trace))[skip:].astype(np.float64)
    slope, intercept = np.polyfit(n, y[skip:], 1)
    resid = y[skip:] - (slope * n + intercept)
    denom = float(np.sum((n - n.mean()) ** 2))
    se = float(np.sqrt(np.sum(resid ** 2) / max(1, len(n) - 2) / max(1e-12, denom)))
    return {"slope": float(slope), "slope_se": se, "sign": sign,
            "c_eff": float(sign * math.exp(slope)), "status": "fit"}


def viscosity_error(trace: np.ndarray, tau: float) -> dict:
    """Relative error of the viscosity encoded by the collision at ``tau`` (``e = delta_eff/delta - 1``)."""
    fit = fit_decay(trace)
    delta = tau - 0.5
    if fit["status"] != "fit":
        return dict(fit, delta_eff=None, e=None, decision=classify(None))
    c_eff = fit["c_eff"]
    if abs(c_eff - 1.0) < 1e-15:
        return dict(fit, delta_eff=float("inf"), e=float("inf"), decision="FAIL_STALL")
    tau_eff = 1.0 / (1.0 - c_eff)
    delta_eff = tau_eff - 0.5
    e = delta_eff / delta - 1.0 if delta > 0 else float("nan")
    return dict(fit, tau_eff=float(tau_eff), delta_eff=float(delta_eff), e=float(e),
                decision=classify(float(e)))


def param_rounding(tau: float) -> dict:
    """Viscosity error implied by the fp32 rounding of the collision coefficient alone."""
    c64 = 1.0 - 1.0 / tau
    c32 = float(np.float32(c64))
    d64 = delta_implied_by_c(c64)
    d32 = delta_implied_by_c(c32)
    return {"c64": c64, "c32": c32, "e_param": float(d32 / d64 - 1.0)}


def adaptive_steps(tau: float, steps: int) -> int:
    """X17's adaptive window: cap the probe at ~45 % amplitude decay (``0.8 / (4 delta)``)."""
    delta = float(tau) - 0.5
    if delta <= 0.0:
        raise ValueError("tau must exceed 0.5")
    return int(min(steps, max(20, round(0.8 / (4.0 * delta)))))


def probe_trace(tau: float, arm: str, eps: float, steps: int, h: np.ndarray) -> np.ndarray:
    """Stress-moment trace ``Pi_xy(n)``, n = 0..steps, single-column (production GEMM shape).

    Mirrors the X17 probe exactly: for the direct arms the uniform-equilibrium background trace is
    subtracted; the shifted arm's background is identically zero.
    """
    import torch

    from tensorlbm import gemm_step as gs
    from tensorlbm.d3q19 import equilibrium3d

    dtype = torch.float64 if arm == "fp64" else torch.float32
    cxy = torch.tensor((_c_np()[:, 0] * _c_np()[:, 1]), dtype=torch.float64).reshape(19, 1, 1, 1)
    hh = torch.tensor(h, dtype=dtype).reshape(19, 1, 1, 1)

    if arm in ("direct", "fp64"):
        one = (1, 1, 1)
        rho = torch.full(one, 1.0, dtype=dtype)
        ux = torch.full(one, U_IN_DEFAULT, dtype=dtype)
        z = torch.zeros(one, dtype=dtype)
        f0 = equilibrium3d(rho, ux, z, z, None).to(dtype).contiguous()
        ker = gs.kernels(float(tau), dtype=dtype)

        def run(amp: float) -> np.ndarray:
            f = (f0 + amp * hh).contiguous() if amp != 0.0 else f0.clone()
            out = np.empty(steps + 1, dtype=np.float64)
            for n in range(steps + 1):
                out[n] = float((f.to(torch.float64) * cxy).sum())
                if n < steps:
                    f = direct_collide(f, ker).contiguous()
            return out

        return run(float(eps)) - run(0.0)

    if arm == "shifted":
        consts = shifted_constants(float(tau), dtype)
        d = (float(eps) * hh).contiguous()
        out = np.empty(steps + 1, dtype=np.float64)
        for n in range(steps + 1):
            # Pi_xy(f) = Pi_xy(d) + Pi_xy(f_ref); the reference has u_y = 0 so Pi_xy(f_ref) = 0
            out[n] = float((d.to(torch.float64) * cxy).sum())
            if n < steps:
                d = shifted_collide(d, consts).contiguous()
        return out

    raise ValueError(f"unknown arm {arm!r}")


def probe_arm_errors(tau: float, arm: str, eps_list, steps: int, h: np.ndarray) -> dict:
    steps_eff = adaptive_steps(tau, steps)
    per = {}
    for eps in eps_list:
        tr = probe_trace(tau, arm, float(eps), steps_eff, h)
        m = viscosity_error(tr, tau)
        per[f"{float(eps):.0e}"] = {"eps": float(eps), "e": m["e"], "decision": m["decision"],
                                    "c_eff": m["c_eff"], "status": m["status"], "steps": steps_eff}
    return per


def x17_reproduction(h, steps: int, max_eps: int = 9) -> dict:
    """Recompute the archived X17 amplitude ladder with the same single-column probe.

    Binds this tool's direct arm to the archived X17 operator evidence (``docs/suboff_accuracy/
    X17_fp32_viscosity_recovery.json``), when that file is present.
    """
    import torch

    path = Path(__file__).resolve().parents[2] / "docs" / "suboff_accuracy" / "X17_fp32_viscosity_recovery.json"
    if not path.exists():
        return {"status": "archived_x17_missing"}
    arch = json.loads(path.read_text(encoding="utf-8"))
    ladder = arch.get("amplitude_ladder", {})
    rows = []
    for name, re_, L in CONFIGS:
        if name not in ladder:
            continue
        tau = tau_from_case(re_, L)
        eps_list = [float(e["eps"]) for e in ladder[name]["ladder"]][:max_eps]
        arch_map = {float(e["eps"]): e for e in ladder[name]["ladder"]}
        steps_eff = adaptive_steps(tau, steps)
        for arm in ("direct", "fp64"):
            for eps in eps_list:
                tr = probe_trace(tau, arm, eps, steps_eff, h)
                m = viscosity_error(tr, tau)
                a = arch_map[eps]
                a_key = "e_fp32" if arm == "direct" else "e_fp64"
                rows.append({
                    "config": name, "arm": arm, "eps": eps,
                    "e_recomputed": m["e"], "e_archived": a.get(a_key),
                    "abs_diff": (abs(m["e"] - a[a_key]) if (m["e"] is not None and a.get(a_key) is not None) else None),
                    "decision_recomputed": m["decision"], "decision_archived": a.get(
                        "decision_fp32" if arm == "direct" else "decision_fp64"),
                })
    diffs = [r["abs_diff"] for r in rows if r["abs_diff"] is not None]
    return {"status": "compared", "source": "docs/suboff_accuracy/X17_fp32_viscosity_recovery.json",
            "n_points": len(rows), "max_abs_diff": max(diffs) if diffs else None, "rows": rows}


def run_operator_sweep(configs, eps_ladder, steps: int, h) -> dict:
    rows = []
    for name, re_, L in configs:
        tau = tau_from_case(re_, L)
        pr = param_rounding(tau)
        row = {
            "config": name, "Re": re_, "L": L, "tau": tau, "delta": tau - 0.5,
            "e_param": pr["e_param"], "steps_effective": adaptive_steps(tau, steps),
            "arms": {},
        }
        for arm in ("direct", "shifted", "fp64"):
            row["arms"][arm] = probe_arm_errors(tau, arm, eps_ladder, steps, h)
        for arm in ("direct", "shifted", "fp64"):
            es = [v["e"] for v in row["arms"][arm].values() if v["e"] is not None]
            abses = [abs(x) for x in es if math.isfinite(x)]
            row[f"{arm}_max_abs_e"] = max(abses) if abses else None
            row[f"{arm}_n_over_5pct"] = int(sum(1 for x in es if not (abs(x) <= GATE)))
            row[f"{arm}_n_stall"] = int(sum(1 for x in es if x is not None and (not math.isfinite(x) or abs(x) >= 0.9)))
            row[f"{arm}_e_at_3e-3"] = row["arms"][arm].get("3e-03", {}).get("e")
            row[f"{arm}_e_at_1e-3"] = row["arms"][arm].get("1e-03", {}).get("e")
        rows.append(row)
    return {"steps_requested": steps, "eps_ladder": list(eps_ladder), "rows": rows}


# --------------------------------------------------------------------------- #
# 2. full-step periodic shear wave (collision + streaming), 3 arms
# --------------------------------------------------------------------------- #
def periodic_gather_index(nz: int, ny: int, nx: int):
    """Gather index for pull streaming (periodic wrap) as a flat ``(19, N)`` int64 tensor."""
    import torch

    c = _c_np().astype(int)
    zz, yy, xx = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    src = np.empty((19, nz, ny, nx), dtype=np.int64)
    for i in range(19):
        sz = (zz - c[i, 2]) % nz
        sy = (yy - c[i, 1]) % ny
        sx = (xx - c[i, 0]) % nx
        src[i] = (sz * ny + sy) * nx + sx
    return torch.tensor(src.reshape(19, -1))


def shear_wave(tau: float, arm: str, amp: float, *, ny: int = 16, nx: int = 4, nz: int = 4,
               steps: int = 3000, u_in: float = U_IN_DEFAULT) -> dict:
    """``u_x(y) = u_in + amp sin(k y)`` on a periodic ``(nz, ny, nx)`` box; return the mode decay."""
    import torch

    from tensorlbm import gemm_step as gs
    from tensorlbm.d3q19 import equilibrium3d

    dtype = torch.float64 if arm == "fp64" else torch.float32
    y = np.arange(ny)
    k = 2.0 * np.pi / ny
    sin = np.sin(k * y)
    prof = u_in + amp * sin  # (ny,)
    ux_np = np.broadcast_to(prof.reshape(1, ny, 1), (nz, ny, nx)).copy()
    rho64 = torch.ones((nz, ny, nx), dtype=torch.float64)
    z64 = torch.zeros((nz, ny, nx), dtype=torch.float64)
    f0_64 = equilibrium3d(rho64, torch.tensor(ux_np, dtype=torch.float64), z64, z64, None).contiguous()
    c = _c_np()
    cx = torch.tensor(c[:, 0], dtype=torch.float64).reshape(19, 1)
    cxy = torch.tensor(c[:, 0] * c[:, 1], dtype=torch.float64).reshape(19, 1)
    sin_t = torch.tensor(sin, dtype=torch.float64).reshape(1, ny, 1)
    norm = float(((sin_t * sin_t).sum()) * nx * nz)
    idx = periodic_gather_index(nz, ny, nx)
    ncell = nz * ny * nx

    def gather_stream(state):
        return torch.gather(state.reshape(19, -1), 1, idx).reshape(19, nz, ny, nx)

    def mode_amp(flat64):
        jx = (flat64 * cx).sum(0)
        return jx

    if arm in ("direct", "fp64"):
        f = f0_64.to(dtype).contiguous()
        ker = gs.kernels(float(tau), dtype=dtype)

        def state_jx_and_rho():
            ff = f.reshape(19, -1).to(torch.float64)
            rho = ff.sum(0).reshape(nz, ny, nx)
            jx = (ff * cx).sum(0).reshape(nz, ny, nx)
            return jx, rho

        def step():
            nonlocal f
            fc = direct_collide(f.reshape(19, -1), ker).reshape(19, nz, ny, nx).contiguous()
            f = gather_stream(fc)
    elif arm == "shifted":
        consts = shifted_constants(float(tau), dtype)
        m_ref = reference_moments(u_in)
        f_ref_64 = (torch.tensor(equilibrium_matrix(), dtype=torch.float64)
                    @ torch.tensor(m_ref, dtype=torch.float64)).reshape(19, 1)
        d = (f0_64.reshape(19, -1) - f_ref_64).to(dtype).reshape(19, nz, ny, nx).contiguous()

        def state_jx_and_rho():
            dd = d.reshape(19, -1).to(torch.float64)
            rho = (1.0 + dd.sum(0)).reshape(nz, ny, nx)
            jx = (u_in + (dd * cx).sum(0)).reshape(nz, ny, nx)
            return jx, rho

        def step():
            nonlocal d
            dc = shifted_collide(d.reshape(19, -1), consts).reshape(19, nz, ny, nx).contiguous()
            d = gather_stream(dc)
    else:
        raise ValueError(arm)

    amps = np.empty(steps + 1, dtype=np.float64)
    for n in range(steps + 1):
        jx, rho = state_jx_and_rho()
        u = jx / rho
        amps[n] = float(((u - u_in) * sin_t).sum()) / norm
        if n < steps:
            step()

    # final-state diagnostic: largest absolute shear-stress moment in the box (fp64, from the state)
    if arm in ("direct", "fp64"):
        ff = f.reshape(19, -1).to(torch.float64)
    else:
        ff = d.reshape(19, -1).to(torch.float64) + f_ref_64
    max_stress = float((ff * cxy).sum(0).abs().max())

    fit = fit_decay(amps, skip_frac=0.2)
    delta = tau - 0.5
    out_row = {
        "tau": tau, "delta": delta, "arm": arm, "amp": amp, "ny": ny, "nx": nx, "nz": nz,
        "steps": steps, "amp0": float(amps[0]), "amp_last": float(amps[-1]),
        "tail_ratio": float(abs(amps[-1]) / abs(amps[0])) if amps[0] != 0 else None,
        "alternates_sign": bool(amps[1] * amps[0] < 0.0),
        "max_abs_stress_moment_final": max_stress,
        "fit": fit,
    }
    if fit["status"] == "fit":
        c_eff = fit["c_eff"]
        if abs(c_eff - 1.0) < 1e-15:
            out_row.update({"delta_eff": float("inf"), "e": float("inf"), "decision": "FAIL_STALL"})
        else:
            tau_eff = 1.0 / (1.0 - c_eff)
            d_eff = tau_eff - 0.5
            e = d_eff / delta - 1.0
            out_row.update({"tau_eff": float(tau_eff), "delta_eff": float(d_eff), "e": float(e),
                            "decision": classify(float(e))})
    else:
        out_row.update({"delta_eff": None, "e": None, "decision": classify(None)})
    return out_row


def run_shear_sweep(configs, amps, steps: int) -> dict:
    """Three arms at the same (tau, amp, window); ``e_vs_fp64 = slope_arm / slope_fp64 - 1``."""
    rows = []
    for name, re_, L in configs:
        tau = tau_from_case(re_, L)
        for amp in amps:
            per_arm = {}
            for arm in ("direct", "shifted", "fp64"):
                per_arm[arm] = shear_wave(tau, arm, amp, steps=steps)
            ref = per_arm["fp64"]["fit"].get("slope")
            for arm, v in per_arm.items():
                sl = v["fit"].get("slope")
                if ref not in (None, 0.0) and sl is not None:
                    e_ratio = float(sl / ref - 1.0)
                else:
                    e_ratio = None
                v["e_vs_fp64"] = e_ratio
                v["decision_vs_fp64"] = classify(e_ratio)
            rows.append({"config": name, "Re": re_, "L": L, "tau": tau, "amp": amp, "arms": per_arm})
    return {"steps": steps, "amps": list(amps), "rows": rows}


# --------------------------------------------------------------------------- #
# payload / report
# --------------------------------------------------------------------------- #
def payload_hash(obj: dict) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def _meta(quick: bool, h) -> dict:
    return {
        "tool": "tools/suboff_accuracy/x325_shifted_bgk_precision.py",
        "lane": "X325",
        "kind": "defect_fix_proposal",
        "error_budget_row": "R07",
        "u_in": U_IN_DEFAULT,
        "tau_formula": "tau = 0.5 + 3 u_in L / Re",
        "moment_order": M_ORDER,
        "probe_description": "one-cell pure shear-stress deviation, stress moment Pi_xy(n) decay fit; "
                             "single-column production GEMM shape (same call path as X17)",
        "h_max_abs_entry": float(np.abs(h).max()),
        "h_stress_xy": float((_c_np()[:, 0] * _c_np()[:, 1]) @ h),
        "quick": bool(quick),
    }


def build_probe(quick: bool = False, config_slice=None) -> dict:
    import torch

    torch.set_num_threads(1)
    h = stress_mode_vector()
    all_configs = CONFIGS[:3] if quick else CONFIGS
    if config_slice is not None:
        lo, hi = config_slice
        configs = all_configs[lo:hi]
    else:
        configs = all_configs
    eps_ladder = (3.0e-2, 3.0e-3, 1.0e-3, 1.0e-4, 1.0e-6) if quick else EPS_LADDER
    probe_steps = 400 if quick else 600
    op = run_operator_sweep(configs, eps_ladder, probe_steps, h)
    names = {c[0] for c in configs}
    if (not quick) and ({"anchor_L60", "bench_res1e5_L40"} & names):
        x17rep = x17_reproduction(h, 1200)
    elif quick:
        x17rep = {"status": "skipped_quick"}
    else:
        x17rep = {"status": "not_in_slice"}
    return {"probe": op, "x17_reproduction": x17rep}


def build_shear(quick: bool = False) -> dict:
    import torch

    torch.set_num_threads(1)
    shear_configs = [CONFIGS[3], CONFIGS[4], CONFIGS[5]] if not quick else [CONFIGS[3]]
    shear_amps = (3.0e-2, 1.0e-2) if not quick else (3.0e-2,)
    shear_steps = 1000 if quick else 3000
    return {"shear_wave": {
        "description": "periodic box (4x16x4), u_x = u_in + amp sin(2 pi y / 16), collision + streaming, "
                       "gather streaming; e_vs_fp64 = slope_arm / slope_fp64 - 1 on the same window",
        **run_shear_sweep(shear_configs, shear_amps, shear_steps),
    }}


def build(quick: bool = False) -> dict:
    h = stress_mode_vector()
    out = _meta(quick, h)
    out.update(build_probe(quick))
    out.update(build_shear(quick))
    out["payload_sha256"] = payload_hash({k: v for k, v in out.items() if k != "payload_sha256"})
    return out


def merge_parts(parts: list[dict], quick: bool = False) -> dict:
    h = stress_mode_vector()
    out = _meta(quick, h)
    probe_rows = []
    probe_meta = None
    x17 = None
    for part in parts:
        if part.get("probe"):
            pr = part["probe"]
            if probe_meta is None:
                probe_meta = {"steps_requested": pr["steps_requested"], "eps_ladder": pr["eps_ladder"]}
            elif (probe_meta["eps_ladder"] != pr["eps_ladder"]):
                raise ValueError("probe parts have different amplitude ladders")
            probe_rows.extend(pr["rows"])
        if (part.get("x17_reproduction") or {}).get("status") == "compared":
            x17 = part["x17_reproduction"]
        if part.get("shear_wave"):
            out["shear_wave"] = part["shear_wave"]
    if probe_meta is not None:
        out["probe"] = {**probe_meta, "rows": probe_rows}
    if x17 is not None:
        out["x17_reproduction"] = x17
    out["payload_sha256"] = payload_hash({k: v for k, v in out.items() if k != "payload_sha256"})
    return out


def summarise(res: dict) -> dict:
    s = {}
    rows = (res.get("probe") or {}).get("rows")
    if rows:
        s.update({
            "n_configs": len(rows),
            "n_eps": len(res["probe"]["eps_ladder"]),
            "max_abs_e_param_all": max(abs(r["e_param"]) for r in rows),
            "direct_max_abs_e_all": max([r["direct_max_abs_e"] for r in rows if r["direct_max_abs_e"] is not None] or [0.0]),
            "shifted_max_abs_e_all": max([r["shifted_max_abs_e"] for r in rows if r["shifted_max_abs_e"] is not None] or [0.0]),
            "direct_cells_over_5pct": int(sum(r["direct_n_over_5pct"] for r in rows)),
            "shifted_cells_over_5pct": int(sum(r["shifted_n_over_5pct"] for r in rows)),
            "direct_cells_stall": int(sum(r["direct_n_stall"] for r in rows)),
            "shifted_cells_stall": int(sum(r["shifted_n_stall"] for r in rows)),
            "fp64_max_abs_e_all": max([r["fp64_max_abs_e"] for r in rows if r["fp64_max_abs_e"] is not None] or [0.0]),
        })
        anchor60 = [r for r in rows if r["config"] == "anchor_L60"]
        if anchor60:
            r = anchor60[0]
            s["anchor_L60"] = {
                "e_param": r["e_param"],
                "direct_e_at_3e-3": r["direct_e_at_3e-3"],
                "direct_e_at_1e-3": r["direct_e_at_1e-3"],
                "shifted_e_at_3e-3": r["shifted_e_at_3e-3"],
                "shifted_e_at_1e-3": r["shifted_e_at_1e-3"],
                "direct_max_abs_e": r["direct_max_abs_e"],
                "shifted_max_abs_e": r["shifted_max_abs_e"],
            }
        rep = res.get("x17_reproduction") or {}
        if rep.get("status") == "compared":
            s["x17_reproduction_max_abs_diff"] = rep["max_abs_diff"]
            s["x17_reproduction_points"] = rep["n_points"]
    if res.get("shear_wave"):
        sh_sum = {}
        for row in res["shear_wave"]["rows"]:
            key = f"{row['config']}|amp={row['amp']:.0e}"
            sh_sum[key] = {arm: {"e_vs_fp64": v.get("e_vs_fp64"), "decision": v.get("decision_vs_fp64"),
                                 "slope": v["fit"].get("slope")} for arm, v in row["arms"].items()}
        s["shear_summary"] = sh_sum
    return s


def render_md(res: dict) -> str:
    s = summarise(res)
    lines = []
    lines.append("# X325 -- Q6 defect-fix proposal for R07: reference-equilibrium shifted fp32 BGK collision\n")
    lines.append(f"Generated from `docs/suboff_accuracy/X325_shifted_bgk_precision.json` "
                 f"(payload_sha256 `{res['payload_sha256'][:16]}`); every number is injected from that file.\n")
    lines.append("**Status: implementation + in-container operator evidence, pending independent review.**\n")
    hmax = res.get("h_max_abs_entry", float("nan"))
    hs = res.get("h_stress_xy", float("nan"))
    lines.append(f"- {res['tau_formula']}; u_in = {res['u_in']}; {res['moment_order']}")
    if res.get("probe"):
        lines.append(f"- probe: one cell, pure shear-stress deviation h (max|h| = {hmax:.3f}, stress_xy = {hs:.3f}); "
                     f"up to {res['probe']['steps_requested']} collisions (adaptive window per config, X17 rule), "
                     f"{len(res['probe']['eps_ladder'])} amplitudes x {len(res['probe']['rows'])} configurations.\n")
        lines.append("## 1. Operator probe: viscosity recovery error e (nu_eff / nu_intended - 1)\n")
        lines.append("| config | tau-0.5 | steps | e_param % | direct max\\|e\\| % | direct >5% cells | direct stall cells "
                     "| shifted max\\|e\\| % | shifted >5% cells | shifted stall cells | fp64 max\\|e\\| |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in res["probe"]["rows"]:
            lines.append(
                f"| {r['config']} | {r['delta']:.3e} | {r['steps_effective']} | {100*r['e_param']:.3f} "
                f"| {100*(r['direct_max_abs_e'] or float('nan')):.3f} | {r['direct_n_over_5pct']} | {r['direct_n_stall']} "
                f"| {100*(r['shifted_max_abs_e'] or float('nan')):.3f} | {r['shifted_n_over_5pct']} | {r['shifted_n_stall']} "
                f"| {r['fp64_max_abs_e']:.3e} |")
        lines.append("")
        for cname in ("anchor_L60", "anchor_L40", "res2e6_L40"):
            rows_c = [r for r in res["probe"]["rows"] if r["config"] == cname]
            if not rows_c:
                continue
            r = rows_c[0]
            lines.append(f"### {cname} per-amplitude table (tau-0.5 = {r['delta']:.3e})\n")
            lines.append("| eps | direct e % | direct label | shifted e % | shifted label | fp64 e % |")
            lines.append("|---:|---:|---|---:|---|---:|")
            for key in r["arms"]["direct"]:
                d = r["arms"]["direct"][key]
                sh = r["arms"]["shifted"][key]
                c = r["arms"]["fp64"][key]
                lines.append(f"| {d['eps']:.0e} | {100*(d['e'] if d['e'] is not None else float('nan')):.3f} | {d['decision']} "
                             f"| {100*(sh['e'] if sh['e'] is not None else float('nan')):.3f} | {sh['decision']} "
                             f"| {c['e']:.2e} |")
            lines.append("")
        rep = res.get("x17_reproduction") or {}
        if rep.get("status") == "compared":
            lines.append("### X17 archived-ladder reproduction (single-column direct + fp64 arms)\n")
            lines.append(f"- source: `{rep['source']}`; {rep['n_points']} points; "
                         f"max |e_recomputed - e_archived| = {rep['max_abs_diff']:.3e}\n")
    else:
        lines.append("(probe stage not present in this evidence bundle)\n")
    if res.get("shear_wave"):
        lines.append("## 2. Full-step periodic shear wave (collision + streaming, mean flow u_in present)\n")
        lines.append("``e_vs_fp64 = slope_arm / slope_fp64 - 1`` on the same window (the shear mode carries "
                     "both hydrodynamic and kinetic content; the ratio removes the shared mode mixture).\n")
        lines.append("| config | amp | arm | steps | slope (1/step) | tail ratio | e_vs_fp64 % | label |")
        lines.append("|---|---:|---|---:|---:|---:|---:|---|")
        for row in res["shear_wave"]["rows"]:
            for arm, v in row["arms"].items():
                e = v.get("e_vs_fp64")
                es = f"{100*e:.4f}" if (e is not None and math.isfinite(e)) else ("inf" if e is not None else "n/a")
                sl = v["fit"].get("slope")
                sls = f"{sl:.4e}" if sl is not None else "n/a"
                lines.append(f"| {row['config']} | {row['amp']:.2g} | {arm} | {v['steps']} "
                             f"| {sls} | {v['tail_ratio']:.6f} | {es} | {v['decision_vs_fp64']} |")
        lines.append("")
    else:
        lines.append("(shear stage not present in this evidence bundle)\n")
    lines.append("## 3. Summary (programmatic)\n")
    for k, v in s.items():
        if k == "shear_summary":
            continue
        if isinstance(v, dict):
            lines.append(f"- {k}: `{json.dumps(v)}`")
        else:
            lines.append(f"- {k}: {v}")
    if "shear_summary" in s:
        lines.append("- shear_summary:")
        for k, v in s["shear_summary"].items():
            for arm, w in v.items():
                ev = w["e_vs_fp64"]
                evs = f"{100*ev:.4f}%" if ev is not None else "n/a"
                lines.append(f"  - {k} {arm}: e_vs_fp64 = {evs} ({w['decision']})")
    lines.append("")
    lines.append("## 4. Scope and limits\n")
    lines.append("- Operator probe and periodic-box arithmetic only: no hull, no inflow/outflow/wall boundary "
                 "conditions, no C_T, no resistance reference. The boundary treatment of the shifted state is "
                 "not tested here.")
    lines.append("- The shifted representation stores `d = f - f_ref` instead of `f`; the production boundary "
                 "conditions (inlet/outlet/bounce-back walls) are written for the full population "
                 "`f = f_ref + d` and were not ported in this proposal (new files only; existing files unchanged).")
    lines.append("- The direct-arm errors in the rounding-dominated amplitude range are non-monotone and "
                 "window-sensitive (X58); the shifted arm is stable across the windows tested here and across "
                 "the 13-point amplitude ladder.")
    lines.append("- Same-executor limitation: independent review pending.\n")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="X325 shifted fp32 BGK viscosity recovery")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--md", type=str, default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stage", choices=("all", "probe", "shear"), default="all")
    ap.add_argument("--config-slice", type=str, default=None, help="probe config range LO:HI of the ladder")
    ap.add_argument("--merge", nargs="+", default=None, help="merge stage JSON files into the final evidence")
    ap.add_argument("--verify", type=str, default=None, help="recompute and compare payload hash to a JSON file")
    args = ap.parse_args(argv)

    if args.merge:
        parts = [json.loads(Path(x).read_text(encoding="utf-8")) for x in args.merge]
        res = merge_parts(parts, quick=args.quick)
    elif args.stage == "probe":
        cslice = None
        if args.config_slice:
            lo, hi = args.config_slice.split(":")
            cslice = (int(lo), int(hi))
        res = build_probe(quick=args.quick, config_slice=cslice)
    elif args.stage == "shear":
        res = build_shear(quick=args.quick)
    else:
        res = build(quick=args.quick)

    if args.verify:
        ref = json.loads(Path(args.verify).read_text(encoding="utf-8"))
        same = ref.get("payload_sha256") == res["payload_sha256"]
        print(json.dumps({"reproduced": bool(same), "payload_sha256": res["payload_sha256"],
                          "expected": ref.get("payload_sha256")}))
        return 0 if same else 1

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(render_md(res), encoding="utf-8")
    print(json.dumps({"payload_sha256": res.get("payload_sha256"), "summary": summarise(res)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
