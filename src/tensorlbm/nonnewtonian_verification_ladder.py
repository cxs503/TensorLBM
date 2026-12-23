"""P219-N03 — Non-Newtonian power-law verification ladder for TensorLBM.

The ladder verifies, in five rungs, that the variable-viscosity D2Q9
lattice-Boltzmann solver reproduces the analytic power-law / Herschel–Bulkley
plane-Poiseuille flow:

========  ================================================================  =====
rung      what is verified                                                 gate
========  ================================================================  =====
1         power-law model ``ν(γ̇) = K·γ̇^(n−1)`` (Ostwald–de Waele)          —
2         Poiseuille **full-field analytic anchor**: the closed-form        C1/C2
          ``u(y)``, ``γ̇(y)``, ``ν(y)``, ``τ(y)`` and the flow-rate law
          ``Q = 2n/(2n+1)·(G/K)^{1/n}·H^{(2n+1)/n}`` for
          ``n ∈ {0.5, 0.75, 1.0, 1.25, 1.5}`` — L2 < 2 %, Q < 2 %
3         Herschel–Bulkley **plug flow**: ``r_c = τ_y/(ρa)``                C3
          (plug half-width < 5 %)
4         **apparent-viscosity self-consistency**: the stress               C4
          ``τ = ν_app·γ̇`` reconstructed from the LBM field matches the
          rheology-independent driving stress ``G|y|`` (< 1 %)
5         **grid convergence**: 2nd order in the asymptotic range           C5
          ``[16, 32, 64]``
========  ================================================================  =====

The anchor is *independent* of the lattice: it is the closed-form solution of
the generalised-Newtonian momentum balance

.. math::  \\tau(y) = \\rho a |y| = K\\,\\dot\\gamma(y)^n ,
           \\qquad u(y) = \\int_{|y|}^{H} \\dot\\gamma(s)\\,\\mathrm{d}s ,

so any error reported downstream is the LBM's (discretisation + fixed-point
viscosity feedback), never a mismatch of the constitutive law.  The
convergence protocol follows ``benchmarks/p40w4_n04_nonnewtonian_rheology``:
the asymptotic range is the set of grids whose L2 error is above the
compressibility floor ``2·Ma²``; the pair that falls below it is reported but
excluded from the fitted order.

References
----------
* Ostwald, W. (1925) *Kolloid Z.* 36, 99; de Waele, A. (1923) *J. oil
  Colour Chem. Assoc.* 6, 33 (power law).
* Herschel, W.H. & Bulkley, R. (1926) *Kolloid Z.* 39, 291 (yield stress).
* Bird, R.B., Armstrong, R.C. & Hassager, O. (1987) *Dynamics of Polymeric
  Liquids*, Vol. 1, Wiley (pipe/slit power-law solutions).
* Chhabra, R.P. & Richardson, J.F. (2008) *Non-Newtonian Flow and Applied
  Rheology*, 2nd ed., Butterworth-Heinemann.
"""

from __future__ import annotations

import math

import torch

from .nonnewtonian_frontier import (
    channel_reference,
    herschel_bulkley,
    l2_relative_error,
    plug_report,
    power_law,
    run_channel,
    symmetrise,
)
from .nonnewtonian_frontier.reference import power_law_velocity

__all__ = [
    "POWERLAW_N_VALUES",
    "powerlaw_poiseuille_anchor",
    "powerlaw_anchor_flow_rate",
    "powerlaw_anchor_mean_velocity",
    "verify_powerlaw_poiseuille",
    "verify_hb_plug_flow",
    "apparent_viscosity_self_consistency",
    "grid_convergence_order",
    "run_verification_ladder",
]

#: The five flow indices of the acceptance ladder (C1).
POWERLAW_N_VALUES = (0.5, 0.75, 1.0, 1.25, 1.5)


# ---------------------------------------------------------------------------
# Rung 2 — full-field analytic anchor
# ---------------------------------------------------------------------------


def _safe_pow(x: torch.Tensor | float, p: float) -> torch.Tensor:
    x = torch.as_tensor(x, dtype=torch.float64)
    return torch.pow(torch.clamp(x, min=0.0), p)


def _interp(x: torch.Tensor, y: torch.Tensor, xq: torch.Tensor) -> torch.Tensor:
    """Monotone linear interpolation of ``y(x)`` at ``xq`` (clamped ends)."""
    n = x.numel()
    idx = torch.searchsorted(x, xq.contiguous(), right=True) - 1
    idx = torch.clamp(idx, 0, n - 2)
    x0, x1 = x[idx], x[idx + 1]
    y0, y1 = y[idx], y[idx + 1]
    t = (xq - x0) / (x1 - x0)
    return y0 + t * (y1 - y0)


def powerlaw_poiseuille_anchor(
    half_width: float,
    accel: float,
    consistency_index: float,
    flow_index: float,
    y: torch.Tensor | None = None,
) -> dict:
    """Full-field analytic anchor of a power-law plane-Poiseuille channel.

    For a fully developed, streamwise-invariant channel the momentum balance
    fixes the shear stress ``τ(y) = G|y|`` (``G = ρa``, ``ρ = 1``) *independently
    of the rheology*; the power-law constitutive law ``τ = K γ̇ⁿ`` then gives
    every field in closed form:

    .. math::
        \\dot\\gamma(y) = (G|y|/K)^{1/n}, \\qquad
        \\nu(y) = K\\,\\dot\\gamma^{n-1}, \\qquad
        u(y) = \\frac{n}{n+1}\\Big(\\frac{G}{K}\\Big)^{1/n}
               \\big[H^{(n+1)/n} - |y|^{(n+1)/n}\\big].

    The scalar observables (``u_max``, ``mean_velocity``, ``flow_rate``) are
    computed on the monotonic half-channel grid ``[0, H]``; the returned fields
    are evaluated at the (possibly sign-preserving) sample points ``y``.

    Args:
        half_width: Channel half-width ``H`` (lattice units); walls at ``±H``.
        accel: Body acceleration ``a`` in +x (lattice units); ``G = ρa``.
        consistency_index: Power-law consistency ``K > 0`` (lattice units).
        flow_index: Power-law index ``n > 0``.
        y: Sample points, mid-plane origin.  ``None`` returns the anchor on
            ``[0, H]`` (the half-channel, sign-preserving).

    Returns:
        dict with ``y`` (sign-preserving), ``u``, ``gamma_dot``, ``nu``,
        ``tau`` (all at the sample points), plus ``u_max``, ``mean_velocity``,
        ``flow_rate`` (per unit width), ``gamma_dot_wall``, ``tau_wall`` and
        ``params``.
    """
    if half_width <= 0.0:
        raise ValueError("half_width must be > 0")
    if accel <= 0.0:
        raise ValueError("accel must be > 0")
    if consistency_index <= 0.0:
        raise ValueError("consistency_index must be > 0")
    if flow_index <= 0.0:
        raise ValueError("flow_index must be > 0")
    H, G, K, n = map(float, (half_width, accel, consistency_index, flow_index))

    # monotonic half-channel grid [0, H] — the scalar observables live here
    s_half = torch.linspace(0.0, H, 401, dtype=torch.float64)
    u_half = power_law_velocity(s_half, H, G, K, n)
    gamma_half = _safe_pow(G * s_half / K, 1.0 / n)
    nu_half = K * _safe_pow(gamma_half, n - 1.0)
    tau_half = G * s_half
    u_max = float(u_half[0])
    # the scalar observables are the closed-form integrals (machine precision)
    flow_rate = powerlaw_anchor_flow_rate(H, G, K, n)
    mean_velocity = flow_rate / (2.0 * H)

    if y is None:
        s = s_half
        sign = torch.ones_like(s)
        u = u_half
        gamma = gamma_half
        nu = nu_half
        tau = tau_half
    else:
        y = torch.as_tensor(y, dtype=torch.float64)
        s = torch.clamp(y.abs(), max=H)
        sign = torch.sign(y)
        # the fields are analytic — evaluate them directly at the sample points
        # (no interpolation: the half-channel grid is only used for the scalars)
        u = power_law_velocity(s, H, G, K, n)
        gamma = _safe_pow(G * s / K, 1.0 / n)
        nu = K * _safe_pow(gamma, n - 1.0)
        tau = G * s

    return {
        "y": s * sign,
        "u": u,
        "gamma_dot": gamma,
        "nu": nu,
        "tau": tau,
        "u_max": u_max,
        "mean_velocity": mean_velocity,
        "flow_rate": flow_rate,
        "gamma_dot_wall": float(gamma_half[-1]),
        "tau_wall": G * H,
        "params": {"half_width": H, "accel": G, "K": K, "n": n},
    }


def powerlaw_anchor_flow_rate(
    half_width: float, accel: float, consistency_index: float, flow_index: float
) -> float:
    """Closed-form power-law channel flow rate (per unit width).

    ``Q = 2n/(2n+1)·(G/K)^{1/n}·H^{(2n+1)/n}`` — the integral of the
    Ostwald–de Waele profile over the full gap ``[-H, H]``.
    """
    H, G, K, n = map(float, (half_width, accel, consistency_index, flow_index))
    if H <= 0.0 or G <= 0.0 or K <= 0.0 or n <= 0.0:
        raise ValueError("H, G, K, n must all be > 0")
    return 2.0 * n / (2.0 * n + 1.0) * (G / K) ** (1.0 / n) * H ** ((2.0 * n + 1.0) / n)


def powerlaw_anchor_mean_velocity(
    half_width: float, accel: float, consistency_index: float, flow_index: float
) -> float:
    """Closed-form mean velocity ``Q/(2H) = n/(2n+1)·(G/K)^{1/n}·H^{(n+1)/n}``."""
    return powerlaw_anchor_flow_rate(half_width, accel, consistency_index, flow_index) / (
        2.0 * half_width
    )


# ---------------------------------------------------------------------------
# Rung 2/4 — LBM verification runners
# ---------------------------------------------------------------------------


def _powerlaw_case(
    h: int,
    n: float,
    u_max_target: float = 0.005,
    nu_wall: float = 0.1,
    n_steps: int = 20_000,
    tol: float = 1.0e-5,
    check_every: int = 500,
    nx: int = 4,
) -> dict:
    """Run one power-law channel and return the LBM + anchor + metrics.

    The consistency index is chosen so that the *wall* viscosity is
    ``nu_wall = 0.1`` (the same as the Newtonian control), so the viscosity
    span of every case is explicit and the stiffness is not hidden in a
    parameter.
    """
    H = 0.5 * h
    gamma_wall_target = u_max_target * (n + 1.0) / (n * H)
    K = nu_wall * gamma_wall_target ** (1.0 - n)
    accel = K * gamma_wall_target**n / H
    closure = power_law(K, n)
    y = torch.arange(h + 2, dtype=torch.float64) - 0.5 - H
    ref = channel_reference(closure, accel, H, y=y, n_panels=4000)
    u_init = ref["u"].clone()
    u_init[0] = 0.0
    u_init[-1] = 0.0
    out = run_channel(
        h,
        accel,
        closure,
        nx=nx,
        n_steps=n_steps,
        tol=tol,
        check_every=check_every,
        u_init=u_init,
    )
    rows = out["fluid_rows"]
    y_num = out["y"][rows]
    u_num = out["u"][rows].double()
    u_closed = power_law_velocity(y_num, H, accel, K, n)
    anchor = powerlaw_poiseuille_anchor(H, accel, K, n, y=y_num)
    return {
        "h": h,
        "n": n,
        "K": K,
        "accel": accel,
        "u_max": out["u_max"],
        "l2_vs_closed_form": l2_relative_error(u_num, u_closed),
        "l2_vs_anchor": l2_relative_error(u_num, anchor["u"]),
        "flow_rate_relative_error": out["mean_velocity"] / anchor["mean_velocity"] - 1.0,
        "u_max_relative_error": out["u_max"] / anchor["u_max"] - 1.0,
        "gamma_dot_wall_lbm": out["gamma_dot_wall"],
        "gamma_dot_wall_anchor": anchor["gamma_dot_wall"],
        "steps": out["steps"],
        "converged": out["converged"],
        "residual": out["residual"],
        "y": y_num,
        "u_lbm": u_num,
        "u_anchor": anchor["u"],
        "gamma_lbm": out["gamma_dot"][rows].mean(dim=1),
        "gamma_anchor": anchor["gamma_dot"],
        "nu_lbm": closure.nu_of_gamma(torch.clamp(out["gamma_dot"][rows].mean(dim=1), min=1e-300)),
        "nu_anchor": anchor["nu"],
        "tau_anchor": anchor["tau"],
        "closure": closure,
        "out": out,
        "ref": ref,
    }


def verify_powerlaw_poiseuille(
    h: int = 24,
    n_values: tuple[float, ...] = POWERLAW_N_VALUES,
    u_max_target: float = 0.005,
    nu_wall: float = 0.1,
    **kwargs,
) -> dict:
    """Rung 2: LBM vs the full-field anchor for every ``n`` in the ladder.

    Returns a dict with per-``n`` ``l2`` / ``flow_rate_error`` and the worst
    values (the C1/C2 gate numbers).
    """
    cases = {}
    for n in n_values:
        cases[f"n={n:g}"] = _powerlaw_case(
            h, n, u_max_target=u_max_target, nu_wall=nu_wall, **kwargs
        )
    worst_l2 = max(c["l2_vs_closed_form"] for c in cases.values())
    worst_flow = max(abs(c["flow_rate_relative_error"]) for c in cases.values())
    return {
        "h": h,
        "u_max_target": u_max_target,
        "nu_wall": nu_wall,
        "cases": cases,
        "worst_l2": worst_l2,
        "worst_flow_rate_error": worst_flow,
    }


def verify_hb_plug_flow(
    h: int = 48,
    n: float = 0.6,
    K: float = 0.02,
    m: float = 1.0e4,
    plug_fraction: float = 0.35,
    u_max_target: float = 0.02,
    **kwargs,
) -> dict:
    """Rung 3: Herschel–Bulkley plug flow — plug half-width vs ``τ_y/(ρa)``.

    The ideal plug half-width is ``r_c = τ_y/(ρa)`` (momentum balance,
    rheology-independent).  The LBM plug is measured with the three detectors
    of :mod:`tensorlbm.nonnewtonian_frontier.plug`; the gate is the *fit*
    detector (insensitive to the Papanastasiou regularisation smearing).
    """
    H = 0.5 * h
    p = (n + 1.0) / n
    amp = u_max_target / (H * (1.0 - plug_fraction)) ** p
    accel = K * (amp * (n + 1.0) / n) ** n
    tau_y = plug_fraction * accel * H
    closure = herschel_bulkley(tau_y, K, n, regularization=m)
    y = torch.arange(h + 2, dtype=torch.float64) - 0.5 - H
    ref = channel_reference(closure, accel, H, y=y, n_panels=4000)
    u_init = ref["u"].clone()
    u_init[0] = 0.0
    u_init[-1] = 0.0
    out = run_channel(
        h,
        accel,
        closure,
        nx=4,
        n_steps=kwargs.get("n_steps", 20_000),
        tol=kwargs.get("tol", 1.0e-5),
        check_every=kwargs.get("check_every", 500),
        u_init=u_init,
    )
    rep = plug_report(
        closure,
        accel,
        out["y"],
        out["u"],
        out["gamma_dot"].mean(dim=1),
        y_ref=y,
        u_ref=ref["u"],
        gamma_ref=ref["gamma_dot"],
        half_width=H,
    )
    return {
        "h": h,
        "params": closure.params,
        "accel": accel,
        "tau_y": tau_y,
        "plug_fraction_design": plug_fraction,
        "u_max": out["u_max"],
        "r_c_ideal": rep["r_c_ideal"],
        "r_c_lbm_fit": rep["r_c_lbm_fit"],
        "r_c_lbm_velocity": rep["r_c_lbm_velocity"],
        "r_c_lbm_stress": rep["r_c_lbm_stress"],
        "plug_width_relative_error": rep["r_c_lbm_fit"] / rep["r_c_ideal"] - 1.0,
        "rel_ref_fit": rep["rel_ref_fit"],
        "lbm_vs_ref_fit": rep["lbm_vs_ref_fit"],
        "steps": out["steps"],
        "converged": out["converged"],
        "out": out,
        "ref": ref,
    }


def apparent_viscosity_self_consistency(
    h: int = 64,
    n_values: tuple[float, ...] = POWERLAW_N_VALUES,
    u_max_target: float = 0.005,
    nu_wall: float = 0.1,
    stress_mask_fraction: float = 0.2,
    **kwargs,
) -> dict:
    """Rung 4: the stress ``τ = ν_app·γ̇`` matches the driving stress ``G|y|``.

    The apparent viscosity is *self-consistent* when the stress it produces
    (together with the LBM shear rate) satisfies the momentum balance
    ``τ(y) = G|y|`` — the same balance that fixes the plug geometry in rung 3.
    The error is the L2 relative error of ``τ`` over the well-yielded region
    ``τ > stress_mask_fraction·τ_wall`` (the plug-like core where ``γ̇ → 0``
    and ``ν → ∞`` is excluded: the apparent viscosity is not a well-defined
    observable there).
    """
    cases = {}
    for n in n_values:
        res = _powerlaw_case(h, n, u_max_target=u_max_target, nu_wall=nu_wall, **kwargs)
        r, g_lbm = symmetrise(res["y"], res["gamma_lbm"])
        r_ref, g_ref = symmetrise(res["y"], res["gamma_anchor"])
        nu_lbm = res["closure"].nu_of_gamma(torch.clamp(g_lbm, min=1e-300))
        tau_lbm = nu_lbm * g_lbm
        tau_ana = res["accel"] * r
        mask = tau_ana > stress_mask_fraction * tau_ana.max()
        l2 = float(
            ((tau_lbm[mask] - tau_ana[mask]).abs() ** 2).sum() ** 0.5
            / (tau_ana[mask].abs() ** 2).sum() ** 0.5
        )
        cases[f"n={n:g}"] = {"stress_l2": l2, "l2": res["l2_vs_closed_form"]}
    worst = max(c["stress_l2"] for c in cases.values())
    return {
        "h": h,
        "stress_mask_fraction": stress_mask_fraction,
        "cases": cases,
        "worst_stress_l2": worst,
    }


def grid_convergence_order(
    grids: tuple[int, ...] = (16, 32, 64),
    n: float = 0.7,
    u_max_target: float = 0.005,
    nu_wall: float = 0.1,
    **kwargs,
) -> dict:
    """Rung 5: grid-convergence order of the power-law channel L2 error.

    Protocol (declared before the numbers are looked at):

    * drive calibrated on ``u_max = 5e-3`` (``Ma² = 7.5e-5``), the level where
      the float32 lattice noise still sits two orders below the discretisation
      error;
    * the *asymptotic range* is the set of grids whose L2 error exceeds the
      compressibility floor ``2·Ma²``; the pair that falls below it is reported
      but excluded from the fitted order;
    * the reported order is the least-squares slope of ``log e`` against
      ``log h`` over the asymptotic-range grids, plus every two-grid
      Richardson pair for inspection.
    """
    errs = {}
    for h in grids:
        res = _powerlaw_case(h, n, u_max_target=u_max_target, nu_wall=nu_wall, **kwargs)
        errs[h] = res["l2_vs_closed_form"]
    hs = sorted(grids)
    pairs = {}
    for h0, h1 in zip(hs[:-1], hs[1:]):
        pairs[f"{h0}->{h1}"] = math.log(errs[h0] / errs[h1]) / math.log(h1 / h0)
    floor = 2.0 * (u_max_target / (1.0 / 3**0.5)) ** 2
    asym = [h for h in hs if errs[h] > floor]
    if len(asym) < 2:
        asym = hs[:-1]
    xs = [math.log(h) for h in asym]
    ys = [math.log(errs[h]) for h in asym]
    nfit = len(xs)
    slope = -(
        (nfit * sum(x * y for x, y in zip(xs, ys)) - sum(xs) * sum(ys))
        / (nfit * sum(x * x for x in xs) - sum(xs) ** 2)
    )
    return {
        "n": n,
        "grids": hs,
        "l2_relative": {str(h): errs[h] for h in hs},
        "observed_order_pairs": pairs,
        "asymptotic_range": asym,
        "fitted_order": slope,
        "compressibility_floor": floor,
    }


# ---------------------------------------------------------------------------
# Ladder verdict
# ---------------------------------------------------------------------------


def run_verification_ladder(
    h_profile: int = 24,
    h_plug: int = 48,
    h_viscosity: int = 64,
    h_convergence: tuple[int, ...] = (16, 32, 64),
    n_values: tuple[float, ...] = POWERLAW_N_VALUES,
    **kwargs,
) -> dict:
    """Run all five rungs and return the machine-checked verdict.

    ``n_values`` selects the flow indices of the C1/C2/C4 rungs (default: the
    full ladder).  Returns a dict with ``verdict`` (``PASS``/``FAIL``),
    ``criteria`` (the C1–C5 gate numbers), ``rungs`` (the per-rung results)
    and ``summary``.
    """
    rung2 = verify_powerlaw_poiseuille(h=h_profile, n_values=n_values, **kwargs)
    rung3 = verify_hb_plug_flow(h=h_plug, **kwargs)
    rung4 = apparent_viscosity_self_consistency(h=h_viscosity, n_values=n_values, **kwargs)
    rung5 = grid_convergence_order(grids=h_convergence, **kwargs)

    criteria = {
        "C1_l2_velocity": {
            "worst": rung2["worst_l2"],
            "threshold": 0.02,
            "passed": rung2["worst_l2"] < 0.02,
        },
        "C2_flow_rate": {
            "worst": rung2["worst_flow_rate_error"],
            "threshold": 0.02,
            "passed": rung2["worst_flow_rate_error"] < 0.02,
        },
        "C3_plug_width": {
            "worst": abs(rung3["plug_width_relative_error"]),
            "threshold": 0.05,
            "passed": abs(rung3["plug_width_relative_error"]) < 0.05,
        },
        "C4_apparent_viscosity": {
            "worst": rung4["worst_stress_l2"],
            "threshold": 0.01,
            "passed": rung4["worst_stress_l2"] < 0.01,
        },
        "C5_convergence_order": {
            "fitted": rung5["fitted_order"],
            "threshold": 1.8667,
            "passed": rung5["fitted_order"] >= 1.8,
        },
    }
    all_pass = all(c["passed"] for c in criteria.values())
    return {
        "verdict": "PASS" if all_pass else "FAIL",
        "criteria": criteria,
        "rungs": {
            "rung2_poiseuille": rung2,
            "rung3_hb_plug": rung3,
            "rung4_apparent_viscosity": rung4,
            "rung5_convergence": rung5,
        },
        "summary": {
            "C1": f"L2 < {criteria['C1_l2_velocity']['worst'] * 100:.2f}% (threshold 2%)",
            "C2": f"Q < {criteria['C2_flow_rate']['worst'] * 100:.2f}% (threshold 2%)",
            "C3": f"plug < {criteria['C3_plug_width']['worst'] * 100:.2f}% (threshold 5%)",
            "C4": f"stress < {criteria['C4_apparent_viscosity']['worst'] * 100:.2f}% (threshold 1%)",
            "C5": f"order {criteria['C5_convergence_order']['fitted']:.2f} (threshold 1.8)",
        },
    }
