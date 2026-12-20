#!/usr/bin/env python3
"""Independent reference audit for the Hard-H9-Step5 stratified Poiseuille case.

The repository registers two flow rates for this case.  This module recomputes
both from the actual runner parameters and adds the reference that matches the
implemented boundary/collision model:

* post-streaming bounce-back puts the no-slip planes half a cell outside the
  solid rows, hence ``H = ny - 2``;
* the initial ``alpha=0.5`` row ``half`` has effective coordinate
  ``h = half - 0.5`` in those wall coordinates;
* a co-moving two-component BGK mixture carries the density-weighted viscosity
  ``nu_layer = rho_heavy*nu_lower + rho_light*nu_upper`` (and the swapped rule in
  the upper layer).

Two independent solution methods are provided: a hand-derived closed form and
a finite-volume boundary-value solve of ``(nu u')' = -G``.  The latter uses a
Thomas solve and never calls the closed-form routine.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

CS2 = 1.0 / 3.0


@dataclass(frozen=True)
class Reference:
    name: str
    H: float
    h: float
    nu_lower: float
    nu_upper: float
    G: float
    Q_total: float
    u_interface: float
    method: str
    profile: Callable[[float], float]

    def sample(self, y: np.ndarray | float) -> np.ndarray:
        yarr = np.asarray(y, dtype=float)
        vals = np.array([self.profile(float(v)) for v in yarr.ravel()]).reshape(yarr.shape)
        return float(vals) if vals.ndim == 0 else vals


def component_viscosities(tau_lower: float, tau_upper: float) -> tuple[float, float]:
    return CS2 * (tau_lower - 0.5), CS2 * (tau_upper - 0.5)


def mixture_viscosities(
    tau_lower: float,
    tau_upper: float,
    rho_heavy: float = 0.7,
    rho_light: float = 0.3,
) -> tuple[float, float]:
    nu1, nu2 = component_viscosities(tau_lower, tau_upper)
    return (
        rho_heavy * nu1 + rho_light * nu2,
        rho_light * nu1 + rho_heavy * nu2,
    )


def closed_form(
    name: str,
    H: float,
    h: float,
    G: float,
    nu_lower: float,
    nu_upper: float,
    *,
    method: str = "closed_form",
) -> Reference:
    """Hand-derived two-layer Poiseuille solution with exact interface value."""
    if not (0.0 < h < H):
        raise ValueError(f"interface h={h} must lie inside (0, H={H})")
    if nu_lower <= 0.0 or nu_upper <= 0.0:
        raise ValueError("viscosities must be positive")
    a_low = -G / (2.0 * nu_lower)
    a_up = -G / (2.0 * nu_upper)
    k = nu_upper / nu_lower
    b_up = (a_up * (h * h - H * H) - a_low * h * h) / (H - h + k * h)
    b_low = k * b_up
    c_up = -a_up * H * H - b_up * H

    def profile(y: float) -> float:
        if y <= 0.0 or y >= H:
            return 0.0
        if y <= h:
            return a_low * y * y + b_low * y
        return a_up * y * y + b_up * y + c_up

    q_lower = a_low * h**3 / 3.0 + b_low * h * h / 2.0
    q_upper = (
        a_up * (H**3 - h**3) / 3.0
        + b_up * (H * H - h * h) / 2.0
        + c_up * (H - h)
    )
    return Reference(
        name=name,
        H=float(H),
        h=float(h),
        nu_lower=float(nu_lower),
        nu_upper=float(nu_upper),
        G=float(G),
        Q_total=float(q_lower + q_upper),
        u_interface=float(profile(h)),
        method=method,
        profile=profile,
    )


def _thomas(lower: np.ndarray, diag: np.ndarray, upper: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """O(N) tridiagonal solve; arrays have length N."""
    n = len(diag)
    c = upper.copy()
    d = rhs.copy()
    b = diag.copy()
    for i in range(1, n):
        w = lower[i - 1] / b[i - 1]
        b[i] -= w * c[i - 1]
        d[i] -= w * d[i - 1]
    out = np.empty(n, dtype=float)
    out[-1] = d[-1] / b[-1]
    for i in range(n - 2, -1, -1):
        out[i] = (d[i] - c[i] * out[i + 1]) / b[i]
    return out


def finite_volume_bvp(
    name: str,
    H: float,
    h: float,
    G: float,
    nu_lower: float,
    nu_upper: float,
    *,
    intervals: int = 12000,
) -> Reference:
    """Independent finite-volume BVP solve of ``(nu u')' = -G``.

    The unknown is sampled on ``intervals+1`` uniformly spaced points.  Cell
    face viscosities are assigned by their midpoint, so the viscosity jump is
    represented without differentiating nu.  Dirichlet data are imposed at both
    walls.  No closed-form coefficient is used.
    """
    if intervals < 4:
        raise ValueError("intervals must be >= 4")
    y = np.linspace(0.0, H, intervals + 1)
    dy = y[1] - y[0]
    yf = 0.5 * (y[:-1] + y[1:])
    nuf = np.where(yf < h, nu_lower, nu_upper)
    n = intervals - 1
    lower = nuf[1:-1] / dy**2
    diag = -(nuf[:-1] + nuf[1:]) / dy**2
    upper = nuf[1:-1] / dy**2
    rhs = np.full(n, -G, dtype=float)
    interior = _thomas(lower, diag, upper, rhs)
    u = np.zeros(intervals + 1, dtype=float)
    u[1:-1] = interior
    q = float(np.trapezoid(u, y))
    u_if = float(np.interp(h, y, u))

    def profile(yq: float) -> float:
        return float(np.interp(yq, y, u, left=0.0, right=0.0))

    return Reference(
        name=name,
        H=float(H),
        h=float(h),
        nu_lower=float(nu_lower),
        nu_upper=float(nu_upper),
        G=float(G),
        Q_total=q,
        u_interface=u_if,
        method=f"finite_volume_bvp_N{intervals}",
        profile=profile,
    )


def reference_candidates(
    ny: int,
    G: float,
    tau_lower: float,
    tau_upper: float,
    rho_heavy: float = 0.7,
    rho_light: float = 0.3,
    half: int | None = None,
) -> dict[str, Reference]:
    """All registered references plus the corrected actual-model reference."""
    half = ny // 2 if half is None else half
    nu1, nu2 = component_viscosities(tau_lower, tau_upper)
    nu_lm, nu_um = mixture_viscosities(tau_lower, tau_upper, rho_heavy, rho_light)
    return {
        "design_cellcentre_component": closed_form(
            "design_cellcentre_component", ny - 1, half, G, nu1, nu2
        ),
        "r3_halfway_mixture": closed_form(
            "r3_halfway_mixture", ny - 2, half - 0.5, G, nu_lm, nu_um
        ),
        "corrected_halfway_mixture": closed_form(
            "corrected_halfway_mixture", ny - 2, half - 0.5, G, nu_lm, nu_um
        ),
        "corrected_halfway_component": closed_form(
            "corrected_halfway_component", ny - 2, half - 0.5, G, nu1, nu2
        ),
    }


def bvp_crosscheck(ref: Reference, *, intervals: int = 12000) -> Reference:
    return finite_volume_bvp(
        ref.name + "_bvp",
        ref.H,
        ref.h,
        ref.G,
        ref.nu_lower,
        ref.nu_upper,
        intervals=intervals,
    )


def relative_error(got: float, ref: float) -> float:
    return (got - ref) / ref


def interpolate_profile(profile: list[float], y: float) -> float:
    if not math.isfinite(y):
        return float("nan")
    j = int(math.floor(y))
    if j < 0 or j >= len(profile) - 1:
        return float("nan")
    t = y - j
    return (1.0 - t) * profile[j] + t * profile[j + 1]


def evaluate_record(record: dict, ref: Reference) -> dict:
    """Evaluate one runner record against an independent reference."""
    got = record.get("got", record)
    q = float(got["Q_total"] if "got" in record else record.get("Q_mix", record["Q_total"]))
    y_if = float(record["interface_crossing"])
    u_if = interpolate_profile(record["u_profile_mix"], y_if)
    u_max = float(got["u_max_mix"])
    spurious = float(got["spurious_mix"])
    q_err = relative_error(q, ref.Q_total)
    u_err = relative_error(u_if, ref.u_interface)
    spur_ratio = spurious / u_max if u_max else float("inf")
    return {
        "Q_total": q,
        "Q_ref": ref.Q_total,
        "Q_rel_error": q_err,
        "u_interface": u_if,
        "u_interface_ref": ref.u_interface,
        "u_interface_rel_error": u_err,
        "interface_crossing": y_if,
        "interface_ref": ref.h,
        "interface_position_rel_error": relative_error(y_if, ref.h),
        "u_max": u_max,
        "spurious": spurious,
        "spurious_over_umax": spur_ratio,
        "finite": bool(record.get("finite", got.get("finite", False))),
        "steady": bool(record.get("steady", got.get("steady", False))),
        "stratified": bool(record.get("stratified", got.get("stratified", False))),
        "phi_contrast": float(record.get("phi_contrast", got.get("phi_contrast", float("nan")))),
        "gate": {
            "Q": abs(q_err) <= 0.05,
            "u_interface": abs(u_err) <= 0.05,
            "spurious": spur_ratio <= 0.005,
            "finite": bool(record.get("finite", got.get("finite", False))),
            "steady": bool(record.get("steady", got.get("steady", False))),
            "stratified": bool(record.get("stratified", got.get("stratified", False))),
        },
    }


def overall_pass(metrics: dict) -> bool:
    return all(bool(v) for v in metrics["gate"].values())
