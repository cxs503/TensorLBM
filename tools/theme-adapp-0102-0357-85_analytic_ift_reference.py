"""Layer-2 independent analytic reference for the wall-law IFT backward.

The audited object is the hand-written implicit-function-theorem (IFT)
backward of ``_ImplicitHardenedWallLawUTau`` in
``tensorlbm.theme_adapp_1229_1948_43_wall_law_hardened``.  The root x (u_tau)
satisfies the discrete equation

    F(x; p) = x * f(z; p) - u = 0,   z = y * x / nu_eff,

where f(z) is the wall law (Spalding or pure log) and p the parameters.  The
IFT gives  dx/dp = -(dF/dp) / (dF/dx).

This script re-derives dF/dp from the explicit Spalding form

    y+ = u+ + a * B(kappa*u+),   a = exp(-kappa*b),
    B(t) = exp(t) - 1 - t - t^2/2 - t^3/6,

with an OWN bisection inversion of y+ -> u+ (no import of the audited
module's backward, no import of gradcheck_kit).  The forward root is taken
from the audited module's forward (a strict bisection solve gated at
rtol=1e-11); the audit target is the backward, so reusing the forward value
is by design.

Acceptance A4 (predeclared): for each of the 4 non-zero directions,
|g_module_backward - g_analytic| / max(|g_analytic|, 1e-300) <= 1e-10.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tensorlbm.theme_adapp_1229_1948_43_wall_law_hardened import (  # noqa: E402
    differentiable_solve_u_tau_hardened,
)

REL_TOL = 1.0e-10
LAW_ITERS = 100


def _case(active_floor: bool):
    u = torch.tensor([0.05, 0.10, 0.20], dtype=torch.float64)
    y = torch.tensor(1.0e-4, dtype=torch.float64)
    nu = torch.tensor(1.0e-4 if active_floor else 1.0e-3, dtype=torch.float64)
    nu_floor = torch.tensor(5.0e-4, dtype=torch.float64)
    kappa = torch.tensor(0.41, dtype=torch.float64)
    b = torch.tensor(5.2, dtype=torch.float64)
    return u, y, nu, nu_floor, kappa, b


# ---------------------------------------------------------------- own Spalding
def _spalding_B(t: torch.Tensor) -> torch.Tensor:
    return torch.exp(t) - 1.0 - t - 0.5 * t.square() - t.pow(3) / 6.0


def _spalding_Bp(t: torch.Tensor) -> torch.Tensor:
    return torch.exp(t) - 1.0 - t - 0.5 * t.square()


def _spalding_Y(u_plus: torch.Tensor, kappa: float, b: float) -> torch.Tensor:
    a = math.exp(-kappa * b)
    return u_plus + a * _spalding_B(kappa * u_plus)


def _spalding_dY_du(u_plus: torch.Tensor, kappa: float, b: float) -> torch.Tensor:
    a = math.exp(-kappa * b)
    return 1.0 + a * kappa * _spalding_Bp(kappa * u_plus)


def _spalding_dY_dkappa(u_plus: torch.Tensor, kappa: float, b: float) -> torch.Tensor:
    a = math.exp(-kappa * b)
    t = kappa * u_plus
    return a * (u_plus * _spalding_Bp(t) - b * _spalding_B(t))


def _spalding_dY_db(u_plus: torch.Tensor, kappa: float, b: float) -> torch.Tensor:
    a = math.exp(-kappa * b)
    return -kappa * a * _spalding_B(kappa * u_plus)


def _invert_spalding(z: torch.Tensor, kappa: float, b: float) -> torch.Tensor:
    """Own bisection of y+ = Y(u+) for u+ in [0, 40] (machine precision)."""
    low = torch.zeros_like(z)
    high = torch.full_like(z, 40.0)
    for _ in range(200):
        mid = 0.5 * (low + high)
        below = _spalding_Y(mid, kappa, b) < z
        low = torch.where(below, mid, low)
        high = torch.where(below, high, mid)
    return 0.5 * (low + high)


def _law_derivs(law: str, z: torch.Tensor, kappa: float, b: float):
    """Return (f, f_z, f_kappa, f_b) of the law at y+ = z (own code)."""
    if law == "log":
        f = torch.log(z) / kappa + b
        f_z = 1.0 / (kappa * z)
        f_kappa = -torch.log(z) / (kappa * kappa)
        f_b = torch.ones_like(z)
        return f, f_z, f_kappa, f_b
    # spalding
    u_plus = _invert_spalding(z, kappa, b)
    y_u = _spalding_dY_du(u_plus, kappa, b)
    y_k = _spalding_dY_dkappa(u_plus, kappa, b)
    y_b = _spalding_dY_db(u_plus, kappa, b)
    return u_plus, 1.0 / y_u, -y_k / y_u, -y_b / y_u


def analytic_grad(param: str, law: str, active_floor: bool) -> float:
    """d(sum_i x_i)/d(param) via own IFT algebra at the module's forward root."""
    u, y, nu, nu_floor, kappa, b = _case(active_floor)
    with torch.no_grad():
        root = differentiable_solve_u_tau_hardened(
            u, y, nu, nu_floor=nu_floor, kappa=kappa, b=b,
            law=law, iterations=LAW_ITERS,
        )
    nu_eff = float(torch.maximum(nu, nu_floor))
    yv, kv, bv = float(y), float(kappa), float(b)
    z = yv * root / nu_eff
    f, f_z, f_kappa, f_b = _law_derivs(law, z, kv, bv)
    r_x = f + root * f_z * (yv / nu_eff)
    if param == "kappa":
        dx = -root * f_kappa / r_x
    elif param == "b":
        dx = -root * f_b / r_x
    elif param == "nu_floor":
        # dx/dnu_eff * d(nu_eff)/d(nu_floor); active floor => factor 1
        dx = root * f_z * z / nu_eff / r_x
    else:
        raise ValueError(param)
    return float(dx.sum())


def module_grad(param: str, law: str, active_floor: bool) -> float:
    u, y, nu, nu_floor, kappa, b = _case(active_floor)
    x0 = {"nu_floor": nu_floor, "kappa": kappa, "b": b}[param]
    x = x0.clone().detach().requires_grad_(True)
    val = differentiable_solve_u_tau_hardened(
        u, y, nu,
        nu_floor=(x if param == "nu_floor" else nu_floor),
        kappa=(x if param == "kappa" else kappa),
        b=(x if param == "b" else b),
        law=law, iterations=LAW_ITERS,
    ).sum()
    (g,) = torch.autograd.grad(val, x)
    return float(g)


def main():
    t0 = time.time()
    directions = (
        ("D1_nu_floor_active_spalding", "nu_floor", "spalding", True),
        ("D2_kappa_active_spalding", "kappa", "spalding", True),
        ("D3_b_active_spalding", "b", "spalding", True),
        ("D4_b_active_log", "b", "log", True),
    )
    rows = []
    for name, param, law, active in directions:
        g_mod = module_grad(param, law, active)
        g_ana = analytic_grad(param, law, active)
        rel = abs(g_mod - g_ana) / max(abs(g_ana), 1.0e-300)
        rows.append({
            "direction": name,
            "g_module_backward": g_mod,
            "g_analytic_ift": g_ana,
            "rel_err": rel,
            "pass": bool(rel <= REL_TOL),
        })
    all_pass = all(r["pass"] for r in rows)
    out = {
        "task_key": "theme-adapp-0102-0357-85",
        "layer": "2 (analytic IFT reference, floor-free)",
        "acceptance": {"A4_rel_err_le": REL_TOL},
        "directions": rows,
        "all_pass": all_pass,
        "wall_s": round(time.time() - t0, 3),
    }
    out_dir = os.path.normpath(os.path.join(
        os.path.dirname(__file__), "..", "docs", "evidence", "theme-adapp-0102-0357-85"))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results_analytic_ift.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps({
        "all_pass": all_pass,
        "rel_err": {r["direction"]: r["rel_err"] for r in rows},
        "wall_s": out["wall_s"],
    }, indent=1))
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
