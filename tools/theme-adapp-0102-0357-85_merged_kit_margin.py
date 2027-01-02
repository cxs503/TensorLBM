"""Diagnostic (NOT part of the independent acceptance): characterize the
margin of the MERGED test's own gradcheck_kit sweep for the 4 non-zero
directions.  Imports tests.gradcheck_kit on purpose -- this documents what
the merged test actually measured (best relative step and its rel err), so
the audit can state the merged claim's margin explicitly.
"""

from __future__ import annotations

import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tensorlbm.theme_adapp_1229_1948_43_wall_law_hardened import (  # noqa: E402
    differentiable_solve_u_tau_hardened,
)
from tests.gradcheck_kit import check_gradient  # noqa: E402  (diagnostic only)


def _case(active_floor: bool):
    u = torch.tensor([0.05, 0.10, 0.20], dtype=torch.float64)
    y = torch.tensor(1.0e-4, dtype=torch.float64)
    nu = torch.tensor(1.0e-4 if active_floor else 1.0e-3, dtype=torch.float64)
    nu_floor = torch.tensor(5.0e-4, dtype=torch.float64)
    kappa = torch.tensor(0.41, dtype=torch.float64)
    b = torch.tensor(5.2, dtype=torch.float64)
    return u, y, nu, nu_floor, kappa, b


def main():
    rows = []
    for name, param, law, active in (
        ("D1_nu_floor_active_spalding", "nu_floor", "spalding", True),
        ("D2_kappa_active_spalding", "kappa", "spalding", True),
        ("D3_b_active_spalding", "b", "spalding", True),
        ("D4_b_active_log", "b", "log", True),
    ):
        u, y, nu, nu_floor, kappa, b = _case(active)
        x0 = {"nu_floor": nu_floor, "kappa": kappa, "b": b}[param]

        def fn(x, _u=u, _y=y, _nu=nu, _nf=nu_floor, _k=kappa, _b=b, _p=param):
            return differentiable_solve_u_tau_hardened(
                _u, _y, _nu,
                nu_floor=(x if _p == "nu_floor" else _nf),
                kappa=(x if _p == "kappa" else _k),
                b=(x if _p == "b" else _b),
                law=law, iterations=100,
            ).sum()

        sweep = check_gradient(fn, x0, tol=1e-6, name=name)
        best = min(sweep, key=sweep.get)
        rows.append({
            "direction": name,
            "best_relative_step": float(best),
            "best_rel_err": float(sweep[best]),
            "sweep": {str(k): float(v) for k, v in sweep.items()},
            "merged_tol": 1e-6,
            "margin_x": float(1e-6 / sweep[best]) if sweep[best] > 0 else None,
        })
    out_dir = os.path.normpath(os.path.join(
        os.path.dirname(__file__), "..", "docs", "evidence", "theme-adapp-0102-0357-85"))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "diagnostic_merged_kit_margin.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    for r in rows:
        print(r["direction"], "best_step=%.0e" % r["best_relative_step"],
              "best_rel=%.3e" % r["best_rel_err"],
              "margin_x=%.2f" % (r["margin_x"] or 0.0))


if __name__ == "__main__":
    main()
