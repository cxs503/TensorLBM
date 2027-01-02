"""Zero-shared independent re-verification of the merged wall-model parameter
AD-gradient probe (T11, tests/test-theme-adapp-0101-1738-66_wall_param_ad.py).

Independence: this script imports ONLY the production module
``tensorlbm.theme_adapp_1229_1948_43_wall_law_hardened``.  It does NOT import
``tests.gradcheck_kit`` nor the merged test module; the finite-difference
reference is implemented here from scratch (central difference, 4-level h
sweep) and its own h^2 convergence is checked against the AD value.

Directions audited (same parameter points as the merged probe):
  D1 nu_floor (active floor,  spalding)   non-zero
  D2 kappa    (active floor,  spalding)   non-zero
  D3 b        (active floor,  spalding)   non-zero
  D4 b        (active floor,  log)        non-zero
  D5 nu_floor (inactive floor, spalding)  expected exactly zero

Acceptance (predeclared, fail-closed):
  A1 min_h |g_ad - g_fd(h)| / max(|g_ad|, 1e-300) <= 1e-5   for D1..D4
  A2 FD convergence order (log-log slope of |g_fd(h)-g_ad| vs h) >= 1.5  for D1..D4
  A3 |g_ad| <= 1e-12 and max_h |g_fd(h)| <= 1e-12           for D5
Exit code 0 iff all acceptance items hold; results JSON is written either way.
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

H_SWEEP = (1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8)
REL_TOL = 1.0e-5
ORDER_MIN = 1.5
ZERO_TOL = 1.0e-12
LAW_ITERS = 100


def _case(active_floor: bool):
    u = torch.tensor([0.05, 0.10, 0.20], dtype=torch.float64)
    y = torch.tensor(1.0e-4, dtype=torch.float64)
    nu = torch.tensor(1.0e-4 if active_floor else 1.0e-3, dtype=torch.float64)
    nu_floor = torch.tensor(5.0e-4, dtype=torch.float64)
    kappa = torch.tensor(0.41, dtype=torch.float64)
    b = torch.tensor(5.2, dtype=torch.float64)
    return u, y, nu, nu_floor, kappa, b


def _make_fn(param: str, law: str, active_floor: bool):
    u, y, nu, nu_floor, kappa, b = _case(active_floor)

    def fn(x: torch.Tensor) -> torch.Tensor:
        return differentiable_solve_u_tau_hardened(
            u,
            y,
            nu,
            nu_floor=(x if param == "nu_floor" else nu_floor),
            kappa=(x if param == "kappa" else kappa),
            b=(x if param == "b" else b),
            law=law,
            iterations=LAW_ITERS,
        ).sum()

    return fn, {
        "nu_floor": nu_floor,
        "kappa": kappa,
        "b": b,
    }[param]


def ad_grad(fn, x0: torch.Tensor) -> float:
    x = x0.clone().detach().requires_grad_(True)
    val = fn(x)
    (g,) = torch.autograd.grad(val, x)
    return float(g)


def fd_grad(fn, x0: torch.Tensor, h: float) -> float:
    xp = x0.clone().detach() + h
    xm = x0.clone().detach() - h
    return (float(fn(xp)) - float(fn(xm))) / (2.0 * h)


def loglog_slope(hs, errs):
    """Least-squares slope of log(err) vs log(h) over the sweep."""
    pts = [(math.log(h), math.log(e)) for h, e in zip(hs, errs) if e > 0.0]
    if len(pts) < 2:
        return None
    n = len(pts)
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] * p[0] for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    den = n * sxx - sx * sx
    if den == 0.0:
        return None
    return (n * sxy - sx * sy) / den


def audit_direction(name, param, law, active_floor):
    fn, x0 = _make_fn(param, law, active_floor)
    g_ad = ad_grad(fn, x0)
    fd = {}
    for h in H_SWEEP:
        fd[h] = fd_grad(fn, x0, h)
    rel = {
        h: abs(g_ad - g) / max(abs(g_ad), 1.0e-300) for h, g in fd.items()
    }
    errs = [abs(g - g_ad) for g in fd.values()]
    order = loglog_slope(list(fd.keys()), errs)
    out = {
        "direction": name,
        "param": param,
        "law": law,
        "active_floor": active_floor,
        "x0": float(x0),
        "g_ad": g_ad,
        "g_fd": {f"{h:.0e}": g for h, g in fd.items()},
        "rel_err": {f"{h:.0e}": r for h, r in rel.items()},
        "min_rel_err": min(rel.values()),
        "fd_convergence_order": order,
    }
    return out


def main():
    t0 = time.time()
    results = {
        "task_key": "theme-adapp-0102-0357-85",
        "target": "merged m37998 T11 wall-model parameter AD gradient probe",
        "target_test": "tests/test-theme-adapp-0101-1738-66_wall_param_ad.py",
        "independence": {
            "imports": ["tensorlbm.theme_adapp_1229_1948_43_wall_law_hardened"],
            "not_imported": ["tests.gradcheck_kit", "merged test module"],
            "fd": "central difference, own implementation, h sweep "
            + ",".join(f"{h:.0e}" for h in H_SWEEP),
        },
        "acceptance": {
            "A1_min_rel_err_le": REL_TOL,
            "A2_fd_order_ge": ORDER_MIN,
            "A3_zero_tol": ZERO_TOL,
        },
        "directions": [],
    }

    for name, param, law, active in (
        ("D1_nu_floor_active_spalding", "nu_floor", "spalding", True),
        ("D2_kappa_active_spalding", "kappa", "spalding", True),
        ("D3_b_active_spalding", "b", "spalding", True),
        ("D4_b_active_log", "b", "log", True),
        ("D5_nu_floor_inactive_spalding", "nu_floor", "spalding", False),
    ):
        d = audit_direction(name, param, law, active)
        results["directions"].append(d)

    checks = {}
    for d in results["directions"]:
        if d["direction"].startswith("D5"):
            ok = (
                abs(d["g_ad"]) <= ZERO_TOL
                and max(abs(g) for g in d["g_fd"].values()) <= ZERO_TOL
            )
            checks[d["direction"]] = {
                "pass": bool(ok),
                "abs_g_ad": abs(d["g_ad"]),
                "max_abs_g_fd": max(abs(g) for g in d["g_fd"].values()),
            }
        else:
            ok = (
                d["min_rel_err"] <= REL_TOL
                and d["fd_convergence_order"] is not None
                and d["fd_convergence_order"] >= ORDER_MIN
            )
            checks[d["direction"]] = {
                "pass": bool(ok),
                "min_rel_err": d["min_rel_err"],
                "fd_convergence_order": d["fd_convergence_order"],
            }
    results["checks"] = checks
    results["all_pass"] = all(c["pass"] for c in checks.values())
    results["wall_s"] = round(time.time() - t0, 3)

    out_dir = os.path.join(
        os.path.dirname(__file__), "..", "docs", "evidence", "theme-adapp-0102-0357-85"
    )
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.normpath(os.path.join(out_dir, "results.json"))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Figure: rel err vs h (log-log) for D1..D4 + zero-direction panel.
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        ax = axes[0]
        for d in results["directions"]:
            if d["direction"].startswith("D5"):
                continue
            hs = [float(k) for k in d["rel_err"].keys()]
            rs = [d["rel_err"][k] for k in d["rel_err"].keys()]
            ax.loglog(hs, rs, "o-", label=d["direction"][:12])
        ax.axhline(REL_TOL, color="k", ls="--", lw=1, label="accept 1e-5")
        ax.set_xlabel("FD step h")
        ax.set_ylabel("|g_AD - g_FD| / |g_AD|")
        ax.set_title("AD vs central FD, 4 non-zero directions")
        ax.legend(fontsize=7)
        ax = axes[1]
        d5 = [d for d in results["directions"] if d["direction"].startswith("D5")][0]
        hs = [float(k) for k in d5["g_fd"].keys()]
        gs = [abs(d5["g_fd"][k]) for k in d5["g_fd"].keys()]
        ax.loglog(hs, [max(g, 1e-300) for g in gs], "s-", label="|g_FD|")
        ax.axhline(ZERO_TOL, color="r", ls="--", lw=1, label="accept 1e-12")
        ax.set_xlabel("FD step h")
        ax.set_ylabel("|gradient|")
        ax.set_title("D5 inactive floor: gradient must be 0")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(
            os.path.normpath(os.path.join(out_dir, "ad_vs_fd_convergence.png")),
            dpi=110,
        )
        plt.close(fig)
    except Exception as exc:  # figure is secondary; never mask the verdict
        results["figure_error"] = f"{type(exc).__name__}: {exc}"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    print(json.dumps(
        {
            "all_pass": results["all_pass"],
            "checks": {k: v["pass"] for k, v in checks.items()},
            "min_rel_err": {
                d["direction"]: d["min_rel_err"]
                for d in results["directions"]
                if not d["direction"].startswith("D5")
            },
            "fd_order": {
                d["direction"]: d["fd_convergence_order"]
                for d in results["directions"]
                if not d["direction"].startswith("D5")
            },
            "D5_abs_g_ad": checks["D5_nu_floor_inactive_spalding"]["abs_g_ad"],
            "D5_max_abs_g_fd": checks["D5_nu_floor_inactive_spalding"]["max_abs_g_fd"],
            "wall_s": results["wall_s"],
        },
        indent=1,
    ))
    sys.exit(0 if results["all_pass"] else 1)


if __name__ == "__main__":
    main()
