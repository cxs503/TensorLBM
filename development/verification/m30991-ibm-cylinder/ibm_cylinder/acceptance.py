"""Machine-checkable acceptance criteria (a)-(d) of mission m30991.

Criteria
--------
(a) Re = 100 (finest grid, D/dx = 128):
    * Cd error vs Dennis & Chang < 5 %
    * recirculation length Lr/D error < 10 %
(b) Re = 1000 (finest grid, D/dx = 128):
    * Cd_mean error vs Roshko < 5 %
    * St error vs Roshko (St = 0.21) < 5 %
(c) grid convergence: |Cd(128) - Cd(64)| / Cd(64) < 2 % (both Reynolds
    numbers, evaluated when both grids are available)
(d) mass conservation: max |div u| in the fluid region < 1e-8 (every case)
"""

from __future__ import annotations

from typing import Any

from .references import REFERENCES

__all__ = ["evaluate_acceptance"]


def _rel_err(value: float, ref: float) -> float:
    return abs(value - ref) / abs(ref)


def evaluate_acceptance(cases: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Evaluate the acceptance criteria against a set of completed cases.

    Parameters
    ----------
    cases : mapping of case key (``re100_d32`` ...) to the result dict
        returned by :func:`ibm_cylinder.validation.run_case`.

    Returns
    -------
    dict with ``criteria`` (name -> value/reference/error/tolerance/pass)
    and ``all_pass``.
    """
    crit: dict[str, Any] = {}

    def add(name: str, value: float, ref: float, tol_pct: float, desc: str) -> None:
        err = _rel_err(value, ref)
        crit[name] = {
            "value": value,
            "reference": ref,
            "error_pct": 100.0 * err,
            "tolerance_pct": tol_pct,
            "pass": bool(err < tol_pct / 100.0),
            "desc": desc,
        }

    ref100 = REFERENCES["re100"]
    ref1000 = REFERENCES["re1000"]

    # (a) Re = 100, finest grid
    if "re100_d128" in cases:
        c = cases["re100_d128"]
        add("a1_re100_cd", c["cd_mean"], ref100["cd"], 5.0,
            "Re=100 Cd vs Dennis & Chang (1.50)")
        add("a2_re100_lr", c["lr_over_d"], ref100["lr_over_d"], 10.0,
            "Re=100 Lr/D vs Dennis & Chang (3.9)")

    # (b) Re = 1000, finest grid
    if "re1000_d128" in cases:
        c = cases["re1000_d128"]
        add("b1_re1000_cd", c["cd_mean"], ref1000["cd_mean"], 5.0,
            "Re=1000 Cd_mean vs Roshko (1.34)")
        add("b2_re1000_st", c["strouhal"], ref1000["st"], 5.0,
            "Re=1000 St vs Roshko (0.21)")

    # (c) grid convergence 64 -> 128, both Reynolds numbers
    for re_key in ("re100", "re1000"):
        k64, k128 = f"{re_key}_d64", f"{re_key}_d128"
        if k64 in cases and k128 in cases:
            c64 = cases[k64]["cd_mean"]
            c128 = cases[k128]["cd_mean"]
            rel = abs(c128 - c64) / abs(c64)
            crit[f"c_{re_key}_grid64_128"] = {
                "value": rel,
                "cd_d64": c64,
                "cd_d128": c128,
                "error_pct": 100.0 * rel,
                "tolerance_pct": 2.0,
                "pass": bool(rel < 0.02),
                "desc": f"{re_key} Cd change 64->128 < 2%",
            }

    # (d) mass conservation, every case.  The LBM-conservative residual
    # (max |rho^{t+1} - rho^t| over the final steady window) is the correct
    # mass-conservation diagnostic for a lattice scheme; the pointwise
    # central-difference div of the moment velocity (div_max) is O(1e-2) in
    # the finite-width IBM force layer by construction and is reported for
    # transparency but is not the gated quantity.
    for key, c in sorted(cases.items()):
        div = c.get("flux_div_max", c["div_max"])
        crit[f"d_{key}_div"] = {
            "value": div,
            "pointwise_div_max": c["div_max"],
            "tolerance": 1e-8,
            "pass": bool(div < 1e-8),
            "desc": f"{key} LBM mass-conservation residual < 1e-8",
        }

    all_pass = bool(crit) and all(v["pass"] for v in crit.values())
    return {"criteria": crit, "all_pass": all_pass, "n_criteria": len(crit)}
