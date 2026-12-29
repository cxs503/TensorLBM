#!/usr/bin/env python3
"""X12: C_T sensitivity to geometry / inflow parameters (finite-difference + analytic).

Lane X12 of the SUBOFF accuracy campaign (shared protocol, 2026-12-29).

Two parts, both container-runnable:

  A. Analytic / geometric (exact, verifiable):
     - C_T = F / (0.5 rho U^2 S)  ->  normalization elasticities
       (dC_T/C_T) / (dS/S) = -1,  (dC_T/C_T) / (dU/U) = -2,
       (dC_T/C_T) / (dL/L) = -2  (S ~ L^2 at fixed shape).
     - Finite-difference sensitivity of the analytic wetted area S to the
       SuboffConfig geometry axes (r_over_l, l_over_d_mult, nose_len_mult,
       stern_len_mult), central differences on suboff_analytic_wetted_area.

  B. Flow diagnostic (micro-smoke, NOT stationary):
     - Small-lattice LBM force response (suboff_fast_cpu) to u_in / re / eps
       / geometry perturbations at a fixed step count.  The force is still in
       its start-up transient at this scale, so the flow rows are reported as
       "not stationary" (protocol §4) and are only a sign / rough-magnitude
       diagnostic, never a valid C_T.

Output: JSON with the elasticity table and the ranking ("which parameter is
most worth optimizing"), written to the path given by --out.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tensorlbm.suboff_cad import SuboffConfig, suboff_analytic_wetted_area  # noqa: E402

# --------------------------------------------------------------------------- #
# Part A: analytic / geometric
# --------------------------------------------------------------------------- #


def normalization_elasticities() -> dict:
    """Analytic elasticities of C_T = F / (0.5 rho U^2 S) to its factors.

    Returns the exact partial elasticities (holding the other factors fixed):
      S : -1   (a 1% error in the wetted area -> -1% in C_T)
      U : -2   (a 1% error in the inflow speed -> -2% in C_T)
      L : -2   (S ~ L^2 at fixed shape, so a 1% length error -> -2% in C_T)
    """
    return {
        "S": -1.0,
        "U": -2.0,
        "L": -2.0,
        "derivation": "C_T = F / (0.5 rho U^2 S); dC_T/C_T = -dS/S - 2 dU/U; S ~ L^2 at fixed shape",
    }


def geometric_sensitivity(
    length: float = 240.0,
    h_rel: float = 1e-3,
    samples: int = 200409,
) -> dict:
    """Central-difference elasticity of the analytic wetted area S to geometry axes.

    ``elasticity_theta = (dS/S) / (dtheta/theta)`` for each SuboffConfig axis.
    """
    base = SuboffConfig()
    S0 = suboff_analytic_wetted_area(length, config=base, samples=samples)
    axes = {
        "r_over_l": lambda c: c.r_over_l,
        "l_over_d_mult": lambda c: c.l_over_d_mult,
        "nose_len_mult": lambda c: c.nose_len_mult,
        "stern_len_mult": lambda c: c.stern_len_mult,
    }
    out: dict[str, float] = {}
    for name, getter in axes.items():
        v0 = getter(base)
        c_hi = SuboffConfig(**{name: v0 * (1.0 + h_rel)})
        c_lo = SuboffConfig(**{name: v0 * (1.0 - h_rel)})
        S_hi = suboff_analytic_wetted_area(length, config=c_hi, samples=samples)
        S_lo = suboff_analytic_wetted_area(length, config=c_lo, samples=samples)
        out[name] = float((S_hi - S_lo) / (2.0 * h_rel * S0))
    return {
        "length_lu": length,
        "h_rel": h_rel,
        "S0": S0,
        "S_over_L2": S0 / (length * length),
        "elasticity": out,
    }


# --------------------------------------------------------------------------- #
# Part B: flow diagnostic (micro-smoke)
# --------------------------------------------------------------------------- #


def _ct_from_fx(fx: float, u_in: float, rho0: float, S: float) -> float:
    """C_T = fx / (0.5 rho0 u_in^2 S), analytic-wetted-area normalization."""
    return fx / (0.5 * rho0 * u_in * u_in * S)


def flow_sensitivity(
    L: float = 12.0,
    steps: int = 400,
    re: float = 1000.0,
    u_in: float = 0.06,
    eps: float = 0.5,
    rho0: float = 1.0,
    log_every: int = 25,
    perturbations: dict | None = None,
) -> dict:
    """Micro-smoke LBM force response to inflow / geometry perturbations.

    Each row is a ``suboff_fast_cpu`` run at the same step count; the force is
    taken as ``fx_mean_tail`` (mean of the last 10% of the logged history).
    The rows are explicitly NOT stationary (start-up transient), so the
    elasticities are a diagnostic only.
    """
    from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast

    if perturbations is None:
        perturbations = {
            "u_in_p1pct": {"u_in": u_in * 1.01},
            "re_p10pct": {"re": re * 1.10},
            "eps_m20pct": {"eps": eps * 0.80},
            "r_over_l_p1pct": {"mults": {"r_over_l": SuboffConfig().r_over_l * 1.01}},
            "l_over_d_p1pct": {"mults": {"l_over_d_mult": 1.01}},
            "nose_len_p1pct": {"mults": {"nose_len_mult": 1.01}},
            "stern_len_p1pct": {"mults": {"stern_len_mult": 1.01}},
        }

    def _run(tag: str, **over) -> dict:
        kw = dict(L=L, steps=steps, re=re, u_in=u_in, eps=eps, rho0=rho0, P=1, log_every=log_every)
        kw.update(over)
        cfg = SuboffFastConfig(**kw)
        rec = run_suboff_fast(cfg)
        if "error" in rec:
            return {"tag": tag, "error": rec["error"]}
        return rec

    base = _run("base")
    if "error" in base:
        return {"error": base["error"]}
    fx0 = float(base["fx_mean_tail"])
    # analytic wetted area for the base geometry (lattice units)
    S0 = suboff_analytic_wetted_area(L, config=SuboffConfig())
    ct0 = _ct_from_fx(fx0, u_in, rho0, S0)

    rows: list[dict] = []
    for tag, over in perturbations.items():
        rec = _run(tag, **over)
        if "error" in rec:
            rows.append({"tag": tag, "error": rec["error"]})
            continue
        fx1 = float(rec["fx_mean_tail"])
        # S for the perturbed geometry (only r_over_l / hull-form axes move it)
        cfg_pert = SuboffConfig(**over.get("mults", {}))
        S1 = suboff_analytic_wetted_area(L, config=cfg_pert)
        u1 = over.get("u_in", u_in)
        ct1 = _ct_from_fx(fx1, u1, rho0, S1)
        # relative parameter change
        if "u_in" in over:
            dparam_rel = (u1 - u_in) / u_in
        elif "re" in over:
            dparam_rel = (over["re"] - re) / re
        elif "eps" in over:
            dparam_rel = (over["eps"] - eps) / eps
        else:
            # geometry axis: use the first mult key
            key = next(iter(over["mults"]))
            v0 = getattr(SuboffConfig(), key)
            dparam_rel = (over["mults"][key] - v0) / v0
        rows.append(
            {
                "tag": tag,
                "param": tag,
                "dparam_rel": dparam_rel,
                "fx0": fx0,
                "fx1": fx1,
                "dF_rel": (fx1 - fx0) / fx0,
                "ct0": ct0,
                "ct1": ct1,
                "dCt_rel": (ct1 - ct0) / ct0,
                "elasticity": (ct1 - ct0) / ct0 / dparam_rel if dparam_rel else None,
                "stationary": "not_stationary",
                "note": "micro-smoke start-up transient; diagnostic only, not a valid C_T",
            }
        )
    return {
        "L": L,
        "steps": steps,
        "re": re,
        "u_in": u_in,
        "eps": eps,
        "S0": S0,
        "ct0": ct0,
        "rows": rows,
    }


# --------------------------------------------------------------------------- #
# Part C: ranking
# --------------------------------------------------------------------------- #


def rank_table(geo: dict, flow: dict | None = None) -> dict:
    """Rank 'which parameter is most worth optimizing' by |elasticity| x uncertainty.

    Typical current uncertainties (from the shared blackboard / SP0):
      S        : 0.08%  (analytic vs experimental wetted area, SP0)
      r_over_l : 1%     (geometry input tolerance)
      u_in     : 1%     (inflow speed setting)
      re       : 10%    (Reynolds-number setting)
      eps      : 20%    (wall-model band width; H2 shows a 19x C_T swing over
                         the 1e-3 -> 5e-4 viscosity-floor range)
    """
    el = geo["elasticity"]
    rows = [
        {"param": "S (wetted area)", "elasticity": -1.0, "uncertainty": 0.0008,
         "ct_impact_pct": 0.08, "source": "analytic (exact)"},
        {"param": "r_over_l", "elasticity": el["r_over_l"], "uncertainty": 0.01,
         "ct_impact_pct": abs(el["r_over_l"]) * 1.0, "source": "geometric FD"},
        {"param": "l_over_d_mult", "elasticity": el["l_over_d_mult"], "uncertainty": 0.01,
         "ct_impact_pct": abs(el["l_over_d_mult"]) * 1.0, "source": "geometric FD"},
        {"param": "nose_len_mult", "elasticity": el["nose_len_mult"], "uncertainty": 0.01,
         "ct_impact_pct": abs(el["nose_len_mult"]) * 1.0, "source": "geometric FD"},
        {"param": "stern_len_mult", "elasticity": el["stern_len_mult"], "uncertainty": 0.01,
         "ct_impact_pct": abs(el["stern_len_mult"]) * 1.0, "source": "geometric FD"},
        {"param": "u_in (inflow)", "elasticity": -2.0, "uncertainty": 0.01,
         "ct_impact_pct": 2.0, "source": "analytic (exact)"},
    ]
    if flow is not None:
        for r in flow.get("rows", []):
            if "error" in r or r.get("elasticity") is None:
                continue
            rows.append(
                {
                    "param": r["param"],
                    "elasticity": r["elasticity"],
                    "uncertainty": abs(r["dparam_rel"]),
                    "ct_impact_pct": abs(r["elasticity"]) * abs(r["dparam_rel"]) * 100.0,
                    "source": "flow micro-smoke (not stationary)",
                }
            )
    rows.sort(key=lambda r: r["ct_impact_pct"], reverse=True)
    return {"ranking": rows}


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="", help="JSON output path (default: stdout)")
    ap.add_argument("--geo-length", type=float, default=240.0)
    ap.add_argument("--flow-L", type=float, default=12.0)
    ap.add_argument("--flow-steps", type=int, default=400)
    ap.add_argument("--no-flow", action="store_true", help="skip the LBM micro-smoke part")
    ap.add_argument("--check", action="store_true", help="assert the key invariants and exit")
    a = ap.parse_args(argv)

    t0 = time.time()
    norm = normalization_elasticities()
    geo = geometric_sensitivity(length=a.geo_length)
    if a.check:
        el = geo["elasticity"]
        ok = (
            abs(el["r_over_l"] - 1.0206) < 1e-3
            and abs(el["l_over_d_mult"]) < 1e-6
            and abs(el["nose_len_mult"]) < 1e-6
            and abs(el["stern_len_mult"]) < 1e-6
            and norm["S"] == -1.0
            and norm["U"] == -2.0
            and norm["L"] == -2.0
        )
        print("CHECK %s" % ("PASS" if ok else "FAIL"))
        print("  r_over_l=%.6f l_over_d=%.2e nose=%.2e stern=%.2e" % (
            el["r_over_l"], el["l_over_d_mult"], el["nose_len_mult"], el["stern_len_mult"]))
        return 0 if ok else 1
    flow = None if a.no_flow else flow_sensitivity(L=a.flow_L, steps=a.flow_steps)
    rank = rank_table(geo, flow)
    result = {
        "schema": "suboff-acc/x12-sensitivity/v1",
        "lane": "X12",
        "task_key": "theme-suboff-1229-1538-43",
        "normalization_elasticities": norm,
        "geometric_sensitivity": geo,
        "flow_diagnostic": flow,
        "ranking": rank,
        "wall_s": round(time.time() - t0, 1),
    }
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
        print("WROTE %s" % a.out)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
