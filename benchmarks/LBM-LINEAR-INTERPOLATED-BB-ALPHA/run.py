#!/usr/bin/env python3
"""LBM-LINEAR-INTERPOLATED-BB-ALPHA — R1 benchmark driver (one-click reproduction).

Physics / benchmark
-------------------
Force-driven fully developed plane-Poiseuille flow in a channel that is periodic
in ``x`` and bounded by two straight walls placed a sub-grid distance ``delta``
from the first/last fluid node::

    H(delta) = (N - 1) + 2 * delta,     y_j = delta + (j - 1),  j = 1..N

The exact solution of the Stokes/Poiseuille problem (Bouzidi, Firdaouss &
Lallemand, *Phys. Fluids* 13 (2001) 3452; OSS ``pylbm``
``tests/test_linear_bounce_back.py::poiseuille``) is

    u(y) = g / (2 nu) * y * (H - y),      Q = g H^3 / (12 nu)

with ``g`` the body force per unit mass along ``x`` and ``nu`` the kinematic
viscosity.  The force is added *after* the collision with the isotropic weights
(``s_i = 3 w_i c_ix g``) and the reported velocity is the stored momentum minus
``F/2`` — the OSS convention.

Arms (168 = 2 resolutions x 7 deltas x 3 carriers x 4 closures)
--------------------------------------------------------------
carrier  ``bgk``    (Lambda+ = Lambda- = 3 nu)
         ``trt_c``  (Lambda+ Lambda- = 3/16, the classical half-way magic number)
         ``trt_d2`` (Lambda+ Lambda- = delta^2 / 2, the OSS exactness recipe)
closure  ``halfway`` (alpha = 2 member of the alpha family; the control)
         ``bfl``     (alpha = 2 for q<=1/2 else 1/q, no post-collision correction)
         ``bfl_par`` (BFL + post-collision correction ``K_hat = 1 - alpha_hat``)
         ``cli``     (alpha = 4/(1+2q); ``alpha_hat = 1`` so ``K_hat = 0``)

Implementation note (reuse, no re-invention)
--------------------------------------------
The time march, the channel geometry, the collision and the reference profile
come from the in-repo V5 harness
``benchmarks/cross_validation/linear_interpolated_bounce_back/xval_history/XVAL-LBM-LINEAR-INTERPOLATED-BB-ALPHA-SCHEME/verify_v5.py`` (which
imports ``Channel``/``collide``/``stream``/``reference_profile`` from
``verify_v4.py``); the wall operator is the production module
``tensorlbm.boundary.interpolated_bounce_back`` (``alpha_bfl`` / ``alpha_cli``
/ ``post_collision_correction``).  This driver only adds the sweep grid, the
reference re-verification, the comparison and the verdict.

Usage
-----
    PYTHONPATH=src python3 benchmarks/LBM-LINEAR-INTERPOLATED-BB-ALPHA/run.py \
        --N 8,16 --delta 0.125,0.25,0.375,0.5,0.625,0.75,0.875 \
        --out benchmarks/LBM-LINEAR-INTERPOLATED-BB-ALPHA/artifacts/sweep

    ... --shard 3/24 --out <dir>   # one shard of the grid (cluster fan-out)
    ... --merge --out <dir>        # merge the shards and write the verdict
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(
    0,
    str(
        REPO
        / "benchmarks"
        / "cross_validation"
        / "linear_interpolated_bounce_back"
        / "xval_history"
        / "XVAL-LBM-LINEAR-INTERPOLATED-BB-ALPHA-SCHEME"
    ),
)

import verify_v5 as v5  # noqa: E402  (V5 harness: Channel/collide/stream/reference)
from verify_v4 import Channel  # noqa: E402  (geometry)

ANCHOR = "LBM-LINEAR-INTERPOLATED-BB-ALPHA"
MISSION_ID = 31407
ROUND = 1

# ----------------------------------------------------------------------------- #
# predeclared benchmark constants (case.json is the machine-readable copy)
# ----------------------------------------------------------------------------- #
NU = 0.1  # kinematic viscosity (lattice units)
GX = 1e-5  # body force per unit mass (lattice units)
STEPS = 4000  # time-march length mandated by the case spec
STEADY_TOL = 1e-12  # max|du| < 1e-12 * u_max
CHECK_EVERY = 200  # ... evaluated over 200 steps
NX = 2  # periodic cells in x
N_WALL = 3  # solid rows on each side
WALL_VALUE = "laminus"  # OSS wall Dirichlet value: u_w = Lambda- * F

REF_EXACTNESS = 1e-10  # OSS machine-precision exactness (upper bound)
REF_OWNER = 0.15  # owner acceptance line (upper bound)
TOL_REL = 0.15  # case tolerance block

CARRIERS = {
    "bgk": "bgk",
    "trt_c": "trt_c",
    "trt_d2": "trt",  # verify_v5 "trt" == Lambda+ Lambda- = delta^2 / 2
}
CLOSURES = {
    "halfway": dict(closure="halfway", correction=False),
    "bfl": dict(closure="bfl", correction=False),
    "bfl_par": dict(closure="bfl", correction=True),
    "cli": dict(closure="cli", correction=True),  # K_hat == 0 identically
}

DEFAULT_DELTAS = "0.125,0.25,0.375,0.5,0.625,0.75,0.875"
DEFAULT_NS = "8,16"


def _sha(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def _finite(x: float) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(float(x))


def _json_safe(obj):
    """Strict-JSON sanitiser: NaN/Inf become the strings "NaN"/"Infinity"."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Infinity" if obj > 0 else "-Infinity"
    return obj


# ----------------------------------------------------------------------------- #
# step 0 — reference verification (independent re-computation, zero hand copy)
# ----------------------------------------------------------------------------- #
def verify_refs(n_list: list[int], deltas: list[float]) -> dict:
    """Recompute every reference quantity from first principles / source reads.

    Four independent routes are used for the analytic reference so that no
    number is hand-copied:

    R1 closed form  u(y) = g/(2 nu) y (H-y);
    R2 symbolic     residual of the governing ODE  u'' + g/nu = 0  with
                    u(0) = u(H) = 0  (sympy, must be exactly 0);
    R3 flux         Q = g H^3/(12 nu) vs. an independent quadrature of the
                    closed form over the *non-uniform* node grid (Simpson);
    R4 identity     u_max = g H^2/(8 nu) == max_j u(y_j).

    Plus the geometry gate (H, node positions, wall distance, SDF signs) and the
    carrier contract (Lambda+ Lambda-, effective viscosity) for every
    (N, delta, carrier) used.
    """
    import sympy as sp

    out: dict = {
        "anchor": ANCHOR,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "sources": {},
        "geometry": [],
        "reference_routes": [],
        "carrier_contract": [],
    }

    # ---- R0: read the sources the refs point to ---------------------------- #
    cache = os.environ.get("PYLBM_CACHE")
    oss = (Path(cache) if cache is not None else Path.home() / "oss-cache" / "pylbm") / (
        "tests/test_linear_bounce_back.py"
    )
    try:
        txt = oss.read_text()
    except (FileNotFoundError, PermissionError):
        if cache is not None:
            raise
        out["sources"]["oss_test"] = {
            "path": str(oss),
            "available": False,
            "fallback": "in-repo quotation: "
            "benchmarks/cross_validation/linear_interpolated_bounce_back/xval_history/XVAL-LBM-LINEAR-INTERPOLATED-BB-ALPHA-SCHEME/"
            "run_xval.py docstring + REPORT_V5.md §1",
        }
    else:
        out["sources"]["oss_test"] = {
            "path": str(oss),
            "sha256": _sha(oss),
            "claim": "parametrized schemes give the exact steady solution of a "
            "force-driven Poiseuille flow when the product of the TRT "
            "parameters is the one of the scheme",
            "recipe_lines": {
                "magic_product": "lam_m = 0.5 * delta**2 / lam_p  ->  "
                "Lambda+ Lambda- = delta^2 / 2",
                "wall_value": "m[qx] = lam_m * force  ->  u_w = Lambda- F",
                "velocity_convention": "ux = run_to_steady_state(sol, qx) - 0.5 * force",
                "tolerance": "np.testing.assert_allclose(ux, exact, rtol=0, "
                "atol=1e-12 * exact.max())",
            },
            "verified": all(
                s in txt
                for s in (
                    "lam_m = 0.5 * delta**2 / lam_p",
                    "m[qx] = lam_m * force",
                    "- 0.5 * force",
                    "atol=1e-12 * exact.max()",
                )
            ),
        }
    prereg = (
        REPO
        / "benchmarks"
        / "cross_validation"
        / "linear_interpolated_bounce_back"
        / "xval_history"
        / "XVAL-LBM-LINEAR-INTERPOLATED-BB-ALPHA-SCHEME"
        / "PREREG.md"
    )
    if prereg.is_file():
        txt = prereg.read_text()
        line = [ln for ln in txt.splitlines() if "0.15" in ln]
        out["sources"]["owner_acceptance"] = {
            "path": str(prereg),
            "sha256": _sha(prereg),
            "matched_lines": line,
            "verified": bool(line),
        }
    report_v5 = (
        REPO
        / "benchmarks"
        / "cross_validation"
        / "linear_interpolated_bounce_back"
        / "xval_history"
        / "XVAL-LBM-LINEAR-INTERPOLATED-BB-ALPHA-SCHEME"
        / "REPORT_V5.md"
    )
    if report_v5.is_file():
        out["sources"]["in_repo_history"] = {
            "path": str(report_v5),
            "sha256": _sha(report_v5),
            "note": "V1-V5 campaign: OSS machine-precision exactness not reproduced "
            "(best arm 1.6e-02); K_hat correction diverges for q<1/2.",
        }

    # ---- R1..R4 + geometry + carrier contract ------------------------------ #
    for N in n_list:
        for delta in deltas:
            H = (N - 1) + 2.0 * delta
            y = delta + np.arange(N, dtype=float)
            g = GX
            u_closed = g / (2.0 * NU) * y * (H - y)

            # R2 symbolic ODE residual + boundary conditions
            Y = sp.symbols("Y")
            u_sym = g / (2.0 * NU) * Y * (H - Y)
            ode_residual = float(sp.simplify(sp.diff(u_sym, Y, 2) + g / NU))
            bc_low = float(u_sym.subs(Y, 0))
            bc_high = float(u_sym.subs(Y, H))

            # R3 flux: closed form vs independent Simpson quadrature on the
            # non-uniform grid [0, y_1..y_N, H] with the no-slip wall values 0
            from scipy.integrate import simpson

            grid = np.concatenate(([0.0], y, [H]))
            vals = np.concatenate(([0.0], u_closed, [0.0]))
            q_simpson = float(simpson(vals, x=grid))
            q_closed = g * H**3 / (12.0 * NU)
            q_nodes = float(np.sum(u_closed))

            # R4 identity u_max
            u_max_closed = float(g * H**2 / (8.0 * NU))
            u_max_nodes = float(np.max(u_closed))

            # geometry gate (C2)
            ch = Channel(N, delta, delta, nx=NX, n_wall=N_WALL)
            geom_ok = bool(
                abs(float(ch.height) - H) < 1e-12
                and abs(float(ch.y_fluid[0]) - delta) < 1e-12
                and abs(float(ch.y_fluid[-1]) - (N - 1 + delta)) < 1e-12
                and bool((ch.sdf[ch.fluid] > 0).all())
                and bool((ch.sdf[ch.solid] < 0).all())
                and abs(float(ch.sdf[ch.rows[0], 0]) - delta) < 1e-12
            )

            out["reference_routes"].append(
                {
                    "N": N,
                    "delta": delta,
                    "H": H,
                    "g": g,
                    "nu": NU,
                    "R1_closed_form": {
                        "u_at_nodes": [float(v) for v in u_closed],
                        "y_at_nodes": [float(v) for v in y],
                    },
                    "R2_symbolic": {
                        "ode_residual_u2_plus_g_over_nu": ode_residual,
                        "bc_u(0)": bc_low,
                        "bc_u(H)": bc_high,
                        "residual_zero": ode_residual == 0.0 and bc_low == 0.0 and bc_high == 0.0,
                    },
                    "R3_flux": {
                        "Q_closed_form": q_closed,
                        "Q_simpson_independent": q_simpson,
                        "Q_discrete_node_sum": q_nodes,
                        "simpson_rel_dev": abs(q_simpson - q_closed) / q_closed,
                        "node_sum_rel_dev": abs(q_nodes - q_closed) / q_closed,
                    },
                    "R4_identity": {
                        "u_max_closed_form": u_max_closed,
                        "u_max_closed_form_at_centre": float(
                            g / (2.0 * NU) * (H / 2.0) * (H - H / 2.0)
                        ),
                        "rel_dev_closed_form": abs(
                            float(g / (2.0 * NU) * (H / 2.0) * (H - H / 2.0)) - u_max_closed
                        )
                        / u_max_closed,
                        "u_max_from_nodes": u_max_nodes,
                        "node_sampling_rel_dev": abs(u_max_nodes - u_max_closed) / u_max_closed,
                        "note": "the node grid does not contain y=H/2 in general; the "
                        "node-sampling deviation is a sampling bias, not an "
                        "inconsistency (the l2 comparison samples both sides "
                        "at the same nodes)",
                    },
                }
            )
            out["geometry"].append(
                {
                    "N": N,
                    "delta": delta,
                    "H_expected": H,
                    "H_from_channel": float(ch.height),
                    "y_first_fluid": float(ch.y_fluid[0]),
                    "y_last_fluid": float(ch.y_fluid[-1]),
                    "wall_distance_first_node": float(ch.sdf[ch.rows[0], 0]),
                    "sdf_sign_ok": bool(
                        (ch.sdf[ch.fluid] > 0).all() and (ch.sdf[ch.solid] < 0).all()
                    ),
                    "gate_ok": geom_ok,
                }
            )

            # carrier contract: Lambda+ Lambda- and the effective viscosity
            lam_plus = 3.0 * NU
            for cname in CARRIERS:
                if cname == "bgk":
                    lam_minus = 3.0 * NU
                elif cname == "trt_c":
                    lam_minus = (3.0 / 16.0) / (3.0 * NU)
                else:
                    lam_minus = (0.5 * delta**2) / (3.0 * NU)
                tau_plus = 0.5 + lam_plus
                nu_eff = (tau_plus - 0.5) / 3.0
                out["carrier_contract"].append(
                    {
                        "N": N,
                        "delta": delta,
                        "carrier": cname,
                        "Lambda_plus": lam_plus,
                        "Lambda_minus": lam_minus,
                        "Lambda_product": lam_plus * lam_minus,
                        "target_product": {
                            "bgk": lam_plus * lam_plus,
                            "trt_c": 3.0 / 16.0,
                            "trt_d2": 0.5 * delta**2,
                        }[cname],
                        "product_ok": abs(
                            lam_plus * lam_minus
                            - {
                                "bgk": lam_plus * lam_plus,
                                "trt_c": 3.0 / 16.0,
                                "trt_d2": 0.5 * delta**2,
                            }[cname]
                        )
                        < 1e-15,
                        "nu_effective": nu_eff,
                        "nu_reference": NU,
                        "nu_ok": abs(nu_eff - NU) < 1e-15,
                    }
                )

    out["all_reference_routes_consistent"] = bool(
        all(r["R2_symbolic"]["residual_zero"] for r in out["reference_routes"])
        and all(r["R3_flux"]["simpson_rel_dev"] < 1e-10 for r in out["reference_routes"])
        and all(r["R4_identity"]["rel_dev_closed_form"] < 1e-12 for r in out["reference_routes"])
        and all(g["gate_ok"] for g in out["geometry"])
        and all(c["product_ok"] and c["nu_ok"] for c in out["carrier_contract"])
    )
    return out


# ----------------------------------------------------------------------------- #
# the sweep
# ----------------------------------------------------------------------------- #
def build_arms(
    ns: list[int], deltas: list[float], carriers: list[str], closures: list[str]
) -> list[dict]:
    arms = []
    for N in ns:
        for delta in deltas:
            for carrier in carriers:
                for closure in closures:
                    arms.append(
                        dict(
                            N=N,
                            delta=delta,
                            carrier=carrier,
                            closure=closure,
                        )
                    )
    return arms


def run_arm(arm: dict, *, steps: int = STEPS, nu: float = NU, g: float = GX) -> dict:
    N = arm["N"]
    delta = arm["delta"]
    carrier = CARRIERS[arm["carrier"]]
    spec = CLOSURES[arm["closure"]]
    H = (N - 1) + 2.0 * delta
    # the harness derives g from u_max; invert that so that g is exactly the
    # mandated body force (Gx)
    u_max = g * H**2 / (8.0 * nu)
    t0 = time.time()
    r = v5.run_case(
        delta=delta,
        nu=nu,
        closure=spec["closure"],
        correction=spec["correction"],
        wall=WALL_VALUE,
        carrier=carrier,
        n_fluid=N,
        nx=NX,
        n_wall=N_WALL,
        u_max=u_max,
        max_steps=steps,
        tol=STEADY_TOL,
        check_every=CHECK_EVERY,
    )
    finite = bool(
        _finite(r["l2_rel"]) and _finite(r["max_rel"]) and all(_finite(v) for v in r["u"])
    )
    out = {
        "N": N,
        "delta": delta,
        "carrier": arm["carrier"],
        "closure": arm["closure"],
        "alpha_closure": spec["closure"],
        "post_collision_correction": bool(spec["correction"]),
        "H": H,
        "g": g,
        "nu": nu,
        "u_max_target": u_max,
        "steps": r["steps"],
        "converged": bool(r["converged"]),
        "fixed_point_drift": r["fixed_point_drift"],
        "l2_rel": r["l2_rel"],
        "max_rel": r["max_rel"],
        "rho_fluid_mean": r["rho_fluid_mean"],
        "finite": finite,
        "passes_pylbm_atol_1e-12": bool(r["passes_pylbm_atol"]),
        "passes_owner_15pct": bool(r["passes_owner_15pct"]),
        "wall_value": WALL_VALUE,
        "u": r["u"],
        "u_ref": r["u_ref"],
        "y": r["y"],
        "wall_time_s": time.time() - t0,
    }
    return out


def run_sweep(
    arms: list[dict], outdir: Path, *, steps: int = STEPS, tag: str = "partial"
) -> list[dict]:
    rows = []
    for i, arm in enumerate(arms):
        r = run_arm(arm, steps=steps)
        rows.append(r)
        print(
            f"[{i + 1}/{len(arms)}] N={r['N']:2d} d={r['delta']:.3f} "
            f"{r['carrier']:6s} {r['closure']:8s} "
            f"l2={100 * r['l2_rel']:10.4e}% max={100 * r['max_rel']:10.4e}% "
            f"drift={r['fixed_point_drift']:.2e} finite={int(r['finite'])} "
            f"steps={r['steps']} t={r['wall_time_s']:.1f}s",
            flush=True,
        )
        (outdir / f"{tag}.json").write_text(json.dumps(rows, indent=1))
    return rows


# ----------------------------------------------------------------------------- #
# comparison + verdict
# ----------------------------------------------------------------------------- #
def _max_over(
    rows: list[dict], carrier: str, closure: str
) -> tuple[float | None, list[str], float | None]:
    """(max over the sweep, diverged arms, max over the finite arms).

    A diverged (NaN/Inf) arm makes the sweep maximum infinite; the value is
    reported as ``None`` in the JSON (strict JSON has no Infinity) and the
    diverged arms are listed explicitly.
    """
    vals: list[float] = []
    finite_vals: list[float] = []
    bad: list[str] = []
    for r in rows:
        if r["carrier"] == carrier and r["closure"] == closure:
            if r["finite"] and _finite(r["l2_rel"]):
                vals.append(float(r["l2_rel"]))
                finite_vals.append(float(r["l2_rel"]))
            else:
                vals.append(float("inf"))
                bad.append(f"N={r['N']},delta={r['delta']}")
    if not vals:
        return None, bad, None
    finite_max = max(finite_vals) if finite_vals else None
    return (None if bad else max(vals)), bad, finite_max


def build_comparison(rows: list[dict]) -> dict:
    matrix: dict = {}
    for carrier in CARRIERS:
        for closure in CLOSURES:
            mx, bad, fin = _max_over(rows, carrier, closure)
            by_n: dict = {}
            for N in sorted({r["N"] for r in rows}):
                sub = [
                    r
                    for r in rows
                    if r["carrier"] == carrier and r["closure"] == closure and r["N"] == N
                ]
                vals = [float(r["l2_rel"]) if r["finite"] else float("inf") for r in sub]
                by_n[str(N)] = max(vals) if vals else None
            matrix[f"{carrier}|{closure}"] = {
                "l2_rel_max_over_delta": mx,
                "l2_rel_max_over_delta_finite_arms": fin,
                "l2_rel_max_over_delta_by_N": by_n,
                "nonfinite_arms": bad,
            }

    q1, q1_bad, q1_fin = _max_over(rows, "trt_d2", "bfl_par")
    q2, q2_bad, q2_fin = _max_over(rows, "bgk", "bfl_par")

    ref = {
        "l2_rel (BFL exactness)": {
            "value": REF_EXACTNESS,
            "unit": "relative error",
            "source": "OSS pylbm LinearBounceBack exactness claim: with "
            "Lambda+*Lambda-=delta^2/2 and post-collision correction "
            "K_hat=1-alpha_hat, the scheme is exact to machine precision",
            "locator": "pylbm/tests/test_linear_bounce_back.py::poiseuille "
            "(assert atol=1e-12*exact.max()); in-repo: "
            "benchmarks/cross_validation/linear_interpolated_bounce_back/xval_history/XVAL-LBM-LINEAR-INTERPOLATED-BB-ALPHA-SCHEME/REPORT_V5.md",
            "semantics": "upper bound (threshold), not a target value",
        },
        "l2_rel (BGK carrier)": {
            "value": REF_OWNER,
            "unit": "relative error",
            "source": "owner acceptance line: l2_rel < 0.15 for BGK carrier "
            "(carrier is the limiting factor, not the closure)",
            "locator": "benchmarks/cross_validation/linear_interpolated_bounce_back/xval_history/XVAL-LBM-LINEAR-INTERPOLATED-BB-ALPHA-SCHEME/PREREG.md",
            "semantics": "upper bound (threshold), not a target value",
        },
    }
    got = {
        "Q1_l2_rel_max_over_delta(bfl_par,trt_d2)": q1,
        "Q2_l2_rel_max_over_delta(bfl_par,bgk)": q2,
    }
    rel_error = {
        "Q1_l2_rel_max_over_delta(bfl_par,trt_d2)": (
            None if q1 is None else abs(q1 - REF_EXACTNESS) / REF_EXACTNESS
        ),
        "Q2_l2_rel_max_over_delta(bfl_par,bgk)": (
            None if q2 is None else abs(q2 - REF_OWNER) / REF_OWNER
        ),
    }
    if q1_fin is not None:
        got["Q1_l2_rel_max_over_delta_finite_arms_only"] = q1_fin
        rel_error["Q1_l2_rel_max_over_delta_finite_arms_only"] = (
            abs(q1_fin - REF_EXACTNESS) / REF_EXACTNESS
        )
    if q2_fin is not None:
        got["Q2_l2_rel_max_over_delta_finite_arms_only"] = q2_fin
    got["Q1_nonfinite_arm_count"] = len(q1_bad)
    got["Q2_nonfinite_arm_count"] = len(q2_bad)
    q1_ok = bool(q1 is not None and q1 <= REF_EXACTNESS)
    q2_ok = bool(q2 is not None and q2 <= REF_OWNER)
    verdict = "PASS" if (q1_ok and q2_ok) else "FAIL"

    failures = []
    if not q1_ok:
        failures.append(
            {
                "gate": "Q1",
                "quantity": "l2_rel_max_over_delta(bfl_par,trt_d2)",
                "got": q1,
                "finite_arms_max": q1_fin,
                "threshold": REF_EXACTNESS,
                "nonfinite_arms": q1_bad,
                "failure_mode": (
                    "divergence (non-finite profile)" if q1_bad else "accuracy deficit"
                ),
            }
        )
    if not q2_ok:
        failures.append(
            {
                "gate": "Q2",
                "quantity": "l2_rel_max_over_delta(bfl_par,bgk)",
                "got": q2,
                "finite_arms_max": q2_fin,
                "threshold": REF_OWNER,
                "nonfinite_arms": q2_bad,
                "failure_mode": (
                    "divergence (non-finite profile)" if q2_bad else "accuracy deficit"
                ),
            }
        )

    # control C1: at delta=0.5 every closure must collapse onto the same profile
    c1 = {}
    for carrier in CARRIERS:
        ref_prof = None
        worst = 0.0
        for r in rows:
            if (
                r["carrier"] == carrier
                and r["closure"] == "halfway"
                and abs(r["delta"] - 0.5) < 1e-12
                and r["N"] == 8
                and r["finite"]
            ):
                ref_prof = r["u"]
        if ref_prof is None:
            continue
        for r in rows:
            if (
                r["carrier"] == carrier
                and abs(r["delta"] - 0.5) < 1e-12
                and r["N"] == 8
                and r["finite"]
            ):
                scale = max(abs(v) for v in ref_prof) or 1.0
                d = max(abs(a - b) for a, b in zip(r["u"], ref_prof)) / scale
                worst = max(worst, d)
        c1[carrier] = worst
    c1_ok = bool(c1) and all(v <= 1e-10 for v in c1.values())

    return {
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "tolerance": {"rel_tol": TOL_REL, "quantity": "l2_rel (max over delta sweep)"},
        "per_arm_max_over_delta": matrix,
        "gate_results": {
            "Q1_oss_exactness": {
                "got": q1,
                "finite_arms_max": q1_fin,
                "threshold": REF_EXACTNESS,
                "pass": q1_ok,
                "nonfinite_arms": q1_bad,
                "note": (
                    "a diverged arm makes the sweep maximum infinite; the "
                    "value is reported as null in strict JSON"
                ),
            },
            "Q2_owner_acceptance": {
                "got": q2,
                "finite_arms_max": q2_fin,
                "threshold": REF_OWNER,
                "pass": q2_ok,
                "nonfinite_arms": q2_bad,
            },
        },
        "controls": {
            "C1_delta_half_collapse": {"max_rel_profile_diff": c1, "pass": c1_ok},
        },
        "verdict": verdict,
        "failures": failures,
    }


# ----------------------------------------------------------------------------- #
# figures
# ----------------------------------------------------------------------------- #
def make_figures(rows: list[dict], outdir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    paths = []

    # fig 1: velocity profiles (numerical vs analytic) at N=8
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6), sharey=True)
    for ax, delta in zip(axes, (0.25, 0.5, 0.75)):
        for carrier, color in (("bgk", "#888888"), ("trt_c", "#2ca02c"), ("trt_d2", "#1f77b4")):
            sel = [
                r
                for r in rows
                if r["N"] == 8
                and abs(r["delta"] - delta) < 1e-12
                and r["carrier"] == carrier
                and r["closure"] == "bfl_par"
                and r["finite"]
            ]
            for r in sel:
                ax.plot(
                    r["y"],
                    r["u"],
                    "o-",
                    ms=3,
                    color=color,
                    label=f"{carrier} bfl_par" if delta == 0.25 else None,
                )
        ref = [
            r
            for r in rows
            if r["N"] == 8
            and abs(r["delta"] - delta) < 1e-12
            and r["closure"] == "halfway"
            and r["carrier"] == "bgk"
        ]
        if ref:
            ax.plot(
                ref[0]["y"],
                ref[0]["u_ref"],
                "k--",
                lw=1.2,
                label="analytic" if delta == 0.25 else None,
            )
        ax.set_title(rf"$\delta={delta}$, N=8")
        ax.set_xlabel("y")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("u_x")
    axes[0].legend(fontsize=7, loc="lower center")
    fig.suptitle("Plane Poiseuille: numerical vs analytic profile (bfl_par closure)")
    fig.tight_layout()
    p = outdir / "fig_profiles.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    paths.append(str(p))

    # fig 2: l2_rel vs delta for every carrier x closure
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    styles = {
        "halfway": ("s", "#888888"),
        "bfl": ("o", "#1f77b4"),
        "bfl_par": ("^", "#d62728"),
        "cli": ("v", "#2ca02c"),
    }
    for carrier in CARRIERS:
        for closure in CLOSURES:
            xs, ys = [], []
            bad_x = []
            for delta in sorted({r["delta"] for r in rows}):
                sel = [
                    r
                    for r in rows
                    if r["N"] == 8
                    and abs(r["delta"] - delta) < 1e-12
                    and r["carrier"] == carrier
                    and r["closure"] == closure
                ]
                if not sel:
                    continue
                r = sel[0]
                if r["finite"]:
                    xs.append(delta)
                    ys.append(r["l2_rel"])
                else:
                    bad_x.append(delta)
            mk, color = styles[closure]
            ax.plot(xs, ys, mk + "-", color=color, ms=4, lw=1.0, label=f"{carrier}/{closure}")
            if bad_x:
                ax.plot(
                    bad_x,
                    [1e-12] * len(bad_x),
                    "rx",
                    ms=9,
                    mew=2,
                    label="diverged (NaN)" if not bad_x else None,
                )
    ax.axhline(REF_OWNER, color="k", ls="--", lw=1.0, label="owner line 0.15")
    ax.axhline(REF_EXACTNESS, color="r", ls=":", lw=1.0, label="OSS exactness 1e-10")
    ax.text(
        0.02,
        0.02,
        "x = diverged arm (NaN, plotted at the axis floor)",
        transform=ax.transAxes,
        fontsize=6,
        color="r",
    )
    ax.set_yscale("log")
    ax.set_xlabel(r"$\delta$")
    ax.set_ylabel(r"$l2_{rel}$")
    ax.set_title("l2_rel vs wall offset (N=8): carrier x closure")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    p = outdir / "fig_sweep_l2.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    paths.append(str(p))

    # fig 3: convergence drift vs measured error (separation of the two)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for carrier in CARRIERS:
        sel = [
            r
            for r in rows
            if r["carrier"] == carrier and r["closure"] == "bfl_par" and r["N"] == 8 and r["finite"]
        ]
        ax.plot(
            [r["delta"] for r in sel],
            [r["fixed_point_drift"] for r in sel],
            "o-",
            ms=4,
            label=f"{carrier}: drift",
        )
        ax.plot(
            [r["delta"] for r in sel],
            [r["l2_rel"] for r in sel],
            "x--",
            ms=4,
            label=f"{carrier}: l2_rel",
        )
    ax.set_yscale("log")
    ax.set_xlabel(r"$\delta$")
    ax.set_ylabel("relative quantity")
    ax.set_title("Residual drift vs profile error (N=8, bfl_par)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    p = outdir / "fig_drift_vs_error.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    paths.append(str(p))
    return paths


# ----------------------------------------------------------------------------- #
# main
# ----------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--N", default=DEFAULT_NS, help="fluid rows, e.g. 8,16")
    ap.add_argument("--delta", default=DEFAULT_DELTAS, help="wall offsets")
    ap.add_argument("--carrier", default=",".join(CARRIERS))
    ap.add_argument("--closure", default=",".join(CLOSURES))
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--out", default=str(HERE / "artifacts" / "sweep"))
    ap.add_argument("--shard", default=None, help="i/n shard of the arm grid")
    ap.add_argument("--merge", action="store_true", help="merge shards, write verdict")
    ap.add_argument(
        "--refs-only", action="store_true", help="only (re)compute the reference verification block"
    )
    ap.add_argument("--verdict", default=str(HERE / "verdict.json"))
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)

    ns = [int(x) for x in args.N.split(",") if x.strip()]
    deltas = [float(x) for x in args.delta.split(",") if x.strip()]
    carriers = [x for x in args.carrier.split(",") if x.strip()]
    closures = [x for x in args.closure.split(",") if x.strip()]
    for c in carriers:
        if c not in CARRIERS:
            ap.error(f"unknown carrier {c}")
    for c in closures:
        if c not in CLOSURES:
            ap.error(f"unknown closure {c}")

    out = Path(args.out)
    outdir = out if not out.suffix else out.parent
    outdir.mkdir(parents=True, exist_ok=True)

    if args.merge:
        rows = merge_shards(outdir)
        finish(rows, outdir, args, deltas, ns)
        return 0

    if args.refs_only:
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "reference_recompute.json").write_text(
            json.dumps(verify_refs(ns, deltas), indent=1)
        )
        print(f"wrote {outdir / 'reference_recompute.json'}")
        return 0

    # reference verification (independent, zero hand copy); skipped inside
    # shards to avoid concurrent writes to the same file
    ref_path = outdir / "reference_recompute.json"
    if not args.shard and not ref_path.exists():
        ref_path.write_text(json.dumps(verify_refs(ns, deltas), indent=1))
        print(f"wrote {ref_path}")

    arms = build_arms(ns, deltas, carriers, closures)
    shard_id = str(os.getpid())
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        # shard index convention: the cluster launcher numbers shards 1..n,
        # the driver is 0-based; accept both by rotating on (i-1) % n
        arms = [a for k, a in enumerate(arms) if k % n == (i - 1) % n]
        shard_id = f"{i:03d}of{n:03d}"
        print(f"shard {i}/{n}: {len(arms)} arms")
    rows = run_sweep(
        arms, outdir, steps=args.steps, tag=f"partial_{shard_id}" if args.shard else "partial"
    )
    shard_file = outdir / f"shard_{shard_id}.json"
    shard_file.write_text(json.dumps({"rows": rows}, indent=1))
    print(f"wrote {shard_file}")

    if not args.shard:
        finish(rows, outdir, args, deltas, ns)
    return 0


def merge_shards(outdir: Path) -> list[dict]:
    rows: list[dict] = []
    seen = set()
    for p in sorted(outdir.glob("shard_*.json")):
        payload = json.loads(p.read_text())
        for r in payload["rows"]:
            key = (r["N"], r["delta"], r["carrier"], r["closure"])
            if key in seen:
                continue
            seen.add(key)
            rows.append(r)
    rows.sort(key=lambda r: (r["N"], r["delta"], r["carrier"], r["closure"]))
    if not rows:
        raise SystemExit(f"no shard_*.json found under {outdir}")
    return rows


def finish(rows: list[dict], outdir: Path, args, deltas: list[float], ns: list[int]) -> None:
    ref_path = outdir / "reference_recompute.json"
    if not ref_path.exists():
        ref_path.write_text(json.dumps(verify_refs(ns, deltas), indent=1))
        print(f"wrote {ref_path}")
    results = {
        "anchor": ANCHOR,
        "mission_id": MISSION_ID,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "torch": __import__("torch").__version__,
        "setup": {
            "nu": NU,
            "g": GX,
            "steps": args.steps,
            "steady_criterion": f"max|du| < {STEADY_TOL}*u_max over {CHECK_EVERY} steps",
            "nx": NX,
            "n_wall": N_WALL,
            "wall_value": WALL_VALUE,
            "deltas": deltas,
            "n_fluid": ns,
            "carriers": list(CARRIERS),
            "closures": list(CLOSURES),
            "harness": "benchmarks/cross_validation/linear_interpolated_bounce_back/xval_history/XVAL-LBM-LINEAR-INTERPOLATED-BB-ALPHA-SCHEME/verify_v5.py::run_case",
            "operator": "tensorlbm.boundary.interpolated_bounce_back",
        },
        "cases": rows,
    }
    (outdir / "results.json").write_text(json.dumps(_json_safe(results), indent=1, allow_nan=False))

    hdr = (
        "N,delta,carrier,closure,alpha_closure,correction,H,g,l2_rel,max_rel,"
        "drift,rho_fluid_mean,finite,converged,steps,wall_time_s"
    )
    lines = [hdr]
    for r in rows:
        lines.append(
            f"{r['N']},{r['delta']:.4f},{r['carrier']},{r['closure']},{r['alpha_closure']},"
            f"{int(r['post_collision_correction'])},{r['H']:.4f},{r['g']:.6e},"
            f"{r['l2_rel']:.6e},{r['max_rel']:.6e},{r['fixed_point_drift']:.6e},"
            f"{r['rho_fluid_mean']:.6f},{int(r['finite'])},{int(r['converged'])},"
            f"{r['steps']},{r['wall_time_s']:.1f}"
        )
    (outdir / "table.csv").write_text("\n".join(lines) + "\n")

    comparison = build_comparison(rows)
    (outdir / "comparison.json").write_text(
        json.dumps(_json_safe(comparison), indent=1, allow_nan=False)
    )

    figures: list[str] = []
    if not args.no_figures:
        figures = make_figures(rows, outdir / "figures")
        print("figures:", figures)

    verdict = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": comparison["verdict"],
        "ref": comparison["ref"],
        "got": comparison["got"],
        "rel_error": comparison["rel_error"],
        "tolerance": comparison["tolerance"],
        "repro_cmd": (
            "PYTHONPATH=src python3 benchmarks/LBM-LINEAR-INTERPOLATED-BB-ALPHA/run.py "
            "--N 8,16 --delta 0.125,0.25,0.375,0.5,0.625,0.75,0.875 "
            f"--out {outdir}"
        ),
        "artifacts": [
            str(outdir / "results.json"),
            str(outdir / "table.csv"),
            str(outdir / "comparison.json"),
            str(outdir / "reference_recompute.json"),
        ]
        + figures,
        "notes": NOTES,
    }
    Path(args.verdict).write_text(json.dumps(_json_safe(verdict), indent=1, allow_nan=False))
    print(json.dumps({k: verdict[k] for k in ("verdict", "got", "rel_error")}, indent=1))
    print(f"wrote {args.verdict}")


NOTES = (
    "Ref semantics: both refs are UPPER BOUNDS (thresholds) taken from their "
    "sources — the OSS assertion is atol=1e-12*max(exact) on the profile "
    "(pylbm/tests/test_linear_bounce_back.py::poiseuille) and the owner line is "
    "'l2_rel < 0.15' (in-repo PREREG.md). The rel_error field follows the "
    "mission template literally (|got-ref|/ref) but the pass/fail gate is "
    "'got <= ref' because a threshold is not a target value. "
    "Q1 = max over the delta sweep of l2_rel for the OSS recipe "
    "(closure=bfl_par, carrier=trt_d2, Lambda+Lambda-=delta^2/2); "
    "Q2 = the same closure on the BGK carrier (owner acceptance line). "
    "A non-finite profile (NaN/Inf) is counted as an infinite error and is "
    "reported as failure_mode=divergence."
)


if __name__ == "__main__":
    raise SystemExit(main())
