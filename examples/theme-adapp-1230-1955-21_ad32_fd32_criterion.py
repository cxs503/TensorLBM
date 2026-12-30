#!/usr/bin/env python3
"""AD32 vs FD32 universality and FP32 finite-difference reliability criterion.

This is the residual closure of the AD_APP T04 theme question:
*is "AD32 != FD32 under FP32" universal, and what is the criterion?*

The parent harness (``theme-adapp-1230-1152-55_ad_fd_harness.py``) computes the
raw AD32 / FD32 / FD64 numbers for five D3Q19 differentiable collision paths but
treats FD32 only as a noise diagnostic and never (a) answers the universality
question, (b) derives a quantitative reliability criterion, or (c) builds a
fail-closed gate around it.  This module closes that gap.

Unified interface (three gradient estimators, one loss, five paths, two dtypes):

* ``fd64``  -- centred finite difference in float64 on the same discrete state
  (the ground-truth reference);
* ``fd32``  -- centred finite difference in float32 (the estimator under test);
* ``AD32``  -- reverse-mode autograd in float32 (the production gradient).

For each of the five paths at 4x4x4 (10 cases total with float64/float32) we
report, for both the state gradient ``f`` (1216 components) and the scalar
relaxation gradient ``tau``:

* ``|AD32 - FD64|``  -- is the production gradient correct?
* ``|FD32 - FD64|``  -- is the FP32 finite difference reliable?
* ``R = |grad| / noise_floor``  -- the reliability ratio, where
  ``noise_floor = eps32 * S / (2h)`` and ``S = sum(|f_col * probe|)`` is the
  sum of absolute loss terms (the first-principles FD subtraction floor).

The criterion (a *sufficient* condition for FD32 reliability)::

    FD32 is reliable  <=>  R >= C,   C = 16.

The gate is fail-closed:

1. AD32 must agree with FD64 for **every** component (f and tau):
   ``|AD32 - FD64| <= atol + rtol*|FD64|`` with ``rtol = 1e-3``.  This is the
   primary check and is always enforced; it proves the production gradient is
   correct and that any AD32 != FD32 discrepancy is sourced in FD32, not AD32.
2. For every component the criterion marks **reliable** (``R >= C``), FD32 must
   also agree with FD64: ``|FD32 - FD64| <= atol32 + rtol*|FD64|`` with
   ``atol32 = noise_floor``.  If any "reliable" component violates this, the
   criterion is wrong and the gate fails.
3. Components the criterion marks **unreliable** (``R < C``) are not required to
   agree (FD32 may be wrong there); their FD32 error is reported as a diagnostic.

Run from the repository root::

    PYTHONPATH=src python3 examples/theme-adapp-1230-1955-21_ad32_fd32_criterion.py
    PYTHONPATH=src python3 examples/theme-adapp-1230-1955-21_ad32_fd32_criterion.py --check

``--check`` uses a 3x3x3 box and validates the complete bundle in memory.  The
default run uses a 4x4x4 box and writes
``docs/theme-adapp-1230-1955-21/results.json``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import torch

# Import the parent T04 harness as a module (read-only reuse of its state
# generator, path registry, loss, and FD/AD primitives).
_PARENT = Path(__file__).resolve().parent / "theme-adapp-1230-1152-55_ad_fd_harness.py"
_spec = importlib.util.spec_from_file_location("ad_fd_harness_parent", _PARENT)
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)

TASK_KEY = "theme-adapp-1230-1955-21"
SEED = P.SEED
TAU = P.TAU
PATHS = P.PATHS
DTYPES = P.DTYPES

# The reliability criterion: FD32 is reliable iff R >= C.
C_SAFETY = 16.0
# Tolerance for the "reliable" agreement checks (predeclared).
RTOL = 1e-3
# FD step for the FP32 finite difference (matches the parent harness).
H32 = P.FD_STEPS["float32"]
# FD reference step for the FP64 ground truth (matches the parent harness).
H64 = P.FD_REFERENCE_STEP

EPS32 = float(torch.finfo(torch.float32).eps)
EPS64 = float(torch.finfo(torch.float64).eps)


def _loss_terms_abs(fn, f, probe, tau):
    """S = sum(|f_col * probe|): the sum of absolute loss terms."""
    fcol = fn(f, tau)
    return float((fcol * probe).abs().sum())


def run_case(path_id: str, dtype_name: str, grid) -> dict:
    """Compute the unified three-estimator comparison for one path x dtype."""
    dtype = torch.float64 if dtype_name == "float64" else torch.float32
    f0, probe = P.make_state(grid, dtype)
    fn = P.path_fn(path_id)

    # Ground-truth state in float64 (the same discrete state, cast up).
    f64 = f0.to(torch.float64)
    probe64 = probe.to(torch.float64)

    # Loss magnitude and sum of absolute loss terms (float64, ground truth).
    L64 = P.loss_value(fn, f64, TAU, probe64)
    S64 = _loss_terms_abs(fn, f64, probe64, TAU)

    # AD32: the production gradient (autograd in the case dtype).
    g_f_ad, g_t_ad = P.ad_gradients(fn, f0, probe, TAU, dtype)

    # FD64: the ground-truth reference (float64 centred FD on the cast state).
    g_f_ref = P.fd_gradient_f(fn, f64, probe64, H64, TAU)
    tau_ref = P.fd_tau_reference(fn, f64, probe64, TAU, H64)
    g_t_ref = torch.tensor(tau_ref["richardson"], dtype=torch.float64)

    # FD32: the estimator under test (float32 centred FD, same dtype as AD32).
    if dtype_name == "float32":
        g_f_32 = P.fd_gradient_f(fn, f0, probe, H32, TAU)
        tau_32 = P.fd_tau_reference(fn, f0, probe, TAU, H32)
        g_t_32 = torch.tensor(tau_32["richardson"], dtype=torch.float64)
        # Noise floor for the FP32 FD subtraction: eps32 * S / (2h).
        # S is evaluated in float64 on the ground-truth state (the float32
        # state cast up), so the floor is not contaminated by float32 rounding.
        noise_floor = EPS32 * S64 / (2.0 * H32)
        has_fd32 = True
    else:
        g_f_32 = None
        g_t_32 = None
        noise_floor = float("nan")
        has_fd32 = False

    # --- State gradient (f): per-component reliability ratio and errors. ---
    # R per component: |FD64 component| / noise_floor.
    if has_fd32:
        R_f = g_f_ref.abs() / noise_floor
        n_reliable_f = int((R_f >= C_SAFETY).sum())
        n_unreliable_f = int(g_f_ref.numel()) - n_reliable_f
        # AD32 vs FD64 (primary check, all components).
        ad32_fd64_f = P.max_rel(g_f_ad.to(torch.float64), g_f_ref)
        # FD32 vs FD64 on the "reliable" subset only (criterion check).
        mask_rel = R_f >= C_SAFETY
        if int(mask_rel.sum()) > 0:
            fd32_fd64_f_rel = P.max_rel(
                g_f_32.to(torch.float64)[mask_rel], g_f_ref[mask_rel]
            )
        else:
            fd32_fd64_f_rel = 0.0
        # FD32 vs FD64 on the "unreliable" subset (diagnostic only).
        mask_unrel = R_f < C_SAFETY
        if int(mask_unrel.sum()) > 0:
            fd32_fd64_f_unrel = P.max_rel(
                g_f_32.to(torch.float64)[mask_unrel], g_f_ref[mask_unrel]
            )
        else:
            fd32_fd64_f_unrel = float("nan")
        # AD32 vs FD32 (the universality question, all components).
        ad32_fd32_f = P.max_rel(g_f_ad.to(torch.float64), g_f_32.to(torch.float64))
    else:
        R_f = None
        n_reliable_f = 0
        n_unreliable_f = 0
        ad32_fd64_f = P.max_rel(g_f_ad.to(torch.float64), g_f_ref)
        fd32_fd64_f_rel = float("nan")
        fd32_fd64_f_unrel = float("nan")
        ad32_fd32_f = float("nan")

    # --- Scalar tau gradient. ---
    if has_fd32:
        R_t = abs(float(g_t_ref)) / noise_floor
        tau_reliable = bool(R_t >= C_SAFETY)
        ad32_fd64_t = abs(float(g_t_ad) - float(g_t_ref)) / (
            abs(float(g_t_ref)) if abs(float(g_t_ref)) > 0 else float("inf")
        )
        fd32_fd64_t = abs(float(g_t_32) - float(g_t_ref)) / (
            abs(float(g_t_ref)) if abs(float(g_t_ref)) > 0 else float("inf")
        )
        ad32_fd32_t = abs(float(g_t_ad) - float(g_t_32)) / (
            abs(float(g_t_ref)) if abs(float(g_t_ref)) > 0 else float("inf")
        )
    else:
        R_t = float("nan")
        tau_reliable = False
        ad32_fd64_t = abs(float(g_t_ad) - float(g_t_ref)) / (
            abs(float(g_t_ref)) if abs(float(g_t_ref)) > 0 else float("inf")
        )
        fd32_fd64_t = float("nan")
        ad32_fd32_t = float("nan")

    return {
        "path": path_id,
        "dtype": dtype_name,
        "grid": list(grid),
        "c_safety": C_SAFETY,
        "rtol": RTOL,
        "h32": H32,
        "h64": H64,
        "loss_abs": abs(L64),
        "loss_terms_abs_sum": S64,
        "noise_floor": noise_floor,
        "has_fd32": has_fd32,
        "grad_f": {
            "n_components": int(g_f_ref.numel()),
            "n_reliable": n_reliable_f,
            "n_unreliable": n_unreliable_f,
            "ad32_fd64_max_rel": ad32_fd64_f,
            "fd32_fd64_reliable_max_rel": fd32_fd64_f_rel,
            "fd32_fd64_unreliable_max_rel": fd32_fd64_f_unrel,
            "ad32_fd32_max_rel": ad32_fd32_f,
        },
        "grad_tau": {
            "R": R_t,
            "reliable": tau_reliable,
            "ad32_fd64_rel": ad32_fd64_t,
            "fd32_fd64_rel": fd32_fd64_t,
            "ad32_fd32_rel": ad32_fd32_t,
            "ad32_abs": abs(float(g_t_ad)),
            "fd32_abs": abs(float(g_t_32)) if has_fd32 else float("nan"),
            "fd64_abs": abs(float(g_t_ref)),
        },
    }


def validate_case(case: dict) -> list[str]:
    """Fail-closed gate for one case.  Returns a list of violation strings
    (empty list == pass)."""
    v: list[str] = []
    pid, dt = case["path"], case["dtype"]
    gf, gt = case["grad_f"], case["grad_tau"]

    # Check 1 (always): AD32 agrees with FD64 for every component.
    if not (gf["ad32_fd64_max_rel"] <= RTOL):
        v.append(
            f"{pid}/{dt}: grad_f AD32 vs FD64 rel {gf['ad32_fd64_max_rel']:.3e} > {RTOL:.1e}"
        )
    if not (gt["ad32_fd64_rel"] <= RTOL):
        v.append(
            f"{pid}/{dt}: grad_tau AD32 vs FD64 rel {gt['ad32_fd64_rel']:.3e} > {RTOL:.1e}"
        )

    if case["has_fd32"]:
        # Check 2: every "reliable" f component (R >= C) has FD32 agreeing
        # with FD64 within rtol.
        if gf["n_reliable"] > 0:
            if not (gf["fd32_fd64_reliable_max_rel"] <= RTOL):
                v.append(
                    f"{pid}/{dt}: grad_f FD32 vs FD64 on reliable subset "
                    f"{gf['fd32_fd64_reliable_max_rel']:.3e} > {RTOL:.1e} "
                    f"(criterion false-positive)"
                )
        # Check 2 (tau): if the criterion marks tau "reliable", FD32 must agree.
        if gt["reliable"]:
            if not (gt["fd32_fd64_rel"] <= RTOL):
                v.append(
                    f"{pid}/{dt}: grad_tau FD32 vs FD64 rel {gt['fd32_fd64_rel']:.3e} "
                    f"> {RTOL:.1e} (criterion false-positive)"
                )
    return v


def validate_bundle(bundle: dict) -> list[str]:
    """Fail-closed gate for the complete bundle."""
    v: list[str] = []
    if bundle.get("task_key") != TASK_KEY:
        v.append(f"task_key {bundle.get('task_key')!r} != {TASK_KEY!r}")
    cases = bundle.get("cases", [])
    if len(cases) != len(PATHS) * len(DTYPES):
        v.append(f"expected {len(PATHS) * len(DTYPES)} cases, got {len(cases)}")
    seen = set()
    for c in cases:
        key = (c.get("path"), c.get("dtype"))
        if key in seen:
            v.append(f"duplicate case {key}")
        seen.add(key)
        v.extend(validate_case(c))
    for p in PATHS:
        for d in DTYPES:
            if (p, d) not in seen:
                v.append(f"missing case ({p}, {d})")
    # Universality invariant: AD32 must be correct in every case (this is what
    # makes the "AD32 != FD32" discrepancy sourceable to FD32, not AD32).
    for c in cases:
        if c["grad_f"]["ad32_fd64_max_rel"] > RTOL or c["grad_tau"]["ad32_fd64_rel"] > RTOL:
            v.append(
                f"{c['path']}/{c['dtype']}: AD32 not correct "
                f"(universality invariant violated)"
            )
    return v


def run_all(grid) -> dict:
    cases = [run_case(p, d, grid) for p in PATHS for d in DTYPES]
    bundle = {
        "schema": "ad32-fd32-criterion/v1",
        "task_key": TASK_KEY,
        "seed": SEED,
        "tau": TAU,
        "c_safety": C_SAFETY,
        "rtol": RTOL,
        "h32": H32,
        "h64": H64,
        "eps32": EPS32,
        "grid": list(grid),
        "cases": cases,
    }
    violations = validate_bundle(bundle)
    bundle["violations"] = violations
    bundle["all_gated_pass"] = len(violations) == 0
    return bundle


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="validate a 3x3x3 bundle in memory (no file write)")
    ap.add_argument("--grid", type=int, nargs=3, default=(4, 4, 4),
                    help="grid dimensions (default 4 4 4)")
    args = ap.parse_args()
    grid = tuple(args.grid)
    if args.check:
        grid = (3, 3, 3)
    bundle = run_all(grid)
    if args.check:
        for c in bundle["cases"]:
            gf, gt = c["grad_f"], c["grad_tau"]
            print(
                f"{c['path']}/{c['dtype']}: f AD32-FD64={gf['ad32_fd64_max_rel']:.2e} "
                f"FD32rel={gf['fd32_fd64_reliable_max_rel']:.2e} "
                f"({gf['n_reliable']}/{gf['n_components']} reliable) "
                f"| tau R={gt['R']:.1f} rel={gt['reliable']} "
                f"AD32-FD64={gt['ad32_fd64_rel']:.2e} FD32-FD64={gt['fd32_fd64_rel']:.2e}"
            )
        print(f"violations: {bundle['violations']}")
        print(f"all_gated_pass: {bundle['all_gated_pass']}")
        return 0 if bundle["all_gated_pass"] else 1
    out = Path(__file__).resolve().parents[1] / "docs" / TASK_KEY / "results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    print(f"all_gated_pass: {bundle['all_gated_pass']}")
    return 0 if bundle["all_gated_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
