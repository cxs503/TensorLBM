#!/usr/bin/env python3
"""AD vs FD cross-validation harness for the differentiable collision paths.

For each of six differentiable paths, compute the gradient of the scalar loss
``L = sum(f_col * probe)`` with respect to the input populations ``f`` and the
scalar relaxation parameter ``tau``.  Autograd (AD) is compared against an
independent FP64 centred-finite-difference reference.  FP32 finite differences
are also evaluated, but only as a noise diagnostic: at the small ``tau``
gradient magnitudes in this harness, FP32 subtraction noise can exceed the
gradient itself, so FP32 FD is not a trustworthy acceptance reference.

The FP64 reference uses step halving and Richardson extrapolation for ``tau``.
Acceptance is fail-closed: every path must keep ``tau`` graph-connected, every
reported value must be finite, and ``run_all`` never bypasses an inert entry.

Run from the repository root:

    PYTHONPATH=src python3 examples/theme-adapp-1230-1152-55_ad_fd_harness.py
    PYTHONPATH=src python3 examples/theme-adapp-1230-1152-55_ad_fd_harness.py --check

``--check`` uses a 3x3x3 box and validates the complete result bundle.  The
default run uses a 4x4x4 box and writes
``docs/theme-adapp-1230-1152-55/results.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

from tensorlbm.cumulant import collide_cumulant_d3q19
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_collision import collide_cumulant_gemm, collide_mrt_gemm
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.solver3d import collide_bgk3d, collide_mrt3d

TASK_KEY = "theme-adapp-1230-1152-55"
SEED = 20261230
TAU = 0.8
FD_REFERENCE_STEP = 1e-6
FD_STEPS = {"float64": FD_REFERENCE_STEP, "float32": 1e-3}
TOLERANCES = {"float64": 1e-6, "float32": 1e-3}
ROUNDOFF_SAFETY = 16.0
PATHS = ("mrt_eager", "mrt_gemm", "cumulant_eager", "cumulant_gemm", "gemm_bgk_step", "bgk_eager")
DTYPES = ("float64", "float32")


def make_state(grid, dtype, seed=SEED):
    nz, ny, nx = grid
    gen = torch.Generator().manual_seed(seed)
    rho = torch.ones(nz, ny, nx, dtype=dtype)
    u = 0.02 * torch.randn(3, nz, ny, nx, generator=gen, dtype=dtype)
    f = equilibrium3d(rho, u[0], u[1], u[2])
    f = f + 1e-4 * torch.randn(19, nz, ny, nx, generator=gen, dtype=dtype)
    probe = torch.randn(19, nz, ny, nx, generator=gen, dtype=dtype)
    return f, probe


def path_fn(path_id):
    if path_id == "mrt_eager":
        return lambda f, t: collide_mrt3d(f, t)
    if path_id == "mrt_gemm":
        return lambda f, t: collide_mrt_gemm(f, t)
    if path_id == "cumulant_eager":
        return lambda f, t: collide_cumulant_d3q19(f, t)
    if path_id == "cumulant_gemm":
        return lambda f, t: collide_cumulant_gemm(f, t)
    if path_id == "gemm_bgk_step":
        return lambda f, t: differentiable_step_gemm(f, t, collision="bgk")
    if path_id == "bgk_eager":
        return lambda f, t: collide_bgk3d(f, t)
    raise KeyError(path_id)


def loss(fn, f, t, probe):
    return (fn(f, t) * probe).sum()


def loss_value(fn, f, t, probe):
    return float(loss(fn, f, t, probe).detach())


def ad_gradients(fn, f0, probe, tau, dtype):
    f = f0.detach().clone().requires_grad_(True)
    t = torch.tensor(float(tau), dtype=dtype, requires_grad=True)
    loss(fn, f, t, probe).backward()
    g_f = f.grad.detach().clone() if f.grad is not None else torch.zeros_like(f)
    g_t = t.grad.detach().clone() if t.grad is not None else torch.zeros_like(t)
    return g_f, g_t


def fd_gradient_f(fn, f0, probe, h, tau=TAU):
    g = torch.zeros_like(f0)
    flat = f0.reshape(-1)
    for i in range(flat.numel()):
        fp = f0.clone()
        fm = f0.clone()
        fp.reshape(-1)[i] = flat[i] + h
        fm.reshape(-1)[i] = flat[i] - h
        g.reshape(-1)[i] = (loss(fn, fp, tau, probe) - loss(fn, fm, tau, probe)) / (2.0 * h)
    return g


def fd_gradient_tau(fn, f0, probe, tau, h):
    return (loss(fn, f0, tau + h, probe) - loss(fn, f0, tau - h, probe)) / (2.0 * h)


def fd_tau_reference(fn, f0, probe, tau, h):
    """Return centred FD, step-halved FD, Richardson value and error budget."""
    h_half = h / 2.0
    l0 = loss_value(fn, f0, tau, probe)
    lp = loss_value(fn, f0, tau + h, probe)
    lm = loss_value(fn, f0, tau - h, probe)
    lp_half = loss_value(fn, f0, tau + h_half, probe)
    lm_half = loss_value(fn, f0, tau - h_half, probe)
    centered = (lp - lm) / (2.0 * h)
    half = (lp_half - lm_half) / (2.0 * h_half)
    richardson = (4.0 * half - centered) / 3.0
    eps = float(torch.finfo(f0.dtype).eps)
    roundoff = ROUNDOFF_SAFETY * eps * (abs(lp_half) + abs(lm_half)) / (2.0 * h_half)
    truncation = abs(half - centered) / 3.0
    return {
        "loss": l0,
        "centered": centered,
        "half": half,
        "richardson": richardson,
        "roundoff": roundoff,
        "truncation_estimate": truncation,
    }


def max_rel(a, b):
    if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
        return float("inf")
    denom = float(b.abs().max())
    if denom == 0.0:
        return 0.0 if float(a.abs().max()) == 0.0 else float("inf")
    return float((a - b).abs().max()) / denom


def max_scaled_error(actual, reference, atol, rtol):
    """Maximum of ``|actual-reference| / (atol + rtol*|reference|)``."""
    if not bool(torch.isfinite(actual).all()) or not bool(torch.isfinite(reference).all()):
        return float("inf")
    if not math.isfinite(atol) or atol < 0.0 or not math.isfinite(rtol) or rtol < 0.0:
        return float("inf")
    denom = atol + rtol * reference.abs()
    if bool((denom <= 0.0).any()):
        return float("inf")
    return float(((actual - reference).abs() / denom).max())


def run_case(path_id, dtype_name, grid):
    dtype = torch.float64 if dtype_name == "float64" else torch.float32
    h = FD_STEPS[dtype_name]
    tol = TOLERANCES[dtype_name]
    eps = float(torch.finfo(dtype).eps)
    f0, probe = make_state(grid, dtype)
    fn = path_fn(path_id)

    g_f_ad, g_t_ad = ad_gradients(fn, f0, probe, TAU, dtype)

    # Independent FP64 reference.  The FP32 state is cast without changing its
    # values, so the reference differentiates the same discrete input state.
    f_ref = f0.to(torch.float64)
    probe_ref = probe.to(torch.float64)
    g_f_ref = fd_gradient_f(fn, f_ref, probe_ref, FD_REFERENCE_STEP, TAU)
    tau_ref = fd_tau_reference(fn, f_ref, probe_ref, TAU, FD_REFERENCE_STEP)

    if dtype_name == "float32":
        g_f_same = fd_gradient_f(fn, f0, probe, h, TAU)
        tau_same = fd_tau_reference(fn, f0, probe, TAU, h)
    else:
        g_f_same = g_f_ref
        tau_same = tau_ref

    # State-gradient budget: FP64 FD subtraction floor plus AD arithmetic
    # floor.  The per-component scaled form prevents one large reference
    # component from hiding a localized error.
    loss_ref_abs = abs(tau_ref["loss"])
    fd_state_atol = (
        ROUNDOFF_SAFETY
        * float(torch.finfo(torch.float64).eps)
        * max(loss_ref_abs, float(torch.finfo(torch.float64).tiny))
        / FD_REFERENCE_STEP
    )
    ad_state_atol = ROUNDOFF_SAFETY * eps * max(1.0, float(g_f_ref.abs().max()))
    state_atol = fd_state_atol + ad_state_atol
    state_scaled = max_scaled_error(g_f_ad.to(torch.float64), g_f_ref, state_atol, tol)
    state_rel = max_rel(g_f_ad.to(torch.float64), g_f_ref)
    state_same_rel = max_rel(g_f_ad, g_f_same)
    state_fd_same_rel = max_rel(g_f_same.to(torch.float64), g_f_ref)

    # Scalar tau budget: FP64 Richardson roundoff plus AD arithmetic floor.
    # FP32 FD is reported only as a noise diagnostic and never sets this gate.
    tau_ad_atol = ROUNDOFF_SAFETY * eps * max(1.0, abs(tau_ref["richardson"]))
    tau_atol = tau_ref["roundoff"] + tau_ad_atol
    tau_abs_diff = abs(float(g_t_ad) - tau_ref["richardson"])
    tau_denom = abs(tau_ref["richardson"])
    tau_rel = tau_abs_diff / tau_denom if tau_denom > 0.0 else (0.0 if tau_abs_diff == 0.0 else float("inf"))
    tau_scaled = tau_abs_diff / (tau_atol + tol * tau_denom) if tau_atol + tol * tau_denom > 0.0 else float("inf")
    tau_inert = bool(float(g_t_ad.abs().max()) == 0.0 and tau_denom > tau_atol)
    tau_same_rel = abs(tau_same["richardson"] - tau_ref["richardson"]) / tau_denom if tau_denom > 0.0 else float("inf")

    return {
        "path": path_id,
        "dtype": dtype_name,
        "grid": list(grid),
        "fd_step": h,
        "fd_reference_step": FD_REFERENCE_STEP,
        "tolerance": tol,
        "grad_f": {
            "n_components": int(f0.numel()),
            "reference": "fd64",
            "ad_fd_max_rel": state_rel,
            "ad_fd_same_dtype_max_rel": state_same_rel,
            "fd_same_dtype_fd64_max_rel": state_fd_same_rel,
            "atol": state_atol,
            "rtol": tol,
            "max_scaled_error": state_scaled,
            "gated": True,
            "pass": bool(state_scaled <= 1.0),
        },
        "grad_tau": {
            "reference": "fd64-richardson",
            "ad_fd_max_rel": tau_rel,
            "ad_fd_abs_diff": tau_abs_diff,
            "atol": tau_atol,
            "rtol": tol,
            "max_scaled_error": tau_scaled,
            "ad_max_abs": float(g_t_ad.abs().max()),
            "fd_max_abs": tau_denom,
            "fd_centered": tau_ref["centered"],
            "fd_half": tau_ref["half"],
            "fd_richardson": tau_ref["richardson"],
            "fd_roundoff": tau_ref["roundoff"],
            "fd_truncation_estimate": tau_ref["truncation_estimate"],
            "fd_same_dtype_richardson": tau_same["richardson"],
            "fd_same_dtype_fd64_max_rel": tau_same_rel,
            "inert": tau_inert,
            "gated": True,
            "pass": bool(tau_scaled <= 1.0 and not tau_inert),
        },
    }


def run_all(grid=(4, 4, 4)):
    cases = [run_case(path_id, dtype_name, grid) for path_id in PATHS for dtype_name in DTYPES]
    all_gated_pass = all(
        c["grad_f"]["gated"]
        and c["grad_f"]["pass"]
        and c["grad_tau"]["gated"]
        and c["grad_tau"]["pass"]
        and not c["grad_tau"]["inert"]
        for c in cases
    )
    return {
        "schema": "ad-fd-harness/v2",
        "task_key": TASK_KEY,
        "seed": SEED,
        "tau": TAU,
        "fd_steps": FD_STEPS,
        "fd_reference_step": FD_REFERENCE_STEP,
        "tolerances": TOLERANCES,
        "roundoff_safety": ROUNDOFF_SAFETY,
        "cases": cases,
        "all_gated_pass": bool(all_gated_pass),
    }


def _check_finite_tree(value, path="root"):
    if isinstance(value, dict):
        for key, item in value.items():
            _check_finite_tree(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_finite_tree(item, f"{path}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite value at {path}")


def validate_results(results):
    """Fail closed on incomplete, inconsistent or falsely passing bundles."""
    _check_finite_tree(results)
    if results.get("schema") != "ad-fd-harness/v2":
        raise ValueError("unsupported schema")
    if results.get("all_gated_pass") is not True:
        raise ValueError("aggregate pass flag is not true")
    cases = results.get("cases")
    if not isinstance(cases, list) or len(cases) != len(PATHS) * len(DTYPES):
        raise ValueError("case count mismatch")
    seen = set()
    for case in cases:
        key = (case.get("path"), case.get("dtype"))
        if key in seen:
            raise ValueError(f"duplicate case: {key}")
        seen.add(key)
        if key not in {(p, d) for p in PATHS for d in DTYPES}:
            raise ValueError(f"unexpected case: {key}")
        gf = case.get("grad_f", {})
        gt = case.get("grad_tau", {})
        if gf.get("reference") != "fd64" or gt.get("reference") != "fd64-richardson":
            raise ValueError(f"wrong reference for {key}")
        if gf.get("gated") is not True or gt.get("gated") is not True:
            raise ValueError(f"ungated gradient for {key}")
        if gt.get("inert") is not False:
            raise ValueError(f"inert tau gradient for {key}")
        if gf.get("pass") is not True or gt.get("pass") is not True:
            raise ValueError(f"failed gradient for {key}")
        tol = TOLERANCES[key[1]]
        if gf.get("max_scaled_error", float("inf")) > 1.0:
            raise ValueError(f"state scaled error for {key}")
        if gt.get("max_scaled_error", float("inf")) > 1.0:
            raise ValueError(f"tau scaled error for {key}")
        if gf.get("ad_fd_max_rel", float("inf")) > tol:
            raise ValueError(f"state relative error for {key}")
    if seen != {(p, d) for p in PATHS for d in DTYPES}:
        raise ValueError("missing case")


def _display_path(path):
    root = Path(__file__).resolve().parents[1]
    try:
        return str(path.resolve().relative_to(root))
    except ValueError:
        return path.name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="run and validate the 3x3x3 bundle")
    parser.add_argument("--grid", nargs=3, type=int, default=None, help="nz ny nx (default: 3 for --check, else 4)")
    parser.add_argument("--output", type=Path, default=None, help="output JSON path")
    args = parser.parse_args(argv)
    grid = tuple(args.grid) if args.grid else ((3, 3, 3) if args.check else (4, 4, 4))
    if any(n <= 0 for n in grid):
        parser.error("grid dimensions must be positive")
    results = run_all(grid)
    if args.check:
        validate_results(results)
    out = args.output or (Path(__file__).resolve().parents[1] / "docs" / TASK_KEY / "results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "all_gated_pass": results["all_gated_pass"],
        "output": _display_path(out),
        "cases": [
            {
                "path": c["path"],
                "dtype": c["dtype"],
                "grad_f_rel": c["grad_f"]["ad_fd_max_rel"],
                "grad_f_pass": c["grad_f"]["pass"],
                "grad_tau_rel": c["grad_tau"]["ad_fd_max_rel"],
                "grad_tau_pass": c["grad_tau"]["pass"],
                "grad_tau_inert": c["grad_tau"]["inert"],
                "fd_same_dtype_tau_rel": c["grad_tau"]["fd_same_dtype_fd64_max_rel"],
            }
            for c in results["cases"]
        ],
    }, indent=2))
    return 0 if results["all_gated_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
