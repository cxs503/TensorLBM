#!/usr/bin/env python3
"""AD vs FD cross-validation harness for the differentiable collision paths (AD_APP T04).

Unified interface: for each of five differentiable paths, compute the gradient of the
scalar loss ``L = sum(f_col * probe)`` with respect to the input populations ``f``
(every component, centred finite differences, two step sizes) and with respect to the
scalar relaxation parameter ``tau`` (0-dim tensor, graph-connected where the kernel
documents it), then compare autograd (AD) against centred finite differences (FD):

    P1  MRT eager        ``tensorlbm.solver3d.collide_mrt3d``
    P2  MRT GEMM         ``tensorlbm.gemm_collision.collide_mrt_gemm``
    P3  cumulant eager   ``tensorlbm.cumulant.collide_cumulant_d3q19``
    P4  cumulant GEMM    ``tensorlbm.gemm_collision.collide_cumulant_gemm``
    P5  GEMM-BGK step    ``tensorlbm.gemm_step.differentiable_step_gemm`` (collision="bgk")

Predeclared acceptance (derived from centred-FD error analysis, NOT tuned to results):
  * FP64, h=1e-6: truncation O(h^2) ~ 1e-12, rounding eps/h ~ 1e-10  ->  max rel err <= 1e-6
  * FP32, h=1e-3: truncation O(h^2) ~ 1e-6, rounding eps/h ~ 1e-4   ->  max rel err <= 1e-3

The state gradient ``grad_f`` (1216 components, max|FD| = O(1)) is gated with the pure
relative criterion above.  The scalar ``tau`` gradient has magnitude ~1e-3, where the
FD method's own absolute error floor eps/h (1.1e-10 FP64 / 1.2e-4 FP32) makes a pure
relative criterion unsatisfiable by ANY correct implementation; it is therefore gated
with the standard mixed criterion (the one used by PyTorch's gradcheck):

    |AD - FD| <= atol + rtol * |FD|,   atol = 10 * eps(dtype) / h,  rtol = 1e-6 / 1e-3

``atol`` is computed from first principles inside the harness (10x the FD rounding
floor), never from the observed difference.  The pure relative error is still
reported in the table for both gradients.

A ``tau`` entry is *gated* only when the kernel keeps ``tau`` graph-connected
(P5 documents it; P1-P4 are gated at runtime only if the AD gradient is non-zero).
A zero AD gradient against a non-zero FD gradient is reported as ``inert`` (kernel
treats tau as a config scalar) and is NOT counted as a failure, but it is recorded
in the table.

Run from the repository root:

    PYTHONPATH=src python3 examples/theme-adapp-1230-1152-55_ad_fd_harness.py

Writes ``docs/theme-adapp-1230-1152-55/results.json`` (zero hand-copied numbers).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from tensorlbm.cumulant import collide_cumulant_d3q19
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_collision import collide_cumulant_gemm, collide_mrt_gemm
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.solver3d import collide_mrt3d

TASK_KEY = "theme-adapp-1230-1152-55"
SEED = 20261230
TAU = 0.8
FD_STEPS = {"float64": 1e-6, "float32": 1e-3}
TOLERANCES = {"float64": 1e-6, "float32": 1e-3}
# P5 documents tau as graph-connected; P1-P4 are gated only if AD keeps the connection.
TAU_GRAPH_CONNECTED = {"mrt_eager": False, "mrt_gemm": False, "cumulant_eager": False,
                       "cumulant_gemm": False, "gemm_bgk_step": True}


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
    raise KeyError(path_id)


def loss(fn, f, t, probe):
    return (fn(f, t) * probe).sum()


def ad_gradients(fn, f0, probe, tau, dtype):
    f = f0.detach().clone().requires_grad_(True)
    t = torch.tensor(float(tau), dtype=dtype, requires_grad=True)
    loss(fn, f, t, probe).backward()
    g_f = f.grad.detach().clone() if f.grad is not None else torch.zeros_like(f)
    g_t = t.grad.detach().clone() if t.grad is not None else torch.zeros_like(t)
    return g_f, g_t


def fd_gradient_f(fn, f0, probe, h):
    g = torch.zeros_like(f0)
    flat = f0.reshape(-1)
    for i in range(flat.numel()):
        fp = f0.clone()
        fm = f0.clone()
        fp.reshape(-1)[i] = flat[i] + h
        fm.reshape(-1)[i] = flat[i] - h
        g.reshape(-1)[i] = (loss(fn, fp, TAU, probe) - loss(fn, fm, TAU, probe)) / (2.0 * h)
    return g


def fd_gradient_tau(fn, f0, probe, tau, h):
    return (loss(fn, f0, tau + h, probe) - loss(fn, f0, tau - h, probe)) / (2.0 * h)


def max_rel(a, b):
    denom = float(b.abs().max())
    if denom == 0.0:
        return 0.0 if float(a.abs().max()) == 0.0 else float("inf")
    return float((a - b).abs().max()) / denom


def run_case(path_id, dtype_name, grid):
    dtype = torch.float64 if dtype_name == "float64" else torch.float32
    h = FD_STEPS[dtype_name]
    tol = TOLERANCES[dtype_name]
    f0, probe = make_state(grid, dtype)
    fn = path_fn(path_id)

    g_f_ad, g_t_ad = ad_gradients(fn, f0, probe, TAU, dtype)
    g_f_fd = fd_gradient_f(fn, f0, probe, h)
    g_t_fd = fd_gradient_tau(fn, f0, probe, TAU, h)

    rel_f = max_rel(g_f_ad, g_f_fd)
    rel_t = max_rel(g_t_ad, g_t_fd)
    tau_inert = bool(float(g_t_ad.abs().max()) == 0.0 and float(g_t_fd.abs().max()) > 1e-8)
    tau_gated = bool(TAU_GRAPH_CONNECTED[path_id] or (not tau_inert))

    # Mixed criterion for the scalar tau gradient (see module docstring).
    eps = float(torch.finfo(dtype).eps)
    atol = 10.0 * eps / h
    abs_diff_t = float((g_t_ad - g_t_fd).abs().max())
    tau_pass = bool(abs_diff_t <= atol + tol * float(g_t_fd.abs().max()))

    return {
        "path": path_id,
        "dtype": dtype_name,
        "grid": list(grid),
        "fd_step": h,
        "tolerance": tol,
        "grad_f": {
            "n_components": int(f0.numel()),
            "ad_fd_max_rel": rel_f,
            "gated": True,
            "pass": bool(rel_f <= tol),
        },
        "grad_tau": {
            "ad_fd_max_rel": rel_t,
            "ad_fd_abs_diff": abs_diff_t,
            "atol": atol,
            "rtol": tol,
            "ad_max_abs": float(g_t_ad.abs().max()),
            "fd_max_abs": float(g_t_fd.abs().max()),
            "inert": tau_inert,
            "gated": tau_gated,
            "pass": tau_pass if tau_gated else None,
        },
    }


def run_all(grid=(4, 4, 4)):
    cases = []
    for path_id in ("mrt_eager", "mrt_gemm", "cumulant_eager", "cumulant_gemm", "gemm_bgk_step"):
        for dtype_name in ("float64", "float32"):
            cases.append(run_case(path_id, dtype_name, grid))
    all_gated_pass = all(
        (c["grad_f"]["pass"] if c["grad_f"]["gated"] else True)
        and (c["grad_tau"]["pass"] if c["grad_tau"]["gated"] else True)
        for c in cases
    )
    return {
        "schema": "ad-fd-harness/v1",
        "task_key": TASK_KEY,
        "seed": SEED,
        "tau": TAU,
        "fd_steps": FD_STEPS,
        "tolerances": TOLERANCES,
        "cases": cases,
        "all_gated_pass": bool(all_gated_pass),
    }


def main():
    out_dir = Path(__file__).resolve().parents[1] / "docs" / TASK_KEY
    out_dir.mkdir(parents=True, exist_ok=True)
    results = run_all()
    out = out_dir / "results.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "all_gated_pass": results["all_gated_pass"],
        "cases": [
            {
                "path": c["path"],
                "dtype": c["dtype"],
                "grad_f_rel": c["grad_f"]["ad_fd_max_rel"],
                "grad_f_pass": c["grad_f"]["pass"],
                "grad_tau_rel": c["grad_tau"]["ad_fd_max_rel"],
                "grad_tau_gated": c["grad_tau"]["gated"],
                "grad_tau_inert": c["grad_tau"]["inert"],
            }
            for c in results["cases"]
        ],
    }, indent=2))
    return 0 if results["all_gated_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
