#!/usr/bin/env python3
"""AD gradient evidence for the MRT / cumulant collision options of the GEMM step.

``tensorlbm.gemm_step.differentiable_step_gemm`` now takes ``collision="bgk"|"mrt"|"cumulant"``
plus ``collision_rates``.  This script writes the evidence bundle
``docs/theme_adapp_1229_1635_90/results.json`` (zero hand-copied numbers):

1. forward parity of the GEMM step against the eager chain
   (``autograd_path.differentiable_step`` with the same collision callable) over three FP64 steps
   on a 4x4x4 D3Q19 periodic box — plain and with a hard solid mask;
2. backward parity (gradient w.r.t. the input populations, ``tau`` and one relaxation rate) of
   the two chains;
3. AD vs centred finite differences for the scalar parameters ``tau``, MRT ``s_e`` and cumulant
   ``omega_b`` / ``omega_even`` (two step sizes, FP64);
4. the ``omega_odd`` finding: the documented cumulant parameter is inert in the D3Q19 cumulant
   kernel (bitwise identical output, no gradient).

Run from the repository root:

    PYTHONPATH=src python3 examples/theme_adapp_1229_1635_90_mrt_cumulant_ad.py
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from tensorlbm.autograd_path import differentiable_step
from tensorlbm.cumulant import collide_cumulant_d3q19
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import collide_gemm, differentiable_step_gemm, kernels, stream_
from tensorlbm.solver3d import collide_mrt3d_fused

SEED = 20261229
GRID = (4, 4, 4)
STEPS = 3
TAU = 0.8
FD_STEPS = (1e-4, 1e-5)
TOL_FORWARD = 1e-12
TOL_GRAD_EAGER = 1e-9
TOL_AD_FD = 1e-6


def make_state():
    nz, ny, nx = GRID
    gen = torch.Generator().manual_seed(SEED)
    rho = torch.ones(nz, ny, nx, dtype=torch.float64)
    u = 0.02 * torch.randn(3, nz, ny, nx, generator=gen, dtype=torch.float64)
    f = equilibrium3d(rho, u[0], u[1], u[2])
    f = f + 1e-4 * torch.randn(19, nz, ny, nx, generator=gen, dtype=torch.float64)
    probe = torch.randn(19, nz, ny, nx, generator=gen, dtype=torch.float64)
    return f, probe


def max_rel(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = float(b.abs().max()) if b.numel() else 0.0
    diff = float((a - b).abs().max()) if a.numel() else 0.0
    return diff / denom if denom > 0.0 else diff


def eager_collision(collision: str, rates: dict | None):
    rates = dict(rates or {})
    if collision == "mrt":
        return lambda f, tau: collide_mrt3d_fused(f, tau, **rates)
    if collision == "cumulant":
        return lambda f, tau: collide_cumulant_d3q19(f, tau, **rates)
    raise ValueError(collision)


def run_gemm(f, tau, collision, rates=None, mask=None, steps=STEPS):
    x = f
    for _ in range(steps):
        x = differentiable_step_gemm(
            x, tau=tau, mask=mask, collision=collision, collision_rates=rates
        )
    return x


def run_eager(f, tau, collision, rates=None, mask=None, steps=STEPS):
    cf = eager_collision(collision, rates)
    x = f
    for _ in range(steps):
        x = differentiable_step(x, tau, mask=mask, collide=cf)
    return x


def forward_and_gradient_parity(f0, probe, collision, mask=None) -> dict:
    gemm = run_gemm(f0, TAU, collision, mask=mask)
    eager = run_eager(f0, TAU, collision, mask=mask)
    out = {
        "forward_max_abs": float((gemm - eager).abs().max()),
        "forward_max_rel": max_rel(gemm, eager),
    }
    # gradient w.r.t. the input populations
    fg = f0.clone().requires_grad_(True)
    fe = f0.clone().requires_grad_(True)
    (probe * run_gemm(fg, TAU, collision, mask=mask)).sum().backward()
    (probe * run_eager(fe, TAU, collision, mask=mask)).sum().backward()
    out["grad_f_max_abs"] = float((fg.grad - fe.grad).abs().max())
    out["grad_f_max_rel"] = max_rel(fg.grad, fe.grad)
    # gradient w.r.t. tau
    tg = torch.tensor(TAU, dtype=torch.float64, requires_grad=True)
    te = torch.tensor(TAU, dtype=torch.float64, requires_grad=True)
    (probe * run_gemm(f0, tg, collision, mask=mask)).sum().backward()
    (probe * run_eager(f0, te, collision, mask=mask)).sum().backward()
    out["grad_tau_gemm"] = float(tg.grad)
    out["grad_tau_eager"] = float(te.grad)
    out["grad_tau_rel"] = abs(float(tg.grad - te.grad)) / max(abs(float(te.grad)), 1e-300)
    out["mask"] = mask is not None
    return out


def ad_vs_fd(f0, probe, collision, param, value) -> dict:
    """AD vs centred finite differences for one scalar parameter of the step."""

    def loss(tau, rates):
        x = run_gemm(f0, tau, collision, rates=rates)
        return (probe * x).sum()

    if param == "tau":
        t = torch.tensor(value, dtype=torch.float64, requires_grad=True)
        loss(t, None).backward()
        ad = float(t.grad)

        def fd_at(h):
            return float(loss(value + h, None) - loss(value - h, None)) / (2 * h)
    else:
        p = torch.tensor(value, dtype=torch.float64, requires_grad=True)
        loss(TAU, {param: p}).backward()
        ad = float(p.grad)

        def fd_at(h):
            hi = float(loss(TAU, {param: value + h}) - loss(TAU, {param: value - h})) / (2 * h)
            return hi

    row = {"collision": collision, "param": param, "value": value, "ad": ad}
    for h in FD_STEPS:
        fd = fd_at(h)
        row[f"fd_h{h:.0e}"] = fd
        row[f"rel_h{h:.0e}"] = abs(ad - fd) / max(abs(fd), 1e-300)
    return row


def omega_odd_probe(f0, probe) -> dict:
    a = run_gemm(f0, TAU, "cumulant", rates={"omega_odd": 1.0})
    b = run_gemm(f0, TAU, "cumulant", rates={"omega_odd": 1.4})
    p = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    out = run_gemm(f0, TAU, "cumulant", rates={"omega_odd": p})
    return {
        "max_abs_diff_1.0_vs_1.4": float((a - b).abs().max()),
        "output_requires_grad": bool(out.requires_grad),
        "note": "omega_odd is accepted by collide_cumulant_d3q19 but unused in its body",
    }


def default_bgk_unchanged(f0) -> dict:
    k = kernels(TAU, dtype=f0.dtype, device=f0.device)
    legacy = stream_(collide_gemm(f0, k.P, k.M, split=True, backward_precision="float64"))
    default = differentiable_step_gemm(f0, tau=TAU)
    explicit = differentiable_step_gemm(f0, tau=TAU, collision="bgk")
    return {
        "default_vs_explicit_bgk_max_abs": float((default - explicit).abs().max()),
        "default_vs_legacy_compose_max_abs": float((default - legacy).abs().max()),
    }


def main() -> int:
    f0, probe = make_state()
    mask = torch.zeros(GRID, dtype=torch.bool)
    mask[1, 1, 1] = True

    results = {
        "task": "theme_adapp_1229_1635_90",
        "config": {
            "lattice": "D3Q19",
            "grid": list(GRID),
            "steps": STEPS,
            "dtype": "float64",
            "seed": SEED,
            "tau": TAU,
            "fd_steps": list(FD_STEPS),
            "loss": "sum(probe * f_final), seeded fixed probe weights",
        },
        "thresholds": {
            "forward_rel": TOL_FORWARD,
            "grad_rel_vs_eager": TOL_GRAD_EAGER,
            "ad_vs_fd_rel": TOL_AD_FD,
        },
        "forward_gradient_parity": {
            "mrt_periodic": forward_and_gradient_parity(f0, probe, "mrt"),
            "cumulant_periodic": forward_and_gradient_parity(f0, probe, "cumulant"),
            "mrt_mask": forward_and_gradient_parity(f0, probe, "mrt", mask=mask),
            "cumulant_mask": forward_and_gradient_parity(f0, probe, "cumulant", mask=mask),
        },
        "ad_vs_fd": [
            ad_vs_fd(f0, probe, "mrt", "tau", TAU),
            ad_vs_fd(f0, probe, "mrt", "s_e", 1.19),
            ad_vs_fd(f0, probe, "cumulant", "tau", TAU),
            ad_vs_fd(f0, probe, "cumulant", "omega_b", 1.3),
            ad_vs_fd(f0, probe, "cumulant", "omega_even", 1.1),
        ],
        "rate_gradient_parity_vs_eager": {},
        "omega_odd": omega_odd_probe(f0, probe),
        "bgk_default": default_bgk_unchanged(f0),
    }

    rate_cases = (
        ("mrt", "s_e", 1.19),
        ("cumulant", "omega_b", 1.3),
        ("cumulant", "omega_even", 1.1),
    )
    for collision, param, value in rate_cases:
        pg = torch.tensor(value, dtype=torch.float64, requires_grad=True)
        pe = torch.tensor(value, dtype=torch.float64, requires_grad=True)
        (probe * run_gemm(f0, TAU, collision, rates={param: pg})).sum().backward()
        (probe * run_eager(f0, TAU, collision, rates={param: pe})).sum().backward()
        g_gemm, g_eager = float(pg.grad), float(pe.grad)
        results["rate_gradient_parity_vs_eager"][f"{collision}.{param}"] = {
            "gemm": g_gemm,
            "eager": g_eager,
            "rel": abs(g_gemm - g_eager) / max(abs(g_eager), 1e-300),
        }

    checks = []
    for name, row in results["forward_gradient_parity"].items():
        checks.append(row["forward_max_rel"] <= TOL_FORWARD)
        checks.append(row["grad_f_max_rel"] <= TOL_GRAD_EAGER)
        checks.append(row["grad_tau_rel"] <= TOL_GRAD_EAGER)
    for row in results["ad_vs_fd"]:
        for h in FD_STEPS:
            checks.append(row[f"rel_h{h:.0e}"] <= TOL_AD_FD)
    for row in results["rate_gradient_parity_vs_eager"].values():
        checks.append(row["rel"] <= TOL_GRAD_EAGER)
    checks.append(results["bgk_default"]["default_vs_explicit_bgk_max_abs"] == 0.0)
    checks.append(results["bgk_default"]["default_vs_legacy_compose_max_abs"] == 0.0)
    checks.append(results["omega_odd"]["max_abs_diff_1.0_vs_1.4"] == 0.0)
    checks.append(not results["omega_odd"]["output_requires_grad"])
    results["verdict"] = {
        "checks": len(checks),
        "passed": int(sum(bool(c) for c in checks)),
        "pass": bool(all(checks)),
    }

    out_dir = Path("docs/theme_adapp_1229_1635_90")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"results": str(out_path), "verdict": results["verdict"]}, indent=2))
    return 0 if results["verdict"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
