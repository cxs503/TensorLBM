#!/usr/bin/env python3
"""theme_siteadapt_1229_1538_44: bf16-forward / fp64-accumulate BGK collision
error-bound and long-term stability characterization (container-runnable).

Measures, on small D3Q19 / D3Q27 grids:

  1. single-step maximum relative error of three bf16-forward collision
     variants (torch-bf16 matmul, fp32-accumulate, fp64-accumulate) against
     the fp64 reference collision;
  2. 200-step periodic Taylor-Green vortex long-term stability: finiteness,
     kinetic-energy boundedness/decay, mass/momentum drift for the plain and
     the conservation-corrected variants, and the error of each variant
     against the fp64 reference trajectory.

The fp64-accumulate variant isolates the bf16 input-quantization error from
the accumulation error: operands are quantised to bf16 (the forward data
path) and promoted to fp64 before the matmul, so the accumulation is exact.

Usage:
  PYTHONPATH=src python3 benchmarks/theme_siteadapt_1229_1538_44_mixed_fp64acc.py \
      --out runs/theme_siteadapt_1229_1538_44_evidence.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from tensorlbm.d3q19 import C, equilibrium3d, macroscopic3d
from tensorlbm.gemm_collision import _matmul, _matrices, collide_bgk_gemm
from tensorlbm.solver3d import stream3d_gather

__all__ = [
    "collide_bgk_gemm_mixed_fp32acc",
    "collide_bgk_gemm_mixed_fp64acc",
    "collide_bgk_gemm_mixed_conservative_fp64acc",
    "single_step_error_scan",
    "run_long_term_tgv",
    "main",
]

_PI = math.pi


def _features_from_moments(m: torch.Tensor, d: int) -> list[torch.Tensor]:
    """Build the 10 equilibrium features from the (1+d) raw moments."""
    rho, j = m[0], m[1:]
    u = j / rho.clamp_min(1e-12)
    feats = [rho, *j, *[j[i] * u[i] for i in range(d)]]
    feats += [j[i] * u[k] for i in range(d) for k in range(i + 1, d)]
    return feats


def _check_input(f: torch.Tensor, tau: float, gemm_dtype: torch.dtype, q: int, d: int) -> None:
    if f.dtype != torch.float32 or gemm_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("requires FP32 state and BF16/FP16 GEMM operands")
    if isinstance(tau, torch.Tensor) or not 0.5 < tau < float("inf"):
        raise ValueError("requires constant scalar tau > 0.5")
    if f.ndim != d + 1 or f.shape[0] != q:
        raise ValueError("expected direction-first lattice populations")


def collide_bgk_gemm_mixed_fp32acc(
    f: torch.Tensor, tau: float, *, lattice: str, gemm_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """bf16-forward / fp32-accumulate BGK collision (pure torch).

    Same structure as :func:`tensorlbm.gemm_collision.collide_bgk_gemm_mixed`
    but the equilibrium GEMM accumulates in fp32 (operands promoted from bf16
    to fp32 before the matmul), so the result is not re-rounded to bf16.
    """
    p, _ = _matrices(lattice, str(f.device), torch.float32)
    _, a = _matrices(lattice, str(f.device), gemm_dtype)
    q, d = p.shape[1], p.shape[0] - 1
    _check_input(f, tau, gemm_dtype, q, d)
    m = _matmul(p, f.reshape(q, -1))
    feats = _features_from_moments(m, d)
    feq = (
        torch.matmul(a.float(), torch.stack(feats).to(gemm_dtype).float())
        .float()
        .reshape_as(f)
    )
    return f - (f - feq) / tau


def collide_bgk_gemm_mixed_fp64acc(
    f: torch.Tensor, tau: float, *, lattice: str, gemm_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """bf16-forward / fp64-accumulate BGK collision (pure torch).

    Operands are quantised to bf16 (the forward data path) and promoted to
    fp64 before the matmul, so the accumulation is exact.  The only error
    source is the bf16 input quantisation; there is no accumulation error and
    no bf16 output re-rounding.
    """
    p, _ = _matrices(lattice, str(f.device), torch.float32)
    _, a = _matrices(lattice, str(f.device), gemm_dtype)
    q, d = p.shape[1], p.shape[0] - 1
    _check_input(f, tau, gemm_dtype, q, d)
    m = _matmul(p, f.reshape(q, -1))
    feats = _features_from_moments(m, d)
    feq = (
        torch.matmul(a.double(), torch.stack(feats).to(gemm_dtype).double())
        .float()
        .reshape_as(f)
    )
    return f - (f - feq) / tau


def collide_bgk_gemm_mixed_conservative_fp64acc(
    f: torch.Tensor, tau: float, *, lattice: str, gemm_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """bf16-forward / fp64-accumulate BGK with the FP32 conservation correction."""
    from tensorlbm.gemm_collision import restore_collision_moments

    candidate = collide_bgk_gemm_mixed_fp64acc(f, tau, lattice=lattice, gemm_dtype=gemm_dtype)
    return restore_collision_moments(f, candidate, lattice=lattice)


def _max_rel_err(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got.double() - ref).abs().max() / ref.abs().max().clamp_min(1e-300))


def single_step_error_scan(
    lattice: str, shape: tuple[int, int, int], tau: float, seed: int
) -> dict[str, float]:
    """Single-step max relative error of each bf16-forward variant vs fp64 ref."""
    q = 19 if lattice == "D3Q19" else 27
    torch.manual_seed(seed)
    f = (1 + 0.01 * torch.randn(q, *shape)).to(torch.float32)
    ref = collide_bgk_gemm(f.double(), tau, lattice=lattice)
    from tensorlbm.gemm_collision import collide_bgk_gemm_mixed

    out = {}
    out["torch_bf16"] = _max_rel_err(collide_bgk_gemm_mixed(f, tau, lattice=lattice), ref)
    out["fp32acc"] = _max_rel_err(collide_bgk_gemm_mixed_fp32acc(f, tau, lattice=lattice), ref)
    out["fp64acc"] = _max_rel_err(collide_bgk_gemm_mixed_fp64acc(f, tau, lattice=lattice), ref)
    return out


def _tgv_initial(lattice: str, shape: tuple[int, int, int], u0: float, dtype: torch.dtype):
    """2D Taylor-Green vortex extended along z (divergence-free, decaying)."""
    nz, ny, nx = shape
    x = torch.linspace(0, 1, nx, dtype=torch.float64)
    y = torch.linspace(0, 1, ny, dtype=torch.float64)
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    rho = torch.ones((ny, nx), dtype=torch.float64)
    ux = -u0 * torch.sin(_PI * xx) * torch.cos(_PI * yy)
    uy = u0 * torch.cos(_PI * xx) * torch.sin(_PI * yy)
    uz = torch.zeros_like(ux)
    rho3 = rho.unsqueeze(0).expand(nz, -1, -1).clone()
    ux3 = ux.unsqueeze(0).expand(nz, -1, -1).clone()
    uy3 = uy.unsqueeze(0).expand(nz, -1, -1).clone()
    uz3 = uz.unsqueeze(0).expand(nz, -1, -1).clone()
    return equilibrium3d(rho3, ux3, uy3, uz3).to(dtype)


def _kinetic_energy(f: torch.Tensor) -> float:
    """Total kinetic energy 0.5 * sum(rho * |u|^2) over the periodic box."""
    rho, ux, uy, uz = macroscopic3d(f)
    return float(0.5 * (rho * (ux.square() + uy.square() + uz.square())).sum())


def _total_momentum(f: torch.Tensor) -> torch.Tensor:
    """Total momentum vector sum_i c_i f_i over the periodic box."""
    return (C.to(dtype=f.dtype, device=f.device).T @ f.reshape(19, -1)).sum(1)


def _mass_momentum(f: torch.Tensor) -> tuple[float, torch.Tensor]:
    return float(f.sum()), _total_momentum(f)


def run_long_term_tgv(
    lattice: str,
    shape: tuple[int, int, int],
    tau: float,
    u0: float,
    steps: int,
    seed: int,
) -> dict[str, object]:
    """Run a 200-step periodic TGV with each collision variant and report metrics."""
    q = 19 if lattice == "D3Q19" else 27
    torch.manual_seed(seed)
    f0 = _tgv_initial(lattice, shape, u0, torch.float32)
    m0, p0 = _mass_momentum(f0)

    def _run(collide):
        f = f0.clone()
        e_series = []
        for _ in range(steps):
            f = stream3d_gather(collide(f, tau))
            e_series.append(_kinetic_energy(f))
        return f, e_series

    f_ref, e_ref = _run(lambda f, t: collide_bgk_gemm(f.double(), t, lattice=lattice))
    f_plain, e_plain = _run(
        lambda f, t: collide_bgk_gemm_mixed_fp64acc(f, t, lattice=lattice)
    )
    f_cons, e_cons = _run(
        lambda f, t: collide_bgk_gemm_mixed_conservative_fp64acc(f, t, lattice=lattice)
    )

    def _drift(f):
        return (float(f.sum()) - m0) / m0

    def _mom_drift(f):
        return float((_total_momentum(f) - p0).abs().max())

    def _mom_drift_rel(f):
        return _mom_drift(f) / m0

    def _energy_bounded(e):
        return max(e) <= e[0] * 2.0

    def _energy_decayed(e):
        return e[-1] < e[0]

    return {
        "lattice": lattice,
        "shape": list(shape),
        "tau": tau,
        "u0": u0,
        "steps": steps,
        "seed": seed,
        "reference": {
            "mass_drift": _drift(f_ref),
            "momentum_drift_abs": _mom_drift(f_ref),
            "momentum_drift_rel": _mom_drift_rel(f_ref),
            "finite": bool(torch.isfinite(f_ref).all()),
            "energy_bounded": _energy_bounded(e_ref),
            "energy_decayed": _energy_decayed(e_ref),
            "e0": e_ref[0],
            "e_last": e_ref[-1],
        },
        "plain_fp64acc": {
            "mass_drift": _drift(f_plain),
            "mass_drift_per_step": _drift(f_plain) / steps,
            "momentum_drift_abs": _mom_drift(f_plain),
            "momentum_drift_rel": _mom_drift_rel(f_plain),
            "finite": bool(torch.isfinite(f_plain).all()),
            "energy_bounded": _energy_bounded(e_plain),
            "energy_decayed": _energy_decayed(e_plain),
            "e0": e_plain[0],
            "e_last": e_plain[-1],
            "err_vs_ref": _max_rel_err(f_plain, f_ref),
        },
        "conservative_fp64acc": {
            "mass_drift": _drift(f_cons),
            "momentum_drift_abs": _mom_drift(f_cons),
            "momentum_drift_rel": _mom_drift_rel(f_cons),
            "finite": bool(torch.isfinite(f_cons).all()),
            "energy_bounded": _energy_bounded(e_cons),
            "energy_decayed": _energy_decayed(e_cons),
            "e0": e_cons[0],
            "e_last": e_cons[-1],
            "err_vs_ref": _max_rel_err(f_cons, f_ref),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="docs/evidence/theme_siteadapt_1229_1538_44/evidence.json")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    single = {
        "D3Q19": single_step_error_scan("D3Q19", (4, 4, 4), 0.8, args.seed),
        "D3Q27": single_step_error_scan("D3Q27", (4, 4, 4), 0.8, args.seed),
    }
    long_term = run_long_term_tgv("D3Q19", (8, 8, 8), 0.8, 0.05, 200, args.seed)

    evidence = {
        "task_key": "theme-siteadapt-1229-1538-44",
        "theme": "SITE_ADAPT",
        "topic": "T07",
        "torch_version": torch.__version__,
        "single_step": single,
        "long_term": long_term,
        "predeclared_bounds": {
            "single_step_max_rel_err": 1e-2,
            "conservative_mass_drift": 1e-6,
            "conservative_err_vs_ref": 1e-2,
            "plain_mass_drift_exceeds_accuracy": 1e-2,
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
