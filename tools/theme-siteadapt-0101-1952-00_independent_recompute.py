#!/usr/bin/env python3
"""T13-verify zero-shared independent recompute (task theme-siteadapt-0101-1952-00).

Independently recomputes the three numerical claims of the merged T13 wheel
smoke suite, calling the *production* functions directly (the code under
test) but with this file's own measurement and step logic -- nothing is
imported from the suite file.  Container-CPU runnable.

Claims recomputed (same inputs as the suite, for direct comparability):
  1. GEMM small-K route  vs torch.mm  -> rel_inf <= 1e-12
  2. GEMM portable route vs torch.mm  -> rel_inf <= 1e-12
  3. inverse_f64 identity residual    -> max|A@Ainv-I| <= 1e-10
  4. D3Q19 BGK 1-step mass conservation (own step) -> rel <= 1e-12

Writes a results JSON (zero hand-copied numbers).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import torch

GEMM_SHAPE = (19, 19, 257)
SEED = 20270101
GEMM_REL_TOL = 1e-12
INV_RESID_TOL = 1e-10
MASS_REL_TOL = 1e-12


def _rel_inf(out: torch.Tensor, ref: torch.Tensor) -> float:
    """Independent relative infinity-norm error."""
    num = float((out - ref).abs().max())
    den = max(float(ref.abs().max()), 1e-300)
    return num / den


def recompute_gemm() -> dict:
    from tensorlbm.kernels import small_k_gemm as smallk
    from tensorlbm.kernels import sme_f64_gemm as sme

    g = torch.Generator().manual_seed(SEED)
    k, m, n = GEMM_SHAPE
    a = torch.randn(k, m, generator=g, dtype=torch.float64)
    x = torch.randn(m, n, generator=g, dtype=torch.float64)
    ref = torch.mm(a, x)

    out_small = smallk.small_k_mm(a, x)
    rel_small = _rel_inf(out_small, ref) if out_small is not None else None

    out_port = sme.portable_f64_mm(a, x)
    rel_port = _rel_inf(out_port, ref)

    return {
        "shape": list(GEMM_SHAPE),
        "small_k_rel_inf": rel_small,
        "small_k_ok": (rel_small is not None and rel_small <= GEMM_REL_TOL),
        "portable_rel_inf": rel_port,
        "portable_ok": rel_port <= GEMM_REL_TOL,
        "tol": GEMM_REL_TOL,
    }


def recompute_inverse() -> dict:
    from tensorlbm.linalg_safe import inverse_f64

    rng = np.random.default_rng(SEED)
    w = rng.standard_normal((19, 19))
    a = w @ w.T + 19.0 * np.eye(19)
    a_inv = inverse_f64(a)
    resid = float(np.abs(a @ a_inv - np.eye(19)).max())
    return {
        "residual": resid,
        "ok": bool(np.isfinite(resid)) and resid <= INV_RESID_TOL,
        "tol": INV_RESID_TOL,
    }


def _bgk_step_own(f: torch.Tensor, nu: float = 0.05) -> torch.Tensor:
    """Own minimal D3Q19 BGK step (collision + periodic streaming).

    Uses production ``equilibrium3d`` / ``macroscopic3d`` / ``C`` but the
    step assembly is this file's own code.
    """
    from tensorlbm.d3q19 import C, equilibrium3d, macroscopic3d

    rho, ux, uy, uz = macroscopic3d(f)
    feq = equilibrium3d(rho, ux, uy, uz)
    omega = 1.0 / (3.0 * nu + 0.5)
    f_post = f + omega * (feq - f)
    c = C.to(f.device)
    f_stream = torch.empty_like(f_post)
    for i in range(f_post.shape[0]):
        cx, cy, cz = int(c[i, 0]), int(c[i, 1]), int(c[i, 2])
        if cx or cy or cz:
            f_stream[i] = torch.roll(f_post[i], shifts=(cx, cy, cz), dims=(2, 1, 0))
        else:
            f_stream[i] = f_post[i]
    return f_stream


def recompute_bgk_mass(grid: int = 16) -> dict:
    from tensorlbm.d3q19 import equilibrium3d

    rho = torch.ones(grid, grid, grid, dtype=torch.float64)
    ux = torch.full((grid, grid, grid), 0.02, dtype=torch.float64)
    uy = torch.zeros(grid, grid, grid, dtype=torch.float64)
    uz = torch.zeros(grid, grid, grid, dtype=torch.float64)
    feq = equilibrium3d(rho, ux, uy, uz)
    g = torch.Generator().manual_seed(SEED)
    p = torch.randn(19, grid, grid, grid, generator=g, dtype=torch.float64)
    p = p - p.mean(dim=0, keepdim=True)
    f0 = feq + 1e-6 * p
    m0 = float(f0.sum())
    f1 = _bgk_step_own(f0)
    m1 = float(f1.sum())
    rel = abs(m1 - m0) / max(abs(m0), 1e-300)
    finite = bool(torch.isfinite(f1).all())
    return {
        "grid": grid,
        "mass_rel_change": rel,
        "finite": finite,
        "ok": finite and rel <= MASS_REL_TOL,
        "tol": MASS_REL_TOL,
    }


def main() -> int:
    report = {
        "task_key": "theme-siteadapt-0101-1952-00",
        "torch_version": torch.__version__,
        "gemm": recompute_gemm(),
        "inverse": recompute_inverse(),
        "bgk_mass": recompute_bgk_mass(),
    }
    all_ok = (
        report["gemm"]["small_k_ok"]
        and report["gemm"]["portable_ok"]
        and report["inverse"]["ok"]
        and report["bgk_mass"]["ok"]
    )
    report["all_ok"] = all_ok
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
