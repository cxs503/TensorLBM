"""Minimal documented example of the differentiable fast path (AD_APP / T12).

This is the runnable companion of ``docs/theme_adapp_1229_2154_42_ad_fastpath_guide.md``.
It exercises the *solid + probe* path of :func:`tensorlbm.gemm_step.differentiable_step_gemm`
(the periodic-only path is covered by ``examples/theme_adapp_1229_1625_81_gemm_gradient.py``):

* a deterministic 10x10x10 D3Q19 float64 box with a hard solid sphere mask;
* a learnable scalar relaxation time ``tau`` (0-dim tensor, ``requires_grad=True``);
* ``STEPS`` differentiable GEMM steps with ``return_probe=True``;
* a drag-like differentiable objective: the x-momentum of the final probe field,
  ``J = sum_q c_x[q] * probe[q]``;
* the AD gradient ``dJ/dtau`` checked against centred finite differences at two
  predeclared step sizes (1e-4 and 1e-5), relative error <= 1e-6 in both;
* a negative control: the AD gradient must be nonzero.

Run from the repository root::

    PYTHONPATH=src python3 examples/theme_adapp_1229_2154_42_min_ad_example.py --output /tmp/min_ad.json

Exit code 0 means every predeclared gate passed; nonzero means the evidence JSON is
still written (when ``--output`` is given) but the contract failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tensorlbm.d3q19 import C, equilibrium3d  # noqa: E402
from tensorlbm.gemm_step import differentiable_step_gemm  # noqa: E402

SCHEMA = "tensorlbm.adapp.min-ad-example/v1"
GRID = (10, 10, 10)  # (nz, ny, nx)
STEPS = 20
TAU = 0.8
U_X = 0.04
SPHERE_RADIUS = 3.0
FD_STEPS = (1.0e-4, 1.0e-5)
GRADIENT_RTOL = 1.0e-6
NEGATIVE_CONTROL_MIN = 1.0e-12
SEED = 20261229


def solid_mask() -> torch.Tensor:
    """Boolean solid mask: a sphere of radius ``SPHERE_RADIUS`` centred in the box."""
    nz, ny, nx = GRID
    z, y, x = torch.meshgrid(
        torch.arange(nz, dtype=torch.float64),
        torch.arange(ny, dtype=torch.float64),
        torch.arange(nx, dtype=torch.float64),
        indexing="ij",
    )
    cz, cy, cx = (nz - 1) / 2.0, (ny - 1) / 2.0, (nx - 1) / 2.0
    r2 = (z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2
    return r2 <= SPHERE_RADIUS**2


def initial_field() -> torch.Tensor:
    """Deterministic near-equilibrium field: uniform stream plus a seeded perturbation."""
    nz, ny, nx = GRID
    gen = torch.Generator().manual_seed(SEED)
    rho = torch.ones(nz, ny, nx, dtype=torch.float64)
    ux = torch.full((nz, ny, nx), U_X, dtype=torch.float64)
    uy = torch.zeros(nz, ny, nx, dtype=torch.float64)
    uz = torch.zeros(nz, ny, nx, dtype=torch.float64)
    f = equilibrium3d(rho, ux, uy, uz)
    f = f + 1.0e-4 * torch.randn(19, nz, ny, nx, generator=gen, dtype=torch.float64)
    return f


def rollout(tau: float | torch.Tensor, mask: torch.Tensor, steps: int = STEPS):
    """Run ``steps`` differentiable GEMM steps; return ``(f_final, probe_final)``."""
    f = initial_field()
    probe = None
    for _ in range(steps):
        f, probe = differentiable_step_gemm(f, tau, mask=mask, return_probe=True)
    return f, probe


def objective(tau: float | torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Drag-like objective: x-momentum of the final probe field."""
    _, probe = rollout(tau, mask)
    cx = C[:, 0].to(dtype=probe.dtype).view(19, 1, 1, 1)
    return (probe * cx).sum()


def _relative_error(value: float, reference: float) -> float:
    return abs(value - reference) / max(abs(reference), 1.0e-30)


def _sha256_tensor(tensor: torch.Tensor) -> str:
    raw = tensor.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def run_example() -> dict[str, Any]:
    """Run the AD and FD evaluations and return the machine-readable evidence record."""
    t0 = time.perf_counter()
    mask = solid_mask()
    cx = C[:, 0].to(dtype=torch.float64).view(19, 1, 1, 1)

    tau = torch.tensor(TAU, dtype=torch.float64, requires_grad=True)
    loss = objective(tau, mask)
    grad_ad = float(torch.autograd.grad(loss, tau)[0].item())

    fd_rows = []
    with torch.no_grad():
        for eps in FD_STEPS:
            j_plus = float(objective(torch.tensor(TAU + eps, dtype=torch.float64), mask).item())
            j_minus = float(objective(torch.tensor(TAU - eps, dtype=torch.float64), mask).item())
            grad_fd = (j_plus - j_minus) / (2.0 * eps)
            rel = _relative_error(grad_ad, grad_fd)
            fd_rows.append(
                {
                    "eps": eps,
                    "j_plus": j_plus,
                    "j_minus": j_minus,
                    "grad_fd": grad_fd,
                    "relative_error": rel,
                    "pass": rel <= GRADIENT_RTOL,
                }
            )
        f_final, probe_final = rollout(torch.tensor(TAU, dtype=torch.float64), mask)

    wall_s = time.perf_counter() - t0
    loss_value = float(loss.detach().item())
    record: dict[str, Any] = {
        "schema": SCHEMA,
        "grid": list(GRID),
        "steps": STEPS,
        "tau": TAU,
        "u_x": U_X,
        "sphere_radius": SPHERE_RADIUS,
        "solid_cells": int(mask.sum().item()),
        "dtype": "float64",
        "loss": loss_value,
        "grad_ad": grad_ad,
        "fd": fd_rows,
        "gradient_nonzero": abs(grad_ad) > NEGATIVE_CONTROL_MIN,
        "all_pass": bool(
            math.isfinite(loss_value)
            and math.isfinite(grad_ad)
            and abs(grad_ad) > NEGATIVE_CONTROL_MIN
            and all(row["pass"] for row in fd_rows)
        ),
        "initial_field_sha256": _sha256_tensor(initial_field()),
        "final_field_sha256": _sha256_tensor(f_final),
        "final_probe_sha256": _sha256_tensor(probe_final),
        "wall_s": wall_s,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
    }
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=None, help="write the JSON record here")
    args = ap.parse_args(argv)

    record = run_example()
    text = json.dumps(record, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if record["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
