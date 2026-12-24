"""Pinned contracts of :mod:`tensorlbm.suboff_fast_cpu` (fast CPU SUBOFF forward solver).

The module re-associates the production soft-geometry chain of
:mod:`tensorlbm.autograd_path` (``differentiable_step(..., soft=...)`` followed by
``obstacle_force``) into GEMM form; the reference here is that chain driven with a fixed
fluid weight.  Pinned:

* the slab fluid weight is bit-for-bit the slab of the full-grid weight (SDF -> sigmoid
  mapping of ``tensorlbm.diff_voxelize.suboff_component_sdfs``), uneven splits included;
* the fast solver agrees with the production chain: state and drag relative differences
  below 1e-5 after 1 and 3 steps (the only differences are GEMM summation-order round-off);
* the process count does not change the result (P = 1, 2, 3 within 1e-6);
* ``--init rest`` (solid interior at rest) matches the production chain started from the same
  blended field, and its first-step force is below the uniform one (the uniform field carries frozen
  free-stream momentum inside the hull, which is what the option removes);
* the CLI runs as a module and writes the declared outputs.

The solver is always run in a subprocess: the driver never imports torch and the workers are spawned
and pinned before they import it (BLAS thread counts and NUMA affinity are set up first).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from tensorlbm.autograd_path import (
    InletSpec,
    OutletSpec,
    WallSpec,
    differentiable_step,
    obstacle_force,
)
from tensorlbm.d3q19 import C as C3D
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.diff_voxelize import (
    _SUBOFF_L_FT,
    DIFF_PARAM_NAMES,
    DiffParams,
    suboff_component_sdfs,
)
from tensorlbm.gemm_step import C
from tensorlbm.suboff_fast_cpu import BASE_MULTS, SuboffGrid, fluid_weight_slab

L = 20.0  # 42 x 42 x 120 cells: small enough for CI, the hull resolves (w_min < 0.1)
U_IN, EPS, RE = 0.06, 0.5, 1000.0


class _FixedWeight:
    """Minimal SoftGeometry: the production step only calls ``fluid_weight(nz, ny, nx, dtype=, device=)``."""

    def __init__(self, w: torch.Tensor) -> None:
        self._w = w

    def fluid_weight(self, nz: int, ny: int, nx: int, dtype=None, device=None) -> torch.Tensor:
        assert (nz, ny, nx) == tuple(self._w.shape)
        return self._w


def _production_weight(grid: SuboffGrid) -> torch.Tensor:
    """The production SDF -> weight mapping, written out (fixed-weight path of the SUBOFF geometry)."""
    params = DiffParams.from_values(
        BASE_MULTS, requires_grad=False, device="cpu", dtype=torch.float32
    )
    phi = suboff_component_sdfs(
        grid=grid, params=params, smooth_k=0.01, device="cpu", dtype=torch.float32
    )["hull"]
    ratio = phi / (float(_SUBOFF_L_FT) / float(grid.length)) / EPS
    w = torch.sigmoid(ratio)
    return torch.where(
        ratio > 30.0, torch.ones_like(w), torch.where(ratio < -30.0, torch.zeros_like(w), w)
    ).detach()


def _initial_field(grid: SuboffGrid, w: torch.Tensor, init: str) -> torch.Tensor:
    """Production uniform field, or for ``init="rest"`` the band at ``w feq(u_in) + (1-w) feq(0)``."""
    nz, ny, nx = grid.nz, grid.ny, grid.nx
    shape = (nz, ny, nx)
    rho, zero = torch.full(shape, 1.0), torch.zeros(shape)
    f = equilibrium3d(rho, torch.full(shape, U_IN), zero, zero)
    if init == "rest":
        f = w * f + (1.0 - w) * equilibrium3d(rho, zero, zero, zero)
    return f


def _reference(
    grid: SuboffGrid, w: torch.Tensor, steps: int, init: str = "uniform"
) -> tuple[np.ndarray, np.ndarray]:
    """Production chain: ``steps`` x (differentiable_step + obstacle_force) from the ``init`` field."""
    soft = _FixedWeight(w)
    inlet = InletSpec(ux=U_IN, uy=0.0, uz=0.0, rho0=1.0, method="equilibrium")
    outlet, walls = OutletSpec(method="copy"), WallSpec(method="free-slip")
    f = _initial_field(grid, w, init)
    tau = 0.5 + 3.0 * U_IN * grid.L / RE
    hist = []
    with torch.no_grad():
        for _ in range(steps):
            f, probe = differentiable_step(
                f, tau, None, return_probe=True, inlet=inlet, outlet=outlet, walls=walls, soft=soft
            )
            hist.append(obstacle_force(probe, 1.0 - w).tolist())
    return f.detach().numpy(), np.array(hist)


def _run_fast(
    tmp, P: int, steps: int, init: str = "uniform"
) -> tuple[dict, np.ndarray, np.ndarray]:
    """``python -m tensorlbm.suboff_fast_cpu`` in a subprocess; returns (summary, final state, fx history)."""
    env = dict(os.environ)
    pkg_root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    env["PYTHONPATH"] = pkg_root + os.pathsep + env.get("PYTHONPATH", "")
    name = f"P{P}_{init}"
    f_file, fx_file = str(tmp / f"f_{name}.npy"), str(tmp / f"fx_{name}.txt")
    cmd = [
        sys.executable,
        "-m",
        "tensorlbm.suboff_fast_cpu",
        "--L",
        str(L),
        "--P",
        str(P),
        "--threads",
        "2",
        "--pin",
        "none",
        "--steps",
        str(steps),
        "--log-every",
        "1",
        "--dump-final",
        f_file,
        "--fx-file",
        fx_file,
        "--init",
        init,
        "--tag",
        name,
    ]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    sres = [json.loads(line[5:]) for line in r.stdout.splitlines() if line.startswith("SRES ")]
    assert len(sres) == 1 and r.stdout.rstrip().endswith("SDONE"), r.stdout[-2000:]
    return sres[0], np.load(f_file), np.loadtxt(fx_file, ndmin=2)


@pytest.fixture(scope="module")
def case() -> tuple[SuboffGrid, np.ndarray]:
    torch.set_num_threads(2)
    grid = SuboffGrid.big(L)
    return grid, fluid_weight_slab(grid, BASE_MULTS, EPS)[0]


def test_d3q19_order_matches_tensorlbm() -> None:
    assert C == C3D.tolist()
    assert set(BASE_MULTS) <= set(DIFF_PARAM_NAMES)


def test_slab_weight_is_the_full_weight_slice(case) -> None:
    grid, w_full = case
    assert np.array_equal(w_full, _production_weight(grid).numpy())
    assert 0.0 <= w_full.min() and w_full.max() <= 1.0
    assert 0 < (w_full < 1.0).sum() < w_full.size  # the hull sits inside the grid
    base, rem = divmod(grid.nz, 3)
    z0 = 0
    for rank in range(3):
        nzl = base + (1 if rank < rem else 0)
        w_slab, r_over_l = fluid_weight_slab(grid.slab(z0, nzl), BASE_MULTS, EPS)
        assert np.array_equal(w_slab, w_full[z0 : z0 + nzl])
        z0 += nzl
    assert r_over_l == pytest.approx(
        float(DiffParams.from_values(BASE_MULTS, device="cpu").r_over_l), rel=1e-6
    )


@pytest.mark.parametrize("steps", [1, 3])
def test_matches_production_chain(case, tmp_path, steps) -> None:
    grid, w = case
    rec, f_fast, fx_fast = _run_fast(tmp_path, P=1, steps=steps)
    assert rec["grid"] == [grid.nz, grid.ny, grid.nx] and rec["finite"]
    assert rec["init"] == "uniform"  # the default is the production field
    assert rec["tau"] == pytest.approx(0.5 + 3.0 * U_IN * L / RE, abs=1e-6)
    f_ref, fx_ref = _reference(grid, torch.from_numpy(w), steps)
    assert f_fast.shape == f_ref.shape == (19, grid.nz, grid.ny, grid.nx)
    assert np.abs(f_fast - f_ref).max() / np.abs(f_ref).max() < 1e-5
    assert fx_fast[:, 1:].shape == fx_ref.shape
    assert fx_fast[:, 0].tolist() == list(range(1, steps + 1))
    assert np.abs(fx_fast[:, 1:] - fx_ref).max() / np.abs(fx_ref[:, 0]).max() < 1e-5


def test_process_count_does_not_change_the_result(case, tmp_path) -> None:
    grid, w = case
    rec1, f1, fx1 = _run_fast(tmp_path, P=1, steps=3)
    for P in (2, 3):  # even and uneven slabs (nz = 42)
        recP, fP, fxP = _run_fast(tmp_path, P=P, steps=3)
        assert recP["P"] == P and recP["finite"]
        assert np.abs(fP - f1).max() / np.abs(f1).max() < 1e-6
        assert np.abs(fxP[:, 1:] - fx1[:, 1:]).max() / np.abs(fx1[:, 1]).max() < 1e-6


def test_rest_init_matches_reference_and_removes_the_interior_transient(case, tmp_path) -> None:
    grid, w = case
    rec_u, _, fx_u = _run_fast(tmp_path, P=1, steps=3)
    rec_r, f_r, fx_r = _run_fast(tmp_path, P=1, steps=3, init="rest")
    assert rec_r["init"] == "rest"
    f_ref, fx_ref = _reference(grid, torch.from_numpy(w), 3, init="rest")
    assert np.abs(f_r - f_ref).max() / np.abs(f_ref).max() < 1e-5
    assert fx_r[:, 0].tolist() == [1, 2, 3]
    assert np.abs(fx_r[:, 1:] - fx_ref).max() / np.abs(fx_ref[:, 0]).max() < 1e-5
    assert 0.0 < fx_r[0, 1] < fx_u[0, 1]
