"""Regression tests for LBM-SPHERE-RE1000-SN (mission 30608, R3 solver fix).

Two case-implementation defects were identified and fixed in
``benchmarks/LBM-SPHERE-RE1000-SN/run.py``:

1. **Domain orientation (build_domain)**: the flow direction (x) must span
   ``(up+down)*D`` cells with the sphere centre at ``up*D`` from the inlet;
   the transverse y/z spans must be ``2*lat*D``.  The pre-fix code assigned
   ``(up+down)*D`` to the z-axis and ``2*lat*D`` to the x-axis, so the wake
   had only ``lat*D`` of downstream room (not ``down*D``) and the sphere sat
   off-centre in z.

2. **Solid-mask / BFL-wall consistency**: the repo-verified BFL sphere chain
   classifies a node solid when ``dist <= R**2`` (see
   ``compute_q_sphere``: ``nb_is_solid = dist_nb <= radius**2``).  The pre-fix
   run.py used the wet-node mask ``r2 <= (R-0.5)**2``, leaving the shell
   ``(R-0.5, R]`` as fluid *inside* the BFL wall — a 0.5-cell leak layer
   between the no-slip solid and the interpolated wall.

These tests fail on the pre-fix run.py and pass on the fixed one.
"""

from __future__ import annotations

import importlib.util
import inspect
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_PY = os.path.join(HERE, "..", "benchmarks", "LBM-SPHERE-RE1000-SN", "run.py")


def _load_run_module():
    """Load run.py as a module (it is a script, not a package)."""
    spec = importlib.util.spec_from_file_location("sphere_re1000_sn_run", RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


run_mod = _load_run_module()


def test_build_domain_flow_axis_length():
    """x (flow) axis must be (up+down)*D; y/z must be 2*lat*D.

    Pre-fix: build_domain returned nz=(up+down)*D, nx=2*lat*D (swapped),
    so the wake had only lat*D downstream room instead of down*D.
    """
    D, lat, up, down = 24, 3.0, 3.0, 5.0
    nz, ny, nx = run_mod.build_domain(D, lat, up, down)
    assert nx == int(round((up + down) * D)), (
        f"flow-axis (x) length {nx} != (up+down)*D = {int(round((up + down) * D))}"
    )
    assert ny == int(round(2 * lat * D)), (
        f"transverse (y) length {ny} != 2*lat*D = {int(round(2 * lat * D))}"
    )
    assert nz == int(round(2 * lat * D)), (
        f"transverse (z) length {nz} != 2*lat*D = {int(round(2 * lat * D))}"
    )
    # Asymmetric up/down must be honoured: down > up  =>  nx > 2*up*D
    assert nx > 2 * up * D, "downstream room not larger than upstream room"


def test_build_domain_transverse_centred():
    """Sphere centre (lat*D, lat*D) must be the transverse domain centre.

    Pre-fix: nz=(up+down)*D put the z-centre at (up+down)*D/2 while the
    sphere sat at cz=lat*D -> off-centre sphere in z.
    """
    D, lat, up, down = 24, 3.0, 3.0, 5.0
    nz, ny, nx = run_mod.build_domain(D, lat, up, down)
    cy, cz = lat * D, lat * D
    assert abs(cy - ny / 2.0) < 1e-9, f"y-centre {cy} != domain centre {ny / 2}"
    assert abs(cz - nz / 2.0) < 1e-9, f"z-centre {cz} != domain centre {nz / 2}"
    # x-centre at up*D from inlet, down*D from outlet
    cx = up * D
    assert abs((nx - cx) - down * D) < 1e-9, (
        f"downstream room {nx - cx} != down*D = {down * D}"
    )


def test_solid_mask_covers_bfl_wall():
    """run.py's solid mask must be the repo BFL convention (r2 < R**2),
    covering the (R-0.5, R] shell that the pre-fix wet-node mask left as a
    0.5-cell fluid leak layer inside the BFL wall.
    """
    src = inspect.getsource(run_mod.run_case)
    # The fixed expression must be present
    assert "solid = r2 < R_lb**2" in src, (
        "run.py solid mask is not the repo BFL convention (r2 < R**2)"
    )
    # The pre-fix wet-node expression must be absent
    assert "(R_lb - 0.5)" not in src, (
        "run.py still uses the wet-node mask (R-0.5) — pre-fix defect"
    )
    # Mathematical sanity: the (R-0.5, R] shell is non-empty; the fixed mask
    # covers it, the wet-node mask does not.
    D, lat, up, down = 24, 3.0, 3.0, 5.0
    nz, ny, nx = run_mod.build_domain(D, lat, up, down)
    R = 0.5 * D
    cx, cy, cz = up * D, lat * D, lat * D
    zz, yy, xx = torch.meshgrid(
        torch.arange(nz), torch.arange(ny), torch.arange(nx), indexing="ij"
    )
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2
    shell = (r2 > (R - 0.5) ** 2) & (r2 < R**2)
    assert int(shell.sum()) > 0, "sanity: the (R-0.5, R] shell must be non-empty"
    solid_fixed = r2 < R**2
    solid_wetnode = r2 <= (R - 0.5) ** 2
    assert int((shell & solid_fixed).sum()) == int(shell.sum()), (
        "fixed mask must cover the (R-0.5, R] shell"
    )
    assert int((shell & ~solid_wetnode).sum()) == int(shell.sum()), (
        "wet-node mask leaves the (R-0.5, R] shell as fluid (pre-fix defect)"
    )
