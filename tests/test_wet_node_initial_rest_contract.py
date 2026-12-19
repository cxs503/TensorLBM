#!/usr/bin/env python3
"""Regression test: wet-node MEM must return ~0 on the initial state
(free-stream fluid + body at rest), per the momentum_exchange_wet_node
contract.  The m33213/RE400 case failed because run.py initialised ALL
cells (including the solid body) at the free-stream equilibrium u=u_in,
which makes the wet-node report a spurious Cd~104 on step 0.

This test is the *discriminating* regression: it fails on the buggy
initialisation (body at free-stream) and passes on the corrected one
(body at rest).
"""

from __future__ import annotations

import math

import torch

from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.momentum_exchange import momentum_exchange_wet_node


def _sphere_solid(nx, ny, nz, cx, cy, cz, r, dev):
    z = torch.arange(nz, dtype=torch.float32, device=dev) + 0.5
    y = torch.arange(ny, dtype=torch.float32, device=dev) + 0.5
    x = torch.arange(nx, dtype=torch.float32, device=dev) + 0.5
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    return ((xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2) < r * r


def _wet_cd_on_initial(D, u_in, body_at_rest):
    R = D / 2.0
    nx, ny, nz = int(8 * D), int(7 * D), int(7 * D)
    cx, cy, cz = nx / 2.0, ny / 2.0, nz / 2.0
    dev = torch.device("cpu")
    solid = _sphere_solid(nx, ny, nz, cx, cy, cz, R, dev)
    ones = torch.ones(nz, ny, nx, dtype=torch.float32, device=dev)
    u = torch.full((nz, ny, nx), u_in, dtype=torch.float32, device=dev)
    if body_at_rest:
        u[solid] = 0.0
    f = equilibrium3d(
        ones,
        u,
        torch.zeros(nz, ny, nx, dtype=torch.float32, device=dev),
        torch.zeros(nz, ny, nx, dtype=torch.float32, device=dev),
        device=dev,
    )
    fwet = momentum_exchange_wet_node(f, solid)
    A = math.pi * R * R
    dpS = 0.5 * u_in**2 * A
    return float(fwet[0]) / dpS


def test_wet_node_initial_rest_body_is_zero():
    """Contract: with the body at rest the wet-node MEM is ~0 on step 0."""
    for D in (8, 16):
        cd = _wet_cd_on_initial(D, u_in=0.05, body_at_rest=True)
        assert abs(cd) < 1e-3, f"D={D}: wet-node Cd on rest-body init = {cd} (expected ~0)"


def test_wet_node_initial_free_stream_body_is_spurious():
    """Bug capture: with the body at the free-stream the wet-node is ~104."""
    cd = _wet_cd_on_initial(8, u_in=0.05, body_at_rest=False)
    assert cd > 50.0, f"D=8: wet-node Cd on free-stream-body init = {cd} (expected spurious ~104)"
