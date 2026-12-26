"""CPU D2Q9 BGK and BFL section sensitivities for a given contour table."""

import ctypes as ct
import time
from pathlib import Path

import numpy as np
import torch
from tensorlbm._boundary_primitives import bfl_interpolate
from tensorlbm.d2q9 import OPPOSITE, C, equilibrium

from tensorlbm.section_links import section_links


def read(path):
    with Path(path).open() as stream:
        if stream.readline().strip() != "x,y,dydz,dydt":
            raise ValueError("invalid header")
    data = np.loadtxt(path, skiprows=1, delimiter=",", ndmin=2)
    if data.shape[1] != 4 or not np.isfinite(data).all():
        raise ValueError("expected x,y,dydz,dydt")
    return torch.from_numpy(data.copy()).T.contiguous()


def prepare(data, n, shift, axis):
    x, h, dz, dt = data

    def setup(height):
        links = section_links(x, height, n, shift)
        q = links.q
        z = torch.zeros_like(q)
        alpha = bfl_interpolate(q, torch.ones_like(q), z, z, q < 0.5, q >= 0.5)
        return links, alpha

    links, alpha = setup(h)
    derivative = torch.zeros_like(alpha)
    if axis:
        _, derivative = torch.autograd.functional.jvp(
            lambda height: setup(height)[1], h, {"z": dz, "t": dt}[axis]
        )
    i, p, rear, q = links.i, links.p, links.rear, links.q
    size = links.solid.numel()
    donor = torch.where(q < 0.5, i * size + rear, OPPOSITE[i] * size + p)
    idx = torch.stack((i, p, donor), 1).int().contiguous().numpy()
    coeff = torch.stack((alpha, derivative), 1).detach().contiguous().numpy()
    return links, idx, coeff


def advance(lib, packed, steps, u=0.075, re=40.0, dual=False, ramp=30.0):
    links, idx, coeff = packed
    ny, nx = links.solid.shape
    n = (ny - 1) // 4
    tau = 0.5 + 3 * u * n / re
    if (
        not 0 < u < 0.2
        or not np.isfinite(tau)
        or tau <= 0.5
        or not 0 <= ramp <= 100
        or not 1 <= steps <= 1000000
        or ramp * n / u > 2**31 - 1
        or idx.shape != (len(links.i), 3)
        or coeff.shape != (len(idx), 2)
        or not np.isfinite(coeff).all()
        or (idx < 0).any()
        or (idx[:, 0] >= 9).any()
        or (idx[:, 1] >= nx * ny).any()
        or (idx[:, 2] >= 9 * nx * ny).any()
    ):
        raise ValueError("invalid CPU solve or link indices")
    state = initial(links, 0.0 if ramp else u).numpy()
    cells = links.solid.flatten().nonzero().flatten().int().contiguous().numpy()
    history = np.empty((steps, 3))
    fn = lib.advance
    iarr = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    darr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = (
        [ct.c_int] * 5 + [ct.c_double] * 2 + [ct.c_int, iarr, darr, ct.c_int, iarr, darr, darr]
    )
    fn.restype = ct.c_int
    if fn(
        int(dual),
        nx,
        ny,
        steps,
        round(ramp * n / u),
        u,
        tau,
        len(idx),
        idx,
        coeff,
        len(cells),
        cells,
        state,
        history,
    ):
        raise RuntimeError("native solver failed")
    if not (np.isfinite(history).all() and np.isfinite(state).all() and state.min() > 0):
        raise ArithmeticError("unstable populations")
    return history * (2 / (n * u * u)), state


def initial(links, u):
    rho = torch.ones(links.solid.shape, dtype=torch.float64)
    return equilibrium(rho, (~links.solid).double() * u, torch.zeros_like(rho)).contiguous()


def report(lib, data, n=24, shift=0.37, axis=None, u=0.075, tot=50.0, re=40.0):
    start = time.perf_counter()
    packed = prepare(data, n, shift, axis)
    links, idx, coeff = packed
    steps = round(tot * n / u)
    hist, state = advance(lib, packed, steps, u, re, bool(axis))
    window = round(10 * n / u)
    rho = state.sum(0)
    jx = (state * C[:, 0, None, None].numpy()).sum(0)
    ux = jx / rho
    flux = ux[1:-1].sum(0) + 0.5 * (ux[0] + ux[-1])
    avg = hist[-window:].mean(0)
    return dict(
        n=n,
        shift=shift,
        axis=axis,
        u=u,
        re=re,
        steps=steps,
        seconds=time.perf_counter() - start,
        count=len(idx),
        cd=avg[0],
        cl=avg[1],
        gradient=avg[2] if axis else None,
        prev=hist[-2 * window : -window, 0].mean(),
        std=hist[-window:, 0].std(),
        flux_error=flux[-1] / flux[0] - 1,
        rho=[rho.min(), rho.max()],
        branch_gap=float((links.q - 0.5).abs().min()),
        endpoint_gap=float(torch.minimum(links.q, 1 - links.q).min()),
    )
