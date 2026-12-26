"""Low-memory D3Q27 inference backend extracted from sphere_re100_d3q27.

Preserves the preregistered operation order and in-place mutation semantics.
Not an automatic differentiation backend; GPU memory and numerical evidence
must be rechecked after migration.
"""

from __future__ import annotations

import torch

from .d3q27 import OPPOSITE, C, W, equilibrium27, macroscopic27


def feq27_perq_into(feq: torch.Tensor, rho, ux, uy, uz) -> None:
    w = W.to(device=rho.device, dtype=rho.dtype)
    c = C.to(rho.device)
    u_sq = ux * ux + uy * uy + uz * uz
    one5 = 1.5 * u_sq
    for q in range(27):
        cx, cy, cz = float(c[q][0]), float(c[q][1]), float(c[q][2])
        cu = cx * ux
        cu = cu + cy * uy
        cu = cu + cz * uz
        t = 3.0 * cu
        t = 1.0 + t
        t3 = 4.5 * cu
        t3 = t3 * cu
        t = t + t3
        t = t - one5
        wr = float(w[q]) * rho
        torch.mul(wr, t, out=feq[q])


def collide27_inplace(f: torch.Tensor, tau: float) -> torch.Tensor:
    rho, ux, uy, uz = macroscopic27(f)
    feq = torch.empty_like(f)
    feq27_perq_into(feq, rho, ux, uy, uz)
    tmp = torch.sub(f, feq)
    del feq
    tmp.div_(tau)
    f.sub_(tmp)
    return f


def bb27_solid_scatter(f: torch.Tensor, solid: torch.Tensor) -> torch.Tensor:
    flat = f.reshape(27, -1)
    idx = solid.reshape(-1).nonzero(as_tuple=True)[0]
    if idx.numel() == 0:
        return f
    saved = flat[:, idx]
    opp = OPPOSITE.to(f.device)
    for q in range(27):
        flat[q, idx] = saved[opp[q]]
    return f


def far_field27_inplace(f: torch.Tensor, u_in: float) -> torch.Tensor:
    nz, ny, nx = f.shape[1:]
    dt = f.dtype

    def mk(shape, val):
        return torch.full(shape, val, dtype=dt, device=f.device)

    feq_in = equilibrium27(
        mk((nz, ny, 1), 1.0),
        mk((nz, ny, 1), u_in),
        mk((nz, ny, 1), 0.0),
        mk((nz, ny, 1), 0.0),
        device=f.device,
    )
    f[:, :, :, 0] = feq_in[:, :, :, 0]
    del feq_in
    f[:, :, :, -1] = f[:, :, :, -2]
    feq_y = equilibrium27(
        mk((nz, 1, nx), 1.0),
        mk((nz, 1, nx), u_in),
        mk((nz, 1, nx), 0.0),
        mk((nz, 1, nx), 0.0),
        device=f.device,
    )
    f[:, 0, :, :] = feq_y[:, 0, :, :]
    f[:, -1, :, :] = feq_y[:, -1, :, :]
    del feq_y
    feq_z = equilibrium27(
        mk((1, ny, nx), 1.0),
        mk((1, ny, nx), u_in),
        mk((1, ny, nx), 0.0),
        mk((1, ny, nx), 0.0),
        device=f.device,
    )
    f[:, :, 0, :] = feq_z[:, :, 0, :]
    f[:, :, -1, :] = feq_z[:, :, -1, :]
    del feq_z
    return f


def correct_mass27_inplace(f: torch.Tensor, target_mass: float) -> torch.Tensor:
    current = f.sum()
    if current.abs() < 1e-30:
        return f
    f.mul_(target_mass / current)
    return f
