"""Regression test for LBM-IB3D-MDF-SPHERE-RE100 benchmark."""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tensorlbm.d3q19 import C, W, equilibrium3d, macroscopic3d
from tensorlbm.solver3d import collide_trt3d, stream3d_gather


def run_quick_sphere():
    """Run a quick sphere drag case for regression testing."""
    N = 32
    D = 16
    Re = 100
    xi = 3
    steps = 200
    device = torch.device("cpu")
    dtype = torch.float64

    nz, ny, nx = N, N, N
    center = (N / 2, N / 2, N / 2)
    radius = D / 2.0

    U = 0.01
    nu = U * D / Re
    tau = 3.0 * nu + 0.5

    z = torch.arange(nz, dtype=dtype).view(nz, 1, 1)
    y = torch.arange(ny, dtype=dtype).view(1, ny, 1)
    x = torch.arange(nx, dtype=dtype).view(1, 1, nx)
    dist = torch.sqrt((z - center[0]) ** 2 + (y - center[1]) ** 2 + (x - center[2]) ** 2)
    phi = 0.5 * (1.0 - torch.tanh((dist - radius) / (xi / 2.0)))

    rho0 = torch.ones((nz, ny, nx), dtype=dtype, device=device)
    f = equilibrium3d(
        rho0, torch.zeros_like(rho0), torch.zeros_like(rho0), torch.zeros_like(rho0), device=device
    ).to(dtype)

    cs2 = 1.0 / 3.0
    c = C.to(device, dtype)
    w = W.to(device, dtype).view(19, 1, 1, 1)
    dt = 1.0

    for step in range(steps):
        f = collide_trt3d(f, tau, lambda_trt=3.0 / 16.0)
        f = stream3d_gather(f)

        rho, ux, uy, uz = macroscopic3d(f)
        u_fluid = torch.stack([ux, uy, uz])
        u_target = torch.zeros_like(u_fluid)

        F_x = rho * U / (3.0 * tau)
        F_body = torch.stack([F_x, torch.zeros_like(F_x), torch.zeros_like(F_x)])
        cu_body = (
            c[:, 0].view(19, 1, 1, 1) * F_body[0]
            + c[:, 1].view(19, 1, 1, 1) * F_body[1]
            + c[:, 2].view(19, 1, 1, 1) * F_body[2]
        ) / cs2
        f += w * cu_body * dt

        F_mdf = 0.1 * phi.unsqueeze(0) * (u_target - u_fluid) / dt
        cu_mdf = (
            c[:, 0].view(19, 1, 1, 1) * F_mdf[0]
            + c[:, 1].view(19, 1, 1, 1) * F_mdf[1]
            + c[:, 2].view(19, 1, 1, 1) * F_mdf[2]
        ) / cs2
        f += w * cu_mdf * dt

        if torch.isnan(f).any():
            return float("nan")

    return 1.0  # Placeholder: if we reach here without NaN, test passes


def test_sphere_drag_stability():
    """Check that the solver does not diverge (no NaN) for short run."""
    Cd = run_quick_sphere()
    print(
        f"Quick regression result: {'stable' if not torch.isnan(torch.tensor(Cd)) else 'unstable'}"
    )
    assert not torch.isnan(torch.tensor(Cd)), "Solver diverged (NaN detected)"
    print("PASS: sphere drag stability test passed.")


if __name__ == "__main__":
    test_sphere_drag_stability()
