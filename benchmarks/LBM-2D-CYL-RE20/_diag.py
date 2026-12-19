#!/usr/bin/env python3
"""Diagnose BFL q values and cut-link stats at small D."""

import torch

from tensorlbm.boundary.interpolated_bounce_back import interpolated_bounce_back
from tensorlbm.d2q9 import OPPOSITE, C, equilibrium
from tensorlbm.solver import collide_bgk, stream


def cylinder_mask(nx, ny, cx, cy, radius, device):
    yy, xx = torch.meshgrid(
        torch.arange(ny, device=device, dtype=torch.float32),
        torch.arange(nx, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return (xx - cx) ** 2 + (yy - cy) ** 2 < (radius - 0.01) ** 2


def cylinder_sdf(nx, ny, cx, cy, radius, device):
    yy, xx = torch.meshgrid(
        torch.arange(ny, device=device, dtype=torch.float32),
        torch.arange(nx, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) - (radius - 0.01)


D = 10
Re = 20.0
u_in = 0.05
nu = u_in * D / Re
tau = 0.5 + 3.0 * nu
device = torch.device("cpu")
nx, ny = int(25 * D), int(12 * D)
x_cyl, y_cyl = 5.0 * D, ny / 2.0
radius = D / 2.0
solid = cylinder_mask(nx, ny, x_cyl, y_cyl, radius, device)
sdf = cylinder_sdf(nx, ny, x_cyl, y_cyl, radius, device)
rho0 = torch.ones((ny, nx), device=device)
f = equilibrium(rho0, torch.full_like(rho0, u_in), torch.zeros_like(rho0))
f_rest = equilibrium(rho0, torch.zeros_like(rho0), torch.zeros_like(rho0))
f = torch.where(solid.unsqueeze(0), f_rest, f)

# Run a few steps to get a realistic state
for step in range(1, 50):
    f = collide_bgk(f, tau)
    f_pre = f.clone()
    f = stream(f)
    f = interpolated_bounce_back(
        f, f_pre, sdf, solid, C.to(device), OPPOSITE.to(device), return_report=True
    )
    if isinstance(f, tuple):
        f, rep = f
    if step == 1:
        print(
            f"step 1 report: cut={rep.cut_links} interp={rep.interpolated_links} fallback={rep.fallback_links} q_min={rep.q_min:.4f} q_max={rep.q_max:.4f} q_mean={rep.q_mean:.4f}"
        )

# Count solid cells and boundary cells
n_solid = int(solid.sum().item())
# boundary cells = solid cells with at least one fluid neighbor
from tensorlbm.d2q9 import C as C2

fluid = ~solid
n_boundary = 0
for i in range(1, 9):
    shift = tuple(int(v) for v in reversed(C2[i].tolist()))
    nb_solid = torch.roll(solid, tuple(-v for v in shift), dims=(0, 1))
    link = fluid & nb_solid
    n_boundary += int(link.sum().item())
print(f"n_solid={n_solid} n_boundary_links={n_boundary}")

# Check interior solid cells (no fluid neighbor)
interior = solid.clone()
for i in range(1, 9):
    shift = tuple(int(v) for v in reversed(C2[i].tolist()))
    nb_fluid = torch.roll(fluid, tuple(-v for v in shift), dims=(0, 1))
    interior = interior & ~nb_fluid
print(f"n_interior_solid={int(interior.sum().item())}")

# Check mirror symmetry at interior solid cells after a few steps
# (run the standard approach: collide, stream, bounce-back)
f2 = equilibrium(rho0, torch.full_like(rho0, u_in), torch.zeros_like(rho0))
f2 = torch.where(solid.unsqueeze(0), f_rest, f2)
from tensorlbm.boundaries import bounce_back_cells

for step in range(1, 50):
    f2 = collide_bgk(f2, tau)
    f2 = stream(f2)
    f2 = bounce_back_cells(f2, solid)
# Check mirror symmetry
diff = (f2 - f2[OPPOSITE.to(device)]).abs()
print(
    f"BB: max mirror diff at interior solid = {diff[:, interior].max().item() if interior.any() else 0:.6f}"
)
print(f"BB: max mirror diff at all solid = {diff[:, solid].max().item()}")

# Now check with BFL-only (no pre-bounce-back)
f3 = equilibrium(rho0, torch.full_like(rho0, u_in), torch.zeros_like(rho0))
f3 = torch.where(solid.unsqueeze(0), f_rest, f3)
for step in range(1, 50):
    f3 = collide_bgk(f3, tau)
    f3_pre = f3.clone()
    f3 = stream(f3)
    f3 = interpolated_bounce_back(f3, f3_pre, sdf, solid, C.to(device), OPPOSITE.to(device))
diff3 = (f3 - f3[OPPOSITE.to(device)]).abs()
print(
    f"BFL-only: max mirror diff at interior solid = {diff3[:, interior].max().item() if interior.any() else 0:.6f}"
)
print(f"BFL-only: max mirror diff at all solid = {diff3[:, solid].max().item()}")
