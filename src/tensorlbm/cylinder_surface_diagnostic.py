"""Independent exploratory wall traction diagnostic for stationary planar cylinders.

Uses analytic-circle radial probes with fluid-only bilinear interpolation.
Not a replacement for the exact kinetic force observers or an admission gate.
All quantities are in lattice units per unit periodic span.
"""
from __future__ import annotations

import math

import torch


def reconstruct_cylinder_surface_traction(
    density: torch.Tensor,
    velocity_xy: torch.Tensor,
    *,
    center_xy: tuple[float, float],
    radius: float,
    kinematic_viscosity: float,
    lattice_speed: float,
    offsets: tuple[float, float] = (1.5, 2.5),
    samples: int = 720,
) -> dict:
    """Integrate pressure, tangential shear and estimated normal viscous traction.

    Pressure uses linear extrapolation of the two density probes (p=rho/3).
    The normal velocity derivative is a no-slip quadratic fit through zero
    wall velocity and the two probe velocities. The normal viscous term is
    the incompressible Newtonian stress 2*mu*du_n/dn (not a bulk-viscosity
    model). Offsets are measured in lattice cells. Probe sensitivity and
    closure against kinetic forces must be reported separately.
    """
    if density.ndim != 2 or velocity_xy.shape != (2, *density.shape):
        raise ValueError("expected density (ny,nx) and velocity (2,ny,nx)")
    if density.device != velocity_xy.device:
        raise ValueError("density and velocity must share a device")
    cx, cy = center_xy
    a, b = offsets
    if not all(math.isfinite(x) for x in (cx, cy, radius, kinematic_viscosity, lattice_speed, a, b)):
        raise ValueError("non-finite geometry or physical parameters")
    if not (radius > 0 and kinematic_viscosity > 0 and lattice_speed > 0 and math.sqrt(2) < a < b and samples >= 16):
        raise ValueError("invalid cylinder diagnostic parameters or probe offsets")
    ny, nx = density.shape
    if not (cx-radius-b >= 0 and cy-radius-b >= 0 and cx+radius+b < nx-1 and cy+radius+b < ny-1):
        raise ValueError("probe circle must fit strictly inside the grid")
    dev = density.device
    angle = torch.arange(samples, device=dev, dtype=torch.float64) * (2*math.pi/samples)
    normal = torch.stack((angle.cos(), angle.sin()))
    tangent = torch.stack((-normal[1], normal[0]))
    fields = torch.cat((density.double()[None], velocity_xy.double()), dim=0)

    def probe(distance):
        x, y = cx + (radius+distance)*normal[0], cy + (radius+distance)*normal[1]
        ix, iy = x.floor().long(), y.floor().long()
        wx, wy = x-ix, y-iy
        values = torch.zeros((3,samples), dtype=torch.float64, device=dev)
        for dx, dy, weight in (
            (0,0,(1-wx)*(1-wy)), (1,0,wx*(1-wy)),
            (0,1,(1-wx)*wy), (1,1,wx*wy),
        ):
            # All four donors must be fluid. No frozen-solid contamination,
            # silent extrapolation or interpolation through the wall.
            if bool((((ix+dx-cx)**2+(iy+dy-cy)**2) <= radius**2).any()):
                raise ValueError("radial probe contains a solid donor")
            donor = fields[:,iy+dy,ix+dx]
            if not bool(torch.isfinite(donor).all()) or bool((donor[0] <= 0).any()):
                raise ValueError("invalid fluid donor")
            values += donor*weight
        return values

    near, far = probe(a), probe(b)
    rho_wall = (b*near[0]-a*far[0])/(b-a)
    if not bool((rho_wall > 0).all()):
        raise ValueError("non-positive extrapolated wall density")
    derivative = (b*b*near[1:]-a*a*far[1:])/(a*b*(b-a))
    mu = kinematic_viscosity*rho_wall
    pressure = (rho_wall-1.0)/3.0
    pressure_traction = -pressure*normal
    shear_traction = mu*(derivative*tangent).sum(0)*tangent
    normal_traction = 2*mu*(derivative*normal).sum(0)*normal
    scale = (2*math.pi*radius/samples)/(0.5*lattice_speed**2*2*radius)

    def coefficient(traction):
        return (traction.sum(1)*scale).tolist()

    p, s, n = map(coefficient, (pressure_traction, shear_traction, normal_traction))
    return {
        "schema": "tensorlbm-cylinder-surface-traction-diagnostic-v1",
        "offsets": list(offsets), "angular_samples": samples,
        "pressure_coefficient_xy": p, "shear_coefficient_xy": s,
        "normal_viscous_coefficient_xy": n,
        "total_coefficient_xy": [p[i]+s[i]+n[i] for i in range(2)],
        "wall_density_range": [float(rho_wall.min()), float(rho_wall.max())],
        "maximum_normal_velocity_gradient": float((derivative*normal).sum(0).abs().max()),
        "physical_admission": False,
    }
