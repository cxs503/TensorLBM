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
    kinetic_stress_xy: torch.Tensor | None = None,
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
    if kinetic_stress_xy is not None:
        if kinetic_stress_xy.shape != (2,2,*density.shape) or kinetic_stress_xy.device != dev:
            raise ValueError("kinetic stress must be (2,2,ny,nx) on the same device")
        fields = torch.cat((fields, kinetic_stress_xy.double().reshape(4,ny,nx)), dim=0)

    def probe(distance):
        x, y = cx + (radius+distance)*normal[0], cy + (radius+distance)*normal[1]
        ix, iy = x.floor().long(), y.floor().long()
        wx, wy = x-ix, y-iy
        values = torch.zeros((fields.shape[0],samples), dtype=torch.float64, device=dev)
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
    derivative = (b*b*near[1:3]-a*a*far[1:3])/(a*b*(b-a))
    mu = kinematic_viscosity*rho_wall
    pressure = (rho_wall-1.0)/3.0
    pressure_traction = -pressure*normal
    shear_traction = mu*(derivative*tangent).sum(0)*tangent
    normal_traction = 2*mu*(derivative*normal).sum(0)*normal
    scale = (2*math.pi*radius/samples)/(0.5*lattice_speed**2*2*radius)

    def coefficient(traction):
        return (traction.sum(1)*scale).tolist()

    p, s, n = map(coefficient, (pressure_traction, shear_traction, normal_traction))
    result = {
        "schema": "tensorlbm-cylinder-surface-traction-diagnostic-v1",
        "offsets": list(offsets), "angular_samples": samples,
        "pressure_coefficient_xy": p, "shear_coefficient_xy": s,
        "normal_viscous_coefficient_xy": n,
        "total_coefficient_xy": [p[i]+s[i]+n[i] for i in range(2)],
        "wall_density_range": [float(rho_wall.min()), float(rho_wall.max())],
        "maximum_normal_velocity_gradient": float((derivative*normal).sum(0).abs().max()),
        "physical_admission": False,
    }

    if kinetic_stress_xy is not None:
        wall_stress = ((b*near[3:]-a*far[3:])/(b-a)).reshape(2,2,samples)
        traction = torch.einsum("ijn,jn->in",wall_stress,normal)
        kinetic_shear = (traction*tangent).sum(0)*tangent
        kinetic_normal = (traction*normal).sum(0)*normal
        ks, kn = map(coefficient,(kinetic_shear,kinetic_normal))
        result["moment_stress"] = {
            "schema":"planar-cumulant-ce-stress-v1",
            "shear_coefficient_xy":ks,
            "normal_viscous_coefficient_xy":kn,
            "total_coefficient_xy":[p[i]+ks[i]+kn[i] for i in range(2)],
        }
    return result


def planar_cumulant_viscous_stress(populations: torch.Tensor, *, tau: float) -> torch.Tensor:
    """CE first-order stress of pre-collision planar D3Q19 populations.

    The existing D2Q9 central-moment collision relaxes deviatoric modes with
    1/tau and the isotropic trace with omega_b=1. Use separate half-step
    factors, not a BGK factor on the entire tensor. This is an asymptotic
    continuum stress estimate, not exact wall momentum exchange.
    """
    from .d3q19 import C
    if populations.ndim != 4 or populations.shape[:2] != (19,1):
        raise ValueError("expected one planar D3Q19 population plane")
    if not math.isfinite(tau) or tau <= .5:
        raise ValueError("tau must exceed .5")
    f = populations[:,0].double()
    c = C[:,:2].to(device=f.device,dtype=f.dtype)
    rho = f.sum(0)
    momentum = torch.einsum("qi,qyx->iyx",c,f)
    second = torch.einsum("qi,qj,qyx->ijyx",c,c,f)
    eye = torch.eye(2,device=f.device,dtype=f.dtype)[:,:,None,None]
    neq = second - momentum[:,None]*momentum[None,:]/rho.clamp_min(1e-30) - eye*rho/3
    isotropic = eye*(neq[0,0]+neq[1,1])/2
    return -(1-.5/tau)*(neq-isotropic) - .5*isotropic


def discrete_cylinder_wall_impulse(
    post_collision: torch.Tensor, after_boundary: torch.Tensor, links,
    *, center_xy: tuple[float,float], radius: float,
) -> dict:
    """Measure actual outgoing + reflected impulses, projected at link hits.

    For stationary, fully reflecting BFL with no other forcing at the wall.
    Uses the actual post-boundary populations, not the BFL interpolation
    formula. Normal/tangential components of lattice impulses are NOT
    automatically continuum pressure/viscous traction.
    """
    from .d3q19 import C
    if post_collision.shape != after_boundary.shape or tuple(post_collision.shape)!=(19,*links.grid_shape) or links.grid_shape[0]!=1:
        raise ValueError("expected matching one-plane D3Q19 states and links")
    if links.n_links == 0 or radius <= 0:
        raise ValueError("empty or invalid cylinder geometry")
    nq,ny,nx=links.grid_shape
    idx=links.link_idx
    c=C.to(device=post_collision.device,dtype=torch.float64)[links.link_dir]
    x=(idx%nx).double()-center_xy[0]
    y=((idx//nx)%ny).double()-center_xy[1]
    hit=torch.stack((x,y),dim=1)+links.link_q.double()[:,None]*c[:,:2]
    length=hit.norm(dim=1)
    # q=0 clamps and exact tangent locations can have tiny FP32 residual.
    error=float((length-radius).abs().max())
    if error>2e-5*max(radius,1.):
        raise ValueError("link intersections do not lie on the analytic circle")
    normal=torch.cat((hit/length[:,None],torch.zeros_like(length[:,None])),dim=1)
    outgoing=post_collision.flatten(1)[links.link_dir,idx].double()
    reflected=after_boundary.flatten(1)[links.link_out_dir,idx].double()
    impulse=(outgoing+reflected)[:,None]*c
    if not bool(torch.isfinite(impulse).all()):
        raise ValueError("nonfinite wall impulse")
    fn=(impulse*normal).sum(1)[:,None]*normal
    ft=impulse-fn
    return {"schema":"tis-discrete-cylinder-wall-impulse-v1","active_links":links.n_links,
        "max_intersection_error_cells":error,"total_force":impulse.sum(0).tolist(),
        "normal_force":fn.sum(0).tolist(),"tangential_force":ft.sum(0).tolist()}
