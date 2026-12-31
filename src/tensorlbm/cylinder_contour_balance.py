"""Transient continuum momentum budget on a fluid contour outside a cylinder.

An independent postprocessing diagnostic, not a wall-force correction.
The physical contour is circular; the fluid inventory uses the same
cell-centred annular ownership as the accompanying discrete CV check.
"""
from __future__ import annotations
import math
import torch

from .cylinder_surface_diagnostic import planar_cumulant_viscous_stress
from .d3q19 import C


def cylinder_contour_balance(before: torch.Tensor, after: torch.Tensor, *,
        center_xy: tuple[float,float], radius: float, contour_radius: float,
        tau: float, lattice_speed: float, angular_samples: int=1440) -> dict:
    """One-step pressure/viscous/advection/storage budget in lattice units.

    End-point continuum fluxes are averaged in time; actual one-step
    annular momentum change is evaluated before FP64 reduction. All four
    donors of each contour quadrature point must be fluid. This diagnostic
    assumes no external force, sponge or boundary inside the contour.
    """
    if before.shape != after.shape or before.ndim != 4 or before.shape[:2] != (19,1):
        raise ValueError("expected matching one-plane D3Q19 states")
    if before.device != after.device:
        raise ValueError("device mismatch")
    cx,cy=center_xy
    if not all(math.isfinite(v) for v in (cx,cy,radius,contour_radius,tau,lattice_speed)):
        raise ValueError("nonfinite parameters")
    if not (radius>0 and contour_radius-radius>math.sqrt(2) and tau>.5 and lattice_speed>0 and angular_samples>=16):
        raise ValueError("invalid diagnostic geometry or numerical parameters")
    _,_,ny,nx=before.shape
    if min(cx,nx-1-cx,cy,ny-1-cy)<=contour_radius+1:
        raise ValueError("contour not strictly interior")
    dev=before.device
    y,x=torch.meshgrid(torch.arange(ny,device=dev,dtype=torch.float64),
                       torch.arange(nx,device=dev,dtype=torch.float64),indexing="ij")
    r2=(x-cx).square()+(y-cy).square()
    owned=(r2>radius**2)&(r2<=contour_radius**2)
    c=C[:,:2].to(device=dev,dtype=torch.float64)
    theta=torch.arange(angular_samples,device=dev,dtype=torch.float64)*(2*math.pi/angular_samples)
    n=torch.stack((theta.cos(),theta.sin()))
    px,py=cx+contour_radius*n[0],cy+contour_radius*n[1]
    ix,iy=px.floor().long(),py.floor().long()
    wx,wy=px-ix,py-iy
    donors=((0,0,(1-wx)*(1-wy)),(1,0,wx*(1-wy)),(0,1,(1-wx)*wy),(1,1,wx*wy))
    for dx,dy,_ in donors:
        if bool((r2[iy+dy,ix+dx]<=radius**2).any()):
            raise ValueError("contour crosses solid donor")

    def flux(state):
        f=state[:,0].double()
        rho=f.sum(0)
        m=torch.einsum("qi,qyx->iyx",c,f)
        stress=planar_cumulant_viscous_stress(state,tau=tau)
        fields=torch.cat((rho[None],m,stress.reshape(4,ny,nx)),dim=0)
        values=torch.zeros((7,angular_samples),device=dev,dtype=torch.float64)
        for dx,dy,w in donors:
            v=fields[:,iy+dy,ix+dx]
            if not bool(torch.isfinite(v).all()) or bool((v[0]<=0).any()):
                raise ValueError("invalid contour donor")
            values+=v*w
        pressure=-(values[0]-1)/3*n
        viscous=torch.einsum("ijn,jn->in",values[3:].reshape(2,2,angular_samples),n)
        m=values[1:3]
        advective=-m*(m*n).sum(0)/values[0]
        return torch.stack([t.sum(1) for t in (pressure,viscous,advective)])*(2*math.pi*contour_radius/angular_samples)

    # Difference in population dtype before accumulation, matching kinetic CV.
    delta=(after[:,0][:,owned]-before[:,0][:,owned]).double()
    if not bool(torch.isfinite(delta).all()):
        raise ValueError("invalid annular inventory")
    storage=-(delta.sum(1)@c)
    p,v,a=(flux(before)+flux(after))/2
    den=radius*lattice_speed**2
    return {"schema":"tis-cylinder-continuum-contour-v1","contour_radius":contour_radius,
        "angular_samples":angular_samples,"inventory_cells":int(owned.sum()),
        "pressure_coefficient_xy":(p/den).tolist(),"viscous_coefficient_xy":(v/den).tolist(),
        "advection_coefficient_xy":(a/den).tolist(),"storage_coefficient_xy":(storage/den).tolist(),
        "total_coefficient_xy":((p+v+a+storage)/den).tolist(),"physical_admission":False}


def reconstruct_near_wall_mls(density: torch.Tensor, velocity_xy: torch.Tensor, *,
        center_xy: tuple[float,float], radius: float, tau: float, lattice_speed: float,
        support: float=3.0, angular_samples: int=720, polynomial_degree: int=2) -> dict:
    """Fluid-node local polynomial fit with exact no-slip signed-distance factor.

    Pressure has degree two or three in the local coordinates.
    Velocity is distance times a polynomial of one lower degree, imposing zero velocity at
    the analytic wall. The fit is independent of any force reference.
    """
    if density.ndim!=2 or velocity_xy.shape!=(2,*density.shape) or density.device!=velocity_xy.device:
        raise ValueError("invalid macroscopic fields")
    cx,cy=center_xy
    if not all(math.isfinite(x) for x in (cx,cy,radius,tau,lattice_speed,support)) or not (radius>0 and tau>.5 and lattice_speed>0 and support>=2.5 and angular_samples>=16):
        raise ValueError("invalid MLS geometry or parameters")
    if polynomial_degree not in (2,3):
        raise ValueError("MLS polynomial degree must be two or three")
    ny,nx=density.shape
    if min(cx,nx-1-cx,cy,ny-1-cy)<=radius+support+1:
        raise ValueError("support intersects outer domain")
    dev=density.device
    theta=torch.arange(angular_samples,device=dev,dtype=torch.float64)*(2*math.pi/angular_samples)
    n=torch.stack((theta.cos(),theta.sin()),1); t=torch.stack((-n[:,1],n[:,0]),1)
    wall=n*radius+torch.tensor([cx,cy],device=dev,dtype=torch.float64)
    span=math.ceil(support)+1
    dy,dx=torch.meshgrid(torch.arange(-span,span+1,device=dev),torch.arange(-span,span+1,device=dev),indexing="ij")
    ix=wall[:,0,None].floor().long()+dx.flatten()[None,:]
    iy=wall[:,1,None].floor().long()+dy.flatten()[None,:]
    if bool(((ix<0)|(ix>=nx)|(iy<0)|(iy>=ny)).any()):
        raise ValueError("MLS candidate stencil extends outside the grid")
    rel=torch.stack((ix-cx,iy-cy),dim=-1)
    dist=rel.norm(dim=-1)-radius
    delta=torch.stack((ix,iy),dim=-1)-wall[:,None,:]
    radial=delta.norm(dim=-1)
    valid=(dist>1e-9)&(radial<support)
    w=torch.where(valid,(1-(radial/support).square()).clamp_min(0).square(),0.)
    tang=(delta*t[:,None,:]).sum(-1)/support
    d=dist/support
    one=torch.ones_like(d)
    base=torch.stack((one,d,tang,d*d,d*tang,tang*tang),dim=-1)
    if polynomial_degree==3:
        base=torch.cat((base,torch.stack((d**3,d*d*tang,d*tang*tang,tang**3),dim=-1)),dim=-1)
    vb=base[:,:,:3 if polynomial_degree==2 else 6]*d[:,:,None]
    weight=w.sqrt()[:,:,None]
    pdesign=base*weight; vdesign=vb*weight
    # Pseudoinverse with an explicit full-rank certificate and conditioning.
    ps=torch.linalg.svdvals(pdesign); vs=torch.linalg.svdvals(vdesign)
    if bool((ps[:,-1]<1e-9).any()) or bool((vs[:,-1]<1e-9).any()):
        raise ValueError("rank-deficient fluid-only MLS stencil")
    rho=density[iy,ix].double()
    u=velocity_xy[:,iy,ix].permute(1,2,0).double()
    if not bool(torch.isfinite(rho[valid]).all()) or not bool(torch.isfinite(u[valid]).all()) or bool((rho[valid]<=0).any()):
        raise ValueError("invalid fluid donors")
    rho=torch.where(valid,rho,0.); u=torch.where(valid[:,:,None],u,0.)
    pcoef=torch.linalg.lstsq(pdesign,rho[:,:,None]*weight).solution[:,0,0]
    vcoef=torch.linalg.lstsq(vdesign,u*weight).solution[:,0,:]/support
    if bool((pcoef<=0).any()):
        raise ValueError("nonpositive reconstructed wall density")
    mu=(tau-.5)/3*pcoef
    p=-(pcoef-1)[:,None]/3*n
    shear=mu[:,None]*(vcoef*t).sum(1)[:,None]*t
    normal=2*mu[:,None]*(vcoef*n).sum(1)[:,None]*n
    scale=(2*math.pi*radius/angular_samples)/(radius*lattice_speed**2)
    c=lambda v:(v.sum(0)*scale).tolist()
    return {"schema":"tis-cylinder-near-wall-mls-v1","support":support,"angular_samples":angular_samples,"polynomial_degree":polynomial_degree,
        "min_fluid_donors":int(valid.sum(1).min()),"max_pressure_condition":float((ps[:,0]/ps[:,-1]).max()),
        "max_velocity_condition":float((vs[:,0]/vs[:,-1]).max()),
        "pressure_coefficient_xy":c(p),"shear_coefficient_xy":c(shear),
        "normal_viscous_coefficient_xy":c(normal),"total_coefficient_xy":c(p+shear+normal),
        "physical_admission":False}
