"""Explicit 2:1 planar cylinder warm-start, not an AMR or restart claim."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import torch
import torch.nn.functional as F

from .amr_population_transfer import rescale_nonequilibrium_d2q9
from .cylinder_contract import BFL_MOVING_WALL_CORRECTION
from .d3q19 import equilibrium3d
from .planar_d3q19 import lift_d2q9_to_d3q19, marginalize_d3q19_to_d2q9

SCHEMA = "tensorlbm-cylinder-planar-regrid-v1"
DOMAIN_SCHEMA = "tensorlbm-cylinder-lateral-expansion-v1"


def _fluid_mask(ny, nx, center_x_fraction, radius):
    y, x = torch.meshgrid(
        torch.arange(ny, dtype=torch.float64),
        torch.arange(nx, dtype=torch.float64), indexing="ij",
    )
    return (x-nx*center_x_fraction).square()+(y-ny/2).square() > radius**2


def build_planar_cylinder_regrid(source_path: str | Path) -> dict:
    """Create fresh initial populations at twice the in-plane resolution.

    Source solid populations are excluded from interpolation; newly sampled
    target solid nodes get canonical frozen equilibrium. No force histories
    or elapsed time are copied. This remesh is not globally conservative
    across the changed discrete solid volume; density/momentum preservation
    is checked locally against the interpolated fluid donor moments.
    """
    raw = Path(source_path).read_bytes()
    source = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    c = source["configuration"]
    if (
        source["schema"] != "tensorlbm-cylinder-checkpoint-v4"
        or c.get("bfl_moving_wall_correction") != BFL_MOVING_WALL_CORRECTION
        or c["collision_model"] != "planar_cumulant_d2q9"
        or c["shape_zyx"][0] != 1
        or source["step"] < max(1, c["ramp_steps"])
    ):
        raise ValueError("regrid requires a corrected, activated planar cylinder checkpoint")
    _, ny, nx = c["shape_zyx"]
    pop = source["populations"]
    if (
        pop.shape != (19, 1, ny, nx) or pop.dtype != torch.float32
        or not bool(torch.isfinite(pop).all())
    ):
        raise ValueError("invalid source populations")
    # Match the solver's geometric convention: node i maps to i/2, not
    # half-cell-shifted image resizing. Clamp only the outermost half cell.
    yy, xx = torch.meshgrid(
        torch.arange(2*ny, dtype=torch.float64)/2,
        torch.arange(2*nx, dtype=torch.float64)/2, indexing="ij",
    )
    grid = torch.stack((2*xx/(nx-1)-1, 2*yy/(ny-1)-1), dim=-1)[None]
    donor_fluid = _fluid_mask(ny, nx, c["center_x_fraction"], c["radius"])
    target_fluid = _fluid_mask(2*ny, 2*nx, c["center_x_fraction"], 2*c["radius"])
    marginal = marginalize_d3q19_to_d2q9(pop.double())[:, 0]
    mask = donor_fluid.to(torch.float64)[None, None]
    sampled = F.grid_sample(
        (marginal[None]*mask), grid, mode="bilinear",
        padding_mode="border", align_corners=True,
    )[0]
    weight = F.grid_sample(mask, grid, mode="bilinear",
                           padding_mode="border", align_corners=True)[0, 0]
    if not bool((weight[target_fluid] > 1e-12).all()):
        raise ValueError("target fluid cell has no valid source fluid donor")
    rho = torch.ones((1, 2*ny, 2*nx), dtype=torch.float64)
    ux = torch.full_like(rho, c["lattice_speed"])
    z = torch.zeros_like(rho)
    canonical = equilibrium3d(rho, ux, z, z)
    marginal_fine = marginalize_d3q19_to_d2q9(canonical)[:, 0].clone()
    marginal_fine[:, target_fluid] = sampled[:, target_fluid] / weight[target_fluid]
    tau_source = .5 + 3*c["lattice_speed"]*(2*c["radius"])/c["reynolds"]
    tau_target = .5 + 2*(tau_source-.5)
    scaled = rescale_nonequilibrium_d2q9(
        marginal_fine, tau_source=tau_source, tau_target=tau_target,
        spatial_ratio=.5,
    )
    # Keep canonical populations inside target solid; only fluid is transferred.
    fine = lift_d2q9_to_d3q19(scaled[:, None])
    fine = torch.where(target_fluid[None, None], fine, canonical).float()
    if not bool(torch.isfinite(fine).all()) or float(fine[:,0,target_fluid].min()) <= 0:
        raise ValueError("non-positive/non-finite transferred populations")
    restored = marginalize_d3q19_to_d2q9(fine.double())[:,0]
    from .d2q9 import _c_on
    velocities = _c_on(torch.device("cpu")).double()
    def moments(field):
        return torch.cat((field.sum(0, keepdim=True),
                          torch.einsum("qi,qyx->iyx", velocities, field)), dim=0)
    error = (moments(restored)-moments(marginal_fine))[:,target_fluid].abs().amax(dim=1)
    if float(error.max()) > 2e-7:
        raise ValueError("regrid local moment preservation failed")
    target = {key:c[key] for key in (
        "center_x_fraction", "reynolds", "lattice_speed", "collision_model",
        "sponge_strength", "sponge_inlet", "far_field_mode",
    )}
    target.update(shape_zyx=[1,2*ny,2*nx],radius=2*c["radius"],
                  sponge_width=2*c["sponge_width"], cv_margin=2*c["cv_margin"])
    return {
        "schema":SCHEMA, "populations":fine,
        "source_checkpoint_sha256":hashlib.sha256(raw).hexdigest(),
        "source_step":source["step"], "target":target,
        "diagnostics": {
            "tau_source":tau_source,"tau_target":tau_target,
            "max_local_density_momentum_error":error.tolist(),
            "minimum_fluid_population":float(fine[:,0,target_fluid].min()),
            "minimum_fluid_donor_weight":float(weight[target_fluid].min()),
            "source_fluid_cells":int(donor_fluid.sum()),
            "target_fluid_cells":int(target_fluid.sum()),
        },
    }


def build_planar_cylinder_lateral_expansion(source_path: str | Path, *, target_ny: int) -> dict:
    """Same-diameter lateral sensitivity warm start, not independent evidence.

    Retain the old interior nodes exactly at translated integer coordinates.
    Blend only the old lateral sponge bands to far-field equilibrium, and
    initialize the new exterior rows to equilibrium. No elapsed time or
    statistics are inherited. Added volume is not a conservation claim.
    """
    raw = Path(source_path).read_bytes()
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    c = state["configuration"]
    nz, ny, nx = c["shape_zyx"]
    old = state["populations"]
    if (state["schema"] != "tensorlbm-cylinder-checkpoint-v4"
        or c.get("bfl_moving_wall_correction") != BFL_MOVING_WALL_CORRECTION
        or c["collision_model"] != "planar_cumulant_d2q9"
        or nz != 1 or state["step"] < max(1,c["ramp_steps"])
        or old.shape != (19,1,ny,nx) or old.dtype != torch.float32
        or not bool(torch.isfinite(old).all()) or float(old.min()) <= 0):
        raise ValueError("lateral expansion requires finite corrected planar checkpoint")
    if type(target_ny) is not int or target_ny<=ny or (target_ny-ny)%2:
        raise ValueError("lateral expansion requires a larger symmetric integer domain")
    width=c["sponge_width"]
    if width < 2 or ny/2-c["radius"]-c["cv_margin"]<=width+2:
        raise ValueError("old lateral sponge is not separated from the body/control volume")
    pad=(target_ny-ny)//2
    rho=torch.ones((1,target_ny,nx),dtype=old.dtype)
    z=torch.zeros_like(rho)
    new=equilibrium3d(rho,torch.full_like(rho,c["lattice_speed"]),z,z)
    y=torch.arange(ny,dtype=torch.float64)
    distance=torch.minimum(y,ny-1-y)
    a=(distance/width).clamp(0,1)
    w=(a*a*(3-2*a)).to(old.dtype)[None,None,:,None]
    center=new[:,:,pad:pad+ny,:]
    copied=torch.where(w==1,old,w*old+(1-w)*center)
    new[:,:,pad:pad+ny,:]=copied
    core=(distance>=width)
    exact=torch.equal(new[:,:,pad:pad+ny,:][:,:,core,:],old[:,:,core,:])
    if not exact or not bool(torch.isfinite(new).all()) or float(new.min())<=0:
        raise ValueError("domain transfer failed exact-core/positivity gate")
    target={key:c[key] for key in ("center_x_fraction","reynolds","lattice_speed","collision_model",
        "sponge_strength","sponge_inlet","far_field_mode","radius","sponge_width","cv_margin")}
    target["shape_zyx"]=[1,target_ny,nx]
    return {"schema":DOMAIN_SCHEMA,"populations":new,"source_checkpoint_sha256":hashlib.sha256(raw).hexdigest(),
        "source_step":state["step"],"target":target,"diagnostics":{
            "source_shape_zyx":[1,ny,nx],"symmetric_added_rows_per_side":pad,
            "blend_width_cells":width,"core_population_bitwise_equal":exact,
            "core_cells":int(core.sum())*nx,"minimum_population":float(new.min()),
            "same_radius_and_tau":True,"independent_grid_or_domain_validation":False}}

def load_planar_cylinder_regrid(path, config):
    raw = Path(path).read_bytes()
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if state.get("schema") not in {SCHEMA, DOMAIN_SCHEMA} or config.ramp_steps != 0 or config.warmup_steps <= 0:
        raise ValueError("regrid requires fresh warm-up with stationary wall")
    expected = {key:getattr(config,key) for key in (
        "center_x_fraction", "reynolds", "lattice_speed", "collision_model",
        "sponge_strength", "sponge_inlet", "far_field_mode", "radius",
        "sponge_width", "cv_margin",
    )}
    expected["shape_zyx"] = [config.nz,config.ny,config.nx]
    if state["target"] != expected:
        raise ValueError("regrid target differs from requested physical configuration")
    pop = state["populations"]
    if (
        pop.dtype != torch.float32 or list(pop.shape) != [19,*expected["shape_zyx"]]
        or not bool(torch.isfinite(pop).all()) or float(pop.min()) <= 0
    ):
        raise ValueError("invalid regrid populations")
    return pop.to(config.device), {
        "schema":state["schema"], "sha256":hashlib.sha256(raw).hexdigest(),
        "source_checkpoint_sha256":state["source_checkpoint_sha256"],
        "source_step":state["source_step"], "diagnostics":state["diagnostics"],
    }
