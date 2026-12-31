import math

import pytest
import torch

from tensorlbm.cylinder_surface_diagnostic import reconstruct_cylinder_surface_traction


def test_uniform_pressure_and_stationary_fluid_have_zero_traction():
    rho = torch.full((80,80),1.01,dtype=torch.float64)
    uv = torch.zeros((2,80,80),dtype=torch.float64)
    result = reconstruct_cylinder_surface_traction(rho, uv, center_xy=(40.,40.),
        radius=20., kinematic_viscosity=.01, lattice_speed=.08)
    assert max(map(abs,result["total_coefficient_xy"])) < 1e-12


def test_manufactured_pressure_and_radial_shear_sign_and_scale():
    # p=p0-A cos(theta), u_t=-B*(r-R)*sin(theta)/rho.
    # Integral pressure force x=pi R A, shear force x=pi R nu B.
    y,x = torch.meshgrid(torch.arange(160,dtype=torch.float64)-80,
                         torch.arange(160,dtype=torch.float64)-80,indexing="ij")
    r = torch.sqrt(x*x+y*y).clamp_min(1e-12)
    c,s = x/r,y/r
    radius, A, B, nu, U = 40., .002, .01, .032, .08
    rho = 1-3*A*c
    tangential = -B*(r-radius)*s/rho
    uv = torch.stack((-s*tangential,c*tangential))
    # Solid values deliberately unusable: the algorithm must never read them.
    rho[r<=radius] = float("nan")
    uv[:,r<=radius] = float("nan")
    z = reconstruct_cylinder_surface_traction(rho,uv,center_xy=(80.,80.),
        radius=radius,kinematic_viscosity=nu,lattice_speed=U)
    assert z["pressure_coefficient_xy"][0] == pytest.approx(math.pi*A/U**2,rel=.005)
    assert z["shear_coefficient_xy"][0] == pytest.approx(math.pi*nu*B/U**2,rel=.01)
    assert abs(z["normal_viscous_coefficient_xy"][0]) < .005
    assert abs(z["total_coefficient_xy"][1]) < 1e-10
    with pytest.raises(ValueError,match="offsets"):
        reconstruct_cylinder_surface_traction(rho,uv,center_xy=(80.,80.),
            radius=radius,kinematic_viscosity=nu,lattice_speed=U,offsets=(.5,1.5))
