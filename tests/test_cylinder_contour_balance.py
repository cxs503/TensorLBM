import math
import pytest
import torch
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.cylinder_contour_balance import cylinder_contour_balance


def test_uniform_equilibrium_zero_closed_contour_flux():
    rho=torch.ones((1,80,80),dtype=torch.float64)
    f=equilibrium3d(rho,torch.full_like(rho,.07),torch.full_like(rho,.02),torch.zeros_like(rho))
    r=cylinder_contour_balance(f,f,center_xy=(40.,40.),radius=10.,contour_radius=18.,tau=.6,lattice_speed=.08)
    assert max(map(abs,r["total_coefficient_xy"]))<1e-10


def test_linear_pressure_gradient_contour_sign_and_scale():
    x=torch.arange(80,dtype=torch.float64)[None,None,:].expand(1,80,80)
    grad=1e-5
    rho=1+3*grad*(x-40)
    z=torch.zeros_like(rho)
    f=equilibrium3d(rho,z,z,z)
    r=cylinder_contour_balance(f,f,center_xy=(40.,40.),radius=10.,contour_radius=18.,tau=.6,lattice_speed=.08)
    expected=-math.pi*18**2*grad/(10*.08**2)
    assert r["pressure_coefficient_xy"][0]==pytest.approx(expected,abs=1e-8)
    assert r["total_coefficient_xy"][0]==pytest.approx(expected,abs=1e-7)
    with pytest.raises(ValueError,match="geometry"):
        cylinder_contour_balance(f,f,center_xy=(40.,40.),radius=10.,contour_radius=11.,tau=.6,lattice_speed=.08)


def test_transient_storage_not_omitted():
    rho=torch.ones((1,80,80),dtype=torch.float64)
    z=torch.zeros_like(rho)
    f=equilibrium3d(rho,z,z,z)
    g=equilibrium3d(rho,torch.full_like(rho,.001),z,z)
    r=cylinder_contour_balance(f,g,center_xy=(40.,40.),radius=10.,contour_radius=18.,tau=.6,lattice_speed=.08)
    assert r["total_coefficient_xy"][0]==pytest.approx(-r["inventory_cells"]*.001/(10*.08**2),rel=1e-6)


@pytest.mark.parametrize("degree,support",[(2,3.5),(3,5.)])
def test_wall_mls_manufactured_radial_shear_and_pressure(degree,support):
    from tensorlbm.cylinder_contour_balance import reconstruct_near_wall_mls
    y,x=torch.meshgrid(torch.arange(160,dtype=torch.float64)-80,torch.arange(160,dtype=torch.float64)-80,indexing="ij")
    r=(x*x+y*y).sqrt().clamp_min(1e-12)
    n=torch.stack((x/r,y/r)); t=torch.stack((-n[1],n[0]))
    R,U,A,B,tau=40.,.08,.002,.01,.596
    rho=1-3*A*n[0]
    velocity=-B*(r-R)*n[1]*t/rho
    rho[r<=R]=float("nan");velocity[:,r<=R]=float("nan")
    z=reconstruct_near_wall_mls(rho,velocity,center_xy=(80.,80.),radius=R,tau=tau,lattice_speed=U,support=support,polynomial_degree=degree)
    assert z["pressure_coefficient_xy"][0]==pytest.approx(math.pi*A/U**2,rel=.01)
    assert z["shear_coefficient_xy"][0]==pytest.approx(math.pi*(tau-.5)/3*B/U**2,rel=.02)
