"""PF initial pressure/momentum contract (issue #3903)."""
import pytest
import torch

from tensorlbm.phasefield.pf_pressure_evolution import PFPressureEvolution


@pytest.mark.parametrize("ratio", [1., 10., 100.])
@pytest.mark.parametrize("forced", [False, True])
@pytest.mark.parametrize("nonuniform", [False, True])
def test_explicit_initial_velocity(ratio, forced, nonuniform):
    s = PFPressureEvolution((13, 17), rho_h=ratio, rho_l=1.,
                            sigma=.05, dtype=torch.float64)
    y, x = torch.meshgrid(
        torch.arange(13, dtype=torch.float64)*2*torch.pi/13,
        torch.arange(17, dtype=torch.float64)*2*torch.pi/17,
        indexing="ij")
    if nonuniform:
        phi = .5+.2*torch.sin(x+2*y)
        u0 = (.03+.01*torch.sin(y), -.02+.01*torch.cos(x))
    else:
        phi = torch.ones_like(x)
        u0 = (.03*phi, -.02*phi)
    rho = 1+(ratio-1)*phi
    body = (rho*2e-4, -rho*1e-4) if forced else None
    s.initialize(phi, u0=u0, body=body)
    torch.testing.assert_close(s.phi, phi, atol=1e-12, rtol=0)
    for got, want in zip(s.velocity(body=body), u0):
        torch.testing.assert_close(got, want, atol=1e-12, rtol=0)
    torch.testing.assert_close(s.pressure(body=body), torch.zeros_like(phi),
                               atol=1e-12, rtol=0)
    if not nonuniform:
        mass0 = s.mass()
        for step in range(1, 101):
            s.step(body)
            for a, (got, want) in enumerate(zip(s.velocity(body=body), u0)):
                accel = (2e-4, -1e-4)[a] if forced else 0.
                torch.testing.assert_close(got, want+step*accel,
                                           atol=1e-11, rtol=0)
            torch.testing.assert_close(s.pressure(body=body),
                                       torch.zeros_like(phi), atol=1e-11, rtol=0)
        assert abs(s.mass()-mass0)/mass0 < 1e-11


def test_omitted_velocity_reference_path():
    s = PFPressureEvolution((7, 9))
    phi = torch.ones(s.shape, dtype=torch.float64)
    s.initialize(phi)
    torch.testing.assert_close(s.f, torch.zeros_like(s.f), atol=1e-14, rtol=0)
    assert s.step_count == 0
