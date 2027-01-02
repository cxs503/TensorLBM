import math

import pytest
import torch

from tensorlbm.cylinder_surface_diagnostic import reconstruct_cylinder_surface_traction


def test_uniform_pressure_and_stationary_fluid_have_zero_traction():
    rho = torch.full((80, 80), 1.01, dtype=torch.float64)
    uv = torch.zeros((2, 80, 80), dtype=torch.float64)
    result = reconstruct_cylinder_surface_traction(
        rho, uv, center_xy=(40.0, 40.0), radius=20.0, kinematic_viscosity=0.01, lattice_speed=0.08
    )
    assert max(map(abs, result["total_coefficient_xy"])) < 1e-12


def test_manufactured_pressure_and_radial_shear_sign_and_scale():
    # p=p0-A cos(theta), u_t=-B*(r-R)*sin(theta)/rho.
    # Integral pressure force x=pi R A, shear force x=pi R nu B.
    y, x = torch.meshgrid(
        torch.arange(160, dtype=torch.float64) - 80,
        torch.arange(160, dtype=torch.float64) - 80,
        indexing="ij",
    )
    r = torch.sqrt(x * x + y * y).clamp_min(1e-12)
    c, s = x / r, y / r
    radius, A, B, nu, U = 40.0, 0.002, 0.01, 0.032, 0.08
    rho = 1 - 3 * A * c
    tangential = -B * (r - radius) * s / rho
    uv = torch.stack((-s * tangential, c * tangential))
    # Solid values deliberately unusable: the algorithm must never read them.
    rho[r <= radius] = float("nan")
    uv[:, r <= radius] = float("nan")
    z = reconstruct_cylinder_surface_traction(
        rho, uv, center_xy=(80.0, 80.0), radius=radius, kinematic_viscosity=nu, lattice_speed=U
    )
    assert z["pressure_coefficient_xy"][0] == pytest.approx(math.pi * A / U**2, rel=0.005)
    assert z["shear_coefficient_xy"][0] == pytest.approx(math.pi * nu * B / U**2, rel=0.01)
    assert abs(z["normal_viscous_coefficient_xy"][0]) < 0.005
    assert abs(z["total_coefficient_xy"][1]) < 1e-10
    with pytest.raises(ValueError, match="offsets"):
        reconstruct_cylinder_surface_traction(
            rho,
            uv,
            center_xy=(80.0, 80.0),
            radius=radius,
            kinematic_viscosity=nu,
            lattice_speed=U,
            offsets=(0.5, 1.5),
        )


def test_cumulant_stress_distinguishes_trace_and_deviatoric_relaxation():
    from tensorlbm.cylinder_surface_diagnostic import planar_cumulant_viscous_stress
    from tensorlbm.d3q19 import C, equilibrium3d

    rho = torch.ones((1, 4, 4), dtype=torch.float64)
    zero = torch.zeros_like(rho)
    base = equilibrium3d(rho, zero, zero, zero)
    # Add symmetric x/y populations, subtract rest: density and momentum unchanged.
    f = base.clone()
    e = 0.001
    for index, c in enumerate(C):
        if tuple(c.tolist()) in ((1, 0, 0), (-1, 0, 0)):
            f[index] += e
        elif tuple(c.tolist()) in ((0, 1, 0), (0, -1, 0)):
            f[index] += 2 * e
    f[0] -= 6 * e
    # Compare against base to exclude float32 quadrature constant roundoff.
    stress = planar_cumulant_viscous_stress(f, tau=0.6) - planar_cumulant_viscous_stress(
        base, tau=0.6
    )
    assert float(stress[0, 0, 0, 0]) == pytest.approx(-0.0015 + e * (1 - 0.5 / 0.6), abs=1e-12)
    assert float(stress[1, 1, 0, 0]) == pytest.approx(-0.0015 - e * (1 - 0.5 / 0.6), abs=1e-12)
    assert float(stress[0, 1, 0, 0]) == pytest.approx(0.0, abs=1e-12)


def test_moment_stress_probe_manufactured_shear():
    y, x = torch.meshgrid(
        torch.arange(160, dtype=torch.float64) - 80,
        torch.arange(160, dtype=torch.float64) - 80,
        indexing="ij",
    )
    r = torch.sqrt(x * x + y * y).clamp_min(1e-12)
    n = torch.stack((x / r, y / r))
    t = torch.stack((-n[1], n[0]))
    amplitude, U, R = 0.0005, 0.08, 40.0
    stress = -amplitude * n[1] * (t[:, None] * n[None, :] + n[:, None] * t[None, :])
    stress[:, :, r <= R] = float("nan")
    z = reconstruct_cylinder_surface_traction(
        torch.ones_like(r),
        torch.zeros_like(n),
        center_xy=(80.0, 80.0),
        radius=R,
        kinematic_viscosity=0.032,
        lattice_speed=U,
        kinetic_stress_xy=stress,
    )
    assert z["moment_stress"]["shear_coefficient_xy"][0] == pytest.approx(
        math.pi * amplitude / U**2, rel=0.005
    )


def test_discrete_stationary_wall_impulse_closes_actual_reflection():
    from tensorlbm.bfl_common import (
        bfl_bounce_back_sparse,
        bfl_boundary_link_indices,
        bfl_force_ledger_sparse,
    )
    from tensorlbm.bfl_d3q19 import compute_q_cylinder_d3q19
    from tensorlbm.cylinder_surface_diagnostic import discrete_cylinder_wall_impulse
    from tensorlbm.d3q19 import equilibrium3d
    from tensorlbm.solver3d import stream3d

    mask, q = compute_q_cylinder_d3q19(40, 40, 1, 20.0, 20.0, 5.0, torch.device("cpu"))
    links = bfl_boundary_link_indices(mask, q, lattice="D3Q19", allow_wrap=True)
    rho = torch.ones((1, 40, 40))
    post = equilibrium3d(
        rho, torch.full_like(rho, 0.06), torch.zeros_like(rho), torch.zeros_like(rho)
    ).contiguous()
    streamed = stream3d(post).contiguous()
    expected, _ = bfl_force_ledger_sparse(streamed, post, links)
    after = bfl_bounce_back_sparse(streamed, post, links)
    out = discrete_cylinder_wall_impulse(post, after, links, center_xy=(20.0, 20.0), radius=5.0)
    assert out["total_force"] == pytest.approx([float(x) for x in expected], abs=2e-6)
    assert [x + y for x, y in zip(out["normal_force"], out["tangential_force"])] == pytest.approx(
        out["total_force"], abs=1e-12
    )
