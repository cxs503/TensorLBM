import pytest
import torch

from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
from tensorlbm.free_surface_lbm import INTERFACE, free_surface_step, init_flags_from_fill


def test_stabilization_recovers_pressure_and_keeps_nonequilibrium():
    fill = torch.zeros((9, 5, 6), dtype=torch.float64)
    fill[1:4] = 1.0
    fill[4] = 0.5
    solid = torch.zeros_like(fill, dtype=torch.bool)
    solid[[0, -1]] = True
    flags = init_flags_from_fill(fill, solid)
    rho = torch.ones_like(fill)
    rho[4] = 1.02
    zero = torch.zeros_like(fill)
    ux = torch.full_like(fill, 0.035)
    f = equilibrium3d(rho, ux, zero, zero)
    f[:, 5:] = 0

    def step(enabled):
        return free_surface_step(
            f.clone(),
            fill.clone(),
            flags.clone(),
            solid,
            mass=(rho * fill).clone(),
            tau=0.68,
            gz=0.0,
            rho_gas=1.0,
            stabilize_interface_pressure=enabled,
        )

    original, _, fo, mo, _ = step(False)
    shifted, new_fill, fs, ms, _ = step(True)
    interface = (fs == INTERFACE) & (fo == INTERFACE)
    assert interface.any()
    old_rho, *old_u = macroscopic3d(original)
    new_rho, *new_u = macroscopic3d(shifted)
    assert (old_rho[interface] - 1.0).abs().max() > 1e-4
    torch.testing.assert_close(new_rho[interface], torch.ones_like(new_rho[interface]))
    for old, new in zip(old_u, new_u):
        torch.testing.assert_close(new[interface], old[interface])
    feq0 = equilibrium3d(old_rho, *old_u)
    feq1 = equilibrium3d(new_rho, *new_u)
    torch.testing.assert_close((original - feq0)[:, interface], (shifted - feq1)[:, interface])
    torch.testing.assert_close(ms, mo)
    torch.testing.assert_close(new_fill[interface], ms[interface])


def test_bulk_flux_cancels_in_a_compressing_wet_column():
    fill = torch.zeros((10, 5, 5), dtype=torch.float64)
    fill[1:5] = 1.0
    fill[5] = 0.6
    solid = torch.zeros_like(fill, dtype=torch.bool)
    solid[[0, -1]] = True
    flags = init_flags_from_fill(fill, solid)
    rho = torch.ones_like(fill)
    zero = torch.zeros_like(fill)
    vertical = zero.clone()
    vertical[3:5] = 0.018
    f = equilibrium3d(rho, zero, zero, vertical)
    f[:, 6:] = 0
    result = []
    for bulk in (False, True):
        _, wet, _, mass, _ = free_surface_step(
            f.clone(),
            fill.clone(),
            flags.clone(),
            solid,
            mass=fill.clone(),
            tau=0.8,
            gz=0.0,
            rho_gas=1.0,
            simple_mass_exchange=True,
            bulk_mass_exchange=bulk,
            freeze_topology=True,
        )
        torch.testing.assert_close(wet[1:5], torch.ones_like(wet[1:5]))
        result.append(mass.sum() - fill.sum())
    assert abs(result[0]) > 0.001
    assert abs(result[1]) < 1e-10

    with pytest.raises(ValueError, match="curved walls"):
        free_surface_step(
            f, fill, flags, solid, mass=fill, bulk_mass_exchange=True, curved_wall_links=()
        )


def test_predicted_head_uses_only_persistent_interface_cells():
    fill = torch.zeros((9, 5, 6), dtype=torch.float64)
    fill[1:4] = 1.0
    fill[4] = 0.55
    solid = torch.zeros_like(fill, dtype=torch.bool)
    solid[[0, -1]] = True
    flags = init_flags_from_fill(fill, solid)
    before = fill.clone()
    before[4] = 0.50
    old_flags = flags.clone()
    old_flags[4, :, 0] = flags[3, :, 0]
    zero = torch.zeros_like(fill)
    f = equilibrium3d(torch.ones_like(fill), zero, zero, zero)
    f[:, 5:] = 0
    shifted, *_ = free_surface_step(
        f,
        fill,
        flags,
        solid,
        mass=fill.clone(),
        tau=0.7,
        gz=-0.002,
        rho_gas=1.0,
        freeze_topology=True,
        subcell_head=True,
        subcell_history=(before, old_flags),
        stabilize_interface_pressure=True,
    )
    expected = torch.full_like(fill[4], 1.0 + 3 * 0.002 * (0.60 - 0.5))
    expected[:, 0] = 1.0 + 3 * 0.002 * (0.55 - 0.5)
    torch.testing.assert_close(shifted.sum(0)[4], expected)
