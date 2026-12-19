"""Population displacement in (z,y,x) storage, and the stated inviscid face flux."""

import unittest

import torch

from tensorlbm.d3q19 import C, equilibrium3d
from tensorlbm.maneuvering_cfd import (
    _stream,
    _zero_external_inflow,
    control_volume_momentum_balance,
)


def flux_pair():
    rho = torch.ones((4, 5, 8), dtype=torch.float64)
    rho[:, :, 1] = 1.02
    rho[:, :, -2] = 0.98
    v = torch.zeros_like(rho)
    f = equilibrium3d(rho, v, v, v)
    return control_volume_momentum_balance(f, 0.0)["f_cv"], 20 * 0.04 / 3


class TestHullOperators(unittest.TestCase):
    def test_all_populations(self):
        f = torch.zeros((19, 7, 9, 11))
        f[:, 3, 4, 5] = 1
        g = _stream(f)
        got = torch.nonzero(g)[:, 1:] - torch.tensor([3, 4, 5])
        self.assertTrue(torch.equal(got.flip(1), C), str((got.flip(1) != C).any(1).nonzero()))

    def test_no_wrap_for_outgoing_links(self):
        f = torch.zeros((19, 7, 9, 11))
        for q, (cx, cy, cz) in enumerate(C.tolist()[1:], 1):

            def edge(v, n):
                return 0 if v < 0 else n - 1 if v > 0 else n // 2

            f[q, edge(cz, 7), edge(cy, 9), edge(cx, 11)] = 1.0
        g = _stream(f)
        _zero_external_inflow(g)
        self.assertEqual(float(g.sum()), 0.0)

    def test_transverse_face_tangential_link(self):
        f = torch.zeros((19, 7, 9, 11))
        f[1, 6, 4, 5] = 1.0
        g = _stream(f)
        _zero_external_inflow(g)
        self.assertEqual(torch.nonzero(g[1]).tolist(), [[6, 4, 6]])

    def test_unequal_velocities_isolate_advective_flux(self):
        rho = torch.ones((4, 5, 8), dtype=torch.float64)
        zero = torch.zeros_like(rho)
        ux = zero.clone()
        ux[:, :, 1] = 0.045
        ux[:, :, -2] = -0.025
        f = equilibrium3d(rho, ux, zero, zero)
        cv = control_volume_momentum_balance(f, 0.045)
        # Equal pressure, unequal speeds. The normal stress is even in u_x.
        self.assertAlmostEqual(cv["f_cv"], 20 * (0.045**2 - 0.025**2), places=8)
        self.assertAlmostEqual(cv["inlet_mass_flux"], 20 * 0.045, places=8)
        self.assertAlmostEqual(cv["outlet_mass_flux"], -20 * 0.025, places=8)

    def test_pressure_without_advection(self):
        observed, expected = flux_pair()
        self.assertAlmostEqual(observed, expected, places=8)

    def test_uniform_pressure_and_velocity(self):
        rho = torch.ones((4, 5, 8), dtype=torch.float64)
        v = torch.zeros_like(rho)
        f = equilibrium3d(rho, v + 0.02, v, v)
        self.assertAlmostEqual(control_volume_momentum_balance(f, 0.02)["f_cv"], 0.0, places=8)


if __name__ == "__main__":
    print("reported vs expected face momentum difference", flux_pair())
    unittest.main(verbosity=2)
