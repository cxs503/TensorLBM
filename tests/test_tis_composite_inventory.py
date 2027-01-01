"""Independent AMR owned-volume accounting and real periodic negative control."""

import unittest

import torch

from tensorlbm.amr_composite_inventory import measure_composite_inventory
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.solver3d import collide_bgk3d, stream3d
from tensorlbm.static_block_amr import (
    AMRAdvanceResult,
    BoxRegion,
    NestedStaticBlockAMR3D,
    StaticBlockAMRConfig,
)


def make(depth, cap=0.2):
    n = 10
    z, y, x = torch.meshgrid(
        *(torch.arange(n, dtype=torch.float64) for _ in range(3)), indexing="ij"
    )
    rho = 1 + 0.03 * torch.sin(2 * torch.pi * x / n) * torch.cos(2 * torch.pi * y / n)
    ux = 0.03 + 0.015 * torch.sin(2 * torch.pi * y / n)
    f = equilibrium3d(rho, ux, 0.01 * torch.cos(2 * torch.pi * z / n), torch.zeros_like(z))
    configs = []
    tau = 0.7
    for _ in range(depth):
        c = StaticBlockAMRConfig(
            BoxRegion(3, 7, 3, 7, 3, 7),
            tau,
            ghost_interpolation="trilinear",
            maximum_reflux_correction_fraction=cap,
        )
        configs.append(c)
        tau = c.tau_fine
    return NestedStaticBlockAMR3D(f, configs), configs


class TestCompositeInventory(unittest.TestCase):
    def test_owned_volume_and_exclusion(self):
        amr, configs = make(4)
        levels = [f.clone() for f in amr.level_populations]
        initial = measure_composite_inventory(levels, configs)
        self.assertEqual(initial.volume, 1000.0)
        self.assertEqual(initial.owned_cells, (936, 448, 448, 448, 512))
        # Deliberately perturb only redundant storage, never physical owners.
        for i, f in enumerate(levels):
            if i:
                f[:, 0, :, :] += 100.0
                f[:, -1, :, :] += 100.0
                f[:, :, 0, :] += 100.0
                f[:, :, -1, :] += 100.0
                f[:, :, :, 0] += 100.0
                f[:, :, :, -1] += 100.0
            if i < len(configs):
                f[:, 3:7, 3:7, 3:7] += 100.0
        self.assertEqual(initial, measure_composite_inventory(levels, configs))
        levels[-1][0, 2, 2, 2] += 1.0
        after = measure_composite_inventory(levels, configs)
        self.assertAlmostEqual(after.mass - initial.mass, 2.0 ** (-12), places=12)
        self.assertEqual(after.momentum, initial.momentum)

    def test_real_periodic_negative_control(self):
        def drift(cap):
            amr, configs = make(4, cap)
            initial = measure_composite_inventory(amr.level_populations, configs)

            def advance(f, tau, level, substep):
                post = collide_bgk3d(f, tau)
                return AMRAdvanceResult(stream3d(post), post)

            for _ in range(2):
                amr.step(advance)
            final = measure_composite_inventory(amr.level_populations, configs)
            self.assertTrue(final.finite)
            return abs(final.mass - initial.mass), max(
                abs(a - b) for a, b in zip(final.momentum, initial.momentum)
            )

        good = drift(0.2)
        bad = drift(1e-8)
        self.assertLess(max(good), 1e-9)
        self.assertGreater(max(bad), 1e-5)

    def test_malformed_geometry_rejected(self):
        amr, configs = make(2)
        levels = list(amr.level_populations)
        levels[1] = levels[1][:, :, :, :-1]
        with self.assertRaises(ValueError):
            measure_composite_inventory(levels, configs)
