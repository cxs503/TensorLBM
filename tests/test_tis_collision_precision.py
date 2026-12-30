"""Real collision regression; independent direction-wise moment reduction."""
import unittest

import torch

from tensorlbm.collision_precision import collide_bgk3d_mixed
from tensorlbm.d3q19 import C, equilibrium3d
from tensorlbm.solver3d import collide_bgk3d, stream3d


def residual(before, after):
    delta = before.double() - after.double()
    return torch.stack(
        [delta.sum(dim=0)] + [
            (delta * C[:, k].reshape(19, 1, 1, 1)).sum(dim=0)
            for k in range(3)
        ]
    )


class MixedCollisionTest(unittest.TestCase):
    def setUp(self):
        z, y, x = torch.meshgrid(
            *(torch.arange(5, dtype=torch.float32) for _ in range(3)),
            indexing="ij",
        )
        rho = 1 + 0.03 * torch.sin(x) * torch.cos(y)
        self.f = equilibrium3d(
            rho, 0.03 + 0.015 * torch.sin(y), 0.01 * torch.cos(z),
            torch.zeros_like(rho),
        )
        # Streaming makes the next collision genuinely non-equilibrium.
        self.f = stream3d(self.f)

    def test_adjacent_rounding_and_all_four_moments(self):
        f = self.f
        original = f.clone()
        ideal = collide_bgk3d(f.reshape(19, 1, 1, -1).double(), 0.7).reshape_as(f)
        nearest = collide_bgk3d_mixed(f, 0.7, chunk_cells=125)
        candidate = collide_bgk3d_mixed(
            f, 0.7, policy="four_moment", chunk_cells=125
        )
        self.assertTrue(torch.equal(f, original))
        self.assertTrue(torch.equal(nearest, ideal.float()))
        self.assertEqual(candidate.dtype, torch.float32)
        self.assertEqual(candidate.shape, f.shape)
        self.assertTrue(torch.isfinite(candidate).all())
        self.assertTrue((candidate >= 0).all())
        adjacent = torch.nextafter(
            nearest, torch.where(ideal > nearest.double(), float("inf"), -float("inf"))
        )
        self.assertTrue(((candidate == nearest) | (candidate == adjacent)).all())
        baseline = residual(f, nearest).abs()
        result = residual(f, candidate).abs()
        self.assertTrue((result <= baseline + 1e-15).all())
        self.assertTrue(result.sum() <= baseline.sum() + 1e-15)
        print("independent residual L1 nearest/candidate:", baseline.sum().item(), result.sum().item())

    def test_periodic_real_steps(self):
        f = self.f
        for _ in range(12):
            nearest = collide_bgk3d_mixed(f, 0.7, chunk_cells=31)
            candidate = collide_bgk3d_mixed(
                f, 0.7, policy="four_moment", chunk_cells=31
            )
            self.assertTrue(
                (residual(f, candidate).abs() <= residual(f, nearest).abs() + 1e-15).all()
            )
            f = stream3d(candidate)
        self.assertTrue(torch.isfinite(f).all())

    def test_scope_rejections(self):
        for f in (self.f.double(), self.f.clone().requires_grad_(), -self.f):
            with self.assertRaises(ValueError):
                collide_bgk3d_mixed(f, 0.7)
        with self.assertRaises(ValueError):
            collide_bgk3d_mixed(self.f, 0.5)
        with self.assertRaises(ValueError):
            collide_bgk3d_mixed(self.f, 0.7, policy="unknown")


if __name__ == "__main__":
    unittest.main()
