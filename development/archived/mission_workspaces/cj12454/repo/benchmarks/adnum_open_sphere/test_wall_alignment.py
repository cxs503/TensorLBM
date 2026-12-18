"""D3Q19 planar wall calibration and radial transfer. No sphere drag labels."""

import unittest

import numpy as np
from planar_shear import solve
from wall_alignment import aligned_rays, offset, phase, stencil


class TestAlignment(unittest.TestCase):
    def test_kernel(self):
        for t in np.linspace(0, 1, 101):
            p = stencil(t)
            self.assertAlmostEqual(p.sum(), 1)
            self.assertAlmostEqual(p @ np.arange(-1, 3), t)
            np.testing.assert_allclose(p, stencil(1 - t)[::-1], atol=2e-15)

    def test_steady_shear(self):
        for nu in (0.0064, 0.0096, 0.0128, 0.0256, 0.064, 0.128):
            for t in (0, 0.165, 0.25, 0.5, 0.81, 1):
                for n in (9, 18):
                    x = solve(t, nu, N=n)
                    self.assertLess(abs(x["wall"] - phase(t, nu)[0]), 2e-10)
                    self.assertLess(abs(x["impulse"] - nu), 2e-12)
                    self.assertLess(max(x["residual"], x["slope_error"]), 2e-12)

    def test_average_and_tangent(self):
        # Independent quadrature over numerical solutions, including a second penalty.
        nodes, weights = np.polynomial.legendre.leggauss(9)
        for v in (0.0064, 0.128):
            for eps in (1.0e-5, 0.01):

                def avg(nu):
                    return sum(
                        w * solve(0.5 + 0.5 * t, nu, eps)["wall"] * 0.5
                        for w, t in zip(weights, nodes, strict=True)
                    )

                b, db = offset(v, eps)
                self.assertAlmostEqual(b, avg(v), places=9)
                h = 1e-4
                self.assertLess(abs(db - (avg(v + h) - avg(v - h)) / (2 * h)), 2.0e-7)

    def test_combined_seed(self):
        u = np.array([[1.0, 0.0, 0.0], [-0.8, 0.6, 0.0]])
        r = np.array([4.0, 3.9])
        dr = np.array([0.9, -0.3])

        def sample(x):
            return aligned_rays(u, r + dr * x, dr, 0.0064 + 0.01 * x, 0.01)

        h = 1.0e-5
        np.testing.assert_allclose(
            sample(0)[:, 1::2], (sample(h) - sample(-h))[:, ::2] / (2 * h), atol=1.0e-10, rtol=0
        )
        self.assertTrue((np.linalg.norm(sample(0)[:, ::2], axis=1) < r).all())

    def test_reject(self):
        for v, eps in [(np.nan, 0.01), (-1, 0.01), (0, 1.0e-5), (0.01, 0), (0.01, np.inf)]:
            with self.assertRaises(ValueError):
                offset(v, eps)
        for t in (-0.01, 1.1, np.nan):
            with self.assertRaises(ValueError):
                stencil(t)
        for length, r, dr in ((2, 3, 0), (1, 0.1, 1), (1, 2, np.nan)):
            with self.assertRaises(ValueError):
                aligned_rays([[length, 0, 0]], [r], [dr], 0.01, 0)


if __name__ == "__main__":
    unittest.main()
