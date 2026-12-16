"""Independent polynomial reconstruction, transient force and switch tests."""

import io
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from cut_shape import cuts, event_balance, local_stencil, stencil_status
from test_cut_shape import compile_binary, ellipsoid
from test_open import full_domain


def polynomial(x, nodes, data):
    y = np.zeros_like(x)
    for j, value in enumerate(data):
        term = value.copy()
        for k, node in enumerate(nodes):
            if k != j:
                term *= (x - node) / (nodes[j] - node)
        y += term
    return y


def central(h, a, n, f, b, r):
    return polynomial(h - 1, [-1, 0, h], [n, a, b])


def smooth(h, a, n, f, b, r):
    left = polynomial(h - 1, [-2, -1, 0], [f, n, a])
    right = polynomial(h - 1, [0, h, h + 1], [a, b, r])
    w = np.clip((h - 0.75) / 0.5, 0.0, 1.0)
    return (1 - w) ** 2 * (1 + 2 * w) * left + w * w * (3 - 2 * w) * right


class Switch(unittest.TestCase):
    def test_rule_and_topology(self):
        z = cuts(ellipsoid(0), 8)

        def sample(t):
            q = z.q.copy()
            q[0] = 0.5 + t
            return replace(z, q=q)

        with self.assertRaises(ValueError):
            local_stencil(sample, [1e-4])
        for rule in ["central", "smooth"]:
            _, mid, _, trials = local_stencil(sample, [1e-4], rule=rule)
            self.assertEqual(trials, [(1e-4, "local")])
            self.assertTrue(mid.packet(rule=rule).startswith("CUT1"))
            self.assertEqual(stencil_status(z, z, cuts(ellipsoid(0.04), 8), rule=rule), "topology")
        with self.assertRaises(ValueError):
            z.packet(rule="typo")

    def test_event_balance(self):
        # Piecewise affine signals with known jumps, in two units.
        s = np.array([1.0, -4.0])
        k = np.array([-1.0, 2.0])
        jump = np.array([0.002, -0.005])

        def delta(t):
            return jump + t * (s + k)

        a, b, c = event_balance(0.04, 0.001, 0.0001, s, k, delta(0.001), delta(0.0001))
        np.testing.assert_allclose(a, 0.04 * (s + k))
        np.testing.assert_allclose(b, jump)
        np.testing.assert_allclose(c, delta(0.04))

    def test_rejections(self):
        for width, x, h in [
            (1, 0.01, 0.01),
            (1, 0.9, 0.01),
            (1, 0.01, 0),
            (1, 0.01, 0.009),
            (np.inf, 0.01, 0.001),
        ]:
            with self.assertRaises(ValueError):
                event_balance(width, x, h, 1.0, 2.0, 0.0, 0.0)
        for y in (np.nan, [], [1.0, 2.0]):
            with self.assertRaises(ValueError):
                event_balance(1, 0.01, 0.001, 1.0, 2.0, y, 0.0)


class Return(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temp.name)
        cls.ref = {}
        for opt, rule in [(1, central), (2, smooth)]:
            binary = cls.folder / str(opt)
            compile_binary("open_sphere.cpp", binary, [f"-DADNUM_RETURN={opt}"])
            cls.ref[opt] = (binary, full_domain(52, True, return_rule=rule))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def solve(self, opt, r, seed):
        cmd = [self.ref[opt][0], *map(str, (6, 2, 3, 4, 0.06, 0.02, r, 52, 1, seed, "quadratic"))]
        return np.loadtxt(
            io.StringIO(subprocess.check_output(cmd, text=True)), delimiter=",", skiprows=1
        )

    def test_independent_full_box(self):
        for opt, (_, ref) in self.ref.items():
            with self.subTest(opt=opt):
                z = self.solve(opt, 3, "r")
                np.testing.assert_allclose(z[:, 7], ref, rtol=1e-11, atol=1e-12)

    def test_force_tangents(self):
        for opt in self.ref:
            with self.subTest(opt=opt):
                h = 1.0e-6
                a, b = [self.solve(opt, 3 + t, "off") for t in (-h, h)]
                np.testing.assert_allclose(
                    (b[:, [5, 7]] - a[:, [5, 7]]) / (2 * h),
                    self.solve(opt, 3, "r")[:, [6, 8]],
                    rtol=3.0e-6,
                    atol=2.0e-8,
                )

    def test_exact_half_and_band_joins(self):
        # D6, axis-directed link at y=z=0.5 from the x=3.5 fluid point.
        for q in [0.375, 0.5, 0.625]:
            r = np.sqrt((3.5 - q) ** 2 + 0.5)
            for opt in self.ref:
                with self.subTest(opt=opt, q=q):
                    h = 1.0e-7
                    a, b = [self.solve(opt, r + t, "off") for t in (-h, h)]
                    ad = self.solve(opt, r, "r")
                    if q == 0.5:
                        self.assertLess(ad[0, 4], 1.0e-12)
                    np.testing.assert_allclose(
                        (b[:, 7] - a[:, 7]) / (2 * h), ad[:, 8], rtol=5.0e-5, atol=3.0e-7
                    )


if __name__ == "__main__":
    unittest.main()
