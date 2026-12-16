"""No external neural network needed for these independent tests."""

import io
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from cut_shape import C, cuts, local_stencil, stencil_status, two_grid
from test_open import full_domain

HERE = Path(__file__).resolve().parent


def ellipsoid(t, ratio=1.0):
    rate = np.array([-2.0, 1.0, 1.0])
    w = np.exp(t * rate)

    def field(x, grad):
        v = ratio * ((x * x) @ w - 0.25)
        if grad:
            return v, ratio * 2 * x * w, ratio * ((x * x) @ (w * rate))
        return v

    return field


def compile_binary(src, dst, flags):
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-ffp-contract=off", *flags, str(HERE / src), "-o", str(dst)],
        check=True,
    )


class ShapeTests(unittest.TestCase):
    def test_two_grid(self):
        for p in (1, 2):
            self.assertAlmostEqual(two_grid(8, 12, 1 + 3 / 8**p, 1 + 3 / 12**p, p), 1.0, places=13)
        for arg in [
            (8, 8, 1, 1, 2),
            (8, 12, np.nan, 1, 2),
            (8, 12, [2, 3], 1, 2),
            (8, 12, 2, 3, 0),
        ]:
            with self.assertRaises(ValueError):
                two_grid(*arg)

    def test_root_and_slope(self):
        d = 8
        z = cuts(ellipsoid(0), d)
        p = (z.links[:, :3] + 0.5) / d
        e = C[z.links[:, 3]] / d
        a = (e**2).sum(1)
        b = (p * e).sum(1)
        c = (p * p).sum(1) - 0.25
        np.testing.assert_allclose(z.q, (-b - np.sqrt(b * b - a * c)) / a, rtol=0, atol=1.0e-13)
        h = 1.0e-6
        m, p = [cuts(ellipsoid(t), d) for t in (-h, h)]
        self.assertEqual(stencil_status(m, z, p), "local")
        np.testing.assert_allclose(z.dq, (p.q - m.q) / (2 * h), atol=1.0e-7, rtol=1.0e-7)
        self.assertTrue(np.any(z.q < 0.5) and np.any(z.q > 0.5))

    def test_level_set_rescaling(self):
        x, y = [cuts(ellipsoid(0.003, k), 12) for k in (1.0, 3.0)]
        self.assertEqual(x.signature(), y.signature())
        np.testing.assert_allclose(x.dq, y.dq, atol=1.0e-12)

    def test_endpoint_and_invalid_field(self):
        def bad(x, grad):
            if not grad:
                return ellipsoid(0)(x, False)
            v, g, s = ellipsoid(0)(x, True)
            return v, np.zeros_like(g), s

        with self.assertRaisesRegex(ValueError, "grazing"):
            cuts(bad, 8)
        for field in (
            lambda x, g: np.zeros(len(x)),
            lambda x, g: np.ones(len(x)),
            lambda x, g: np.full(len(x), np.nan),
        ):
            with self.assertRaises(ValueError):
                cuts(field, 8)

    def test_branch_and_topology(self):
        def sample(t):
            return cuts(ellipsoid(t), 8)

        z = sample(0.0)
        h = z.q.copy()
        h[0] = 0.5
        bad = replace(z, q=h)
        with self.assertRaisesRegex(ValueError, "half-link"):
            bad.packet()
        self.assertEqual(stencil_status(z, z, bad), "branch")
        self.assertEqual(stencil_status(z, z, sample(0.04)), "topology")
        *_, attempts = local_stencil(sample, [0.04, 0.0001])
        self.assertEqual(attempts, [(0.04, "topology"), (0.0001, "local")])
        with self.assertRaisesRegex(ValueError, "no local"):
            local_stencil(sample, [0.04])

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder) / "flow"
            path = Path(folder) / "packet"
            compile_binary("surface.cpp", exe, [])

            def run(t, on):
                z = cuts(ellipsoid(t), 8)
                path.write_text(z.packet(on))
                cmd = [exe, "8", "4", "0.0064", "48", "2", "shape" if on else "off", path]
                out = subprocess.check_output(cmd, text=True)
                return np.loadtxt(io.StringIO(out), skiprows=1, delimiter=",")

            ad = run(0.0, True)
            h = 1.0e-6
            columns = [1, 3]
            np.testing.assert_allclose(
                ad[:, columns], run(0.0, False)[:, columns], atol=1.0e-11, rtol=0
            )
            fd = (run(h, False)[:, columns] - run(-h, False)[:, columns]) / (2 * h)
            np.testing.assert_allclose(ad[:, [2, 4]], fd, rtol=3.0e-6, atol=3.0e-7)


class Kinetics(unittest.TestCase):
    def test_against_independent_full_domain(self):
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder) / "sphere"
            for opt in (0, 2, 3):
                with self.subTest(opt=opt):
                    compile_binary("open_sphere.cpp", exe, [f"-DADNUM_TRT_16={opt}"])

                    def force(nu=0.02, seed="off"):
                        cmd = [exe, *map(str, (6, 2, 3, 4, 0.06, nu, 3, 52, 1, seed, "quadratic"))]
                        return np.loadtxt(
                            io.StringIO(subprocess.check_output(cmd, text=True)),
                            delimiter=",",
                            skiprows=1,
                        )

                    data = force(seed="nu")
                    np.testing.assert_allclose(
                        data[:, 7], full_domain(52, True, opt / 16), rtol=1.0e-11, atol=1.0e-12
                    )
                    h = 1.0e-7
                    fd = (force(0.02 + h)[:, 7] - force(0.02 - h)[:, 7]) / (2 * h)
                    np.testing.assert_allclose(data[:, 8], fd, rtol=3.0e-6, atol=3.0e-7)


if __name__ == "__main__":
    unittest.main()
