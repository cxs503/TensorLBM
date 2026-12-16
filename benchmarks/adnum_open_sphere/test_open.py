"""Checks for the finite-inertia research driver. Run directly, CPU only."""

import io
import itertools
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np


def full_domain(steps, exterior=False, product=None, return_rule=None):
    """Small independent full-box reference, without midplane reflection.

    In the short test the force stencil cannot see any outer boundary.
    The longer test assigns kinetic inflow, downstream pressure correction
    and the two slip faces on each transverse axis, without a midplane.
    """
    r, speed, viscosity = 3.0, 0.06, 0.02
    shape = (30, 24, 24) if exterior else (28, 28, 28)
    center = np.array([12, 12, 12]) if exterior else np.array([14, 14, 14])
    site = np.indices(shape).reshape(3, -1).T - center + 0.5
    count = int(np.prod(shape))
    directions = np.array(
        [v for v in itertools.product(range(-1, 2), repeat=3) if sum(i * i for i in v) < 3]
    )
    lens = np.sum(directions**2, 1)
    weight = np.array([1 / 3, 1 / 18, 1 / 36])[lens]
    solid = np.sum(site**2, 1) < r * r

    def shift(v, c):
        return np.roll(v.reshape(shape), c, (0, 1, 2)).ravel()

    def equilibrium(rho, u):
        e = 3 * (directions @ u)
        return weight[:, None] * (rho + e + 0.5 * e**2 - 1.5 * np.sum(u * u, axis=0))

    f = equilibrium(np.zeros(count), np.broadcast_to([[speed], [0.0], [0.0]], (3, count)))

    def padded(f):
        field = np.zeros((19, *(n + 2 for n in shape)))
        grid = f.reshape(19, *shape)
        field[:, 1:-1, 1:-1, 1:-1] = grid
        field[:, 0, 1:-1, 1:-1] = inlet[:, None, None]
        field[:, -1, 1:-1, 1:-1] = grid[:, -1] - weight[:, None, None] * grid[:, -1].sum(axis=0)
        for k, c in enumerate(directions):
            # Fill y and z from the physical cells. Handle doubly reflected
            # populations explicitly from the interior, never a ghost.
            for axis in (1, 2):
                reflected = c.copy()
                reflected[axis] *= -1
                j = lookup[tuple(reflected)]
                for ghost, source in ((0, 1), (-1, -2)):
                    if axis == 1:
                        field[k, :, ghost, 1:-1] = field[j, :, source, 1:-1]
                    else:
                        field[k, :, 1:-1, ghost] = field[j, :, 1:-1, source]
            for a, i in ((0, 1), (-1, -2)):
                for b, j in ((0, 1), (-1, -2)):
                    field[k, :, a, b] = field[lookup[c[0], -c[1], -c[2]], :, i, j]
        return field

    lookup = {tuple(c): i for i, c in enumerate(directions)}
    inlet = f[:, 0].copy()
    forces = []
    omega = 1 / (0.5 + 3 * viscosity)
    for _ in range(steps):
        g = np.empty_like(f)
        if exterior:
            field = padded(f)
        force = 0.0
        for j, c in enumerate(directions):
            other = len(directions) - 1 - j
            if exterior:
                cuts = tuple(slice(1 + s, 1 + s + n) for s, n in zip(c, shape, strict=True))
                g[other] = field[other][cuts].ravel()
            else:
                g[other] = shift(f[other], -c)
            if not np.any(c):
                continue
            wet = (~solid) & shift(solid, -c)
            loc = site[wet]
            dot = loc @ c
            h = 2 * (-dot - np.sqrt(dot**2 - lens[j] * (np.sum(loc**2, 1) - r * r))) / lens[j]
            near = shift(f[j], c)[wet]
            far = shift(f[j], 2 * c)[wet]
            incoming = shift(f[other], c)[wet]
            back = np.where(
                h < 1,
                f[j, wet] * h * (1 + h) / 2 + near * (1 - h * h) - far * h * (1 - h) / 2,
                (2 * f[j, wet] + 2 * (h * h - 1) * f[other, wet] - h * (h - 1) * incoming)
                / (h * (1 + h)),
            )
            if return_rule is not None:
                back = return_rule(h, f[j, wet], near, far, f[other, wet], incoming)
            force += c[0] * np.sum(f[j, wet] + back)
            g[other, wet] = back
        forces.append(force)
        g[:, solid] = 0
        eq = equilibrium(g.sum(0), directions.T @ g)
        if product is None:
            f = eq + (1 - omega) * 0.5 * ((g - eq) + (g - eq)[::-1])
        else:
            # Independent TRT update with even and odd parts of f-f_eq.
            odd = omega if product == 0 else 1 / (0.5 + product / (3 * viscosity))
            neq = g - eq
            f = g - 0.5 * (omega + odd) * neq - 0.5 * (omega - odd) * neq[::-1]
    return forces


class SphereTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.exe = Path(cls.temp.name) / "sphere"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fopenmp-simd",
                "-ffp-contract=off",
                str(Path(__file__).with_name("open_sphere.cpp")),
                "-o",
                cls.exe,
            ],
            check=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def solve(self, seed="off", r=3.0, nu=0.02, wall="quadratic", n=24, band=None):
        args = [6, 2, 3, 4, 0.06, nu, r, n, 1, seed, wall]
        if band:
            args.append(band)
        result = subprocess.check_output([self.exe, *map(str, args)], text=True)
        data = np.loadtxt(io.StringIO(result), skiprows=1, delimiter=",", ndmin=2)
        self.assertEqual(data.shape, (n, 12))
        self.assertTrue(np.isfinite(data).all())
        return data

    def test_full_domain_force(self):
        data = self.solve(n=6)
        np.testing.assert_allclose(data[:, 7], full_domain(6), rtol=1e-12, atol=1e-13)

    def test_full_box_with_inlet_outlet_and_slip(self):
        data = self.solve(n=52)
        np.testing.assert_allclose(data[:, 7], full_domain(52, True), rtol=1e-11, atol=1e-12)

    def tangent(self, seed, wall):
        h = 1e-5 if seed == "r" else 1e-7
        original = {"r": 3.0, "nu": 0.02}[seed]
        plus = self.solve(wall=wall, **{seed: original + h})
        minus = self.solve(wall=wall, **{seed: original - h})
        ad = self.solve(seed=seed, wall=wall)
        np.testing.assert_array_equal(plus[:, 1:4], minus[:, 1:4])
        np.testing.assert_allclose(
            ad[:, [6, 8]], (plus[:, [5, 7]] - minus[:, [5, 7]]) / (2 * h), rtol=1e-6, atol=2e-7
        )
        np.testing.assert_allclose(ad[:, [5, 7]], self.solve(wall=wall)[:, [5, 7]], rtol=1e-12)

    def test_radius(self):
        self.tangent("r", "quadratic")

    def test_viscosity(self):
        self.tangent("nu", "quadratic")

    def test_linear(self):
        self.tangent("r", "linear")

    def test_surface_band(self):
        file = Path(self.temp.name) / "shell.csv"
        self.solve("nu", band=file)
        arr = np.loadtxt(file, delimiter=",", skiprows=1)
        r = np.linalg.norm(arr[:, :3], axis=1)
        self.assertTrue(np.all((r > 3) & (r <= 8)))
        self.assertGreater(np.max(abs(arr[:, 7:])), 0)
        self.assertTrue(np.isfinite(arr).all())

    def test_bad_arguments(self):
        for key, value in [
            ("nu", float("nan")),
            ("wall", "missing"),
            ("n", 0),
            ("seed", "bad"),
            ("r", 2),
        ]:
            with self.assertRaises(subprocess.CalledProcessError):
                self.solve(**{key: value})


if __name__ == "__main__":
    unittest.main()
