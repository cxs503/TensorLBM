"""Numerical contracts for the sphere experiment, independent of recorded tables."""

import math
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from adapt import choose
from continuum import force, moments
from extrapolate import combine
from physical import check_case
from reproduce import build
from scipy.special import spherical_jn
from surface import FP, bessel, response, solve
from unbounded import calculate, kernel


class ShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.exe = Path(cls.tmp.name) / "sphere"
        build(cls.exe)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_center_is_compatible(self):
        cmd = [self.exe, "16", "2", "64", "1", ".001"]
        self.assertEqual(
            subprocess.check_output(cmd), subprocess.check_output(cmd + ["0", "0", "0"])
        )

    def test_offset_limits(self):
        for q in ["0.51", "nan"]:
            p = subprocess.run([self.exe, "16", "2", "64", "1", ".001", q, "0", "0"], check=False)
            self.assertEqual(p.returncode, 2)

    def test_origin_changes_discrete_geometry(self):
        def state(dx):
            raw = subprocess.check_output(
                [self.exe, "24", "3", "48", "1", ".001", str(dx), "0", "0"]
            )
            return np.array(raw.splitlines()[-1].decode().split(","), float)

        a = state(0)
        b = state(0.25)
        self.assertNotEqual(a[1], b[1])
        self.assertNotEqual(a[2], b[2])

    def test_bessel_recurrence_and_derivative(self):
        z = np.array([0.35, 1.0, 3.99999, 4.0, 4.00001, 6.0, 20.0, 80.0])
        t = torch.tensor(z, dtype=FP, requires_grad=True)
        v = bessel(t, 10)
        for j in range(6):
            g = torch.autograd.grad(v[:, j].sum(), t, retain_graph=True)[0]
            np.testing.assert_allclose(v[:, j].detach(), spherical_jn(2 * j, z), atol=1e-11, rtol=0)
            np.testing.assert_allclose(g, spherical_jn(2 * j, z, True), atol=1e-11, rtol=0)

    def test_lattice_symbol(self):
        k = np.array([[0.1, 0, 0], [0, 0, 0.3]])
        H, _, _ = response(k)
        self.assertLess(abs(H[0, 0, 0]), 1e-13)
        self.assertAlmostEqual(H[0, 1, 1], 3 / (1 - math.cos(0.1)) - 0.5, places=8)
        with self.assertRaises(ValueError):
            response(np.zeros((1, 3)))

    def test_full_assembly_translation(self):
        centered = solve(24, levels=2)
        for key in ("center", "x2", "oblique"):
            d = check_case(24, 0.125, key, key == "x2")
            np.testing.assert_allclose(centered["traction"], d["traction"], atol=2e-11, rtol=0)
            if "fine" in d:
                for mode in ("fine", "coarse"):
                    self.assertLess(d[mode]["step"], 1.0e-11)
                    self.assertLess(d[mode]["force"], 1.0e-11)
                self.assertLess(d["projected_max"], 1.0e-10)

    def test_mobility_gradient(self):
        a = 0.117
        p = solve(40, a, levels=2)
        v = [solve(40, a + s * 1.0e-6, levels=2, ad=False)["K"] for s in [-1, 1]]
        self.assertLess(abs((v[1] - v[0]) * a / 2e-6 - p["slope"]), 1e-7)
        self.assertLess(p["symmetry"], 1e-12)
        self.assertGreater(p["smallest"], 0)

    def test_error_guards(self):
        for args in [(24, 0.5, 4, 2, 2), (22, 0.12, 4, 2, 2), (24, 0.1, 3, 2, 2)]:
            with self.assertRaises(ValueError):
                solve(*args)

    def test_ewald_width(self):
        p = force(0.125, 6, 0.04)
        n = force(0.125, 6, 0.05)
        np.testing.assert_allclose(p, n, atol=1e-10, rtol=0)
        self.assertAlmostEqual(n[0], n[1] + n[2])
        self.assertAlmostEqual(moments(4)[0][0], 1 / 3)

    def test_polynomial_cancellation(self):
        sizes = [96, 72, 48, 24]
        w = combine(sizes)
        self.assertAlmostEqual(sum(w), 1)
        for n in range(1, 4):
            self.assertLess(abs(w @ ((96 / np.array(sizes)) ** n)), 1.0e-12)
        with self.assertRaises(ValueError):
            combine([48, 48])

    def test_stopping_contract(self):
        # A deterministic cancellation example checks the decision logic only.
        def lookup(L, d):
            return dict(forces=[1, 0.5 + 5 / L, 0.5 - 5 / L], slope=[1, 0.2, 0.8])

        self.assertTrue(choose(lookup, False)["met"])
        self.assertFalse(choose(lookup, True)["met"])

    def test_unbounded_limit(self):
        d = calculate(8.0, 4, [4, 3, 2, 1], kernel(48, 23, 4))
        np.testing.assert_allclose(np.array(d["force"]) / 8, [1.0, 1 / 3, 2 / 3], atol=2e-3)
        np.testing.assert_allclose(d["derivative"], [1.0, 1 / 3, 2 / 3], atol=0.01)


if __name__ == "__main__":
    unittest.main()
