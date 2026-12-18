"""Analytic and numerical tests for event-aware shape averaging and wide runs."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from cut_shape import cuts
from site_events import scan_sites, split_rule
from test_cut_shape import compile_binary, ellipsoid
from test_surface import single


class Events(unittest.TestCase):
    def test_batched_bisection(self):
        # A signed coordinate with two roots and a distinct linear crossing.
        points = [[0, 1, 2], [-1, 3, 0]]

        def field(p, t):
            return np.where(p[:, 0] == 0, (t - 0.117) * (t + 0.24), 0.131 - t)

        result = scan_sites(field, points, -0.4, 0.4, 13)
        self.assertEqual([x.site for x in result], [tuple(points[i]) for i in (0, 0, 1)])
        self.assertEqual([x.enters for x in result], [True, False, True])
        for x, expected in zip(result, (-0.24, 0.117, 0.131), strict=True):
            self.assertAlmostEqual(x.t, expected, places=12)
            self.assertLessEqual(x.bracket[0], expected)
            self.assertGreaterEqual(x.bracket[1], expected)
        self.assertEqual(scan_sites(field, points, 0.2, 0.4, 5), [])

    def test_hidden_pair_and_rejection(self):
        pts = [[0, 0, 0]]

        def pair(p, t):
            return (t - 0.11) * (t - 0.12)

        self.assertEqual(scan_sites(pair, pts, 0.0, 1.0, 1), [])
        self.assertEqual(len(scan_sites(pair, pts, 0.0, 1.0, 257)), 2)
        for p, fun in [
            (pts, lambda p, t: t),
            (pts * 2, pair),
            (pts, lambda p, t: 0.0),
            (pts, lambda p, t: t + np.nan),
        ]:
            with self.assertRaises(ValueError):
                scan_sites(fun, p, -1.0, 1.0, 4)

    def test_tangency_and_sampled_endpoint_limits(self):
        pts = [[0, 0, 0]]

        # A tangency has no sign change. The scanner is intentionally a
        # sign-change detector, so it cannot certify that no event exists.
        tangent = lambda p, t: (t - 0.123) ** 2
        self.assertEqual(scan_sites(tangent, pts, 0.0, 1.0, panels=4), [])

        # A root exactly on a sampled endpoint or interior panel is rejected
        # as ambiguous rather than returned as a zero-width bracket.
        for root, start, stop, panels in [
            (0.0, 0.0, 1.0, 4),
            (1.0, 0.0, 1.0, 4),
            (0.25, 0.0, 1.0, 4),
        ]:

            def at_root(p, t, root=root):
                return t - root

            with self.assertRaises(ValueError):
                scan_sites(at_root, pts, start, stop, panels=panels)

    def test_two_jumps(self):
        a, w = 0.03, 0.4
        x = [-0.09, 0.13]
        r = split_rule(a, w, x)
        p = r.nodes
        # A quadratic and two exact Heaviside contributions give a closed form.
        val = p * p + 1.5 * (p > x[0]) - 2.3 * (p > x[1])
        d = r.evaluate(val, 2 * p)
        z = (np.array(x) - a) / w
        k = 15 / 16 * (1 - z * z) ** 2
        exact = 2 * a + (k @ [1.5, -2.3]) / w
        self.assertAlmostEqual(d["local"], 2 * a, places=12)
        self.assertAlmostEqual(d["derivative"], exact, places=12)
        self.assertAlmostEqual(d["by_parts"], exact, places=12)
        self.assertAlmostEqual(d["correction"], exact - 2 * a, places=12)

    def test_smooth_path_and_tensor(self):
        for a in [-0.4, 0.2]:
            for events in [[], [-0.1]]:
                w = 0.6
                r = split_rule(a, w, events, 4)
                p = r.nodes
                val = np.stack([p, p**2, np.ones_like(p)], axis=1)
                dv = np.stack([np.ones_like(p), 2 * p, np.zeros_like(p)], axis=1)
                data = r.evaluate(val, dv)
                np.testing.assert_allclose(data["mean"], [a, a * a + w * w / 7.0, 1.0], atol=1e-14)
                for name in ("local", "derivative", "by_parts"):
                    np.testing.assert_allclose(data[name], [1.0, 2 * a, 0.0], atol=1e-13)

    def test_discrete_derivative(self):
        def solve(c):
            r = split_rule(c, 0.27, [-0.04, 0.16], 3)
            p = r.nodes
            step = np.where(p < -0.04, -1.0, np.where(p < 0.16, 1.0, 0.0))
            return r.evaluate(np.sin(3 * p) + step, 3 * np.cos(3 * p))

        a = 0.025
        h = 1e-6
        d = solve(a)
        fd = (solve(a + h)["mean"] - solve(a - h)["mean"]) / (2 * h)
        self.assertAlmostEqual(d["derivative"], fd, places=8)
        self.assertGreater(abs(d["derivative"] - d["local"]), 1e-1)

    def test_rule_guard(self):
        for e in ([1.0], [0.0, 0.0], [0.1, 0.0], [float("nan")], [[0.1]]):
            with self.assertRaises(ValueError):
                split_rule(0.0, 1.0, e)
        for w, n in [(0.0, 5), (-1.0, 3), (np.inf, 3), (1.0, 2), (1.0, 1.5)]:
            with self.assertRaises(ValueError):
                split_rule(0.0, w, [], n)
        r = split_rule(0.0, 1.0, [], 4)
        for v in ([0.0], [0.0, 0.0, np.nan, 0.0], []):
            with self.assertRaises(ValueError):
                r.mean(v)
        with self.assertRaises(ValueError):
            r.evaluate(np.ones(4), np.ones(3))

    def test_d32_packets(self):
        z = cuts(ellipsoid(0.0), 32)
        self.assertGreater(len(z.links), 3000)
        p = (z.links[:, :3] + 0.5) / 32
        from cut_shape import C

        np.testing.assert_allclose(
            np.linalg.norm(p + z.q[:, None] * C[z.links[:, 3]] / 32, axis=1),
            0.5,
            atol=1.0e-13,
            rtol=0,
        )
        with self.assertRaises(ValueError):
            cuts(ellipsoid(0.0), 34)


class Parallel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        for tag, flags in [
            ("serial", ["-DADNUM_WIDE"]),
            ("parallel", ["-DADNUM_WIDE", "-DADNUM_PARALLEL", "-fopenmp"]),
        ]:
            compile_binary("surface.cpp", cls.root / tag, flags)

    def invoke(self, tag, packet, seed="off", d=8, n=24):
        p = self.root / "wall"
        p.write_text(packet)
        return subprocess.run(
            [str(self.root / tag), str(d), str(0.5 * d), ".016", str(n), "1", seed, str(p)],
            capture_output=True,
            env={**os.environ, "OMP_NUM_THREADS": "3"},
        )

    def test_same_history(self):
        for raw, seed in [
            (single(), "off"),
            (cuts(ellipsoid(0.003), 8).packet(), "shape"),
            ("IBM1 2 1e-5\n2 0 3 0 1 0.2\n-2 0 2.1 0 1.6 0\n", "shape"),
        ]:
            a, b = [self.invoke(tag, raw, seed) for tag in ("serial", "parallel")]
            for p in (a, b):
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertEqual(len(p.stdout.splitlines()), 25)
            self.assertEqual(a.stdout, b.stdout)

    def test_oversize_rejected_before_allocation(self):
        for d, seed in [(32, "shape"), (34, "off"), (27, "off")]:
            p = self.invoke("parallel", single(), seed, d)
            self.assertEqual(p.returncode, 2)
            self.assertIn(b"arguments", p.stderr)


if __name__ == "__main__":
    unittest.main()
