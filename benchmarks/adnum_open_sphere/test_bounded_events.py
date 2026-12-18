import unittest

import numpy as np
from bounded_events import increment, isolate, trace_jump


class Bounds(unittest.TestCase):
    def test_hidden_pair_and_miss(self):
        def field(i, t):
            return (t - 0.217) * (t - 0.219), 2 * t - 0.436

        r = isolate(field, [2], 0, 1)
        self.assertEqual(len(r.roots), 2)
        self.assertFalse(r.unresolved)
        for (_, a, b, inside), t in zip(r.roots, (0.217, 0.219), strict=True):
            self.assertTrue(a < t < b)
            self.assertEqual(inside, t < 0.218)
        self.assertTrue(isolate(field, [2], 0, 1, depth=2).unresolved)
        self.assertTrue(isolate(field, [2], 0, 1, budget=1).unresolved)

    def test_multiple_root_and_flat_endpoint(self):
        for n, v in [(2, 0.231), (1, 0.0), (3, 0.21)]:

            def level(i, t, n=n, v=v):
                return (t - v) ** n, n * (t - v) ** (n - 1)

            r = isolate(level, [6], 0, 1, depth=14)
            self.assertTrue(any(a <= v <= b for _, a, b in r.unresolved))
            self.assertFalse(r.roots)

    def test_no_root_and_two_linear(self):
        def level(i, t):
            return t - np.array([-1.0, 0.5, 0.6])[i], np.ones_like(t)

        r = isolate(level, np.zeros(3), 0, 1)
        self.assertEqual([z[0] for z in r.roots], [1, 2])
        self.assertEqual(r.excluded, 1)
        self.assertFalse(r.unresolved)

    def test_bad_input(self):
        for m in ([], [float("nan")], [-1.0], [[1.0]]):
            with self.assertRaises(ValueError):
                isolate(None, m, 0, 1)
        with self.assertRaises(ValueError):
            isolate(lambda i, t: (t, t * np.nan), [2], -1, 1)

    def test_affine_traces(self):
        self.assertAlmostEqual(trace_jump((4.4, -4), (7.3, 3), 0.1), 3)
        for h in (0.2, 0.1, 0.05):
            j = trace_jump((h * h, -2 * h), (3 + 2 * h * h, 4 * h), h)
            self.assertAlmostEqual((j - 3) / h**2, -1)

    def test_multiple_signed_events(self):
        def f(x):
            return 2 * x * x + 4 * (x > -0.3) - 2 * (x > 0.5), 4 * x

        for a, b in ((-1, 2), (2, -1)):
            d = increment(f, a, b, [-0.3, 0.5], 1e-4)
            self.assertAlmostEqual(d["total"], f(b)[0] - f(a)[0])
            self.assertAlmostEqual(d["smooth"], 2 * (b * b - a * a))
            self.assertEqual(len(d["jumps"]), 2)

    def test_reject_overlaps(self):
        for ev in ([0.1, 0.1], [1], [0.2, 0.1], [0.01], [-0.2]):
            with self.assertRaises(ValueError):
                increment(None, 0, 1, ev, 0.02)
        with self.assertRaises(ValueError):
            increment(lambda _: (0, np.nan), 0, 1, [], 0.01)


if __name__ == "__main__":
    unittest.main()
