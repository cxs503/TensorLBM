"""Numerical and failure-path checks. Run directly from the benchmark directory."""

import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from reproduce import PREV, compile_all
from transfer import links, select

sys.path.insert(0, str(PREV))
from adjoint import Replay
from link_defect import weights


class Verification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.b = Path(cls.tmp.name) / "build"
        compile_all(cls.b)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def invoke(self, name, *args, buf=None):
        r = subprocess.run(
            [self.b / name, *map(str, args)], input=buf, capture_output=True, check=True
        )
        return np.loadtxt(io.BytesIO(r.stdout), delimiter=",", skiprows=1, ndmin=2), np.fromstring(
            r.stderr.decode(), sep=" "
        ) if name == "interface" else r.stderr

    def mask(self, value):
        return "".join(
            f"{int(i)} {int(a)} {value}\n" for i, a, _, _ in links(self.b / "var", 20)[::-1]
        ).encode()

    def test_sparse_parity(self):
        for v, mode in [(0, "trt"), (1, "quadratic")]:
            a, _ = self.invoke("var", 20, 400, buf=self.mask(v))
            b, _ = self.invoke("uniform", 20, 0.05, 1, 10, 30, 0, mode)
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)

    def test_mask_validation(self):
        mask = self.mask(1)
        for bad in (mask + b"0 1 1\n", mask[mask.find(b"\n") + 1 :], self.mask(2), mask + b"bad"):
            r = subprocess.run(
                [self.b / "var", "20", "20"], input=bad, capture_output=True, check=False
            )
            self.assertEqual(r.returncode, 2)

    def test_sort(self):
        self.assertEqual(select(np.array([-2, 2, 0.2]), 1).tolist(), [1, 0, 0])

    def test_adjoint_independent_state(self):
        # Small deterministic perturbation excites both walls and both open ends.
        m = Replay()
        f = m.w.numpy() + np.random.default_rng(2716).normal(0, 1e-6, (9, m.n))
        p = self.b / "field.bin"
        f.tofile(p)
        v, t = self.invoke("reverse", p, 40)
        v = v[np.lexsort((v[:, 0], v[:, 1]))]
        self.assertEqual(len(t.splitlines()), 3)
        goal, g = weights(m, torch.from_numpy(f), n=40, block=8, stride=10, tail=20)
        np.testing.assert_array_equal(v[:, :2], np.column_stack([m.i, m.a]))
        np.testing.assert_allclose(v[:, 2], g, rtol=2e-9, atol=3e-13)
        np.testing.assert_allclose(v[:, 3], goal, atol=1e-11)

    def test_bad_snapshot(self):
        p = self.b / "bad.bin"
        p.write_bytes(b"partial")
        self.assertEqual(subprocess.run([self.b / "reverse", p, "40"], check=False).returncode, 2)

    def test_closed_equilibrium(self):
        for damp in [0, 1]:
            v, flux = self.invoke("interface", 8, 100, damp, "rest")
            self.assertLess(max(abs(flux)), 1e-12)
            self.assertLess(abs(v[:, 2:] - 1).max(), 1e-12)

    def test_pulse(self):
        for damp in [0, 1]:
            v, flux = self.invoke("interface", 8, 300, damp, "pulse")
            self.assertLess(abs(v[:, 1]).max(), 1e-12)
            self.assertGreater(abs(v[:, 2] - 1).max(), 1e-6)
            self.assertLess(max(abs(flux)), 1e-12)

    def test_shifted_indices(self):
        v, _ = self.invoke("interface", 8, 400, 1, "channel")
        a, _ = self.invoke("interface", 8, 400, 1, "channel", "mask", buf=self.mask(0))
        np.testing.assert_array_equal(v, a)

    def test_sphere_tangent(self):
        def sim(h):
            v, _ = self.invoke("sphere", 16, 2 + h, 240, int(h == 0), 0.001)
            return v[-1]

        a, b, c = sim(0), sim(1e-4), sim(-1e-4)
        np.testing.assert_array_equal(b[1:4], c[1:4])
        for j in (5, 7):
            self.assertAlmostEqual((b[j] - c[j]) / 2e-4 / a[j + 1], 1, places=6)
        self.assertLess(abs(a[9:]).max(), 1e-14)

    def test_resume_input(self):
        p = self.b / "bad_resume.bin"
        p.write_bytes(b"short")
        self.assertEqual(
            subprocess.run([self.b / "resume", "10", p, "0"], check=False).returncode, 2
        )

    def test_zero_load(self):
        v, _ = self.invoke("sphere", 16, 2, 32, 1, 0.0)
        self.assertEqual(np.max(np.abs(v[:, 5:])), 0)


if __name__ == "__main__":
    unittest.main()
