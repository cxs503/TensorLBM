"""Small numerical tests, independent of the archived performance claims."""

import io
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from adjoint import Replay, forward, marker, reverse
from campaign import compile_drivers
from link_defect import weights
from timing import schedule


class Drag(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.bin = cls.root / "build"
        compile_drivers(cls.bin)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def invoke(self, name, *args):
        p = subprocess.run([str(self.bin / name), *map(str, args)], capture_output=True, check=True)
        return np.loadtxt(io.BytesIO(p.stdout), skiprows=1, delimiter=","), p.stderr

    def test_legacy_parity(self):
        a, _ = self.invoke("original", 20, 0.05, 100, 2, 10, 5)
        b, _ = self.invoke("uniform", 20, 0.05, 2, 10, 5, 0)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)

    def test_pressure_and_patch(self):
        for mode in ("", "bounded", "project", "filtered", "smooth", "damp"):
            a, flux = self.invoke("patch", 20, 0.05, 1, 10, 30, 0, 4, *([mode] if mode else []))
            self.assertTrue(np.isfinite(a).all())
            np.testing.assert_array_equal(a[:, 0], np.arange(10, 401, 10))
            self.assertLess(float(flux.split()[0]), 0.01)

    def test_second_order_models(self):
        for name in ("uniform", "constant"):
            x, _ = self.invoke(name, 20, 0.025, 2, 20, 30, 1, "quadproject")
            self.assertLess(np.max(abs(x[:, 3] - 1)), 0.05)
            self.assertTrue(np.isfinite(x).all())

    def test_rejected_settings(self):
        for name, args in [
            ("uniform", "20 .05 2 0 5 0"),
            ("patch", "30 .05 1 10 30 0 8"),
            ("patch", "20 .05 1 10 30 0 2"),
            ("patch", "20 .05 1 10 30 0 8 bogus"),
        ]:
            p = subprocess.run([self.bin / name, *args.split()], capture_output=True)
            self.assertEqual(p.returncode, 2)

    def test_cross_language_checkpoint(self):
        path = self.root / "state"
        r, _ = self.invoke("uniform", 20, 0.05, 10.1, 1, 5, 0, 4000, path)
        m = Replay()
        f = torch.from_numpy(np.fromfile(path).reshape(9, -1))
        _, y = forward(m, f, m.q, 40, 1, 5)
        np.testing.assert_allclose(y, r[4000:, 1], rtol=0, atol=1e-9)

    def test_radius(self):
        m = Replay()
        self.assertEqual(int((m.q == 0.5).sum()), 10)
        self.assertEqual(len(m.q), 190)
        h = 1e-6
        torch.testing.assert_close(
            m.dqdr, (m.q_of(10 + h) - m.q_of(10 - h)) / (2 * h), atol=2e-8, rtol=2e-7
        )

    def test_reverse_against_direct_graph(self):
        m = Replay(10)
        rng = torch.Generator().manual_seed(122)
        f0 = m.w * (1 + torch.randn(9, m.n, dtype=torch.float64, generator=rng) * 1e-4)
        g, r, _, _, _, _ = reverse(m, f0, 12, 2, 3, 6, self.root / "blocks")
        x = f0.detach().requires_grad_(True)
        q = m.q.detach().requires_grad_(True)
        f = x
        objective = 0
        for i in range(1, 13):
            f, v = m.step(f, q)
            if i in (8, 10, 12):
                objective = objective + v / 3
        a, b = torch.autograd.grad(objective, (x, q))
        torch.testing.assert_close(g, a, atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(r, b, atol=1e-9, rtol=1e-9)

    def test_blend_gradient(self):
        m = Replay(10)
        gen = torch.Generator().manual_seed(58)
        f = m.w * (1 + torch.randn(9, m.n, dtype=torch.float64, generator=gen) * 1e-4)
        goal, grad = weights(m, f, n=12, block=4, stride=2, tail=6)

        def direct(alpha):
            state = f
            result = 0.0
            for n in range(1, 13):
                state, force = m.step(state, m.q, blend=alpha * torch.ones_like(m.q))
                if n in (8, 10, 12):
                    result += force.item() / 3
            return result

        self.assertAlmostEqual(goal, direct(0), places=11)
        self.assertAlmostEqual(sum(grad), (direct(1e-4) - direct(-1e-4)) / 2e-4, delta=5e-7)

    def test_pulse_and_link_input(self):
        for name in ("pulse", "blend"):
            r = subprocess.run(
                [self.bin / name, "missing", *(["1", "1e-5"] if name == "pulse" else [])],
                capture_output=True,
            )
            self.assertEqual(r.returncode, 2)

    def test_invalid_schedule(self):
        for b in (0, 3):
            with self.assertRaises(ValueError):
                forward(None, None, None, 10, 1, b)
        with self.assertRaises(ValueError):
            marker(np.zeros(22), 20)
        self.assertEqual(marker(np.ones(22), 20, 0.9), 20)
        self.assertEqual(len(set(schedule())), 12)


if __name__ == "__main__":
    unittest.main()
