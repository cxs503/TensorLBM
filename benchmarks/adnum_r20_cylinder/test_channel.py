"""Independent solver-local checks. No dependency on external force archives."""

import io
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from observables import window


class Channel(unittest.TestCase):
    def test_period(self):
        t = np.arange(1600) * 0.025
        s = np.stack((t, 3.2 + 0.03 * np.cos(1.2 * np.pi * t), np.sin(0.6 * np.pi * t)), axis=1)
        row = window(s)
        self.assertLess(abs(row["st"] - 0.3), 1.0e-5)
        self.assertLess(abs(row["fft"] - 0.3), 0.001)
        self.assertAlmostEqual(row["cd"], 3.23)
        with self.assertRaises(ValueError):
            window(s * 0)

    def test_reynolds_tangent(self):
        with tempfile.TemporaryDirectory() as d:

            def build(name, flags):
                binfile = Path(d) / name
                subprocess.run(
                    [
                        "g++",
                        "-O3",
                        "-std=c++17",
                        "-march=native",
                        *flags,
                        str(Path(__file__).with_name("channel.cpp")),
                        "-o",
                        str(binfile),
                    ],
                    check=True,
                )
                return str(binfile)

            def force(cmd, re):
                result = subprocess.check_output([cmd, "10", ".05", str(re), "4", "10", "5"])
                return np.loadtxt(io.BytesIO(result), delimiter=",", skiprows=1)

            plain = build("plain", [])
            ad = build("dual", ["-DRE_TANGENT"])
            y = force(ad, 100.0)
            self.assertEqual(y.shape, (80, 6))
            np.testing.assert_allclose(y[:, :4], force(plain, 100.0), atol=2e-10, rtol=1e-9)
            h = 0.01
            diff = (force(plain, 100 + h) - force(plain, 100 - h)) / (2 * h)
            np.testing.assert_allclose(y[:, 4:], diff[:, 1:3], atol=3.0e-8, rtol=1e-4)
            self.assertEqual(subprocess.run([plain, "11", ".05", "100", "5", "10"]).returncode, 2)


if __name__ == "__main__":
    unittest.main()
