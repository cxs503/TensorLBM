"""Local independent checks for the surface driver, without torch or TensorCAD."""

import io
import itertools
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POINTS = np.array([[1.5, 0.5, 1.22], [1.31, 1.39, 0.29], [-1.01, 0.81, 0.57]])
RATE = np.array([[0.3, 0.2, 0.4], [-0.1, 0.11, 0.3], [0.7, -0.2, 0.1]])
EPS = 1e-5


def marker(dr=0.0):
    xyz = POINTS + dr * RATE
    v = np.stack((xyz, RATE), axis=2).reshape(-1, 6)
    return f"IBM1 {len(xyz)} {EPS}\n" + "".join(" ".join(map(str, p)) + "\n" for p in v)


def full_box_history(steps):
    # Independent full domain. All four reflected copies spread to an ordinary lattice.
    coords = np.vstack([POINTS * [1, y, z] for y, z in itertools.product((-1, 1), repeat=2)])
    size = 16
    sites = np.indices((size,) * 3).reshape(3, -1).T - 0.5 * (size - 1)
    x = abs(coords[:, None] - sites)
    interp = np.where(
        x <= 1, 1 - 2.5 * x**2 + 1.5 * x**3, np.where(x < 2, 2 - 4 * x + 2.5 * x**2 - 0.5 * x**3, 0)
    ).prod(2)
    gram = interp @ interp.T + EPS * np.eye(len(coords))
    lattice = np.array(
        [v for v in itertools.product((-1, 0, 1), repeat=3) if sum(i * i for i in v) <= 2]
    )
    w = np.array([1 / 3, 1 / 18, 1 / 36])[(lattice**2).sum(1)]

    def equilibrium(rho, u):
        e = lattice @ u
        return w[:, None] * (rho + 3 * e + 4.5 * e**2 - 1.5 * (u**2).sum(0))

    pop = equilibrium(0.0, np.broadcast_to([[0.08], [0.0], [0.0]], (3, len(sites))))
    history = []
    # No signal has time to reach a boundary and return to the marker support.
    for _ in range(steps):
        streamed = np.stack(
            [
                np.roll(f.reshape((size,) * 3), c, (0, 1, 2)).ravel()
                for f, c in zip(pop, lattice, strict=True)
            ]
        )
        velocity = lattice.T @ streamed
        eq = equilibrium(streamed.sum(0), velocity)
        even = streamed - eq
        lam = np.linalg.solve(gram, interp @ velocity.T)
        pop = (
            eq
            + 0.5 * (1 - 1 / (0.5 + 3 * 0.009)) * (even + even[::-1])
            - 3 * w[:, None] * (lattice @ lam.T @ interp)
        )
        history.append(lam[:, 0].sum())
    return np.array(history)


def single():
    # One solid per quadrant. List oriented links without extending into another solid.
    q = np.array(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 0],
            [1, -1, 0],
            [1, 0, 1],
            [1, 0, -1],
            [0, 1, 1],
            [0, 1, -1],
        ]
    )
    lines = []
    for i, v in enumerate(np.stack([q, -q], axis=1).reshape(-1, 3), 1):
        a, b, c = -v + [0, 2, 2]
        lines.append(f"{a} {b} {c} {i} 1 0")
    return "CUT1 1 0\n0 2 2\n18\n" + "\n".join(lines) + "\n"


class SurfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.base = Path(cls.temp.name)
        cls.exe = cls.base / "surface"
        subprocess.run(
            [
                "g++",
                "-O2",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fopenmp-simd",
                str(HERE / "surface.cpp"),
                "-o",
                str(cls.exe),
            ],
            check=True,
        )

    def run_case(self, txt, dr=0.0, mode="off", nu=0.009, invalid=False):
        path = self.base / "packet"
        path.write_text(txt)
        proc = subprocess.run(
            [str(self.exe), "6", str(3 + dr), str(nu), "24", "1", mode, str(path)],
            capture_output=True,
            text=True,
        )
        if invalid:
            self.assertEqual(proc.returncode, 2, proc.stderr)
            return
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return np.loadtxt(io.StringIO(proc.stdout), delimiter=",", skiprows=1)

    def test_full_box_projection(self):
        a = self.run_case(marker())
        np.testing.assert_allclose(a[:8, 3], full_box_history(8), rtol=1e-11, atol=1e-12)
        self.assertLess(a[:, 10].max(), 1e-12)
        self.assertLess(a[:, 9].max(), 1e-4)

    def test_grid_plane_tangent(self):
        # First point sits on two exact kernel knots. Change support on both sides.
        a = self.run_case(marker(), mode="r")
        h = 1e-6
        b = self.run_case(marker(h), h)
        c = self.run_case(marker(-h), -h)
        np.testing.assert_allclose(
            a[:, [2, 4]], (b[:, [1, 3]] - c[:, [1, 3]]) / (2 * h), rtol=2e-5, atol=1e-7
        )
        np.testing.assert_allclose(
            a[:, [1, 3]], self.run_case(marker())[:, [1, 3]], rtol=1e-12, atol=1e-13
        )
        self.assertLess(a[:, 10].max(), 1e-12)

    def test_shape_only(self):
        # Move the surface without seeding either the reference area or viscosity.
        a = self.run_case(marker(), mode="shape")
        h = 1e-6
        b = self.run_case(marker(h))
        c = self.run_case(marker(-h))
        np.testing.assert_allclose(
            a[:, [2, 4]], (b[:, [1, 3]] - c[:, [1, 3]]) / (2 * h), rtol=2e-5, atol=1e-7
        )
        radius = self.run_case(marker(), mode="r")
        np.testing.assert_allclose(a[:, 2] - radius[:, 2], 2 * a[:, 1] / 3, atol=1e-12)
        np.testing.assert_allclose(a[:, 4], radius[:, 4], atol=1e-12)

    def test_fixed_surface_has_zero_shape_seed(self):
        frozen = "IBM1 3 1e-5\n" + "".join(f"{x} 0 {y} 0 {z} 0\n" for x, y, z in POINTS)
        for packet in (frozen, single()):
            with self.subTest(packet=packet[:4]):
                z = self.run_case(packet, mode="shape")
                self.assertTrue((z[:, [2, 4]] == 0).all())
        self.run_case(frozen, mode="unsupported", invalid=True)

    def test_joint_tangent(self):
        a = self.run_case(marker(), mode="joint")
        h = 1e-6
        b = self.run_case(marker(h), h, nu=0.009 * (1 + h / 3))
        c = self.run_case(marker(-h), -h, nu=0.009 * (1 - h / 3))
        np.testing.assert_allclose(
            a[:, [2, 4]], (b[:, [1, 3]] - c[:, [1, 3]]) / (2 * h), rtol=3e-5, atol=1e-7
        )

    def test_inactive_cut(self):
        a = self.run_case(single())
        self.assertTrue((a[:, [5, 6]] == [1, 18]).all())
        self.assertTrue((a[:, [2, 4, 8]] == 0).all())

    def test_viscosity(self):
        frozen = "IBM1 3 1e-5\n" + "".join(f"{x} 0 {y} 0 {z} 0\n" for x, y, z in POINTS)
        a = self.run_case(frozen, mode="nu")
        h = 1e-6
        b = self.run_case(frozen, nu=0.009 + h)
        c = self.run_case(frozen, nu=0.009 - h)
        np.testing.assert_allclose(
            a[:, [2, 4]], (b[:, [1, 3]] - c[:, [1, 3]]) / (2 * h), rtol=2e-6, atol=1e-7
        )

    def test_bad_records(self):
        for txt in [
            "",
            "IBM1 0 0.0",
            "IBM1 513 1e-4",
            "IBM1 1 1e-4 0 0 0 0 -1 0",
            marker() + "extra",
            marker().replace("1.5", "nan", 1),
            single().replace("\n18\n", "\n17\n").rsplit("\n", 2)[0],
            single().replace("CUT1", "BAD"),
            single().replace("-1 2 2 1 1 0", "-1 2 2 1 3 0"),
        ]:
            with self.subTest(txt=txt[:28]):
                self.run_case(txt, invalid=True)


if __name__ == "__main__":
    unittest.main()
