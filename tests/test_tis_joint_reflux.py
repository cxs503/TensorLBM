"""Joint four-moment rounding tests on actual BGK transfers."""

import unittest

import torch

from tensorlbm.d3q19 import C, equilibrium3d
from tensorlbm.kinetic_flux_register import (
    apply_face_local_reflux,
    build_kinetic_interface_links,
    observe_kinetic_interface_transfer,
)
from tensorlbm.solver3d import collide_bgk3d, stream3d


def compare(dtype, stencil, cap=0.2):
    n = 10
    z, y, x = torch.meshgrid(*(torch.arange(n, dtype=dtype) for _ in range(3)), indexing="ij")
    rho = 1 + 0.01 * torch.sin(2 * torch.pi * x / n)
    ux = 0.025 + 0.005 * torch.cos(2 * torch.pi * y / n)
    f = equilibrium3d(rho, ux, torch.zeros_like(z), torch.zeros_like(z))
    inside = torch.zeros((n, n, n), dtype=torch.bool)
    inside[2:-2, 2:-2, 2:-2] = True
    links = build_kinetic_interface_links(inside, q=19)
    post = collide_bgk3d(f, 0.7)
    before = stream3d(post)
    later = collide_bgk3d(before, 0.7)
    c = observe_kinetic_interface_transfer(post, links)
    fine = observe_kinetic_interface_transfer(later, links)
    out = {}
    basis = torch.cat((torch.ones((19, 1), dtype=torch.float64), C.double()), dim=1)
    raw = (fine.outgoing - fine.incoming) - (c.outgoing - c.incoming)
    for mode in ("nearest", "balanced", "joint"):
        after, r = apply_face_local_reflux(
            before.clone(),
            links,
            c,
            fine,
            correction_stencil=stencil,
            maximum_correction_fraction=cap,
            rounding=mode,
        )
        applied = (after.double() - before.double()).sum(dim=(1, 2, 3))
        torch.testing.assert_close(r.applied_inventory_correction, applied, rtol=0, atol=2e-14)
        moments = ((raw - applied) @ basis).abs()
        torch.testing.assert_close(
            torch.tensor(r.accuracy.absolute_residual, dtype=torch.float64),
            moments,
            rtol=0,
            atol=2e-14,
        )
        assert after.dtype == dtype and torch.equal(after[:, inside], before[:, inside])
        assert float(after.min()) >= 0
        out[mode] = (after, r, moments)
    return before, out


class TestJointReflux(unittest.TestCase):
    def test_actual_four_moments_nonincrease(self):
        strict = 0
        for stencil in ("exterior_cells", "crossing_links"):
            before, o = compare(torch.float32, stencil)
            nearest, _, _ = o["nearest"]
            balanced, _, a = o["balanced"]
            joint, _, b = o["joint"]
            self.assertTrue(bool((b <= a).all()))
            strict += int(bool((b < a).any()))
            changed = joint != nearest
            direction = torch.where(
                joint >= nearest,
                torch.full_like(nearest, float("inf")),
                torch.full_like(nearest, -float("inf")),
            )
            self.assertTrue(
                torch.equal(joint[changed], torch.nextafter(nearest, direction)[changed])
            )
            self.assertTrue(
                bool(
                    (
                        (joint.double() - before.double()).abs()[changed]
                        <= 0.2 * before.double().abs()[changed]
                    ).all()
                )
            )
        self.assertGreater(strict, 0)

    def test_fp64_and_limited_no_regression(self):
        for dtype, cap in ((torch.float64, 0.2), (torch.float32, 1e-12)):
            _, o = compare(dtype, "exterior_cells", cap)
            self.assertTrue(torch.equal(o["balanced"][0], o["joint"][0]))
            if cap < 0.2:
                self.assertGreater(o["joint"][1].limited_directions, 0)
                self.assertFalse(o["joint"][1].accuracy.candidate_passed)

    def test_joint_checkpoint_twin_and_mode_rejection(self):
        import tempfile
        from dataclasses import replace
        from pathlib import Path

        from tensorlbm.amr_shell_workload import ShellWorkload, ShellWorkloadParams

        p = ShellWorkloadParams(
            nx=32,
            ny=24,
            nz=24,
            radius=2.0,
            steps=2,
            warmup_steps=1,
            ramp_steps=3,
            shell_margin=4,
            wake_cells=10,
            l2_margin=2,
            wall_margin=1,
            cv_margin=2,
            sponge_width=4,
            reflux_rounding="joint",
        )
        old = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            cpu = torch.device("cpu")
            reference = ShellWorkload(p, cpu)
            reference.run(0, 2)
            with tempfile.TemporaryDirectory() as directory:
                path = str(Path(directory) / "joint.ckpt")
                segment = ShellWorkload(p, cpu)
                segment.run(0, 1, checkpoint_path=path, checkpoint_interval=1)
                with self.assertRaises(ValueError):
                    ShellWorkload(replace(p, reflux_rounding="balanced"), cpu).resume(path)
                resumed = ShellWorkload(p, cpu)
                self.assertEqual(resumed.resume(path), 1)
                resumed.run(1, 2)
                self.assertEqual(reference.state_hash(), resumed.state_hash())
                self.assertEqual(reference.force_samples, resumed.force_samples)
        finally:
            torch.set_num_threads(old)
