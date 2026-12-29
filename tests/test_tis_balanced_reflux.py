"""Opt-in FP32 adjacent-representable correction on actual BGK transfers."""

import unittest

import torch

from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.kinetic_flux_register import (
    apply_face_local_reflux,
    build_kinetic_interface_links,
    observe_kinetic_interface_transfer,
)
from tensorlbm.solver3d import collide_bgk3d, stream3d


class TestBalancedReflux(unittest.TestCase):
    def _case(self, dtype, stencil, cap=0.2):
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
        results = []
        for mode in ("nearest", "balanced"):
            after, report = apply_face_local_reflux(
                before.clone(),
                links,
                c,
                fine,
                correction_stencil=stencil,
                maximum_correction_fraction=cap,
                rounding=mode,
            )
            self.assertEqual(after.dtype, dtype)
            self.assertTrue(torch.equal(after[:, inside], before[:, inside]))
            self.assertGreaterEqual(float(after.min()), 0.0)
            actual = (after.double() - before.double()).sum(dim=(1, 2, 3))
            torch.testing.assert_close(
                report.applied_inventory_correction, actual, rtol=0, atol=2e-14
            )
            results.append((after, report))
        return before, results

    def test_both_stencils_reduce_real_directional_error(self):
        for stencil in ("exterior_cells", "crossing_links"):
            before, ((nearest, a), (balanced, b)) = self._case(torch.float32, stencil)
            self.assertTrue(bool((b.residual.abs() <= a.residual.abs() + 1e-15).all()))
            self.assertLess(float(b.residual.abs().max()), float(a.residual.abs().max()))
            changed = balanced != nearest
            self.assertTrue(bool(changed.any()))
            # No new spatial cells outside the allowed correction stencil.
            direction = torch.where(
                balanced >= nearest,
                torch.full_like(nearest, float("inf")),
                torch.full_like(nearest, -float("inf")),
            )
            self.assertTrue(
                torch.equal(balanced[changed], torch.nextafter(nearest, direction)[changed])
            )
            self.assertTrue(
                bool(
                    (
                        (balanced.double() - before.double()).abs()[changed]
                        <= 0.2 * before.double().abs()[changed]
                    ).all()
                )
            )

    def test_fp64_and_fully_limited_path_unchanged(self):
        _, ((a, ra), (b, rb)) = self._case(torch.float64, "exterior_cells")
        self.assertTrue(torch.equal(a, b))
        _, ((a, ra), (b, rb)) = self._case(torch.float32, "exterior_cells", cap=1e-12)
        self.assertGreater(ra.limited_directions, 0)
        self.assertEqual(ra.limited_directions, rb.limited_directions)
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(rb.accuracy.candidate_passed)

    def test_checkpoint_signature_binds_rounding_mode(self):
        from dataclasses import replace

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
        )
        a = ShellWorkload(p, torch.device("cpu"))
        b = ShellWorkload(replace(p, reflux_rounding="balanced"), torch.device("cpu"))
        self.assertNotEqual(a.checkpoint_signature(), b.checkpoint_signature())

    def test_balanced_checkpoint_twin(self):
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
            reflux_rounding="balanced",
        )
        old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            cpu = torch.device("cpu")
            ref = ShellWorkload(p, cpu)
            ref.run(0, 2)
            with tempfile.TemporaryDirectory() as directory:
                ckpt = str(Path(directory) / "balanced.ckpt")
                first = ShellWorkload(p, cpu)
                first.run(0, 1, checkpoint_path=ckpt, checkpoint_interval=1)
                wrong = ShellWorkload(replace(p, reflux_rounding="nearest"), cpu)
                with self.assertRaises(ValueError):
                    wrong.resume(ckpt)
                resumed = ShellWorkload(p, cpu)
                self.assertEqual(resumed.resume(ckpt), 1)
                resumed.run(1, 2)
                self.assertEqual(resumed.state_hash(), ref.state_hash())
                self.assertEqual(resumed.force_samples, ref.force_samples)
        finally:
            torch.set_num_threads(old_threads)
