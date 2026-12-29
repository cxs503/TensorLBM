"""Actual stored population increments must agree with the reflux ledger."""

import unittest

import torch

from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.kinetic_flux_register import (
    apply_face_local_reflux,
    build_kinetic_interface_links,
    observe_kinetic_interface_transfer,
)
from tensorlbm.solver3d import collide_bgk3d, stream3d


def _check_actual_reflux_inventory(dtype, stencil):
    n = 10
    z, y, x = torch.meshgrid(*(torch.arange(n, dtype=dtype) for _ in range(3)), indexing="ij")
    rho = 1 + 0.01 * torch.sin(2 * torch.pi * x / n)
    ux = 0.025 + 0.005 * torch.cos(2 * torch.pi * y / n)
    f = equilibrium3d(rho, ux, torch.zeros_like(rho), torch.zeros_like(rho))
    inside = torch.zeros((n, n, n), dtype=torch.bool)
    inside[2:-2, 2:-2, 2:-2] = True
    links = build_kinetic_interface_links(inside, q=19)
    post = collide_bgk3d(f, 0.7)
    coarse = stream3d(post)
    later = collide_bgk3d(coarse, 0.7)
    # Two actual pre-stream states give a nonzero transport difference.
    c = observe_kinetic_interface_transfer(post, links)
    fine = observe_kinetic_interface_transfer(later, links)
    before = coarse.clone()
    after, report = apply_face_local_reflux(coarse, links, c, fine, correction_stencil=stencil)
    measured = (after.double() - before.double()).sum(dim=(1, 2, 3))
    assert after.dtype == dtype
    assert torch.equal(after[:, inside], before[:, inside])
    assert float(after.min()) >= 0
    torch.testing.assert_close(
        report.applied_inventory_correction.double(), measured, rtol=0, atol=2e-14
    )
    torch.testing.assert_close(
        report.residual.double(),
        report.requested_inventory_correction.double() - measured,
        rtol=0,
        atol=2e-14,
    )


class TestStoredReflux(unittest.TestCase):
    def test_fp32_exterior(self):
        _check_actual_reflux_inventory(torch.float32, "exterior_cells")

    def test_fp32_crossing(self):
        _check_actual_reflux_inventory(torch.float32, "crossing_links")

    def test_fp64_exterior(self):
        _check_actual_reflux_inventory(torch.float64, "exterior_cells")

    def test_fp64_crossing(self):
        _check_actual_reflux_inventory(torch.float64, "crossing_links")

    def test_fp64_shell_state_and_checkpoint(self):
        import tempfile
        from pathlib import Path

        from tensorlbm.amr_shell_contract import ShellAMRConservationLedger
        from tensorlbm.amr_shell_workload import ShellWorkload, ShellWorkloadParams

        p = ShellWorkloadParams(
            nx=32,
            ny=24,
            nz=24,
            radius=2.0,
            steps=3,
            warmup_steps=1,
            ramp_steps=3,
            shell_margin=4,
            wake_cells=10,
            l2_margin=2,
            wall_margin=1,
            cv_margin=2,
            sponge_width=4,
            population_dtype="float64",
        )
        old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            cpu = torch.device("cpu")
            ref = ShellWorkload(p, cpu)
            ledger = ShellAMRConservationLedger(3)
            ref.run(0, 3, conservation=ledger)
            self.assertEqual(ledger.counts(), [3, 3, 3])
            self.assertTrue(all(t.dtype == torch.float64 for t in ref.amr.level_populations))
            for interface in range(3):
                for check in ledger.checks_for(interface):
                    self.assertLess(check.mass_residual, 1e-11)
                    self.assertLess(max(check.momentum_residual), 1e-11)
            with tempfile.TemporaryDirectory() as directory:
                ckpt = str(Path(directory) / "fp64.ckpt")
                first = ShellWorkload(p, cpu)
                first.run(0, 1, checkpoint_path=ckpt, checkpoint_interval=1)
                resumed = ShellWorkload(p, cpu)
                self.assertEqual(resumed.resume(ckpt), 1)
                resumed.run(1, 3)
                self.assertEqual(resumed.state_hash(), ref.state_hash())
                self.assertEqual(resumed.force_samples, ref.force_samples)
        finally:
            torch.set_num_threads(old_threads)
