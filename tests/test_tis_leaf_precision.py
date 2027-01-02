"""Real BGK, mixed storage, and checkpoint regressions for fixed nested AMR."""

import tempfile
import unittest
from pathlib import Path

import torch

from tensorlbm.amr_checkpoint import resume_amr_checkpoint, save_amr_checkpoint
from tensorlbm.amr_composite_inventory import measure_composite_inventory
from tensorlbm.amr_shell_contract import ShellAMRConservationLedger
from tensorlbm.collision_precision import collide_bgk3d_mixed
from tensorlbm.d3q19 import C, equilibrium3d
from tensorlbm.solver3d import collide_bgk3d, collide_mrt3d, stream3d
from tensorlbm.static_block_amr import (
    AMRAdvanceResult,
    BoxRegion,
    NestedStaticBlockAMR3D,
    StaticBlockAMR3D,
    StaticBlockAMRConfig,
)


def make(depth=2, policy="fp64_parents_fp32_leaf", dtype=torch.float64, interpolation="trilinear"):
    z, y, x = torch.meshgrid(*(torch.arange(10, dtype=dtype) for _ in range(3)), indexing="ij")
    rho = 1 + 0.03 * torch.sin(2 * torch.pi * x / 10) * torch.cos(2 * torch.pi * y / 10)
    f = equilibrium3d(
        rho,
        0.03 + 0.015 * torch.sin(2 * torch.pi * y / 10),
        0.01 * torch.cos(2 * torch.pi * z / 10),
        torch.zeros_like(z),
    )
    configs = []
    tau = 0.7
    for _ in range(depth):
        config = StaticBlockAMRConfig(
            BoxRegion(3, 7, 3, 7, 3, 7), tau, ghost_interpolation=interpolation
        )
        configs.append(config)
        tau = config.tau_fine
    return NestedStaticBlockAMR3D(f, configs, precision_policy=policy), configs


def advance(f, tau, level, substep):
    post = (
        collide_bgk3d_mixed(f, tau, policy="four_moment_consensus_cost")
        if f.dtype == torch.float32
        else collide_bgk3d(f, tau)
    )
    return AMRAdvanceResult(stream3d(post), post)


class LeafPrecisionTests(unittest.TestCase):
    def test_precision_storage_and_real_reflux(self):
        amr, configs = make(4)
        initial = measure_composite_inventory(amr.level_populations, configs)
        self.assertEqual(
            [f.dtype for f in amr.level_populations], [torch.float64] * 4 + [torch.float32]
        )
        ledger = ShellAMRConservationLedger(4)
        for step in range(1, 5):
            for i, l in enumerate(amr.step(advance)):
                self.assertTrue(ledger.record_from_reflux_ledger(i, step, l).passed)
        self.assertTrue(ledger.accuracy_diagnostic()["candidate_all_passed"])
        self.assertEqual(
            [f.dtype for f in amr.level_populations], [torch.float64] * 4 + [torch.float32]
        )
        current = measure_composite_inventory(amr.level_populations, configs)
        self.assertTrue(current.finite)
        self.assertGreaterEqual(current.minimum_population, 0)
        self.assertLessEqual(abs(current.mass - initial.mass) / initial.mass, 1e-10)
        self.assertLessEqual(
            max(abs(a - b) for a, b in zip(current.momentum, initial.momentum)) / initial.mass,
            1e-10,
        )

    def test_restriction_decodes_before_averaging(self):
        amr, _ = make(1)
        amr.step(advance)
        interface = amr.interfaces[0]
        fine = interface.fine_physical.double()
        restricted = interface._restrict_physical()
        self.assertEqual(restricted.dtype, torch.float64)
        # Independent moments from actual stored populations, not reflux report.
        weights = torch.cat((torch.ones((19, 1), dtype=torch.float64), C.double()), dim=1)
        actual = restricted.sum((1, 2, 3)) @ weights
        expected = (fine.sum((1, 2, 3)) @ weights) / 8
        torch.testing.assert_close(actual, expected, rtol=0, atol=5e-13)
        # Demonstrates why a post-mean cast is insufficient.
        old = (
            interface.fine_physical.reshape(19, 4, 2, 4, 2, 4, 2)
            .mean(dim=(2, 4, 6))
            .double()
            .sum((1, 2, 3))
            @ weights
        )
        self.assertGreater(float((old - expected).abs().max()), 1e-10)

    def test_checkpoint_twin_and_dtype_rejection(self):
        amr, _ = make(2, interpolation="injection")
        amr.step(advance)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "state.pt"
            signature = {"precision_policy": "fp64_parents_fp32_leaf", "depth": 2}
            save_amr_checkpoint(amr, step=1, force_samples=[], configuration=signature, path=path)
            restored, _ = make(2, interpolation="injection")
            self.assertEqual(
                resume_amr_checkpoint(restored, configuration=signature, path=path), (1, [])
            )
            amr.step(advance)
            restored.step(advance)
            for a, b in zip(amr.level_populations, restored.level_populations):
                self.assertTrue(torch.equal(a, b))
            uniform, _ = make(2, policy="uniform", interpolation="injection")
            with self.assertRaises(ValueError):
                resume_amr_checkpoint(uniform, configuration=signature, path=path)

    def test_invalid_policy_and_callback_rejected(self):
        with self.assertRaises(ValueError):
            make(dtype=torch.float32)
        with self.assertRaises(ValueError):
            make(policy="not-a-policy")
        amr, _ = make(1)

        def bad(f, tau, level, substep):
            post = collide_bgk3d(f, tau)
            post = post.float() if level == 0 else post.double()
            return AMRAdvanceResult(stream3d(post), post)

        with self.assertRaisesRegex(ValueError, "preserve dtype"):
            amr.step(bad)

    def test_mrt_pulse_mixed_storage_original_residual_budget(self):
        # Same physical pulse and residual bound as the historical FP32
        # static-block regression, now with actual FP64 parent storage.
        shape = (12, 14, 18)
        z, y, x = torch.meshgrid(*(torch.arange(n) for n in shape), indexing="ij")
        rho = 1.0 + 1e-3 * torch.exp(-((x - 5.0) ** 2 + (y - 7.0) ** 2 + (z - 6.0) ** 2) / 8.0)
        ux = torch.full(shape, 0.03)
        zero = torch.zeros(shape)
        coarse = equilibrium3d(rho, ux, zero, zero).double()
        cfg = StaticBlockAMRConfig(BoxRegion(6, 13, 3, 11, 3, 9), tau_coarse=0.56)
        amr = StaticBlockAMR3D(coarse, cfg, fine_dtype=torch.float32)
        initial = measure_composite_inventory((amr.coarse_f, amr.fine_f), (cfg,))

        def mrt(f, tau, level, substep):
            post = collide_mrt3d(f, tau=tau)
            return AMRAdvanceResult(stream3d(post), post)

        maximum = 0.0
        for _ in range(50):
            maximum = max(maximum, abs(amr.step(mrt).mass_residual))
        final = measure_composite_inventory((amr.coarse_f, amr.fine_f), (cfg,))
        self.assertTrue(final.finite)
        self.assertGreater(final.minimum_population, 0)
        self.assertLess(abs(final.mass - initial.mass) / initial.mass, 3e-7)
        self.assertLess(maximum, 2e-10)

    def test_mrt_nested_mixed_storage_original_residual_budget(self):
        torch.manual_seed(23)
        shape = (12, 12, 14)
        rho = torch.full(shape, 1.01, dtype=torch.float64)
        ux = torch.full(shape, 0.025, dtype=torch.float64)
        uy = torch.full(shape, -0.006, dtype=torch.float64)
        uz = torch.full(shape, 0.003, dtype=torch.float64)
        coarse = equilibrium3d(rho, ux, uy, uz).float()
        coarse += 1e-6 * torch.randn_like(coarse)
        outer = StaticBlockAMRConfig(BoxRegion(3, 11, 3, 9, 3, 9), tau_coarse=0.56)
        inner = StaticBlockAMRConfig(BoxRegion(4, 14, 4, 10, 4, 10), tau_coarse=outer.tau_fine)
        configs = (outer, inner)
        amr = NestedStaticBlockAMR3D(
            coarse.double(), configs, precision_policy="fp64_parents_fp32_leaf"
        )
        initial = measure_composite_inventory(amr.level_populations, configs)

        def mrt(f, tau, level, substep):
            post = collide_mrt3d(f, tau=tau)
            return AMRAdvanceResult(stream3d(post), post)

        maximum = 0.0
        for _ in range(50):
            maximum = max(maximum, *(float(l.residual.abs().max()) for l in amr.step(mrt)))
        final = measure_composite_inventory(amr.level_populations, configs)
        self.assertTrue(final.finite)
        self.assertGreater(final.minimum_population, 0)
        self.assertLess(abs(final.mass - initial.mass) / initial.mass, 1e-7)
        self.assertLess(maximum, 2e-11)

    def test_uniform_default_unchanged(self):
        a, configs = make(2, policy="uniform")
        b = NestedStaticBlockAMR3D(a.coarse_f.clone(), configs)
        a.step(advance)
        b.step(advance)
        for x, y in zip(a.level_populations, b.level_populations):
            self.assertTrue(torch.equal(x, y))
            self.assertEqual(x.dtype, torch.float64)


if __name__ == "__main__":
    unittest.main()
