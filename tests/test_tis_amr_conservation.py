"""Real CPU periodic BGK nested AMR checks; intentionally limited reflux is a negative control."""

import unittest

import torch

from tensorlbm.amr_shell_contract import (
    WITHHELD_SHELL_CONSERVATION_FAILED,
    ShellAMRConservationLedger,
    ShellAMRRunEvidence,
    ShellAMRWithheldError,
    certify_shell_amr,
    emit_shell_amr_metadata,
    passing_conservation_check_count,
)
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.solver3d import collide_bgk3d, stream3d
from tensorlbm.static_block_amr import (
    AMRAdvanceResult,
    BoxRegion,
    NestedStaticBlockAMR3D,
    StaticBlockAMRConfig,
)


def run_case(fraction, tolerance=1e-6):
    torch.set_num_threads(2)
    n = 14
    z, y, x = torch.meshgrid(
        *(torch.arange(n, dtype=torch.float64) for _ in range(3)), indexing="ij"
    )
    rho = 1 + 0.03 * torch.sin(2 * torch.pi * x / n) * torch.cos(2 * torch.pi * y / n)
    ux = 0.03 + 0.015 * torch.sin(2 * torch.pi * y / n)
    uy = 0.01 * torch.cos(2 * torch.pi * z / n)
    f = equilibrium3d(rho, ux, uy, torch.zeros_like(rho))
    configs = []
    tau = 0.7
    for _ in range(3):
        c = StaticBlockAMRConfig(
            BoxRegion(3, 10, 3, 10, 3, 10),
            tau,
            ghost_interpolation="trilinear",
            maximum_reflux_correction_fraction=fraction,
        )
        configs.append(c)
        tau = c.tau_fine
    amr = NestedStaticBlockAMR3D(f, configs)
    ledger = ShellAMRConservationLedger(3, relative_tolerance=tolerance)

    def advance(f, tau, level, substep):
        post = collide_bgk3d(f, tau)
        return AMRAdvanceResult(stream3d(post), post)

    for step in range(1, 4):
        for i, entry in enumerate(amr.step(advance)):
            ledger.record_from_reflux_ledger(i, step, entry)
    return ledger, all(bool(torch.isfinite(t).all()) for t in amr.level_populations)


def bundle(ledger):
    # Metadata and checkpoint flag exercise the conservation gate in isolation.
    # This is NOT a checkpoint or drag certification.
    meta = emit_shell_amr_metadata(
        subcycling="ratio-2",
        ratio=2,
        exchange_scheme="kinetic reflux",
        geometry_remesh_provenance="fixed periodic blocks",
        flux_inventory_ledger="runtime reflux",
        refinement_decision_evidence="three nested interior boxes",
    )
    return ShellAMRRunEvidence(meta, ledger, True)


class TestRealConservation(unittest.TestCase):
    def test_limited_reflux_must_withhold(self):
        ledger, finite = run_case(1e-8)
        self.assertTrue(finite)
        self.assertEqual(ledger.counts(), [3, 3, 3])
        self.assertFalse(ledger.all_passed())
        with self.assertRaises(ShellAMRWithheldError) as exc:
            certify_shell_amr(bundle(ledger))
        self.assertEqual(exc.exception.code, WITHHELD_SHELL_CONSERVATION_FAILED)
        self.assertEqual(
            passing_conservation_check_count(
                ledger.counts(), ledger.all_passed(), ledger.max_relative_error()
            ),
            0,
        )

    def test_normal_reflux_passes(self):
        ledger, finite = run_case(0.2)
        self.assertTrue(finite)
        self.assertTrue(ledger.all_passed())
        self.assertEqual(certify_shell_amr(bundle(ledger)).checks_per_interface, (3, 3, 3))
        self.assertEqual(
            passing_conservation_check_count(
                ledger.counts(), ledger.all_passed(), ledger.max_relative_error()
            ),
            3,
        )

    def test_relaxed_runtime_tolerance_cannot_bypass_gate(self):
        ledger, finite = run_case(1e-8, tolerance=1.0)
        self.assertTrue(finite)
        self.assertTrue(ledger.all_passed())
        with self.assertRaises(ShellAMRWithheldError) as exc:
            certify_shell_amr(bundle(ledger))
        self.assertEqual(exc.exception.code, WITHHELD_SHELL_CONSERVATION_FAILED)

    def test_invalid_summary_rejected(self):
        for value in (float("nan"), float("inf"), -1.0, None, 1.7962844398171736e-6):
            self.assertEqual(
                passing_conservation_check_count(
                    [20, 20, 20],
                    True,
                    {
                        "relative_mass_error": value,
                        "relative_momentum_error": 2.1520968723787142e-7,
                    },
                ),
                0,
            )
        self.assertEqual(passing_conservation_check_count([20, 20, 20], False, {}), 0)
        self.assertEqual(passing_conservation_check_count([], True, {}), 0)


if __name__ == "__main__":
    unittest.main()
