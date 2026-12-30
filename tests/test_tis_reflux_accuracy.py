"""Real nested CPU positive/negative controls, plus independent moment arithmetic."""

import unittest

import torch
from test_tis_amr_conservation import run_case

from tensorlbm.d3q19 import C, equilibrium3d
from tensorlbm.kinetic_flux_register import (
    apply_face_local_reflux,
    build_kinetic_interface_links,
    observe_kinetic_interface_transfer,
)
from tensorlbm.reflux_accuracy import (summarize_reflux_accuracy, fp32_storage_quantum, assess_reflux_accuracy)
from tensorlbm.solver3d import collide_bgk3d, stream3d


class TestRefluxAccuracy(unittest.TestCase):
    def test_real_nested_substep_counts_and_limiter(self):
        for fraction, expected in ((0.2, True), (1e-8, False)):
            ledger, finite = run_case(fraction)
            self.assertTrue(finite)
            audit = ledger.accuracy_diagnostic()
            self.assertEqual([a["sample_count"] for a in audit["interfaces"]], [3, 6, 12])
            self.assertEqual(audit["candidate_all_passed"], expected)
            self.assertEqual(ledger.all_passed(), expected)
            self.assertEqual(sum(a["missing_root_steps"] for a in audit["interfaces"]), 0)
            if not expected:
                self.assertGreater(sum(a["limited_sample_count"] for a in audit["interfaces"]), 0)

    def test_direct_moment_from_real_population_changes(self):
        n = 10
        z, y, x = torch.meshgrid(
            *(torch.arange(n, dtype=torch.float64) for _ in range(3)), indexing="ij"
        )
        rho = 1 + 0.01 * torch.sin(x)
        f = equilibrium3d(
            rho, 0.03 + 0.005 * torch.cos(y), torch.zeros_like(z), torch.zeros_like(z)
        )
        inside = torch.zeros((n, n, n), dtype=torch.bool)
        inside[2:-2, 2:-2, 2:-2] = True
        links = build_kinetic_interface_links(inside, q=19)
        post = collide_bgk3d(f, 0.7)
        coarse = stream3d(post)
        later = collide_bgk3d(coarse, 0.7)
        ct = observe_kinetic_interface_transfer(post, links)
        ft = observe_kinetic_interface_transfer(later, links)
        before = coarse.clone()
        after, report = apply_face_local_reflux(coarse, links, ct, ft)
        basis = torch.cat((torch.ones((19, 1), dtype=torch.float64), C.double()), dim=1)
        # Independent physical sums of the actual crossing populations, not the report.
        transfers = [
            (state * mask).sum(dim=(1, 2, 3))
            for state in (post, later)
            for mask in (links.outgoing_origins, links.incoming_origins)
        ]
        gross = sum(t.abs() for t in transfers) @ basis.abs()
        raw = transfers[2] - transfers[3] - transfers[0] + transfers[1]
        applied = (after - before).sum(dim=(1, 2, 3))
        expected = ((raw - applied) @ basis).abs()
        torch.testing.assert_close(
            torch.tensor(report.accuracy.gross_transport, dtype=torch.float64), gross
        )
        torch.testing.assert_close(
            torch.tensor(report.accuracy.absolute_residual, dtype=torch.float64),
            expected,
            rtol=0,
            atol=2e-14,
        )
        self.assertTrue(report.accuracy.candidate_passed)


    def test_fp32_storage_lattice_mismatch(self):
        # Exact dyadic quarter-ULP mismatch with positive real transfer scales.
        f = torch.full((19, 2, 2, 2), 0.125, dtype=torch.float32)
        mask = torch.ones_like(f, dtype=torch.bool)
        quantum = fp32_storage_quantum(f, mask, C, 0.2)
        self.assertTrue(torch.equal(quantum, torch.full((4,), 2.0**-27, dtype=torch.float64)))
        transfers = [torch.full((19,), 0.125, dtype=torch.float64) for _ in range(4)]
        raw = torch.zeros(19, dtype=torch.float64)
        raw[0] = 2.0**-29
        transfers[0][0] += raw[0]
        evidence = assess_reflux_accuracy(transfers, raw, torch.zeros_like(raw),
                                           f.double().flatten(1).sum(1), C, 0, quantum)
        self.assertTrue(evidence.storage_infeasible[0])
        self.assertGreater(evidence.storage_residual_floor[0], 0)
        self.assertFalse(evidence.candidate_passed)
        self.assertIsNone(fp32_storage_quantum(f.double(), mask, C, 0.2))
        self.assertEqual(summarize_reflux_accuracy([evidence])["storage_infeasible_sample_count"], 1)

    def test_empty_and_legacy_are_not_passing(self):
        self.assertFalse(summarize_reflux_accuracy([])["candidate_all_passed"])
        from tensorlbm.amr_shell_contract import ShellAMRConservationLedger

        self.assertFalse(
            ShellAMRConservationLedger(3).accuracy_diagnostic()["candidate_all_passed"]
        )
