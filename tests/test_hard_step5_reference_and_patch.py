"""Tests for the isolated Hard-H9-Step5 reference audit and opt-in patch."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
HERE = REPO / "benchmarks" / "LBM-MCMP-POISEUILLE-M5" / "hard_step5"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


ref = _load("hard_step5_reference_test", "reference.py")
patch = _load("hard_step5_patch_test", "co_moving_patch.py")


def test_registered_design_reference_is_reproduced_but_wrong_for_runner():
    refs = ref.reference_candidates(33, 5e-5, 1.0, 3.0)
    design = refs["design_cellcentre_component"]
    assert design.H == 32.0
    assert design.h == 16.0
    assert design.Q_total == pytest.approx(0.32768, rel=0.0, abs=1e-15)
    assert design.u_interface == pytest.approx(0.0128, rel=0.0, abs=1e-15)


def test_r3_flow_rate_is_correct_and_interface_value_was_sampled_wrong():
    refs = ref.reference_candidates(33, 5e-5, 1.0, 3.0)
    r3 = refs["r3_halfway_mixture"]
    assert r3.H == 31.0
    assert r3.h == 15.5
    assert r3.nu_lower == pytest.approx(11.0 / 30.0)
    assert r3.nu_upper == pytest.approx(19.0 / 30.0)
    assert r3.Q_total == pytest.approx(0.25300968899521525, rel=1e-13)
    assert r3.u_interface == pytest.approx(0.0120125, rel=1e-13)
    # Existing analytic.py returns profile[floor(h)] with y=j, i.e. y=15.
    sampled = ref.closed_form("sampled", r3.H, r3.h, r3.G, r3.nu_lower, r3.nu_upper).profile(15.0)
    assert sampled == pytest.approx(0.012136363636363633, rel=1e-13)
    assert ref.relative_error(sampled, r3.u_interface) == pytest.approx(0.010311228833601438)


@pytest.mark.parametrize("ny", [17, 33])
def test_independent_finite_volume_bvp_matches_closed_form(ny):
    for candidate in ref.reference_candidates(ny, 5e-5, 1.0, 3.0).values():
        bvp = ref.bvp_crosscheck(candidate, intervals=12000)
        assert abs(ref.relative_error(bvp.Q_total, candidate.Q_total)) < 2e-7
        assert abs(ref.relative_error(bvp.u_interface, candidate.u_interface)) < 2e-7


def test_effective_coordinate_mapping_for_bounce_back_walls():
    refs = ref.reference_candidates(33, 5e-5, 1.0, 3.0)
    assert refs["r3_halfway_mixture"].H == 33 - 2
    assert refs["r3_halfway_mixture"].h == 16 - 0.5


def _synthetic_record(q: float, u_if: float, spurious_ratio: float) -> dict:
    u_max = 0.01
    return {
        "finite": True,
        "steady": True,
        "stratified": True,
        "phi_contrast": 1.0,
        "interface_crossing": 15.5,
        "u_profile_mix": [0.0] * 15 + [u_if, u_if] + [0.0] * 16,
        "got": {
            "Q_total": q,
            "u_max_mix": u_max,
            "spurious_mix": spurious_ratio * u_max,
        },
    }


def test_predeclared_gate_pass_and_fail():
    r3 = ref.reference_candidates(33, 5e-5, 1.0, 3.0)["r3_halfway_mixture"]
    good = ref.evaluate_record(
        _synthetic_record(r3.Q_total, r3.u_interface, 0.001), r3
    )
    assert ref.overall_pass(good)
    bad_q = ref.evaluate_record(
        _synthetic_record(r3.Q_total * 1.06, r3.u_interface, 0.001), r3
    )
    assert not bad_q["gate"]["Q"]
    bad_s = ref.evaluate_record(
        _synthetic_record(r3.Q_total, r3.u_interface, 0.006), r3
    )
    assert not bad_s["gate"]["spurious"]


def test_comoving_x_patch_preserves_density_and_total_x_momentum():
    torch.manual_seed(7)
    shape = (9, 5, 3)
    f1 = torch.rand(shape) + 0.2
    f2 = torch.rand(shape) + 0.2
    wall = torch.zeros((5, 3), dtype=torch.bool)
    wall[0] = True
    wall[-1] = True
    r1, ux1, uy1 = patch.macroscopic(f1)
    r2, ux2, uy2 = patch.macroscopic(f2)
    p1, p2 = patch.project_comoving_x(f1, f2, wall)
    r1p, ux1p, uy1p = patch.macroscopic(p1)
    r2p, ux2p, uy2p = patch.macroscopic(p2)
    fluid = ~wall
    assert torch.allclose(r1p[fluid], r1[fluid], atol=2e-6)
    assert torch.allclose(r2p[fluid], r2[fluid], atol=2e-6)
    assert torch.allclose(ux1p[fluid], ux2p[fluid], atol=2e-6)
    before = r1 * ux1 + r2 * ux2
    after = r1p * ux1p + r2p * ux2p
    assert torch.allclose(after[fluid], before[fluid], atol=2e-6)
    # Solid cells are untouched.
    assert torch.equal(p1[:, wall], f1[:, wall])
    assert torch.equal(p2[:, wall], f2[:, wall])


def test_patch_is_opt_in_and_idempotent():
    import benchmarks.verified.mcmp_stratified_poiseuille.run_sweep as runner

    original = runner.collide_sc_two_component
    patch.install_patch()
    first = runner.collide_sc_two_component
    assert first is not original
    assert getattr(first, "_hard_step5_comoving_patch", False)
    patch.install_patch()
    assert runner.collide_sc_two_component is first
    # Restore for test isolation.
    runner.collide_sc_two_component = original
