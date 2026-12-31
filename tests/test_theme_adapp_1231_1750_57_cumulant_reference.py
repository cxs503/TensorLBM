"""Independent-reference tests for the D3Q19 second-order Hermite ("cumulant") collision.

Task key: theme-adapp-1231-1750-57 (AD_APP T03 follow-up).

The cumulant arm of the merged GEMM-versus-eager gradient evidence compares two chains that
resolve the same collision-kernel object, so it is an identity for defects of that kernel
(finding F1 of the independent audit in ``docs/evidence/adapp_1231_1521_12/``).  These tests
replace the identity by a second implementation built from the defining equations
(``tools/theme_adapp_1231_1750_57_cumulant_reference.py``), and they pin the two gates that
matter:

* the production kernel ``tensorlbm.cumulant.collide_cumulant_d3q19`` and the differentiable
  GEMM step with ``collision="cumulant"`` reproduce the reference to ``FWD_TOL`` in the
  forward state and to ``GRAD_TOL`` in both ``dL/df0`` and ``dL/dtau``;
* a relative defect injected into the equilibrium helper the production kernel calls is
  invisible to the identity comparison (difference exactly zero) and visible to the
  reference comparison.

Two ``xfail(strict=True)`` tests record that the second pair of operators in the repository
(``gemm_collision.collide_cumulant_gemm`` and its eager twin in
``collision_d3q19_advanced``) is *not* the production cumulant operator and does not satisfy
the second-order stress relaxation it documents.  They are expected to fail today; if the
operators are reconciled, they turn into XPASS and have to be revisited.

All numbers are computed here; nothing is hard-coded except the predeclared tolerances.
"""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = REPO_ROOT / "tools/theme_adapp_1231_1750_57_cumulant_reference.py"

# Predeclared gates (fixed before any result was inspected).
FWD_TOL = 1e-12  # forward relative L2, float64
GRAD_TOL = 1e-6  # VJP relative error (dL/df0 and dL/dtau), float64
PROPERTY_TOL = 1e-9  # deviation from the defining stress relaxation, relative to the increment
DETECT_EPS = 1e-5  # a helper defect of this relative size must turn the reference pair red
TAU = 0.9
STEPS = 20
SEEDS = (11, 23, 37)
SHAPE = (8, 8, 8)
ARMS = {
    "default": {"omega_b": 1.0, "omega_even": 1.0},
    "rates": {"omega_b": 0.8, "omega_even": 0.7},
    "smagorinsky": {"omega_b": 1.0, "omega_even": 1.0, "C_s": 0.1},
}
INJECTION_GRID = (1e-9, 1e-6, 1e-5, 1e-2)
TAU_GRID = (0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 1.2)


def _load_tool():
    spec = importlib.util.spec_from_file_location("theme_adapp_1231_1750_57_reference", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TOOL = _load_tool()


@pytest.fixture(scope="module")
def ref():
    return TOOL.CumulantReference()


@pytest.fixture(scope="module")
def perm_inv():
    return TOOL.package_permutation()


@pytest.fixture(scope="module")
def weight():
    return TOOL.make_objective_weight(SEEDS[0], SHAPE)


# --------------------------------------------------------------------------- #
# The reference itself
# --------------------------------------------------------------------------- #


def test_reference_core_imports_nothing_from_the_package(ref):
    """Independence is a property of the code, not a claim: the core has no package import."""
    for name, member in inspect.getmembers(ref, predicate=inspect.ismethod):
        source = inspect.getsource(member)
        assert "tensorlbm" not in source, f"{name} reaches into the package"
    assert len(TOOL.DIRECTIONS) == 19
    assert len(set(TOOL.DIRECTIONS)) == 19


def test_direction_permutation_is_a_non_trivial_bijection(perm_inv):
    perm, inv = perm_inv
    assert sorted(perm) == list(range(19))
    assert all(inv[perm[k]] == k for k in range(19))
    # A non-identity permutation proves the ordering convention is not shared.
    assert perm != list(range(19))


def test_reference_lattice_identities(ref):
    """Weights, isotropy and the algebraic structure of the two dense matrices."""
    w, c = ref.w, ref.c
    assert float(w.sum()) == pytest.approx(1.0, abs=1e-15)
    eye = torch.eye(3, dtype=ref.dtype)
    assert torch.allclose((w[:, None, None] * c[:, :, None] * c[:, None, :]).sum(0), eye / 3.0)
    # projector and trace-mode structure
    b, t = ref.B, ref.T
    assert torch.allclose(b @ b, b, atol=1e-14)
    assert torch.allclose(b @ t, t, atol=1e-14)
    assert torch.allclose(t @ b, t, atol=1e-14)
    # T is not nilpotent: with sum_k w_k |c_k|^2 (|c_k|^2 - 1) = 2/3, T @ T = 3 T.
    assert torch.allclose(t @ t, 3.0 * t, atol=1e-14)


def test_reference_collision_conserves_mass_and_momentum(ref):
    f = TOOL.make_state(SEEDS[0], SHAPE, ref=ref)
    out = ref.collide(f, TAU, omega_b=0.8, omega_even=0.7)
    assert float((out.sum(0) - f.sum(0)).abs().max()) < 1e-13
    for axis in range(3):
        flux_in = (ref.c[:, axis].view(19, 1, 1, 1) * f).sum(0)
        flux_out = (ref.c[:, axis].view(19, 1, 1, 1) * out).sum(0)
        assert float((flux_out - flux_in).abs().max()) < 1e-13


# --------------------------------------------------------------------------- #
# Production kernel versus the reference
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("arm", sorted(ARMS))
def test_production_kernel_matches_reference_single_step(ref, perm_inv, weight, seed, arm):
    from tensorlbm.cumulant import collide_cumulant_d3q19

    perm, inv = perm_inv
    rates = ARMS[arm]
    f0_pkg = TOOL.make_state(seed, SHAPE, ref=ref)[inv]
    got = TOOL.single_step_vjp(
        lambda f, t, _r=rates: collide_cumulant_d3q19(f, t, **_r),
        f0_pkg,
        TAU,
        weight,
        ref,
        perm,
        inv,
        rates=rates,
    )
    assert got["forward_rel_l2"] <= FWD_TOL, got
    assert got["grad_f0_rel_l2"] <= GRAD_TOL, got
    assert got["grad_tau_rel"] <= GRAD_TOL, got


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("arm", sorted(ARMS))
def test_production_rollout_matches_reference(ref, perm_inv, weight, seed, arm):
    perm, inv = perm_inv
    f0_pkg = TOOL.make_state(seed, SHAPE, ref=ref)[inv]
    got = TOOL.compare_chains(
        TOOL._bind_production_step(),
        TOOL._bind_reference(ref, perm, inv),
        f0_pkg,
        TAU,
        STEPS,
        weight,
        **ARMS[arm],
    )
    assert got["forward_rel_l2_max"] <= FWD_TOL, got
    assert got["grad_f0_rel_l2"] <= GRAD_TOL, got
    assert got["grad_tau_rel"] <= GRAD_TOL, got


def test_production_kernel_satisfies_the_defining_stress_relaxation(ref, perm_inv):
    """Pi_out = Pi_eq + (1 - omega) Pi_neq on a pure second-order non-equilibrium state."""
    from tensorlbm.cumulant import collide_cumulant_d3q19

    perm, inv = perm_inv
    got = TOOL.stress_property_deviation(
        lambda f, t: collide_cumulant_d3q19(f, t),
        TAU,
        SEEDS[0],
        ref,
        perm,
        inv,
        omega_b=1.0,
    )
    assert got["max_rel_deviation"] <= PROPERTY_TOL, got


# --------------------------------------------------------------------------- #
# Detection power
# --------------------------------------------------------------------------- #


def test_helper_defect_is_invisible_to_the_identity_pair_and_visible_to_the_reference(
    ref, perm_inv, weight
):
    perm, inv = perm_inv
    f0_pkg = TOOL.make_state(SEEDS[0], SHAPE, ref=ref)[inv]
    step_chain = TOOL._bind_production_step()
    kernel_chain = TOOL._bind_production_kernel(ref, perm, inv)
    reference_chain = TOOL._bind_reference(ref, perm, inv)
    detected = []
    for eps in INJECTION_GRID:
        with TOOL.injected_equilibrium_defect(eps):
            identity = TOOL.compare_chains(step_chain, kernel_chain, f0_pkg, TAU, STEPS, weight)
            independent = TOOL.compare_chains(
                step_chain, reference_chain, f0_pkg, TAU, STEPS, weight
            )
        # Both chains of the identity pair call the same kernel object, so the defect moves
        # both sides together: the comparison stays exactly zero.
        assert identity["forward_rel_l2_max"] <= FWD_TOL, (eps, identity)
        assert identity["grad_f0_rel_l2"] <= GRAD_TOL, (eps, identity)
        assert identity["grad_tau_rel"] <= GRAD_TOL, (eps, identity)
        # The reference does not call the patched helper.
        if independent["grad_f0_rel_l2"] > GRAD_TOL and independent["grad_tau_rel"] > GRAD_TOL:
            detected.append(eps)
        if eps >= DETECT_EPS:
            assert independent["forward_rel_l2_max"] > FWD_TOL, (eps, independent)
            assert independent["grad_f0_rel_l2"] > GRAD_TOL, (eps, independent)
            assert independent["grad_tau_rel"] > GRAD_TOL, (eps, independent)
    assert detected, "no injected defect was detected by the VJP gates"
    assert min(detected) <= DETECT_EPS, detected


# --------------------------------------------------------------------------- #
# The second pair of operators (expected failures: they are not the same operator)
# --------------------------------------------------------------------------- #


@pytest.mark.xfail(strict=True, reason="known deviation: the GEMM-form cumulant operator is not "
                                       "the production cumulant operator")
def test_gemm_form_cumulant_equals_production_kernel(ref, perm_inv, weight):
    from tensorlbm.cumulant import collide_cumulant_d3q19
    from tensorlbm.gemm_collision import collide_cumulant_gemm

    perm, inv = perm_inv
    f0_pkg = TOOL.make_state(SEEDS[0], SHAPE, ref=ref)[inv]
    with torch.no_grad():
        got = TOOL._rel_l2(collide_cumulant_gemm(f0_pkg, TAU), collide_cumulant_d3q19(f0_pkg, TAU))
    assert got <= FWD_TOL, got


@pytest.mark.xfail(strict=True, reason="known deviation: normal-stress relaxation of the "
                                       "GEMM-form cumulant operator and its eager twin")
def test_gemm_form_cumulant_satisfies_the_defining_stress_relaxation(ref, perm_inv):
    from tensorlbm.gemm_collision import collide_cumulant_gemm

    perm, inv = perm_inv
    got = TOOL.stress_property_deviation(
        lambda f, t: collide_cumulant_gemm(f, t), TAU, SEEDS[0], ref, perm, inv
    )
    assert got["max_rel_deviation"] <= PROPERTY_TOL, got


# --------------------------------------------------------------------------- #
# Physical consequence: mode-wise relaxation and linear stability
# --------------------------------------------------------------------------- #


def test_production_and_reference_relaxation_matrix_is_the_ideal_one(ref, perm_inv):
    """Both the production kernel and the reference relax every stress mode at the rate."""
    from tensorlbm.cumulant import collide_cumulant_d3q19

    perm, inv = perm_inv
    for kernel in (
        lambda f, t: collide_cumulant_d3q19(f, t),
        lambda f, t: ref.collide(f[perm], t)[inv],
    ):
        got = TOOL.relaxation_matrix(kernel, TAU, ref, perm, inv, omega_b=1.0)
        assert got["max_abs_deviation_from_ideal"] <= PROPERTY_TOL, got
        assert got["nu_effective"] == pytest.approx(got["nu_target"], rel=1e-9)
        assert got["zeta_effective"] == pytest.approx(got["zeta_target"], rel=1e-9)


def test_production_kernel_is_linearly_stable(ref, perm_inv):
    from tensorlbm.cumulant import collide_cumulant_d3q19

    perm, inv = perm_inv
    for tau in TAU_GRID:
        got = TOOL.linear_amplification(
            lambda f, t, **r: collide_cumulant_d3q19(f, t, **r), tau, ref, perm, inv
        )
        assert got["max_amplification"] <= 1.0 + 1e-10, (tau, got)


def test_production_kernel_damps_a_random_perturbation(ref, perm_inv):
    from tensorlbm.cumulant import collide_cumulant_d3q19

    perm, inv = perm_inv
    got = TOOL.perturbation_history(
        lambda f, t, **r: collide_cumulant_d3q19(f, t, **r), 0.7, ref, perm, inv, steps=300, every=100
    )
    assert got["finite"], got
    assert got["history"][-1] <= got["history"][0], got


@pytest.mark.xfail(strict=True, reason="known deviation: the GEMM-form cumulant operator amplifies "
                                       "the zone-corner mode for tau below about 0.72")
def test_gemm_form_cumulant_is_linearly_stable(ref, perm_inv):
    from tensorlbm.gemm_collision import collide_cumulant_gemm

    perm, inv = perm_inv
    for tau in TAU_GRID:
        got = TOOL.linear_amplification(
            lambda f, t, **r: collide_cumulant_gemm(f, t), tau, ref, perm, inv
        )
        assert got["max_amplification"] <= 1.0 + 1e-10, (tau, got)


def test_gemm_form_cumulant_and_its_eager_twin_are_the_same_operator(ref, perm_inv):
    """Both twins carry the same deviation, which is why comparing them detects nothing."""
    from tensorlbm.collision_d3q19_advanced import collide_cumulant_d3q19 as advanced
    from tensorlbm.gemm_collision import collide_cumulant_gemm

    perm, inv = perm_inv
    f0_pkg = TOOL.make_state(SEEDS[0], SHAPE, ref=ref)[inv]
    with torch.no_grad():
        assert torch.equal(collide_cumulant_gemm(f0_pkg, TAU), advanced(f0_pkg, TAU))
