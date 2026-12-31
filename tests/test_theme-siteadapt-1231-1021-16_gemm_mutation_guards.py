"""Guards that close the surviving mutants of the GEMM collision mutation audit.

Task: theme-siteadapt-1231-1021-16 (SITE_ADAPT T10-mutation-audit).

The audit injected semantic source-level mutations into
``tensorlbm.gemm_collision`` and re-ran the existing GEMM consistency test
family against each mutant.  Five semantic mutants survived: the existing
assertions never observed the property the mutation destroyed.  This module
adds the missing assertions; every test names the mutant id it kills.

Two of the surviving mutants are *contract* mutants rather than physics
mutants: routing ``split``/``packed`` to the unfused operator changes which
implementation runs, but the two operators agree to round-off, so no
tolerance-based comparison can see it.  Those are pinned by a dispatch
contract test instead.

The sixth survivor (``mixed_no_promote``) is exactly equivalent: widening a
BF16 GEMM result to FP32 is exact, and the FP32 state promotes the following
subtraction back to FP32.  ``test_mixed_promotion_is_exactly_equivalent``
pins that equivalence with a bitwise comparison.
"""

from __future__ import annotations

import pytest
import torch

import tensorlbm.gemm_collision as gc
from tensorlbm.collision_d3q19_advanced import collide_cumulant_d3q19
from tensorlbm.d2q9 import C as C_D2Q9
from tensorlbm.d3q19 import C as C_D3Q19
from tensorlbm.d3q27 import C as C_D3Q27

LATTICES = [("D2Q9", C_D2Q9), ("D3Q19", C_D3Q19), ("D3Q27", C_D3Q27)]
GEMM_ROUTES = (
    "collide_bgk_gemm",
    "collide_bgk_gemm_fused",
    "collide_bgk_gemm_split",
    "collide_bgk_gemm_mixed",
    "collide_bgk_gemm_mixed_conservative",
)


def _opposite_permutation(C: torch.Tensor) -> torch.Tensor:
    """Opposite-direction permutation derived only from the canonical C table."""
    q = int(C.shape[0])
    perm = []
    for i in range(q):
        matches = [j for j in range(q) if bool((C[j] == -C[i]).all())]
        assert len(matches) == 1, f"direction {i} has {len(matches)} opposite partners"
        perm.append(matches[0])
    return torch.tensor(perm, dtype=torch.long)


# --------------------------------------------------------------------------- #
# trt_opposite_identity
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("lattice,C", LATTICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_opposite_matrix_is_the_direction_permutation(lattice, C, dtype):
    """Kills ``trt_opposite_identity``.

    The existing TRT test derives its reference index with
    ``_opposite_matrix(...).argmax(1)``, i.e. from the very function under
    test, so a wrong opposite matrix is invisible to it.  Here the expected
    permutation is rebuilt from the canonical direction table.
    """
    q = int(C.shape[0])
    perm = _opposite_permutation(C)
    expected = torch.zeros(q, q, dtype=dtype)
    expected[torch.arange(q), perm] = 1.0
    got = gc._opposite_matrix(lattice, "cpu", dtype)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    assert not torch.equal(got, torch.eye(q, dtype=dtype)), "opposite matrix degenerated to identity"


@pytest.mark.parametrize("lattice,C", LATTICES)
def test_trt_matches_independent_opposite_index_reference(lattice, C):
    """Kills ``trt_opposite_identity`` behaviourally, and pins the TRT algebra.

    The reference is written with explicit opposite indices, not with the
    dense matrix of the module under test.
    """
    dtype = torch.float64
    q, d = int(C.shape[0]), int(C.shape[1])
    perm = _opposite_permutation(C)
    torch.manual_seed(11)
    f = torch.rand(q, *([4] * d), dtype=dtype) + 0.1
    feq = torch.rand_like(f)
    tau_plus = 0.8
    lam = 3 / 16
    sp = 1.0 / tau_plus
    sm = 1.0 / (0.5 + lam / (tau_plus - 0.5))
    ref = torch.empty_like(f)
    for i in range(q):
        ref[i] = f[i] - 0.5 * (sp + sm) * (f[i] - feq[i]) - 0.5 * (sp - sm) * (f[perm[i]] - feq[perm[i]])
    got = gc.trt_relax_gemm(f, feq, tau_plus, lam, lattice=lattice)
    torch.testing.assert_close(got, ref, rtol=1e-13, atol=1e-13)
    bgk = f - (f - feq) * sp
    assert (got - bgk).abs().max() > 1e-6, "TRT collapsed to single-rate BGK relaxation"


# --------------------------------------------------------------------------- #
# backend_split_route / backend_packed_route
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "backend,expected",
    [
        ("gemm", "collide_bgk_gemm"),
        ("packed", "collide_bgk_gemm_fused"),
        ("split", "collide_bgk_gemm_split"),
        ("mixed", "collide_bgk_gemm_mixed"),
        ("mixed_conservative", "collide_bgk_gemm_mixed_conservative"),
    ],
)
def test_backend_dispatch_calls_the_named_operator(monkeypatch, backend, expected):
    """Kills ``backend_split_route`` and ``backend_packed_route``.

    The split/packed/unfused BGK operators agree to round-off, so a
    mis-routed dispatch table cannot be seen by any tolerance-based
    comparison.  The contract is that the requested backend is the operator
    that actually runs.
    """
    calls: list[str] = []
    originals = {name: getattr(gc, name) for name in GEMM_ROUTES}

    def make_spy(name):
        def spy(*args, **kwargs):
            calls.append(name)
            return originals[name](*args, **kwargs)

        return spy

    for name in GEMM_ROUTES:
        monkeypatch.setattr(gc, name, make_spy(name))

    dtype = torch.float32 if backend.startswith("mixed") else torch.float64
    f = torch.rand(9, 4, 4, dtype=dtype) + 0.1
    gc.collide_bgk_backend(f, 0.8, lattice="D2Q9", backend=backend)
    assert calls, "no GEMM route was called"
    assert calls[0] == expected, f"backend {backend!r} dispatched to {calls[0]!r}"


def test_direct_backend_uses_no_gemm_route(monkeypatch):
    """The eager ``direct`` backend must not silently enter a GEMM route."""
    calls: list[str] = []
    originals = {name: getattr(gc, name) for name in GEMM_ROUTES}

    def make_spy(name):
        def spy(*args, **kwargs):
            calls.append(name)
            return originals[name](*args, **kwargs)

        return spy

    for name in GEMM_ROUTES:
        monkeypatch.setattr(gc, name, make_spy(name))

    f = torch.rand(9, 4, 4, dtype=torch.float64) + 0.1
    gc.collide_bgk_backend(f, 0.8, lattice="D2Q9", backend="direct")
    assert calls == []


# --------------------------------------------------------------------------- #
# cumulant_one_stress / cumulant_omega_inverted
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("tau", [0.6, 0.8, 1.5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cumulant_gemm_matches_eager_forward(tau, dtype):
    """Kills ``cumulant_one_stress`` and ``cumulant_omega_inverted``.

    The only existing test touching ``collide_cumulant_gemm`` differentiates
    ``f_col.sum()``.  That loss is the total mass, which the stress
    relaxation leaves invariant, so the gradient test cannot observe a wrong
    stress relaxation at all.  This test compares the forward state instead.
    """
    torch.manual_seed(3)
    f = torch.abs(torch.randn(19, 4, 4, 4, dtype=dtype)) + 0.1
    got = gc.collide_cumulant_gemm(f, tau)
    ref = collide_cumulant_d3q19(f, tau)
    tol = 1e-6 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(got, ref, rtol=tol, atol=tol)


def test_cumulant_stress_relaxation_is_mass_conserving_but_tau_dependent():
    """Mass is invariant to ``tau`` while the state itself is not.

    Documents the invariant that made the mass-only gradient test blind, and
    pins both halves of it.
    """
    torch.manual_seed(3)
    f = torch.abs(torch.randn(19, 4, 4, 4, dtype=torch.float64)) + 0.1
    slow = gc.collide_cumulant_gemm(f, 1.5)
    fast = gc.collide_cumulant_gemm(f, 0.6)
    torch.testing.assert_close(slow.sum(), fast.sum(), rtol=1e-12, atol=1e-12)
    assert (slow - fast).abs().max() > 1e-6, "cumulant state does not depend on tau"


# --------------------------------------------------------------------------- #
# mixed_no_promote (exactly equivalent)
# --------------------------------------------------------------------------- #
def test_mixed_promotion_is_exactly_equivalent():
    """Pins the equivalence of the ``mixed_no_promote`` survivor.

    Widening a BF16 GEMM result to FP32 is exact, and the FP32 state promotes
    the following subtraction back to FP32, so removing ``.float()`` cannot
    change a single bit of the result.
    """
    torch.manual_seed(5)
    f = torch.rand(9, 4, 4, dtype=torch.float32) + 0.1
    tau = 0.8
    p, _ = gc._matrices("D2Q9", "cpu", torch.float32)
    _, a = gc._matrices("D2Q9", "cpu", torch.bfloat16)
    q, d = int(p.shape[1]), int(p.shape[0]) - 1
    m = torch.matmul(p, f.reshape(q, -1))
    rho, j = m[0], m[1:]
    u = j / rho.clamp_min(1e-12)
    features = [rho, *j, *[j[i] * u[i] for i in range(d)]]
    features += [j[i] * u[k] for i in range(d) for k in range(i + 1, d)]
    feq_low = torch.matmul(a, torch.stack(features).to(torch.bfloat16)).reshape_as(f)
    promoted = f - (f - feq_low.float()) / tau
    unpromoted = f - (f - feq_low) / tau
    assert torch.equal(promoted, unpromoted)
    got = gc.collide_bgk_gemm_mixed(f, tau, lattice="D2Q9")
    torch.testing.assert_close(got, promoted, rtol=0, atol=0)
