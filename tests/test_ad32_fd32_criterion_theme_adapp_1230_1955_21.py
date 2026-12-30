"""Fail-closed gate for the AD32 vs FD32 reliability criterion (AD_APP T04 residual).

Predeclared acceptance (see ``examples/theme-adapp-1230-1955-21_ad32_fd32_criterion.py``):

1. Universality invariant: AD32 agrees with the FD64 ground truth for every
   component (f and tau) in every case, relative error <= 1e-3.  This proves the
   production gradient is correct and that any AD32 != FD32 discrepancy is
   sourced in FD32, not AD32.
2. Criterion correctness: for every component the criterion marks "reliable"
   (R >= C = 16), FD32 agrees with FD64 within 1e-3.  A "reliable" component
   that violates this is a criterion false-positive and fails the gate.
3. Fail-closed tamper rejection: a bundle with a corrupted reliability
   classification (an unreliable tau marked reliable) or an inflated FD32 value
   must be rejected by ``validate_bundle``.

Runs on a 3x3x3 D3Q19 box (container-scale); the full 4x4x4 evidence bundle is
``docs/theme-adapp-1230-1955-21/results.json``.
"""

import copy
import importlib.util
from pathlib import Path

import pytest
import torch

_HARNESS = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "theme-adapp-1230-1955-21_ad32_fd32_criterion.py"
)
_spec = importlib.util.spec_from_file_location("ad32_fd32_criterion", _HARNESS)
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

GRID = (3, 3, 3)
RTOL = M.RTOL
C_SAFETY = M.C_SAFETY


@pytest.fixture(scope="module")
def bundle():
    return M.run_all(GRID)


def test_bundle_shape_and_gate(bundle):
    assert bundle["task_key"] == M.TASK_KEY
    assert len(bundle["cases"]) == len(M.PATHS) * len(M.DTYPES)
    assert bundle["all_gated_pass"] is True
    assert bundle["violations"] == []


def test_universality_invariant_ad32_correct(bundle):
    """AD32 must agree with FD64 for every component in every case."""
    for c in bundle["cases"]:
        assert c["grad_f"]["ad32_fd64_max_rel"] <= RTOL, (
            f"{c['path']}/{c['dtype']}: AD32 f rel "
            f"{c['grad_f']['ad32_fd64_max_rel']:.3e} > {RTOL:.1e}"
        )
        assert c["grad_tau"]["ad32_fd64_rel"] <= RTOL, (
            f"{c['path']}/{c['dtype']}: AD32 tau rel "
            f"{c['grad_tau']['ad32_fd64_rel']:.3e} > {RTOL:.1e}"
        )


def test_criterion_reliable_subset_agrees(bundle):
    """Every 'reliable' f component (R >= C) must have FD32 agreeing with FD64."""
    for c in bundle["cases"]:
        if not c["has_fd32"]:
            continue
        gf = c["grad_f"]
        if gf["n_reliable"] > 0:
            assert gf["fd32_fd64_reliable_max_rel"] <= RTOL, (
                f"{c['path']}/{c['dtype']}: FD32 reliable-subset rel "
                f"{gf['fd32_fd64_reliable_max_rel']:.3e} > {RTOL:.1e} "
                f"(criterion false-positive)"
            )
        gt = c["grad_tau"]
        if gt["reliable"]:
            assert gt["fd32_fd64_rel"] <= RTOL, (
                f"{c['path']}/{c['dtype']}: FD32 tau rel "
                f"{gt['fd32_fd64_rel']:.3e} > {RTOL:.1e} (criterion false-positive)"
            )


def test_tau_is_unreliable_at_this_scale(bundle):
    """At 3x3x3 the tau gradient is small (R < C) and must be marked unreliable;
    its FD32 error must exceed the tolerance (the criterion is not a
    false-negative: it correctly flags a bad case)."""
    flagged = 0
    for c in bundle["cases"]:
        if not c["has_fd32"]:
            continue
        gt = c["grad_tau"]
        if gt["R"] < C_SAFETY:
            assert gt["reliable"] is False
            # The FD32 error on an "unreliable" tau must be large enough that
            # trusting it would have been wrong (>= 10x the tolerance).
            assert gt["fd32_fd64_rel"] >= 10.0 * RTOL, (
                f"{c['path']}/{c['dtype']}: tau marked unreliable but FD32 rel "
                f"{gt['fd32_fd64_rel']:.3e} < {10.0 * RTOL:.1e} (criterion "
                f"false-negative)"
            )
            flagged += 1
    # At least one case must be flagged (the tau gradient is small at this scale).
    assert flagged >= 1, "no tau case flagged unreliable (criterion too weak)"


def test_tamper_reliable_misclassification_rejected(bundle):
    """Corrupt a bundle: mark an unreliable tau as 'reliable'.  The gate must
    reject it (the tau FD32 error exceeds the tolerance)."""
    tampered = copy.deepcopy(bundle)
    # Find a float32 case with an unreliable tau.
    target = None
    for c in tampered["cases"]:
        if c["has_fd32"] and not c["grad_tau"]["reliable"]:
            target = c
            break
    assert target is not None, "no unreliable tau case to tamper with"
    target["grad_tau"]["reliable"] = True
    violations = M.validate_bundle(tampered)
    assert any("criterion false-positive" in v for v in violations), (
        f"gate accepted a tampered bundle (unreliable tau marked reliable): "
        f"{violations}"
    )


def test_tamper_inflated_fd32_rejected(bundle):
    """Corrupt a bundle: inflate the FD32 reliable-subset error above the
    tolerance.  The gate must reject it."""
    tampered = copy.deepcopy(bundle)
    target = None
    for c in tampered["cases"]:
        if c["has_fd32"] and c["grad_f"]["n_reliable"] > 0:
            target = c
            break
    assert target is not None, "no reliable f subset to tamper with"
    target["grad_f"]["fd32_fd64_reliable_max_rel"] = 10.0 * RTOL
    violations = M.validate_bundle(tampered)
    assert any("criterion false-positive" in v for v in violations), (
        f"gate accepted a tampered bundle (inflated FD32 error): {violations}"
    )


def test_tamper_ad32_corruption_rejected(bundle):
    """Corrupt a bundle: inflate the AD32 vs FD64 error above the tolerance.
    The gate must reject it (the universality invariant is violated)."""
    tampered = copy.deepcopy(bundle)
    tampered["cases"][0]["grad_f"]["ad32_fd64_max_rel"] = 10.0 * RTOL
    violations = M.validate_bundle(tampered)
    assert any("AD32 not correct" in v for v in violations), (
        f"gate accepted a tampered bundle (corrupted AD32): {violations}"
    )


def test_criterion_constant_is_predeclared():
    """The safety factor C and the tolerance rtol are predeclared constants, not
    fitted to the data."""
    assert C_SAFETY == 16.0
    assert RTOL == 1e-3
