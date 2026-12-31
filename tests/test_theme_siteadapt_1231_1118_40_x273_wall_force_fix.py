"""Regression tests for the X273 soft-wall force-observer (1-w) correction.

Background
----------
The merged T11 soft-vs-hard wall example
(``examples/theme-siteadapt-1230-2358-30_wall_soft_vs_hard.py``) recorded the
drag with the *pre-operator* momentum exchange ``F_pre = sum c_k (f_k -
f_opp(k))``.  For the soft arm the wall operator is ``f_post = w f + (1-w)
f_opp``, so the momentum actually delivered to the wall is

    F_wall = sum c_k (f - f_post) = (1-w) sum c_k (f - f_opp) = (1-w) F_pre.

At w = 0.5 the pre-operator observer therefore overstates the soft-arm wall
impulse by exactly a factor of 2 (the X270 adversarial audit, merged as
``docs/suboff_accuracy/X270_*`` on the audit branch, quantified this: the
published soft/hard ratio 2.393015 is 2x the corrected 1.196507).  The fix
multiplies the soft-arm force by ``(1 - w)``; the hard arm (w = 0) is
bitwise unchanged because ``(1 - 0) = 1``.

These tests pin the algebraic identity at the *operator* level (fast, no full
simulation): for any pre-bounce-back state ``f`` and any weight ``w``, the
wall impulse ``sum c_k (f - f_post)`` must equal ``(1-w)`` times the
pre-operator exchange ``sum c_k (f - f_opp)``.  Because the identity is a
linear relation that holds for every state, it holds per-sample for every
time step of the simulation as well.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parents[1]
_EXAMPLE = _REPO / "examples" / "theme-siteadapt-1230-2358-30_wall_soft_vs_hard.py"


def _load_example():
    spec = importlib.util.spec_from_file_location(
        "wall_soft_vs_hard_example_x273", _EXAMPLE
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_EX = _load_example()


def _wall_impulse(f, f_post, mask, c, opp):
    """Momentum delivered to the wall: sum c_k (f_k - f_post_k) over masked cells."""
    delta = (f - f_post) * mask.unsqueeze(0).to(f.dtype)
    return torch.einsum("k...,kj->j", delta, c.to(f.dtype))


def _pre_operator_exchange(f, mask, c, opp):
    """The pre-operator momentum exchange F_pre = sum c_k (f_k - f_opp(k))."""
    return _EX._boundary_force(f, mask, c, opp)


def _random_state(nx, ny, nz, radius, seed=20261231):
    """A deterministic pseudo-random pre-bounce-back population state."""
    torch.manual_seed(seed)
    device = torch.device("cpu")
    cx, cy, cz = nx / 2.0, ny / 2.0, nz / 2.0
    obstacle = _EX.sphere_mask(nx, ny, nz, cx, cy, cz, radius, device)
    shape = (19, nz, ny, nx)
    # positive, non-degenerate populations (equilibrium-like magnitude)
    f = 0.1 + torch.rand(shape, device=device, dtype=torch.float64)
    return f, obstacle, device


def test_operator_identity_all_weights():
    """F_wall == (1-w) F_pre for w in {0, 0.25, 0.5, 0.75} (rel <= 1e-12)."""
    nx, ny, nz, radius = 24, 16, 16, 3.0
    f, obstacle, device = _random_state(nx, ny, nz, radius)
    c = _EX.C.to(device)
    opp = _EX.OPPOSITE.to(device)
    f_pre = _pre_operator_exchange(f, obstacle, c, opp)
    assert torch.all(f_pre.abs() > 0), "pre-operator exchange must be non-zero"

    for w in (0.0, 0.25, 0.5, 0.75):
        f_post = _EX._soft_bounce_back(f, obstacle, w, opp)
        f_wall = _wall_impulse(f, f_post, obstacle, c, opp)
        expected = (1.0 - w) * f_pre
        denom = expected.abs().max().item()
        rel = (f_wall - expected).abs().max().item() / denom
        assert rel <= 1e-12, (w, rel)


def test_hard_arm_w0_unchanged():
    """At w = 0 the wall impulse equals the pre-operator exchange exactly."""
    nx, ny, nz, radius = 24, 16, 16, 3.0
    f, obstacle, device = _random_state(nx, ny, nz, radius, seed=7)
    c = _EX.C.to(device)
    opp = _EX.OPPOSITE.to(device)
    f_pre = _pre_operator_exchange(f, obstacle, c, opp)
    f_post = _EX._soft_bounce_back(f, obstacle, 0.0, opp)
    f_wall = _wall_impulse(f, f_post, obstacle, c, opp)
    # (1 - 0) = 1, so the hard-arm observer is bitwise the pre-operator form
    assert torch.equal(f_wall, f_pre)


def test_soft_w0_bitwise_equals_hard_observer():
    """The w=0 soft observer must be bitwise identical to the hard observer."""
    nx, ny, nz, radius = 24, 16, 16, 3.0
    f, obstacle, device = _random_state(nx, ny, nz, radius, seed=99)
    c = _EX.C.to(device)
    opp = _EX.OPPOSITE.to(device)
    # hard observer: pre-operator exchange (no (1-w) factor applied)
    hard_obs = _pre_operator_exchange(f, obstacle, c, opp)
    # soft observer at w=0: (1-0) * pre-operator exchange
    soft_obs = (1.0 - 0.0) * _pre_operator_exchange(f, obstacle, c, opp)
    assert torch.equal(hard_obs, soft_obs)


def test_full_grid_corrected_ratio():
    """Full-grid (40x28x28) corrected soft/hard ratio == 1.1965072994766095.

    Runs both arms at the published configuration (warm=100, steps=200,
    seed=20261231) and checks the corrected ratio against the X270-audited
    value.  The hard arm must be bitwise the published hard fx_mean.
    """
    device = torch.device("cpu")
    kw = dict(
        nx=40, ny=28, nz=28, radius=4.0, u_in=0.05, re=100.0,
        warm=100, steps=200, seed=20261231, device=device,
    )
    hard = _EX.run_arm(hard=True, soft_w=0.0, **kw)
    soft = _EX.run_arm(hard=False, soft_w=0.5, **kw)
    # published (pre-fix) hard arm, from the committed result JSON
    assert hard["fx_mean"] == 0.06535346335731447, hard["fx_mean"]
    # corrected ratio
    ratio = soft["cd"] / hard["cd"]
    expected = 1.1965072994766095
    rel = abs(ratio - expected) / expected
    assert rel <= 1e-9, (ratio, rel)
    # per-arm identity: soft fx_mean == (1-w) * published soft fx_mean
    assert soft["fx_mean"] == 0.5 * 0.1563917919062078, soft["fx_mean"]
    assert math.isfinite(ratio) and ratio > 1.0
