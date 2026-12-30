"""T03: scientific error bound for the BF16 mixed-precision BGK collision.

``tensorlbm.gemm_collision.collide_bgk_gemm_mixed`` runs the equilibrium GEMM
with BF16 operands on an FP32 state.  The pre-existing
``tests/test_common_mixed_gemm.py`` only checks it against an *FP32* reference
with a loose absolute bound of ``0.01`` that is explicitly labelled
"exploratory sanity, not a scientific acceptance threshold".  This module
closes that verification debt:

1. **Single-step accuracy** -- the BF16 mixed collision is compared against an
   *independent FP64* BGK reference (same verified lattice matrices, FP64
   arithmetic).  The maximum relative error is bounded by ``B_REL``.
2. **Long-horizon stability** -- the BF16 trajectory and the FP64 trajectory
   are evolved from the *same* initial state for 200 steps under their own
   collision operators.  The trajectory divergence is bounded by ``B_DRIFT``
   and must **plateau** (not grow) after the initial transient -- the
   signature of a stable, non-blowing-up low-precision path.

The bounds are derived from a container measurement (4 seeds x 3 lattices,
worst single-step relative error 0.04241, worst 200-step divergence 0.0145,
plateau ratio 1.0) with a safety margin, and are hard-coded below.  They are
regression bounds: a real accuracy loss (e.g. a broken quantization or a
regressed GEMM path) must push the measured error above them and fail the
test.  A non-triviality guard asserts the BF16 path is measurably different
from FP64, so the test cannot pass vacuously.

Container-runnable (4^d nodes, CPU, no remote).  Serves the SUBOFF production
fast path: this bound is what decides whether BF16 is an admissible throughput
candidate for the production collision GEMM.
"""

from __future__ import annotations

import pytest
import torch

from tensorlbm.gemm_collision import _matrices, collide_bgk_gemm_mixed

# --- hard-coded scientific bounds (derived, see module docstring) -----------
# BF16 mantissa limit is 2**-8 ~= 0.0039; the single-step error is amplified by
# the equilibrium GEMM accumulation and the j_i*u_k feature products.  Worst
# measured single-step max relative error over 4 seeds x 3 lattices is 0.04241;
# B_REL = 0.06 keeps a ~41% margin while staying ~15x the raw quantization limit.
B_REL = 0.06
# Worst measured 200-step trajectory divergence is 0.0145; B_DRIFT = 0.025
# keeps a ~72% margin.  The plateau assertion below is the real stability gate.
B_DRIFT = 0.025
# The divergence must not grow after the transient: div(200) <= div(50)*1.05.
# Measured plateau ratio is 1.0 across all 12 measured configurations.
PLATEAU_TOL = 1.05
# Non-triviality guard: the BF16 path must be measurably different from FP64.
NONTRIVIAL_FLOOR = 1e-4

N_STEPS = 200
TAU = 0.8
SEEDS = (0, 1, 2, 3)
LATTICES = (("D2Q9", 9, 2), ("D3Q19", 19, 3), ("D3Q27", 27, 3))


def _fp64_bgk_collide(f64: torch.Tensor, tau: float, lattice: str) -> torch.Tensor:
    """Independent FP64 BGK collision reference.

    Recomputes ``f - (f - feq)/tau`` in FP64 from the same verified lattice
    moment/equilibrium matrices (``_matrices``), so the only difference from
    the BF16 mixed path is the arithmetic/quantization precision.
    """
    p64, a64 = _matrices(lattice, "cpu", torch.float64)
    q, d = p64.shape[1], p64.shape[0] - 1
    m = p64 @ f64.reshape(q, -1)
    rho, j = m[0], m[1:]
    u = j / rho.clamp_min(1e-12)
    feats = [rho, *j, *[j[i] * u[i] for i in range(d)]]
    feats += [j[i] * u[k] for i in range(d) for k in range(i + 1, d)]
    feq = (a64 @ torch.stack(feats)).reshape_as(f64)
    return f64 - (f64 - feq) / tau


def _initial_state(q: int, d: int, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    return (1.0 + 0.05 * torch.rand(q, *([4] * d))).float()


@pytest.mark.parametrize("lattice,q,d", LATTICES)
@pytest.mark.parametrize("seed", SEEDS)
def test_single_step_relative_bound(lattice, q, d, seed) -> None:
    """BF16 mixed collision vs independent FP64 reference: bounded relative error."""
    f0 = _initial_state(q, d, seed)
    got = collide_bgk_gemm_mixed(f0, TAU, lattice=lattice)
    ref = _fp64_bgk_collide(f0.double(), TAU, lattice)
    assert got.dtype == torch.float32 and torch.isfinite(got).all()
    rel = (got.double() - ref).abs() / ref.abs().clamp_min(1e-12)
    max_rel = rel.max().item()
    # Non-triviality: the BF16 path must actually differ from FP64.
    assert max_rel > NONTRIVIAL_FLOOR, (
        f"BF16 path indistinguishable from FP64 (max_rel={max_rel:.3e}); "
        "the bound test would be vacuous"
    )
    assert max_rel <= B_REL, (
        f"{lattice} seed={seed}: single-step max relative error {max_rel:.5f} "
        f"exceeds bound B_REL={B_REL}"
    )


@pytest.mark.parametrize("lattice,q,d", LATTICES)
def test_long_horizon_stability(lattice, q, d) -> None:
    """200-step BF16 vs FP64 trajectories: bounded divergence that plateaus."""
    f0 = _initial_state(q, d, seed=0)
    fmix = f0.clone()
    fref = f0.double()
    max_div = 0.0
    div50 = div200 = 0.0
    for t in range(1, N_STEPS + 1):
        fmix = collide_bgk_gemm_mixed(fmix, TAU, lattice=lattice)
        fref = _fp64_bgk_collide(fref, TAU, lattice)
        assert torch.isfinite(fmix).all(), f"{lattice}: non-finite BF16 state at step {t}"
        div = ((fmix.double() - fref).norm() / fref.norm()).item()
        max_div = max(max_div, div)
        if t == 50:
            div50 = div
        if t == N_STEPS:
            div200 = div
    assert max_div <= B_DRIFT, (
        f"{lattice}: max {N_STEPS}-step trajectory divergence {max_div:.5f} "
        f"exceeds bound B_DRIFT={B_DRIFT}"
    )
    # Stability signature: the divergence must plateau, not grow, after the
    # transient.  A blowing-up low-precision path would show div200 >> div50.
    assert div200 <= div50 * PLATEAU_TOL + 1e-9, (
        f"{lattice}: divergence grew after the transient "
        f"(div50={div50:.5f} -> div200={div200:.5f}); unstable"
    )
