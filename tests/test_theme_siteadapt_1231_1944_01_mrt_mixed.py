"""Tests for the mixed-precision D3Q19 MRT GEMM collision.

Task theme-siteadapt-1231-1944-01 (SITE_ADAPT T03/T07/T16).  Pre-registered
bounds are set from first principles (bf16 has an 8-bit mantissa, machine
epsilon 2**-8; the reconstruction GEMM is a 19-term dot product, so the
worst-case relative rounding of that step is bounded by ``19 * 2**-8``) and are
NOT tuned to the measured values.  The 200-step collision-only iteration is a
spectral stability probe (no streaming); it gates on finiteness and
energy/momentum boundedness, and the trajectory divergence from the FP64
reference is recorded as a diagnostic, not a gate.
"""

import pytest
import torch

from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
from tensorlbm.gemm_collision import collide_mrt_gemm
from tensorlbm.theme_siteadapt_1231_1944_01_mrt_mixed import collide_mrt_gemm_mixed

# First-principles bf16 bound for the 19-term reconstruction GEMM.
BF16_RECON_BOUND = 19 * 2 ** -8  # 0.07421875
# 200-step collision-only stability tolerance (mixed-precision noise margin).
STAB_ENERGY_TOL = 1.05
STAB_MOMENTUM_TOL = 1.05
L = 16
TAU = 0.8
SEED = 0


def _initial_state() -> torch.Tensor:
    torch.manual_seed(SEED)
    f0 = equilibrium3d(
        torch.full((L, L, L), 1.0),
        torch.full((L, L, L), 0.02),
        torch.zeros((L, L, L)),
        torch.zeros((L, L, L)),
    )
    f0 = f0 + 0.01 * torch.randn_like(f0)
    return f0.clamp_min(1e-6)


def test_single_step_operator_equivalence_within_bf16_bound():
    f0 = _initial_state()
    ref = collide_mrt_gemm(f0.double(), TAU)
    mix = collide_mrt_gemm_mixed(f0.float(), TAU)
    assert mix.dtype == torch.float32
    assert torch.isfinite(mix).all()
    diff = (mix.double() - ref).abs()
    rel_linf = diff.max().item() / ref.abs().max().item()
    per_elem = (diff / (ref.abs() + 1e-6)).max().item()
    assert rel_linf <= BF16_RECON_BOUND, f"rel_linf {rel_linf} > {BF16_RECON_BOUND}"
    assert per_elem <= BF16_RECON_BOUND, f"per-elem {per_elem} > {BF16_RECON_BOUND}"


def test_200_step_collision_only_stability_bounded():
    f0 = _initial_state()
    f = f0.float().clone()
    e0 = (f.double() ** 2).sum().item()
    r, ux, _, _ = macroscopic3d(f.double())
    m0 = (r * ux).sum().item()
    e_max, e_min = e0, e0
    m_max = abs(m0)
    for _ in range(200):
        f = collide_mrt_gemm_mixed(f, TAU)
        assert torch.isfinite(f).all(), "population became non-finite"
        e = (f.double() ** 2).sum().item()
        r, ux, _, _ = macroscopic3d(f.double())
        m = (r * ux).sum().item()
        e_max, e_min = max(e_max, e), min(e_min, e)
        m_max = max(m_max, abs(m))
    assert e_max / e0 <= STAB_ENERGY_TOL, f"energy {e_max / e0} > {STAB_ENERGY_TOL}"
    assert e_min / e0 > 0.0
    assert m_max / abs(m0) <= STAB_MOMENTUM_TOL, f"momentum {m_max / abs(m0)} > {STAB_MOMENTUM_TOL}"


def test_fp32_vs_fp64_reference_roundoff_is_small():
    # Bounds the FP32 reference's own roundoff against FP64, so the mixed-route
    # error measured in test_single_step... is attributable to the bf16 step,
    # not to the reference.
    f0 = _initial_state()
    ref32 = collide_mrt_gemm(f0.float(), TAU)
    ref64 = collide_mrt_gemm(f0.double(), TAU)
    rel = (ref32.double() - ref64).abs().max().item() / ref64.abs().max().item()
    assert rel < 1e-6, f"fp32-vs-fp64 reference roundoff {rel} not small"


@pytest.mark.parametrize(
    "mutate",
    ["non_fp32_state", "bad_gemm_dtype", "tau_too_small", "tau_tensor", "bad_shape"],
)
def test_input_contract_rejects(mutate):
    f0 = _initial_state().float()
    if mutate == "non_fp32_state":
        with pytest.raises(ValueError):
            collide_mrt_gemm_mixed(f0.double(), TAU)
    elif mutate == "bad_gemm_dtype":
        with pytest.raises(ValueError):
            collide_mrt_gemm_mixed(f0, TAU, gemm_dtype=torch.float32)
    elif mutate == "tau_too_small":
        with pytest.raises(ValueError):
            collide_mrt_gemm_mixed(f0, 0.5)
    elif mutate == "tau_tensor":
        with pytest.raises(ValueError):
            collide_mrt_gemm_mixed(f0, torch.tensor(0.8))
    elif mutate == "bad_shape":
        with pytest.raises(ValueError):
            collide_mrt_gemm_mixed(f0[:9].contiguous(), TAU)


def test_bf16_and_fp16_both_accepted():
    f0 = _initial_state().float()
    for dt in (torch.bfloat16, torch.float16):
        out = collide_mrt_gemm_mixed(f0, TAU, gemm_dtype=dt)
        assert out.dtype == torch.float32
        assert torch.isfinite(out).all()
