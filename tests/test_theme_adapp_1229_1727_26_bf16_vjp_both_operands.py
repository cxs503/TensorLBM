"""Both-operand BF16-quantized VJP: analytic bounds, rollout attribution, retained negative result.

The preregistered rollout criterion (split-BF16 state *and* parameter gradient relative error
<= 1e-3) is **not** met: the parameter gradient is the fragile direction.  The tests below
pin the measured behaviour, including that negative result, so a later change cannot silently
turn it into a pass or a regression.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_TOOL_PATH = (
    Path(__file__).resolve().parents[1]
    / "tools"
    / "theme_adapp_1229_1727_26_bf16_vjp_both_operands.py"
)
_SPEC = importlib.util.spec_from_file_location("theme_adapp_1229_1727_26_bf16_vjp", _TOOL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_TOOL = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_TOOL)

BF16_EPS = _TOOL.BF16_EPS
FD_LIMIT = _TOOL.FD_LIMIT
ROLLOUT_GRADIENT_LIMIT = _TOOL.ROLLOUT_GRADIENT_LIMIT
ACCUMULATION_DELTA_LIMIT = _TOOL.ACCUMULATION_DELTA_LIMIT
PUBLISHED_REPRODUCTION_TOLERANCE = _TOOL.PUBLISHED_REPRODUCTION_TOLERANCE
bf16_quantized_mm_both = _TOOL.bf16_quantized_mm_both
normalized_bound = _TOOL.normalized_bound
run_probe = _TOOL.run_probe


@pytest.fixture(scope="module")
def probe_result():
    return run_probe(shape=(6, 6, 6), steps=40)


@pytest.mark.parametrize("terms", [1, 2, 3])
def test_quantizer_respects_analytic_elementwise_bound(terms):
    gen = torch.Generator().manual_seed(81)
    x = torch.randn(4096, generator=gen, dtype=torch.float64)
    q = _TOOL._quantize_bf16(x, terms=terms)
    assert torch.isfinite(q).all()
    ratio = ((q - x).abs() / x.abs()).max()
    assert float(ratio) <= BF16_EPS**terms


def test_matrix_vjp_bounds_hold_for_both_operands(probe_result):
    matrix = probe_result["matrix"]
    assert matrix["pass"]
    assert len(matrix["cases"]) == 6
    for case in matrix["cases"]:
        assert case["forward_bitwise_equal"]
        assert case["left_requires_grad"]
        for key, metrics in {**case["left_grad"], **case["state_grad"]}.items():
            assert metrics["finite"], key
            assert metrics["within_bound"], (case["name"], key)
            assert metrics["normalized_error"] <= metrics["normalized_bound"]


def test_matrix_vjp_bound_is_tight_in_order_of_magnitude(probe_result):
    """The measured normalized errors must actually approach the bound (not be vacuous)."""
    for case in probe_result["matrix"]["cases"]:
        for family, terms in (
            ("single_bf16_fp64", 1),
            ("split_bf16_fp64", 2),
            ("triple_bf16_fp64", 3),
        ):
            bound = normalized_bound(terms)
            for metrics in (case["left_grad"][family], case["state_grad"][family]):
                assert metrics["normalized_error"] > 1.0e-3 * bound, (case["name"], family)


def test_matrix_accumulation_delta_within_limit(probe_result):
    for case in probe_result["matrix"]["cases"]:
        for family in case["accumulation_delta_normalized"].values():
            for value in family.values():
                assert value <= ACCUMULATION_DELTA_LIMIT


def test_exact_vjp_matches_richardson_central_difference(probe_result):
    fd = probe_result["tau_finite_difference"]
    assert fd["pass"]
    assert fd["relative_error"] <= FD_LIMIT
    assert fd["exact_vjp_tau_grad"] != 0.0


def test_left_constant_rollout_reproduces_published_numbers(probe_result):
    crosscheck = probe_result["left_constant_crosscheck"]
    assert crosscheck["pass"]
    assert crosscheck["loss_bitwise_equal"]
    for delta in crosscheck["relative_delta_to_published"].values():
        assert delta <= PUBLISHED_REPRODUCTION_TOLERANCE


def test_production_vjp_rejects_differentiable_left_matrix(probe_result):
    limitation = probe_result["production_limitation"]
    assert limitation["pass"]
    for key in ("production_mixed_mm_direct", "production_step_with_tensor_tau"):
        assert limitation[key]["raised"]
        assert limitation[key]["type"] == "ValueError"
    assert limitation["reference_backend_parameter_gradient_available"]


def test_state_gradient_meets_preregistered_limit(probe_result):
    for checkpoint in probe_result["parameter_rollout"]["checkpoints"]:
        for key in ("split_bf16_fp64", "split_bf16_fp32"):
            variant = checkpoint["variants"][key]
            assert variant["state_grad_relative_l2"] <= ROLLOUT_GRADIENT_LIMIT
            assert variant["state_grad_finite"]


def test_parameter_gradient_violates_preregistered_limit(probe_result):
    """Retained negative result: split BF16 is not enough for the tau gradient."""
    rollout = probe_result["parameter_rollout"]
    assert not rollout["predeclared_pass"]
    for checkpoint in rollout["checkpoints"]:
        for key in ("split_bf16_fp64", "split_bf16_fp32"):
            variant = checkpoint["variants"][key]
            assert variant["tau_grad_relative_error"] > ROLLOUT_GRADIENT_LIMIT
            assert variant["tau_grad_finite"]
        assert not checkpoint["predeclared_pass"]


def test_parameter_error_is_attributed_to_the_left_operand_vjp(probe_result):
    for checkpoint in probe_result["parameter_rollout"]["checkpoints"]:
        variants = checkpoint["variants"]
        both = variants["split_bf16_fp64"]["tau_grad_relative_error"]
        state_only = variants["split_bf16_fp64_state_only"]["tau_grad_relative_error"]
        left_only = variants["split_bf16_fp64_left_only"]["tau_grad_relative_error"]
        assert state_only <= 0.05 * both
        assert left_only >= 0.5 * both
        # the state gradient is untouched when only the left-matrix VJP is quantized
        assert variants["split_bf16_fp64_left_only"]["state_grad_relative_l2"] == 0.0


def test_triple_split_recovers_the_parameter_gradient(probe_result):
    """Post-hoc extension: a third BF16 term brings the parameter gradient back under the limit."""
    for checkpoint in probe_result["parameter_rollout"]["checkpoints"]:
        variant = checkpoint["variants"]["triple_bf16_fp64"]
        assert variant["tau_grad_relative_error"] <= ROLLOUT_GRADIENT_LIMIT
        assert variant["state_grad_relative_l2"] <= ROLLOUT_GRADIENT_LIMIT


def test_losses_are_bitwise_equal_and_gradients_finite(probe_result):
    for checkpoint in probe_result["parameter_rollout"]["checkpoints"]:
        assert checkpoint["loss_bitwise_equal"]
        for variant in checkpoint["variants"].values():
            assert variant["state_grad_finite"]
            assert variant["tau_grad_finite"]
        for diagnostics in checkpoint["diagnostics"].values():
            assert diagnostics["final_finite"]


def test_cancellation_probe_reports_amplification(probe_result):
    cancellation = probe_result["cancellation_probe"]
    assert 0.0 < cancellation["non_equilibrium_ratio"] < 1.0e-2
    assert cancellation["left_grad_relative_error"] > 0.0
    assert cancellation["measured_amplification_over_left_grad_error"] > 1.0e2


def test_quantized_product_delivers_both_operand_gradients():
    gen = torch.Generator().manual_seed(17)
    a0 = torch.randn((19, 29), generator=gen, dtype=torch.float64)
    x0 = torch.randn((29, 12), generator=gen, dtype=torch.float64)
    g = torch.randn((19, 12), generator=gen, dtype=torch.float64)

    a = a0.clone().requires_grad_()
    x = x0.clone().requires_grad_()
    y = bf16_quantized_mm_both(a, x, terms=1)
    da, dx = torch.autograd.grad(y, [a, x], g)

    a_ref = a0.clone().requires_grad_()
    x_ref = x0.clone().requires_grad_()
    y_ref = torch.mm(a_ref, x_ref)
    da_ref, dx_ref = torch.autograd.grad(y_ref, [a_ref, x_ref], g)

    assert torch.equal(y.detach(), y_ref.detach())
    scale_left = float(torch.linalg.vector_norm(g) * torch.linalg.vector_norm(x0))
    scale_state = float(torch.linalg.vector_norm(a0) * torch.linalg.vector_norm(g))
    assert float(torch.linalg.vector_norm(da - da_ref)) / scale_left <= normalized_bound(1)
    assert float(torch.linalg.vector_norm(dx - dx_ref)) / scale_state <= normalized_bound(1)


def test_quantized_product_rejects_invalid_operands():
    gen = torch.Generator().manual_seed(3)
    a = torch.randn((4, 19), generator=gen, dtype=torch.float64)
    x = torch.randn((19, 8), generator=gen, dtype=torch.float64)
    with pytest.raises(ValueError):
        bf16_quantized_mm_both(a.float(), x.float())
    with pytest.raises(ValueError):
        bf16_quantized_mm_both(a, torch.randn((18, 8), dtype=torch.float64))
    with pytest.raises(ValueError):
        bf16_quantized_mm_both(a, x, accumulation="fp16")
    with pytest.raises(ValueError):
        bf16_quantized_mm_both(a, x, terms=0)


def test_double_backward_through_the_quantized_vjp_raises():
    gen = torch.Generator().manual_seed(9)
    a = torch.randn((4, 19), generator=gen, dtype=torch.float64).requires_grad_()
    x = torch.randn((19, 8), generator=gen, dtype=torch.float64).requires_grad_()
    y = bf16_quantized_mm_both(a, x, terms=2)
    g = torch.randn_like(y)
    da, dx = torch.autograd.grad(y, [a, x], g, create_graph=True)
    with pytest.raises(RuntimeError):
        torch.autograd.grad(da.sum() + dx.sum(), [a, x])
