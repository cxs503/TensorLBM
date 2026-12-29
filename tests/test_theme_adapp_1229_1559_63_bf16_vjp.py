import importlib.util
import json
from pathlib import Path

import pytest
import torch

_TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "theme_adapp_1229_1559_63_bf16_vjp.py"
_SPEC = importlib.util.spec_from_file_location("theme_adapp_1229_1559_63_bf16_vjp", _TOOL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_TOOL = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_TOOL)

BF16_EPS = _TOOL.BF16_EPS
NORMALIZED_BOUND = _TOOL.NORMALIZED_BOUND
SCHEMA = _TOOL.SCHEMA
SPLIT_NORMALIZED_BOUND = _TOOL.SPLIT_NORMALIZED_BOUND
_quantize_bf16 = _TOOL._quantize_bf16
bf16_quantized_mm = _TOOL.bf16_quantized_mm
run_matrix_probe = _TOOL.run_matrix_probe
run_rollout_probe = _TOOL.run_rollout_probe
use_mm_backend = _TOOL.use_mm_backend


@pytest.fixture(scope="module")
def matrix_result():
    return run_matrix_probe()


@pytest.fixture(scope="module")
def rollout_result():
    return run_rollout_probe(shape=(6, 6, 6), steps=40)


@pytest.mark.parametrize("split", [False, True])
def test_quantization_respects_analytic_elementwise_bound(split):
    gen = torch.Generator().manual_seed(81)
    x = torch.randn(4096, generator=gen, dtype=torch.float64)
    q = _quantize_bf16(x, split=split)
    eps = BF16_EPS**2 if split else BF16_EPS
    assert torch.all((q - x).abs() <= eps * x.abs())


def test_split_quantization_reduces_operand_error():
    gen = torch.Generator().manual_seed(82)
    x = torch.randn(4096, generator=gen, dtype=torch.float64)
    single = torch.linalg.vector_norm(_quantize_bf16(x) - x)
    split = torch.linalg.vector_norm(_quantize_bf16(x, split=True) - x)
    assert split < single / 100.0


def test_matrix_probe_has_six_real_collision_shapes(matrix_result):
    assert len(matrix_result["cases"]) == 6
    assert {tuple(case["a_shape"]) for case in matrix_result["cases"]} == {
        (4, 19),
        (19, 29),
        (19, 4),
        (19, 6),
        (29, 19),
    }
    assert all(case["pass"] for case in matrix_result["cases"])


def test_matrix_vjp_bounds_and_accumulation_control(matrix_result):
    for case in matrix_result["cases"]:
        assert case["forward_bitwise_equal"]
        assert case["variants"]["single_bf16_fp64"]["normalized_error"] <= NORMALIZED_BOUND
        assert case["variants"]["split_bf16_fp64"]["normalized_error"] <= SPLIT_NORMALIZED_BOUND
        assert case["single_accumulation_delta_normalized"] <= 1.0e-6
        assert case["split_accumulation_delta_normalized"] <= 1.0e-6
        assert all(item["dtype"] == "torch.float64" for item in case["variants"].values())


def test_forward_is_bitwise_exact_and_gradient_is_fp64():
    gen = torch.Generator().manual_seed(83)
    a = torch.randn((19, 29), generator=gen, dtype=torch.float64)
    x = torch.randn((29, 17), generator=gen, dtype=torch.float64).requires_grad_()
    g = torch.randn((19, 17), generator=gen, dtype=torch.float64)
    ref = torch.mm(a, x)
    got = bf16_quantized_mm(a, x, accumulation="fp64", split=True)
    assert torch.equal(ref, got)
    (grad,) = torch.autograd.grad(got, x, g)
    assert grad.dtype == torch.float64
    assert torch.isfinite(grad).all()


@pytest.mark.parametrize(
    "a_dtype,x_dtype,a_requires_grad,accumulation",
    [
        (torch.float32, torch.float64, False, "fp64"),
        (torch.float64, torch.float32, False, "fp64"),
        (torch.float64, torch.float64, True, "fp64"),
        (torch.float64, torch.float64, False, "fp16"),
    ],
)
def test_invalid_mixed_vjp_contract_is_rejected(a_dtype, x_dtype, a_requires_grad, accumulation):
    a = torch.ones((4, 19), dtype=a_dtype, requires_grad=a_requires_grad)
    x = torch.ones((19, 8), dtype=x_dtype)
    with pytest.raises(ValueError):
        bf16_quantized_mm(a, x, accumulation=accumulation)


def test_backend_context_restores_global_on_exception():
    import tensorlbm.gemm_step as gemm_step

    previous = gemm_step._mm

    def broken_backend(a, x, mode):
        raise RuntimeError("intentional probe failure")

    with pytest.raises(RuntimeError, match="intentional probe failure"):
        with use_mm_backend(broken_backend):
            raise RuntimeError("intentional probe failure")
    assert gemm_step._mm is previous


def test_rollout_acceptance_and_long_gradient_stability(rollout_result):
    assert rollout_result["pass"]
    assert [item["steps"] for item in rollout_result["checkpoints"]] == [1, 5, 10, 20, 40]
    for item in rollout_result["checkpoints"]:
        assert item["loss_bitwise_equal"]
        assert item["split_bf16_fp64_grad_relative_l2"] <= 0.05
        assert item["split_bf16_fp32_grad_relative_l2"] <= 0.05
        assert all(
            diag["grad_finite"] and diag["final_finite"] for diag in item["diagnostics"].values()
        )


def test_single_bf16_fails_preregistered_40_step_limit_but_split_passes(rollout_result):
    final = rollout_result["checkpoints"][-1]
    assert final["single_bf16_fp64_grad_relative_l2"] > 0.05
    assert final["split_bf16_fp64_grad_relative_l2"] <= 0.05
    assert (
        final["split_bf16_fp64_grad_relative_l2"]
        < final["single_bf16_fp64_grad_relative_l2"] / 100.0
    )


def test_rollout_preserves_mass_and_momentum(rollout_result):
    for item in rollout_result["checkpoints"]:
        for diag in item["diagnostics"].values():
            assert diag["mass_abs_drift"] < 1.0e-9
            assert diag["momentum_abs_drift"] < 1.0e-11


def test_probe_json_is_finite_and_schema_bound(matrix_result):
    payload = {"schema": SCHEMA, "matrix": matrix_result}
    text = json.dumps(payload, allow_nan=False)
    assert json.loads(text)["schema"] == SCHEMA
