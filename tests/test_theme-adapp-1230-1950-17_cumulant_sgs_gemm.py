"""Regression tests for cumulant SGS coefficients in the differentiable GEMM step."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

from tensorlbm.cumulant import collide_cumulant_d3q19
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm, stream_

SHAPE = (3, 3, 4)
TAU = 0.8
CLOSURES = (("C_s", 0.1), ("C_w", 0.5), ("C_v", 0.025))
ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = ROOT / "tools" / "theme-adapp-1230-1950-17_cumulant_sgs_gemm_probe.py"
SPEC = importlib.util.spec_from_file_location("theme_adapp_1230_1950_17_probe", PROBE_PATH)
assert SPEC is not None and SPEC.loader is not None
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def _state(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1950)
    rho = torch.ones(SHAPE, dtype=dtype)
    velocity = 0.01 * torch.randn((3, *SHAPE), generator=generator, dtype=dtype)
    equilibrium = equilibrium3d(rho, velocity[0], velocity[1], velocity[2])
    perturbation = 1.0e-3 * torch.randn(
        (19, *SHAPE), generator=generator, dtype=dtype
    )
    return equilibrium + perturbation


def _reference(f: torch.Tensor, tau: float | torch.Tensor, **coefficients: float):
    return stream_(collide_cumulant_d3q19(f, tau, **coefficients))


def _loss(out: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1951)
    probe = torch.randn(out.shape, generator=generator, dtype=out.dtype)
    return (out * probe).sum()


def _relative_error(actual: float, expected: float) -> float:
    return abs(actual - expected) / max(abs(expected), 1.0e-300)


@pytest.mark.parametrize(("name", "value"), CLOSURES)
@pytest.mark.parametrize("as_tensor", [False, True])
def test_sgs_step_matches_direct_cumulant_reference(name: str, value: float, as_tensor: bool) -> None:
    f = _state()
    coefficient = torch.tensor(value, dtype=f.dtype) if as_tensor else value
    got = differentiable_step_gemm(
        f, TAU, collision="cumulant", **{name: coefficient}
    )
    expected = _reference(f, TAU, **{name: value})
    assert torch.equal(got, expected)
    assert got.dtype == f.dtype


def test_default_zero_coefficients_are_bitwise_unchanged() -> None:
    f = _state()
    baseline = differentiable_step_gemm(f, TAU, collision="cumulant")
    explicit = differentiable_step_gemm(
        f, TAU, collision="cumulant", C_s=0.0, C_w=0.0, C_v=0.0
    )
    tensor_zero = differentiable_step_gemm(
        f,
        TAU,
        collision="cumulant",
        C_s=torch.tensor(0.0, dtype=f.dtype),
        C_w=torch.tensor(0.0, dtype=f.dtype),
        C_v=torch.tensor(0.0, dtype=f.dtype),
    )
    assert torch.equal(baseline, explicit)
    assert torch.equal(baseline, tensor_zero)


@pytest.mark.parametrize("collision", ["bgk", "mrt"])
def test_zero_coefficients_do_not_change_other_collisions(collision: str) -> None:
    f = _state()
    baseline = differentiable_step_gemm(f, TAU, collision=collision)
    explicit = differentiable_step_gemm(
        f,
        TAU,
        collision=collision,
        C_s=0.0,
        C_w=torch.tensor(0.0, dtype=f.dtype),
        C_v=0.0,
    )
    assert torch.equal(baseline, explicit)


@pytest.mark.parametrize(("name", "value"), CLOSURES)
def test_sgs_coefficient_tau_and_population_gradients_match_fd(name: str, value: float) -> None:
    f = _state().requires_grad_()
    tau = torch.tensor(TAU, dtype=f.dtype, requires_grad=True)
    coefficient = torch.tensor(value, dtype=f.dtype, requires_grad=True)
    out = differentiable_step_gemm(
        f, tau, collision="cumulant", **{name: coefficient}
    )
    grad_f, grad_tau, grad_coefficient = torch.autograd.grad(
        _loss(out), (f, tau, coefficient)
    )
    assert bool(torch.isfinite(grad_f).all())
    assert bool(torch.isfinite(grad_tau))
    assert bool(torch.isfinite(grad_coefficient))

    step = 3.0e-5

    def centered_five_point(function) -> float:
        return (
            -function(2.0 * step)
            + 8.0 * function(step)
            - 8.0 * function(-step)
            + function(-2.0 * step)
        ) / (12.0 * step)

    def value_at(
        f_value: torch.Tensor, tau_value: float, coefficient_value: float
    ) -> float:
        with torch.no_grad():
            return float(
                _loss(
                    differentiable_step_gemm(
                        f_value,
                        tau_value,
                        collision="cumulant",
                        **{name: coefficient_value},
                    )
                )
            )

    fd_tau = centered_five_point(
        lambda delta: value_at(f.detach(), TAU + delta, value)
    )
    fd_coefficient = centered_five_point(
        lambda delta: value_at(f.detach(), TAU, value + delta)
    )
    generator = torch.Generator().manual_seed(1952)
    direction = torch.randn(f.shape, generator=generator, dtype=f.dtype)
    directional_ad = float((grad_f * direction).sum())
    directional_fd = centered_five_point(
        lambda delta: value_at(f.detach() + delta * direction, TAU, value)
    )

    assert _relative_error(float(grad_tau), fd_tau) <= 1.0e-6
    assert _relative_error(float(grad_coefficient), fd_coefficient) <= 1.0e-6
    assert _relative_error(directional_ad, directional_fd) <= 1.0e-6


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("C_s", -0.1),
        ("C_w", float("nan")),
        ("C_v", float("inf")),
        ("C_s", True),
        ("C_w", 1.0 + 2.0j),
        ("C_v", [0.1]),
        ("C_s", "0.1"),
        ("C_w", torch.tensor([0.1], dtype=torch.float64)),
        ("C_v", torch.tensor(0.1, dtype=torch.float64).to_sparse()),
        ("C_s", torch.tensor(0.1, dtype=torch.float64, device="meta")),
        ("C_s", torch.tensor(0.0, dtype=torch.float64, requires_grad=True)),
    ],
    ids=[
        "negative",
        "nan",
        "inf",
        "bool",
        "complex",
        "list",
        "string",
        "vector-tensor",
        "sparse-tensor",
        "meta-tensor",
        "learnable-zero",
    ],
)
def test_invalid_cumulant_coefficients_fail_closed(name: str, value: object) -> None:
    with pytest.raises(ValueError, match=name):
        differentiable_step_gemm(
            _state(), TAU, collision="cumulant", **{name: value}
        )


def test_multiple_active_sgs_coefficients_fail_closed() -> None:
    with pytest.raises(ValueError, match="only one cumulant SGS coefficient"):
        differentiable_step_gemm(
            _state(), TAU, collision="cumulant", C_s=0.1, C_w=0.5
        )


@pytest.mark.parametrize(
    ("collision", "name", "value"),
    [
        ("bgk", "C_s", 0.1),
        ("mrt", "C_w", 0.5),
        ("bgk", "C_s", torch.tensor([0.1], dtype=torch.float64)),
        ("mrt", "C_v", float("nan")),
    ],
    ids=["bgk-active", "mrt-active", "bgk-vector", "mrt-nan"],
)
def test_sgs_coefficients_are_rejected_for_other_collisions(
    collision: str, name: str, value: object
) -> None:
    with pytest.raises(ValueError, match=name):
        differentiable_step_gemm(
            _state(), TAU, collision=collision, **{name: value}
        )


@pytest.mark.parametrize(("name", "value"), CLOSURES)
def test_float32_state_preserves_dtype_and_finite_gradient(name: str, value: float) -> None:
    f = _state(torch.float32).requires_grad_()
    coefficient = torch.tensor(value, dtype=torch.float64, requires_grad=True)
    out = differentiable_step_gemm(
        f, TAU, collision="cumulant", **{name: coefficient}
    )
    assert out.dtype == torch.float32
    grad_f, grad_coefficient = torch.autograd.grad(_loss(out), (f, coefficient))
    assert grad_f.dtype == torch.float32
    assert grad_coefficient.dtype == torch.float64
    assert bool(torch.isfinite(grad_f).all())
    assert bool(torch.isfinite(grad_coefficient))


def test_docstring_no_longer_claims_inert_omega_odd_gradient() -> None:
    doc = differentiable_step_gemm.__doc__ or ""
    assert "omega_odd`` option is accepted for API compatibility but is currently inert" in doc
    assert "positive 0-dim tensor coefficient keeps its autograd connection" in doc
    assert math.isfinite(TAU)


@pytest.fixture(scope="module")
def probe_payload() -> dict:
    return probe.run_probe()


def test_probe_summary_and_source_binding(probe_payload: dict) -> None:
    assert probe_payload["schema_version"] == probe.SCHEMA_VERSION
    assert probe_payload["task_key"] == probe.TASK_KEY
    assert probe_payload["summary"]["checks"] == 4
    assert probe_payload["summary"]["passed"] == 4
    assert probe_payload["summary"]["pass"] is True
    assert probe_payload["summary"]["forward_bitwise_equal"] == 3
    assert probe_payload["summary"]["invalid_rejected"] == 16
    assert probe_payload["summary"]["invalid_total"] == 16
    assert probe_payload["summary"]["max_ad_fd_relative_error"] <= probe.AD_FD_RTOL
    for relpath, digest in probe_payload["source_sha256"].items():
        assert digest == probe._sha256(ROOT / relpath)
    json.dumps(probe_payload, allow_nan=False)


def test_probe_cli_writes_machine_readable_evidence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "results.json"
    markdown = tmp_path / "results.md"
    assert probe.main(["--output", str(output), "--markdown", str(markdown)]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["pass"] is True
    archived = json.loads(output.read_text(encoding="utf-8"))
    assert archived["summary"]["max_ad_fd_relative_error"] <= probe.AD_FD_RTOL
    text = markdown.read_text(encoding="utf-8")
    assert "Forward bitwise equivalence: 3/3" in text
    assert "Invalid inputs rejected: 16/16" in text
    assert "Independent engineering review remains pending" in text
