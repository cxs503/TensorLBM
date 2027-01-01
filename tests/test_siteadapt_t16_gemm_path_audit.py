"""T16 GEMM fast-path path selection contract audit tests.

Verifies that ``tensorlbm.gemm_step`` (``differentiable_step_gemm`` / ``collide_gemm``)
is fail-closed against invalid grid/tau/dtype/form combinations.
"""

import pytest
import torch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tensorlbm.gemm_step import (
    BandPlan,
    collide_gemm,
    differentiable_step_gemm,
    build_mats,
)


def _make_f(shape: tuple[int, ...], dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Create a valid D3Q19 population tensor."""
    return torch.randn(19, *shape, dtype=dtype)


def _base_kwargs() -> dict:
    """Return a dict of base keyword-only kwargs for differentiable_step_gemm."""
    return {
        "collide": None,
        "return_probe": False,
        "inlet": None,
        "outlet": None,
        "walls": None,
        "outlet_prev": None,
        "soft": None,
        "weight": None,
        "band": "auto",
        "mask": None,
        "collision_rates": None,
        "C_s": 0.0,
        "C_w": 0.0,
        "C_v": 0.0,
        "force": None,
    }


# --------------------------------------------------------------------------- #
# Tau validation tests
# --------------------------------------------------------------------------- #
class TestTauValidation:
    @pytest.mark.parametrize("tau", [0.0, -1.0, 0.5, float("inf"), float("nan")])
    def test_tau_scalar_invalid(self, tau):
        f = _make_f((4, 4, 4))
        with pytest.raises(ValueError):
            differentiable_step_gemm(f, tau=tau, **_base_kwargs())

    def test_tau_bool(self):
        f = _make_f((4, 4, 4))
        with pytest.raises(ValueError):
            differentiable_step_gemm(f, tau=True, **_base_kwargs())

    def test_tau_tensor_ndim1(self):
        f = _make_f((4, 4, 4))
        with pytest.raises(ValueError):
            differentiable_step_gemm(f, tau=torch.tensor([1.0]), **_base_kwargs())

    def test_tau_tensor_complex(self):
        f = _make_f((4, 4, 4))
        with pytest.raises(ValueError):
            differentiable_step_gemm(f, tau=torch.tensor(1.0 + 0j), **_base_kwargs())

    def test_tau_tensor_meta(self):
        f = _make_f((4, 4, 4))
        with pytest.raises(ValueError):
            differentiable_step_gemm(f, tau=torch.tensor(1.0, device="meta"), **_base_kwargs())

    def test_tau_valid_scalar(self):
        f = _make_f((4, 4, 4))
        # Should not raise
        differentiable_step_gemm(f, tau=1.0, **_base_kwargs())

    def test_tau_valid_0dim_tensor(self):
        f = _make_f((4, 4, 4))
        tau = torch.tensor(1.0)
        differentiable_step_gemm(f, tau=tau, **_base_kwargs())


# --------------------------------------------------------------------------- #
# Population validation tests
# --------------------------------------------------------------------------- #
class TestPopulationValidation:
    def test_f_wrong_ndim(self):
        f = torch.randn(19, 4, 4)  # missing one dim
        with pytest.raises(ValueError):
            differentiable_step_gemm(f, **_base_kwargs())

    def test_f_wrong_dirs(self):
        f = torch.randn(18, 4, 4, 4)  # wrong direction count
        with pytest.raises(ValueError):
            differentiable_step_gemm(f, **_base_kwargs())

    def test_f_integer(self):
        f = torch.randint(0, 10, (19, 4, 4, 4))  # integer tensor
        with pytest.raises(ValueError):
            differentiable_step_gemm(f, **_base_kwargs())

    def test_f_not_tensor(self):
        with pytest.raises(TypeError):
            differentiable_step_gemm([1, 2, 3], **_base_kwargs())


# --------------------------------------------------------------------------- #
# Form / Collision / BackwardPrecision validation tests
# --------------------------------------------------------------------------- #
class TestFormCollisionValidation:
    def test_form_invalid(self):
        f = _make_f((4, 4, 4))
        with pytest.raises(ValueError):
            differentiable_step_gemm(f, form="invalid", **_base_kwargs())

    def test_collision_invalid(self):
        f = _make_f((4, 4, 4))
        with pytest.raises(ValueError):
            differentiable_step_gemm(f, collision="invalid", **_base_kwargs())

    def test_backward_precision_invalid(self):
        f = _make_f((4, 4, 4))
        with pytest.raises(ValueError):
            differentiable_step_gemm(f, backward_precision="invalid", **_base_kwargs())

    def test_packed_with_mrt(self):
        f = _make_f((4, 4, 4))
        with pytest.raises(ValueError):
            differentiable_step_gemm(f, form="packed", collision="mrt", **_base_kwargs())

    def test_packed_with_cumulant(self):
        f = _make_f((4, 4, 4))
        with pytest.raises(ValueError):
            differentiable_step_gemm(f, form="packed", collision="cumulant", **_base_kwargs())

    def test_mixed_bp_with_float32_f(self):
        f = _make_f((4, 4, 4), dtype=torch.float32)
        with pytest.raises(ValueError):
            differentiable_step_gemm(f, backward_precision="float32", **_base_kwargs())

    def test_mixed_bp_with_float64_f(self):
        f = _make_f((4, 4, 4), dtype=torch.float64)
        # Should not raise for float32 backward with float64 f
        differentiable_step_gemm(f, backward_precision="float32", **_base_kwargs())


# --------------------------------------------------------------------------- #
# collide_gemm direct tests
# --------------------------------------------------------------------------- #
class TestCollideGemmDirect:
    def _get_mats(self):
        """Get P, M as torch tensors (collide_gemm expects tensors, not numpy)."""
        P_np, M_np = build_mats(1.0, dtype=float)
        return torch.from_numpy(P_np), torch.from_numpy(M_np)

    def test_collide_gemm_split(self):
        f = _make_f((4, 4, 4))
        P, M = self._get_mats()
        out = collide_gemm(f, P, M, split=True)
        assert out.shape == f.shape

    def test_collide_gemm_packed(self):
        f = _make_f((4, 4, 4))
        P, M = self._get_mats()
        out = collide_gemm(f, P, M, split=False)
        assert out.shape == f.shape

    def test_collide_gemm_split_packed_equivalence(self):
        f = _make_f((4, 4, 4))
        P, M = self._get_mats()
        out_split = collide_gemm(f, P, M, split=True)
        out_packed = collide_gemm(f, P, M, split=False)
        # FP64 should be bit-identical or very close
        assert torch.allclose(out_split, out_packed, atol=1e-12)


# --------------------------------------------------------------------------- #
# CLI / JSON output test
# --------------------------------------------------------------------------- #
class TestCLI:
    def test_cli_json_output(self, tmp_path):
        import subprocess

        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent.parent / "tools" / "siteadapt_t16_gemm_path_audit.py"),
                "--json",
            ],
            capture_output=True,
            text=True,
            cwd=str(Path(__file__).parent.parent),
        )
        assert result.returncode == 0, f"CLI failed: {result.stderr}"
        data = __import__("json").loads(result.stdout)
        assert data["total"] == 15
        assert data["passed"] == 15
        assert data["failed"] == 0
        assert data["crashed"] == 0
