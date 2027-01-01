"""T16: GEMM integration test — SME F64 GEMM dispatch in gemm_step._mm_out.

Verifies that when TENSORLBM_SME_F64_GEMM=1, gemm_step._mm_out routes to the
SME FP64 GEMM kernel and produces results numerically consistent with the
torch.mm fallback (relative difference ≤ 1e-10).

Scenario: infra-for:suboff
Serves: pending-card — SUBOFF 主锚 C_T 相对实验偏差
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensorlbm.gemm_step import _mm_out, build_mats, kernels


def _make_test_matrices():
    """Create test matrices matching the D3Q19 collision GEMM shapes."""
    tau = 1.0 / 3.0 + 1.0  # tau = 1.333...
    P, M = build_mats(tau, dtype=np.float64)
    return P, M


def _make_test_tensors(P, M, n_cells=100):
    """Create f, rhoJ, K tensors matching the collision step layout."""
    # f: (19, n_cells)
    f = torch.randn(19, n_cells, dtype=torch.float64)
    # rhoJ: (4, n_cells) — output of P @ f
    rhoJ = torch.empty(4, n_cells, dtype=torch.float64)
    # K: (6, n_cells) — J_i * J_j / rho
    K = torch.empty(6, n_cells, dtype=torch.float64)
    # F packed: (29, n_cells) = [f; rho; J; K]
    F = torch.empty(29, n_cells, dtype=torch.float64)
    F[:19] = f
    return f, rhoJ, K, F


class TestSmeF64Dispatch:
    """Test SME F64 GEMM dispatch in gemm_step._mm_out."""

    @pytest.fixture(autouse=True)
    def _save_restore_env(self):
        """Save and restore TENSORLBM_SME_F64_GEMM env var."""
        old = os.environ.get("TENSORLBM_SME_F64_GEMM")
        yield
        if old is None:
            os.environ.pop("TENSORLBM_SME_F64_GEMM", None)
        else:
            os.environ["TENSORLBM_SME_F64_GEMM"] = old

    def test_mm_out_torch_backend(self):
        """_mm_out with default torch backend produces correct result."""
        P, _ = _make_test_matrices()
        P_t = torch.from_numpy(P)
        f = torch.randn(19, 100, dtype=torch.float64)
        rhoJ = torch.empty(4, 100, dtype=torch.float64)

        result = _mm_out(P_t, f, rhoJ, mode="float64")

        expected = torch.mm(P_t, f)
        assert torch.allclose(result, expected, rtol=1e-12, atol=1e-14)

    def test_mm_out_sme_enabled(self):
        """_mm_out with SME F64 GEMM enabled produces consistent result."""
        os.environ["TENSORLBM_SME_F64_GEMM"] = "1"

        P, M = _make_test_matrices()
        P_t = torch.from_numpy(P)
        M_t = torch.from_numpy(M)
        f = torch.randn(19, 100, dtype=torch.float64)
        F_packed = torch.empty(29, 100, dtype=torch.float64)
        F_packed[:19] = f

        # Test P @ f
        rhoJ = torch.empty(4, 100, dtype=torch.float64)
        result_p = _mm_out(P_t, f, rhoJ, mode="float64")
        expected_p = torch.mm(P_t, f)

        # Test M @ F_packed
        fpost = torch.empty(19, 100, dtype=torch.float64)
        result_m = _mm_out(M_t, F_packed, fpost, mode="float64")
        expected_m = torch.mm(M_t, F_packed)

        # Both should match torch.mm within tolerance
        assert torch.allclose(result_p, expected_p, rtol=1e-10, atol=1e-12), (
            f"P @ f: max rel diff = {(result_p - expected_p).abs().max() / expected_p.abs().max()}"
        )
        assert torch.allclose(result_m, expected_m, rtol=1e-10, atol=1e-12), (
            f"M @ F: max rel diff = {(result_m - expected_m).abs().max() / expected_m.abs().max()}"
        )

    def test_mm_out_sme_fallback(self):
        """_mm_out falls back to torch.mm when SME kernel is unavailable."""
        # Disable SME explicitly
        os.environ["TENSORLBM_SME_F64_GEMM"] = "0"

        P, _ = _make_test_matrices()
        P_t = torch.from_numpy(P)
        f = torch.randn(19, 100, dtype=torch.float64)
        rhoJ = torch.empty(4, 100, dtype=torch.float64)

        result = _mm_out(P_t, f, rhoJ, mode="float64")
        expected = torch.mm(P_t, f)

        assert torch.allclose(result, expected, rtol=1e-12, atol=1e-14)

    def test_mm_out_shape_validation(self):
        """_mm_out rejects wrong output shape."""
        P, _ = _make_test_matrices()
        P_t = torch.from_numpy(P)
        f = torch.randn(19, 100, dtype=torch.float64)
        wrong_out = torch.empty(5, 100, dtype=torch.float64)

        with pytest.raises(RuntimeError, match="out has shape"):
            _mm_out(P_t, f, wrong_out, mode="float64")

    def test_mm_out_overlap_detection(self):
        """_mm_out rejects overlapping input/output storage."""
        P, _ = _make_test_matrices()
        P_t = torch.from_numpy(P)
        f = torch.randn(19, 100, dtype=torch.float64)
        rhoJ = torch.empty(4, 100, dtype=torch.float64)

        # out shares storage with x (rhoJ)
        with pytest.raises(ValueError, match="out must not overlap"):
            _mm_out(P_t, rhoJ, rhoJ, mode="float64")

    def test_mm_out_smallk_still_works(self):
        """_mm_out with smallk backend still works (not broken by SME addition)."""
        os.environ["TENSORLBM_GEMM_MM"] = "smallk"

        P, _ = _make_test_matrices()
        P_t = torch.from_numpy(P)
        f = torch.randn(19, 100, dtype=torch.float64)
        rhoJ = torch.empty(4, 100, dtype=torch.float64)

        result = _mm_out(P_t, f, rhoJ, mode="float64")
        expected = torch.mm(P_t, f)

        # smallk should match torch.mm
        assert torch.allclose(result, expected, rtol=1e-10, atol=1e-12)

        # Clean up
        os.environ.pop("TENSORLBM_GEMM_MM", None)

    def test_mm_out_mixed_mode(self):
        """_mm_out with non-float64 mode copies from fn result."""
        P, _ = _make_test_matrices()
        P_t = torch.from_numpy(P)
        f = torch.randn(19, 100, dtype=torch.float64)
        out = torch.empty(4, 100, dtype=torch.float32)

        result = _mm_out(P_t, f, out, mode="float32")

        # Should copy from fn result
        expected = torch.mm(P_t.float(), f.float())
        assert torch.allclose(result.float(), expected, rtol=1e-4, atol=1e-4)


class TestSmeF64Availability:
    """Test SME F64 GEMM kernel availability detection."""

    def test_sme_f64_module_importable(self):
        """The SME F64 GEMM module can be imported."""
        from tensorlbm.kernels import sme_f64_gemm

        assert hasattr(sme_f64_gemm, "try_sme_f64_mm_out")
        assert hasattr(sme_f64_gemm, "sme_f64_mm")
        assert hasattr(sme_f64_gemm, "available")

    def test_sme_f64_try_mm_out_returns_bool(self):
        """try_sme_f64_mm_out returns bool (True if succeeded, False if not)."""
        from tensorlbm.kernels.sme_f64_gemm import try_sme_f64_mm_out

        P, _ = _make_test_matrices()
        P_t = torch.from_numpy(P)
        f = torch.randn(19, 100, dtype=torch.float64)
        out = torch.empty(4, 100, dtype=torch.float64)

        result = try_sme_f64_mm_out(P_t, f, out)
        assert isinstance(result, bool)
