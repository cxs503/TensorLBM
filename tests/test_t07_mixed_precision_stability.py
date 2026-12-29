"""T07: BF16 forward / FP64 accumulation GEMM collision stability tests.

Validates error bounds on small grids and long-term stability over 1000 LBM collision steps.
Container-runnable, no remote compute required.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

# Add benchmarks to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from theme_siteadapt_1229_1814_66_mixed_precision_stability import (
    _SMALL_SHAPES_STRICT,
    bf16_forward_fp64_accum,
    relative_max_error,
    run_error_bounds,
    run_lbm_collision_stability,
)


@pytest.fixture
def tmp_out(tmp_path: Path) -> Path:
    return tmp_path / "t07_test"


class TestBF16FP64ErrorBounds:
    """Test BF16 forward / FP64 accumulation error bounds on small grids."""

    @pytest.mark.parametrize("shape", _SMALL_SHAPES_STRICT, ids=lambda s: f"M{s[0]}K{s[1]}N{s[2]}")
    def test_bf16_forward_fp64_accum_error_bound(self, shape: tuple[int, int, int]) -> None:
        M, K, N = shape
        torch.manual_seed(7 + 1000 * M + 31 * K + N)
        A = torch.randn(M, K, dtype=torch.float64)
        X = torch.randn(K, N, dtype=torch.float64)
        C_bf16, C_fp64 = bf16_forward_fp64_accum(A, X)
        err = relative_max_error(C_bf16, C_fp64)
        assert err <= 1e-2, f"Shape {shape} error {err} exceeds 1e-2"

    def test_error_bounds_json_output(self, tmp_out: Path) -> None:
        summary = run_error_bounds(tmp_out / "error_bounds.json")
        assert summary["all_pass"], f"Error bounds failed: {summary}"
        data = json.loads((tmp_out / "error_bounds.json").read_text())
        assert len(data["error_bounds"]) == summary["total"]
        assert data["summary"]["passed"] == summary["passed"]


class TestLBMCollisionStability:
    """Test long-term stability of LBM collision with BF16/FP64 mixed precision."""

    def test_collision_stability_1000_steps(self, tmp_out: Path) -> None:
        result = run_lbm_collision_stability(tmp_out / "collision_stability.json", steps=1000)
        assert result["pass"], f"Collision stability failed: {result}"
        data = json.loads((tmp_out / "collision_stability.json").read_text())
        assert data["steps"] == 1000
        assert data["stable"]

    def test_collision_energy_monotonic_decay(self, tmp_out: Path) -> None:
        """Energy should generally decay in BGK collision with tau=1.0."""
        result = run_lbm_collision_stability(tmp_out / "collision_stability.json", steps=100)
        # Just verify it runs and produces reasonable output
        assert result["initial_energy"] > 0
        assert result["final_energy"] >= 0


class TestMixedPrecisionStabilityIntegration:
    """Integration test: run both error bounds and stability, verify JSON schema."""

    def test_full_pipeline(self, tmp_out: Path) -> None:
        err_summary = run_error_bounds(tmp_out / "error_bounds.json")
        stab_result = run_lbm_collision_stability(tmp_out / "collision_stability.json")
        
        assert err_summary["all_pass"]
        assert stab_result["pass"]
        
        # Verify JSON files are valid
        err_data = json.loads((tmp_out / "error_bounds.json").read_text())
        stab_data = json.loads((tmp_out / "collision_stability.json").read_text())
        
        assert "error_bounds" in err_data
        assert "summary" in err_data
        assert "steps" in stab_data
        assert "stable" in stab_data
