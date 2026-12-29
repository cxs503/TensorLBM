"""test_m35961_ma_sweep: Ma 阶梯热力学一致性验证。

验证 Ma=0.025/0.05/0.1 下密度相对波动 ∝ Ma² (R²≥0.95)。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools" / "suboff_accuracy"))


@pytest.fixture(scope="module")
def output_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("x05_ma_sweep")


@pytest.fixture(scope="module")
def results(output_dir):
    """Run the Ma sweep once for all tests."""
    from x05_ma_sweep import run_ma_sweep

    torch.set_num_threads(2)
    return run_ma_sweep(
        nx=20, ny=20, nz=20, steps=200, warmup=50, device="cpu", output_dir=str(output_dir)
    )


def test_r2_above_threshold(results):
    """R² must be ≥ 0.95."""
    assert results["fit"]["r2"] >= 0.95, f"R²={results['fit']['r2']:.4f} < 0.95"


def test_rel_fluct_increases_with_ma(results):
    """Relative fluctuation must increase with Ma."""
    rfs = [p["rel_fluct"] for p in results["points"]]
    assert rfs[0] < rfs[1] < rfs[2], f"rel_fluct not monotonic: {rfs}"


def test_density_conservation(results):
    """Mean density should be close to 1.0."""
    for p in results["points"]:
        assert abs(p["mean_rho_ref"] - 1.0) < 0.01, (
            f"mean_rho_ref={p['mean_rho_ref']:.6f} deviates from 1.0"
        )


def test_output_json_exists(results, output_dir):
    """Verify the output JSON is valid and parseable."""
    json_path = output_dir / "x05_ma_sweep.json"
    assert json_path.exists(), "Output JSON not found"
    data = json.loads(json_path.read_text())
    assert data == results
    assert len(data["points"]) == 3


def test_pass_flag_consistent(results):
    """Pass flag must match R² threshold."""
    assert results["pass"] == (results["fit"]["r2"] >= 0.95)


def test_ma_values_correct(results):
    """Check Ma values are exactly as specified."""
    assert results["ma_values"] == [0.025, 0.05, 0.1]


def test_grid_size(results):
    """Verify grid size in results."""
    assert results["grid"] == "20x20x20"


def test_steps_completed(results):
    """Verify steps completed."""
    assert results["steps"] == 200


def test_samples_per_point(results):
    """Each point should have enough samples."""
    for p in results["points"]:
        assert p["n_samples"] > 100, f"Too few samples: {p['n_samples']}"
