"""Four-factor scan test for Körner free-surface LBM dam-break.

Tests the modified fslbm_driver with new parameters:
- cell_conversion_threshold (interface thickness)
- reconstruction scheme (single vs multi)

This is a minimal smoke test that verifies the new parameters are accepted
and the driver runs without error.
"""

import sys
import os
import json
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from dam_break.fslbm_driver import FSConfig, run as run_fs


def test_fs_config_accepts_new_params():
    """Test that FSConfig accepts the new parameters."""
    config = FSConfig(
        h0=16,
        tau=0.52,
        span_cells=4,
        span_free_slip=True,
        domain_x=4.0,
        domain_y=2.0,
        reynolds_target=None,
        cell_conversion_threshold=0.05,
        reconstruction="multi",
    )
    
    assert config.cell_conversion_threshold == 0.05
    assert config.reconstruction == "multi"
    assert config.h0 == 16
    assert config.tau == 0.52


def test_fs_config_defaults():
    """Test that FSConfig has sensible defaults."""
    config = FSConfig(h0=16)
    
    assert config.cell_conversion_threshold == 1e-2
    assert config.reconstruction == "single"
    assert config.span_free_slip is True


def test_run_single_reconstruction():
    """Test running with single reconstruction (default)."""
    config = FSConfig(
        h0=8,
        tau=0.52,
        span_cells=4,
        span_free_slip=True,
        domain_x=4.0,
        domain_y=2.0,
        reynolds_target=None,
        cell_conversion_threshold=0.01,
        reconstruction="single",
    )
    
    result = run_fs(config, checkpoints=(0.4,))
    
    assert "grid" in result
    assert "h0" in result
    assert "mass_drift_max_abs" in result
    assert "profiles" in result
    assert "cell_conversion_threshold" in result
    assert "reconstruction" in result
    assert result["reconstruction"] == "single"
    assert result["cell_conversion_threshold"] == 0.01
    assert result["h0"] == 8


def test_run_multi_reconstruction():
    """Test running with multi reconstruction."""
    config = FSConfig(
        h0=8,
        tau=0.52,
        span_cells=4,
        span_free_slip=True,
        domain_x=4.0,
        domain_y=2.0,
        reynolds_target=None,
        cell_conversion_threshold=0.05,
        reconstruction="multi",
    )
    
    result = run_fs(config, checkpoints=(0.4,))
    
    assert result["reconstruction"] == "multi"
    assert result["cell_conversion_threshold"] == 0.05
    assert "profiles" in result


def test_mass_conservation_coarse():
    """Test that mass drift is within acceptable bounds for coarse grid.
    
    Note: Körner model has known mass drift issues at low resolution.
    The drift is expected to be < 10% for h0=16, which is acceptable for
    qualitative studies.
    """
    config = FSConfig(
        h0=16,
        tau=0.52,
        span_cells=4,
        span_free_slip=True,
        domain_x=4.0,
        domain_y=2.0,
        reynolds_target=None,
        cell_conversion_threshold=0.01,
        reconstruction="single",
    )
    
    result = run_fs(config, checkpoints=(0.4,))
    
    # Mass drift should be < 10% for this grid (Körner model limitation)
    assert result["mass_drift_max_abs"] < 0.10, f"Mass drift too large: {result['mass_drift_max_abs']}"


def test_interface_cells_count():
    """Test that interface cells are created correctly."""
    config = FSConfig(
        h0=16,
        tau=0.52,
        span_cells=4,
        span_free_slip=True,
        domain_x=4.0,
        domain_y=2.0,
        reynolds_target=None,
        cell_conversion_threshold=0.01,
        reconstruction="single",
    )
    
    result = run_fs(config, checkpoints=(0.4,))
    
    # Should have some interface cells
    assert result["interface_cells"] > 0


def test_multi_reconstruction_different_interface():
    """Test that multi reconstruction creates different interface than single."""
    config_single = FSConfig(
        h0=16,
        tau=0.52,
        span_cells=4,
        span_free_slip=True,
        domain_x=4.0,
        domain_y=2.0,
        reynolds_target=None,
        cell_conversion_threshold=0.01,
        reconstruction="single",
    )
    
    config_multi = FSConfig(
        h0=16,
        tau=0.52,
        span_cells=4,
        span_free_slip=True,
        domain_x=4.0,
        domain_y=2.0,
        reynolds_target=None,
        cell_conversion_threshold=0.05,
        reconstruction="multi",
    )
    
    result_single = run_fs(config_single, checkpoints=(0.4,))
    result_multi = run_fs(config_multi, checkpoints=(0.4,))
    
    # Multi reconstruction should have different interface cell count
    # (the exact relationship depends on the implementation)
    assert result_multi["interface_cells"] != result_single["interface_cells"]


def test_reynolds_target_mode():
    """Test that reynolds_target mode works correctly."""
    config = FSConfig(
        h0=16,
        reynolds_target=150.0,
        span_cells=4,
        span_free_slip=True,
        domain_x=4.0,
        domain_y=2.0,
        cell_conversion_threshold=0.01,
        reconstruction="single",
    )
    
    result = run_fs(config, checkpoints=(0.4,))
    
    # Should have computed tau from reynolds_target
    assert result["reynolds"] == config.reynolds
    assert result["tau"] == config.tau_effective


if __name__ == "__main__":
    test_fs_config_accepts_new_params()
    print("✓ test_fs_config_accepts_new_params passed")
    
    test_fs_config_defaults()
    print("✓ test_fs_config_defaults passed")
    
    test_run_single_reconstruction()
    print("✓ test_run_single_reconstruction passed")
    
    test_run_multi_reconstruction()
    print("✓ test_run_multi_reconstruction passed")
    
    test_mass_conservation_coarse()
    print("✓ test_mass_conservation_coarse passed")
    
    test_interface_cells_count()
    print("✓ test_interface_cells_count passed")
    
    test_multi_reconstruction_different_interface()
    print("✓ test_multi_reconstruction_different_interface passed")
    
    test_reynolds_target_mode()
    print("✓ test_reynolds_target_mode passed")
    
    print("\nAll tests passed!")
