"""Verify no-LAPACK import for tensorlbm.solver3d (D3Q19 MRT 3D solver).

The solver3d module is the 3D MRT collision kernel used in the SUBOFF production
fast path.  It previously used ``np.linalg.matrix_rank`` / ``np.linalg.inv`` at
module level, which would fail on wheels without LAPACK.  The fix replaces them
with ``linalg_safe.rank_f64`` / ``inverse_f64`` which have pure-torch fallbacks.

This test verifies that the no-LAPACK path works for solver3d specifically,
completing the coverage gap left by ``test_no_lapack_import.py`` (which tests
cascaded_collision, von_neumann, von_neumann_full, and d3q27_spherical but not
solver3d).

Run with: pytest tests/test_theme_siteadapt_1231_1430_01_solver3d_no_lapack.py -v
"""

from __future__ import annotations

import importlib
import sys

import numpy as np
import pytest


def _mock_no_lapack():
    """Temporarily remove np.linalg.inv and np.linalg.matrix_rank."""
    orig_inv = np.linalg.inv
    orig_rank = np.linalg.matrix_rank
    np.linalg.inv = None
    np.linalg.matrix_rank = None
    return orig_inv, orig_rank


def _restore_lapack(orig_inv, orig_rank):
    np.linalg.inv = orig_inv
    np.linalg.matrix_rank = orig_rank


def _reload_solver3d():
    """Reload solver3d with LAPACK mocked out.

    Removes solver3d and all tensorlbm submodules (except linalg_safe which
    provides the pure-torch fallback) from sys.modules to force a fresh import.
    """
    orig_inv, orig_rank = _mock_no_lapack()
    try:
        to_remove = set()
        for name in list(sys.modules.keys()):
            if name == "tensorlbm.solver3d" or name.startswith("tensorlbm.solver3d."):
                to_remove.add(name)
            # Remove tensorlbm submodules that might have been imported,
            # but keep linalg_safe (the pure-torch fallback)
            if name.startswith("tensorlbm.") and "linalg_safe" not in name:
                to_remove.add(name)

        for name in to_remove:
            del sys.modules[name]

        mod = importlib.import_module("tensorlbm.solver3d")
        return mod, None
    except Exception as e:
        return None, e
    finally:
        _restore_lapack(orig_inv, orig_rank)


def test_import_without_lapack():
    """solver3d must import successfully when np.linalg is unavailable."""
    mod, err = _reload_solver3d()
    assert err is None, f"tensorlbm.solver3d failed to import without LAPACK: {err}"
    assert mod is not None


def test_m_d3q19_data_finite():
    """M_D3Q19_DATA must be finite (no NaN/Inf from broken LAPACK)."""
    mod, err = _reload_solver3d()
    assert err is None, f"tensorlbm.solver3d failed to import: {err}"
    data = mod._M_D3Q19_DATA
    assert data is not None
    # data is a list of lists; convert to numpy for checking
    arr = np.array(data, dtype=np.float64)
    assert np.all(np.isfinite(arr)), "M_D3Q19_DATA contains non-finite values"


def test_m_d3q19_inv_data_finite():
    """M_D3Q19_INV_DATA must be finite (no NaN/Inf from broken LAPACK)."""
    mod, err = _reload_solver3d()
    assert err is None, f"tensorlbm.solver3d failed to import: {err}"
    data = mod._M_D3Q19_INV_DATA
    assert data is not None
    arr = np.array(data, dtype=np.float64)
    assert np.all(np.isfinite(arr)), "M_D3Q19_INV_DATA contains non-finite values"


def test_inverse_identity_residual():
    """M @ M^-1 should be close to I (residual < 1e-10)."""
    mod, err = _reload_solver3d()
    assert err is None, f"tensorlbm.solver3d failed to import: {err}"
    m = np.array(mod._M_D3Q19_DATA, dtype=np.float64)
    m_inv = np.array(mod._M_D3Q19_INV_DATA, dtype=np.float64)
    residual = np.max(np.abs(m @ m_inv - np.eye(m.shape[0])))
    assert residual < 1e-10, (
        f"M @ M_inv identity residual {residual:.3e} >= 1e-10"
    )


def test_collide_mrt3d_callable():
    """collide_mrt3d must be importable and callable after no-LAPACK import."""
    mod, err = _reload_solver3d()
    assert err is None, f"tensorlbm.solver3d failed to import: {err}"
    assert hasattr(mod, "collide_mrt3d")
    assert callable(mod.collide_mrt3d)
