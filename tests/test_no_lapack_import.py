"""Verify no-LAPACK import for cascaded, von_neumann, von_neumann_full, d3q27_spherical.

These modules previously used np.linalg.matrix_rank/inv at module level,
which would fail on wheels without LAPACK.  The fix replaces them with
linalg_safe.rank_f64 / inverse_f64 which have pure-torch fallbacks.

Run with: pytest tests/test_no_lapack_import.py -v
"""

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


def _reload_module(module_name):
    """Reload a module with LAPACK mocked out.
    
    This removes the module and all its dependencies from sys.modules
    to force a fresh import with LAPACK unavailable.
    """
    orig_inv, orig_rank = _mock_no_lapack()
    try:
        # Collect all modules that will be imported
        to_remove = set()
        for name in list(sys.modules.keys()):
            if name == module_name or name.startswith(module_name + "."):
                to_remove.add(name)
            # Also remove submodules of tensorlbm that might have been imported
            if name.startswith("tensorlbm.") and "linalg_safe" not in name:
                to_remove.add(name)
        
        for name in to_remove:
            del sys.modules[name]
        
        import importlib
        mod = importlib.import_module(module_name)
        return mod, None
    except Exception as e:
        return None, e
    finally:
        _restore_lapack(orig_inv, orig_rank)


@pytest.mark.parametrize(
    "module_name",
    [
        "tensorlbm.cascaded_collision",
        "tensorlbm.stability.von_neumann",
        "tensorlbm.stability.von_neumann_full",
        "tensorlbm.verification.d3q27_spherical.collision.d3q27",
    ],
)
def test_import_without_lapack(module_name: str) -> None:
    """Each module must import successfully when np.linalg is unavailable."""
    mod, err = _reload_module(module_name)
    assert err is None, f"{module_name} failed to import without LAPACK: {err}"
    assert mod is not None


@pytest.mark.parametrize(
    "module_name,attr",
    [
        ("tensorlbm.cascaded_collision", "_M19_DATA"),
        ("tensorlbm.cascaded_collision", "_M19_INV_DATA"),
        ("tensorlbm.cascaded_collision", "_M27_DATA"),
        ("tensorlbm.cascaded_collision", "_M27_INV_DATA"),
        ("tensorlbm.stability.von_neumann", "M_D2Q9"),
        ("tensorlbm.stability.von_neumann", "M_INV_D2Q9"),
        ("tensorlbm.stability.von_neumann_full", "M_D2Q9"),
        ("tensorlbm.stability.von_neumann_full", "M_INV_D2Q9"),
        ("tensorlbm.stability.von_neumann_full", "M_D3Q19"),
        ("tensorlbm.stability.von_neumann_full", "M_INV_D3Q19"),
        ("tensorlbm.verification.d3q27_spherical.collision.d3q27", "_M27_DATA"),
        ("tensorlbm.verification.d3q27_spherical.collision.d3q27", "_M27_INV_DATA"),
    ],
)
def test_matrix_data_finite(module_name: str, attr: str) -> None:
    """Matrix data must be finite (no NaN/Inf from broken LAPACK)."""
    mod, err = _reload_module(module_name)
    assert err is None, f"{module_name} failed to import: {err}"
    data = getattr(mod, attr)
    assert data is not None
    assert np.all(np.isfinite(data)), f"{module_name}.{attr} contains non-finite values"


# Test pairs: (matrix_name, inverse_name)
_MATRIX_PAIRS = [
    ("tensorlbm.cascaded_collision", "_M19_DATA", "_M19_INV_DATA"),
    ("tensorlbm.cascaded_collision", "_M27_DATA", "_M27_INV_DATA"),
    ("tensorlbm.stability.von_neumann", "M_D2Q9", "M_INV_D2Q9"),
    ("tensorlbm.stability.von_neumann_full", "M_D2Q9", "M_INV_D2Q9"),
    ("tensorlbm.stability.von_neumann_full", "M_D3Q19", "M_INV_D3Q19"),
    ("tensorlbm.verification.d3q27_spherical.collision.d3q27", "_M27_DATA", "_M27_INV_DATA"),
]


@pytest.mark.parametrize("module_name,m_name,inv_name", _MATRIX_PAIRS)
def test_inverse_identity_residual(module_name: str, m_name: str, inv_name: str) -> None:
    """M @ M^-1 should be close to I (residual < 1e-10)."""
    mod, err = _reload_module(module_name)
    assert err is None, f"{module_name} failed to import: {err}"
    m = getattr(mod, m_name)
    m_inv = getattr(mod, inv_name)
    residual = np.max(np.abs(m @ m_inv - np.eye(m.shape[0])))
    assert residual < 1e-10, (
        f"{module_name}.{m_name} identity residual {residual:.3e} >= 1e-10"
    )
