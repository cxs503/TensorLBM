"""No-LAPACK import coverage for the last 3 modules with module-level ``np.linalg`` calls.

These modules previously used ``np.linalg.inv`` / ``np.linalg.norm`` at module
level, which would fail to import on wheels without LAPACK.  The fix replaces
them with ``linalg_safe.inverse_f64`` (which has a pure-torch Gaussian-elimination
fallback) and a manual vector norm.

Run with: pytest tests/test_theme_siteadapt_1230_0619_84_no_lapack_remaining.py -v
"""

from __future__ import annotations

import importlib
import sys

import numpy as np
import pytest
import torch


def _mock_no_lapack() -> dict[str, object]:
    """Temporarily remove the public LAPACK entry points used at import time."""
    orig = {
        "np_inv": np.linalg.inv,
        "np_norm": np.linalg.norm,
        "np_rank": np.linalg.matrix_rank,
        "torch_inv": torch.linalg.inv,
    }
    np.linalg.inv = None
    np.linalg.norm = None
    np.linalg.matrix_rank = None
    torch.linalg.inv = None
    return orig


def _restore(orig: dict[str, object]) -> None:
    np.linalg.inv = orig["np_inv"]
    np.linalg.norm = orig["np_norm"]
    np.linalg.matrix_rank = orig["np_rank"]
    torch.linalg.inv = orig["torch_inv"]


def _reload_module(module_name: str) -> tuple[object | None, Exception | None]:
    """Reload a module with LAPACK mocked out (fresh import, no cached state)."""
    orig = _mock_no_lapack()
    try:
        to_remove = set()
        for name in list(sys.modules.keys()):
            if name == module_name or name.startswith(module_name + "."):
                to_remove.add(name)
            if name.startswith("tensorlbm.") and "linalg_safe" not in name:
                to_remove.add(name)
        for name in to_remove:
            del sys.modules[name]
        mod = importlib.import_module(module_name)
        return mod, None
    except Exception as exc:  # pragma: no cover - depends on the installed wheel
        return None, exc
    finally:
        _restore(orig)


@pytest.mark.parametrize(
    "module_name",
    [
        "tensorlbm.central_moment_d2q9",
        "tensorlbm.verification.spurious_current",
        "tensorlbm.stl_geometry",
    ],
)
def test_module_imports_without_lapack(module_name: str) -> None:
    """3/3 modules must import cleanly with every LAPACK entry point disabled."""
    mod, err = _reload_module(module_name)
    assert err is None, f"{module_name} failed to import without LAPACK: {err}"
    assert mod is not None


def test_central_moment_inverse_matches_lapack() -> None:
    """M0INV must be a valid inverse and match the LAPACK path to <=1e-12."""
    mod, err = _reload_module("tensorlbm.central_moment_d2q9")
    assert err is None
    m0 = mod.M0
    m0inv = mod.M0INV
    resid = float(np.abs(m0 @ m0inv.T - np.eye(9)).max())
    assert resid <= 1e-12
    ref = np.linalg.inv(m0).T
    rel = float(np.abs(m0inv - ref).max() / np.abs(ref).max())
    assert rel <= 1e-12


def test_spurious_current_inverse_matches_lapack() -> None:
    """MOMENT_MATRIX_INV must be a valid inverse and match LAPACK to <=1e-12."""
    mod, err = _reload_module("tensorlbm.verification.spurious_current")
    assert err is None
    mm = mod.MOMENT_MATRIX
    mminv = mod.MOMENT_MATRIX_INV
    resid = float(np.abs(mm @ mminv - np.eye(9)).max())
    assert resid <= 1e-12
    ref = np.linalg.inv(mm)
    rel = float(np.abs(mminv - ref).max() / np.abs(ref).max())
    assert rel <= 1e-12


def test_stl_geometry_icosa_verts_unit_norm() -> None:
    """The icosahedron seed vertex must stay on the unit sphere."""
    mod, err = _reload_module("tensorlbm.stl_geometry")
    assert err is None
    v0 = mod._ICOSA_VERTS[0]
    norm = float(np.sqrt(np.sum(v0**2)))
    assert abs(norm - 1.0) <= 1e-15


def test_inverse_f64_pure_torch_fallback_is_correct() -> None:
    """With both LAPACK backends disabled, inverse_f64 must still return a valid inverse."""
    from tensorlbm.linalg_safe import inverse_f64

    orig = _mock_no_lapack()
    try:
        matrix = np.array(
            [
                [4.0, 1.0, 0.0],
                [1.0, 3.0, 1.0],
                [0.0, 1.0, 2.0],
            ],
            dtype=np.float64,
        )
        inv = inverse_f64(matrix)
        resid = float(np.abs(matrix @ inv - np.eye(3)).max())
        assert resid <= 1e-12
    finally:
        _restore(orig)
