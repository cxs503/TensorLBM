"""No-LAPACK monkeypatch smoke tests for ``linalg_safe`` and ``solver3d``.

These tests verify that the pure-torch fallback paths in ``linalg_safe``
actually work when ``torch.linalg`` is unavailable (simulated by
monkeypatching it to raise ``RuntimeError``).

The key invariant: ``_singular_values_f64_pure_torch`` must use only
elementary tensor operations (``torch.sqrt``, ``torch.sum``, ``torch.dot``,
``torch.argmax``, etc.) and must never call ``torch.linalg.*``.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any

import numpy as np
import pytest
import torch

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_d3q19_mrt_matrix() -> np.ndarray:
    """Return the 19×19 D3Q19 MRT transform matrix (float64)."""
    c_np = torch.tensor(
        [
            [0, 0, 0],
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
            [1, 1, 0],
            [-1, -1, 0],
            [1, -1, 0],
            [-1, 1, 0],
            [1, 0, 1],
            [-1, 0, -1],
            [1, 0, -1],
            [-1, 0, 1],
            [0, 1, 1],
            [0, -1, -1],
            [0, 1, -1],
            [0, -1, 1],
        ],
        dtype=torch.float64,
    )
    cx, cy, cz = c_np[:, 0], c_np[:, 1], c_np[:, 2]
    e2 = cx**2 + cy**2 + cz**2
    e4 = e2**2

    return np.array(
        [
            np.ones(19),
            19.0 * e2.numpy() - 30.0,
            (21.0 * e4.numpy() - 53.0 * e2.numpy() + 24.0) / 2.0,
            cx.numpy(),
            cx.numpy() * e2.numpy() * (5.0 * e2.numpy() - 9.0) / 2.0,
            cy.numpy(),
            cy.numpy() * e2.numpy() * (5.0 * e2.numpy() - 9.0) / 2.0,
            cz.numpy(),
            cz.numpy() * e2.numpy() * (5.0 * e2.numpy() - 9.0) / 2.0,
            3.0 * cx.numpy() ** 2 - e2.numpy(),
            cx.numpy() ** 2 - cy.numpy() ** 2,
            cx.numpy() * cy.numpy(),
            cx.numpy() * cz.numpy(),
            cy.numpy() * cz.numpy(),
            (3.0 * e2.numpy() - 5.0) * (3.0 * cx.numpy() ** 2 - e2.numpy()) / 2.0,
            (3.0 * e2.numpy() - 5.0) * (cx.numpy() ** 2 - cy.numpy() ** 2) / 2.0,
            cx.numpy() ** 2 * cy.numpy(),
            cx.numpy() ** 2 * cz.numpy(),
            cy.numpy() ** 2 * cx.numpy(),
        ]
    )


def _block_torch_linalg() -> Any:
    """Return a mock that raises RuntimeError for any torch.linalg attribute."""

    class _BlockedLinalg:
        def __getattr__(self, name: str) -> None:
            raise RuntimeError(
                f"torch.linalg.{name} is not available (no LAPACK)"
            )

        def __dir__(self) -> list[str]:
            return []

    return _BlockedLinalg()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_singular_values_pure_torch_no_lapack(monkeypatch: pytest.MonkeyPatch) -> None:
    """_singular_values_f64_pure_torch must work when torch.linalg is blocked."""
    from tensorlbm.linalg_safe import _singular_values_f64_pure_torch

    matrix = _make_d3q19_mrt_matrix()

    # Block torch.linalg
    monkeypatch.setattr(torch, "linalg", _block_torch_linalg())

    # Should still work
    sv = _singular_values_f64_pure_torch(matrix)
    assert sv.numel() == 19
    assert float(sv[0].item()) > 0.0
    # Verify against numpy SVD (which uses LAPACK but is the reference)
    sv_ref = np.linalg.svd(matrix, compute_uv=False)
    np.testing.assert_allclose(sv.numpy(), sv_ref, rtol=1e-10)


def test_rank_f64_no_lapack(monkeypatch: pytest.MonkeyPatch) -> None:
    """rank_f64 must fall through to pure-torch when torch.linalg.matrix_rank fails."""
    from tensorlbm.linalg_safe import rank_f64

    matrix = _make_d3q19_mrt_matrix()

    # Block torch.linalg
    monkeypatch.setattr(torch, "linalg", _block_torch_linalg())

    rank = rank_f64(matrix)
    assert rank == 19


def test_inverse_f64_no_lapack(monkeypatch: pytest.MonkeyPatch) -> None:
    """inverse_f64 must fall through to pure-torch Gaussian elimination."""
    from tensorlbm.linalg_safe import inverse_f64

    matrix = _make_d3q19_mrt_matrix()

    # Block torch.linalg and np.linalg
    monkeypatch.setattr(torch, "linalg", _block_torch_linalg())
    monkeypatch.setattr(np.linalg, "inv", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("np.linalg.inv blocked")))

    inv = inverse_f64(matrix)
    assert inv.shape == (19, 19)
    # Verify I - A @ A^-1 ≈ 0
    residual = np.max(np.abs(matrix @ inv - np.eye(19)))
    assert residual < 1e-8, f"residual {residual:.3e} > 1e-8"


def test_solver3d_import_no_lapack(monkeypatch: pytest.MonkeyPatch) -> None:
    """solver3d must import and build MRT matrices without torch.linalg."""
    # Block torch.linalg before importing solver3d
    monkeypatch.setattr(torch, "linalg", _block_torch_linalg())

    # Re-import solver3d (it was already imported, so we need to reload)
    # First, remove from sys.modules to force re-import
    for mod_name in list(sys.modules.keys()):
        if mod_name.startswith("tensorlbm"):
            del sys.modules[mod_name]

    # Now import should work
    from tensorlbm import solver3d

    # The module-level MRT matrices should be built successfully
    assert hasattr(solver3d, "_M_D3Q19_DATA")
    assert len(solver3d._M_D3Q19_DATA) == 19
    assert len(solver3d._M_D3Q19_DATA[0]) == 19


def test_singular_values_numerical_equivalence() -> None:
    """Pure-torch vector norm must match torch.linalg.vector_norm."""
    from tensorlbm.linalg_safe import _singular_values_f64_pure_torch

    # Test with several random matrices
    for shape in [(5, 5), (19, 19), (3, 7), (10, 10)]:
        matrix = np.random.RandomState(42).randn(*shape).astype(np.float64)
        sv_pure = _singular_values_f64_pure_torch(matrix)
        sv_ref = np.linalg.svd(matrix, compute_uv=False)
        np.testing.assert_allclose(
            sv_pure.numpy(), sv_ref, rtol=1e-10,
            err_msg=f"shape {shape} singular values mismatch",
        )
