"""Resolution-stability regression test for the 3-D MDF immersed boundary.

Root cause of ``LBM-IB3D-MDF-SPH-RE200-D12`` (R1 FAIL, m33171 / R2 FAIL,
m33192): the spec sphere (D=12, Re=200) carries 642 icosphere markers only
~0.9 lattice cells apart.  At that density the MDF operator
``A = ds · K Kᵀ`` (marker-to-marker overlap, area-weighted) has a *negative*
eigenvalue, so the fixed-point iteration ``u_m ← (I − A) u_m`` has spectral
radius > 1 and the marker force does not converge (measured slip residual
0.52 ≫ U=0.05, marker Cd oscillating −5.3…+6.0).

This test locks the *resolution* requirement: the MDF is stable only when the
marker spacing is ≳ 2 cells (``min eig(A) ≥ 0``).  At D=28 (spacing 2.1
cells) the operator is stable and the coupled run produces a marker Cd within
8% of Schiller-Naumann; at D=12 it is not.

The check is deliberately cheap (eigenvalues of the 642×642 overlap matrix,
no LBM time-stepping) so it can run in the fast test suite.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tensorlbm import ibm3d_mdf as mdf


def _icosphere(subdivisions: int, radius: float, center) -> tuple[torch.Tensor, torch.Tensor]:
    """Icosphere identical to ``benchmarks/xval_ib3d_diffuse_interface_mdf``."""
    phi = (1 + math.sqrt(5)) / 2
    verts = np.array(
        [
            [-1, phi, 0],
            [1, phi, 0],
            [-1, -phi, 0],
            [1, -phi, 0],
            [0, -1, phi],
            [0, 1, phi],
            [0, -1, -phi],
            [0, 1, -phi],
            [phi, 0, -1],
            [phi, 0, 1],
            [-phi, 0, -1],
            [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts[0])
    faces = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int64,
    )
    for _ in range(int(subdivisions)):
        edge_midpoint: dict = {}
        new_faces = []
        for tri in faces:
            mids = []
            for i in range(3):
                edge = tuple(sorted((tri[i], tri[(i + 1) % 3])))
                if edge not in edge_midpoint:
                    mid = (verts[edge[0]] + verts[edge[1]]) / 2
                    mid /= np.linalg.norm(mid)
                    edge_midpoint[edge] = len(verts)
                    verts = np.vstack([verts, mid])
                mids.append(edge_midpoint[edge])
            a, b, c = tri
            m0, m1, m2 = mids
            new_faces.extend([[a, m0, m2], [b, m1, m0], [c, m2, m1], [m0, m1, m2]])
        faces = np.array(new_faces, dtype=np.int64)
    verts = verts * radius + np.asarray(center, dtype=np.float64)
    return (
        torch.tensor(verts, dtype=torch.float64),
        torch.tensor(faces, dtype=torch.long),
    )


def _mdf_overlap_eigmin(
    diameter: float,
    subdivisions: int = 3,
    kernel: str = "peskin4pt",
) -> tuple[float, float, float]:
    """Return ``(min_eig, max_eig, marker_spacing_cells)`` of ``A = ds·KKᵀ``.

    ``A`` is the marker-to-marker overlap matrix (area-weighted) whose
    spectral radius controls the MDF fixed-point iteration
    ``u_m ← (I − A) u_m``.  ``min_eig < 0`` ⇒ ``(I − A)`` has an eigenvalue
    > 1 ⇒ the MDF is unstable.
    """
    nx = int(round(4.0 * diameter))
    ny = int(round(3.5 * diameter))
    nz = int(round(3.0 * diameter))
    shape = (nz, ny, nx)
    center = (nx / 2.0, ny / 2.0, nz / 2.0)
    verts, faces = _icosphere(subdivisions, diameter / 2.0, center)
    ds = mdf.surface_weights(verts, faces)
    weights, indices = mdf.build_stencil(verts, shape, kernel=kernel)
    n_markers = int(verts.shape[0])

    # marker spacing (mean icosphere edge length, in lattice cells)
    edges: set[tuple[int, int]] = set()
    for tri in faces.numpy():
        for i in range(3):
            edges.add(tuple(sorted((tri[i], tri[(i + 1) % 3]))))
    lens = [float(np.linalg.norm(verts.numpy()[e[0]] - verts.numpy()[e[1]])) for e in edges]
    spacing = float(np.mean(lens))

    # A = ds · K Kᵀ  (K Kᵀ_{jk} = Σ_cells w_j(cell) w_k(cell))
    cell_map: dict[int, list[tuple[int, float]]] = {}
    for j in range(n_markers):
        for s in range(weights.shape[1]):
            c = int(indices[j, s])
            w = float(weights[j, s])
            if w > 0:
                cell_map.setdefault(c, []).append((j, w))
    kk = np.zeros((n_markers, n_markers))
    for lst in cell_map.values():
        for i in range(len(lst)):
            j, wj = lst[i]
            for k in range(i, len(lst)):
                mk, wk = lst[k]
                kk[j, mk] += wj * wk
                if j != mk:
                    kk[mk, j] += wj * wk
    a = kk * ds.numpy().reshape(-1, 1)
    ev = np.linalg.eigvalsh(a)
    return float(ev.min()), float(ev.max()), spacing


def test_mdf_unstable_at_spec_resolution_d12() -> None:
    """The spec sphere (D=12, Re=200) is below the MDF stability threshold.

    Marker spacing ~0.9 cells ⇒ ``A = ds·KKᵀ`` has a negative eigenvalue ⇒
    the MDF fixed point ``(I − A)`` has spectral radius > 1.  This is the
    measured root cause of the R1/R2 FAIL (slip 0.52, marker Cd −5.3…+6.0).
    """
    min_eig, max_eig, spacing = _mdf_overlap_eigmin(12.0)
    assert spacing < 2.0, f"expected dense markers, got {spacing:.2f} cells"
    assert min_eig < 0.0, (
        f"D=12 MDF must be unstable (min eig(A)={min_eig:.4f} < 0); "
        f"if this flips the benchmark's resolution diagnosis is wrong"
    )
    # the instability is small but real: (I-A) spectral radius > 1
    assert max(abs(1.0 - max_eig), abs(1.0 - min_eig)) > 1.0


def test_mdf_stable_at_resolvable_resolution_d28() -> None:
    """At D=28 (marker spacing ~2.1 cells) the MDF operator is stable.

    ``min eig(A) > 0`` ⇒ ``(I − A)`` has spectral radius < 1 ⇒ the marker
    force converges.  This is the resolution the benchmark needs (the D=28
    diagnostic run produced a marker Cd within 8% of Schiller-Naumann).
    """
    min_eig, max_eig, spacing = _mdf_overlap_eigmin(28.0)
    assert spacing >= 2.0, f"expected well-separated markers, got {spacing:.2f} cells"
    assert min_eig >= 0.0, (
        f"D=28 MDF must be stable (min eig(A)={min_eig:.4f} >= 0); "
        f"if this flips the resolution requirement is wrong"
    )
    assert max(abs(1.0 - max_eig), abs(1.0 - min_eig)) < 1.0


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
