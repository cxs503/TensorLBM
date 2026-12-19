"""Case-resolution regression test for ``LBM-IB3D-MDF-SPH-RE200-D12`` (R3 fix).

The R1/R2 FAIL (m33171 / m33253) was diagnosed as a *case-resolution* defect,
not an operator bug: the spec sphere (D=12, Re=200, 642 icosphere markers)
sits below the MDF stability threshold and above the blockage limit, so

* the boundary layer ``delta ~ D/sqrt(Re) ~ 0.85`` cells is under-resolved and
  the diffuse-interface operator cannot enforce no-slip (measured slip
  residual 0.52, i.e. 10x the free stream);
* the marker spacing ``~0.9`` cells makes ``A = ds.KK^T`` carry a negative
  eigenvalue, so the MDF fixed point diverges and the marker-caliber drag
  oscillates (-5.3 ... +6.0 instead of ~0.8);
* the lateral blockage ``D/ny = 28.6 %`` inflates the drive-caliber drag by
  ~+11 % (periodic-box confinement), outside the 8 % tolerance.

The R3 fix re-resolves the *case* (same physics: Re=200 sphere, Galilean
periodic box, MDF/peskin4pt/n_iter=5): diameter 30 cells (marker spacing
2.10 cells, boundary layer 2.12 cells) in a 7.0 x 6.0 x 7.0 D box
(blockage 14.3 %).  This test locks those requirements against the committed
``case.json`` so a revert to the under-resolved spec grid fails loudly:

* marker spacing >= 2 cells  (MDF stability threshold, see
  ``test_ibm3d_mdf_resolution_stability.py`` for the eigenvalue proof);
* lateral blockage D/ny < 15 % (drive-caliber confinement limit);
* boundary layer D/sqrt(Re) >= 2 cells (no-slip resolvability).

It is cheap (no LBM time-stepping): geometry + eigenvalue-free checks only.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

CASE = (
    Path(__file__).resolve().parents[1] / "benchmarks" / "LBM-IB3D-MDF-SPH-RE200-D12" / "case.json"
)

# Predeclared thresholds (from the R1/R2 evidence, not fitted to the R3 run):
MIN_MARKER_SPACING = 2.0  # cells; MDF fixed point stable only above this
MAX_BLOCKAGE = 0.15  # D/ny; periodic-box confinement limit
MIN_BOUNDARY_LAYER = 2.0  # cells; no-slip resolvability for the 4-pt kernel


def _icosphere_edge_spacing(subdivisions: int, radius: float) -> float:
    """Mean icosphere edge length (lattice cells) for the case marker set."""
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
    edges: set[tuple[int, int]] = set()
    for tri in faces:
        for i in range(3):
            edges.add(tuple(sorted((tri[i], tri[(i + 1) % 3]))))
    lens = [float(np.linalg.norm(verts[e[0]] - verts[e[1]])) for e in edges]
    return float(np.mean(lens)) * radius


def _case_params() -> dict:
    return json.loads(CASE.read_text())["params"]


def test_case_marker_spacing_above_mdf_stability_threshold() -> None:
    """Marker spacing must be >= 2 cells, else the MDF fixed point diverges.

    Fails on the R1/R2 case (D=12, spacing ~0.9 cells); passes on the R3
    case (D=30, spacing ~2.1 cells).
    """
    p = _case_params()
    D = float(p["diameter"])
    subdiv = int(p.get("icosphere_subdivisions", 3))
    spacing = _icosphere_edge_spacing(subdiv, D / 2.0)
    assert spacing >= MIN_MARKER_SPACING, (
        f"case marker spacing {spacing:.2f} cells < {MIN_MARKER_SPACING} "
        f"(MDF stability threshold; R1/R2 root cause: A=ds.KK^T negative "
        f"eigenvalue, marker Cd oscillating -5.3..+6.0)"
    )


def test_case_blockage_below_confinement_limit() -> None:
    """Lateral blockage D/ny must be < 15 %, else the drive caliber is biased.

    Fails on the R1/R2 case (D=12, ny=42, blockage 28.6 %); passes on the R3
    case (D=30, ny=210, blockage 14.3 %).
    """
    p = _case_params()
    D = float(p["diameter"])
    lateral = float(p["lateral_D"])
    ny = int(round(lateral * D))
    blockage = D / ny
    assert blockage < MAX_BLOCKAGE, (
        f"case blockage {blockage * 100:.1f} % >= {MAX_BLOCKAGE * 100:.0f} % "
        f"(periodic-box confinement inflates the drive-caliber drag; "
        f"R1/R2 measured +11.4 % at 28.6 % blockage)"
    )


def test_case_boundary_layer_resolved() -> None:
    """Boundary layer D/sqrt(Re) must be >= 2 cells for no-slip enforcement.

    Fails on the R1/R2 case (D=12, Re=200, delta ~0.85 cells); passes on the
    R3 case (D=30, Re=200, delta ~2.12 cells).
    """
    p = _case_params()
    D = float(p["diameter"])
    Re = float(p["Re"])
    delta = D / math.sqrt(Re)
    assert delta >= MIN_BOUNDARY_LAYER, (
        f"case boundary layer {delta:.2f} cells < {MIN_BOUNDARY_LAYER} "
        f"(under-resolved no-slip; R1/R2 measured slip residual 0.52)"
    )


def test_case_grid_consistent_with_d_multiples() -> None:
    """The committed grid_zyx must match the D-multiples (no silent drift)."""
    p = _case_params()
    D = float(p["diameter"])
    grid = [int(v) for v in p["grid_zyx"]]
    nz, ny, nx = grid
    assert nx == int(round(float(p["streamwise_D"]) * D)), (
        f"grid_zyx[2]={nx} != round(streamwise_D*D)={int(round(float(p['streamwise_D']) * D))}"
    )
    assert ny == int(round(float(p["lateral_D"]) * D)), (
        f"grid_zyx[1]={ny} != round(lateral_D*D)={int(round(float(p['lateral_D']) * D))}"
    )
    assert nz == int(round(float(p["depth_D"]) * D)), (
        f"grid_zyx[0]={nz} != round(depth_D*D)={int(round(float(p['depth_D']) * D))}"
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
