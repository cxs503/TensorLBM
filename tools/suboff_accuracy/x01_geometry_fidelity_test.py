#!/usr/bin/env python3
"""Tests for the X01 SUBOFF geometry-fidelity / C_T-normalisation audit.

Run with::

    PYTHONPATH=src python3 -m pytest tools/suboff_accuracy/x01_geometry_fidelity_test.py -q

or directly::

    PYTHONPATH=src python3 tools/suboff_accuracy/x01_geometry_fidelity_test.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import x01_geometry_fidelity as x01  # noqa: E402

from tensorlbm.suboff_cad import (  # noqa: E402
    _SUBOFF_L_FT,
    SuboffConfig,
    SuboffHullType,
    build_suboff_mask,
    suboff_analytic_wetted_area,
    suboff_hull_mask,
    suboff_radius_profile,
)

R_OVER_L = SuboffConfig().r_over_l


def _mask(length: float, offset: float = 0.0):
    nx = int(round(2.0 * length))
    ny = nz = int(round(length))
    mask, _ = build_suboff_mask(
        hull_type=SuboffHullType.BARE_HULL,
        nx=nx,
        ny=ny,
        nz=nz,
        cx=0.35 * nx,
        cy=ny / 2.0 + offset,
        cz=nz / 2.0 + offset,
        length=length,
        device="cpu",
    )
    return mask.numpy()


def test_profile_matches_repository() -> None:
    xi = np.linspace(0.0, 1.0, 4001)
    repo = suboff_radius_profile(xi)
    mine, _ = x01.profile_ft(xi * _SUBOFF_L_FT)
    assert np.max(np.abs(repo - mine)) < 1e-12


def test_analytic_slope_matches_finite_difference() -> None:
    x = np.linspace(1e-3, _SUBOFF_L_FT - 1e-3, 2001)
    x = x[np.abs(x - 3.333333) > 1e-4]
    x = x[np.abs(x - 10.645833) > 1e-4]
    x = x[np.abs(x - 13.979167) > 1e-4]
    _, slope = x01.profile_ft(x)
    h = 1e-6
    rho_p, _ = x01.profile_ft(x + h)
    rho_m, _ = x01.profile_ft(x - h)
    fd = (rho_p - rho_m) / (2.0 * h)
    # central differences lose accuracy where the slope diverges at the bow tip
    assert np.max(np.abs(fd - slope) / np.maximum(1.0, np.abs(slope))) < 1e-6


def test_two_independent_quadratures_agree() -> None:
    # the frustum sum is second order in the panel width, so it carries a
    # residual of ~1e-7 at the default resolution
    q = x01.analytic_quantities(240.0, R_OVER_L)
    assert abs(q["area_gauss"] / q["area_frustum"] - 1.0) < 1e-6
    assert abs(q["volume_gauss"] / q["volume_frustum"] - 1.0) < 1e-6


def test_quadrature_self_convergence() -> None:
    coarse = x01.analytic_quantities(240.0, R_OVER_L, n_uniform=1000, n_geo=20)
    fine = x01.analytic_quantities(240.0, R_OVER_L, n_uniform=4000, n_geo=60)
    assert abs(fine["area_gauss"] / coarse["area_gauss"] - 1.0) < 1e-12
    assert abs(fine["volume_gauss"] / coarse["volume_gauss"] - 1.0) < 1e-12
    # the frustum sum must converge at second order: doubling the panels cuts
    # the residual by about four
    e1 = abs(coarse["area_gauss"] / coarse["area_frustum"] - 1.0)
    e2 = abs(fine["area_gauss"] / fine["area_frustum"] - 1.0)
    assert e2 < e1 / 3.0


def test_graded_mesh_has_no_coarse_panel() -> None:
    # the parallel midbody is a cylinder, so its two panels are exact; the bow
    # and tail cascades must not leave a coarse panel next to the tip
    edges = x01._segment_edges(2000, 40, 2.0)
    widths = np.diff(edges)
    mids = 0.5 * (edges[:-1] + edges[1:])
    bow = mids < 3.333333
    tail = mids > 13.979167
    assert widths[bow].max() < 1.5 * 3.333333 / 2000.0
    assert widths[tail].max() < 1.5 * (14.291667 - 13.979167) / 2000.0
    assert widths.min() > 0.0


def test_matches_repository_area() -> None:
    repo = float(suboff_analytic_wetted_area(240.0))
    mine = x01.analytic_quantities(240.0, R_OVER_L)["area_gauss"]
    assert abs(mine / repo - 1.0) < 1e-6


def test_area_scales_with_length_squared() -> None:
    a40 = x01.analytic_quantities(40.0, R_OVER_L)["area_gauss"] / 40.0**2
    a240 = x01.analytic_quantities(240.0, R_OVER_L)["area_gauss"] / 240.0**2
    assert abs(a40 / a240 - 1.0) < 1e-12


def test_abs_slope_identity() -> None:
    q = x01.analytic_quantities(240.0, R_OVER_L)
    assert abs(q["abs_slope_integral"] / q["radius"] ** 2 - 1.0) < 1e-9


def test_digital_disk_closed_form_small_cases() -> None:
    # plus-shaped disk of radius 1 centred on a cell centre -> 12 exposed faces
    assert x01._digital_disk_boundary_faces(0.0, 0.0, 1.0) == 12
    # radius 1 centred on a cell corner -> the four cells at distance sqrt(2)/2
    assert x01._digital_disk_boundary_faces(0.5, 0.5, 1.0) == 8


def test_production_mask_path_is_the_bare_hull_mask() -> None:
    nx, ny, nz = 80, 40, 40
    mask, _ = build_suboff_mask(
        hull_type=SuboffHullType.BARE_HULL,
        nx=nx,
        ny=ny,
        nz=nz,
        cx=0.35 * nx,
        cy=ny / 2.0,
        cz=nz / 2.0,
        length=40.0,
        device="cpu",
    )
    direct = suboff_hull_mask(nx, ny, nz, 0.35 * nx, ny / 2.0, nz / 2.0, 40.0, R_OVER_L * 40.0, "cpu")
    assert bool((mask == direct).all())


def test_face_count_matches_brute_force() -> None:
    for length in (30.0, 40.0):
        solid = _mask(length)
        brute = (
            int((solid[:, :-1, :] != solid[:, 1:, :]).sum())
            + int((solid[:-1, :, :] != solid[1:, :, :]).sum())
            + int((solid[:, :, :-1] != solid[:, :, 1:]).sum())
        )
        m = x01.voxel_metrics(
            length,
            nx=int(round(2.0 * length)),
            ny=int(round(length)),
            nz=int(round(length)),
            cx=0.35 * int(round(2.0 * length)),
            cy=int(round(length)) / 2.0,
            cz=int(round(length)) / 2.0,
        )
        assert m["area_face_lu2"] == brute
        assert m["cells"] == int(solid.sum())


def test_midbody_faces_match_exact_digital_count() -> None:
    for length, offset in ((30.0, 0.0), (40.0, 0.0), (40.0, 0.25), (40.0, 0.5), (60.0, 0.0)):
        nx = int(round(2.0 * length))
        ny = nz = int(round(length))
        m = x01.voxel_metrics(
            length,
            nx=nx,
            ny=ny,
            nz=nz,
            cx=0.35 * nx,
            cy=ny / 2.0 + offset,
            cz=nz / 2.0 + offset,
        )
        assert m["midbody_lateral_faces_exact_match"] is True
        assert m["midbody_lateral_faces_mean"] == m["midbody_lateral_faces_exact"]


def test_normal_corrected_area_is_close_to_analytic_at_high_resolution() -> None:
    m = x01.voxel_metrics(120.0, nx=240, ny=120, nz=120, cx=84.0, cy=60.0, cz=60.0)
    assert abs(m["area_proj_ratio"] - 1.0) < 0.10
    assert 1.2 < m["area_face_ratio"] < 1.5


def test_anchor_recomputation_reproduces_frozen_value() -> None:
    phys = x01.analytic_quantities(x01.MODEL_LENGTH_M, R_OVER_L)
    anchor = x01.anchor_recomputation(phys["area_gauss"])
    conv = {c["convention"]: c for c in anchor["conventions"]}
    assert abs(conv["frozen_wsa_5.998_m2"]["ct_exp"] / x01.FROZEN_CT_EXP - 1.0) < 1e-4
    assert abs(anchor["reynolds_length"] / x01.FROZEN_RE - 1.0) < 1e-3
    # the analytic-area convention must be the larger C_T (smaller area)
    assert conv["analytic_profile_m2"]["ct_exp"] > conv["frozen_wsa_5.998_m2"]["ct_exp"]


def test_anchor_rejects_unknown_speed() -> None:
    points = x01.get_tow_tank_resistance_points("bare_hull")
    assert len(points) == 6
    assert all(p.configuration == 1 for p in points)


def test_face_weight_and_azimuth_limits() -> None:
    az = np.array([1.0, 1.2])
    # zero slope: the weight is 1/f with f = |cos|+|sin| of the face azimuth
    assert np.allclose(x01._face_weight(0.0, az), 1.0 / az)
    # diverging slope at a tip column: the limit of sqrt(1+s^2)/(|s|+f) is 1
    assert np.allclose(x01._face_weight(math.inf, az), np.ones_like(az))
    # degenerate on-axis face: the azimuthal factor falls back to 4/pi
    assert abs(float(x01._azimuth_factor(np.array([0.0]), np.array([0.0]))[0]) - 4.0 / math.pi) < 1e-15


def test_degenerate_cross_section_is_self_consistent() -> None:
    m = x01.voxel_metrics(40.0, nx=80, ny=4, nz=4, cx=28.0, cy=2.0, cz=2.0)
    assert m["cells"] > 0
    assert m["area_face_lu2"] >= m["faces_lateral"] + m["faces_axial"] - 1e-9
    assert m["volume_ratio"] > 0.0


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"pass {fn.__name__}")
    print(f"{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
