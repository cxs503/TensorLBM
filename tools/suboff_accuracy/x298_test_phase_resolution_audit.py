#!/usr/bin/env python3
"""Tests for the X298 resolution audit of the X04 longitudinal phase claim."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tensorlbm.suboff_cad import SuboffConfig
from tools.suboff_accuracy import x298_phase_resolution_audit as x298
from tools.suboff_accuracy.x01_geometry_fidelity import _SUBOFF_L_FT, profile_ft

ARTIFACT = Path("docs/suboff_accuracy/X298_phase_resolution_audit.json")


def _naive_metrics(length: float, ox: float, oy: float, oz: float) -> dict[str, Any]:
    """Scalar reference walk over every cell of the same production mask."""
    nx = int(round(2.0 * length))
    ny = nz = int(round(length))
    cx = 0.35 * nx + ox
    cy = ny / 2.0 + oy
    cz = nz / 2.0 + oz
    config = SuboffConfig()
    solid = x298._mask(length, nx=nx, ny=ny, nz=nz, cx=cx, cy=cy, cz=cz)
    x_bow = cx - length / 2.0

    def slope_at(x: float) -> float:
        _, slope_ft = profile_ft(np.array([(x - x_bow) / length * _SUBOFF_L_FT]))
        return float(slope_ft[0]) * config.r_over_l * _SUBOFF_L_FT

    def azimuth(dy: float, dz: float) -> float:
        rad = math.hypot(dy, dz)
        if rad > 1.0e-12:
            return (abs(dy) + abs(dz)) / rad
        return 4.0 / math.pi

    def weight(slope: float, az: float) -> float:
        if not math.isfinite(slope):
            return 1.0
        return math.sqrt(1.0 + slope * slope) / (abs(slope) + az)

    slope_col = [slope_at(float(x)) for x in range(nx)]
    slope_half = [slope_at(float(x) + 0.5) for x in range(nx)]

    n_lateral = 0
    n_axial = 0
    projected = 0.0
    for z in range(nz):
        dz = z - cz
        for y in range(ny):
            dy = y - cy
            az_cell = azimuth(dy, dz)
            for x in range(nx):
                here = bool(solid[z, y, x])
                if x + 1 < nx and here != bool(solid[z, y, x + 1]):
                    n_axial += 1
                    projected += weight(slope_half[x], az_cell)
                if y + 1 < ny and here != bool(solid[z, y + 1, x]):
                    n_lateral += 1
                    projected += weight(slope_col[x], azimuth(dy + 0.5, dz))
                if z + 1 < nz and here != bool(solid[z + 1, y, x]):
                    n_lateral += 1
                    projected += weight(slope_col[x], azimuth(dy, dz + 0.5))
    return {
        "cells": int(solid.sum()),
        "faces_lateral": n_lateral,
        "faces_axial": n_axial,
        "projected": projected,
    }


def test_reproduces_x01_ladder_rows() -> None:
    references = x298._references()
    ladder = x298._x01_ladder_rows()
    assert sorted(ladder) == [30.0, 40.0, 60.0, 90.0, 120.0, 180.0, 240.0]
    for length, target in sorted(ladder.items()):
        row = x298.independent_metrics(
            length,
            0.0,
            0.0,
            0.0,
            analytic_volume=references[length]["volume"],
            analytic_area=references[length]["area"],
        )
        for field in x298.ROW_FIELDS:
            difference = x298._relative_difference(float(row[field]), float(target[field]))
            assert difference <= x298.REPRO_TOL, (length, field, difference)


def test_reproduces_x94_l240_extreme_rows() -> None:
    references = x298._references()
    grid = x298._x94_l240_grid()
    assert len(grid) == 64
    areas = [float(row["area_proj_ratio"]) for row in grid]
    for index in {int(np.argmin(areas)), int(np.argmax(areas))}:
        target = grid[index]
        row = x298.independent_metrics(
            240.0,
            0.0,
            float(target["offset_y"]),
            float(target["offset_z"]),
            analytic_volume=references[240.0]["volume"],
            analytic_area=references[240.0]["area"],
        )
        for field in (
            "cells",
            "volume_ratio",
            "area_proj_ratio",
            "area_face_ratio",
            "faces_lateral",
            "faces_axial",
        ):
            difference = x298._relative_difference(float(row[field]), float(target[field]))
            assert difference <= x298.REPRO_TOL, (index, field, difference)


def test_reproduces_committed_x04_x_only_rows() -> None:
    references = x298._references()
    archived = x298._x04_x_only_rows()
    for length in x298.REPRO_LENGTHS:
        assert len(archived[length]) == len(x298.PHASES)
        for offset_x in x298.PHASES:
            row = x298.independent_metrics(
                length,
                offset_x,
                0.0,
                0.0,
                analytic_volume=references[length]["volume"],
                analytic_area=references[length]["area"],
            )
            target = next(
                item for item in archived[length] if float(item["offset_x"]) == offset_x
            )
            for field in x298.ROW_FIELDS:
                difference = x298._relative_difference(float(row[field]), float(target[field]))
                assert difference <= x298.REPRO_TOL, (length, offset_x, field, difference)


@pytest.mark.parametrize(
    "length,offsets",
    [
        (12.0, (0.0, 0.0, 0.0)),
        (12.0, (0.375, 0.0, 0.0)),
        (12.0, (0.125, 0.25, 0.5)),
        (40.0, (0.625, 0.0, 0.0)),
    ],
)
def test_matches_scalar_reference_walk(length: float, offsets: tuple[float, float, float]) -> None:
    volume_ref = 1000.0
    area_ref = 500.0
    row = x298.independent_metrics(
        length,
        *offsets,
        analytic_volume=volume_ref,
        analytic_area=area_ref,
    )
    naive = _naive_metrics(length, *offsets)
    assert row["cells"] == naive["cells"]
    assert row["faces_lateral"] == naive["faces_lateral"]
    assert row["faces_axial"] == naive["faces_axial"]
    assert row["faces_lateral"] + row["faces_axial"] > 0
    assert x298._relative_difference(
        row["area_proj_ratio"] * area_ref, naive["projected"]
    ) <= x298.REPRO_TOL


def test_chunk_size_does_not_change_the_result() -> None:
    references = x298._references()
    rows = [
        x298.independent_metrics(
            40.0,
            0.375,
            0.0,
            0.0,
            analytic_volume=references[40.0]["volume"],
            analytic_area=references[40.0]["area"],
            chunk=chunk,
        )
        for chunk in (1, 3, 16, 4096)
    ]
    for other in rows[1:]:
        for field in x298.ROW_FIELDS:
            assert x298._relative_difference(
                float(rows[0][field]), float(other[field])
            ) <= x298.REPRO_TOL


def test_summary_identities() -> None:
    rows = [
        {"length_lu": 10.0, "offset_x": 0.0, "offset_y": 0.0, "offset_z": 0.0, "volume_ratio": 1.02},
        {"length_lu": 10.0, "offset_x": 0.125, "offset_y": 0.0, "offset_z": 0.0, "volume_ratio": 1.001},
        {"length_lu": 10.0, "offset_x": 0.25, "offset_y": 0.0, "offset_z": 0.0, "volume_ratio": 0.995},
    ]
    summary = x298._summary(rows, "volume_ratio", 10.0)
    assert summary["baseline_abs_error"] == pytest.approx(0.02, rel=0, abs=1e-15)
    assert summary["best_phase"] == [0.125, 0.0, 0.0]
    assert summary["best_abs_error"] == pytest.approx(0.001, rel=0, abs=1e-15)
    assert summary["improvement"] == pytest.approx(0.019, rel=0, abs=1e-15)
    assert summary["spread"] == pytest.approx(0.025, rel=0, abs=1e-15)
    assert summary["counterexample"] is True
    assert summary["material_spread"] is True
    with pytest.raises(ValueError):
        x298._summary(rows[1:], "volume_ratio", 10.0)


def _fake_summaries(spread240: float, spread60: float, improvement240: float) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for length in x298.LENGTHS:
        for metric in x298.METRICS:
            if length == 240.0:
                spread = spread240
            elif length == 60.0:
                spread = spread60
            else:
                spread = 0.01
            summaries.append(
                {
                    "length_lu": float(length),
                    "metric": metric,
                    "spread": spread,
                    "improvement": improvement240 if length == 240.0 else 0.001,
                }
            )
    return summaries


def test_verdict_logic() -> None:
    exponents = {metric: 1.5 for metric in x298.METRICS}
    supported = x298._verdicts(_fake_summaries(0.001, 0.01, 0.001), exponents, 0.0)
    assert supported["reproduction"] is True
    assert supported["M1_spread_L240_below_material"] is True
    assert supported["M2_spread_decays_from_L60"] is True
    assert supported["M3_improvement_L240_below_material"] is True
    assert supported["disposition"].startswith("supported")

    falsified = x298._verdicts(_fake_summaries(0.006, 0.01, 0.001), exponents, 0.0)
    assert falsified["M1_spread_L240_below_material"] is False
    assert falsified["disposition"].startswith("falsified")

    not_decaying = x298._verdicts(_fake_summaries(0.004, 0.004, 0.001), exponents, 0.0)
    assert not_decaying["M1_spread_L240_below_material"] is True
    assert not_decaying["M2_spread_decays_from_L60"] is False
    assert not_decaying["disposition"].startswith("falsified")

    inconclusive = x298._verdicts(_fake_summaries(0.001, 0.01, 0.001), exponents, 1.0e-6)
    assert inconclusive["reproduction"] is False
    assert inconclusive["disposition"].startswith("inconclusive")

    flat = x298._verdicts(
        _fake_summaries(0.001, 0.01, 0.001), {metric: 0.5 for metric in x298.METRICS}, 0.0
    )
    assert flat["M4_decay_exponent_at_least_one"] == {
        "volume_ratio": False,
        "area_proj_ratio": False,
        "area_face_ratio": False,
    }


def test_decay_exponent_fit() -> None:
    lengths = [40.0, 80.0, 160.0]
    assert x298._decay_exponent(lengths, [0.04, 0.01, 0.0025]) == pytest.approx(2.0, rel=1e-12)
    with pytest.raises(ValueError):
        x298._decay_exponent([40.0, 40.0], [0.01, 0.01])
    with pytest.raises(ValueError):
        x298._decay_exponent(lengths, [0.01, 0.0, 0.001])


def test_committed_artifact_is_self_consistent() -> None:
    audit = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    assert audit["lane"] == "X298"
    assert audit["kind"] == "audit"
    rows = audit["rows"]
    assert len(rows) == len(x298.LENGTHS) * len(x298.PHASES)
    for row in rows:
        for field in x298.ROW_FIELDS:
            assert math.isfinite(float(row[field]))
        assert row["faces_lateral"] + row["faces_axial"] > 0
    for length in x298.LENGTHS:
        selected = [row for row in rows if float(row["length_lu"]) == length]
        assert len(selected) == len(x298.PHASES)
        for metric in x298.METRICS:
            expected = x298._summary(selected, metric, length)
            stored = next(
                item
                for item in audit["summaries"]
                if item["length_lu"] == length and item["metric"] == metric
            )
            for key, value in expected.items():
                if isinstance(value, float):
                    assert x298._relative_difference(value, float(stored[key])) <= 1e-12
                else:
                    assert stored[key] == value
    assert len(audit["reproduction_differences"]) == (
        len(x298.REPRO_LENGTHS) * len(x298.PHASES) * len(x298.ROW_FIELDS)
    )
    assert max(
        item["relative_difference"] for item in audit["reproduction_differences"]
    ) <= x298.REPRO_TOL
    assert audit["verdicts"]["reproduction"] is True
    assert len(audit["x01_ladder_differences"]) == 7 * len(x298.ROW_FIELDS)
    assert max(
        item["relative_difference"] for item in audit["x01_ladder_differences"]
    ) <= x298.REPRO_TOL
    transverse = audit["transverse_context_L240"]
    assert transverse["rows"] == 64
    assert len(transverse["verified_extremes"]) == 2
    assert transverse["max_verified_relative_difference"] <= x298.REPRO_TOL
    assert transverse["area_proj_spread"] == pytest.approx(
        transverse["area_proj_ratio_max"] - transverse["area_proj_ratio_min"], rel=1e-12
    )
    robustness = audit["exploratory_robustness"]
    for length_key, block in sorted(robustness["fine_x_sweep"].items()):
        assert len(block["rows"]) == len(x298.FINE_PHASES)
        assert x298._spreads(block["rows"]) == pytest.approx(block["spreads"], rel=1e-12)
    robust = robustness["robust_transverse_x_sweep_L240"]
    assert len(robust["rows"]) == len(x298.PHASES)
    assert x298._spreads(robust["rows"]) == pytest.approx(robust["spreads"], rel=1e-12)
    assert all(
        row["offset_y"] == x298.ROBUST_TRANSVERSE[0]
        and row["offset_z"] == x298.ROBUST_TRANSVERSE[1]
        for row in robust["rows"]
    )
    exponents = {metric: x298._decay_exponent(
        list(x298.LENGTHS),
        [
            float(
                next(
                    s["spread"]
                    for s in audit["summaries"]
                    if s["length_lu"] == length and s["metric"] == metric
                )
            )
            for length in x298.LENGTHS
        ],
    ) for metric in x298.METRICS}
    recomputed = x298._verdicts(
        audit["summaries"],
        exponents,
        audit["max_reproduction_relative_difference"],
        audit["max_x01_ladder_relative_difference"],
        transverse["max_verified_relative_difference"],
    )
    assert recomputed == audit["verdicts"]


def test_abs_errors_accepts_a_shifted_baseline() -> None:
    rows = [
        {"offset_x": 0.0, "offset_y": 0.125, "offset_z": 0.625, "volume_ratio": 1.01,
         "area_proj_ratio": 1.02, "area_face_ratio": 1.3},
        {"offset_x": 0.125, "offset_y": 0.125, "offset_z": 0.625, "volume_ratio": 1.005,
         "area_proj_ratio": 1.01, "area_face_ratio": 1.29},
    ]
    errors = x298._abs_errors(rows, (0.0, 0.125, 0.625))
    assert errors["volume_ratio"]["baseline"] == pytest.approx(0.01, rel=0, abs=1e-15)
    assert errors["volume_ratio"]["best"] == pytest.approx(0.005, rel=0, abs=1e-15)
    assert errors["area_proj_ratio"]["baseline"] == pytest.approx(0.02, rel=0, abs=1e-15)
    assert errors["area_proj_ratio"]["best"] == pytest.approx(0.01, rel=0, abs=1e-15)
    with pytest.raises(ValueError):
        x298._abs_errors(rows)


def test_compare_detects_mutations() -> None:
    saved = {
        "value": 1.0,
        "residue": 1.5e-15,
        "flag": True,
        "label": "x",
        "rows": [{"a": 1.0}, {"a": 2.0}],
    }
    assert x298._compare(json.loads(json.dumps(saved)), saved, "audit", 1e-12) == []
    mutated = json.loads(json.dumps(saved))
    mutated["value"] = 1.0 + 1.0e-9
    assert x298._compare(mutated, saved, "audit", 1e-12) != []
    mutated = json.loads(json.dumps(saved))
    mutated["residue"] = 1.8e-15
    assert x298._compare(mutated, saved, "audit", 1e-12) == []
    mutated = json.loads(json.dumps(saved))
    mutated["flag"] = False
    assert x298._compare(mutated, saved, "audit", 1e-12) != []
    mutated = json.loads(json.dumps(saved))
    mutated["label"] = "y"
    assert x298._compare(mutated, saved, "audit", 1e-12) != []
    mutated = json.loads(json.dumps(saved))
    mutated["rows"][1]["a"] = 2.5
    assert x298._compare(mutated, saved, "audit", 1e-12) != []
    mutated = json.loads(json.dumps(saved))
    mutated["rows"] = mutated["rows"][:1]
    assert x298._compare(mutated, saved, "audit", 1e-12) != []
    mutated = json.loads(json.dumps(saved))
    mutated["extra"] = 1
    assert x298._compare(mutated, saved, "audit", 1e-12) != []


def test_rejects_invalid_inputs() -> None:
    cases = [
        (0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 16),
        (40.0, 1.0, 0.0, 0.0, 1.0, 1.0, 16),
        (40.0, 0.0, -0.1, 0.0, 1.0, 1.0, 16),
        (40.0, 0.0, 0.0, 1.5, 1.0, 1.0, 16),
        (40.0, 0.0, 0.0, 0.0, 0.0, 1.0, 16),
        (40.0, 0.0, 0.0, 0.0, 1.0, -1.0, 16),
        (40.0, 0.0, 0.0, 0.0, float("nan"), 1.0, 16),
        (40.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0),
        (True, 0.0, 0.0, 0.0, 1.0, 1.0, 16),
        (1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 16),
    ]
    for length, ox, oy, oz, volume, area, chunk in cases:
        with pytest.raises(ValueError):
            x298.independent_metrics(
                length, ox, oy, oz, analytic_volume=volume, analytic_area=area, chunk=chunk
            )
