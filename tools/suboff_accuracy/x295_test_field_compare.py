#!/usr/bin/env python3
"""X295 tests — field-comparison tooling (synthetic reference, no external dep)."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

_here = Path(__file__).resolve()
sys.path.insert(0, str(_here.parents[2] / "src"))
sys.path.insert(0, str(_here.parents[0]))

from x295_field_compare import (  # noqa: E402
    HULL_CP_COLUMNS,
    WAKE_COLUMNS,
    CP_COLUMNS,
    FORCES_COLUMNS,
    ReferenceFields,
    load_reference,
    validate_reference,
    load_lbm_field,
    compare,
    _l2_and_max,
)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _write_gzip_csv(path: Path, header, rows):
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _make_ref(tmp_path: Path, n_parts: int = 2, corrupt: bool = False) -> Path:
    """Build a tiny synthetic ref_fields dir matching the manifest schema."""
    ref = tmp_path / "ref_fields"
    ref.mkdir(parents=True)
    # Hull cp split into n_parts parts.
    all_rows = [[0.1 * i, 0.05 * i, -0.2 + 0.01 * i, 0.003, 25.0, 1e-6]
                for i in range(20)]
    per = (len(all_rows) + n_parts - 1) // n_parts
    parts = []
    for pi in range(n_parts):
        chunk = all_rows[pi * per:(pi + 1) * per]
        fname = f"hull_cp_table.part{pi:02d}.csv.gz"
        _write_gzip_csv(ref / fname, HULL_CP_COLUMNS, chunk)
        data = (ref / fname).read_bytes()
        parts.append({"file": fname, "rows": len(chunk),
                      "bytes": len(data), "sha256": _sha(data)})
    manifest = {
        "schema": "hull-cp-table/1",
        "columns": HULL_CP_COLUMNS,
        "total_data_rows": len(all_rows),
        "source": {"file": "hull_cp_table.csv.gz", "bytes": 0,
                   "sha256": "0" * 64, "csv_bytes": 0, "csv_sha256": "0" * 64},
        "parts": parts,
    }
    (ref / "hull_cp_table.manifest.json").write_text(json.dumps(manifest))
    if corrupt:
        # corrupt the first part AFTER the manifest sha is bound: rewrite with
        # one modified value (still valid gzip, changed SHA-256 -> detectable)
        f0 = ref / parts[0]["file"]
        with gzip.open(f0, "rt", newline="") as fh:
            rows = list(csv.reader(fh))
        header, data = rows[0], rows[1:]
        data[0][2] = str(float(data[0][2]) + 1.0)  # change a Cp value
        _write_gzip_csv(f0, header, data)

    # Wake stations: all 5 stations, 81x81 y-z grid, span [-0.4, 0.4].
    wake_rows = []
    grid = [-0.4 + (0.8 * i / 80.0) for i in range(81)]
    for s in (0.978, 1.0, 1.1, 1.2, 1.5):
        for y in grid:
            for z in grid:
                wake_rows.append([s, y, z, 1.0 - 0.1 * abs(y), -0.001, 3e-5])
    _write_gzip_csv(ref / "wake_stations.csv.gz", WAKE_COLUMNS, wake_rows)

    # Centreplane: unique cell centres covering x in [-0.2, 1.6], y across 0.
    cp_rows = [[-0.2 + 0.2 * i, -0.5 + 0.25 * j, 0.0, 1.0, 0.0, 0.0, 3e-5, 0.2, 1e-4]
               for i in range(10) for j in range(4)]
    _write_gzip_csv(ref / "centerplane_z0.csv.gz", CP_COLUMNS, cp_rows)

    # Forces history.
    f_rows = [[float(t), 0.0, 0.1 + 1e-4 * t, 0.0, 0.0, 0.0,
               1e-5, 0.0, 0.0, 5e-5, 0.0, 0.0] for t in range(5)]
    _write_gzip_csv(ref / "forces_history.csv.gz", FORCES_COLUMNS, f_rows)
    return ref


def test_load_and_validate_synthetic(tmp_path):
    ref_dir = _make_ref(tmp_path)
    ref = load_reference(ref_dir)
    checks = validate_reference(ref)
    assert checks["all_ok"] is True
    assert checks["hull_cp_total_rows"] == 20
    assert checks["hull_cp_part_sha256_ok"] is True
    assert checks["wake_stations"] == [0.978, 1.0, 1.1, 1.2, 1.5]
    assert checks["wake_grid_ok"] is True
    assert checks["centreplane_unique_ok"] is True
    assert checks["centreplane_range_ok"] is True
    assert checks["forces_rows"] == 5


def test_corrupted_part_fails_integrity(tmp_path):
    ref_dir = _make_ref(tmp_path, corrupt=True)
    ref = load_reference(ref_dir)
    checks = validate_reference(ref)
    assert checks["hull_cp_part_sha256_ok"] is False
    assert checks["all_ok"] is False


def test_concatenation_drops_part_headers(tmp_path):
    # 3 parts; ensure no header row leaks into data (all rows parse as float).
    ref_dir = _make_ref(tmp_path, n_parts=3)
    ref = load_reference(ref_dir)
    assert len(ref.hull_cp) == 20
    for r in ref.hull_cp:
        assert len(r) == 6
        assert all(isinstance(v, float) for v in r)


def _l2_max_known():
    a = [1.0, 2.0, 3.0]
    b = [1.0, 2.0, 3.0]
    l2, mx = _l2_and_max(a, b)
    assert l2 == 0.0 and mx == 0.0
    a2 = [1.0, 2.0, 3.0]
    b2 = [2.0, 2.0, 3.0]
    l2, mx = _l2_and_max(a2, b2)
    assert abs(l2 - (1.0 / 3.0) ** 0.5) < 1e-12
    assert mx == 1.0


def test_comparison_zero_deviation(tmp_path):
    ref_dir = _make_ref(tmp_path)
    ref = load_reference(ref_dir)
    # Build an LBM snapshot identical to the reference at matched keys.
    hull = [[r[0], r[1], r[2]] for r in ref.hull_cp]  # x_L, theta, Cp
    wake = {}
    for s, rows in ref.wake.items():
        wake[str(s)] = [[r[1], r[2], r[3], r[4]] for r in rows]  # y,z,U,p
    cp = [[r[0], r[1], r[3], r[4], r[5], r[2]]
          for r in ref.centreplane]  # x,y,Ux,Uy,Uz,p
    snap = {"meta": {}, "hull_cp": hull, "wake": wake, "centreplane": cp}
    sp = tmp_path / "lbm.json"
    sp.write_text(json.dumps(snap))
    lf = load_lbm_field(sp)
    out = compare(ref, lf)
    assert out["hull_cp"]["matched_points"] == 20
    assert out["hull_cp"]["cp_l2_dev"] == 0.0
    assert out["hull_cp"]["cp_max_dev"] == 0.0
    assert out["wake"]["0.978"]["U_l2_dev"] == 0.0
    assert out["wake"]["1.5"]["p_max_dev"] == 0.0
    assert out["centreplane"]["matched_points"] == 40
    assert out["centreplane"]["Ux_l2_dev"] == 0.0


def test_comparison_known_offset(tmp_path):
    ref_dir = _make_ref(tmp_path)
    ref = load_reference(ref_dir)
    hull = [[r[0], r[1], r[2] + 0.5] for r in ref.hull_cp]
    wake = {}
    for s, rows in ref.wake.items():
        wake[str(s)] = [[r[1], r[2], r[3] + 0.25, r[4]] for r in rows]
    cp = [[r[0], r[1], r[3] + 0.1, r[4], r[5], r[2]]
          for r in ref.centreplane]
    snap = {"meta": {}, "hull_cp": hull, "wake": wake, "centreplane": cp}
    sp = tmp_path / "lbm.json"
    sp.write_text(json.dumps(snap))
    lf = load_lbm_field(sp)
    out = compare(ref, lf)
    assert abs(out["hull_cp"]["cp_l2_dev"] - 0.5) < 1e-12
    assert abs(out["hull_cp"]["cp_max_dev"] - 0.5) < 1e-12
    assert abs(out["wake"]["0.978"]["U_l2_dev"] - 0.25) < 1e-12
    assert abs(out["centreplane"]["Ux_l2_dev"] - 0.1) < 1e-12


def test_forces_comparison(tmp_path):
    ref_dir = _make_ref(tmp_path)
    ref = load_reference(ref_dir)
    ref_cd = ref.forces[-1][2]
    snap = {"meta": {"forces_last_Cd": ref_cd * 1.1},
            "hull_cp": [], "wake": {}, "centreplane": []}
    sp = tmp_path / "lbm.json"
    sp.write_text(json.dumps(snap))
    lf = load_lbm_field(sp)
    out = compare(ref, lf)
    assert out["forces"]["available"] is True
    assert abs(out["forces"]["rel_dev"] - 0.1) < 1e-9
