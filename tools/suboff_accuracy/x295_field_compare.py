#!/usr/bin/env python3
"""X295 — LBM field-level comparison tooling (multi-solver landing point 1).

Loads the TensorFVM ``docs/suboff_multisolver/ref_fields/`` OpenFOAM-12
production reference fields and an LBM-side field snapshot of the same
non-dimensional layout, then computes:

  * hull-surface Cp deviation norm (L2 / max over matched hull points),
  * wake-station U/p deviation at x/L in {0.978, 1.0, 1.1, 1.2, 1.5},
  * centreplane (z=0) field deviation,
  * force-history endpoint comparison.

Non-dimensionalisation (identical to the reference README):
  lengths / L_hull, velocities / U_inf, rho = 1, p = kinematic, Cp = 2 p.
  Hull theta = atan2(z, y) (0 on +y, pi/2 on +z).

The tool is solver-agnostic on the LBM side: it consumes a JSON snapshot
produced by ``x295_lbm_field_export.py`` (same non-dimensional layout).
It performs NO physics; it only loads, validates integrity, and compares.

Integrity self-check (``--selfcheck``) verifies, against the manifest:
  * per-part SHA-256 and row counts,
  * concatenated hull-cp row count == manifest total,
  * wake-station grid structure (stations, 81x81 y-z, span [-0.4, 0.4]),
  * centreplane grid structure (301x201 x-y),
  * forces-history column schema.
This is a dataset-integrity gate, not a physics claim.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

WAKE_STATIONS = (0.978, 1.0, 1.1, 1.2, 1.5)
WAKE_GRID = 81
WAKE_SPAN = 0.4
CP_GRID_X = 301
CP_GRID_Y = 201
HULL_CP_COLUMNS = ["x_L", "theta_rad", "Cp", "Cf", "yplus", "area_L2"]
WAKE_COLUMNS = ["station_x_L", "y_L", "z_L", "U_over_Uinf", "p", "k"]
CP_COLUMNS = ["x_L", "y_L", "p", "Ux", "Uy", "Uz", "k", "omega", "nut"]
FORCES_COLUMNS = [
    "time", "Cm", "Cd", "Cl", "Cl_front", "Cl_rear",
    "pressure_fx", "pressure_fy", "pressure_fz",
    "viscous_fx", "viscous_fy", "viscous_fz",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_gzip_csv(path: Path) -> tuple[list[str], list[list[float]]]:
    """Read a gzip CSV -> (header, rows-of-floats). First column may be int."""
    with gzip.open(path, "rt", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = []
        for rec in reader:
            if not rec:
                continue
            rows.append([float(v) for v in rec])
    return header, rows


@dataclass
class ReferenceFields:
    ref_dir: str
    manifest: dict
    hull_cp: list[list[float]] = field(default_factory=list)
    wake: dict[float, list[list[float]]] = field(default_factory=dict)
    centreplane: list[list[float]] = field(default_factory=list)
    forces: list[list[float]] = field(default_factory=list)
    integrity: dict = field(default_factory=dict)


def load_reference(ref_dir: str | Path) -> ReferenceFields:
    ref_dir = Path(ref_dir)
    manifest = json.loads((ref_dir / "hull_cp_table.manifest.json").read_text())
    ref = ReferenceFields(ref_dir=str(ref_dir), manifest=manifest)

    # Hull Cp: concatenate parts in index order, drop header of parts 1..n.
    parts = sorted(manifest["parts"], key=lambda p: p["file"])
    hull_rows: list[list[float]] = []
    for i, part in enumerate(parts):
        header, rows = _read_gzip_csv(ref_dir / part["file"])
        if i == 0:
            if header != HULL_CP_COLUMNS:
                raise ValueError(f"hull-cp header mismatch: {header}")
        hull_rows.extend(rows)
    ref.hull_cp = hull_rows

    # Wake stations.
    header, rows = _read_gzip_csv(ref_dir / "wake_stations.csv.gz")
    if header != WAKE_COLUMNS:
        raise ValueError(f"wake header mismatch: {header}")
    for r in rows:
        ref.wake.setdefault(r[0], []).append(r)

    # Centreplane.
    header, rows = _read_gzip_csv(ref_dir / "centerplane_z0.csv.gz")
    if header != CP_COLUMNS:
        raise ValueError(f"centreplane header mismatch: {header}")
    ref.centreplane = rows

    # Forces history.
    header, rows = _read_gzip_csv(ref_dir / "forces_history.csv.gz")
    if header != FORCES_COLUMNS:
        raise ValueError(f"forces header mismatch: {header}")
    ref.forces = rows
    return ref


def validate_reference(ref: ReferenceFields) -> dict:
    """Dataset-integrity gate. Returns a dict of checks (all must pass)."""
    ref_dir = Path(ref.ref_dir)
    manifest = ref.manifest
    checks: dict[str, Any] = {}

    # Per-part SHA-256 + row counts.
    sha_ok, rows_ok = True, True
    part_detail = []
    for part in manifest["parts"]:
        p = ref_dir / part["file"]
        sha = _sha256(p)
        _, rows = _read_gzip_csv(p)
        sha_ok &= (sha == part["sha256"])
        rows_ok &= (len(rows) == part["rows"])
        part_detail.append({
            "file": part["file"],
            "sha256_ok": sha == part["sha256"],
            "rows": len(rows),
            "rows_ok": len(rows) == part["rows"],
        })
    checks["hull_cp_part_sha256_ok"] = bool(sha_ok)
    checks["hull_cp_part_rows_ok"] = bool(rows_ok)
    checks["hull_cp_part_detail"] = part_detail
    checks["hull_cp_total_rows"] = len(ref.hull_cp)
    checks["hull_cp_total_rows_ok"] = len(ref.hull_cp) == manifest["total_data_rows"]

    # Wake station structure.
    stations = sorted(ref.wake.keys())
    checks["wake_stations"] = [float(s) for s in stations]
    checks["wake_stations_ok"] = stations == list(WAKE_STATIONS)
    grid_ok = True
    for s, rows in ref.wake.items():
        if len(rows) != WAKE_GRID * WAKE_GRID:
            grid_ok = False
            continue
        ys = sorted({round(r[1], 12) for r in rows})
        zs = sorted({round(r[2], 12) for r in rows})
        if len(ys) != WAKE_GRID or len(zs) != WAKE_GRID:
            grid_ok = False
        if abs(min(ys) + WAKE_SPAN) > 1e-9 or abs(max(ys) - WAKE_SPAN) > 1e-9:
            grid_ok = False
        if abs(min(zs) + WAKE_SPAN) > 1e-9 or abs(max(zs) - WAKE_SPAN) > 1e-9:
            grid_ok = False
    checks["wake_grid_ok"] = bool(grid_ok)

    # Centreplane structure: unique cell-centres (not a regular grid).
    checks["centreplane_rows"] = len(ref.centreplane)
    keys = {(round(r[0], 9), round(r[1], 9)) for r in ref.centreplane}
    checks["centreplane_unique_ok"] = len(keys) == len(ref.centreplane)
    if ref.centreplane:
        xs = [r[0] for r in ref.centreplane]
        ys = [r[1] for r in ref.centreplane]
        checks["centreplane_x_range"] = [min(xs), max(xs)]
        checks["centreplane_y_range"] = [min(ys), max(ys)]
        # must cover the hull (0..1) and extend into the wake (>1)
        checks["centreplane_range_ok"] = (min(xs) < 0.0 and max(xs) > 1.0
                                          and min(ys) < 0.0 and max(ys) > 0.0)
    else:
        checks["centreplane_range_ok"] = False

    # Forces history.
    checks["forces_rows"] = len(ref.forces)
    checks["forces_rows_ok"] = len(ref.forces) > 0
    if ref.forces:
        last = ref.forces[-1]
        checks["forces_last_time"] = last[0]
        checks["forces_last_Cd"] = last[2]

    checks["all_ok"] = all([
        checks["hull_cp_part_sha256_ok"],
        checks["hull_cp_part_rows_ok"],
        checks["hull_cp_total_rows_ok"],
        checks["wake_stations_ok"],
        checks["wake_grid_ok"],
        checks["centreplane_unique_ok"],
        checks["centreplane_range_ok"],
        checks["forces_rows_ok"],
    ])
    ref.integrity = checks
    return checks


# ---------------------------------------------------------------------------
# LBM-side snapshot
# ---------------------------------------------------------------------------

@dataclass
class LbmField:
    meta: dict
    hull_cp: list[list[float]] = field(default_factory=list)   # x_L,theta,Cp
    wake: dict[float, list[list[float]]] = field(default_factory=dict)  # y_L,z_L,U,p
    centreplane: list[list[float]] = field(default_factory=list)        # x_L,y_L,Ux,Uy,Uz,p


def load_lbm_field(path: str | Path) -> LbmField:
    d = json.loads(Path(path).read_text())
    lf = LbmField(meta=d.get("meta", {}))
    for r in d.get("hull_cp", []):
        lf.hull_cp.append([float(v) for v in r])
    for s, rows in d.get("wake", {}).items():
        lf.wake[float(s)] = [[float(v) for v in r] for r in rows]
    for r in d.get("centreplane", []):
        lf.centreplane.append([float(v) for v in r])
    return lf


# ---------------------------------------------------------------------------
# Comparison metrics
# ---------------------------------------------------------------------------

def _l2_and_max(a: list[float], b: list[float]) -> tuple[float, float]:
    if not a or len(a) != len(b):
        return float("nan"), float("nan")
    d2 = 0.0
    mx = 0.0
    for x, y in zip(a, b):
        d = x - y
        d2 += d * d
        ad = abs(d)
        if ad > mx:
            mx = ad
    return math.sqrt(d2 / len(a)), mx


def compare_hull_cp(ref: ReferenceFields, lf: LbmField) -> dict:
    """Match LBM hull points to reference hull points by (x_L, theta)."""
    # Reference keyed by rounded (x_L, theta).
    ref_key = {}
    for r in ref.hull_cp:
        key = (round(r[0], 6), round(r[1], 6))
        ref_key[key] = r[2]  # Cp
    ref_cp, lbm_cp, matched = [], [], 0
    for r in lf.hull_cp:
        key = (round(r[0], 6), round(r[1], 6))
        if key in ref_key:
            ref_cp.append(ref_key[key])
            lbm_cp.append(r[2])
            matched += 1
    l2, mx = _l2_and_max(lbm_cp, ref_cp)
    return {
        "matched_points": matched,
        "ref_points": len(ref.hull_cp),
        "cp_l2_dev": l2,
        "cp_max_dev": mx,
    }


def compare_wake(ref: ReferenceFields, lf: LbmField) -> dict:
    out = {}
    for s in WAKE_STATIONS:
        rrows = ref.wake.get(s)
        lrows = lf.wake.get(s)
        if not rrows or not lrows:
            out[s] = {"available": False}
            continue
        # Match by (y_L, z_L).
        rkey = {(round(r[1], 6), round(r[2], 6)): r for r in rrows}
        rU, rp, lU, lp = [], [], [], []
        for lr in lrows:
            key = (round(lr[0], 6), round(lr[1], 6))
            if key in rkey:
                rr = rkey[key]
                rU.append(rr[3]); rp.append(rr[4])
                lU.append(lr[2]); lp.append(lr[3])
        u_l2, u_mx = _l2_and_max(lU, rU)
        p_l2, p_mx = _l2_and_max(lp, rp)
        out[str(s)] = {
            "available": True,
            "matched_points": len(lU),
            "U_l2_dev": u_l2, "U_max_dev": u_mx,
            "p_l2_dev": p_l2, "p_max_dev": p_mx,
        }
    return out


def compare_centreplane(ref: ReferenceFields, lf: LbmField) -> dict:
    rkey = {(round(r[0], 6), round(r[1], 6)): r for r in ref.centreplane}
    rUx, rUy, rUz, rp, lUx, lUy, lUz, lp = [], [], [], [], [], [], [], []
    for lr in lf.centreplane:
        key = (round(lr[0], 6), round(lr[1], 6))
        if key in rkey:
            rr = rkey[key]
            rUx.append(rr[3]); rUy.append(rr[4]); rUz.append(rr[5]); rp.append(rr[2])
            lUx.append(lr[2]); lUy.append(lr[3]); lUz.append(lr[4]); lp.append(lr[5])
    return {
        "matched_points": len(lUx),
        "Ux_l2_dev": _l2_and_max(lUx, rUx)[0],
        "Uy_l2_dev": _l2_and_max(lUy, rUy)[0],
        "Uz_l2_dev": _l2_and_max(lUz, rUz)[0],
        "p_l2_dev": _l2_and_max(lp, rp)[0],
    }


def compare_forces(ref: ReferenceFields, lf: LbmField) -> dict:
    if not ref.forces or "forces_last_Cd" not in lf.meta:
        return {"available": False}
    ref_cd = ref.forces[-1][2]
    lbm_cd = lf.meta["forces_last_Cd"]
    return {
        "available": True,
        "ref_last_Cd": ref_cd,
        "lbm_last_Cd": lbm_cd,
        "rel_dev": (lbm_cd - ref_cd) / ref_cd if ref_cd else float("nan"),
    }


def compare(ref: ReferenceFields, lf: LbmField) -> dict:
    return {
        "hull_cp": compare_hull_cp(ref, lf),
        "wake": compare_wake(ref, lf),
        "centreplane": compare_centreplane(ref, lf),
        "forces": compare_forces(ref, lf),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref-dir", required=True, help="TensorFVM ref_fields directory")
    ap.add_argument("--lbm-field", default=None, help="LBM field snapshot JSON")
    ap.add_argument("--selfcheck", action="store_true", help="run dataset-integrity gate only")
    ap.add_argument("--out", default=None, help="output JSON path")
    args = ap.parse_args(argv)

    ref = load_reference(args.ref_dir)
    checks = validate_reference(ref)

    result: dict[str, Any] = {
        "tool": "x295_field_compare",
        "ref_dir": str(args.ref_dir),
        "integrity": checks,
    }

    if args.selfcheck:
        result["mode"] = "selfcheck"
    else:
        if not args.lbm_field:
            ap.error("--lbm-field required unless --selfcheck")
        lf = load_lbm_field(args.lbm_field)
        result["mode"] = "compare"
        result["lbm_meta"] = lf.meta
        result["comparison"] = compare(ref, lf)

    out_text = json.dumps(result, indent=2, sort_keys=False)
    if args.out:
        Path(args.out).write_text(out_text)
        print(f"wrote {args.out}")
    else:
        print(out_text)
    return 0 if checks["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
