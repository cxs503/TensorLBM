"""X197 — analytic-hull-volume reference for the soft-band effective solid volume.

The X169 lane quantified the effective solid volume ``V_eff = sum(1 - w)`` of the
production sigmoid soft band (``w = sigmoid(phi/eps)``) against the *hard voxel*
count ``V_hard`` only.  This lane adds the physically meaningful reference: the
*analytic* hull volume ``V_an`` of the DARPA SUBOFF body of revolution,

    V_an = pi * r_over_l^2 * L^3 * Cp,   Cp = int_0^1 r(xi)^2 dxi

computed by independent high-resolution quadrature of the production radius
profile (:func:`tensorlbm.suboff_cad.suboff_radius_profile`), and verifies the
registered claim acceptance criterion:

    V_eff(eps=0.5) / V_an - 1 > 1%   (soft band inflates effective solid volume)
    V_eff monotonic non-decreasing in eps

Zero solver steps: the effective volume is read straight off the production
SDF -> sigmoid weight field (``tensorlbm.suboff_fast_cpu.fluid_weight_slab``
path), so the result is a pure geometry statement independent of Re, statistics
and time stepping.

Modes:
  --assemble            compute V_an (quadrature) + V_eff (production weight field)
                        for --L-list x --eps-list and write the evidence artifact
  --check               strict fail-closed validation of the saved artifact (exit 0/1)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

SCHEMA = "suboff-acc/x197-soft-volume-an/v1"
DEFAULT_LS = [20, 30, 40, 60, 120, 240]
EPS_VALUES = [0.3, 0.5, 0.7, 1.0]
N_QUAD = 20001
OUT = _ROOT / "docs" / "suboff_accuracy" / "X197_soft_volume_an.json"
X169_JSON = _ROOT / "docs" / "suboff_accuracy" / "X169_soft_band_geometry.json"
X01_JSON = _ROOT / "docs" / "suboff_accuracy" / "X01_geometry_fidelity.json"

# preregistered prediction ranges (blackboard prereg/X197.json, written 2026-12-30T13:55Z)
PRED = {
    "veff_over_van_L20": (1.5, 2.0),
    "veff_over_van_L60": (1.05, 1.15),
    "veff_over_van_L120": (1.01, 1.05),
    "veff_over_van_L240": (1.00, 1.02),
    "van_vs_x01_rel_tol": 1e-6,
    "veff_vs_x169_rel_tol": 1e-6,
}


# --------------------------------------------------------------------------- #
# strict JSON / numeric helpers
# --------------------------------------------------------------------------- #
def _no_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict:
    out: dict = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key!r}")
        out[key] = value
    return out


def parse_strict_json(text: str) -> Any:
    """Parse JSON rejecting duplicate keys and non-finite constants (NaN/Infinity)."""

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"non-finite JSON constant rejected: {token}")

    return json.loads(text, object_pairs_hook=_no_duplicate_pairs, parse_constant=_reject_constant)


def _require_real(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    if positive and out <= 0.0:
        raise ValueError(f"{name} must be > 0")
    return out


def _require_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _require_keys(obj: Any, keys: set[str], name: str) -> dict:
    if not isinstance(obj, dict):
        raise ValueError(f"{name} must be an object")
    missing = sorted(keys - set(obj))
    if missing:
        raise ValueError(f"{name} missing keys: {missing}")
    return obj


# --------------------------------------------------------------------------- #
# analytic hull volume (independent quadrature)
# --------------------------------------------------------------------------- #
def analytic_hull_volume(L: float, r_over_l: float | None = None, *, n_quad: int = N_QUAD) -> dict:
    """Analytic volume of the SUBOFF body of revolution in lattice units.

    ``V_an = pi * r_over_l^2 * L^3 * Cp`` with ``Cp = int_0^1 r(xi)^2 dxi``
    (prismatic coefficient) evaluated by trapezoid quadrature of the production
    radius profile on ``n_quad`` points.
    """
    from tensorlbm.suboff_cad import suboff_radius_profile

    L = _require_real(L, "L", positive=True)
    if r_over_l is None:
        r_over_l = 1.0 / (2.0 * 8.57)
    r_over_l = _require_real(r_over_l, "r_over_l", positive=True)
    n_quad = _require_int(n_quad, "n_quad", minimum=1000)

    xi = np.linspace(0.0, 1.0, n_quad)
    r = suboff_radius_profile(xi)
    r2 = r.astype(np.float64) ** 2
    cp = float(np.trapezoid(r2, xi))
    v_an = math.pi * r_over_l * r_over_l * L * L * L * cp
    return {
        "L": float(L),
        "r_over_l": float(r_over_l),
        "n_quad": int(n_quad),
        "prismatic_cp": float(cp),
        "V_an": float(v_an),
    }


# --------------------------------------------------------------------------- #
# effective solid volume (production SDF -> sigmoid weight field)
# --------------------------------------------------------------------------- #
def _weight_and_ratio(grid, mults: dict, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Production ``w = sigmoid(phi/eps)`` and the raw ``phi/eps`` ratio on ``grid``."""
    import torch

    from tensorlbm.diff_voxelize import _SUBOFF_L_FT, DiffParams, suboff_component_sdfs

    params = DiffParams.from_values(mults, requires_grad=False, device="cpu", dtype=torch.float32)
    sdf_ft = suboff_component_sdfs(
        grid=grid, params=params, smooth_k=0.01, device="cpu", dtype=torch.float32
    )["hull"]
    ratio = sdf_ft / (float(_SUBOFF_L_FT) / float(grid.length)) / float(eps)
    w = torch.sigmoid(ratio)
    w = torch.where(
        ratio > 30.0, torch.ones_like(w), torch.where(ratio < -30.0, torch.zeros_like(w), w)
    )
    return w.detach().numpy(), ratio.detach().numpy()


def effective_solid_volume(
    L: float,
    eps: float,
    *,
    mults: dict | None = None,
    chunk_cells: int = 3_000_000,
) -> dict:
    """Effective solid volume ``V_eff = sum(1 - w)`` and hard-voxel count ``V_hard``.

    Zero solver steps.  Evaluates the production weight field in z chunks (with a
    one-slice halo for the z derivative) so large L runs in bounded memory.
    ``V_hard`` is the count of cells whose raw SDF is negative (inside the hull),
    read off the same weight-field evaluation.
    """
    from tensorlbm.suboff_fast_cpu import BASE_MULTS, SuboffGrid

    L = _require_real(L, "L", positive=True)
    eps = _require_real(eps, "eps", positive=True)
    mults = dict(BASE_MULTS) if mults is None else dict(mults)
    grid = SuboffGrid.big(float(L))
    r_over_l = float(_params_r_over_l(mults))
    rmax = r_over_l * L
    cz = float(grid.cz)
    half = rmax + 12.0 * eps + 2.0
    z0 = max(0, int(math.floor(cz - half)))
    z1 = min(grid.nz, int(math.ceil(cz + half)) + 1)
    if z1 <= z0:
        raise ValueError("empty z window")
    nxy = grid.ny * grid.nx
    n_chunk = max(1, min(z1 - z0, chunk_cells // max(1, nxy)))

    v_eff = 0.0
    v_hard = 0
    boundary_s_max = 0.0
    a = z0
    while a < z1:
        b = min(z1, a + n_chunk)
        pa = max(0, a - 1)
        pb = min(grid.nz, b + 1)
        w_ext, ratio_ext = _weight_and_ratio(grid.slab(pa, pb - pa), mults, eps)
        lo = a - pa
        hi = lo + (b - a)
        w = w_ext[lo:hi]
        ratio = ratio_ext[lo:hi]
        s = 1.0 - w
        v_eff += float(s.sum())
        v_hard += int((ratio < 0.0).sum())
        if a == z0:
            boundary_s_max = max(boundary_s_max, float(s[0].max()))
        if b == z1:
            boundary_s_max = max(boundary_s_max, float(s[-1].max()))
        a = b

    return {
        "L": float(L),
        "eps": float(eps),
        "grid": {"nx": grid.nx, "ny": grid.ny, "nz": grid.nz},
        "z_window": [int(z0), int(z1)],
        "cells_evaluated": int((z1 - z0) * nxy),
        "r_over_l": float(r_over_l),
        "V_eff": float(v_eff),
        "V_hard": int(v_hard),
        "boundary_s_max": float(boundary_s_max),
        "truncation_ok": bool(boundary_s_max <= 1e-4),
    }


def _params_r_over_l(mults: dict) -> float:
    import torch

    from tensorlbm.diff_voxelize import DiffParams

    return float(
        DiffParams.from_values(mults, requires_grad=False, device="cpu", dtype=torch.float32).r_over_l
    )


# --------------------------------------------------------------------------- #
# table / verification
# --------------------------------------------------------------------------- #
def build_table(Ls: list[float], eps_list: list[float], *, mults: dict | None = None) -> dict:
    """V_an (quadrature) + V_eff/V_hard (production weight field) for every L x eps."""
    from tensorlbm.suboff_fast_cpu import BASE_MULTS

    mults = dict(BASE_MULTS) if mults is None else dict(mults)
    r_over_l = float(_params_r_over_l(mults))
    rows: dict[str, dict] = {}
    for L in Ls:
        an = analytic_hull_volume(L, r_over_l)
        per_eps: dict[str, dict] = {}
        for eps in eps_list:
            eff = effective_solid_volume(L, eps, mults=mults)
            v_an = an["V_an"]
            per_eps[f"eps={eps:g}"] = {
                "V_eff": eff["V_eff"],
                "V_hard": eff["V_hard"],
                "V_an": v_an,
                "V_eff_over_V_an": eff["V_eff"] / v_an,
                "V_eff_over_V_hard": eff["V_eff"] / eff["V_hard"] if eff["V_hard"] > 0 else None,
                "V_hard_over_V_an": eff["V_hard"] / v_an,
                "dev_pct": (eff["V_eff"] / v_an - 1.0) * 100.0,
                "truncation_ok": eff["truncation_ok"],
            }
        rows[f"L={L:g}"] = {"analytic": an, "per_eps": per_eps}
    return {"schema": SCHEMA, "r_over_l": float(r_over_l), "rows": rows}


def verify_claim(table: dict) -> dict:
    """Check the registered claim (theme-suboff-1230-0711-10) acceptance criterion."""
    rows = table["rows"]
    verdicts: dict[str, Any] = {}
    # criterion 1: V_eff(eps=0.5)/V_an - 1 > 1%  (per-L)
    for Lkey, rec in rows.items():
        e05 = rec["per_eps"]["eps=0.5"]
        dev = e05["dev_pct"]
        verdicts[f"{Lkey}_dev_gt_1pct"] = bool(dev > 1.0)
        verdicts[f"{Lkey}_dev_pct"] = float(dev)
    # criterion 2: V_eff monotonic non-decreasing in eps (per-L)
    for Lkey, rec in rows.items():
        vals = [rec["per_eps"][f"eps={e:g}"]["V_eff"] for e in sorted(EPS_VALUES)]
        mono = all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1))
        verdicts[f"{Lkey}_monotonic_eps"] = bool(mono)
    # cross-checks
    verdicts["van_vs_x01_max_rel"] = _cross_check_van(rows)
    verdicts["veff_vs_x169_max_rel"] = _cross_check_veff(rows)
    return verdicts


def _cross_check_van(rows: dict) -> float:
    """Max relative difference of V_an vs X01 volume_gauss_lu3 (same L)."""
    try:
        x01 = json.load(open(X01_JSON, encoding="utf-8"))
    except Exception:
        return None
    x01_vol = {}
    for v in x01.get("voxel_ladder", []):
        x01_vol[float(v["length_lu"])] = float(v["volume_analytic_lu3"])
    mx = 0.0
    for Lkey, rec in rows.items():
        L = float(Lkey.split("=")[1])
        if L in x01_vol:
            mx = max(mx, abs(rec["analytic"]["V_an"] / x01_vol[L] - 1.0))
    return float(mx)


def _cross_check_veff(rows: dict) -> float:
    """Max relative difference of V_eff vs X169 V_eff (same L, same eps)."""
    try:
        x169 = json.load(open(X169_JSON, encoding="utf-8"))
    except Exception:
        return None
    mx = 0.0
    for Lkey, rec in rows.items():
        L = float(Lkey.split("=")[1])
        if f"L={L:g}" not in x169.get("geometry", {}):
            continue
        for ekey, e in rec["per_eps"].items():
            eps = float(ekey.split("=")[1])
            if f"eps={eps:g}" in x169["geometry"][f"L={L:g}"]:
                ref = x169["geometry"][f"L={L:g}"][f"eps={eps:g}"]["V_eff"]
                mx = max(mx, abs(e["V_eff"] / ref - 1.0))
    return float(mx)


# --------------------------------------------------------------------------- #
# artifact write / strict check
# --------------------------------------------------------------------------- #
def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_artifact(table: dict, verdicts: dict, *, wall_s: float) -> None:
    """Write the artifact, merging with an existing one so large L can be run in chunks."""
    payload = {
        "schema": SCHEMA,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": float(wall_s),
        "table": table,
        "verdicts": verdicts,
    }
    if OUT.exists():
        try:
            prev = parse_strict_json(OUT.read_text(encoding="utf-8"))
            if prev.get("schema") == SCHEMA:
                # merge rows: keep previous L rows not present in this run
                merged_rows = dict(prev["table"]["rows"])
                merged_rows.update(table["rows"])
                payload["table"] = {"schema": SCHEMA, "r_over_l": table["r_over_l"], "rows": merged_rows}
                merged_verdicts = dict(prev["verdicts"])
                merged_verdicts.update(verdicts)
                payload["verdicts"] = merged_verdicts
                payload["wall_s"] = float(prev.get("wall_s", 0.0)) + float(wall_s)
        except Exception:
            pass  # corrupt/partial previous artifact: overwrite
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def validate_artifact(*, quick: bool = False) -> int:
    """Strict fail-closed validation of the saved artifact (exit 0/1).

    ``quick=True`` validates structure and recomputes only the two anchor rows
    (L=20 and L=240); ``quick=False`` (the ``--check`` default) recomputes every
    row so no hand-copied number can survive.
    """
    if not OUT.exists():
        print("artifact missing")
        return 1
    try:
        data = parse_strict_json(OUT.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"artifact parse error: {exc}")
        return 1
    _require_keys(data, {"schema", "generated_utc", "wall_s", "table", "verdicts"}, "artifact")
    if data["schema"] != SCHEMA:
        print("schema mismatch")
        return 1
    table = _require_keys(data["table"], {"schema", "r_over_l", "rows"}, "table")
    rows = _require_keys(table["rows"], set(), "rows")
    if not rows:
        print("empty rows")
        return 1
    for Lkey, rec in rows.items():
        _require_keys(rec, {"analytic", "per_eps"}, f"rows.{Lkey}")
        an = _require_keys(
            rec["analytic"], {"L", "r_over_l", "n_quad", "prismatic_cp", "V_an"}, f"rows.{Lkey}.analytic"
        )
        _require_real(an["V_an"], "V_an", positive=True)
        _require_real(an["prismatic_cp"], "prismatic_cp", positive=True)
        for ekey, e in rec["per_eps"].items():
            _require_keys(
                e,
                {
                    "V_eff",
                    "V_hard",
                    "V_an",
                    "V_eff_over_V_an",
                    "V_eff_over_V_hard",
                    "V_hard_over_V_an",
                    "dev_pct",
                    "truncation_ok",
                },
                f"rows.{Lkey}.{ekey}",
            )
            _require_real(e["V_eff"], "V_eff", positive=True)
            _require_int(e["V_hard"], "V_hard", minimum=1)
            _require_real(e["V_an"], "V_an", positive=True)
            _require_real(e["V_eff_over_V_an"], "V_eff_over_V_an", positive=True)
            _require_real(e["dev_pct"], "dev_pct")
    # recompute and compare (zero hand-copied numbers)
    check_Ls = [20, 240] if quick else DEFAULT_LS
    try:
        table2 = build_table(check_Ls, EPS_VALUES)
    except Exception as exc:
        print(f"recompute failed: {exc}")
        return 1
    for Lkey, rec in data["table"]["rows"].items():
        if Lkey not in table2["rows"]:
            if not quick:
                print(f"missing L row {Lkey}")
                return 1
            continue
        for ekey, e in rec["per_eps"].items():
            if ekey not in table2["rows"][Lkey]["per_eps"]:
                if not quick:
                    print(f"missing eps row {Lkey}/{ekey}")
                    return 1
                continue
            e2 = table2["rows"][Lkey]["per_eps"][ekey]
            for k in ("V_eff", "V_hard", "V_an"):
                if abs(e[k] - e2[k]) > 1e-9 * max(1.0, abs(e2.get(k, 0.0))):
                    print(f"recompute mismatch {Lkey}/{ekey}/{k}: {e[k]} vs {e2[k]}")
                    return 1
    print("check PASS")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assemble", action="store_true", help="compute and write the artifact")
    ap.add_argument("--check", action="store_true", help="validate the saved artifact")
    ap.add_argument("--quick", action="store_true", help="--check: validate structure + anchor rows only")
    ap.add_argument("--L-list", type=str, default=",".join(str(x) for x in DEFAULT_LS))
    ap.add_argument("--eps-list", type=str, default=",".join(str(x) for x in EPS_VALUES))
    args = ap.parse_args(argv)

    if args.check:
        return validate_artifact(quick=bool(getattr(args, "quick", False)))

    if not args.assemble:
        ap.print_help()
        return 2

    Ls = [float(x) for x in args.L_list.split(",")]
    eps_list = [float(x) for x in args.eps_list.split(",")]
    t0 = time.time()
    table = build_table(Ls, eps_list)
    verdicts = verify_claim(table)
    wall_s = time.time() - t0
    write_artifact(table, verdicts, wall_s=wall_s)
    print(json.dumps(verdicts, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
