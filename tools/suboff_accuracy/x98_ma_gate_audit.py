"""X98: independent audit of the X05 Mach-squared power-law gate.

The X05 tool decides ``std(rho)/mean(rho) proportional to Ma**2`` from R-squared
alone.  R-squared measures fit quality, not the fitted exponent.  This module
replays the X05 micro-case, crosses its initial field and streaming-order
choices, and provides a read-only strict reference gate.

Only local micro runs are supported.  ``--reproduce`` regenerates the committed
evidence; ``--check`` recomputes every gate from the stored raw points without
running the solver.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import numbers
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tensorlbm._lattice3d_primitives import stream_permute
from tensorlbm.d3q19 import C, equilibrium3d, macroscopic3d

ROOT = Path(__file__).resolve().parents[2]
X05_SOURCE = ROOT / "tools/suboff_accuracy/x05_ma_sweep.py"
EVIDENCE_PATH = ROOT / "docs/suboff_accuracy/X98_ma_gate_audit.json"
SCHEMA = "suboff-accuracy-x98-ma-gate-audit/v1"
MA_VALUES = (0.025, 0.05, 0.1)
SLOPE_BAND = (0.95, 1.05)
R2_MIN = 0.95
MICRO = {"nx": 20, "steps": 200, "warmup": 50}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _real(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def validate_points(points: Any) -> list[dict[str, float]]:
    """Validate and normalize the minimal X05 point contract."""
    if not isinstance(points, list):
        raise ValueError("points must be a list")
    if len(points) < 3:
        raise ValueError("at least three points are required")
    out: list[dict[str, float]] = []
    seen: set[float] = set()
    for index, point in enumerate(points):
        if not isinstance(point, dict):
            raise ValueError(f"point {index} must be a mapping")
        if "ma" not in point or "rel_fluct" not in point:
            raise ValueError(f"point {index} lacks ma or rel_fluct")
        ma = point["ma"]
        rel = point["rel_fluct"]
        if not _real(ma) or not _real(rel):
            raise ValueError(f"point {index} must contain real non-boolean numbers")
        ma_f, rel_f = float(ma), float(rel)
        if not math.isfinite(ma_f) or ma_f <= 0.0:
            raise ValueError(f"point {index} has invalid ma")
        if not math.isfinite(rel_f) or rel_f <= 0.0:
            raise ValueError(f"point {index} has invalid rel_fluct")
        if ma_f in seen:
            raise ValueError(f"duplicate ma at point {index}")
        seen.add(ma_f)
        if "ma_sq" in point:
            ma_sq = point["ma_sq"]
            if not _real(ma_sq) or not math.isclose(float(ma_sq), ma_f * ma_f, rel_tol=1e-12, abs_tol=0.0):
                raise ValueError(f"point {index} has inconsistent ma_sq")
        if "n_samples" in point:
            n_samples = point["n_samples"]
            if isinstance(n_samples, (bool, np.bool_)) or not isinstance(n_samples, numbers.Integral) or n_samples <= 0:
                raise ValueError(f"point {index} has invalid n_samples")
        out.append({"ma": ma_f, "rel_fluct": rel_f})
    return out


def fit_power_law(points: Any) -> dict[str, Any]:
    """Fit log(rel_fluct) = intercept + slope * log(Ma**2)."""
    pts = validate_points(points)
    x = np.asarray([2.0 * math.log(p["ma"]) for p in pts], dtype=np.float64)
    y = np.asarray([math.log(p["rel_fluct"]) for p in pts], dtype=np.float64)
    xm, ym = float(x.mean()), float(y.mean())
    dx, dy = x - xm, y - ym
    sxx, syy, sxy = float(dx @ dx), float(dy @ dy), float(dx @ dy)
    if sxx <= 1e-30:
        raise ValueError("Ma values do not span a nonzero log interval")
    slope = sxy / sxx
    intercept = ym - slope * xm
    residual = y - (intercept + slope * x)
    ss_res = float(residual @ residual)
    if syy <= 1e-30:
        r2 = 1.0 if ss_res <= 1e-24 else 0.0
    else:
        r2 = 1.0 - ss_res / syy
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(r2),
        "n_points": len(pts),
        "ma_values": [p["ma"] for p in pts],
        "rel_fluct": [p["rel_fluct"] for p in pts],
    }


def old_gate(points: Any) -> dict[str, Any]:
    """Reproduce the X05 R-squared-only decision on valid points."""
    try:
        fit = fit_power_law(points)
    except (TypeError, ValueError) as exc:
        return {"valid": False, "pass": False, "reason": str(exc)}
    return {**fit, "valid": True, "r2_min": R2_MIN, "pass": bool(fit["r2"] >= R2_MIN)}


def strict_gate(points: Any) -> dict[str, Any]:
    """Require both fit quality and the physical Ma-squared slope."""
    old = old_gate(points)
    if not old["valid"]:
        return {**old, "strict": True, "slope_band": list(SLOPE_BAND)}
    slope_ok = SLOPE_BAND[0] <= old["slope"] <= SLOPE_BAND[1]
    r2_ok = old["r2"] >= R2_MIN
    return {
        **old,
        "strict": True,
        "slope_band": list(SLOPE_BAND),
        "slope_ok": bool(slope_ok),
        "r2_ok": bool(r2_ok),
        "pass": bool(slope_ok and r2_ok),
    }


def audit_x05_payload(payload: Any) -> dict[str, Any]:
    """Bind X05's stored fit/pass to an independent recomputation."""
    if not isinstance(payload, dict) or "points" not in payload:
        raise ValueError("X05 payload must contain points")
    old = old_gate(payload["points"])
    if not old["valid"]:
        raise ValueError("X05 payload points are invalid")
    stored_fit = payload.get("fit")
    if not isinstance(stored_fit, dict):
        raise ValueError("X05 payload lacks fit")
    for key in ("slope", "intercept", "r2"):
        value = stored_fit.get(key)
        if not _real(value) or not math.isfinite(float(value)):
            raise ValueError(f"X05 stored fit {key} is invalid")
        if not math.isclose(float(value), old[key], rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError(f"X05 stored fit {key} does not recompute")
    if not isinstance(payload.get("pass"), bool) or payload["pass"] != old["pass"]:
        raise ValueError("X05 stored pass does not recompute")
    return {"old_gate": old, "strict_gate": strict_gate(payload["points"])}


def synthetic_cases() -> list[dict[str, Any]]:
    """Exact power laws y=C*(Ma**2)**p for p=0, 0.5, 1, 2, 3."""
    cases = []
    for exponent in (0.0, 0.5, 1.0, 2.0, 3.0):
        points = [
            {"ma": ma, "ma_sq": ma * ma, "rel_fluct": 0.004 * (ma * ma) ** exponent, "n_samples": 150}
            for ma in MA_VALUES
        ]
        cases.append(
            {
                "exponent": exponent,
                "points": points,
                "old_gate": old_gate(points),
                "strict_gate": strict_gate(points),
            }
        )
    return cases


def _base_points() -> list[dict[str, Any]]:
    return [
        {"ma": ma, "ma_sq": ma * ma, "rel_fluct": 0.004 * ma * ma, "n_samples": 150}
        for ma in MA_VALUES
    ]


def invalid_cases() -> list[tuple[str, Any]]:
    """Predeclared invalid and boundary inputs for the strict gate."""
    base = _base_points()
    cases: list[tuple[str, Any]] = [
        ("empty", []),
        ("two_points", base[:2]),
        ("duplicate_ma", [base[0], base[0], base[2]]),
        ("zero_ma", [{**base[0], "ma": 0.0}, base[1], base[2]]),
        ("negative_ma", [{**base[0], "ma": -0.025}, base[1], base[2]]),
        ("nan_ma", [{**base[0], "ma": float("nan")}, base[1], base[2]]),
        ("inf_ma", [{**base[0], "ma": float("inf")}, base[1], base[2]]),
        ("bool_ma", [{**base[0], "ma": True}, base[1], base[2]]),
        ("string_ma", [{**base[0], "ma": "0.025"}, base[1], base[2]]),
        ("zero_rel", [{**base[0], "rel_fluct": 0.0}, base[1], base[2]]),
        ("negative_rel", [{**base[0], "rel_fluct": -1.0}, base[1], base[2]]),
        ("nan_rel", [{**base[0], "rel_fluct": float("nan")}, base[1], base[2]]),
        ("inf_rel", [{**base[0], "rel_fluct": float("inf")}, base[1], base[2]]),
        ("bool_rel", [{**base[0], "rel_fluct": True}, base[1], base[2]]),
        ("complex_rel", [{**base[0], "rel_fluct": 1 + 2j}, base[1], base[2]]),
        ("missing_key", [{"ma": 0.025}, base[1], base[2]]),
        ("non_mapping_point", [1.0, base[1], base[2]]),
        ("non_list", tuple(base)),
        ("zero_samples", [{**base[0], "n_samples": 0}, base[1], base[2]]),
        ("bool_samples", [{**base[0], "n_samples": True}, base[1], base[2]]),
        ("ma_sq_mismatch", [{**base[0], "ma_sq": 1.0}, base[1], base[2]]),
        (
            "low_r2",
            [
                {**base[0], "rel_fluct": 1.0e-6},
                {**base[1], "rel_fluct": 2.0e-6},
                {**base[2], "rel_fluct": 1.0e-6},
            ],
        ),
        ("constant_positive", [{**p, "rel_fluct": 0.004} for p in base]),
        ("slope_half", [{**p, "rel_fluct": 0.004 * math.sqrt(p["ma_sq"])} for p in base]),
    ]
    return cases


def invalid_matrix() -> list[dict[str, Any]]:
    rows = []
    for name, points in invalid_cases():
        result = strict_gate(points)
        rows.append({"name": name, "strict_gate": result, "rejected": not result["pass"]})
    return rows


def _shifts(order: str) -> list[tuple[int, int, int]]:
    if order == "x05":
        return [(0, 0, 0)] + [(int(c[0]), int(c[1]), int(c[2])) for c in C[1:]]
    if order == "production":
        return [(int(c[2]), int(c[1]), int(c[0])) for c in C]
    raise ValueError("shift order must be x05 or production")


def field_divergence(field: str, n: int = 20) -> dict[str, float]:
    """Continuous and periodic central-difference divergence of the normalized field."""
    if n < 4:
        raise ValueError("n must be at least four")
    x = np.arange(n, dtype=np.float64) * (2.0 * math.pi / n)
    if field == "x05_3d":
        X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
        ux = np.sin(X) * np.cos(Y) * np.cos(Z)
        uy = -np.cos(X) * np.sin(Y) * np.cos(Z)
        uz = -np.cos(X) * np.cos(Y) * np.sin(Z)
        continuous = 1.0
        dx = (np.roll(ux, -1, axis=0) - np.roll(ux, 1, axis=0)) / 2.0
        dy = (np.roll(uy, -1, axis=1) - np.roll(uy, 1, axis=1)) / 2.0
        dz = (np.roll(uz, -1, axis=2) - np.roll(uz, 1, axis=2)) / 2.0
    elif field == "solenoidal_2d":
        X, Y = np.meshgrid(x, x, indexing="ij")
        ux = np.sin(X) * np.cos(Y)
        uy = -np.cos(X) * np.sin(Y)
        continuous = 0.0
        dx = (np.roll(ux, -1, axis=0) - np.roll(ux, 1, axis=0)) / 2.0
        dy = (np.roll(uy, -1, axis=1) - np.roll(uy, 1, axis=1)) / 2.0
        dz = np.zeros_like(ux)
    else:
        raise ValueError("unknown field")
    return {
        "continuous_max_abs_div_over_u_amp": float(continuous),
        "discrete_max_abs_div_over_u_amp": float(np.max(np.abs(dx + dy + dz))),
    }


def run_field_sweep(
    field: str,
    shift_order: str,
    nx: int = MICRO["nx"],
    steps: int = MICRO["steps"],
    warmup: int = MICRO["warmup"],
) -> dict[str, Any]:
    """Run one X05-style Taylor-Green micro sweep with explicit field/order choices."""
    if nx < 4 or steps <= warmup or warmup < 0:
        raise ValueError("invalid micro grid or step window")
    nz = ny = nx
    shifts = _shifts(shift_order)
    x = torch.arange(nx, dtype=torch.float64).view(1, 1, -1).expand(nz, ny, nx) * (2.0 * math.pi / nx)
    y = torch.arange(ny, dtype=torch.float64).view(1, -1, 1).expand(nz, ny, nx) * (2.0 * math.pi / ny)
    z = torch.arange(nz, dtype=torch.float64).view(-1, 1, 1).expand(nz, ny, nx) * (2.0 * math.pi / nz)
    points = []
    for ma in MA_VALUES:
        u_amp = ma / math.sqrt(3.0)
        tau = 0.6
        rho = torch.ones((nz, ny, nx), dtype=torch.float64)
        if field == "x05_3d":
            ux = u_amp * torch.sin(x) * torch.cos(y) * torch.cos(z)
            uy = -u_amp * torch.cos(x) * torch.sin(y) * torch.cos(z)
            uz = -u_amp * torch.cos(x) * torch.cos(y) * torch.sin(z)
        elif field == "solenoidal_2d":
            ux = u_amp * torch.sin(x) * torch.cos(y)
            uy = -u_amp * torch.cos(x) * torch.sin(y)
            uz = torch.zeros_like(rho)
        else:
            raise ValueError("unknown field")
        f = equilibrium3d(rho, ux, uy, uz)
        history: list[float] = []
        for step in range(steps):
            rho, ux, uy, uz = macroscopic3d(f)
            f_eq = equilibrium3d(rho, ux, uy, uz)
            f = f - (f - f_eq) / tau
            f = stream_permute(f, shifts)
            if step >= warmup:
                history.append(float(rho.std().item()))
        mean_std = float(np.mean(np.asarray(history, dtype=np.float64)))
        points.append(
            {
                "ma": ma,
                "ma_sq": ma * ma,
                "mean_rho_ref": 1.0,
                "mean_spatial_std": mean_std,
                "rel_fluct": mean_std,
                "n_samples": len(history),
            }
        )
    old, strict = old_gate(points), strict_gate(points)
    doubling = [points[1]["rel_fluct"] / points[0]["rel_fluct"], points[2]["rel_fluct"] / points[1]["rel_fluct"]]
    return {
        "field": field,
        "shift_order": shift_order,
        "grid": [nx, ny, nx],
        "steps": steps,
        "warmup": warmup,
        "points": points,
        "old_gate": old,
        "strict_gate": strict,
        "doubling_ratios": doubling,
        "field_divergence": field_divergence(field, nx),
    }


def build_evidence() -> dict[str, Any]:
    """Run the four-arm factorial and assemble the complete evidence bundle."""
    arms = {
        "A_x05_3d_x05_shifts": run_field_sweep("x05_3d", "x05"),
        "B_x05_3d_production_shifts": run_field_sweep("x05_3d", "production"),
        "C_solenoidal_2d_x05_shifts": run_field_sweep("solenoidal_2d", "x05"),
        "D_solenoidal_2d_production_shifts": run_field_sweep("solenoidal_2d", "production"),
    }
    synthetic = synthetic_cases()
    invalid = invalid_matrix()
    return {
        "schema": SCHEMA,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source": {"x05_tool": "tools/suboff_accuracy/x05_ma_sweep.py", "x05_sha256": _sha256(X05_SOURCE)},
        "thresholds": {"slope_band": list(SLOPE_BAND), "r2_min": R2_MIN, "ma_values": list(MA_VALUES)},
        "micro": MICRO,
        "shift_contract": {
            "x05_first_nonrest": list(_shifts("x05")[1]),
            "production_first_nonrest": list(_shifts("production")[1]),
            "production_order_is_sz_sy_sx": _shifts("production") == [(int(c[2]), int(c[1]), int(c[0])) for c in C],
        },
        "arms": arms,
        "synthetic": synthetic,
        "invalid_matrix": invalid,
        "summary": {
            "old_gate_passes": sum(bool(a["old_gate"]["pass"]) for a in arms.values()),
            "strict_gate_passes": sum(bool(a["strict_gate"]["pass"]) for a in arms.values()),
            "synthetic_old_total_passes": sum(bool(c["old_gate"]["pass"]) for c in synthetic),
            "synthetic_old_false_passes": sum(bool(c["old_gate"]["pass"] and c["exponent"] != 1.0) for c in synthetic),
            "synthetic_strict_passes": sum(bool(c["strict_gate"]["pass"]) for c in synthetic),
            "invalid_cases": len(invalid),
            "invalid_rejections": sum(bool(r["rejected"]) for r in invalid),
        },
    }


def _close(a: Any, b: Any, rel: float = 1e-12, abs_: float = 1e-15) -> bool:
    return _real(a) and _real(b) and math.isclose(float(a), float(b), rel_tol=rel, abs_tol=abs_)


def check_evidence(path: Path = EVIDENCE_PATH) -> dict[str, Any]:
    """Recompute all decisions from stored raw points; never run the solver."""
    data = json.loads(path.read_text(encoding="utf-8"))
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: Any = None) -> None:
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    add("schema", data.get("schema") == SCHEMA, data.get("schema"))
    add("source_hash", data.get("source", {}).get("x05_sha256") == _sha256(X05_SOURCE))
    add("shift_contract", data.get("shift_contract", {}).get("production_order_is_sz_sy_sx") is True)
    arms = data.get("arms", {})
    expected = {
        "A_x05_3d_x05_shifts": False,
        "B_x05_3d_production_shifts": False,
        "C_solenoidal_2d_x05_shifts": False,
        "D_solenoidal_2d_production_shifts": True,
    }
    for name, strict_expected in expected.items():
        arm = arms.get(name, {})
        recomputed = audit_x05_payload({"points": arm.get("points"), "fit": arm.get("old_gate"), "pass": arm.get("old_gate", {}).get("pass")})
        add(f"{name}_old_pass", recomputed["old_gate"]["pass"] is True)
        add(f"{name}_strict_pass", recomputed["strict_gate"]["pass"] is strict_expected, recomputed["strict_gate"]["slope"])
        add(f"{name}_stored_slope", _close(arm.get("old_gate", {}).get("slope"), recomputed["old_gate"]["slope"]))
        add(f"{name}_stored_r2", _close(arm.get("old_gate", {}).get("r2"), recomputed["old_gate"]["r2"]))
    d = arms.get("D_solenoidal_2d_production_shifts", {})
    add("D_slope_band", SLOPE_BAND[0] <= d.get("old_gate", {}).get("slope", -1) <= SLOPE_BAND[1])
    add("D_doubling_near_four", all(3.9 <= x <= 4.1 for x in d.get("doubling_ratios", [])))
    add("x05_field_nonsolenoidal", arms.get("A_x05_3d_x05_shifts", {}).get("field_divergence", {}).get("continuous_max_abs_div_over_u_amp") == 1.0)
    add("control_field_solenoidal", abs(arms.get("D_solenoidal_2d_production_shifts", {}).get("field_divergence", {}).get("discrete_max_abs_div_over_u_amp", 1)) <= 1e-12)

    synthetic = data.get("synthetic", [])
    syn_rows = []
    for case in synthetic:
        pts = case.get("points")
        old, strict = old_gate(pts), strict_gate(pts)
        syn_rows.append((case.get("exponent"), old, strict))
        add(f"synthetic_{case.get('exponent')}_old", old["pass"] is True)
        add(f"synthetic_{case.get('exponent')}_strict", strict["pass"] is (case.get("exponent") == 1.0))
    add("synthetic_false_passes", sum(old["pass"] and exponent != 1.0 for exponent, old, _ in syn_rows) == 4)

    invalid = data.get("invalid_matrix", [])
    add("invalid_count", len(invalid) >= 20, len(invalid))
    add("invalid_all_rejected", all(row.get("rejected") is True and row.get("strict_gate", {}).get("pass") is False for row in invalid))
    summary = data.get("summary", {})
    add("summary_old_passes", summary.get("old_gate_passes") == 4)
    add("summary_strict_passes", summary.get("strict_gate_passes") == 1)
    add("summary_invalid_rejections", summary.get("invalid_rejections") == len(invalid))
    return {"pass": all(c["pass"] for c in checks), "checks": checks, "n_checks": len(checks)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reproduce", action="store_true", help="run the four local micro arms and rewrite evidence")
    parser.add_argument("--check", action="store_true", help="recompute gates from committed evidence only")
    args = parser.parse_args()
    if args.reproduce:
        evidence = build_evidence()
        EVIDENCE_PATH.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"written": str(EVIDENCE_PATH.relative_to(ROOT)), "summary": evidence["summary"]}, ensure_ascii=False))
        return 0
    result = check_evidence()
    print(json.dumps({"pass": result["pass"], "n_checks": result["n_checks"], "failed": [c["name"] for c in result["checks"] if not c["pass"]]}, ensure_ascii=False))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
