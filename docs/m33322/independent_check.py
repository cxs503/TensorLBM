#!/usr/bin/env python3
"""Independent NumPy re-check of the m33322 cavity benchmark JSON artifacts.

This deliberately does not import the benchmark runner or TensorLBM.  It
reconstructs the recipe wall-plane coordinates from the grid size, masks
solid nodes, interpolates onto Ghia stations, and compares the recomputed
metrics with those stored by the runner.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "benchmarks" / "LBM-CAVITY-RE1000-GHIA" / "case.json"


def check(result_path: Path, ref: dict) -> dict:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    n = int(result["nx"])
    # profiles.npz stores full-precision arrays; result.json intentionally
    # rounds the printed centre-lines to six decimals.
    with np.load(result_path.parent / "profiles.npz") as profiles:
        u = np.asarray(profiles["u_cl"], dtype=float)
        v = np.asarray(profiles["v_cl"], dtype=float)
    u[0] = 0.0
    v[0] = v[-1] = 0.0
    y = (np.arange(n) - 0.5) / (n - 1.5)
    x = (np.arange(n) - 0.5) / (n - 2.0)
    ui = np.interp(ref["u_y"], y, u)
    vi = np.interp(ref["v_x"], x, v)
    ru = np.asarray(ref["u_centreline"])
    rv = np.asarray(ref["v_centreline"])
    got = {
        "u_mid": float(np.interp(0.5, y, u)),
        "v_mid": float(np.interp(0.5, x, v)),
        "rmse_u": float(np.sqrt(np.mean((ui - ru) ** 2))),
        "rmse_v": float(np.sqrt(np.mean((vi - rv) ** 2))),
        "max_abs_dev_pct": 100.0 * float(max(np.max(np.abs(ui - ru)), np.max(np.abs(vi - rv)))),
    }
    delta = {key: abs(got[key] - float(result[key])) for key in got}
    gates = {
        "u_mid_abs_lt_0.01": abs(got["u_mid"] - ref["u_mid"]) < 0.01,
        "v_mid_abs_lt_0.01": abs(got["v_mid"] - ref["v_mid"]) < 0.01,
        "rmse_u_lt_0.05": got["rmse_u"] < 0.05,
        "max_abs_dev_lt_5pct": got["max_abs_dev_pct"] < 5.0,
        "steady_state": bool(result["converged"] and result["last_resid"] < 1e-4),
        "matches_runner": max(delta.values()) < 1e-12,
    }
    return {
        "artifact": str(result_path.relative_to(ROOT)),
        "got": got,
        "runner_delta": delta,
        "gates": gates,
        "pass": all(gates.values()),
    }


def main() -> None:
    ref = json.loads(CASE.read_text(encoding="utf-8"))["ref"]
    paths = [
        ROOT / "docs/m33322/evidence/nx65/result.json",
        ROOT / "docs/m33322/evidence/nx129/result.json",
    ]
    report = {"mission_id": 33322, "checks": [check(path, ref) for path in paths]}
    report["verdict"] = "PASS" if all(item["pass"] for item in report["checks"]) else "FAIL"
    out = ROOT / "docs/m33322/evidence/independent_check.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
