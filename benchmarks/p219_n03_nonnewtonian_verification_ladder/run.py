#!/usr/bin/env python3
"""P219-N03 — non-Newtonian power-law verification ladder (TensorLBM).

The five-rung ladder is run end to end and the machine-checked verdict is
written to ``result.json`` / ``gates.json``:

========  ================================================================  =====
rung      what is verified                                                 gate
========  ================================================================  =====
1/2       power-law Poiseuille full-field anchor + D2Q9 LBM                C1/C2
          (``n ∈ {0.5, 0.75, 1.0, 1.25, 1.5}``)  — L2 < 2 %, Q < 2 %
3         Herschel–Bulkley plug flow ``r_c = τ_y/(ρa)``                    C3
          (plug half-width < 5 %)
4         apparent-viscocity self-consistency ``τ = ν_app·γ̇`` vs ``G|y|``  C4
          (< 1 %)
5         grid convergence (2nd order in the asymptotic range)             C5
========  ================================================================  =====

Usage
-----
    PYTHONPATH=src python benchmarks/p219_n03_nonnewtonian_verification_ladder/run.py

The production grids are h = 32 (profile), h = 48 (plug), h = 64 (viscosity)
and [16, 32, 64] (convergence); the whole study runs in a few minutes on one
core.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

from tensorlbm.nonnewtonian_verification_ladder import (  # noqa: E402
    run_verification_ladder,
)

OUT = Path(__file__).resolve().parent


def _f(obj):
    """Recursively convert tensors/floats to JSON-friendly Python types."""
    if isinstance(obj, dict):
        return {k: _f(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_f(v) for v in obj]
    if torch.is_tensor(obj):
        if obj.numel() == 1:
            return float(obj)
        return [_f(v) for v in obj.tolist()]
    if isinstance(obj, bool) or obj is None:
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return float(obj)
    return obj


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--fast",
        action="store_true",
        help="shrink every grid (h = 16/24/32, [16, 32]) for a quick check",
    )
    args = ap.parse_args(argv)

    torch.set_num_threads(4)
    t0 = time.time()
    if args.fast:
        res = run_verification_ladder(
            h_profile=16,
            h_plug=48,
            h_viscosity=48,
            h_convergence=(16, 32),
            n_steps=10_000,
        )
    else:
        res = run_verification_ladder(
            h_profile=32,
            h_plug=48,
            h_viscosity=64,
            h_convergence=(16, 32, 64),
            n_steps=20_000,
        )
    elapsed = time.time() - t0

    # ---- result.json -----------------------------------------------------
    def _strip(obj):
        """Drop non-JSON-serialisable solver internals from the rung results."""
        if isinstance(obj, dict):
            return {k: _strip(v) for k, v in obj.items() if k not in ("closure", "out", "ref")}
        if isinstance(obj, (list, tuple)):
            return [_strip(v) for v in obj]
        return obj

    result = {
        "case": "p219_n03_nonnewtonian_verification_ladder",
        "node": "P219-N03",
        "title": "Non-Newtonian power-law verification ladder: Poiseuille full-field "
        "anchor + Herschel-Bulkley plug + apparent-viscosity self-consistency",
        "mode": "fast" if args.fast else "production",
        "verdict": res["verdict"],
        "criteria": _f(res["criteria"]),
        "summary": res["summary"],
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "elapsed_s": elapsed,
        "rungs": _f(_strip(res["rungs"])),
    }
    (OUT / "result.json").write_text(json.dumps(result, indent=2))

    # ---- gates.json ------------------------------------------------------
    gates = {
        "all_passed": res["verdict"] == "PASS",
        "gates": [
            {
                "id": "C1_l2_velocity",
                "description": "power-law Poiseuille velocity L2 error vs the "
                "full-field analytic anchor (n in {0.5,0.75,1.0,1.25,1.5})",
                "values": {
                    k: c["l2_vs_closed_form"]
                    for k, c in res["rungs"]["rung2_poiseuille"]["cases"].items()
                },
                "worst": res["criteria"]["C1_l2_velocity"]["worst"],
                "threshold": 0.02,
                "passed": res["criteria"]["C1_l2_velocity"]["passed"],
            },
            {
                "id": "C2_flow_rate",
                "description": "power-law Poiseuille flow-rate error vs the closed-form "
                "Q = 2n/(2n+1)(G/K)^{1/n}H^{(2n+1)/n}",
                "values": {
                    k: c["flow_rate_relative_error"]
                    for k, c in res["rungs"]["rung2_poiseuille"]["cases"].items()
                },
                "worst": res["criteria"]["C2_flow_rate"]["worst"],
                "threshold": 0.02,
                "passed": res["criteria"]["C2_flow_rate"]["passed"],
            },
            {
                "id": "C3_plug_width",
                "description": "Herschel-Bulkley plug half-width: |LBM fit r_c / (tau_y/rho a) - 1|",
                "values": {
                    "fit": res["rungs"]["rung3_hb_plug"]["plug_width_relative_error"],
                    "velocity": res["rungs"]["rung3_hb_plug"]["r_c_lbm_velocity"]
                    / res["rungs"]["rung3_hb_plug"]["r_c_ideal"]
                    - 1.0,
                    "stress": res["rungs"]["rung3_hb_plug"]["r_c_lbm_stress"]
                    / res["rungs"]["rung3_hb_plug"]["r_c_ideal"]
                    - 1.0,
                },
                "worst": res["rungs"]["rung3_hb_plug"]["plug_width_relative_error"],
                "threshold": 0.05,
                "passed": res["rungs"]["rung3_hb_plug"]["plug_width_relative_error"] < 0.05,
            },
            {
                "id": "C4_apparent_viscosity",
                "description": "apparent-viscosity self-consistency: L2 error of the stress "
                "tau = nu_app*gamma vs the driving stress G|y| (yielded region)",
                "values": {
                    k: c["stress_l2"]
                    for k, c in res["rungs"]["rung4_apparent_viscosity"]["cases"].items()
                },
                "worst": res["criteria"]["C4_apparent_viscosity"]["worst"],
                "threshold": 0.01,
                "passed": res["criteria"]["C4_apparent_viscosity"]["passed"],
            },
            {
                "id": "C5_convergence_order",
                "description": "grid-convergence order of the power-law channel L2 error",
                "values": {
                    "fitted_order": res["rungs"]["rung5_convergence"]["fitted_order"],
                    "two_grid_orders": res["rungs"]["rung5_convergence"]["observed_order_pairs"],
                    "asymptotic_range": res["rungs"]["rung5_convergence"]["asymptotic_range"],
                },
                "worst": res["rungs"]["rung5_convergence"]["fitted_order"],
                "threshold": 1.8,
                "passed": res["rungs"]["rung5_convergence"]["fitted_order"] >= 1.8,
            },
        ],
    }
    (OUT / "gates.json").write_text(json.dumps(gates, indent=2))

    print(f"verdict: {res['verdict']}  (elapsed {elapsed:.1f}s)")
    for k, v in res["summary"].items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
