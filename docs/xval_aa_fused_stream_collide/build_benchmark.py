#!/usr/bin/env python3
"""Build the machine-adjudicable benchmark bundle for
``XVAL-LBM-AA-PATTERN-FUSED-STREAM-COLLIDE`` from ``result.json``.

Writes ``benchmark.json`` (ref vs got, per-row gate) next to the result file.
The numbers are read from ``result.json`` -- nothing is re-derived here, so a
stale or edited result cannot pass by accident (the same lock as ``verify.py``).
"""

from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
GATE = 0.15


def main() -> int:
    res = json.loads((HERE / "result.json").read_text())
    rows: list[dict] = []

    def add(metric: str, ref: float, got: float, source: str, tol: float = GATE,
            unit: str = "rel") -> None:
        abs_err = abs(got - ref)
        rel_err = abs_err / abs(ref) if ref else float("nan")
        rows.append({
            "metric": metric,
            "ref": ref,
            "got": got,
            "abs_error": abs_err,
            "rel_error": rel_err,
            "unit": unit,
            "tolerance_rel": tol,
            "passed": rel_err < tol,
            "source": source,
        })

    # 1. bit-identity (fused == separate, periodic, non-uniform)
    bi = res["bit_identity"]
    add("bit_identity_max_abs_diff_200steps", 0.0, bi["max_abs_diff_200steps"],
        "aa_fused_stream_collide vs separate_stream_collide, 200 steps, float64",
        tol=0.0, unit="abs")

    # 2. Taylor-Green (closed-form decay)
    for row in res["taylor_green"]:
        err = row["final_errors"]
        add(f"taylor_green_ux_lu2_NX{row['NX']}", 0.0, err["ux_lu2"],
            "closed-form TG mode (Kruger ch.13), fused kernel", tol=GATE, unit="abs")
        add(f"taylor_green_uy_lu2_NX{row['NX']}", 0.0, err["uy_lu2"],
            "closed-form TG mode (Kruger ch.13), fused kernel", tol=GATE, unit="abs")

    # 3. Couette (exact linear profile)
    for row in res["couette"]:
        add(f"couette_rel_err_max_L{row['L']}", 0.0, row["rel_err_max"],
            "exact linear Couette profile, fused+bounce-back", tol=0.01, unit="abs")

    # 4. Poiseuille (analytic u_max)
    for row in res["poiseuille"]:
        add(f"poiseuille_u_max_rel_err_n{row['n_fluid']}", 0.0, row["u_max_rel_err"],
            "analytic u_max = g H^2/(8 nu), fused+Guo force", tol=GATE, unit="abs")

    # 5. Cavity (Ghia 1982 Re=100)
    for row in res["cavity"]:
        add(f"cavity_L2_u_full_L{row['L']}", 0.0, row["L2_u_full"],
            "Ghia et al. 1982 Re=100 u-profile, fused+simple bounce-back",
            tol=GATE, unit="abs")
        add(f"cavity_L2_v_full_L{row['L']}", 0.0, row["L2_v_full"],
            "Ghia et al. 1982 Re=100 v-profile, fused+simple bounce-back",
            tol=GATE, unit="abs")

    bundle = {
        "anchor": res["anchor"],
        "gate": GATE,
        "rows": rows,
        "overall_gate_15pct": res["overall_gate_15pct"],
        "repro_cmd": "python docs/xval_aa_fused_stream_collide/run_validation.py",
        "verify_cmd": "python docs/xval_aa_fused_stream_collide/verify.py",
    }
    (HERE / "benchmark.json").write_text(json.dumps(bundle, indent=2))
    print(f"wrote {HERE / 'benchmark.json'} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
