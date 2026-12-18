#!/usr/bin/env python3
"""LBM-IBBB-WALLOFFSET-SWEEP — one-click reproduction entry.

Reuses the existing cross-validation harness
``benchmarks/cross_validation/linear_interpolated_bounce_back/run_xval.py``
(no re-implementation) and writes the sweep results plus the per-quantity
reference comparison outside the archived evidence tree.

Usage (from the repo root):
    PYTHONPATH=src python3 benchmarks/LBM-IBBB-WALLOFFSET-SWEEP/run.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
XVAL = REPO / "benchmarks/cross_validation/linear_interpolated_bounce_back/run_xval.py"

NS = "8,16"
DELTAS = "0.25,0.5,0.9"
ARMS = "halfway,interp"
NU = 0.1
U_MAX_TARGET = 0.02


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "outputs/ibb_walloffset_sweep",
        help="Fresh output directory (default: outputs/ibb_walloffset_sweep)",
    )
    out = parser.parse_args().out.resolve()
    if out.is_relative_to(HERE):
        parser.error("choose an output directory outside the historical case archive")
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(XVAL),
        "--ns",
        NS,
        "--deltas",
        DELTAS,
        "--arms",
        ARMS,
        "--out",
        str(out),
    ]
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=REPO)
    if r.returncode != 0:
        print(f"run_xval.py exited with {r.returncode}", file=sys.stderr)
        return r.returncode

    payload = json.loads((out / "results.json").read_text())
    cases = payload["cases"]

    # ---- per-quantity reference comparison (interp arm, N=8, delta=0.5) ----
    # ref u_max = 0.02 (by construction, g chosen so u_max = u_max_target)
    # ref Q     = g*H^3/(12*nu) = 0.10667 (continuous flux, N=8, delta=0.5)
    ref = {"u_max": U_MAX_TARGET, "Q": None}
    got = {}
    rel_error = {}
    notes = []
    for c in cases:
        if c["wall"] == "interp" and c["n_fluid"] == 8 and abs(c["delta"] - 0.5) < 1e-12:
            H = c["H"]
            g = c["g"]
            ref["Q"] = g * H**3 / (12.0 * NU)
            got["u_max"] = max(c["u"])
            got["Q"] = c["q_num"]  # discrete sum of u over fluid nodes (harness convention)
            # continuous-flux estimate of the numerical profile: trapezoid on the
            # non-uniform grid [0, y0, ..., yN-1, H] with u(0)=u(H)=0 (no slip)
            u = c["u"]
            d = c["delta"]
            q_cont = sum(u) - (1.0 - d) / 2.0 * (u[0] + u[-1])
            got["Q_cont_trap"] = q_cont
            rel_error["u_max"] = abs(got["u_max"] - ref["u_max"]) / ref["u_max"]
            rel_error["Q"] = abs(got["Q"] - ref["Q"]) / ref["Q"]
            rel_error["Q_cont_trap"] = abs(got["Q_cont_trap"] - ref["Q"]) / ref["Q"]
            # discrete sum of the EXACT profile at the same nodes (quadrature-bias floor)

            ys = [c["delta"] + j for j in range(8)]
            u_ref_nodes = [g / (2 * NU) * (H**2 / 4 - (y - H / 2) ** 2) for y in ys]
            q_ref_discrete = sum(u_ref_nodes)
            notes.append(
                f"quadrature bias: discrete sum of exact profile = {q_ref_discrete:.6f} "
                f"vs continuous ref Q = {ref['Q']:.6f} "
                f"({(q_ref_discrete - ref['Q']) / ref['Q']:+.2%})"
            )
            notes.append(
                f"interp arm l2_rel = {c['l2_rel']:.4f}, max_rel = {c['max_rel']:.4f}, "
                f"q_rel_err(vs discrete exact sum) = {c['q_rel_err']:+.4f}, "
                f"converged = {c['converged']}, steps = {c['steps']}"
            )
            break

    # primary gate: l2_rel of the interp arm at the reference config
    tol = 0.15
    l2 = None
    for c in cases:
        if c["wall"] == "interp" and c["n_fluid"] == 8 and abs(c["delta"] - 0.5) < 1e-12:
            l2 = c["l2_rel"]
    verdict = (
        "PASS"
        if (
            l2 is not None
            and l2 <= tol
            and all(v <= tol for k, v in rel_error.items() if k in ("u_max", "Q"))
        )
        else "FAIL"
    )

    comparison = {
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "tolerance": {"rel_tol": tol, "quantity": "l2_rel"},
        "l2_rel_interp_N8_d05": l2,
        "verdict": verdict,
        "notes": notes,
    }
    (out / "comparison.json").write_text(json.dumps(comparison, indent=1))
    print(json.dumps(comparison, indent=1))
    print(f"VERDICT: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
