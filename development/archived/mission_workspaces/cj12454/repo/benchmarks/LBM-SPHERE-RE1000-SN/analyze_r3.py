"""R3 (mission 30560) analysis for LBM-SPHERE-RE1000-SN.

Loads the fresh D=24/3k run output, computes the judgment observable
(time-averaged C_D over the last-20% sample window), compares against the
Schiller-Naumann reference (recomputed in-environment), and emits a machine
summary.  Zero hand-transcription: every number is read from the run JSON.
"""

from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def sn(re: float) -> float:
    """Schiller-Naumann sphere drag correlation (evaluated, not transcribed)."""
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def main() -> None:
    run_path = (
        sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "evidence", "r3_D24_3k.json")
    )
    with open(run_path) as fh:
        d = json.load(fh)
    m = d["meta"]
    hist = d["history"]

    cd_ref = sn(1000.0)  # reference, recomputed in-environment
    lo, hi = cd_ref * 0.92, cd_ref * 1.08

    # last-20% window (same convention as run.py)
    n_win = max(1, len(hist) // 5)
    win = hist[-n_win:]
    cd_mean = sum(h["cd"] for h in win) / len(win)
    prev = hist[-2 * n_win : -n_win]
    cd_prev = sum(h["cd"] for h in prev) / len(prev) if len(prev) else float("nan")
    drift_pct = (cd_mean - cd_prev) / cd_prev * 100.0 if cd_prev else float("nan")
    cd_std = math.sqrt(sum((h["cd"] - cd_mean) ** 2 for h in win) / len(win))
    rel_err = (cd_mean - cd_ref) / cd_ref
    in_gate = (lo <= cd_mean <= hi) and (not m.get("diverged", False))

    # shedding-period bookkeeping (README convention T_shed = 5D/u_lb)
    t_shed = 5.0 * m["D"] / m["u_lb"]
    n_periods = (m["steps"] - t_shed) / t_shed if m["steps"] > t_shed else 0.0

    summary = {
        "run_path": run_path,
        "diverged": m.get("diverged", False),
        "steps": m["steps"],
        "D": m["D"],
        "domain_lu": m["domain_lu"],
        "tau": m["tau"],
        "u_lb": m["u_lb"],
        "re_eff": m["re_eff"],
        "cd_ref": cd_ref,
        "cd_mean": cd_mean,
        "cd_prev": cd_prev,
        "drift_pct": drift_pct,
        "cd_std": cd_std,
        "rel_err": rel_err,
        "rel_err_pct": rel_err * 100.0,
        "gate_window": [lo, hi],
        "in_gate": bool(in_gate),
        "steady_criterion_met": bool(abs(drift_pct) < 0.1 and not m.get("diverged", False)),
        "t_shed_steps": t_shed,
        "n_shedding_periods_after_dev": n_periods,
        "wall_s": m.get("wall_s"),
        "mass_drift_ppm": m.get("mass_drift_ppm"),
        "window_steps": [win[0]["step"], win[-1]["step"]] if win else None,
        "verdict": "PASS" if in_gate else "FAIL",
    }
    out = os.path.join(HERE, "evidence", "r3_summary.json")
    with open(out, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    print("written", out)


if __name__ == "__main__":
    main()
