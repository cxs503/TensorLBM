"""Analyze the R4 (mission 30608) D=24/16k-step run and write r4_summary.json.

Computes the gate observables from the run.py output JSON:
  * cd_mean / cd_prev / drift_pct / cd_std  (last-20% window)
  * rel_err vs Schiller-Naumann 0.4383
  * in_gate (8% window)
  * steady_criterion_met (|drift| < 0.1% and not diverged)
  * t_shed (shedding period via peak-to-peak on the cd signal)
  * n_shedding_periods_after_dev
"""

from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_PATH = os.path.join(HERE, "evidence", "r4_D24_16k.json")
OUT_PATH = os.path.join(HERE, "evidence", "r4_summary.json")

REL_TOL = 0.08


def cd_ref(re: float) -> float:
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def estimate_shedding_period(steps: list[int], cds: list[float]) -> float | None:
    """Peak-to-peak shedding period from the cd signal (simple local maxima)."""
    if len(cds) < 10:
        return None
    # Find local maxima (peaks) in the cd signal
    peaks = []
    for i in range(1, len(cds) - 1):
        if cds[i] > cds[i - 1] and cds[i] >= cds[i + 1]:
            peaks.append(steps[i])
    if len(peaks) < 2:
        return None
    # Median peak-to-peak interval
    intervals = [peaks[i + 1] - peaks[i] for i in range(len(peaks) - 1)]
    intervals.sort()
    return float(intervals[len(intervals) // 2])


def main():
    with open(RUN_PATH) as fh:
        result = json.load(fh)
    m = result["meta"]
    hist = result["history"]

    cd_ref_val = cd_ref(m["re_eff"])
    lo = cd_ref_val * (1 - REL_TOL)
    hi = cd_ref_val * (1 + REL_TOL)

    cd_mean = m["cd_mean"]
    cd_prev = m["cd_prev"]
    drift_pct = m["drift_pct"]
    cd_std = m["cd_std"]
    rel_err = (cd_mean - cd_ref_val) / cd_ref_val
    in_gate = bool(lo <= cd_mean <= hi)
    steady = bool(abs(drift_pct) < 0.1 and not m.get("diverged", False))

    steps = [h["step"] for h in hist]
    cds = [h["cd"] for h in hist]
    t_shed = estimate_shedding_period(steps, cds)

    # Wake development ~ 1 shedding period; count periods after that
    if t_shed and t_shed > 0:
        total_periods = m["steps"] / t_shed
        n_periods_after_dev = max(0.0, total_periods - 1.0)
    else:
        total_periods = float("nan")
        n_periods_after_dev = float("nan")

    summary = {
        "run_path": RUN_PATH,
        "diverged": m.get("diverged", False),
        "steps": m["steps"],
        "D": m["D"],
        "domain_lu": m["domain_lu"],
        "tau": m["tau"],
        "u_lb": m["u_lb"],
        "re_eff": m["re_eff"],
        "cd_ref": cd_ref_val,
        "cd_mean": cd_mean,
        "cd_prev": cd_prev,
        "drift_pct": drift_pct,
        "cd_std": cd_std,
        "rel_err": rel_err,
        "rel_err_pct": rel_err * 100.0,
        "gate_window": [lo, hi],
        "in_gate": in_gate,
        "steady_criterion_met": steady,
        "t_shed_steps": t_shed,
        "n_shedding_periods_after_dev": n_periods_after_dev,
        "wall_s": m.get("wall_s"),
        "mass_drift_ppm": m.get("mass_drift_ppm"),
        "window_steps": m.get("window_steps"),
        "verdict": "PASS" if in_gate else "FAIL",
    }
    with open(OUT_PATH, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    print("written", OUT_PATH)


if __name__ == "__main__":
    main()
