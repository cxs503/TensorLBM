#!/usr/bin/env python3
"""X358 audit: zero-shared independent recompute of the fail-closed stationarity
gate (protocol section 4) on the four LBM-SUBOFF-BENCH solver_runs force
histories, and verification of X124's key archived-audit numbers.

Read-only on the archive; pure numpy; no solver steps; no remote jobs.
Outputs docs/suboff_accuracy/X358_archive_stationarity_audit.json (zero hand-copy).
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
RUNS_DIR = os.path.join(REPO, "benchmarks", "LBM-SUBOFF-BENCH", "solver_runs")
OUT = os.path.join(REPO, "docs", "suboff_accuracy",
                   "X358_archive_stationarity_audit.json")

# X124's published claims for the four benchmark runs (to be verified).
X124_NONPOSITIVE = {"S0-A1": 260, "S0-A3": 231, "S0-A5": 134, "S0-A1-G0": 300}
X124_ELIGIBLE = 0  # X124: 0/28 eligible archived C_T (=> 0/4 for these)

RUNS = ["S0-A1", "S0-A3", "S0-A5", "S0-A1-G0"]


def streamwise_len(shape_zyx):
    # suboff hull aligned to the longest axis (streamwise).
    return max(shape_zyx)


def ci95_block_pct(vals, nblocks=8):
    """95% CI half-width of the mean, block-averaged, as % of the mean.
    Returns (ci95_pct, nblocks_used) or (None, 0) if not enough blocks."""
    n = len(vals)
    if n < nblocks * 2:
        return None, 0
    bs = n // nblocks
    blocks = [sum(vals[i * bs:(i + 1) * bs]) / bs for i in range(nblocks)]
    m = sum(blocks) / nblocks
    if m == 0:
        return None, nblocks
    var = sum((b - m) ** 2 for b in blocks) / (nblocks - 1)
    se = (var ** 0.5) / (nblocks ** 0.5)
    # t(0.975, df=7) ~ 2.365
    return (2.365 * se / abs(m)) * 100.0, nblocks


def lin_slope_pct_per_step(vals):
    n = len(vals)
    if n < 3:
        return None
    xs = list(range(n))
    mx = sum(xs) / n
    my = sum(vals) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, vals))
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return None
    slope = num / den
    if my == 0:
        return None
    return (slope * n / abs(my)) * 100.0  # slope x window length, in % of mean


def audit_run(name):
    p = os.path.join(RUNS_DIR, name + ".json")
    d = json.load(open(p))
    c = d["configuration"]
    series = d["ct_time_series"]
    steps = [r["step"] for r in series]
    ct = [r["ct_wall_total"] for r in series]
    n = len(ct)
    n_nonpos = sum(1 for v in ct if v <= 0)
    cv = [r.get("ct_cv") for r in series]
    n_cv_neg = sum(1 for v in cv if v is not None and v < 0)
    u_in = c.get("lattice_speed")
    sw = streamwise_len(c["shape_zyx"])
    ftt = sw / u_in if u_in else None
    total_ftt = n / ftt if ftt else None
    warmup_steps = c.get("warmup_steps", 0)
    warmup_ftt = warmup_steps / ftt if ftt else None
    ramp = c.get("ramp_steps", 0)

    # Sampling window: after warmup (config) ; also report after-ramp window.
    w0 = max(warmup_steps, 0)
    win = ct[w0:]
    half = len(win) // 2
    m1 = sum(win[:half]) / half if half else None
    m2 = sum(win[half:]) / (len(win) - half) if (len(win) - half) else None
    half_diff_pct = None
    if m1 is not None and m2 is not None and m1 != 0:
        half_diff_pct = (m2 - m1) / abs(m1) * 100.0
    trend_pct = lin_slope_pct_per_step(win)
    ci95, nb = ci95_block_pct(win)

    # Fail-closed gate (protocol section 4).
    pre_warmup_ok = (warmup_ftt is not None and warmup_ftt >= 2.0)
    pre_window_ok = (len(win) >= 0.2 * n)
    gate_half = (half_diff_pct is not None and abs(half_diff_pct) <= 2.0)
    gate_trend = (trend_pct is not None and abs(trend_pct) <= 1.0)
    gate_ci = (ci95 is not None and ci95 <= 1.0 and nb >= 8)
    eligible = bool(pre_warmup_ok and pre_window_ok and gate_half
                    and gate_trend and gate_ci)

    # Extra-steps estimate (linear trend extrapolation) if nonstationary.
    # Degenerate (null) when the window is in the initial-transient regime
    # (|trend| so large that linear decay-to-2% needs <= current window):
    # extending the same trajectory is not a valid salvage path.
    extra_steps = None
    extra_steps_note = None
    if (not eligible) and trend_pct is not None and abs(trend_pct) > 1e-9:
        scale = 2.0 / abs(trend_pct)
        if scale - 1.0 <= 0.0:
            extra_steps_note = ("degenerate: window in initial-transient regime; "
                                "linear decay-to-2pct needs <= current window, "
                                "extending same trajectory is not a valid salvage")
        else:
            extra_steps = int(round(len(win) * (scale - 1.0)))
    # Minimum steps to satisfy the warmup>=2FTT precondition (from step 0).
    min_warmup_steps = int(round(2.0 * ftt)) if ftt else None

    return {
        "run": name,
        "n_steps": n,
        "n_nonpositive_ct_total": n_nonpos,
        "n_negative_ct_cv_component": n_cv_neg,
        "x124_n_nonpositive": X124_NONPOSITIVE.get(name),
        "x124_matches_total": (n_nonpos == X124_NONPOSITIVE.get(name)),
        "x124_matches_ct_cv_component": (n_cv_neg == X124_NONPOSITIVE.get(name)),
        "u_in": u_in,
        "streamwise_cells": sw,
        "ftt_steps": ftt,
        "total_flow_passes": total_ftt,
        "warmup_steps": warmup_steps,
        "warmup_ftt": warmup_ftt,
        "ramp_steps": ramp,
        "pre_warmup_ge2ftt": pre_warmup_ok,
        "pre_window_ge20pct": pre_window_ok,
        "half_window_diff_pct": half_diff_pct,
        "gate_half_le2pct": gate_half,
        "trend_pct": trend_pct,
        "gate_trend_le1pct": gate_trend,
        "ci95_pct": ci95,
        "ci95_blocks": nb,
        "gate_ci_le1pct": gate_ci,
        "eligible_stationary": eligible,
        "verdict": ("stationary" if eligible
                    else ("insufficient_data" if not pre_warmup_ok
                          else "nonstationary")),
        "extra_steps_estimate": extra_steps,
        "extra_steps_note": extra_steps_note,
        "min_warmup_steps_for_2ftt": min_warmup_steps,
        "C_T": (sum(win) / len(win) if eligible else None),
        "ct_normalization": "ct_wall_total as archived (total wall force)",
    }


def main():
    rows = [audit_run(r) for r in RUNS]
    n_eligible = sum(1 for r in rows if r["eligible_stationary"])
    out = {
        "lane": "X358",
        "kind": "audit",
        "target": "X124",
        "scope": "four LBM-SUBOFF-BENCH solver_runs force histories",
        "gate": "protocol section 4 fail-closed (warmup>=2FTT, window>=20%, "
                "half-diff<=2%, trend<=1%, CI95<=1% with >=8 blocks)",
        "rows": rows,
        "n_eligible": n_eligible,
        "x124_eligible_claim": X124_ELIGIBLE,
        "eligible_match": (n_eligible == X124_ELIGIBLE),
        "x124_matches_total_all": all(r["x124_matches_total"] for r in rows),
        "x124_matches_ct_cv_component_all": all(r["x124_matches_ct_cv_component"] for r in rows),
        "checks_not_run": [
            "flow-solver execution", "remote compute",
            "AFF-1 experimental accuracy comparison",
            "X124 sail/AMR/Re1000 run units (not in this repo archive)",
        ],
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1)
    print(json.dumps([{
        "run": r["run"], "n": r["n_steps"],
        "nonpos_total": r["n_nonpositive_ct_total"],
        "neg_ct_cv": r["n_negative_ct_cv_component"],
        "x124_nonpos": r["x124_n_nonpositive"],
        "match_total": r["x124_matches_total"],
        "match_ct_cv": r["x124_matches_ct_cv_component"],
        "ftt": round(r["ftt_steps"], 2),
        "total_ftt": round(r["total_flow_passes"], 4),
        "warmup_ftt": r["warmup_ftt"],
        "verdict": r["verdict"],
        "eligible": r["eligible_stationary"],
        "half_diff_pct": r["half_window_diff_pct"],
        "trend_pct": r["trend_pct"],
        "ci95_pct": r["ci95_pct"],
        "extra_steps": r["extra_steps_estimate"],
        "extra_note": r["extra_steps_note"],
        "min_warmup_2ftt": r["min_warmup_steps_for_2ftt"],
    } for r in rows], ensure_ascii=False, indent=1))
    print("n_eligible", n_eligible, "eligible_match", out["eligible_match"],
          "x124_matches_total_all", out["x124_matches_total_all"],
          "x124_matches_ct_cv_component_all", out["x124_matches_ct_cv_component_all"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
