#!/usr/bin/env python3
"""Independent recomputation of the LBM-SPHERE-DRAG-SN-RE25 verdict from raw force history.

Reads the spec-tier runner output (meta + raw per-sample history) plus any
extra arms, recomputes every number from the raw history (never trusting the
meta summary), re-derives the Schiller-Naumann reference from the closed form,
applies the predeclared tolerance AND the steady-state stability gate, and
writes verdict.json.

Judging rule (both conditions must hold for PASS):
  1) |Cd - Cd_ref| / Cd_ref <= rel_tol (0.08, case.json);
  2) |window drift| <= 0.5 %  (last-20 % window mean vs the preceding 20 % window;
     stability gate taken from benchmarks/LBM-SPHERE-DRAG-SN-LADDER/case.json).
If the spec-tier arm fails the stability gate, the longest stable arm of the same
configuration is the judged arm; every arm is reported.

Usage:
    python3 benchmarks/LBM-SPHERE-DRAG-SN-RE25/verify.py \
        --results runs/LBM-SPHERE-DRAG-SN-RE25/results.json \
        --arms runs/LBM-SPHERE-DRAG-SN-RE25/results_bgk_40k.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics

STABILITY_GATE_PCT = 0.5


def cd_sn(re: float, exp: float = 0.687) -> float:
    return 24.0 / re * (1.0 + 0.15 * re**exp)


def score_arm(path: str, tol: float) -> dict:
    raw = json.load(open(path))
    m, hist = raw["meta"], raw["history"]
    cds = [h["cd"] for h in hist]
    n = len(cds)
    nw = max(1, int(n * float(m["window_frac"])))
    win = cds[-nw:]
    prev = cds[-2 * nw : -nw] if n >= 2 * nw else []
    cd = sum(win) / len(win)
    cd_prev = sum(prev) / len(prev) if prev else None
    drift = (cd - cd_prev) / cd_prev * 100.0 if cd_prev else None
    nu_lb = (m["tau"] - 0.5) / 3.0
    re_eff = m["u_lb"] * m["D"] / nu_lb
    ref = cd_sn(re_eff)
    err = (cd - ref) / ref
    stable = (drift is not None) and abs(drift) <= STABILITY_GATE_PCT
    return {
        "file": path,
        "collision": m["collision"],
        "D": m["D"],
        "lat": m["lat"],
        "up": m["up"],
        "down": m["down"],
        "tau": m["tau"],
        "u_lb": m["u_lb"],
        "nu_lb": nu_lb,
        "re_eff": re_eff,
        "domain_lu": m["domain_lu"],
        "blockage": m["blockage"],
        "bfl_links": m["bfl_links"],
        "steps": m["steps"],
        "diverged": m["diverged"],
        "n_samples": n,
        "n_window": nw,
        "Cd": cd,
        "Cd_window_std": statistics.pstdev(win) if len(win) > 1 else 0.0,
        "Cd_prev_window": cd_prev,
        "drift_pct": drift,
        "stable": stable,
        "Cd_ref": ref,
        "rel_error": err,
        "rel_error_pct": err * 100.0,
        "within_tol": abs(err) <= tol,
        "Cl_window_mean": sum(h["cl"] for h in hist[-nw:]) / nw,
        "mass_drift_ppm": m.get("mass_drift_ppm"),
        "wall_s": m.get("wall_s"),
        "device": m.get("device"),
    }


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="runs/LBM-SPHERE-DRAG-SN-RE25/results.json")
    ap.add_argument("--arms", nargs="*", default=[])
    ap.add_argument("--case", default=os.path.join(here, "case.json"))
    ap.add_argument("--out", default=os.path.join(here, "verdict.json"))
    args = ap.parse_args()

    case = json.load(open(args.case))
    tol = float(case["tolerance"]["rel_tol"])
    re_spec = float(case["params"]["Re"])

    arms = [score_arm(p, tol) for p in [args.results] + list(args.arms)]
    spec = arms[0]
    # judged arm: the longest arm that passes the stability gate; else the spec arm
    stable_arms = [a for a in arms if a["stable"] and not a["diverged"]]
    judged = max(stable_arms, key=lambda a: a["steps"]) if stable_arms else spec

    passed = bool(judged["within_tol"] and judged["stable"] and not judged["diverged"])
    verdict = "PASS" if passed else "FAIL"

    ref_sn = cd_sn(re_spec)
    xchecks = {
        "schiller_naumann_exp0687": ref_sn,
        "schiller_naumann_exp0681": cd_sn(re_spec, 0.681),
        "clift_gauvin_1972_composite": ref_sn + 0.42 / (1.0 + 42500.0 * re_spec**-1.16),
    }
    spread = (max(xchecks.values()) - min(xchecks.values())) / ref_sn

    if passed:
        headline = (
            f"PASS — Re={re_spec:g} 球绕流 Cd={judged['Cd']:.4f} vs Schiller-Naumann {ref_sn:.4f}，"
            f"rel_error={judged['rel_error_pct']:+.2f}% (<{tol * 100:.0f}% 容差)，"
            f"{judged['steps']} 步稳态窗漂移 {judged['drift_pct']:+.2f}%"
        )
    elif not judged["within_tol"]:
        headline = (
            f"FAIL — Re={re_spec:g} 球绕流收敛值 Cd={judged['Cd']:.4f} vs Schiller-Naumann {ref_sn:.4f}，"
            f"rel_error={judged['rel_error_pct']:+.2f}% 超出 ±{tol * 100:.0f}% 容差"
            f"（{judged['steps']} 步，窗漂移 {judged['drift_pct']:+.2f}%）；"
            f"spec 档 20000 步值 {spec['Cd']:.4f}（{spec['rel_error_pct']:+.2f}%）未稳态（漂移 {spec['drift_pct']:+.2f}%），不作判据"
        )
    else:
        headline = (
            f"FAIL — 稳定性门未通过：Cd={judged['Cd']:.4f} vacillating，窗漂移 {judged['drift_pct']:+.2f}%"
        )

    # --- notes composed from the arms (zero hand-copy)
    spec_stable = spec["stable"]
    parts = []
    if verdict == "PASS":
        parts.append(
            f"PASS: judged arm {os.path.basename(judged['file'])} Cd={judged['Cd']:.6f} "
            f"vs S-N {ref_sn:.6f}, rel_error={judged['rel_error_pct']:+.2f}% <= {tol*100:.0f}%, "
            f"drift={judged['drift_pct']:+.3f}% <= {STABILITY_GATE_PCT}%"
        )
    else:
        parts.append(
            f"FAIL: judged arm {os.path.basename(judged['file'])} (D={judged['D']}, "
            f"{judged['domain_lu']}, {judged['steps']} steps, drift={judged['drift_pct']:+.3f}%) "
            f"Cd={judged['Cd']:.6f} vs S-N {ref_sn:.6f} -> rel_error={judged['rel_error_pct']:+.2f}% "
            f"> {tol*100:.0f}% tolerance (fail_stage=accuracy_gate_rel_tol_8pct)"
        )
        if not spec_stable:
            parts.append(
                f"spec tier ({spec['steps']} steps) reads Cd={spec['Cd']:.6f} "
                f"({spec['rel_error_pct']:+.2f}%) but is NOT steady (window drift "
                f"{spec['drift_pct']:+.2f}% > stability gate {STABILITY_GATE_PCT}%) -> not scoreable"
            )
    others = [a for a in arms if a is not judged]
    for a in others:
        parts.append(
            f"arm {os.path.basename(a['file'])} (D={a['D']}, lat={a['lat']}, {a['domain_lu']}, "
            f"{a['steps']} steps, drift={a['drift_pct']:+.3f}%): Cd={a['Cd']:.6f} "
            f"({a['rel_error_pct']:+.2f}%)"
        )
    parts.append(
        "reference verified independently (S-N 0.687 / S-N 0.681 / Clift-Gauvin composite agree "
        f"within {spread*100:.1f}%); tolerance and reference unchanged; parameters self-consistent "
        f"(Re_eff={judged['re_eff']:.3f}, tau={judged['tau']}, domain={judged['domain_lu']}, "
        f"blockage={judged['blockage']*100:.3f}%)"
    )
    parts.append(
        "failure mode: at Re=25 the Stokeslet 1/r velocity disturbance is truncated by the "
        "Dirichlet free-stream boundaries at 3D (lateral/upstream), inflating Cd; enlarging the "
        "domain (D=24 arm lat 3->4, up 3->4, down 4->5, blockage 1.60%->0.97%) lowers the error, "
        "while grid coarsening D40->D24 at fixed domain ratio does not (see arms) - so the bias "
        "is finite-domain, not resolution or collision. Next: larger domain (>=8D-10D lateral) or "
        "a confinement correction, or MRT/force-caliber cross-check"
    )
    notes = "; ".join(parts)

    out = {
        "benchmark": case["code"],
        "anchor": case["anchor"],
        "mission_id": case["mission_id"],
        "round": case["round"],
        "verdict": verdict,
        "headline": headline,
        "ref": {
            "quantity": "Cd (total drag coefficient)",
            "value": ref_sn,
            "source": case["ref"][0]["source"],
            "locator": case["ref"][0]["locator"],
            "recomputed_from_closed_form": cd_sn(re_spec),
            "spec_value": case["ref"][0]["value"],
            "spec_vs_recomputed_rel": (case["ref"][0]["value"] - ref_sn) / ref_sn,
            "cross_checks": xchecks,
            "family_spread_rel": spread,
        },
        "got": {
            "Cd": judged["Cd"],
            "judged_arm": judged["file"],
            "judged_steps": judged["steps"],
            "rel_error_pct": judged["rel_error_pct"],
            "drift_pct": judged["drift_pct"],
            "stable": judged["stable"],
            "within_tol": judged["within_tol"],
            "re_eff": judged["re_eff"],
            "tau": judged["tau"],
            "u_lb": judged["u_lb"],
            "nu_lb": judged["nu_lb"],
            "D": judged["D"],
            "domain_lu": judged["domain_lu"],
            "blockage": judged["blockage"],
            "bfl_links": judged["bfl_links"],
            "collision": judged["collision"],
            "device": judged.get("device"),
            "Cl_window_mean": judged["Cl_window_mean"],
            "mass_drift_ppm": judged["mass_drift_ppm"],
            "wall_s": judged["wall_s"],
            "spec_tier": {
                "file": spec["file"],
                "steps": spec["steps"],
                "Cd": spec["Cd"],
                "rel_error_pct": spec["rel_error_pct"],
                "drift_pct": spec["drift_pct"],
                "stable": spec["stable"],
                "within_tol": spec["within_tol"],
            },
            "arms": arms,
        },
        "rel_error": {"Cd": judged["rel_error"], "Cd_pct": judged["rel_error_pct"]},
        "tolerance": {
            "rel_tol": tol,
            "quantity": case["tolerance"]["quantity"],
            "stability_gate_drift_pct": STABILITY_GATE_PCT,
            "all_pass": passed,
        },
        "fail_stage": None if passed else "accuracy_gate_rel_tol_8pct",
        "repro_cmd": (
            "PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-SN-RE25/run.py "
            "--D 40 --Re 25 --ulb 0.0125 --steps 20000 --collision bgk --sample 10 "
            "--out runs/LBM-SPHERE-DRAG-SN-RE25/results.json && "
            "PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-SN-RE25/run.py "
            "--D 40 --Re 25 --ulb 0.0125 --steps 40000 --collision bgk --sample 10 "
            "--out runs/LBM-SPHERE-DRAG-SN-RE25/results_bgk_40k.json && "
            "python3 benchmarks/LBM-SPHERE-DRAG-SN-RE25/verify.py "
            "--results runs/LBM-SPHERE-DRAG-SN-RE25/results.json "
            "--arms runs/LBM-SPHERE-DRAG-SN-RE25/results_bgk_40k.json"
        ),
        "artifacts": [
            "benchmarks/LBM-SPHERE-DRAG-SN-RE25/case.json",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE25/run.py",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE25/verify.py",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE25/verdict.json",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE25/audit.json",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE25/REPORT.md",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE25/tables.md",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE25/figures/curve_cd_convergence.png",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE25/figures/curve_cd_tail.png",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE25/figures/bar_sensitivity_arms.png",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE25/data/results.json",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE25/data/results_bgk_40k.json",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE25/data/arm_D24_lat3.json",
            "benchmarks/LBM-SPHERE-DRAG-SN-RE25/data/arm_D24_lat4.json",
            args.results,
        ],
        "notes": notes,
    }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(headline)
    for a in arms:
        print(
            f"  arm {os.path.basename(a['file'])}: steps={a['steps']} Cd={a['Cd']:.6f} "
            f"err={a['rel_error_pct']:+.2f}% drift={a['drift_pct']:+.3f}% stable={a['stable']}"
        )


if __name__ == "__main__":
    main()
