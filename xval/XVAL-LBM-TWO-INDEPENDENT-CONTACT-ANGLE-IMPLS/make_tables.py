#!/usr/bin/env python3
"""Build the ref-vs-got markdown tables for REPORT.md from runs_r6/summary.json.

Zero hand-copied numbers: every cell is read from the committed artefact.
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUM = HERE / "runs_r6" / "summary.json"


def f(x, nd=2):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def main():
    d = json.loads(SUM.read_text())
    rows = d["rows"]
    gates = d["gates"]
    cfg = d["config"]

    out = []
    out.append("| arm | theta_ref [deg] | theta_cap [deg] | theta_circle [deg] | theta_normal [deg] | theta_med [deg] | err vs Young [%] | estimator spread [deg] | measurable |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        out.append(
            "| {arm} | {ref} | {cap} | {cir} | {nor} | {med} | {err:+.2f} | {spr} | {meas} |".format(
                arm=r["arm"], ref=f(r["theta_ref_deg"], 1), cap=f(r["theta_cap_deg"]),
                cir=f(r["theta_circle_deg"]), nor=f(r["theta_normal_deg"]),
                med=f(r["theta_med_deg"]), err=r["err_pct"],
                spr=f(r["estimator_spread_deg"]), meas=r["measurable"],
            )
        )
    out.append("")
    out.append("Production-solver arm (G7, CAC2D D2Q9 CAC/HCH, wall_phi_policy=wall_order):")
    out.append("")
    out.append("| theta_ref [deg] | psi_w = psi_wall_from_angle | theta_young(psi_w) [deg] | theta_measured [deg] | err [%] | steps |")
    out.append("|---|---|---|---|---|---|")
    for s in d.get("solver_arm", []):
        out.append(
            "| {ref} | {pw:+.5f} | {ty} | {tm} | {err:+.2f} | {st} |".format(
                ref=f(s["theta_ref_deg"], 1), pw=s["psi_wall_from_angle"],
                ty=f(s["theta_young_from_psi_wall_deg"]),
                tm=f(s.get("theta_measured_deg")),
                err=s.get("err_pct", float("nan")), st=s["inputs"]["steps"],
            )
        )
    out.append("")
    out.append("Gates (predeclared in predeclared.json):")
    out.append("")
    out.append("| gate | pass | value | threshold |")
    out.append("|---|---|---|---|")
    for k, v in gates.items():
        if not k.startswith("G"):
            continue
        val = v.get("value", v.get("max_abs_err_pct", v.get("max_spread_pct", v.get("max_spread_deg", v.get("max_mass_error", "")))))
        thr = v.get("threshold_pct", v.get("threshold_deg", v.get("threshold", "")))
        out.append(f"| {k} | {v['pass']} | {val} | {thr} |")
    out.append("")
    out.append(f"all_accepted = {gates['all_accepted']}")
    out.append(f"wall_time_s = {d['wall_time_s']:.1f}")
    print("\n".join(out))


if __name__ == "__main__":
    sys.exit(main())
