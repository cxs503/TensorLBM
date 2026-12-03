#!/usr/bin/env python3
"""m29223 board-audit of m18786 (XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS, round 2).

Independently re-derives the anchor gate from the committed per-row data
(development/verification/contact-angle/round-2/summary.json) using the
predeclared rules (predeclared.json), cross-checks the per-arm aggregates,
and emits audit_findings.json + a parity figure. Zero hand-copied numbers:
every figure in the report is read from summary.json / predeclared.json.

Predeclared rule (verbatim semantics):
  row PASS  <=> MEASURABLE and BOTH estimators within accept_pct of prescribed.
  MEASURABLE <=> apex_over_xi >= 2.0 and circle_rms_over_xi <= 0.15 and both finite.
  XVAL PASS <=> (a) every measurable row of both independent arms passes, and
                (b) cross-arm |diff|/theta <= cross_arm_pct on every measurable angle.
  The 10-degree estimator agreement is a FLAG, not a pass criterion.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
R2 = HERE.parent.parent / "development" / "verification" / "contact-angle" / "round-2"
SUM = json.loads((R2 / "summary.json").read_text())
PRE = json.loads((R2 / "predeclared.json").read_text())

th = PRE["predeclared_thresholds"]
rows = SUM["rows"]
findings = {
    "n_rows_total": len(rows),
    "thresholds": th,
    "per_arm_rederived": {},
    "cross_arm_rederived": [],
    "mismatches": [],
}

# --- re-derive per-row gate from raw row fields (independent of recorded flags)
flag_violations = []
for r in rows:
    meas = (
        r["apex_over_xi"] >= th["measurable_apex_over_xi"]
        and r["circle_rms_over_xi"] <= th["measurable_circle_rms_over_xi"]
        and math.isfinite(r["theta_cap_deg"])
        and math.isfinite(r["theta_circle_deg"])
    )
    if meas:
        err_cap = abs(r["theta_cap_deg"] - r["theta_prescribed_deg"]) / r["theta_prescribed_deg"] * 100
        err_circ = abs(r["theta_circle_deg"] - r["theta_prescribed_deg"]) / r["theta_prescribed_deg"] * 100
        row_pass = err_cap <= th["accept_pct"] and err_circ <= th["accept_pct"]
        if abs(r["theta_cap_deg"] - r["theta_circle_deg"]) > th["estimator_agreement_deg"]:
            flag_violations.append(r["tag"])
    else:
        row_pass = False
    if meas != r["measurable"]:
        findings["mismatches"].append(f"{r['tag']}: measurable re-derived {meas} vs recorded {r['measurable']}")
    if row_pass != r["pass"]:
        findings["mismatches"].append(f"{r['tag']}: pass re-derived {row_pass} vs recorded {r['pass']}")
    if meas and r["estimators_agree"] != (abs(r["theta_cap_deg"] - r["theta_circle_deg"]) <= th["estimator_agreement_deg"]):
        findings["mismatches"].append(f"{r['tag']}: estimators_agree flag inconsistent")

findings["estimator_flag_violations"] = flag_violations

# --- per-arm aggregates over measurable rows of the two main grids
for arm in ("dirichlet", "neumann_flux", "geometric_ghost"):
    arm_rows = [r for r in rows if r["arm"] == arm and r["grid"] in ("baseline", "refined")]
    meas = [r for r in arm_rows if r["measurable"]]
    errs = []
    for r in meas:
        errs.append(abs(r["theta_cap_deg"] - r["theta_prescribed_deg"]) / r["theta_prescribed_deg"] * 100)
        errs.append(abs(r["theta_circle_deg"] - r["theta_prescribed_deg"]) / r["theta_prescribed_deg"] * 100)
    errs.sort()
    med = errs[len(errs) // 2] if len(errs) % 2 else (errs[len(errs) // 2 - 1] + errs[len(errs) // 2]) / 2
    rec = SUM["per_arm"][arm]
    findings["per_arm_rederived"][arm] = {
        "n_measurable": len(meas),
        "n_pass_rederived": sum(1 for r in meas if r["pass"]),
        "median_err_pct_rederived": round(med, 4),
        "max_err_pct_rederived": round(max(errs), 4),
        "recorded": {k: rec[k] for k in ("n_measurable", "n_pass", "median_err_pct", "max_err_pct")},
    }

# --- cross-arm agreement on measurable rows of the two main grids
by_key = {}
for r in rows:
    if r["grid"] in ("baseline", "refined") and r["measurable"]:
        by_key.setdefault((r["grid"], r["theta_prescribed_deg"]), {})[r["arm"]] = r
for (grid, theta), arms in sorted(by_key.items()):
    if "neumann_flux" in arms and "geometric_ghost" in arms:
        a, b = arms["neumann_flux"], arms["geometric_ghost"]
        diff = abs(a["theta_cap_deg"] - b["theta_cap_deg"]) / theta * 100
        findings["cross_arm_rederived"].append({
            "grid": grid, "theta": theta,
            "diff_pct_rederived": round(diff, 4),
            "recorded_diff_pct": next(
                (c["diff_pct"] for c in SUM["cross_arm"]
                 if c["grid"] == grid and c["theta_prescribed_deg"] == theta), None),
            "pass": diff <= th["cross_arm_pct"],
        })

findings["recorded_verdict"] = SUM["verdict"]
findings["recorded_anchor_pass"] = SUM["anchor_pass"]
findings["all_measurable_rows_pass"] = all(
    r["pass"] for r in rows
    if r["arm"] in ("neumann_flux", "geometric_ghost") and r["grid"] in ("baseline", "refined") and r["measurable"]
)
findings["cross_arm_all_pass"] = all(c["pass"] for c in findings["cross_arm_rederived"])
findings["gate_rederived_pass"] = (
    findings["all_measurable_rows_pass"] and findings["cross_arm_all_pass"] and not findings["mismatches"]
)

(HERE / "audit_findings.json").write_text(json.dumps(findings, indent=1, ensure_ascii=False))
print(json.dumps(findings, indent=1, ensure_ascii=False)[:2600])

# --- parity figure (audit reconstruction from committed summary.json)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7.2, 5.4))
styles = {"neumann_flux": ("o", "tab:blue"), "geometric_ghost": ("s", "tab:red"), "dirichlet": ("^", "tab:green")}
for arm, (mk, col) in styles.items():
    xs, ys = [], []
    for r in rows:
        if r["arm"] == arm and r["grid"] in ("baseline", "refined") and r["measurable"]:
            xs.append(r["theta_prescribed_deg"])
            ys.append(r["theta_cap_deg"])
    ax.plot(sorted(xs), sorted(ys), marker=mk, color=col, label=arm, ms=6)
lim = [40, 145]
ax.plot(lim, lim, "k--", lw=1, label="parity")
for f in (0.85, 1.15):
    ax.plot(lim, [lim[0] * f, lim[1] * f], "gray", lw=0.7, alpha=0.6)
ax.text(42, 145 * 1.15 + 1, "±15% gate", fontsize=8, color="gray")
ax.set_xlabel("prescribed theta [deg]")
ax.set_ylabel("measured theta_cap [deg]")
ax.set_title("m18786 round-2: measured vs prescribed (re-derived from committed summary.json)")
ax.set_xlim(*lim); ax.set_ylim(*lim)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "fig_audit_parity.png", dpi=140)
print("figure written:", HERE / "fig_audit_parity.png")
