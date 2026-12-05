#!/usr/bin/env python3
"""Consolidate the m29213 audit re-measurements into one evidence file + figure.

Reads the JSON files written by ``scripts/audit_m29213_m21756.py`` (one per
batch of rows), the delivery's committed artifact
(``evidence_snapshot/xval/xval_lbm_periodic_dpdx/out/xval_life_periodic_dpdx_r5.json``)
and the independent reference check, then writes

* ``docs/m29213/repro_evidence_m21756.json``  -- machine-readable evidence
* ``docs/m29213/figures/fig_audit_m21756.png`` -- the audit figure

Every number in the audit report is injected from these files (no hand-typing).
"""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[4]
SNAP = ROOT / "development/audit/m29213/evidence_snapshot"
OUT_DIR = ROOT / "docs/m29213"
FIG_DIR = OUT_DIR / "figures"

DELIVERED = SNAP / "xval/xval_lbm_periodic_dpdx/out/xval_life_periodic_dpdx_r5.json"


def observed_order(e1: float, e2: float, h1: float, h2: float) -> float:
    """p in e ~ H^-p for an H-doubling pair."""
    if e1 <= 0 or e2 <= 0:
        return float("nan")
    return float(np.log(e1 / e2) / np.log(h2 / h1))


def main() -> None:
    row_files = [pathlib.Path(p) for p in sys.argv[1:]]
    if not row_files:
        raise SystemExit("usage: audit_consolidate_m29213.py <row-json> [<row-json> ...]")

    delivered = json.loads(DELIVERED.read_text())
    del_rows = {(r["arm"], r["H"], r["Wo"]): r for r in delivered["rows"]}

    rows = []
    seen: dict = {}
    for f in row_files:
        for r in json.loads(f.read_text())["rows"]:
            key = (r["arm"], r["H"], r["Wo"])
            if key in seen:
                # keep the copy that carries the profile dump
                if r.get("profile_dump") and not seen[key].get("profile_dump"):
                    seen[key] = r
                continue
            seen[key] = r
            d = del_rows[key]
            rows.append({
                "arm": r["arm"], "H": r["H"], "Wo": r["Wo"], "ny": r["ny"],
                "omega": r["omega"], "g": r["g"], "steps": r["steps"],
                "window": r["window"], "n_samples": r["n_samples"],
                "delta_over_dy": d["delta_over_dy"],
                "sim_geometry": {"h": r["sim_geometry"]["h"],
                                  "y_wall": r["sim_geometry"]["y_wall"],
                                  "s": r["sim_geometry"]["s"]},
                "delivered_reference_geometry": {
                    "h": r["delivered_reference_geometry"]["h"],
                    "note": r["delivered_reference_geometry"]["note"]},
                "delivered": {
                    "rel_l2": d["rel_l2"], "amp_ratio": d["amp_ratio"],
                    "phase_err_deg": d["phase_err_deg"], "mean_err": d["mean_err"],
                    "mass_drift": d["mass_drift"],
                },
                "auditor_corrected": {
                    "rel_l2": r["auditor_reference"]["rel_l2"],
                    "amp_ratio": r["auditor_reference"]["amp_ratio"],
                    "phase_err_deg": r["auditor_reference"]["phase_err_deg"],
                },
                "module_reference_arm_geometry": r["module_reference_arm_geometry"],
                "reference_agreement_ind_vs_module": r["reference_agreement_ind_vs_module"],
                "mass_drift_auditor": r["mass_drift"],
                "transient_decay_at_window_start": r["transient_decay_at_window_start"],
                "profile_dump": r.get("profile_dump"),
            })
    rows.sort(key=lambda r: (r["arm"], r["Wo"], r["H"]))

    # convergence orders, delivered vs corrected
    orders = []
    for wo in sorted({r["Wo"] for r in rows}):
        for arm in sorted({r["arm"] for r in rows}):
            sel = sorted((r for r in rows if r["Wo"] == wo and r["arm"] == arm),
                         key=lambda r: r["H"])
            for a, b in zip(sel, sel[1:]):
                if abs(b["H"] / a["H"] - 2.0) > 1e-9:
                    continue
                orders.append({
                    "arm": arm, "Wo": wo, "H_pair": [a["H"], b["H"]],
                    "p_rel_l2_delivered": observed_order(a["delivered"]["rel_l2"],
                                                        b["delivered"]["rel_l2"],
                                                        a["H"], b["H"]),
                    "p_rel_l2_corrected": observed_order(a["auditor_corrected"]["rel_l2"],
                                                        b["auditor_corrected"]["rel_l2"],
                                                        a["H"], b["H"]),
                    "p_amp_delivered": observed_order(abs(a["delivered"]["amp_ratio"] - 1.0),
                                                      abs(b["delivered"]["amp_ratio"] - 1.0),
                                                      a["H"], b["H"]),
                    "p_amp_corrected": observed_order(abs(a["auditor_corrected"]["amp_ratio"] - 1.0),
                                                      abs(b["auditor_corrected"]["amp_ratio"] - 1.0),
                                                      a["H"], b["H"]),
                    "p_phase_delivered": observed_order(abs(a["delivered"]["phase_err_deg"]),
                                                        abs(b["delivered"]["phase_err_deg"]),
                                                        a["H"], b["H"]),
                    "p_phase_corrected": observed_order(abs(a["auditor_corrected"]["phase_err_deg"]),
                                                        abs(b["auditor_corrected"]["phase_err_deg"]),
                                                        a["H"], b["H"]),
                })

    def worst(key, sub):
        return max(rows, key=lambda r: r[key][sub])

    resolved = [r for r in rows if r["delta_over_dy"] >= 3.0]
    summary = {
        "n_rows": len(rows),
        "worst_rel_l2_delivered": max(r["delivered"]["rel_l2"] for r in rows),
        "worst_rel_l2_corrected": max(r["auditor_corrected"]["rel_l2"] for r in rows),
        "worst_rel_l2_corrected_resolved_only":
            max((r["auditor_corrected"]["rel_l2"] for r in resolved), default=None),
        "worst_rel_l2_delivered_resolved_only":
            max((r["delivered"]["rel_l2"] for r in resolved), default=None),
        "worst_amp_err_delivered": max(abs(r["delivered"]["amp_ratio"] - 1.0) for r in rows),
        "worst_amp_err_corrected": max(abs(r["auditor_corrected"]["amp_ratio"] - 1.0) for r in rows),
        "worst_phase_delivered_deg": max(abs(r["delivered"]["phase_err_deg"]) for r in rows),
        "worst_phase_corrected_deg": max(abs(r["auditor_corrected"]["phase_err_deg"]) for r in rows),
        "worst_mean_err_delivered": max(abs(r["delivered"]["mean_err"]) for r in rows),
        "worst_mass_drift": max(abs(r["delivered"]["mass_drift"]) for r in rows),
        "gate_rel_l2_3pct_pass_delivered":
            all(r["delivered"]["rel_l2"] < 0.03 for r in rows),
        "gate_rel_l2_3pct_pass_corrected":
            all(r["auditor_corrected"]["rel_l2"] < 0.03 for r in rows),
        "gate_rel_l2_3pct_pass_corrected_resolved_only":
            all(r["auditor_corrected"]["rel_l2"] < 0.03 for r in resolved),
        "gate_amp_3pct_pass_corrected":
            all(abs(r["auditor_corrected"]["amp_ratio"] - 1.0) < 0.03 for r in rows),
        "gate_phase_3deg_pass_corrected":
            all(abs(r["auditor_corrected"]["phase_err_deg"]) < 3.0 for r in rows),
        "owner_acceptance_15pct_pass_corrected":
            all(r["auditor_corrected"]["rel_l2"] < 0.15 for r in rows),
        "max_reference_agreement_rel_l2":
            max(r["reference_agreement_ind_vs_module"]["rel_l2_between_profiles"]
                for r in rows),
    }

    payload = {
        "audit": "m29213",
        "audited_mission": "m21756",
        "anchor": "XVAL-LBM-SINGLE-PHASE-PERIODIC-X-PLUS-CONSTANT-DP",
        "delivery_commit": "6838b12e656d5d233502aaac199af8b163db9401",
        "delivery_branch": "agent/m21756",
        "delivery_merged_to_main": False,
        "reference_check": json.loads((OUT_DIR / "_reference_check.json").read_text())
        ["reference_check"],
        "rows": rows,
        "orders": orders,
        "summary": summary,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "repro_evidence_m21756.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=float) + "\n")

    # ------------------------------------------------------------------ figure
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))

    ax = axes[0]
    labels = [f"{r['arm']}\nH={r['H']:.0f} Wo={r['Wo']:.0f}" for r in rows]
    x = np.arange(len(rows))
    del_l2 = [100.0 * r["delivered"]["rel_l2"] for r in rows]
    cor_l2 = [100.0 * r["auditor_corrected"]["rel_l2"] for r in rows]
    ax.bar(x - 0.2, del_l2, width=0.4, label="delivery reference (as shipped)")
    ax.bar(x + 0.2, cor_l2, width=0.4, label="auditor reference (correct wall geometry)")
    ax.axhline(3.0, color="k", ls="--", lw=1.0, label="predeclared gate 3 %")
    ax.axhline(15.0, color="r", ls=":", lw=1.0, label="owner acceptance 15 %")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.5, rotation=90)
    ax.set_ylabel("profile rel-L2 vs exact Womersley [%]")
    ax.set_title("m21756 R5: profile error, delivered vs corrected reference")
    ax.legend(fontsize=7)
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    prof = next((r for r in rows if r["arm"] == "PORT-REG" and r["H"] == 32.0
                 and r["Wo"] == 10.0 and r.get("profile_dump")), None)
    if prof is not None:
        d = prof["profile_dump"]
        s = np.array(prof["sim_geometry"]["s"])
        for k, ph in enumerate(d["t"]):
            ax.plot(s, d["sim"][k], "o", ms=3.0, color=f"C{k}",
                    label=f"sim (t={ph:.0f})")
            ax.plot(s, d["exact_delivered_ref"][k], "--", lw=1.0, color=f"C{k}",
                    alpha=0.7)
            ax.plot(s, d["exact_auditor"][k], ":", lw=1.4, color=f"C{k}", alpha=0.9)
        ax.set_xlabel("wall-normalised coordinate s")
        ax.set_ylabel("u")
        ax.set_title("PORT-REG H=32 Wo=10: sim vs exact\n"
                     "solid=sim, dashed=delivery reference, dotted=auditor reference")
        ax.legend(fontsize=6.5, ncol=2)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_audit_m21756.png", dpi=140)
    print("wrote", OUT_DIR / "repro_evidence_m21756.json")
    print("wrote", FIG_DIR / "fig_audit_m21756.png")
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
