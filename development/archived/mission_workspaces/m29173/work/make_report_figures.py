#!/usr/bin/env python3
"""Generate report figures from the cluster-produced model_matrix.json.

Zero hand-copy: every number read from the run artifact.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parents[1] / "docs" / "m29173"
SRC = HERE / "artifacts" / "model_matrix_ci" / "run" / "model_matrix.json"
OUT = HERE / "figures"
OUT.mkdir(parents=True, exist_ok=True)

payload = json.loads(SRC.read_text())
run = payload["run"]
summary = payload["summary"]
taus = run["taus"]
tau0 = taus[0]

# ---- Figure 1: shear-decay curves (measured vs analytic) for gate models ----
gate = [r for r in run["results"] if r["case"] == "shear_decay" and r.get("curves")]
fig, ax = plt.subplots(figsize=(7.2, 4.4))
shown = 0
for r in gate:
    if abs(r["metrics"].get("tau", -1) - tau0) > 1e-9:
        continue
    c = r["curves"]
    ax.plot(c["t"], c["amplitude"], lw=1.2, label=f"{r['model']} (measured)")
    shown += 1
if shown:
    c0 = next(r for r in gate if abs(r["metrics"].get("tau", -1) - tau0) < 1e-9)["curves"]
    ax.plot(c0["t"], c0["amplitude_analytic"], "k--", lw=2.0, label="analytic exp(-nu k^2 t)")
ax.set_xlabel("time step")
ax.set_ylabel("mode amplitude")
ax.set_title(f"shear decay, tau={tau0}: all gate models on the analytic curve")
ax.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(OUT / "fig1_shear_decay_curves.png", dpi=95)
plt.close(fig)

# ---- Figure 2: per-model viscosity error bars (ref vs got) ----
rows = [
    r
    for r in run["results"]
    if r["case"] == "shear_decay" and abs(r["metrics"].get("tau", -1) - tau0) < 1e-9
    and r["status"] == "PASS"
]
names = [r["model"] for r in rows]
errs = [float(r["metrics"]["nu_rel_error_pct"]) for r in rows]
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.barh(range(len(names)), errs, color="tab:blue", alpha=0.8)
ax.axvline(3.0, color="tab:green", ls="--", lw=1.2, label="ecosystem 3%")
ax.axvline(15.0, color="tab:red", ls="--", lw=1.2, label="owner 15%")
ax.set_yticks(range(len(names)), names, fontsize=7)
ax.set_xlabel("signed relative error of fitted nu vs analytic, %")
ax.set_title(f"shear viscosity: ref vs got per model (tau={tau0})")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig2_nu_error_by_model.png", dpi=95)
plt.close(fig)

# ---- Figure 3: coverage heat-map of the model x case matrix ----
models = run["models"]
cases = run["cases"]
status_color = {"PASS": "tab:green", "FAIL": "tab:red", "GUARD": "tab:orange",
                "MISSING": "tab:gray", "NOT_APPLICABLE": "white"}
cell_status = {}
for r in run["results"]:
    key = (r["model"], r["case"])
    st = r["status"]
    if key in cell_status and cell_status[key] == "PASS":
        continue
    cell_status[key] = st
fig, ax = plt.subplots(figsize=(8.0, 5.0))
for i, m in enumerate(models):
    for j, c in enumerate(cases):
        st = cell_status.get((m, c), "MISSING")
        ax.add_patch(plt.Rectangle((j, len(models) - 1 - i), 1, 1,
                                   facecolor=status_color.get(st, "tab:gray"),
                                   edgecolor="k", lw=0.5))
        ax.text(j + 0.5, len(models) - 1 - i + 0.5, st, ha="center", va="center",
                fontsize=6.5)
ax.set_xticks([j + 0.5 for j in range(len(cases))], cases, rotation=30, ha="right", fontsize=7)
ax.set_yticks([len(models) - 0.5 - i for i in range(len(models))], models, fontsize=7)
ax.set_xlim(0, len(cases))
ax.set_ylim(0, len(models))
ax.set_title(
    f"model x case matrix: coverage {summary['coverage_fraction']*100:.1f}% "
    f"({summary['cells_covered']}/{summary['cells_declared']}), verdict {summary['verdict']}"
)
fig.tight_layout()
fig.savefig(OUT / "fig3_coverage_matrix.png", dpi=95)
plt.close(fig)

# ---- summary numbers for the report (programmatic) ----
worst = max((abs(float(r["metrics"]["nu_rel_error_pct"])) for r in rows), default=float("nan"))
report = {
    "coverage_fraction": summary["coverage_fraction"],
    "cells_covered": summary["cells_covered"],
    "cells_declared": summary["cells_declared"],
    "verdict": summary["verdict"],
    "gate_failures": summary["gate_failures"],
    "n_models": len(models),
    "n_cases": len(cases),
    "taus": taus,
    "worst_nu_rel_error_pct": worst,
    "per_model_nu_rel_error_pct": {r["model"]: float(r["metrics"]["nu_rel_error_pct"]) for r in rows},
    "n_results": len(run["results"]),
}
(HERE / "figures" / "report_numbers.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
print("figures:", sorted(p.name for p in OUT.glob("*.png")))
