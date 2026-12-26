#!/usr/bin/env python3
"""Analyze the R2 ladder output -> verdict.json + figures (zero hand-copy)."""

import base64
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/pbox_r16_added_mass_r2.json")
OUTDIR = Path("benchmarks/LBM-PBOX-R16-ADDED-MASS-R2")
d = json.loads(SRC.read_text())

ladder = d["ladder"]
steps = [5000, 10000, 15000]
ca_e1_h = [ladder[str(s)]["ca"]["CA_E1_halfway"] for s in steps]
ca_e2_h = [ladder[str(s)]["ca"]["CA_E2_halfway"] for s in steps]
ca_e1_a = [ladder[str(s)]["ca"]["CA_E1_area"] for s in steps]
ca_e2_a = [ladder[str(s)]["ca"]["CA_E2_area"] for s in steps]

ref_unbounded = 1.0
ref_pb = d["ref"]["periodic_box_same_mask"]
ref_pb_h = ref_pb["C_a_halfway"]
ref_pb_a = ref_pb["C_a_area"]

# headline = 10000-step run, Ladd (E1), D_halfway (spec quantity)
h = d["headline_10000"]
gate = d.get("convergence_gate", {})

# ---- verdict ----
# spec reference: C_a = 1.0 (unbounded). primary quantity: E1 (Ladd), D_halfway.
ca_head = h["C_a_E1_halfway"]
rel_err = abs(ca_head - ref_unbounded) / ref_unbounded
pass_spec = rel_err <= 0.03
pass_gate = bool(gate.get("pass", False))
verdict = "PASS" if (pass_spec and pass_gate) else "FAIL"

# also compute error vs the periodic-box reference (physically correct for this config)
rel_err_pb_h = abs(ca_head - ref_pb_h) / abs(ref_pb_h)
ca_e1_a_head = h["C_a_E1_area"]
rel_err_pb_a = abs(ca_e1_a_head - ref_pb_a) / abs(ref_pb_a)

verdict_obj = {
    "mission_id": 34833,
    "round": 1,
    "verdict": verdict,
    "ref": {
        "C_a_unbounded": ref_unbounded,
        "source": "Lamb, Hydrodynamics 6th ed. art. 92 (doublet, circular cylinder)",
        "periodic_box_same_mask": ref_pb,
        "note": (
            "spec ref C_a=1.0 is the UNBOUNDED value. The same-mask periodic-box "
            "potential-flow reference for THIS 256x256 box is C_a=%.4f (D_halfway) / "
            "%.4f (D_area), i.e. the periodic-image correction is %+.2f%% / %+.2f%%. "
            "The spec's '~4%% within the 3%% band' claim holds only for D_area."
            % (ref_pb_h, ref_pb_a, 100 * (ref_pb_h - 1.0), 100 * (ref_pb_a - 1.0))
        ),
    },
    "got": {
        "C_a_E1_halfway_10000": ca_head,
        "C_a_E2_halfway_10000": h["C_a_E2_halfway"],
        "C_a_E1_area_10000": ca_e1_a_head,
        "C_a_E2_area_10000": h["C_a_E2_area"],
        "ladder_E1_halfway": dict(zip([str(s) for s in steps], ca_e1_h)),
        "ladder_E2_halfway": dict(zip([str(s) for s in steps], ca_e2_h)),
        "ladder_E1_area": dict(zip([str(s) for s in steps], ca_e1_a)),
        "ladder_E2_area": dict(zip([str(s) for s in steps], ca_e2_a)),
        "D_halfway": ladder["10000"]["geometry"]["D_halfway"],
        "D_area": ladder["10000"]["geometry"]["D_area"],
        "tau": ladder["10000"]["numerics"]["tau"],
        "Re_halfway": ladder["10000"]["achieved"]["Re_halfway"],
        "KC_halfway": ladder["10000"]["achieved"]["KC_halfway"],
    },
    "rel_error": {
        "E1_halfway_vs_unbounded_1.0": rel_err,
        "E2_halfway_vs_unbounded_1.0": h["rel_err_E2_halfway_vs_1.0"],
        "E1_area_vs_unbounded_1.0": h["rel_err_E1_area_vs_1.0"],
        "E2_area_vs_unbounded_1.0": h["rel_err_E2_area_vs_1.0"],
        "E1_halfway_vs_periodic_box": rel_err_pb_h,
        "E1_area_vs_periodic_box": rel_err_pb_a,
    },
    "tolerance": {"rel_tol": 0.03, "quantity": "C_a (10000-step run, Ladd momentum exchange)"},
    "convergence_gate": gate,
    "repro_cmd": (
        "PYTHONPATH=src python3 benchmarks/LBM-PBOX-R16-ADDED-MASS-R2/run.py "
        "--R 16 --L 256 --steps 5000,10000,15000 --beta 10000 --threads 16 "
        "--out runs/pbox_r16_added_mass_r2.json"
    ),
    "artifacts": [
        "runs/pbox_r16_added_mass_r2.json",
        "benchmarks/LBM-PBOX-R16-ADDED-MASS-R2/case.json",
        "benchmarks/LBM-PBOX-R16-ADDED-MASS-R2/run.py",
        "benchmarks/LBM-PBOX-R16-ADDED-MASS-R2/verdict.json",
    ],
    "notes": (
        "Headline quantity C_a(E1 Ladd, D_halfway, 10000 steps) = %.4f vs spec ref C_a=1.0: "
        "rel_error=%.2f%% (%s 3%%). Convergence gate |C_a(15000)-C_a(10000)|/C_a(10000)=%.2f%% "
        "(%s 2%%). "
        "KEY FINDING (step-0 ref verification): the spec ref C_a=1.0 is the UNBOUNDED value; "
        "the same-mask periodic-box potential-flow reference for this 256x256 box is "
        "C_a=%.4f (D_halfway) / %.4f (D_area). The LBM result vs the periodic-box reference is "
        "rel_error=%.2f%% (D_halfway) / %.2f%% (D_area), i.e. the solver is consistent with the "
        "exact periodic-box potential-flow value. The FAIL vs the spec ref is therefore a "
        "REFERENCE-VALUE issue (periodic-image correction %+.2f%% for D_halfway exceeds the 3%% "
        "band), NOT a solver defect. The spec's claim that the periodic correction is 'within the "
        "3%% tolerance band' holds only for the D_area normalisation (%+.2f%%)."
        % (
            ca_head,
            100 * rel_err,
            "PASS<=" if pass_spec else "FAIL>",
            100 * gate.get("rel_change", float("nan")),
            "PASS<" if pass_gate else "FAIL>",
            ref_pb_h,
            ref_pb_a,
            100 * rel_err_pb_h,
            100 * rel_err_pb_a,
            100 * (ref_pb_h - 1.0),
            100 * (ref_pb_a - 1.0),
        )
    ),
}

(OUTDIR / "verdict.json").write_text(json.dumps(verdict_obj, indent=2, sort_keys=True) + "\n")
print("verdict:", verdict)
print(
    "C_a(E1,halfway,10000) =", round(ca_head, 4), " rel_err_vs_1.0 =", round(100 * rel_err, 2), "%"
)
print("C_a(E1,halfway) vs periodic-box ref:", round(100 * rel_err_pb_h, 2), "%")
print("convergence gate:", gate)

# ---- figure 1: convergence ladder ----
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(steps, ca_e1_h, "o-", label="C_a E1 (Ladd), D_halfway")
ax.plot(steps, ca_e2_h, "s--", label="C_a E2 (traction), D_halfway")
ax.plot(steps, ca_e1_a, "^:", label="C_a E1 (Ladd), D_area")
ax.axhline(ref_unbounded, color="k", lw=1, label="ref C_a=1.0 (unbounded, spec)")
ax.axhline(ref_pb_h, color="r", lw=1, ls=":", label="periodic-box ref (D_halfway)=%.3f" % ref_pb_h)
ax.axhline(ref_pb_a, color="g", lw=1, ls=":", label="periodic-box ref (D_area)=%.3f" % ref_pb_a)
ax.set_xlabel("steps")
ax.set_ylabel("C_a")
ax.set_title("LBM-PBOX-R16-ADDED-MASS-R2: C_a convergence ladder")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
buf = io.BytesIO()
fig.savefig(buf, format="png", dpi=120)
fig1_b64 = base64.b64encode(buf.getvalue()).decode()
(OUTDIR / "fig_ladder.png").write_bytes(buf.getvalue())
plt.close(fig)

# ---- figure 2: force vs time (10000-step run) if trace available ----
# (trace not saved by run_arm; skip)

json.dump({"fig1_b64_len": len(fig1_b64)}, open("/tmp/r2_fig1.json", "w"))
print("fig1 written, b64 len", len(fig1_b64))
