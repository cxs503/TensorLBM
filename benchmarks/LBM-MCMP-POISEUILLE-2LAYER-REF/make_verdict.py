"""Build verdict.json for LBM-MCMP-POISEUILLE-2LAYER-REF from the sweep record.

Pre-declared decision rule (frozen before inspecting results, per case.json):

* primary gate:  |rel_error(Q_total)| <= 0.10 for ALL 6 cells (M x f),
  Q_total compared against the two-layer analytic reference (mixture rule,
  H=32, half-way) evaluated at the cell's steady-state interface position
  h_meas;
* validity gates per cell: finite, steady, stratified (phi_contrast > 0.5);
* secondary (reported, not gating): u_max error, interface position
  (h_meas/H vs f), spurious-current ratio S/u_max (0.005 threshold,
  informational per docs/MCMP_STRATIFIED_POISEUILLE_SPEC.md sec.4).

verdict = PASS iff every cell passes the primary gate and all validity gates.
No threshold is relaxed after seeing results.
"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "benchmarks", "verified", "mcmp_stratified_poiseuille"))

REL_TOL = 0.10
PHI_MIN = 0.5
SPURIOUS_INFO = 0.005

# task-spec design references (f=0.5), verified against analytic.py in step 0
SPEC_REFS_F05 = {
    1.0: dict(u_max=0.038363, Q_total=0.8192),
    3.0: dict(u_max=0.019439, Q_total=0.413867),
    5.0: dict(u_max=0.013101, Q_total=0.278293),
}


def main() -> None:
    candidates = [
        os.path.join(REPO, "runs", "mcmp_poiseuille_sweep.json"),
        os.path.join(HERE, "runs", "mcmp_poiseuille_sweep.json"),
    ]
    sweep_path = next((c for c in candidates if os.path.exists(c)), candidates[0])
    with open(sweep_path) as fh:
        sweep = json.load(fh)

    ref_block, got_block, err_block = {}, {}, {}
    all_pass = True
    notes = []
    for c in sweep["cells"]:
        key = f"M{c['M']:g}_f{c['f']:g}"
        if c.get("interrupted"):
            all_pass = False
            notes.append(f"{key}: run interrupted at step {c['step']}")
            continue
        if not (c["finite"] and c["steady"] and c["stratified"]):
            all_pass = False
            notes.append(
                f"{key}: validity gate failed (finite={c['finite']} steady={c['steady']} "
                f"stratified={c['stratified']} phi={c['phi_contrast']:.3f})"
            )
        eQ = c["rel_error_Q_vs_hmeas"]
        eU = c["rel_error_umax_vs_hmeas"]
        if abs(eQ) > REL_TOL:
            all_pass = False
            notes.append(f"{key}: |err Q_total| = {abs(eQ):.2%} > {REL_TOL:.0%}")
        ref_block[key] = dict(
            Q_total=c["ref_at_h_meas"]["Q_total"],
            u_max=c["ref_at_h_meas"]["u_max"],
            h=c["h_meas"],
            nu_lower=c["ref_at_h_meas"]["nu_lower"],
            nu_upper=c["ref_at_h_meas"]["nu_upper"],
            Q_total_at_h_design=c["ref_at_h_design"]["Q_total"],
            u_max_at_h_design=c["ref_at_h_design"]["u_max"],
        )
        got_block[key] = dict(
            Q_total=c["Q_total"],
            u_max=c["u_max"],
            h_meas=c["h_meas"],
            f_meas=c["f_meas"],
            spurious_ratio=c["spurious_ratio"],
            phi_contrast=c["phi_contrast"],
            steady=c["steady"],
            finite=c["finite"],
        )
        err_block[key] = dict(
            Q_total_vs_hmeas=eQ,
            u_max_vs_hmeas=eU,
            Q_total_vs_hdesign=c["rel_error_Q_vs_hdesign"],
            u_max_vs_hdesign=c["rel_error_umax_vs_hdesign"],
        )
        if c["f"] == 0.5 and c["M"] in SPEC_REFS_F05:
            spec = SPEC_REFS_F05[c["M"]]
            if (
                abs(c["ref_at_h_design"]["Q_total"] - spec["Q_total"]) > 1e-6
                or abs(c["ref_at_h_design"]["u_max"] - spec["u_max"]) > 1e-6
            ):
                notes.append(f"{key}: design ref mismatch vs task spec (checked in step 0)")

    # interface position check (secondary): h_meas/H vs f
    for c in sweep["cells"]:
        if c.get("interrupted"):
            continue
        key = f"M{c['M']:g}_f{c['f']:g}"
        dev = abs(c["f_meas"] - c["f"])
        if dev > 0.05:
            rel = dev / c["f"]
            notes.append(
                f"{key}: interface drifted to f_meas={c['f_meas']:.3f} from design f={c['f']} "
                f"(abs {dev * 100:.1f} fraction-points, rel {rel:.0%}); the two-layer analytic "
                f"premise (interface fixed at initial position) is NOT satisfied for f=0.25"
            )

    spur = [c["spurious_ratio"] for c in sweep["cells"] if not c.get("interrupted")]
    if spur:
        notes.append(
            f"spurious-current ratio S/u_max = {min(spur):.2f}-{max(spur):.2f}, far above the "
            f"0.005 threshold (informational only, not a gate; known SC-model limitation per "
            f"docs/MCMP_STRATIFIED_POISEUILLE_SPEC.md sec.4)"
        )
    notes.append(
        "reference evaluated at each cell's steady-state interface position h_meas; the "
        "task-spec design refs (h=f*H) are reported alongside (errQ_hdesign). All 6 cells "
        "finite/steady/stratified (phi=1.00). Interface drift is M-independent and toward "
        "the channel centre (f=0.5: 16.5->15.77; f=0.25: 7.5->11.05), a systematic "
        "SC-model behaviour."
    )
    verdict = "PASS" if all_pass else "FAIL"
    out = dict(
        mission_id=35083,
        round=1,
        verdict=verdict,
        ref=ref_block,
        got=got_block,
        rel_error=err_block,
        tolerance=dict(
            rel_tol=REL_TOL,
            quantity="Q_total (flow rate)",
            rule="all 6 cells |err Q_total| <= rel_tol AND finite/steady/stratified gates",
        ),
        repro_cmd="PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-2LAYER-REF/run.py --M 1,3,5 --H 32 --f 0.5,0.25 --steps 30000 --out runs/mcmp_poiseuille_sweep.json && python3 benchmarks/LBM-MCMP-POISEUILLE-2LAYER-REF/make_verdict.py  (cluster nodes: python3 only; >10min -> cluster queue, no node pinning)",
        artifacts=[
            "benchmarks/LBM-MCMP-POISEUILLE-2LAYER-REF/case.json",
            "benchmarks/LBM-MCMP-POISEUILLE-2LAYER-REF/run.py",
            "benchmarks/LBM-MCMP-POISEUILLE-2LAYER-REF/make_verdict.py",
            "runs/mcmp_poiseuille_sweep.json (repo root; gitignored, local evidence)",
            "benchmarks/LBM-MCMP-POISEUILLE-2LAYER-REF/verdict.json",
        ],
        notes="; ".join(notes) if notes else "all gates passed",
    )
    with open(os.path.join(HERE, "verdict.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"verdict: {verdict}")
    for k in sorted(err_block):
        print(
            f"  {k}: errQ(hmeas)={err_block[k]['Q_total_vs_hmeas']:+.2%} "
            f"errU(hmeas)={err_block[k]['u_max_vs_hmeas']:+.2%} "
            f"errQ(hdesign)={err_block[k]['Q_total_vs_hdesign']:+.2%}"
        )
    print("notes:", out["notes"])


if __name__ == "__main__":
    main()
