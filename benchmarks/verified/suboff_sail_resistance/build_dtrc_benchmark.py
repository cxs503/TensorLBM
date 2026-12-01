#!/usr/bin/env python3
"""build_dtrc_benchmark — assemble the W55 judged artifact dtrc_benchmark.json.

Topic ``lbm-suboff-tau``, research_plan item 2: SUBOFF three-tier resolution
(L96/L112/L128) vs the DTRC measured resistance anchor.

Every number in the output is read from the per-tier raw records
(``artifacts/gci_v4_L{L}.json``, written by ``gci_v4_resume.py`` /
``gci_v4_run.py``) or recomputed from the frozen verbatim anchor row —
zero hand transcription.  The anchor block is byte-identical to
``gci_v4_run.py::ANCHOR`` (DTRC Table 14, AFF-1 lowest-speed point).

Usage:
    python3 build_dtrc_benchmark.py \
        --tier-record artifacts/gci_v4_L96.json \
        --tier-record artifacts/gci_v4_L112.json \
        --tier-record artifacts/gci_v4_L128.json \
        --out benchmarks/verified/suboff_sail_resistance/dtrc_benchmark.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_HERE))

from gci_v4_run import ANCHOR, anchor_numbers  # noqa: E402

TIERS = [96, 112, 128]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier-record", action="append", required=True,
                    help="per-tier raw record (repeatable, order = L96 L112 L128)")
    ap.add_argument("--out", default=str(_HERE / "dtrc_benchmark.json"))
    args = ap.parse_args()

    a = anchor_numbers()
    tiers = {}
    for path in args.tier_record:
        p = Path(path)
        if not p.is_absolute():
            p = _REPO_ROOT / p
        rec = json.loads(p.read_text())
        L = int(rec["tier"])
        tiers[L] = {
            "record_path": str(p),
            "record_sha256": _sha256(p),
            "steps_executed": int(rec["setup"]["steps"]),
            "steps_requested": int(rec["setup"]["steps_requested"]),
            "steps_complete": int(rec["setup"]["steps"]) >= int(rec["setup"]["steps_requested"]),
            "cd_total": float(rec["result"]["ct"]),
            "cd_pressure": float(rec["result"]["ct_pressure"]),
            "cd_friction": float(rec["result"]["ct_friction"]),
            "cd_std_window": float(rec["result"]["ct_std_window"]),
            "window_samples": int(rec["result"]["window_samples"]),
            "window_drift_pct": rec["result"]["window_drift_pct_q3_vs_q2"],
            "Re_from_lattice_pair": float(rec["setup"]["Re_from_lattice_pair"]),
            "Re_rel_dev_pct": float(rec["setup"]["Re_rel_dev_pct"]),
            "u_lb": float(rec["setup"]["u_lb"]),
            "nu_lb": float(rec["setup"]["nu_lb"]),
            "tau": float(rec["setup"]["tau"]),
            "cells": int(rec["setup"]["total_cells"]),
            "domain_lu": rec["setup"]["domain_lu"],
            "device": rec["run"]["device"],
            "host": rec["run"]["host"],
            "torch": rec["run"]["torch"],
            "torch_threads": rec["run"]["torch_threads"],
            "diverged": bool(rec["run"]["diverged"]),
            "status": rec["run"]["status"],
        }

    missing = [L for L in TIERS if L not in tiers]
    if missing:
        raise SystemExit(f"missing tier records for L={missing}")

    # ---- per-tier error vs the DTRC anchor (zero hand transcription)
    for L in TIERS:
        t = tiers[L]
        err = (t["cd_total"] - a["CT"]) / a["CT"] * 100.0
        t["cd_total_err_vs_dtrc_pct"] = err
        t["err_lt_3pct"] = abs(err) < 3.0
        t["re_match_within_2pct"] = abs(t["Re_rel_dev_pct"]) <= 2.0

    errs = [tiers[L]["cd_total_err_vs_dtrc_pct"] for L in TIERS]
    abs_errs = [abs(e) for e in errs]
    finest = TIERS[-1]
    g1 = abs(tiers[finest]["cd_total_err_vs_dtrc_pct"]) < 3.0
    g2 = all(abs_errs[i + 1] <= abs_errs[i] for i in range(len(TIERS) - 1))
    all_complete = all(tiers[L]["steps_complete"] for L in TIERS)
    all_re_ok = all(tiers[L]["re_match_within_2pct"] for L in TIERS)
    no_divergence = all(not tiers[L]["diverged"] for L in TIERS)

    if g1 and all_complete and all_re_ok and no_divergence:
        verdict = "PASS"
        verdict_note = (
            f"finest tier L{finest} |err| = "
            f"{abs(tiers[finest]['cd_total_err_vs_dtrc_pct']):.4f}% < 3% on the full "
            "frozen 150*L-step protocol; all tiers Re-matched to the anchor within 2%"
        )
    else:
        verdict = "HONEST-FAIL"
        reasons = []
        if not g1:
            reasons.append(
                f"finest tier L{finest} |err| = "
                f"{abs(tiers[finest]['cd_total_err_vs_dtrc_pct']):.4f}% >= 3%"
            )
        if not all_complete:
            inc = {L: f"L{L}:{tiers[L]['steps_executed']}/{tiers[L]['steps_requested']}"
                     for L in TIERS if not tiers[L]["steps_complete"]}
            reasons.append(
                "frozen 150*L-step protocol not fully executed (steps executed/requested: "
                + ", ".join(inc.values())
                + "); reported C_T values are from the executed (shorter) windows and are "
                  "transient-state values, not converged values"
            )
        if not all_re_ok:
            reasons.append("a tier's Re deviates from the anchor by more than 2%")
        if not no_divergence:
            reasons.append("a tier diverged")
        verdict_note = "HONEST-FAIL: " + "; ".join(reasons)

    out = {
        "schema": "suboff-dtrc-benchmark/1",
        "task": "W55 paper-exp-lbm-suboff-tau: SUBOFF three-tier resolution vs DTRC measured resistance",
        "topic": "lbm-suboff-tau",
        "research_plan_item": 2,
        "mission_id": 28464,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "generated_by": "benchmarks/verified/suboff_sail_resistance/build_dtrc_benchmark.py",
        "anchor": {
            **ANCHOR,
            **a,
            "traceability_note": (
                "External anchor quantities are the Table 14 row (verbatim in-repo "
                "transcription with report page 23 and DOI) and the DTRC wetted area "
                "5.998 m2 (Table 1 of the locked reference set, refs_lock.json::"
                "S1_Table1_verbatim). The primary PDF could not be re-opened in this "
                "offline environment; provenance is the frozen in-repo transcription, "
                "whose area value is independently reproduced by the analytic "
                "surface-of-revolution quadrature suboff_analytic_wetted_area "
                "(0.31576 L^2) to 0.08%."
            ),
        },
        "ladder_protocol": {
            "tiers_L_cells_per_hull_length": TIERS,
            "domain_padding": [1.0, 4.0, 1.0, 1.0, 1.0, 1.0],
            "lattice": "D3Q19",
            "collision": "mrt",
            "subgrid_model": "none",
            "friction_estimator": "standard",
            "steps": "150*L",
            "force_window": "last 1000 samples (last 10000 steps)",
            "reference_area": (
                "bare-hull analytic surface-of-revolution area 0.31576*L_lb^2 "
                "(matches the DTRC WSA 5.998 m2 to 0.08%)"
            ),
            "Re_matching": "nu_lb = u_lb*L/Re_anchor with u_lb = 0.05 (Re exact by construction)",
            "protocol_reference": "gci_v4_prereg.md (frozen before any tier was run)",
        },
        "tiers": tiers,
        "criteria": {
            "C1_finest_lt_3pct": {
                "statement": "finest tier |C_T - DTRC anchor| < 3%",
                "finest_tier": finest,
                "finest_err_pct": tiers[finest]["cd_total_err_vs_dtrc_pct"],
                "pass": g1,
            },
            "C2_abs_err_nonincreasing": {
                "statement": "|err| non-increasing L96 -> L112 -> L128",
                "abs_err_pct": {f"L{L}": abs_errs[i] for i, L in enumerate(TIERS)},
                "pass": g2,
            },
            "C4_re_match_2pct": {
                "statement": "per-tier Re within 2% of the anchor Re",
                "re_rel_dev_pct": {f"L{L}": tiers[L]["Re_rel_dev_pct"] for L in TIERS},
                "pass": all_re_ok,
            },
            "protocol_fully_executed": {
                "statement": "all tiers executed the full frozen 150*L steps",
                "pass": all_complete,
            },
        },
        "per_tier_lt_3pct_answer": {
            f"L{L}": {
                "cd_total": tiers[L]["cd_total"],
                "err_pct": tiers[L]["cd_total_err_vs_dtrc_pct"],
                "lt_3pct": tiers[L]["err_lt_3pct"],
                "answer": f"{'YES' if tiers[L]['err_lt_3pct'] else 'NO'} — |err| = "
                          f"{abs(tiers[L]['cd_total_err_vs_dtrc_pct']):.4f}% "
                          f"{'<' if tiers[L]['err_lt_3pct'] else '>='} 3%",
            }
            for L in TIERS
        },
        "verdict": verdict,
        "verdict_note": verdict_note,
        "honesty_disclosures": [
            "All C_T values are read programmatically from the per-tier raw records "
            "(paths + sha256 in tiers[*].record_path/record_sha256); zero hand transcription.",
            "The anchor C_T and Re are recomputed here from the frozen verbatim Table 14 "
            "row (same formula as gci_v4_run.py::anchor_numbers); the primary PDF is not "
            "reachable offline, so the anchor is a second-hand in-repo transcription "
            "(grade C, see benchmarks/anchors/dtrc-suboff-1989.json).",
            "If any tier's steps_executed < steps_requested, its C_T is a transient-state "
            "value from a truncated run and must not be read as a converged result.",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"wrote {out_path}")
    print(f"verdict={verdict}")
    for L in TIERS:
        t = tiers[L]
        print(f"  L{L}: Cd_total={t['cd_total']:.6e} err={t['cd_total_err_vs_dtrc_pct']:+.4f}% "
              f"(<3%: {t['err_lt_3pct']}) steps={t['steps_executed']}/{t['steps_requested']}")


if __name__ == "__main__":
    main()
