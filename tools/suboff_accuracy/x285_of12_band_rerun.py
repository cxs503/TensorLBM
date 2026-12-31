#!/usr/bin/env python3
"""X285 verification-debt re-run of the X181 OF12 reference band.

Pure recomputation on the current checkout (no solver step, no remote job):

1. Re-run ``x181_of12_band.py`` into a scratch output file.
2. Independently recompute the conversion arithmetic (frontal-area Cd to
   wetted-area C_T, force, deviation from the 87.40 N reference, band
   statistics) from the raw source JSON without reusing x181 functions.
3. Diff the re-run output against the committed ``X181_of12_band.json``
   field by field (numeric leaves, relative tolerance 1e-12).
4. Attribute any mismatch to input-file drift via sha256 when possible.

Emits ``docs/suboff_accuracy/X285_of12_band_rerun.json`` and
``docs/suboff_accuracy/X285_of12_band_rerun.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

SCHEMA = "suboff-x285-of12-band-rerun/v1"
REL_TOL = 1e-12
LANE = "X285"
TARGET_LANE = "X181"

COMMITTED_BAND = "docs/suboff_accuracy/X181_of12_band.json"
SOURCE_JSON = "docs/suboff_accuracy/X181_of12_band_source.json"
X181_TOOL = "tools/suboff_accuracy/x181_of12_band.py"
OUT_JSON = "docs/suboff_accuracy/X285_of12_band_rerun.json"
OUT_MD = "docs/suboff_accuracy/X285_of12_band_rerun.md"

# Frozen normalization inputs (as recorded in the committed X181 band JSON).
D_M = 0.508
RHO_KG_M3 = 998.2
U_M_S = 3.046
S_ANALYTIC_M2 = 5.991554683620843
F_REF_N = 87.4
CT_REF_CASE = 0.0031420662705313055


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def rel_diff(a: float, b: float) -> float:
    if a == b:
        return 0.0
    denom = max(abs(a), abs(b))
    if denom == 0.0:
        return 0.0 if a == b else float("inf")
    return abs(a - b) / denom


def numeric_leaves(obj: Any, prefix: str = "") -> dict[str, float]:
    """Flatten numeric leaves to {dotted.path: value}."""
    out: dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(numeric_leaves(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(numeric_leaves(v, f"{prefix}[{i}]"))
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)):
        out[prefix] = float(obj)
    return out


def diff_numeric(a: dict[str, float], b: dict[str, float], tol: float) -> dict[str, Any]:
    common = sorted(set(a) & set(b))
    only_a = sorted(set(a) - set(b))
    only_b = sorted(set(b) - set(a))
    mismatches = []
    max_rel = 0.0
    for p in common:
        d = rel_diff(a[p], b[p])
        max_rel = max(max_rel, d)
        if d > tol:
            mismatches.append({"path": p, "committed": a[p], "rerun": b[p], "rel_diff": d})
    return {
        "n_numeric_compared": len(common),
        "max_rel_diff": max_rel,
        "mismatches": mismatches,
        "paths_only_in_committed": only_a,
        "paths_only_in_rerun": only_b,
    }


def independent_recompute(source: dict[str, Any], rerun: dict[str, Any]) -> dict[str, Any]:
    """Recompute conversion arithmetic from raw source records only."""
    a_frontal = math.pi * D_M ** 2 / 4.0
    q_dyn = 0.5 * RHO_KG_M3 * U_M_S ** 2
    of12 = []
    standalone = []
    for rec in source["records"]:
        cd = float(rec["values"]["Cd"])
        f_n = cd * q_dyn * a_frontal
        ct = cd * a_frontal / S_ANALYTIC_M2
        row = {
            "record_id": rec["record_id"],
            "Cd_frontal": cd,
            "F_N_recomputed": f_n,
            "C_T_wetted_recomputed": ct,
            "dev_from_87_40_N_pct_recomputed": (f_n - F_REF_N) / F_REF_N * 100.0,
        }
        if rec["solver"] == "OpenFOAM Foundation 12":
            of12.append(row)
        else:
            standalone.append(row)

    # Compare against the re-run output records.
    rerun_of12 = {r["record_id"]: r for r in rerun["openfoam12_band"]["records"]}
    rerun_standalone = {r["record_id"]: r for r in rerun["standalone_band"]["records"]}
    max_rel = 0.0
    per_record = []
    for row in of12:
        r = rerun_of12[row["record_id"]]
        d1 = rel_diff(row["F_N_recomputed"], r["F_N"])
        d2 = rel_diff(row["C_T_wetted_recomputed"], r["C_T_wetted_SP0"])
        d3 = rel_diff(row["dev_from_87_40_N_pct_recomputed"], r["relative_deviation_from_87_40_N_pct"])
        max_rel = max(max_rel, d1, d2, d3)
        per_record.append({**row, "rel_diff_F": d1, "rel_diff_CT": d2, "rel_diff_dev_pct": d3})
    for row in standalone:
        r = rerun_standalone[row["record_id"]]
        d1 = rel_diff(row["F_N_recomputed"], r["F_N_recomputed_from_Cd"])
        max_rel = max(max_rel, d1)
        per_record.append({**row, "rel_diff_F": d1, "rel_diff_CT": None, "rel_diff_dev_pct": None})

    cts = [r["C_T_wetted_recomputed"] for r in of12]
    ct_min, ct_max = min(cts), max(cts)
    center = 0.5 * (ct_min + ct_max)
    width = ct_max - ct_min
    band = {
        "n_records": len(cts),
        "C_T_min": ct_min,
        "C_T_max": ct_max,
        "C_T_center": center,
        "C_T_width": width,
        "C_T_width_pct_of_center": width / center * 100.0,
        "center_dev_from_exp_anchor_pct": (center - CT_REF_CASE) / CT_REF_CASE * 100.0,
        "re_policy": (
            "RANS band at Re_L=1.3218e7 vs LBM main anchor Re_L=1.1647e7: "
            "side-by-side deviation only, no Re correction, no validation verdict."
        ),
    }
    return {
        "frontal_area_m2": a_frontal,
        "dynamic_pressure_pa": q_dyn,
        "records": per_record,
        "max_rel_diff_vs_rerun": max_rel,
        "band_of12_wetted": band,
    }


def input_drift(committed: dict[str, Any], root: Path) -> dict[str, Any]:
    rows = []
    for key, meta in committed.get("inputs", {}).items():
        if not isinstance(meta, dict) or "path" not in meta or "sha256" not in meta:
            continue
        p = root / meta["path"]
        cur = sha256_file(p) if p.exists() else None
        rows.append(
            {
                "input": key,
                "path": meta["path"],
                "committed_sha256": meta["sha256"],
                "current_sha256": cur,
                "changed": cur != meta["sha256"],
            }
        )
    return {"inputs": rows, "n_changed": sum(1 for r in rows if r["changed"])}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".", help="repository root")
    ap.add_argument("--scratch", default=None, help="scratch output for the x181 re-run")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()

    committed = load_json(root / COMMITTED_BAND)
    source = load_json(root / SOURCE_JSON)

    scratch = Path(args.scratch) if args.scratch else root / ".x285_rerun_scratch.json"
    proc = subprocess.run(
        [sys.executable, str(root / X181_TOOL), "--output", str(scratch)],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=600,
    )
    rerun = load_json(scratch) if proc.returncode == 0 else None

    drift = input_drift(committed, root)
    diff = (
        diff_numeric(numeric_leaves(committed), numeric_leaves(rerun), REL_TOL)
        if rerun is not None
        else {"n_numeric_compared": 0, "max_rel_diff": None, "mismatches": [],
              "paths_only_in_committed": [], "paths_only_in_rerun": [],
              "note": "rerun failed; no diff computed"}
    )
    indep = independent_recompute(source, rerun) if rerun is not None else None

    # Verdict against the prereg falsification condition.
    verdict = "FAIL"
    reasons = []
    if proc.returncode != 0:
        reasons.append(f"rerun exit={proc.returncode}")
    elif diff["mismatches"]:
        changed_paths = {r["path"] for r in drift["inputs"] if r["changed"]}
        unexplained = [
            m for m in diff["mismatches"]
            if not any(cp and (m["path"].startswith(cp.split(".")[0]) or cp in m["path"]) for cp in changed_paths)
        ]
        if unexplained:
            reasons.append(f"{len(unexplained)} unexplained numeric mismatches > {REL_TOL:g}")
        else:
            reasons.append("all mismatches attributable to changed inputs")
    if indep is not None and indep["max_rel_diff_vs_rerun"] > REL_TOL:
        reasons.append(f"independent recompute max rel diff {indep['max_rel_diff_vs_rerun']:.3e} > {REL_TOL:g}")
    if not reasons:
        verdict = "PASS"
    elif all("attributable" in r for r in reasons):
        verdict = "PASS_WITH_INPUT_DRIFT"

    evidence = {
        "schema": SCHEMA,
        "lane": LANE,
        "target_lane": TARGET_LANE,
        "scope": {
            "solver_runs": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_validation_verdict": None,
        },
        "rerun": {
            "tool": X181_TOOL,
            "exit_code": proc.returncode,
            "stdout_tail": proc.stdout[-400:] if proc.stdout else "",
            "stderr_tail": proc.stderr[-400:] if proc.stderr else "",
            "scratch_sha256": sha256_file(scratch) if scratch.exists() else None,
        },
        "input_drift": drift,
        "diff_committed_vs_rerun": diff,
        "independent_recompute": indep,
        "verdict": verdict,
        "verdict_reasons": reasons,
        "tolerance": {"rel": REL_TOL},
    }
    out_json = root / OUT_JSON
    out_json.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md = render_md(evidence)
    (root / OUT_MD).write_text(md, encoding="utf-8")
    print(f"verdict={verdict} exit={proc.returncode} "
          f"n_compared={diff['n_numeric_compared']} max_rel={diff['max_rel_diff']} "
          f"indep_max_rel={indep['max_rel_diff_vs_rerun'] if indep else None} "
          f"inputs_changed={drift['n_changed']}")
    return 0 if verdict in ("PASS", "PASS_WITH_INPUT_DRIFT") else 1


def render_md(ev: dict[str, Any]) -> str:
    d = ev["diff_committed_vs_rerun"]
    indep = ev["independent_recompute"]
    band = indep["band_of12_wetted"] if indep else {}
    lines = [
        f"# {ev['lane']} — verification-debt re-run of {ev['target_lane']} OF12 reference band",
        "",
        "Pure recomputation on the current checkout: re-run of the X181 band tool plus an",
        "independent recompute of the conversion arithmetic (no solver step, no remote job).",
        "",
        "## Verdict",
        "",
        f"- verdict: **{ev['verdict']}** (tolerance rel <= {ev['tolerance']['rel']:g})",
        *[f"- reason: {r}" for r in ev["verdict_reasons"]],
        f"- re-run exit code: {ev['rerun']['exit_code']}",
        "",
        "## Input drift (committed sha256 vs current)",
        "",
        "| input | path | changed |",
        "|---|---|---|",
    ]
    for r in ev["input_drift"]["inputs"]:
        lines.append(f"| {r['input']} | `{r['path']}` | {'YES' if r['changed'] else 'no'} |")
    lines += [
        "",
        "## Committed vs re-run (numeric leaves)",
        "",
        f"- numeric fields compared: {d['n_numeric_compared']}",
        f"- max relative diff: {d['max_rel_diff']}",
        f"- mismatches > tol: {len(d['mismatches'])}",
    ]
    for m in d["mismatches"][:20]:
        lines.append(f"  - `{m['path']}`: committed={m['committed']!r} rerun={m['rerun']!r} rel={m['rel_diff']:.3e}")
    if d["paths_only_in_committed"]:
        lines.append(f"- paths only in committed: {d['paths_only_in_committed'][:10]}")
    if d["paths_only_in_rerun"]:
        lines.append(f"- paths only in re-run: {d['paths_only_in_rerun'][:10]}")
    lines += [
        "",
        "## Independent recompute (raw source JSON, no x181 functions)",
        "",
        f"- frontal area pi*D^2/4 (D={D_M} m): {indep['frontal_area_m2']:.12f} m^2",
        f"- dynamic pressure 0.5*rho*U^2 (rho={RHO_KG_M3}, U={U_M_S}): {indep['dynamic_pressure_pa']:.6f} Pa",
        f"- max rel diff vs re-run output: {indep['max_rel_diff_vs_rerun']:.3e}",
        "",
        "| record | Cd_frontal | F_N (recomputed) | C_T wetted (recomputed) | dev vs 87.40 N % |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in indep["records"]:
        dev = r["dev_from_87_40_N_pct_recomputed"]
        lines.append(
            f"| {r['record_id']} | {r['Cd_frontal']:.9f} | {r['F_N_recomputed']:.9f} "
            f"| {r['C_T_wetted_recomputed']:.15f} | {dev:.6f} |"
        )
    lines += [
        "",
        "## Band summary (4 OF12 meshes, wetted-area basis)",
        "",
        f"- C_T min/max: {band.get('C_T_min'):.15f} / {band.get('C_T_max'):.15f}",
        f"- center: {band.get('C_T_center'):.15f}; width: {band.get('C_T_width'):.3e} "
        f"({band.get('C_T_width_pct_of_center'):.4f}% of center)",
        f"- center deviation from experimental anchor {CT_REF_CASE}: "
        f"{band.get('center_dev_from_exp_anchor_pct'):+.4f}%",
        f"- {band.get('re_policy')}",
        "",
        "## Scope and limits",
        "",
        "- 0 solver steps, 0 remote jobs, 0 GPU jobs; no physical validation verdict is claimed.",
        "- The RANS band and the LBM main anchor differ in Reynolds number; the deviation above",
        "  is reported side by side only (reference qualification: RANS k/omega first-order,",
        "  four converged meshes, Re_L=1.3218e7; experimental anchor is the in-repo transcription",
        "  of Liu & Huang 1998 Table 14, grade C).",
        "- Pending independent review; the executor does not self-approve.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
