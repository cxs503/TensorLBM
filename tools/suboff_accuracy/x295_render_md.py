#!/usr/bin/env python3
"""Render the X295 audit report from the audit JSON (no hand-copied numbers)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ENTRY_REL = "docs/suboff_accuracy/X295_x292_band_audit.json"
OUT_REL = "docs/suboff_accuracy/X295_x292_band_audit.md"


def fmt(value: Any, digits: int = 6) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if value != 0.0 and (abs(value) < 1e-4 or abs(value) >= 1e6):
            return f"{value:.6e}"
        return f"{value:.{digits}f}"
    if value is None:
        return "null"
    return str(value)


def render(audit: dict[str, Any]) -> str:
    rec = audit["recomputation"]
    d = audit["definitions"]
    sens = audit["sensitivity"]
    mut = audit.get("mutations", {})
    head = audit["headline_numbers"]
    lines: list[str] = []
    add = lines.append

    add("# X295 — independent adversarial audit of the X292 SP1 RANS reference band")
    add("")
    add(f"**Scope** — solver steps {audit['scope']['solver_steps']}, remote jobs "
        f"{audit['scope']['remote_jobs']}, GPU jobs {audit['scope']['gpu_jobs']}, node hours "
        f"{audit['scope']['node_hours']}. {audit['scope']['statement']}")
    add("")
    add("**Disposition** — the numeric content of the audited entry is reproducible and its "
        "conservative classification survives every predeclared variant; the SP1-facing "
        "documentation is incomplete and one provenance claim is stronger than the mechanism "
        "behind it. This is a reference-qualification audit, not an acceptance verdict.")
    add("")

    add("## 1 Headline numbers (recomputed independently)")
    add("")
    add("| quantity | value |")
    add("|---|---:|")
    for key in ("transfer_factor_model_B", "transfer_pct_model_B", "transfer_pct_model_A_max",
                "spread_all_over_min_pct", "spread_finest_per_solver_pct",
                "n_raw_inside_strict_3pct", "n_model_A_inside_strict_3pct",
                "n_model_B_inside_strict_3pct"):
        add(f"| `{key}` | {fmt(head[key])} |")
    add("")

    add("## 2 Input binding and reproducibility")
    add("")
    ib = audit["input_binding"]
    add(f"Inputs bound by hash: {ib['n_match']} of {ib['n_inputs']}.")
    add("")
    add("| input | recorded sha256 (first 12) | match | bytes |")
    add("|---|---|---|---:|")
    for row in ib["rows"]:
        add(f"| `{row['path']}` | `{row['recorded_sha256'][:12]}` | {fmt(row['match'])} | "
            f"{row['actual_bytes']} |")
    add("")
    rep = audit["reproducibility"]
    add(f"- audited tool in check mode: rc = {rep['check_mode']['rc']}")
    add(f"- isolated regeneration: rc = {rep['isolated_write']['rc']}, JSON byte identical = "
        f"{fmt(rep['json_byte_identical'])} ({rep['n_json_bytes']} bytes)")
    add(f"- renderer: rc = {rep['render_rc']}, Markdown byte identical = "
        f"{fmt(rep['md_byte_identical'])} ({rep['n_md_bytes']} bytes)")
    add("")

    add("## 3 Independent recomputation")
    add("")
    add(f"Fields compared: {rec['n_compared']} (numeric {rec['n_numeric']}); over tolerance: "
        f"{rec['n_over_tolerance']}; largest material relative difference "
        f"{fmt(rec['max_rel_diff'])} at `{rec['max_rel_diff_path']}`; "
        f"{rec['n_epsilon_level_differences']} fields differ only at machine-epsilon level "
        "(ratios of nearly equal quantities or quantities below the audit tolerance).")
    add("")
    if rec["over_tolerance"]:
        add("| path | mine | target | rel diff |")
        add("|---|---:|---:|---:|")
        for row in rec["over_tolerance"]:
            add(f"| `{row['path']}` | {fmt(row['mine'])} | {fmt(row['target'])} | "
                f"{fmt(row['rel_diff'])} |")
        add("")
    ef = audit["excerpt_faithfulness"]
    add(f"Transcription faithfulness: {ef['n_rows_found']} of {ef['n_records']} source records "
        "have a quoted table row that contains every transcribed cell.")
    add("")

    add("## 4 Definition and provenance audit")
    add("")
    sd = d["spread_definition"]
    add(f"- spread metric documented in JSON: {fmt(sd['documented_in_json'])}; in Markdown: "
        f"{fmt(sd['documented_in_md'])}; published value matches the convention "
        f"`{sd['matching_definition']}`")
    add("")
    add("| candidate convention | spread (%) |")
    add("|---|---:|")
    for key, value in sd["candidate_values_pct"].items():
        add(f"| `{key}` | {fmt(value)} |")
    add("")
    r3 = d["reason3_threshold"]
    add(f"- decision threshold of the third reason: {fmt(r3['decision_threshold_pct'])} %, "
        f"documented in the artifact: {fmt(r3['documented'])}; the artifact publishes the ratio to "
        f"the full strict gate ({fmt(r3['target_reports_ratio_to_full_gate'])}) instead")
    add(f"- alternative outcome class documented: {fmt(d['alternative_class_documented'])}")
    add(f"- SP1 proposal components with a basis field: "
        f"{d['sp1_components']['n_with_basis_field']} of {d['sp1_components']['n_components']}")
    g2 = d["g2_threshold"]
    add(f"- threshold {fmt(g2['value_pct'])} % is defined for: {g2['definition_subject']}; "
        f"applied to: {g2['applied_to']}; source cited in the artifact: "
        f"{fmt(g2['source_cited_in_artifact'])}")
    add(f"- upstream disclaimer about the experimental table recorded: "
        f"{fmt(d['upstream_re_statement_recorded'])}")
    rsv = d["re_self_verification"]
    add(f"- records whose Reynolds number cannot be recomputed from their own conditions: "
        f"{rsv['n_unverified']} of {rsv['n_records']} "
        f"({', '.join(rsv['unverified_record_ids'])}); flagged in the artifact: "
        f"{fmt(rsv['flagged_in_artifact'])}")
    add("")

    add("## 5 Sensitivity of the classification")
    add("")
    add("| variant | records | spread (%) | transfer (%) | class | reasons |")
    add("|---|---:|---:|---:|---|---|")
    for v in sens["variants"]:
        add(f"| `{v['variant']}` | {v['n_records']} | {fmt(v['spread_pct_over_min'], 4)} | "
            f"{fmt(v['transfer_pct'], 4)} | {v['class']} | {', '.join(v['reasons'])} |")
    add("")
    add(f"Class flips: {sens['class_flips'] if sens['class_flips'] else 'none'}")
    cb = sens["case_basis_window_counts"]
    add(f"Strict-window counts on the case wet-area basis: model A {cb['n_model_A_inside']} of "
        f"{cb['n_records']}, model B {cb['n_model_B_inside']} of {cb['n_records']}.")
    ts = sens["transfer_factor_sensitivity"]
    add(f"Transfer sensitivity: dlnC_F/dlnRe = {fmt(ts['dlnCF_dlnRe'])}; a Reynolds error of "
        f"{fmt(ts['re_error_pct_for_1pct_ct_error'], 3)} % moves the transferred C_T by 1 %.")
    add("")

    if mut:
        add("## 6 Mutation tests against the audited tool")
        add("")
        add(f"Predeclared mutations caught: {mut['n_predeclared_caught']} of "
            f"{mut['n_predeclared']}; mutations that passed silently: {mut['n_silent']}.")
        add("")
        add("| mutation | predeclared | rc | caught | output changed | note |")
        add("|---|---|---:|---|---|---|")
        for row in mut["rows"]:
            note = row["error_tail"] or row["description"]
            add(f"| `{row['mutation']}` | {fmt(row['predeclared'])} | {row['rc']} | "
                f"{fmt(row['caught_fail_closed'])} | {fmt(row['output_changed_vs_committed'])} | "
                f"{note[:120]} |")
        add("")

    add("## 7 Findings")
    add("")
    order = {"high": 0, "medium": 1, "low": 2, "info": 3}
    for f in sorted(audit["findings"], key=lambda x: (order.get(x["severity"], 9), x["id"])):
        add(f"### {f['id']} ({f['severity']}) — {f['title']}")
        add("")
        add(f"{f['statement']}")
        add("")
        add(f"- impact: {f['impact']}")
        add("- evidence:")
        for key, value in f["evidence"].items():
            if isinstance(value, (dict, list)):
                add(f"  - `{key}`: `{json.dumps(value, ensure_ascii=False)[:400]}`")
            else:
                add(f"  - `{key}`: {fmt(value)}")
        add("")

    add("## 8 Checks not run and limits")
    add("")
    add("- No flow solver was executed; no remote job was submitted.")
    add("- The upstream documents of the sister repository are not present here, so the recorded "
        "upstream file hashes could not be verified.")
    add("- The audit re-implements the published definitions; it does not re-derive the physical "
        "validity of the ITTC-1957 transfer model, which the audited entry already labels as a "
        "model-based estimate.")
    add("- This audit was produced by the same model family as the audited entry; independent "
        "review by a different model family is pending.")
    add("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    audit = json.loads((root / ENTRY_REL).read_text(encoding="utf-8"))
    text = render(audit)
    out = args.out if args.out is not None else (root / OUT_REL)
    out.write_text(text, encoding="utf-8")
    print(json.dumps({"out": out.name, "n_chars": len(text)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
