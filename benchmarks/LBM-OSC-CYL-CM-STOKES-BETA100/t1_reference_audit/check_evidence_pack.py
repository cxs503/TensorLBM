#!/usr/bin/env python3
"""Machine check for the T1 evidence pack and audit JSON (m33635).

Checks:
  * both target artifacts exist and parse;
  * the reference is independently recomputed (fresh scipy call) and all stored
    recomputation routes agree to <=1e-12;
  * every convention has a formula and a resolvable code/JSON anchor;
  * geometry and beta/KC/Re recomputations match the stored verdict;
  * harmonic-decomposition and estimator identity checks pass;
  * the momentum-budget audit agrees with E1 within 1%;
  * every error-table row reproduces the verdict arithmetic;
  * >=5 literature records carry a non-empty verbatim quote (>=5 abstracts)
    and a quantitative-dialogue string, and quotes match literature_records.json;
  * the evidence pack contains all required sections, the explicit <3% answer,
    all key numbers (formatted from JSON) and the four figures;
  * the benchmark source files are unchanged (SHA256);
  * no evo1-* reference appears.

Writes ``data/evidence_pack_check.json`` and exits non-zero on any failure.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))

AUDIT_PATH = HERE / "data" / "t1_reference_audit.json"
LIT_PATH = HERE / "data" / "literature_records.json"
BUDGET_PATH = HERE / "data" / "momentum_budget_audit.json"
PACK_PATH = HERE / "evidence_pack.md"
OUT = HERE / "data" / "evidence_pack_check.json"
VERDICT_PATH = REPO / "benchmarks" / "LBM-OSC-CYL-CM-STOKES-BETA100" / "verdict.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    # 1-2 artifacts
    audit = json.loads(AUDIT_PATH.read_text()) if AUDIT_PATH.exists() else {}
    pack = PACK_PATH.read_text() if PACK_PATH.exists() else ""
    add(
        "artifact_audit_json_exists",
        bool(audit) and audit.get("schema") == "t1_reference_audit/v1",
        str(AUDIT_PATH.relative_to(REPO)),
    )
    add(
        "artifact_evidence_pack_exists",
        PACK_PATH.exists() and len(pack) > 5000,
        f"{len(pack)} bytes",
    )

    # 3-4 reference
    rr = audit.get("reference_recomputation", {})
    from scipy.special import kv

    k = math.sqrt(math.pi * 100.0 / 2.0)
    z = complex(k, k)
    fresh = 1 + 4 * kv(1, z) / (z * kv(0, z))
    exact = float(rr.get("exact_highprec_C_I", float("nan")))
    add(
        "reference_fresh_scipy_matches_json",
        abs(fresh.real - exact) <= 1e-12
        and abs((-fresh.imag) - float(rr.get("exact_highprec_C_Q", 0.0))) <= 1e-12,
        f"fresh={fresh.real:.15f} json={exact:.15f}",
    )
    methods = rr.get("methods", [])
    add(
        "reference_four_way_agreement",
        bool(rr.get("pass"))
        and len(methods) >= 3
        and float(rr.get("max_abs_diff_across_methods", 9.0)) <= 1e-12
        and all(float(m["abs_diff_vs_highprec"]) <= 1e-12 for m in methods),
        f"max_diff={rr.get('max_abs_diff_across_methods')}",
    )
    declared = float(audit["headline"]["declared_reference_C_I"])
    add(
        "declared_rounding_consistent",
        abs(declared - 1.1596) == 0.0
        and abs(float(rr.get("declared_rounding_rel_diff", 1.0)) - abs(declared - exact) / exact)
        < 1e-15,
        f"rel={rr.get('declared_rounding_rel_diff')}",
    )

    # 5 anchors / formulas
    conventions = audit.get("conventions", {})
    missing_formula = [
        k
        for k, v in conventions.items()
        if isinstance(v, dict)
        and k not in ("checks",)
        and not (v.get("formula") or v.get("definition"))
    ]
    bad_anchors = []
    all_anchors = []
    for k, v in conventions.items():
        if not isinstance(v, dict):
            continue
        anchors = list(v.get("anchors", []))
        if v.get("anchor"):
            anchors.append(v["anchor"])
        if k == "fit_window_harmonic_model":
            anchors = list(v.get("anchors", []))
        for a in anchors:
            if "::" in a:
                rel = a.split("::")[0]
                all_anchors.append(rel)
                if not (REPO / rel).exists():
                    bad_anchors.append(a)
            elif ":NOT_FOUND" in a or ":MISSING" in a:
                bad_anchors.append(a)
            elif ":" in a:
                rel, line = a.rsplit(":", 1)
                all_anchors.append(rel)
                if not (REPO / rel).exists():
                    bad_anchors.append(a)
                elif line.isdigit():
                    lines = (REPO / rel).read_text().splitlines()
                    if int(line) < 1 or int(line) > len(lines) or not lines[int(line) - 1].strip():
                        bad_anchors.append(a)
            else:
                if not (REPO / a).exists():
                    bad_anchors.append(a)
    add("conventions_have_formula", len(missing_formula) == 0, f"missing={missing_formula}")
    add(
        "convention_anchors_resolve",
        len(bad_anchors) == 0 and len(all_anchors) >= 10,
        f"bad={bad_anchors}; anchor_mentions={len(all_anchors)}; files={len(set(all_anchors))}",
    )
    all_anchor_map = audit.get("anchors", {})
    add(
        "code_anchors_resolve",
        all(
            v
            and "NOT_FOUND" not in v
            and "MISSING" not in v
            and (REPO / v.rsplit(":", 1)[0]).exists()
            for v in all_anchor_map.values()
        ),
        f"n={len(all_anchor_map)}",
    )

    # 6-7 geometry / conventions
    geo_checks = audit.get("geometry_recompute", {}).get("checks_vs_verdict", {})
    add(
        "geometry_recompute_matches_verdict",
        bool(geo_checks.get("pass")),
        f"D_area_diff={geo_checks.get('D_area_abs_diff_vs_verdict')}, "
        f"D_half_diff={geo_checks.get('D_halfway_abs_diff_vs_verdict')}",
    )
    conv_checks = conventions.get("checks", {})
    add(
        "beta_kc_a0_recompute_matches_verdict",
        bool(conv_checks.get("pass")),
        f"dbeta={conv_checks.get('beta_halfway_abs_diff_vs_verdict')}, "
        f"dKC={conv_checks.get('KC_halfway_abs_diff_vs_verdict')}",
    )

    # 8-9 estimator
    est = audit.get("estimator_audit", {})
    synth = est.get("harmonic_decompose", {}).get("synthetic_checks", {})
    add(
        "harmonic_synthetic_checks_pass",
        bool(synth.get("pass"))
        and float(synth.get("max_abs_error", 1.0)) < 1e-12
        and float(synth.get("orthogonality_mean_cos_sin", 1.0)) < 1e-12,
        f"max_err={synth.get('max_abs_error')}, orth={synth.get('orthogonality_mean_cos_sin')}",
    )
    ids = est.get("inertia_coefficient", {}).get("identity_checks", {})
    add(
        "estimator_identity_checks_pass",
        bool(ids.get("pass"))
        and float(ids["wet_node_vs_legacy_abs_diff"]) < 1e-12
        and abs(
            float(ids["measured_vs_same_domain_potential_area_rel_diff"])
            - float(ids["measured_vs_same_domain_potential_halfway_rel_diff"])
        )
        < 1e-9,
        f"wet_legacy={ids.get('wet_node_vs_legacy_abs_diff')}, "
        f"same_mask_rel={ids.get('measured_vs_same_domain_potential_area_rel_diff')}",
    )

    # 10 momentum budget
    budget = json.loads(BUDGET_PATH.read_text())
    arms = budget.get("arms", [])
    add(
        "momentum_budget_audit_consistent",
        len(arms) >= 2
        and all(
            math.isfinite(a["C_I_budget_halfway"]) and math.isfinite(a["C_I_E1_halfway"])
            for a in arms
        )
        and max(float(a["C_I_budget_vs_E1_rel"]) for a in arms) < 0.01,
        f"max_rel={max(float(a['C_I_budget_vs_E1_rel']) for a in arms):.6f}",
    )

    # 11 error table vs verdict
    verdict = json.loads(VERDICT_PATH.read_text())
    got = verdict["got"]
    err_rows = audit.get("error_table", [])
    arithmetic_ok = True
    for r in err_rows:
        v = float(r["value"])
        d = float(r["reference_declared"])
        e = float(r["reference_exact_stokes"])
        arithmetic_ok &= abs(float(r["rel_error_vs_declared"]) - abs(v - d) / d) < 1e-12
        arithmetic_ok &= abs(float(r["rel_error_vs_exact"]) - abs(v - e) / e) < 1e-12
        arithmetic_ok &= bool(r["lt_10pct_tolerance"]) == (abs(v - d) / d <= 0.1)
        arithmetic_ok &= bool(r["lt_3pct"]) == (abs(v - e) / e < 0.03)
    add(
        "error_table_arithmetic_and_verdict_source",
        arithmetic_ok
        and len(err_rows) >= 10
        and abs(float(audit["headline"]["measured_C_I_E1_halfway"]) - float(got["C_I_E1_halfway"]))
        == 0.0
        and abs(float(audit["headline"]["declared_reference_C_I"]) - float(verdict["ref"]["C_I"]))
        == 0.0,
        f"rows={len(err_rows)}",
    )

    # 12-13 literature
    lit = audit.get("literature", {})
    lit_items = lit.get("items", [])
    lit_records = json.loads(LIT_PATH.read_text())
    quotes_ok = all(str(it.get("quote", "")).strip() for it in lit_items)
    abstracts = sum(
        1
        for it in lit_items
        if it.get("quote_source") in ("crossref_abstract", "openalex_abstract")
    )
    dialogue_ok = all(
        bool(it.get("quantitative_dialogue", {}).get("dialogue", "").strip()) for it in lit_items
    )
    rec_by_key = {r["key"]: r for r in lit_records["items"]}
    quotes_match = all(it["quote"] == rec_by_key[it["key"]]["quote"] for it in lit_items)
    add(
        "literature_at_least_5_with_quotes",
        len(lit_items) >= 5
        and int(lit.get("n_with_quote", 0)) >= 5
        and abstracts >= 5
        and quotes_ok
        and dialogue_ok,
        f"items={len(lit_items)}, abstracts={abstracts}, with_quote={lit.get('n_with_quote')}",
    )
    add(
        "literature_quotes_match_records_json",
        quotes_match and len(lit_records["items"]) == len(lit_items),
        f"records={len(lit_records['items'])}",
    )

    # 14-17 evidence pack content
    required_sections = [
        "① 案例介绍",
        "② 怎么做的",
        "③ 计算结果",
        "④ 结果图",
        "⑤ 注意点",
        "⑥ 误差判定",
        "⑦ 文献定量对话",
        "⑧ 机检与复现",
    ]
    missing_sec = [s for s in required_sections if s not in pack]
    add("evidence_pack_required_sections", len(missing_sec) == 0, f"missing={missing_sec}")
    key_strings = {
        "exact_C_I_15f": f"{exact:.15f}",
        "measured_C_I_10f": f"{audit['headline']['measured_C_I_E1_halfway']:.10f}",
        "rel_err_4f": f"{audit['headline']['rel_error_pct']:.4f}%",
        "D_halfway_6f": f"{audit['geometry_recompute']['D_halfway']:.6f}",
        "D_area_6f": f"{audit['geometry_recompute']['D_area']:.6f}",
        "beta_half_6f": f"{conventions['beta']['achieved_halfway']:.6f}",
        "KC_half_6f": f"{conventions['KC']['achieved_halfway']:.6f}",
        "budget_D8": f"{budget['arms'][0]['C_I_budget_halfway']:.6f}",
        "budget_D12": f"{budget['arms'][1]['C_I_budget_halfway']:.6f}",
        "lit_count": f"文献记录数 **{lit['n_items']}**",
    }
    missing_nums = [k for k, s in key_strings.items() if s not in pack]
    row_missing = [r["quantity"] for r in err_rows if f"{float(r['value']):.10f}" not in pack]
    add(
        "evidence_pack_numbers_from_json",
        len(missing_nums) == 0 and len(row_missing) == 0,
        f"missing_key={missing_nums}, missing_rows={row_missing}",
    )
    figs = [
        "fig1_reference_curve.png",
        "fig2_geometry_conventions.png",
        "fig3_error_budget.png",
        "fig4_momentum_budget.png",
    ]
    fig_ok = all(
        (HERE / "figures" / f).exists() and (HERE / "figures" / f).stat().st_size > 5000
        for f in figs
    )
    fig_ok &= all(f"figures/{f}" in pack for f in figs)
    add("evidence_pack_figures_exist", fig_ok, f"figures={figs}")
    add(
        "error_judgment_explicit",
        ("是否 <3%：否" in pack)
        and bool(audit["headline"]["lt_3pct"]) is False
        and audit["headline"]["verdict"] == "FAIL"
        and bool(audit["headline"]["lt_15pct"]) is False,
        f"headline_rel_err_pct={audit['headline']['rel_error_pct']:.4f}",
    )

    # 18 source hashes unchanged & 19 no reference change
    hash_ok = all(sha256(REPO / rel) == h for rel, h in audit["source_files_sha256"].items())
    add("benchmark_source_files_unchanged", hash_ok, f"n={len(audit['source_files_sha256'])}")
    nrc = audit.get("no_reference_or_tolerance_change", {})
    add("no_reference_or_tolerance_change", all(bool(v) for v in nrc.values()), str(nrc))

    # 20 forbidden evo1
    add(
        "no_forbidden_report_reference",
        ("evo1" not in pack.lower()) and ("evo1" not in AUDIT_PATH.read_text().lower()),
        "checked evidence_pack.md and audit json",
    )

    passed = sum(1 for c in checks if c["pass"])
    total = len(checks)
    result = {
        "schema": "t1_evidence_pack_check/v1",
        "mission_id": 33635,
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "audit_file": str(AUDIT_PATH.relative_to(REPO)),
        "evidence_pack_file": str(PACK_PATH.relative_to(REPO)),
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_fraction": passed / total if total else 0.0,
        "status": "PASS_100" if passed == total else "FAIL",
        "checks": checks,
    }
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(
        f"machine check: {passed}/{total} passed ({100.0 * result['pass_fraction']:.2f}%) -> {result['status']}"
    )
    for c in checks:
        if not c["pass"]:
            print("FAIL:", c["name"], c["detail"])
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
