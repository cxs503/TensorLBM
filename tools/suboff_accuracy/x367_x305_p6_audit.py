#!/usr/bin/env python3
"""X367 — Independent audit of X305 P6: AMR validate() ct_reference guard.

Zero-shared: re-implements the AST scan and runtime test from scratch.
Does not import or call X305's audit code.

Audits: SuboffAMRWallModelConfig.validate() in
  src/tensorlbm/suboff_amr_wallmodel_runner.py

Finds:
  F1: Does validate() mention ct_reference at all?
  F2: Does validate() reject BARE_HULL with ct_reference=0.003667?
  F3: What is the default ct_reference value?
  F4: Does the default config pass validate() when hull_type=BARE_HULL?
"""

from __future__ import annotations

import ast
import json
import pathlib
import sys

_REPO = pathlib.Path(__file__).resolve().parent.parent.parent
_AMR_SRC = _REPO / "src" / "tensorlbm" / "suboff_amr_wallmodel_runner.py"

# AFF-1 and AFF-8 anchors from protocol
AFF1_REF = 0.003142
AFF8_REF = 0.003667


def ast_scan_ct_reference_in_validate(src: pathlib.Path) -> dict:
    """AST-scan validate() method for ct_reference mentions."""
    source = src.read_text(encoding="utf-8")
    tree = ast.parse(source)

    # Find SuboffAMRWallModelConfig class
    config_class = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "SuboffAMRWallModelConfig":
            config_class = node
            break

    if config_class is None:
        return {"error": "SuboffAMRWallModelConfig class not found"}

    # Find validate method
    validate_method = None
    for item in config_class.body:
        if isinstance(item, ast.FunctionDef) and item.name == "validate":
            validate_method = item
            break

    if validate_method is None:
        return {"error": "validate() method not found"}

    # AST-scan for ct_reference in validate body
    ct_reference_nodes = []
    for node in ast.walk(validate_method):
        if isinstance(node, ast.Attribute):
            if node.attr == "ct_reference":
                ct_reference_nodes.append(
                    {
                        "line": node.lineno,
                        "col": node.col_offset,
                        "parent_type": type(node.value).__name__,
                    }
                )
        elif isinstance(node, ast.Name):
            if node.id == "ct_reference":
                ct_reference_nodes.append(
                    {
                        "line": node.lineno,
                        "col": node.col_offset,
                        "parent_type": "Name",
                    }
                )

    # Also check string literals for "ct_reference" mentions
    string_mentions = []
    for node in ast.walk(validate_method):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "ct_reference" in node.value.lower():
                string_mentions.append(
                    {
                        "line": node.lineno,
                        "text": node.value[:80],
                    }
                )

    return {
        "validate_method_line": validate_method.lineno,
        "validate_method_end_line": validate_method.end_lineno,
        "total_lines": validate_method.end_lineno - validate_method.lineno + 1,
        "ct_reference_attribute_mentions": len(ct_reference_nodes),
        "ct_reference_nodes": ct_reference_nodes,
        "string_mentions": string_mentions,
        "mentions_ct_reference": len(ct_reference_nodes) > 0 or len(string_mentions) > 0,
    }


def runtime_test(src: pathlib.Path) -> dict:
    """Runtime test: import and call validate() with various configs."""
    # Add src to path
    src_dir = src.parent.parent
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    results = {}

    try:
        from tensorlbm.suboff_amr_wallmodel_runner import SuboffAMRWallModelConfig

        # Test 1: Default config (hull_type defaults to FULL, ct_reference defaults to 0.003667)
        try:
            default_cfg = SuboffAMRWallModelConfig()
            default_cfg.validate()
            results["default_config_passes"] = True
            results["default_hull_type"] = default_cfg.hull_type
            results["default_ct_reference"] = default_cfg.ct_reference
        except Exception as e:
            results["default_config_passes"] = False
            results["default_config_error"] = str(e)

        # Test 2: BARE_HULL with default ct_reference (0.003667 = AFF-8)
        try:
            bare_aff8 = SuboffAMRWallModelConfig(
                hull_type="BARE_HULL",
                ct_reference=AFF8_REF,
            )
            bare_aff8.validate()
            results["bare_hull_aff8_passes"] = True
        except ValueError as e:
            results["bare_hull_aff8_passes"] = False
            results["bare_hull_aff8_error"] = str(e)

        # Test 3: BARE_HULL with AFF-1 reference
        try:
            bare_aff1 = SuboffAMRWallModelConfig(
                hull_type="BARE_HULL",
                ct_reference=AFF1_REF,
            )
            bare_aff1.validate()
            results["bare_hull_aff1_passes"] = True
        except ValueError as e:
            results["bare_hull_aff1_passes"] = False
            results["bare_hull_aff1_error"] = str(e)

        # Test 4: FULL with ct_reference=0.003667
        try:
            full_aff8 = SuboffAMRWallModelConfig(
                hull_type="FULL",
                ct_reference=AFF8_REF,
            )
            full_aff8.validate()
            results["full_hull_aff8_passes"] = True
        except ValueError as e:
            results["full_hull_aff8_passes"] = False
            results["full_hull_aff8_error"] = str(e)

        # Test 5: Check default value in dataclass
        results["default_ct_reference_value"] = SuboffAMRWallModelConfig.__dataclass_fields__[
            "ct_reference"
        ].default

    except ImportError as e:
        results["import_error"] = str(e)

    return results


def main():
    audit = {
        "lane": "X367",
        "kind": "audit",
        "target": "X305 P6 — AMR validate() ct_reference guard",
        "created_at": "2027-01-02T06:00:00+00:00",
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0,
        "ct_normalization": "N/A (static audit)",
        "stationarity": "N/A (static audit)",
    }

    # Part A: AST scan
    print("=== Part A: AST scan ===")
    ast_result = ast_scan_ct_reference_in_validate(_AMR_SRC)
    audit["ast_scan"] = ast_result
    print(f"  validate() at line {ast_result.get('validate_method_line', 'N/A')}")
    print(f"  ct_reference mentions: {ast_result.get('mentions_ct_reference', False)}")
    print(f"  Attribute mentions: {ast_result.get('ct_reference_attribute_mentions', 0)}")
    print(f"  String mentions: {ast_result.get('string_mentions', [])}")

    # Part B: Runtime test
    print("\n=== Part B: Runtime test ===")
    rt_result = runtime_test(_AMR_SRC)
    audit["runtime_test"] = rt_result
    for k, v in rt_result.items():
        print(f"  {k}: {v}")

    # Part C: Verdict
    print("\n=== Part C: Verdict ===")
    mentions_ct = ast_result.get("mentions_ct_reference", False)
    bare_aff8_passes = rt_result.get("bare_hull_aff8_passes", None)

    if not mentions_ct:
        verdict = "defect_live"
        print("  P6: AMR defect LIVE — validate() does NOT mention ct_reference")
    elif bare_aff8_passes is True:
        verdict = "defect_live"
        print(
            "  P6: AMR defect LIVE — validate() mentions ct_reference but does NOT reject BARE_HULL+AFF8"
        )
    elif bare_aff8_passes is False:
        verdict = "defect_fixed"
        print("  P6: AMR defect FIXED — validate() rejects BARE_HULL+AFF8")
    else:
        verdict = "not_run"
        print("  P6: NOT RUN — runtime test failed")

    audit["predictions"] = {
        "P6_amr_defect_live": {
            "prediction": "defect_live",
            "verdict": verdict,
            "amr_validate_mentions_ct_reference": mentions_ct,
            "bare_hull_aff8_rejected": not bare_aff8_passes
            if bare_aff8_passes is not None
            else None,
        }
    }

    # Part D: Findings
    findings = []
    if not mentions_ct:
        findings.append(
            {
                "id": "X367-F1",
                "severity": "HIGH",
                "title": "validate() has zero ct_reference checks",
                "evidence": {
                    "ast_ct_reference_mentions": 0,
                    "validate_method_line": ast_result.get("validate_method_line"),
                    "validate_method_end_line": ast_result.get("validate_method_end_line"),
                },
                "reproduction": "AST scan of validate() body finds 0 ct_reference attribute or string mentions",
                "impact": "BARE_HULL configs with wrong ct_reference (e.g. AFF-8=0.003667) pass validation silently",
            }
        )
    elif bare_aff8_passes is True:
        findings.append(
            {
                "id": "X367-F1",
                "severity": "MEDIUM",
                "title": "validate() mentions ct_reference but does not reject BARE_HULL+AFF8",
                "evidence": {
                    "bare_hull_aff8_passes": True,
                    "ast_mentions": ast_result.get("ct_reference_attribute_mentions", 0),
                },
                "reproduction": "Runtime: BARE_HULL with ct_reference=0.003667 passes validate()",
                "impact": "Partial guard — some wrong ct_reference values may slip through",
            }
        )

    audit["findings"] = findings
    audit["verdict"] = verdict

    # Write outputs
    out_json = _REPO / "docs" / "suboff_accuracy" / "X367_x305_p6_audit.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False, sort_keys=False) + "\n", encoding="utf-8"
    )

    # Write markdown
    md_lines = [
        "# X367 findings — independent audit of X305 P6 (AMR validate() ct_reference guard)",
        "",
        f"## {audit['created_at']} — verdict: {verdict.upper()}",
        "",
        "### Scope",
        "",
        "- Zero-shared: re-implemented AST scan and runtime test from scratch",
        "- Does not import or call X305's audit code",
        "- 0 solver steps, 0 remote jobs, 0 GPU, 0 node-hours",
        "",
        "### Part A: AST Scan",
        "",
        f"- `validate()` method: line {ast_result.get('validate_method_line', 'N/A')}–{ast_result.get('validate_method_end_line', 'N/A')} ({ast_result.get('total_lines', 'N/A')} lines)",
        f"- ct_reference attribute mentions: {ast_result.get('ct_reference_attribute_mentions', 0)}",
        f"- ct_reference string mentions: {len(ast_result.get('string_mentions', []))}",
        f"- **mentions_ct_reference**: {mentions_ct}",
        "",
    ]
    if ast_result.get("ct_reference_nodes"):
        md_lines.append("#### ct_reference attribute nodes:")
        for node in ast_result["ct_reference_nodes"]:
            md_lines.append(f"- line {node['line']}: {node['parent_type']}")
    if ast_result.get("string_mentions"):
        md_lines.append("#### ct_reference string mentions:")
        for sm in ast_result["string_mentions"]:
            md_lines.append(f"- line {sm['line']}: `{sm['text']}`")

    md_lines.extend(
        [
            "",
            "### Part B: Runtime Test",
            "",
        ]
    )
    for k, v in rt_result.items():
        md_lines.append(f"- `{k}`: `{json.dumps(v, ensure_ascii=False)[:200]}`")

    md_lines.extend(
        [
            "",
            "### Part C: Verdict",
            "",
            f"- **P6 (AMR defect live)**: `{verdict}`",
            f"- validate() mentions ct_reference: {mentions_ct}",
            f"- BARE_HULL + ct_reference=0.003667 rejected: {not bare_aff8_passes if bare_aff8_passes is not None else 'N/A'}",
            "",
        ]
    )

    if findings:
        md_lines.append("### Findings")
        md_lines.append("")
        for f in findings:
            md_lines.append(f"#### {f['id']} ({f['severity']}) {f['title']}")
            md_lines.append("")
            md_lines.append(f"- Evidence: `{json.dumps(f['evidence'], ensure_ascii=False)[:500]}`")
            md_lines.append(f"- Reproduction: {f['reproduction']}")
            md_lines.append(f"- Impact: {f['impact']}")
            md_lines.append("")

    md_lines.extend(
        [
            "### Independence and Limitations",
            "",
            "- AST scan: independent re-implementation, no dependency on X305 code",
            "- Runtime test: imports from current main; may differ if main has been updated",
            "- Did not test: other hull types (WITH_SAIL), other ct_reference values, edge cases",
            "- Did not test: consumer-side integration (does the guard actually prevent wrong C_T?)",
            "",
            "### Disposition",
            "",
            f"- **{verdict.upper()}** — {'Defect confirmed: validate() does not guard ct_reference for BARE_HULL' if verdict == 'defect_live' else 'Defect appears fixed on current main'}",
            "",
        ]
    )

    out_md = _REPO / "docs" / "suboff_accuracy" / "X367_x305_p6_audit.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Print brief
    brief = {
        "verdict": verdict,
        "mentions_ct_reference": mentions_ct,
        "bare_hull_aff8_passes": bare_aff8_passes,
        "n_findings": len(findings),
    }
    print(json.dumps(brief, indent=2))
    return 0 if verdict == "defect_live" else 1


if __name__ == "__main__":
    sys.exit(main())
