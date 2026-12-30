#!/usr/bin/env python3
"""Adversarial executability audit of the X144 X52 reference repair proposal.

The audit applies the proposed patch to an in-memory copy of the real benchmark
driver, compiles it, and executes the extracted ``SuboffWallModelLesConfig``
constructor call.  It then checks a one-line, self-contained alternative that
reuses the driver's existing Table 14 kinematics and fluid constants.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import json
import math
import pathlib
import sys
from types import SimpleNamespace
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[2]
TOOLS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import x144_x52_reference_fix as x144  # noqa: E402

CASE_REL = "benchmarks/LBM-SUBOFF-BENCH/case.json"
RESULTS_REL = "benchmarks/LBM-SUBOFF-BENCH/results.json"
REFS_REL = "benchmarks/pending/suboff_highre_resistance/refs_lock.json"
SOLVER_RUN_REL = "benchmarks/LBM-SUBOFF-BENCH/solver_run.py"
SOLVER_RUNS_REL = "benchmarks/LBM-SUBOFF-BENCH/solver_runs"
EVIDENCE_REL = "docs/suboff_accuracy/X171_x144_repair_audit.json"
NOTE_REL = "docs/suboff_accuracy/X171_x144_repair_audit.md"
ANCHORS = ("A1", "A3", "A5")
MATCH_REL_TOL = 1e-12


def _load_json(rel: str, root: pathlib.Path = REPO) -> dict[str, Any]:
    return json.loads((root / rel).read_text(encoding="utf-8"))


def _source(root: pathlib.Path = REPO) -> str:
    return (root / SOLVER_RUN_REL).read_text(encoding="utf-8")


def independent_ct_reference(
    anchor_id: str, case: dict[str, Any], refs: dict[str, Any]
) -> float:
    """Recompute one bare-hull Table 14 C_T without the X144 helper."""
    from tensorlbm.suboff_reference_data import get_tow_tank_resistance_points

    spec = next(a for a in case["anchors"] if a["id"] == anchor_id)
    speed_kn = float(spec["speed_kn"])
    hit = [
        p
        for p in get_tow_tank_resistance_points("bare_hull")
        if abs(float(p.speed_knots) - speed_kn) <= 1e-9
    ]
    if len(hit) != 1:
        raise ValueError(f"anchor {anchor_id} does not select exactly one Table 14 row")
    point = hit[0]
    rho = float(refs["assumptions"]["rho"])
    wsa = float(refs["S1_Table1_verbatim"]["WSA_m2"])
    speed_mps = float(point.speed_mps)
    resistance_n = float(point.resistance_n)
    if not all(math.isfinite(v) and v > 0.0 for v in (rho, wsa, speed_mps, resistance_n)):
        raise ValueError(f"anchor {anchor_id} has non-positive or non-finite reference data")
    return resistance_n / (0.5 * rho * speed_mps * speed_mps * wsa)


def apply_one_line_patch(source_text: str) -> str:
    """Insert the self-contained reference expression used by the audit."""
    if "ct_reference=rt_n / (0.5 * rho * v_ms * v_ms * wsa)," in source_text:
        raise ValueError("source already carries the X171 one-line repair")
    anchor_line = '        mesh_source=case["hull_configuration"]["solver_mesh_source"],\n'
    if source_text.count(anchor_line) != 1:
        raise ValueError("expected exactly one SuboffWallModelLesConfig mesh_source anchor")
    insertion = "        ct_reference=rt_n / (0.5 * rho * v_ms * v_ms * wsa),\n"
    return source_text.replace(anchor_line, anchor_line + insertion, 1)


def symbol_binding_count(source_text: str, symbol: str) -> int:
    """Count AST bindings that could define ``symbol`` in module scope."""
    tree = ast.parse(source_text)
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            count += int(node.name == symbol)
        elif isinstance(node, ast.Import):
            count += sum(alias.asname == symbol or alias.name == symbol for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            count += sum(alias.asname == symbol or alias.name == symbol for alias in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id == symbol:
                    count += 1
    return count


def _constructor_call(source_text: str) -> ast.Call:
    tree = ast.parse(source_text)
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "SuboffWallModelLesConfig"
    ]
    if len(calls) != 1:
        raise ValueError(f"expected one SuboffWallModelLesConfig call, found {len(calls)}")
    return calls[0]


def execute_constructor(
    source_text: str, case: dict[str, Any], refs: dict[str, Any], anchor_id: str
) -> dict[str, Any]:
    """Execute only the patched constructor call with the driver's real inputs."""
    call = _constructor_call(source_text)
    expression = ast.fix_missing_locations(ast.Expression(body=call))

    class CaptureConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    spec = next(a for a in case["anchors"] if a["id"] == anchor_id)
    from tensorlbm.suboff_reference_data import get_tow_tank_resistance_points

    point = next(
        p
        for p in get_tow_tank_resistance_points("bare_hull")
        if abs(float(p.speed_knots) - float(spec["speed_kn"])) <= 1e-9
    )
    v_ms = float(point.speed_mps)
    rt_n = float(point.resistance_n)
    rho = float(refs["assumptions"]["rho"])
    wsa = float(refs["S1_Table1_verbatim"]["WSA_m2"])
    nu = float(refs["assumptions"]["nu_Re_reporting"])
    l_max = float(refs["S1_Table1_verbatim"]["Lmax_m"])
    namespace = {
        "SuboffWallModelLesConfig": CaptureConfig,
        "grid": case["grids"]["G1"],
        "case": case,
        "args": SimpleNamespace(
            anchor=anchor_id,
            checkpoint_interval=0,
            checkpoint_path=None,
            resume=False,
        ),
        "refs": refs,
        "re_anchor": v_ms * l_max / nu,
        "resolved_re": float(case["solver_config"]["resolved_reynolds"]),
        "cfg_case": case["solver_config"],
        "steps": int(case["grids"]["G1"]["steps"]),
        "warmup": int(case["grids"]["G1"]["warmup_steps"]),
        "fields_path": None,
        "v_ms": v_ms,
        "rt_n": rt_n,
        "rho": rho,
        "wsa": wsa,
    }
    config = eval(compile(expression, "<suboff-constructor>", "eval"), namespace)
    return config.kwargs


def _artifact_rows(root: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted((root / SOLVER_RUNS_REL).glob("*.json")):
        artifact = json.loads(path.read_text(encoding="utf-8"))
        result = artifact.get("result", {})
        rows.append(
            {
                "file": str(path.relative_to(root)),
                "run_id": artifact.get("benchmark_meta", {}).get("run_id"),
                "ct_reference": result.get("ct_reference"),
                "Ct_cv": result.get("Ct_cv"),
                "reference_error_pct": result.get("reference_error_pct"),
            }
        )
    return rows


def _unified_diff(source_text: str, patched_text: str) -> str:
    return "".join(
        difflib.unified_diff(
            source_text.splitlines(keepends=True),
            patched_text.splitlines(keepends=True),
            fromfile="a/benchmarks/LBM-SUBOFF-BENCH/solver_run.py",
            tofile="b/benchmarks/LBM-SUBOFF-BENCH/solver_run.py",
        )
    )


def build_evidence(root: pathlib.Path = REPO) -> dict[str, Any]:
    case = _load_json(CASE_REL, root)
    results = _load_json(RESULTS_REL, root)
    refs = _load_json(REFS_REL, root)
    source = _source(root)

    x144_patched = x144.apply_minimal_diff_to_source(source)
    compile(x144_patched, "<x144-patched-solver-run>", "exec")
    x144_error: dict[str, str] | None = None
    try:
        execute_constructor(x144_patched, case, refs, "A1")
    except Exception as exc:  # the exact exception type is part of the evidence
        x144_error = {"type": type(exc).__name__, "message": str(exc)}

    one_line_patched = apply_one_line_patch(source)
    compile(one_line_patched, "<x171-patched-solver-run>", "exec")
    benchmark_refs = {
        row["run_id"]: row.get("CT_ref_S0") for row in results.get("solver_runs", [])
    }
    anchor_rows = []
    for anchor_id in ANCHORS:
        kwargs = execute_constructor(one_line_patched, case, refs, anchor_id)
        repaired = float(kwargs["ct_reference"])
        independent = independent_ct_reference(anchor_id, case, refs)
        run_id = f"S0-{anchor_id}"
        benchmark = benchmark_refs.get(run_id)
        rel_diff = None if benchmark is None else abs(repaired - float(benchmark)) / abs(float(benchmark))
        anchor_rows.append(
            {
                "anchor": anchor_id,
                "run_id": run_id,
                "patched_ct_reference": repaired,
                "independent_ct_reference": independent,
                "benchmark_CT_ref_S0": benchmark,
                "rel_diff_vs_benchmark": rel_diff,
                "rel_diff_vs_independent": abs(repaired - independent) / independent,
            }
        )

    artifacts = _artifact_rows(root)
    x144_bindings = symbol_binding_count(x144_patched, "repaired_ct_reference")
    x144_string_test_blind_spot = (
        "ct_reference=repaired_ct_reference(" in x144_patched
        and x144_error is not None
        and x144_error["type"] == "NameError"
    )
    one_line_added_lines = [
        line
        for line in _unified_diff(source, one_line_patched).splitlines()
        if line.startswith("+") and not line.startswith("+++")
    ]
    checks = {
        "x144_patch_compiles": True,
        "x144_patch_raises_nameerror": bool(
            x144_error and x144_error["type"] == "NameError"
        ),
        "x144_symbol_binding_count_zero": x144_bindings == 0,
        "x144_string_test_blind_spot": x144_string_test_blind_spot,
        "four_artifacts_carry_aff8_default": len(artifacts) == 4
        and all(row["ct_reference"] == 0.003667 for row in artifacts),
        "one_line_patch_compiles": True,
        "one_line_patch_executes_three_anchors": len(anchor_rows) == 3,
        "one_line_patch_matches_benchmark_1e_12": all(
            row["rel_diff_vs_benchmark"] is not None
            and row["rel_diff_vs_benchmark"] <= MATCH_REL_TOL
            for row in anchor_rows
        ),
        "one_line_patch_matches_independent_1e_12": all(
            row["rel_diff_vs_independent"] <= MATCH_REL_TOL for row in anchor_rows
        ),
        "one_line_patch_is_one_inserted_line": len(one_line_added_lines) == 1,
    }
    a1 = next(row for row in anchor_rows if row["anchor"] == "A1")
    return {
        "lane": "X171",
        "target": "X144 X52 reference repair proposal",
        "kind": "adversarial_audit",
        "scope": "static AST plus isolated constructor execution; no solver steps",
        "x144_patch": {
            "compiles": True,
            "repaired_ct_reference_binding_count": x144_bindings,
            "execution_error": x144_error,
            "string_only_test_would_pass": x144_string_test_blind_spot,
            "diff": _unified_diff(source, x144_patched),
        },
        "artifacts": artifacts,
        "anchors": anchor_rows,
        "aff8_default_ct_reference": 0.003667,
        "a1_default_reference_bias_pct": (0.003667 / a1["patched_ct_reference"] - 1.0) * 100.0,
        "one_line_repair": {
            "diff": _unified_diff(source, one_line_patched),
            "added_lines": one_line_added_lines,
            "uses_existing_driver_bindings": ["v_ms", "rt_n", "rho", "wsa"],
        },
        "checks": checks,
        "stationarity": "not_applicable_no_solver_C_T",
        "limitations": [
            "The constructor is executed in isolation with a capture config, not the full solver.",
            "No physical C_T accuracy or stationarity claim is made.",
            "The corrected patch is a proposal; existing benchmark files are not modified.",
        ],
    }


def render_markdown(evidence: dict[str, Any]) -> str:
    x144 = evidence["x144_patch"]
    err = x144["execution_error"]
    lines = [
        "# X171 — adversarial executability audit of the X144 reference repair",
        "",
        "## Scope and method",
        "",
        "This audit challenges the X144 proposal for the X52 AFF-8/AFF-1 reference defect. "
        "It applies the proposal to the real benchmark driver in memory, compiles it, counts "
        "AST bindings for the introduced symbol, and executes the extracted constructor call. "
        "A one-line self-contained alternative is then executed for A1/A3/A5 and compared with "
        "an independent Table 14 recomputation and `results.json`.",
        "",
        "No solver steps or remote jobs were used. Statistical stationarity is not applicable "
        "because this task audits reference normalization, not a simulated C_T.",
        "",
        "## Findings",
        "",
        f"1. **High / blocking — X144 patch is not executable.** It compiles, but constructor "
        f"execution raises `{err['type']}: {err['message']}`. The patched source contains "
        f"**{x144['repaired_ct_reference_binding_count']}** imports or definitions for "
        "`repaired_ct_reference`.",
        f"2. **High / blocking — X144's string test has a false-positive invariant.** The test "
        f"only checks that `ct_reference=repaired_ct_reference(` is present; that condition is "
        f"**{str(x144['string_only_test_would_pass']).lower()}** even though execution fails.",
        "3. **Medium / provenance — the underlying X52 defect remains live.** All four bare-hull "
        "artifacts carry `ct_reference=0.003667`, the AFF-8 default, rather than the per-anchor "
        "AFF-1 reference.",
        "",
        "## Corrected one-line proposal",
        "",
        "The driver already obtains `v_ms` and `rt_n` from `anchor_speed_mps(...)` and loads "
        "`rho`/`wsa` from the reference lock before constructing the config. Therefore the repair "
        "needs no new helper or import:",
        "",
        "```diff",
        evidence["one_line_repair"]["diff"].rstrip(),
        "```",
        "",
        "## Numerical cross-check",
        "",
        "| Anchor | Patched C_T | Independent C_T | results.json C_T | Relative difference |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in evidence["anchors"]:
        lines.append(
            f"| {row['anchor']} | {row['patched_ct_reference']:.17g} | "
            f"{row['independent_ct_reference']:.17g} | {row['benchmark_CT_ref_S0']:.17g} | "
            f"{row['rel_diff_vs_benchmark']:.3g} |"
        )
    lines.extend(
        [
            "",
            f"The AFF-8 default is **{evidence['a1_default_reference_bias_pct']:.6f}%** above "
            "the correct A1 reference. This is a reference-selection bias, not a solver error.",
            "",
            "## Checks and limitations",
            "",
            f"Automated checks: **{sum(evidence['checks'].values())}/{len(evidence['checks'])}** pass.",
            "",
            "- The constructor is exercised in isolation with a capture config; the full solver was not run.",
            "- The corrected patch is documentation only and does not modify existing benchmark files.",
            "- No physical C_T accuracy, convergence, or stationarity claim is made.",
            "- Disposition: **request changes to X144**; use the self-contained one-line proposal instead.",
            "",
        ]
    )
    return "\n".join(lines)


def write_evidence(root: pathlib.Path = REPO) -> dict[str, Any]:
    evidence = build_evidence(root)
    json_path = root / EVIDENCE_REL
    md_path = root / NOTE_REL
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(evidence), encoding="utf-8")
    return evidence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--check-evidence", action="store_true")
    args = parser.parse_args(argv)
    if not args.check and not args.check_evidence:
        print(__doc__)
        return 2
    if args.check_evidence:
        recorded = json.loads((REPO / EVIDENCE_REL).read_text(encoding="utf-8"))
        recomputed = build_evidence(REPO)
        ok = recorded == recomputed
        print(json.dumps({"check": "PASS" if ok else "FAIL", "evidence": EVIDENCE_REL}))
        return 0 if ok else 1
    evidence = write_evidence(REPO)
    ok = all(evidence["checks"].values())
    print(
        json.dumps(
            {
                "check": "PASS" if ok else "FAIL",
                "x144_execution_error": evidence["x144_patch"]["execution_error"],
                "x144_binding_count": evidence["x144_patch"]["repaired_ct_reference_binding_count"],
                "artifacts_aff8": sum(
                    row["ct_reference"] == 0.003667 for row in evidence["artifacts"]
                ),
                "anchors_matched": sum(
                    row["rel_diff_vs_benchmark"] <= MATCH_REL_TOL
                    for row in evidence["anchors"]
                ),
                "checks_passed": sum(evidence["checks"].values()),
                "checks_total": len(evidence["checks"]),
            },
            ensure_ascii=False,
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
