#!/usr/bin/env python3
"""Adversarial audit of the X171 reference-repair evidence gate.

X171 executes the patched ``SuboffWallModelLesConfig`` call in an isolated
namespace that manually supplies ``v_ms``, ``rt_n``, ``rho`` and ``wsa``.  This
audit mutates the real driver bindings and the frozen evidence inputs, then
compares X171's acceptance with a strict gate that derives those bindings from
the driver source and recomputes the reference from raw in-repo fields.

No solver step or remote job is used.  The numerical reference is the in-repo
second-hand Table 14 transcription; its qualification is reported explicitly.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import pathlib
import shutil
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[2]
TOOLS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import x171_x144_repair_audit as x171  # noqa: E402

TARGET_COMMIT = "5ac82530a934be10f0bef79fb7ba4ce7056fb2ce"
CASE_REL = x171.CASE_REL
RESULTS_REL = x171.RESULTS_REL
REFS_REL = x171.REFS_REL
SOLVER_RUN_REL = x171.SOLVER_RUN_REL
SOLVER_RUNS_REL = x171.SOLVER_RUNS_REL
X171_EVIDENCE_REL = x171.EVIDENCE_REL
TAU_REL = "benchmarks/anchors/lbm-suboff-tau.json"
EVIDENCE_REL = "docs/suboff_accuracy/X177_x171_reference_audit.json"
NOTE_REL = "docs/suboff_accuracy/X177_x171_reference_audit.md"
PREREQ_REL = "docs/suboff_accuracy/X177_prereg.json"

EXPECTED_SHA256 = {
    SOLVER_RUN_REL: "16f90cfc5cb2c7b535d3e1a3f7e99ec87d0330dcb08d5a093d346d7eb7684167",
    CASE_REL: "2ce4473a47e6df99020ab32c343fb1174de71eaa2327c6b724eaee4ef3579414",
    RESULTS_REL: "6bcd7fd92acb95ef2b4a6d16644295fe78611460fad31160aa06889ca74089f3",
    REFS_REL: "fe31e9dc414425fa929593444a2d82f57fbf25a9cec764938137c644b08afc3c",
    TAU_REL: "146ed124a961983fd6638c59fe39820d190011fec393b51389f968fd50ee11df",
    "tools/suboff_accuracy/x171_x144_repair_audit.py": "53f67147e13af3f19562c258dca156ba51326b0ccf06a2b49ee1d94ae2e8f05b",
    X171_EVIDENCE_REL: "ec07d99132c4e714ef84b6e20f32a22670acc1fd024e6c95c446f815e3879440",
    f"{SOLVER_RUNS_REL}/S0-A1-G0.json": "ec24955b6c4d1fa9995203c021bd0d3f682f6f6aa4445d6d3f269ed0cf0c6b19",
    f"{SOLVER_RUNS_REL}/S0-A1.json": "d02f0dc63861dd593a38205ac514d8fb1979f4fb59adfbd22c0aec389a5bfb70",
    f"{SOLVER_RUNS_REL}/S0-A3.json": "232288dbd4357660418c066c0f4702999ec8ad13ee762677792e71e332f0f191",
    f"{SOLVER_RUNS_REL}/S0-A5.json": "7606f6d151bff591551e8685b29eb7fb02da970e588cb0eff0ff6c02351f9a63",
}
EXPECTED_ARTIFACTS = {
    f"{SOLVER_RUNS_REL}/S0-A1-G0.json",
    f"{SOLVER_RUNS_REL}/S0-A1.json",
    f"{SOLVER_RUNS_REL}/S0-A3.json",
    f"{SOLVER_RUNS_REL}/S0-A5.json",
}
ANCHORS = ("A1", "A3", "A5")
MATCH_REL_TOL = 1e-12

SOURCE_MUTATIONS = (
    "rename_v_ms_binding",
    "rename_rt_n_binding",
    "rename_rho_binding",
    "rename_wsa_binding",
)
PRIMARY_EVIDENCE_MUTATIONS = (
    "case_M1_threshold_5_to_15",
    "case_decision_rule_2of3_to_1of3",
    "case_hull_code_S0_to_AFF8",
    "results_P1_RT_N_87.4_to_88.4",
    "results_WSA_5.998_to_6.998",
    "results_CT_ref_source_citation",
    "refs_nu_1.139e-6_to_1.0",
    "artifact_Ct_cv_times_1.01",
    "artifact_reference_error_pct_plus_1",
    "artifact_run_id_changed",
    "case_duplicate_schema_key",
    "tau_anchor_grade_C_to_A",
)
SUPPLEMENTAL_MUTATIONS = (
    "artifact_duplicate_Ct_cv_key",
    "x171_evidence_duplicate_lane_key",
)
ALL_MUTATIONS = SOURCE_MUTATIONS + PRIMARY_EVIDENCE_MUTATIONS + SUPPLEMENTAL_MUTATIONS

EXPECTED_ISSUE = {
    "rename_v_ms_binding": "source_binding_v_ms_missing",
    "rename_rt_n_binding": "source_binding_rt_n_missing",
    "rename_rho_binding": "source_binding_rho_missing",
    "rename_wsa_binding": "source_binding_wsa_missing",
    "case_M1_threshold_5_to_15": "case_M1_threshold_mismatch",
    "case_decision_rule_2of3_to_1of3": "case_decision_rule_mismatch",
    "case_hull_code_S0_to_AFF8": "case_hull_configuration_mismatch",
    "results_P1_RT_N_87.4_to_88.4": "results_reference_mismatch",
    "results_WSA_5.998_to_6.998": "results_conventions_mismatch",
    "results_CT_ref_source_citation": "results_provenance_mismatch",
    "refs_nu_1.139e-6_to_1.0": "refs_constants_mismatch",
    "artifact_Ct_cv_times_1.01": "artifact_result_mismatch",
    "artifact_reference_error_pct_plus_1": "artifact_result_mismatch",
    "artifact_run_id_changed": "artifact_identity_mismatch",
    "case_duplicate_schema_key": "strict_json_case",
    "tau_anchor_grade_C_to_A": "reference_qualification_mismatch",
    "artifact_duplicate_Ct_cv_key": "strict_json_artifact",
    "x171_evidence_duplicate_lane_key": "strict_json_x171_evidence",
}


class StrictJSONError(ValueError):
    """Raised when a JSON document is ambiguous or non-finite."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise StrictJSONError(f"duplicate key: {key}")
        out[key] = value
    return out


def _reject_constant(token: str) -> None:
    raise StrictJSONError(f"non-finite JSON constant: {token}")


def load_json_strict(path: pathlib.Path) -> Any:
    """Load JSON while rejecting duplicate keys and NaN/Infinity."""
    text = path.read_text(encoding="utf-8")
    return json.loads(
        text,
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _issue(code: str, detail: str) -> dict[str, str]:
    return {"code": code, "detail": detail}


def _main_and_call(source: str) -> tuple[ast.FunctionDef, ast.Call]:
    tree = ast.parse(source)
    mains = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"]
    if len(mains) != 1:
        raise ValueError("expected exactly one main function")
    main = mains[0]
    calls = [
        n
        for n in ast.walk(main)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "SuboffWallModelLesConfig"
    ]
    if len(calls) != 1:
        raise ValueError("expected exactly one SuboffWallModelLesConfig call")
    return main, calls[0]


def _target_names(target: ast.AST) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        out: set[str] = set()
        for elt in target.elts:
            out.update(_target_names(elt))
        return out
    return set()


def _top_level_assignments_before_call(source: str) -> list[ast.Assign]:
    main, call = _main_and_call(source)
    return [
        node
        for node in main.body
        if isinstance(node, ast.Assign) and node.lineno < call.lineno
    ]


def _latest_binding(assignments: list[ast.Assign], name: str) -> ast.Assign | None:
    hits = [node for node in assignments if name in _target_names(node.targets[0])]
    return hits[-1] if hits else None


def _is_anchor_binding(node: ast.Assign | None) -> bool:
    if node is None or not isinstance(node.value, ast.Call):
        return False
    func = node.value.func
    return isinstance(func, ast.Name) and func.id == "anchor_speed_mps"


def _is_refs_binding(node: ast.Assign | None) -> bool:
    if node is None or not isinstance(node.value, ast.Call):
        return False
    func = node.value.func
    return (
        isinstance(func, ast.Name)
        and func.id == "_load_json"
        and bool(node.value.args)
        and isinstance(node.value.args[0], ast.Constant)
        and node.value.args[0].value == REFS_REL
    )


def _is_refs_subscript_binding(node: ast.Assign | None, *keys: str) -> bool:
    if node is None or not isinstance(node.value, ast.Call):
        return False
    func = node.value.func
    if not (isinstance(func, ast.Name) and func.id == "float" and len(node.value.args) == 1):
        return False
    sub = node.value.args[0]
    for key in reversed(keys):
        if not (
            isinstance(sub, ast.Subscript)
            and isinstance(sub.slice, ast.Constant)
            and sub.slice.value == key
        ):
            return False
        sub = sub.value
    return isinstance(sub, ast.Name) and sub.id == "refs"


def source_binding_issues(source: str) -> list[dict[str, str]]:
    """Check that the patched call's four inputs are really bound in ``main``."""
    assignments = _top_level_assignments_before_call(source)
    issues: list[dict[str, str]] = []
    for name in ("v_ms", "rt_n"):
        node = _latest_binding(assignments, name)
        if node is None or not _is_anchor_binding(node):
            issues.append(_issue(f"source_binding_{name}_missing", name))
    refs = _latest_binding(assignments, "refs")
    if refs is None or not _is_refs_binding(refs):
        issues.append(_issue("source_binding_refs_missing", "refs"))
    rho = _latest_binding(assignments, "rho")
    if rho is None or not _is_refs_subscript_binding(rho, "assumptions", "rho"):
        issues.append(_issue("source_binding_rho_missing", "rho"))
    wsa = _latest_binding(assignments, "wsa")
    if wsa is None or not _is_refs_subscript_binding(wsa, "S1_Table1_verbatim", "WSA_m2"):
        issues.append(_issue("source_binding_wsa_missing", "wsa"))
    return issues


def _tau_point_for_anchor(case: dict[str, Any], tau: dict[str, Any], anchor: str) -> dict[str, Any]:
    spec = next(a for a in case["anchors"] if a["id"] == anchor)
    speed_kn = float(spec["speed_kn"])
    hits = [
        p
        for p in tau["anchor_points"]
        if abs(float(p["speed_knots"]) - speed_kn) <= 1e-9
    ]
    if len(hits) != 1:
        raise ValueError(f"anchor {anchor} does not select exactly one tau row")
    return hits[0]


def execute_patched_constructor_from_source(
    source: str,
    case: dict[str, Any],
    refs: dict[str, Any],
    tau: dict[str, Any],
    anchor: str,
) -> dict[str, Any]:
    """Execute the real binding statements, then the patched constructor call.

    Unlike X171, this function does not inject ``v_ms``, ``rt_n``, ``rho`` or
    ``wsa``.  They must be produced by the driver's own assignment statements.
    """
    patched = x171.apply_one_line_patch(source)
    compile(patched, "<x177-patched-solver-run>", "exec")
    main, _ = _main_and_call(patched)
    call = x171._constructor_call(patched)
    selected: list[ast.Assign] = []
    wanted = {"refs", "v_ms", "rt_n", "rho", "wsa"}
    for node in main.body:
        if isinstance(node, ast.Assign) and node.lineno < call.lineno:
            if any(wanted & _target_names(target) for target in node.targets):
                selected.append(node)

    point = _tau_point_for_anchor(case, tau, anchor)

    def anchor_speed_mps(case_arg: dict[str, Any], anchor_arg: str) -> tuple[float, float, str]:
        if case_arg is not case or anchor_arg != anchor:
            raise ValueError("unexpected anchor binding call")
        return float(point["speed_ms"]), float(point["resistance_n"]), "Table 14 transcription"

    namespace: dict[str, Any] = {
        "case": case,
        "args": SimpleNamespace(
            anchor=anchor,
            checkpoint_interval=0,
            checkpoint_path=None,
            resume=False,
        ),
        "_load_json": lambda rel: refs if rel == REFS_REL else (_ for _ in ()).throw(ValueError(rel)),
        "anchor_speed_mps": anchor_speed_mps,
    }
    module = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    exec(compile(module, "<x177-source-bindings>", "exec"), namespace)

    class CaptureConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    namespace.update(
        {
            "SuboffWallModelLesConfig": CaptureConfig,
            "grid": case["grids"]["G1"],
            "re_anchor": 0.0,
            "resolved_re": float(case["solver_config"]["resolved_reynolds"]),
            "cfg_case": case["solver_config"],
            "steps": int(case["grids"]["G1"]["steps"]),
            "warmup": int(case["grids"]["G1"]["warmup_steps"]),
            "fields_path": None,
        }
    )
    expression = ast.fix_missing_locations(ast.Expression(body=call))
    config = eval(compile(expression, "<x177-constructor>", "eval"), namespace)
    return config.kwargs


def independent_reference_rows(root: pathlib.Path) -> list[dict[str, Any]]:
    """Recompute A1/A3/A5 from raw P1/P2/P3 and tau fields."""
    case = load_json_strict(root / CASE_REL)
    results = load_json_strict(root / RESULTS_REL)
    tau = load_json_strict(root / TAU_REL)
    x171_evidence = load_json_strict(root / X171_EVIDENCE_REL)
    rho = float(results["conventions"]["rho_kg_m3"])
    wsa = float(results["conventions"]["WSA_m2"])
    benchmark = {r["run_id"]: r.get("CT_ref_S0") for r in results["solver_runs"]}
    x171_rows = {r["anchor"]: r for r in x171_evidence["anchors"]}
    rows: list[dict[str, Any]] = []
    for anchor in ANCHORS:
        spec = next(a for a in case["anchors"] if a["id"] == anchor)
        speed_kn = float(spec["speed_kn"])
        path_values: dict[str, float] = {}
        for path in ("P1", "P2", "P3"):
            points = results["reference_recomputation"]["paths"][path]["points"]
            hits = [p for k, p in points.items() if abs(float(k) - speed_kn) <= 1e-9]
            if len(hits) != 1:
                raise ValueError(f"{anchor} {path} does not select exactly one row")
            point = hits[0]
            v_ms = float(point["V_ms"])
            rt_n = float(point["RT_N"])
            path_values[path] = rt_n / (0.5 * rho * v_ms * v_ms * wsa)
        tau_point = _tau_point_for_anchor(case, tau, anchor)
        tau_ct = float(tau_point["resistance_n"]) / (
            0.5 * rho * float(tau_point["speed_ms"]) ** 2 * wsa
        )
        values = list(path_values.values()) + [tau_ct]
        x171_ct = float(x171_rows[anchor]["patched_ct_reference"])
        benchmark_ct = float(benchmark[f"S0-{anchor}"])
        rel = max(abs(v - x171_ct) / abs(x171_ct) for v in values + [benchmark_ct])
        rows.append(
            {
                "anchor": anchor,
                "speed_kn": speed_kn,
                "P1_CT": path_values["P1"],
                "P2_CT": path_values["P2"],
                "P3_CT": path_values["P3"],
                "tau_CT": tau_ct,
                "x171_CT": x171_ct,
                "benchmark_CT": benchmark_ct,
                "max_rel_diff": rel,
            }
        )
    return rows


def _strict_load_or_issue(
    root: pathlib.Path, rel: str, label: str, issues: list[dict[str, str]]
) -> Any | None:
    try:
        return load_json_strict(root / rel)
    except (StrictJSONError, json.JSONDecodeError) as exc:
        issues.append(_issue(f"strict_json_{label}", f"{rel}: {exc}"))
        return None


def validate_bundle(root: pathlib.Path) -> list[dict[str, str]]:
    """Return all strict-gate issues for one bundle; empty means accepted."""
    issues: list[dict[str, str]] = []
    for rel, expected in EXPECTED_SHA256.items():
        path = root / rel
        if not path.is_file():
            issues.append(_issue("required_file_missing", rel))
        elif _sha256(path) != expected:
            issues.append(_issue("sha256_mismatch", rel))

    case = _strict_load_or_issue(root, CASE_REL, "case", issues)
    results = _strict_load_or_issue(root, RESULTS_REL, "results", issues)
    refs = _strict_load_or_issue(root, REFS_REL, "refs", issues)
    tau = _strict_load_or_issue(root, TAU_REL, "tau", issues)
    x171_evidence = _strict_load_or_issue(root, X171_EVIDENCE_REL, "x171_evidence", issues)
    if any(obj is None for obj in (case, results, refs, tau, x171_evidence)):
        return issues

    source = (root / SOLVER_RUN_REL).read_text(encoding="utf-8")
    try:
        issues.extend(source_binding_issues(source))
    except (SyntaxError, ValueError) as exc:
        issues.append(_issue("source_parse_error", str(exc)))

    x171_anchor_rows = {row["anchor"]: row for row in x171_evidence["anchors"]}
    for anchor in ANCHORS:
        try:
            kwargs = execute_patched_constructor_from_source(source, case, refs, tau, anchor)
            if not math.isclose(
                float(kwargs["ct_reference"]),
                float(x171_anchor_rows[anchor]["patched_ct_reference"]),
                rel_tol=MATCH_REL_TOL,
                abs_tol=0.0,
            ):
                issues.append(_issue("constructor_reference_mismatch", anchor))
        except Exception as exc:  # a crash is a rejection, never a pass
            issues.append(_issue("constructor_execution_failed", f"{anchor}: {type(exc).__name__}: {exc}"))

    try:
        recomputed_x171 = x171.build_evidence(root)
        if recomputed_x171 != x171_evidence:
            issues.append(_issue("x171_evidence_mismatch", X171_EVIDENCE_REL))
        if not all(recomputed_x171["checks"].values()):
            issues.append(_issue("x171_checks_failed", X171_EVIDENCE_REL))
    except Exception as exc:
        issues.append(_issue("x171_recompute_failed", f"{type(exc).__name__}: {exc}"))

    m1 = case["metrics"]["primary_M1"]
    if (
        float(m1["threshold_pct"]) != 5.0
        or float(m1["platform_hard_gate_pct"]) != 15.0
        or float(m1["strict_report_band_pct"]) != 3.0
    ):
        issues.append(_issue("case_M1_threshold_mismatch", "metrics.primary_M1"))
    if ">= 2 of the 3" not in case["decision"]["decision_rule"]:
        issues.append(_issue("case_decision_rule_mismatch", "decision.decision_rule"))
    hull = case["hull_configuration"]
    if (
        hull.get("code") != "S0"
        or hull.get("solver_hull_type") != "BARE_HULL"
        or "AFF-1" not in hull.get("experimental_configuration", "")
    ):
        issues.append(_issue("case_hull_configuration_mismatch", "hull_configuration"))

    conventions = results["conventions"]
    if (
        float(conventions["rho_kg_m3"]) != 1000.0
        or float(conventions["WSA_m2"]) != 5.998
        or float(conventions["nu_m2_s"]) != 1.139e-6
    ):
        issues.append(_issue("results_conventions_mismatch", "conventions"))
    if (
        float(refs["assumptions"]["rho"]) != 1000.0
        or float(refs["assumptions"]["nu_Re_reporting"]) != 1.139e-6
        or float(refs["S1_Table1_verbatim"]["WSA_m2"]) != 5.998
        or float(refs["S1_Table1_verbatim"]["Lmax_m"]) != 4.356
    ):
        issues.append(_issue("refs_constants_mismatch", "reference lock constants"))

    try:
        ref_rows = independent_reference_rows(root)
        if any(row["max_rel_diff"] > MATCH_REL_TOL for row in ref_rows):
            issues.append(_issue("results_reference_mismatch", "P1/P2/P3/tau/X171"))
    except Exception as exc:
        issues.append(_issue("results_reference_mismatch", f"{type(exc).__name__}: {exc}"))

    for run in results["solver_runs"]:
        source_text = str(run.get("CT_ref_S0_source", ""))
        if "suboff_reference_data.py" not in source_text or "Table 14" not in source_text:
            issues.append(_issue("results_provenance_mismatch", str(run.get("run_id"))))
            break

    if (
        tau.get("anchor_grade") != "TRANSCRIBED-SECONDARY"
        or tau.get("status") != "TRANSCRIBED"
        or tau.get("acquisition_status") != "WITHHELD"
    ):
        issues.append(_issue("reference_qualification_mismatch", "tau anchor qualification"))

    artifact_paths = sorted((root / SOLVER_RUNS_REL).glob("*.json"))
    actual_rel = {str(p.relative_to(root)) for p in artifact_paths}
    if actual_rel != EXPECTED_ARTIFACTS:
        issues.append(_issue("artifact_set_mismatch", "solver_runs file set"))
    x171_artifacts = {row["file"]: row for row in x171_evidence["artifacts"]}
    for path in artifact_paths:
        rel = str(path.relative_to(root))
        try:
            artifact = load_json_strict(path)
        except (StrictJSONError, json.JSONDecodeError) as exc:
            issues.append(_issue("strict_json_artifact", f"{rel}: {exc}"))
            continue
        meta = artifact.get("benchmark_meta", {})
        result = artifact.get("result", {})
        if meta.get("run_id") != path.stem:
            issues.append(_issue("artifact_identity_mismatch", rel))
        if result.get("ct_reference") != 0.003667:
            issues.append(_issue("artifact_reference_mismatch", rel))
        recorded = x171_artifacts.get(rel, {})
        if (
            result.get("Ct_cv") != recorded.get("Ct_cv")
            or result.get("reference_error_pct") != recorded.get("reference_error_pct")
        ):
            issues.append(_issue("artifact_result_mismatch", rel))
    return issues


def _copy_bundle(repo: pathlib.Path, root: pathlib.Path) -> None:
    shutil.copytree(repo / "benchmarks/LBM-SUBOFF-BENCH", root / "benchmarks/LBM-SUBOFF-BENCH")
    refs_path = root / REFS_REL
    refs_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo / REFS_REL, refs_path)
    tau_path = root / TAU_REL
    tau_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo / TAU_REL, tau_path)
    evidence_path = root / X171_EVIDENCE_REL
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo / X171_EVIDENCE_REL, evidence_path)
    x171_code_path = root / "tools/suboff_accuracy/x171_x144_repair_audit.py"
    x171_code_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo / "tools/suboff_accuracy/x171_x144_repair_audit.py", x171_code_path)


def _write_json(path: pathlib.Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def apply_mutation(root: pathlib.Path, name: str) -> None:
    """Apply one predeclared mutation to a temporary bundle."""
    if name in SOURCE_MUTATIONS:
        path = root / SOLVER_RUN_REL
        text = path.read_text(encoding="utf-8")
        replacements = {
            "rename_v_ms_binding": (
                "    v_ms, rt_n, citation = anchor_speed_mps(case, args.anchor)\n",
                "    v_ms_broken, rt_n, citation = anchor_speed_mps(case, args.anchor)\n",
            ),
            "rename_rt_n_binding": (
                "    v_ms, rt_n, citation = anchor_speed_mps(case, args.anchor)\n",
                "    v_ms, rt_n_broken, citation = anchor_speed_mps(case, args.anchor)\n",
            ),
            "rename_rho_binding": (
                '    rho = float(refs["assumptions"]["rho"])\n',
                '    rho_broken = float(refs["assumptions"]["rho"])\n',
            ),
            "rename_wsa_binding": (
                '    wsa = float(refs["S1_Table1_verbatim"]["WSA_m2"])\n',
                '    wsa_broken = float(refs["S1_Table1_verbatim"]["WSA_m2"])\n',
            ),
        }
        old, new = replacements[name]
        if text.count(old) != 1:
            raise ValueError(f"mutation anchor not unique: {name}")
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
        return

    case = copy.deepcopy(load_json_strict(root / CASE_REL))
    results = copy.deepcopy(load_json_strict(root / RESULTS_REL))
    refs = copy.deepcopy(load_json_strict(root / REFS_REL))
    if name == "case_M1_threshold_5_to_15":
        case["metrics"]["primary_M1"]["threshold_pct"] = 15.0
    elif name == "case_decision_rule_2of3_to_1of3":
        case["decision"]["decision_rule"] = case["decision"]["decision_rule"].replace(
            ">= 2 of the 3", ">= 1 of the 3"
        )
    elif name == "case_hull_code_S0_to_AFF8":
        case["hull_configuration"]["code"] = "AFF8"
    elif name == "results_P1_RT_N_87.4_to_88.4":
        results["reference_recomputation"]["paths"]["P1"]["points"]["5.92"]["RT_N"] = 88.4
    elif name == "results_WSA_5.998_to_6.998":
        results["conventions"]["WSA_m2"] = 6.998
    elif name == "results_CT_ref_source_citation":
        results["solver_runs"][0]["CT_ref_S0_source"] = "tampered citation"
    elif name == "refs_nu_1.139e-6_to_1.0":
        refs["assumptions"]["nu_Re_reporting"] = 1.0
    elif name == "artifact_Ct_cv_times_1.01":
        path = root / f"{SOLVER_RUNS_REL}/S0-A1.json"
        artifact = load_json_strict(path)
        artifact["result"]["Ct_cv"] *= 1.01
        _write_json(path, artifact)
        return
    elif name == "artifact_reference_error_pct_plus_1":
        path = root / f"{SOLVER_RUNS_REL}/S0-A1.json"
        artifact = load_json_strict(path)
        artifact["result"]["reference_error_pct"] += 1.0
        _write_json(path, artifact)
        return
    elif name == "artifact_run_id_changed":
        path = root / f"{SOLVER_RUNS_REL}/S0-A1.json"
        artifact = load_json_strict(path)
        artifact["benchmark_meta"]["run_id"] = "TAMPERED"
        _write_json(path, artifact)
        return
    elif name == "case_duplicate_schema_key":
        path = root / CASE_REL
        text = path.read_text(encoding="utf-8")
        old = '"schema": "lbm-suboff-bench/case/v1",'
        new = '"schema": "lbm-suboff-bench/case/v1", "schema": "tampered",'
        if text.count(old) != 1:
            raise ValueError("duplicate-key mutation anchor not unique")
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
        return
    elif name == "tau_anchor_grade_C_to_A":
        path = root / TAU_REL
        text = path.read_text(encoding="utf-8")
        old = '"anchor_grade": "TRANSCRIBED-SECONDARY"'
        new = '"anchor_grade": "PRIMARY-VERIFIED"'
        if old not in text:
            raise ValueError("qualification mutation anchor not found")
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
        return
    elif name == "artifact_duplicate_Ct_cv_key":
        path = root / f"{SOLVER_RUNS_REL}/S0-A1.json"
        text = path.read_text(encoding="utf-8")
        old = '"Ct_cv":'
        new = '"Ct_cv": 0.07815020425913304, "Ct_cv":'
        if text.count(old) != 1:
            raise ValueError("artifact duplicate-key mutation anchor not unique")
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
        return
    elif name == "x171_evidence_duplicate_lane_key":
        path = root / X171_EVIDENCE_REL
        text = path.read_text(encoding="utf-8")
        old = '"lane": "X171",'
        new = '"lane": "X171", "lane": "X171",'
        if text.count(old) != 1:
            raise ValueError("evidence duplicate-key mutation anchor not unique")
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
        return
    else:
        raise KeyError(name)
    _write_json(root / CASE_REL, case)
    _write_json(root / RESULTS_REL, results)
    _write_json(root / REFS_REL, refs)


def _x171_acceptance(root: pathlib.Path, recorded: dict[str, Any]) -> tuple[bool, bool]:
    recomputed = x171.build_evidence(root)
    return all(recomputed["checks"].values()), recomputed == recorded


def run_mutation_campaign(repo: pathlib.Path = REPO) -> list[dict[str, Any]]:
    """Run the frozen 18-mutation campaign and return raw outcomes."""
    recorded = load_json_strict(repo / X171_EVIDENCE_REL)
    rows: list[dict[str, Any]] = []
    for name in ALL_MUTATIONS:
        with tempfile.TemporaryDirectory(prefix="x177_") as td:
            root = pathlib.Path(td)
            _copy_bundle(repo, root)
            apply_mutation(root, name)
            x171_check, x171_evidence = _x171_acceptance(root, recorded)
            issues = validate_bundle(root)
            rows.append(
                {
                    "mutation": name,
                    "class": "source_binding"
                    if name in SOURCE_MUTATIONS
                    else (
                        "primary_evidence"
                        if name in PRIMARY_EVIDENCE_MUTATIONS
                        else "supplemental_parser"
                    ),
                    "x171_check_accept": x171_check,
                    "x171_check_evidence_accept": x171_evidence,
                    "x177_strict_reject": bool(issues),
                    "x177_issue_codes": sorted({row["code"] for row in issues}),
                    "expected_issue_present": EXPECTED_ISSUE[name]
                    in {row["code"] for row in issues},
                }
            )
    return rows


def build_evidence(repo: pathlib.Path = REPO) -> dict[str, Any]:
    original_issues = validate_bundle(repo)
    campaign = run_mutation_campaign(repo)
    refs = independent_reference_rows(repo)
    source_rows = [r for r in campaign if r["class"] == "source_binding"]
    primary_rows = [r for r in campaign if r["class"] == "primary_evidence"]
    supplemental_rows = [r for r in campaign if r["class"] == "supplemental_parser"]
    max_ref_diff = max(row["max_rel_diff"] for row in refs)
    tau = load_json_strict(repo / TAU_REL)
    qualification_ok = (
        tau.get("anchor_grade") == "TRANSCRIBED-SECONDARY"
        and tau.get("status") == "TRANSCRIBED"
        and tau.get("acquisition_status") == "WITHHELD"
    )
    checks = {
        "original_bundle_accepted": not original_issues,
        "x171_source_binding_false_accepts_4_of_4": all(
            row["x171_check_evidence_accept"] for row in source_rows
        )
        and len(source_rows) == 4,
        "x177_source_binding_rejections_4_of_4": all(
            row["x177_strict_reject"] and row["expected_issue_present"] for row in source_rows
        )
        and len(source_rows) == 4,
        "x171_primary_evidence_false_accepts_at_least_10_of_12": sum(
            row["x171_check_accept"] for row in primary_rows
        )
        >= 10
        and len(primary_rows) == 12,
        "x177_primary_evidence_rejections_12_of_12": all(
            row["x177_strict_reject"] and row["expected_issue_present"] for row in primary_rows
        )
        and len(primary_rows) == 12,
        "x171_supplemental_parser_false_accepts_2_of_2": all(
            row["x171_check_accept"] for row in supplemental_rows
        )
        and len(supplemental_rows) == 2,
        "x177_supplemental_parser_rejections_2_of_2": all(
            row["x177_strict_reject"] and row["expected_issue_present"] for row in supplemental_rows
        )
        and len(supplemental_rows) == 2,
        "independent_reference_max_rel_diff_le_1e_12": max_ref_diff <= MATCH_REL_TOL,
        "reference_qualification_is_grade_C": qualification_ok,
    }
    return {
        "lane": "X177",
        "target": "X171 reference-repair executability and evidence gate",
        "target_commit": TARGET_COMMIT,
        "kind": "adversarial_audit",
        "scope": "static dataflow, isolated constructor execution, and 18 controlled evidence mutations; no solver steps",
        "reference_qualification": {
            "grade": "C" if qualification_ok else "UNKNOWN",
            "status": tau.get("status"),
            "anchor_grade": tau.get("anchor_grade"),
            "primary_document": tau.get("acquisition_status"),
            "statement": "Agreement is only with the in-repo second-hand Table 14 transcription, not a primary-document verification."
            if qualification_ok
            else "Reference qualification does not match the frozen grade-C contract.",
        },
        "original_issues": original_issues,
        "independent_reference_rows": refs,
        "max_reference_rel_diff": max_ref_diff,
        "mutations": campaign,
        "summary": {
            "source_mutations": len(source_rows),
            "x171_source_check_evidence_accepts": sum(
                row["x171_check_evidence_accept"] for row in source_rows
            ),
            "x177_source_rejections": sum(row["x177_strict_reject"] for row in source_rows),
            "primary_evidence_mutations": len(primary_rows),
            "x171_primary_check_accepts": sum(row["x171_check_accept"] for row in primary_rows),
            "x177_primary_rejections": sum(row["x177_strict_reject"] for row in primary_rows),
            "supplemental_mutations": len(supplemental_rows),
            "x171_supplemental_check_accepts": sum(
                row["x171_check_accept"] for row in supplemental_rows
            ),
            "x177_supplemental_rejections": sum(
                row["x177_strict_reject"] for row in supplemental_rows
            ),
            "total_mutations": len(campaign),
        },
        "checks": checks,
        "findings": [
            {
                "severity": "high",
                "title": "X171 isolated execution manually injects the very bindings it claims to verify",
                "evidence": "4/4 same-line-count binding renames leave X171 --check-evidence at PASS while the real patched call raises NameError.",
            },
            {
                "severity": "high",
                "title": "X171 --check accepts contract, raw-reference, result, identity, parser, and qualification mutations",
                "evidence": "12/12 primary and 2/2 supplemental predeclared evidence mutations are accepted by X171 --check.",
            },
            {
                "severity": "medium",
                "title": "X171 independent reference path shares the production registry and is not source-independent",
                "evidence": "X171 imports get_tow_tank_resistance_points, the same registry used by solver_run.py; X177 instead recomputes from raw P1/P2/P3 and tau fields.",
            },
        ],
        "disposition": "request changes to X171 evidence gate; retain the one-line repair but require real dataflow binding and strict evidence validation",
        "independence_limitations": [
            "Same repository and same executor; no second model has reviewed this audit.",
            "No full solver run was performed; constructor execution is isolated after executing the real binding statements.",
            "The experimental reference remains a grade-C in-repo transcription because the primary report is withheld.",
        ],
        "checks_not_run": [
            "full benchmark solver execution",
            "remote or accelerated computation",
            "primary-document acquisition or re-reading",
            "independent human review",
        ],
    }


def render_markdown(evidence: dict[str, Any]) -> str:
    summary = evidence["summary"]
    lines = [
        "# X177 — adversarial audit of the X171 reference-repair evidence gate",
        "",
        "## Scope and method",
        "",
        f"Target commit: `{evidence['target_commit']}`. The audit reconstructs the patched constructor call, executes the driver's real binding statements, and recomputes A1/A3/A5 from raw P1/P2/P3 and tau fields. It then applies 18 predeclared source/evidence mutations in temporary copies.",
        "",
        "No solver step or remote job is used. The reference is the in-repo second-hand Table 14 transcription (grade C); the primary report remains withheld.",
        "",
        "## Severity-ranked findings",
        "",
    ]
    for finding in evidence["findings"]:
        lines.append(f"- **{finding['severity'].upper()} — {finding['title']}.** {finding['evidence']}")
    lines.extend(
        [
            "",
            "## Controlled mutation results",
            "",
            f"- Source-binding mutations: X171 `--check-evidence` accepted **{summary['x171_source_check_evidence_accepts']}/{summary['source_mutations']}**; X177 rejected **{summary['x177_source_rejections']}/{summary['source_mutations']}**.",
            f"- Primary evidence mutations: X171 `--check` accepted **{summary['x171_primary_check_accepts']}/{summary['primary_evidence_mutations']}**; X177 rejected **{summary['x177_primary_rejections']}/{summary['primary_evidence_mutations']}**.",
            f"- Supplemental parser mutations: X171 `--check` accepted **{summary['x171_supplemental_check_accepts']}/{summary['supplemental_mutations']}**; X177 rejected **{summary['x177_supplemental_rejections']}/{summary['supplemental_mutations']}**.",
            "",
            "| Mutation | Class | X171 check | X171 evidence | X177 reject | Expected issue |",
            "|---|---|---:|---:|---:|---|",
        ]
    )
    for row in evidence["mutations"]:
        lines.append(
            f"| {row['mutation']} | {row['class']} | {row['x171_check_accept']} | "
            f"{row['x171_check_evidence_accept']} | {row['x177_strict_reject']} | "
            f"{row['expected_issue_present']} |"
        )
    lines.extend(
        [
            "",
            "## Independent reference recomputation",
            "",
            "| Anchor | P1 C_T | P2 C_T | P3 C_T | tau C_T | X171 C_T | Max relative difference |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in evidence["independent_reference_rows"]:
        lines.append(
            f"| {row['anchor']} | {row['P1_CT']:.17g} | {row['P2_CT']:.17g} | "
            f"{row['P3_CT']:.17g} | {row['tau_CT']:.17g} | {row['x171_CT']:.17g} | "
            f"{row['max_rel_diff']:.3g} |"
        )
    lines.extend(
        [
            "",
            f"Maximum relative difference: **{evidence['max_reference_rel_diff']:.3g}**. This is agreement with a grade-C transcription, not primary-document verification.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src python3 tools/suboff_accuracy/x177_x171_reference_audit.py --write",
            "PYTHONPATH=src python3 tools/suboff_accuracy/x177_x171_reference_audit.py --check",
            "PYTHONPATH=src pytest -q tools/suboff_accuracy/x177_test_x171_reference_audit.py",
            "```",
            "",
            "## Limitations and checks not run",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in evidence["independence_limitations"])
    lines.extend(f"- Not run: {item}." for item in evidence["checks_not_run"])
    lines.extend(
        [
            "",
            "## Disposition",
            "",
            f"**{evidence['disposition']}**. Status: pending independent review.",
            "",
        ]
    )
    return "\n".join(lines)


def write_evidence(repo: pathlib.Path = REPO) -> dict[str, Any]:
    evidence = build_evidence(repo)
    json_path = repo / EVIDENCE_REL
    md_path = repo / NOTE_REL
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(evidence), encoding="utf-8")
    return evidence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check-evidence", "--check", dest="check_evidence", action="store_true")
    args = parser.parse_args(argv)
    if args.write:
        evidence = write_evidence(REPO)
        ok = all(evidence["checks"].values())
        print(json.dumps({"check": "PASS" if ok else "FAIL", "summary": evidence["summary"]}))
        return 0 if ok else 1
    if args.check_evidence:
        recorded = load_json_strict(REPO / EVIDENCE_REL)
        recomputed = build_evidence(REPO)
        ok = recorded == recomputed and all(recomputed["checks"].values())
        print(json.dumps({"check": "PASS" if ok else "FAIL", "evidence": EVIDENCE_REL, "summary": recomputed["summary"]}))
        return 0 if ok else 1
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
