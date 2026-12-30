#!/usr/bin/env python3
"""X239: type-sensitive residual audit of the X88 evidence gate.

The real X88 validator is replayed against twelve predeclared JSON leaf-type
mutations that preserve Python equality.  A separate recursive comparator
requires exact JSON types and float bits for the stable evidence payload.
No flow-solver step or remote job is used.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import struct
import time
from pathlib import Path
from typing import Any

from tools.suboff_accuracy import x82_uncertainty_sensitivity as x82
from tools.suboff_accuracy import x88_x82_contract_audit as x88

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = x88.SOURCE_PATH
EVIDENCE_PATH = x88.EVIDENCE_PATH
DEFAULT_OUT = REPO_ROOT / "docs/suboff_accuracy/X239_x88_type_contract_audit.json"
DEFAULT_MD = REPO_ROOT / "docs/suboff_accuracy/X239_x88_type_contract_audit.md"
SCHEMA = "suboff-accuracy/x239-x88-type-contract-audit/v1"

MUTATIONS = [
    ("M01_scope_solver_steps_bool", "scope.solver_steps: int 0 -> bool false", ("scope", "solver_steps"), False),
    ("M02_scope_remote_jobs_float", "scope.remote_jobs: int 0 -> float 0.0", ("scope", "remote_jobs"), 0.0),
    ("M03_scope_gpu_jobs_bool", "scope.gpu_jobs: int 0 -> bool false", ("scope", "gpu_jobs"), False),
    ("M04_scope_valid_claim_int", "scope.valid_C_T_claim: bool false -> int 0", ("scope", "valid_C_T_claim"), 0),
    ("M05_method_replicates_float", "method.replicates: int 2000 -> float 2000.0", ("method", "replicates"), 2000.0),
    ("M06_source_run_count_float", "source.run_count: int 100 -> float 100.0", ("source", "run_count"), 100.0),
    ("M07_source_nonstationary_float", "source.nonstationary_run_count: int 100 -> float 100.0", ("source", "nonstationary_run_count"), 100.0),
    ("M08_h1_check_int", "hypothesis_checks.H1_reproduction: bool true -> int 1", ("hypothesis_checks", "H1_reproduction"), 1),
    ("M09_h4_check_int", "hypothesis_checks.H4_zero_crossing: bool false -> int 0", ("hypothesis_checks", "H4_zero_crossing"), 0),
    ("M10_reproduction_row_count_float", "reproduction.row_count: int 126 -> float 126.0", ("reproduction", "row_count"), 126.0),
    ("M11_summary_group_count_float", "summary.primary_group_count: int 12 -> float 12.0", ("summary", "primary_group_count"), 12.0),
    ("M12_group_samples_float", "groups[1].n_samples: int 30 -> float 30.0", ("groups", 1, "n_samples"), 30.0),
]


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def loads_json_strict(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant)


def load_json_strict(path: Path) -> Any:
    return loads_json_strict(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _float_bits(value: float) -> str:
    return struct.pack(">d", value).hex()


def typed_differences(observed: Any, expected: Any, path: str = "$") -> list[dict[str, Any]]:
    """Return type/bit differences; Python equality is never sufficient."""
    if type(observed) is not type(expected):
        return [{
            "path": path,
            "observed_type": type(observed).__name__,
            "expected_type": type(expected).__name__,
            "reason": "json_type",
        }]
    if isinstance(expected, dict):
        differences: list[dict[str, Any]] = []
        if set(observed) != set(expected):
            differences.append({
                "path": path,
                "observed_keys": sorted(observed),
                "expected_keys": sorted(expected),
                "reason": "key_set",
            })
            return differences
        for key in expected:
            differences.extend(typed_differences(observed[key], expected[key], f"{path}.{key}"))
        return differences
    if isinstance(expected, list):
        if len(observed) != len(expected):
            return [{
                "path": path,
                "observed_length": len(observed),
                "expected_length": len(expected),
                "reason": "length",
            }]
        differences = []
        for index, (left, right) in enumerate(zip(observed, expected)):
            differences.extend(typed_differences(left, right, f"{path}[{index}]"))
        return differences
    if isinstance(expected, float):
        if not math.isfinite(observed) or _float_bits(observed) != _float_bits(expected):
            return [{
                "path": path,
                "observed_bits": _float_bits(observed) if math.isfinite(observed) else None,
                "expected_bits": _float_bits(expected),
                "reason": "float_bits",
            }]
        return []
    if observed != expected:
        return [{"path": path, "observed": observed, "expected": expected, "reason": "value"}]
    return []


def validate_typed_evidence(
    evidence: Any,
    recomputed: dict[str, Any],
    source_path: Path = SOURCE_PATH,
) -> dict[str, Any]:
    """Augment X88 with exact JSON type and float-bit checks."""
    x88_result = x88.validate_evidence(evidence, source_path, None, recomputed=recomputed)
    problems = [f"x88: {problem}" for problem in x88_result["problems"]]
    if not isinstance(evidence, dict):
        return {"ok": False, "problems": problems + ["evidence is not an object"], "check_count": x88_result["check_count"]}
    if set(evidence) != x88.TOP_LEVEL_KEYS:
        problems.append("evidence top-level key set mismatch")
    for key in ("generated_at", "wall_s"):
        if key not in evidence or type(evidence[key]) is not type(recomputed.get(key)):
            problems.append(f"{key} type differs from recomputed evidence")
    stable_keys = x88.TOP_LEVEL_KEYS - {"generated_at", "wall_s"}
    for key in sorted(stable_keys):
        for difference in typed_differences(evidence.get(key), recomputed.get(key), f"$.{key}"):
            problems.append(
                f"{difference['path']}: {difference['reason']} "
                f"({difference.get('observed_type', difference.get('observed', '-'))} != "
                f"{difference.get('expected_type', difference.get('expected', '-'))})"
            )
    return {
        "ok": not problems,
        "problems": problems,
        "check_count": x88_result["check_count"] + len(stable_keys) + 2,
    }


def apply_mutation(canonical: dict[str, Any], path: tuple[Any, ...], value: Any) -> dict[str, Any]:
    mutated = copy.deepcopy(canonical)
    cursor: Any = mutated
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value
    return mutated


def serialization_controls(canonical: dict[str, Any]) -> list[tuple[str, str]]:
    reversed_top = dict(reversed(list(canonical.items())))
    return [
        ("indent_2", json.dumps(canonical, ensure_ascii=False, indent=2) + "\n"),
        ("sorted_compact", json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))),
        ("ascii_escaped", json.dumps(canonical, ensure_ascii=True, indent=4) + "\n"),
        ("extra_newlines", "\n\n" + json.dumps(canonical, ensure_ascii=False, indent=2) + "\n\n\n"),
        ("crlf", json.dumps(canonical, ensure_ascii=False, indent=2).replace("\n", "\r\n") + "\r\n"),
        ("reversed_top_level_keys", json.dumps(reversed_top, ensure_ascii=False, indent=2) + "\n"),
    ]


def _safe_call(function: Any, *args: Any, **kwargs: Any) -> tuple[Any, str | None]:
    try:
        return function(*args, **kwargs), None
    except Exception as exc:  # audit records non-contract crashes explicitly
        return None, f"{type(exc).__name__}: {exc}"


def build_audit() -> dict[str, Any]:
    started = time.perf_counter()
    source = load_json_strict(SOURCE_PATH)
    canonical = load_json_strict(EVIDENCE_PATH)
    recomputed = x82.build_evidence(SOURCE_PATH)

    baseline_x88 = x88.validate_evidence(canonical, SOURCE_PATH, None, recomputed=recomputed)
    baseline_x239 = validate_typed_evidence(canonical, recomputed)

    point, point_crash = _safe_call(x82.recompute_point_elasticities, source)
    expected_keys = x88.expected_group_keys()
    actual_keys = [x88._group_key(group) for group in canonical["groups"]]
    independent = {
        "elasticity_rows": int(point["row_count"]) if point is not None else None,
        "elasticity_reproduction_pass": bool(point["pass"]) if point is not None else False,
        "max_elasticity_relative_difference": point.get("max_relative_difference") if point is not None else None,
        "raw_history_pass": bool(point["raw_history_pass"]) if point is not None else False,
        "max_raw_history_relative_difference": point.get("raw_history_max_relative_difference") if point is not None else None,
        "group_count": len(actual_keys),
        "unique_group_count": len(set(actual_keys)),
        "group_key_set_match": set(actual_keys) == expected_keys,
        "crash": point_crash,
    }

    mutation_rows: list[dict[str, Any]] = []
    for mutation_id, title, path, value in MUTATIONS:
        mutated = apply_mutation(canonical, path, value)
        differences = typed_differences(mutated, canonical)
        x88_result, x88_crash = _safe_call(
            x88.validate_evidence, mutated, SOURCE_PATH, None, recomputed=recomputed
        )
        x239_result, x239_crash = _safe_call(validate_typed_evidence, mutated, recomputed)
        mutation_rows.append({
            "id": mutation_id,
            "title": title,
            "path": list(path),
            "mutated_value": value,
            "mutated_value_type": type(value).__name__,
            "typed_difference_count": len(differences),
            "x88_ok": bool(x88_result["ok"]) if x88_result is not None else None,
            "x88_problems": x88_result["problems"] if x88_result is not None else [],
            "x88_crash": x88_crash,
            "x239_ok": bool(x239_result["ok"]) if x239_result is not None else None,
            "x239_problems": x239_result["problems"] if x239_result is not None else [],
            "x239_crash": x239_crash,
        })

    control_rows: list[dict[str, Any]] = []
    for control_id, text in serialization_controls(canonical):
        parsed, parse_crash = _safe_call(loads_json_strict, text)
        result, validation_crash = _safe_call(validate_typed_evidence, parsed, recomputed) if parsed is not None else (None, None)
        control_rows.append({
            "id": control_id,
            "parse_crash": parse_crash,
            "x239_ok": bool(result["ok"]) if result is not None else None,
            "x239_problems": result["problems"] if result is not None else [],
            "validation_crash": validation_crash,
        })

    x88_false_accepts = sum(row["x88_ok"] is True for row in mutation_rows)
    x239_rejections = sum(row["x239_ok"] is False for row in mutation_rows)
    crashes = sum(bool(row["x88_crash"] or row["x239_crash"]) for row in mutation_rows)
    crashes += sum(bool(row["parse_crash"] or row["validation_crash"]) for row in control_rows)
    legal_accepts = sum(row["x239_ok"] is True for row in control_rows)
    summary = {
        "mutation_classes": len(MUTATIONS),
        "x88_false_accepts": x88_false_accepts,
        "x239_rejections": x239_rejections,
        "crashes": crashes,
        "legal_controls": len(control_rows),
        "legal_control_accepts": legal_accepts,
        "baseline_x88_ok": baseline_x88["ok"],
        "baseline_x239_ok": baseline_x239["ok"],
        "independent_reproduction_ok": bool(
            independent["elasticity_reproduction_pass"]
            and independent["raw_history_pass"]
            and independent["group_key_set_match"]
            and independent["elasticity_rows"] == 126
            and independent["group_count"] == 36
        ),
        "pass": bool(
            baseline_x88["ok"]
            and baseline_x239["ok"]
            and x88_false_accepts == len(MUTATIONS)
            and x239_rejections == len(MUTATIONS)
            and crashes == 0
            and legal_accepts == len(control_rows)
            and independent["elasticity_reproduction_pass"]
            and independent["raw_history_pass"]
            and independent["group_key_set_match"]
        ),
    }

    return {
        "schema": SCHEMA,
        "lane": "X239",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target": {
            "lane": "X88",
            "tool": "tools/suboff_accuracy/x88_x82_contract_audit.py",
            "tool_sha256": _sha256_file(Path(x88.__file__)),
            "source": "docs/suboff_accuracy/X56_sensitivity_robustness.json",
            "source_sha256": _sha256_file(SOURCE_PATH),
            "x82_generator_sha256": _sha256_file(Path(x82.__file__)),
        },
        "baseline": {"x88": baseline_x88, "x239": baseline_x239},
        "independent_reconstruction": independent,
        "mutations": mutation_rows,
        "legal_controls": control_rows,
        "summary": summary,
        "findings": [
            {
                "id": "X239-F1",
                "severity": "HIGH",
                "claim": "X88 stable-payload comparison accepts JSON bool/int/float type substitutions because it uses Python equality.",
                "evidence": "M01-M07 and M10-M12 preserve X88 ok=true while changing one leaf type.",
                "remediation": "Compare every stable leaf with exact JSON type and float-bit sensitivity before accepting X82 evidence.",
            },
            {
                "id": "X239-F2",
                "severity": "HIGH",
                "claim": "X88 hypothesis_checks comparison accepts integer 0/1 in place of boolean false/true.",
                "evidence": "M08-M09 preserve X88 ok=true and the independent hypothesis truth values.",
                "remediation": "Require JSON booleans for hypothesis_checks and include them in recursive typed comparison.",
            },
            {
                "id": "X239-F3",
                "severity": "MEDIUM",
                "claim": "The X88 regression suite does not distinguish Python equality from JSON type equality.",
                "evidence": "All twelve predeclared type mutations pass the real X88 validator; the existing X88 tests remain unchanged.",
                "remediation": "Add type-mutation tests plus legal serialization controls; preserve existing numeric and provenance checks.",
            },
        ],
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "valid_C_T_claim": False,
            "C_T": None,
            "C_T_ref": None,
            "note": "Static and archived-data evidence-contract audit; no physical resistance result is produced.",
        },
        "checks_not_run": [
            "No flow-solver step or force-history regeneration.",
            "No stationarity, grid-convergence, or experimental-anchor comparison.",
            "No remote or GPU job.",
            "No full-repository test suite.",
            "No different-model or human independent review.",
        ],
        "independence_limitations": [
            "Same executor and working-tree context; no second model or human review.",
            "The real X88 validator is used as the target; the typed comparator is separately implemented but shares the archived inputs.",
        ],
        "disposition": "REQUEST_CHANGES_TO_X88_TYPE_CONTRACT. Preserve the X82 numerical conclusions; add recursive type-sensitive comparison before production use. Pending independent review.",
        "wall_s": round(time.perf_counter() - started, 6),
    }


def render_markdown(audit: dict[str, Any]) -> str:
    summary = audit["summary"]
    independent = audit["independent_reconstruction"]
    lines = [
        "# X239 — type-sensitive residual audit of the X88 evidence gate",
        "",
        "## Case and contract",
        "",
        "X82 bootstraps 100 archived X56 micro-runs (L=12/20, 60 steps, all non-stationary) into 126 elasticity rows and 36 groups. X88 is the strict evidence gate for that bundle. The audited contract is JSON type sensitivity: `false`, `0`, and `0.0` are distinct even though Python compares the latter two as equal.",
        "",
        "## Method",
        "",
        "- Rebuild the canonical X82 evidence with the real generator and replay the real X88 validator.",
        "- Apply twelve predeclared single-leaf type mutations that preserve Python equality.",
        "- Compare the same objects with a separate recursive comparator requiring exact JSON types and float bits.",
        "- Independently reconstruct 126 elasticity rows and the exact 36-group key set.",
        "- Accept six serialization-only controls: indentation, key order, ASCII escaping, newlines, CRLF, and top-level key reversal.",
        "- No solver step or remote job is used; no physical C_T is claimed.",
        "",
        "## Results",
        "",
        "| metric | result |",
        "|---|---:|",
        f"| X88 baseline accepted | {summary['baseline_x88_ok']} |",
        f"| X239 baseline accepted | {summary['baseline_x239_ok']} |",
        f"| X88 type-mutation false accepts | {summary['x88_false_accepts']}/{summary['mutation_classes']} |",
        f"| X239 type-mutation rejections | {summary['x239_rejections']}/{summary['mutation_classes']} |",
        f"| unexpected crashes | {summary['crashes']} |",
        f"| legal serialization controls accepted | {summary['legal_control_accepts']}/{summary['legal_controls']} |",
        f"| independently reconstructed elasticity rows | {independent['elasticity_rows']}/126 |",
        f"| exact group keys | {independent['unique_group_count']}/36 |",
        f"| maximum elasticity relative difference | {independent['max_elasticity_relative_difference']:.3e} |",
        f"| maximum raw-history relative difference | {independent['max_raw_history_relative_difference']:.3e} |",
        "",
        "## Mutation matrix",
        "",
        "| ID | mutation | X88 accepted | X239 rejected |",
        "|---|---|---:|---:|",
    ]
    for row in audit["mutations"]:
        lines.append(f"| {row['id']} | {row['title']} | {row['x88_ok']} | {row['x239_ok'] is False} |")
    lines.extend([
        "",
        "## Legal controls",
        "",
        "| control | X239 accepted |",
        "|---|---:|",
    ])
    for row in audit["legal_controls"]:
        lines.append(f"| {row['id']} | {row['x239_ok']} |")
    lines.extend([
        "",
        "## Findings",
        "",
    ])
    for finding in audit["findings"]:
        lines.append(f"- **{finding['severity']} {finding['id']}** — {finding['claim']} Evidence: {finding['evidence']} Remediation: {finding['remediation']}")
    lines.extend([
        "",
        "## Error judgment and limits",
        "",
        f"The independent elasticity and raw-history reconstruction errors are {independent['max_elasticity_relative_difference']:.3e} and {independent['max_raw_history_relative_difference']:.3e}, below the predeclared 1e-12 evidence-consistency gate. The question \"physical C_T error <3%?\" is **not evaluated**: this audit produces no stationary solver result and no qualified experimental comparison.",
        "",
        "## Checks not run",
        "",
    ])
    lines.extend(f"- {item}" for item in audit["checks_not_run"])
    lines.extend([
        "",
        "## Independence limitations",
        "",
    ])
    lines.extend(f"- {item}" for item in audit["independence_limitations"])
    lines.extend([
        "",
        f"Disposition: {audit['disposition']}",
        "",
    ])
    return "\n".join(lines)


def _stable_payload(audit: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in audit.items() if key not in {"generated_at", "wall_s"}}


def check_audit(path: Path = DEFAULT_OUT, md_path: Path = DEFAULT_MD) -> dict[str, Any]:
    saved = load_json_strict(path)
    recomputed = build_audit()
    problems: list[str] = []
    if saved.get("schema") != SCHEMA:
        problems.append("schema mismatch")
    for difference in typed_differences(_stable_payload(saved), _stable_payload(recomputed)):
        problems.append(f"{difference['path']}: {difference['reason']}")
    try:
        if md_path.read_text(encoding="utf-8") != render_markdown(recomputed):
            problems.append("markdown mismatch")
    except Exception as exc:
        problems.append(f"markdown read failed: {type(exc).__name__}: {exc}")
    return {
        "pass": not problems,
        "problems": problems,
        "summary": recomputed["summary"],
        "target_gate_pass": recomputed["summary"]["x88_false_accepts"] == 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        result = check_audit(args.out, args.md)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["pass"] else 1
    audit = build_audit()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.md.write_text(render_markdown(audit), encoding="utf-8")
    print(json.dumps({
        "out": args.out.relative_to(REPO_ROOT).as_posix(),
        "md": args.md.relative_to(REPO_ROOT).as_posix(),
        "summary": audit["summary"],
        "wall_s": audit["wall_s"],
    }, ensure_ascii=False, indent=2))
    return 0 if audit["summary"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
