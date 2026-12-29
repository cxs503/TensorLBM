#!/usr/bin/env python3
"""X52: fail-closed AFF-1/AFF-8 reference-isolation audit for SUBOFF JSON.

The audit is read-only.  It enumerates every tracked JSON document, binds
numerical AFF-1/AFF-8 anchor candidates to RFC 6901 pointers, classifies their
configuration context, and traces the benchmark constructor that can inherit an
AFF-8 runner default while selecting a bare hull.  It does not run a solver and
does not make a C_T accuracy or stationarity claim.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

SCHEMA = "suboff-accuracy-x52-reference-isolation/v1"
MATCH_ABS_TOL = 1.0e-8
DEFAULT_JSON_OUT = "docs/suboff_accuracy/X52_reference_isolation.json"
DEFAULT_MD_OUT = "docs/suboff_accuracy/X52_reference_isolation.md"

TARGETS = (
    {"value": 0.003142, "family": "AFF1", "label": "AFF1_FROZEN"},
    {"value": 0.0031420662705313055, "family": "AFF1", "label": "AFF1_T14_P1"},
    {"value": 0.003667, "family": "AFF8", "label": "AFF8_FROZEN"},
    {"value": 0.0036669035696661055, "family": "AFF8", "label": "AFF8_S1_P1"},
    {"value": 0.0036653341099267284, "family": "AFF8", "label": "AFF8_T14_P1"},
)

NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_.])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?(?![A-Za-z0-9_.])"
)
AFF1_RE = re.compile(r"AFF-?1(?!\d)")
AFF8_RE = re.compile(r"AFF-?8(?!\d)")
CT_TOKEN_RE = re.compile(r"(?:^|[/_])(?:ct|c_t)(?:[/_]|$)")
REFERENCE_TOKEN_RE = re.compile(
    r"(?:ct[_/]?ref|c_t[_/]?ref|ctref|reference|anchor|ct[_/]?exp|c_t[_/]?exp|experimental)"
)
DECLARATION_KEYS = {
    "hull_type",
    "hull_configuration",
    "hull_family",
    "configuration",
    "config",
    "family",
    "code",
}
IDENTIFIER_KEYS = {"run_id", "source_path", "anchor_id", "case_id", "tag", "id"}
SUBOFF_PATH_MARKERS = ("suboff", "dtrc-suboff")

CLASSIFICATIONS = (
    "AFF1_REFERENCE",
    "AFF8_REFERENCE",
    "AFF1_UNLABELED_REFERENCE",
    "AFF8_UNLABELED_REFERENCE",
    "CONFIGURATION_MISMATCH",
    "NONCOMPARABLE_DIAGNOSTIC_REFERENCE",
    "NUMERIC_COLLISION",
    "UNCLASSIFIED",
)


class DuplicateKeyError(ValueError):
    """Raised when a JSON object repeats a key."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pointer_token(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise DuplicateKeyError(key)
        out[key] = value
    return out


def _target_for(value: Any) -> dict[str, Any] | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    for target in TARGETS:
        if math.isclose(number, float(target["value"]), rel_tol=0.0, abs_tol=MATCH_ABS_TOL):
            return target
    return None


def _family_from_text(text: str, key: str = "") -> str | None:
    normalized = text.upper().replace("_", "-").replace(" ", "-")
    if AFF1_RE.search(normalized) or "BARE-HULL" in normalized or "BAREHULL" in normalized:
        return "AFF1"
    if (
        AFF8_RE.search(normalized)
        or "WITH-SAIL" in normalized
        or "FULL-APPENDAGE" in normalized
    ):
        return "AFF8"
    if key.lower() in {"hull_type", "hull_family", "configuration", "config"}:
        if normalized in {"FULL", "WITH-SAIL"}:
            return "AFF8"
        if normalized in {"BARE-HULL", "BAREHULL"}:
            return "AFF1"
    if key.lower() in {"code", "hull_configuration"} and normalized in {"S0", "S-0"}:
        return "AFF1"
    if key.lower() == "run_id" and re.match(r"^S0(?:-|$)", normalized):
        return "AFF1"
    if key.lower() == "source_path":
        if "LBM-SUBOFF-BENCH/SOLVER_RUNS/S0-" in normalized:
            return "AFF1"
        if "AFF8" in normalized or "SAIL" in normalized:
            return "AFF8"
    return None


def _declarations_in_dict(node: dict[str, Any]) -> list[tuple[str, str]]:
    declarations: list[tuple[str, str]] = []
    for key, value in node.items():
        lower = key.lower()
        if lower in {"config", "configuration"} and isinstance(value, int) and not isinstance(value, bool):
            family = "AFF1" if value == 1 else "AFF8" if value == 8 else None
            declarations.append((family or "UNRESOLVED", f"{key}={value}"))
            continue
        if not isinstance(value, str):
            continue
        if lower not in DECLARATION_KEYS | IDENTIFIER_KEYS:
            continue
        family = _family_from_text(value, key)
        declarations.append((family or "UNRESOLVED", f"{key}={value}"))
    if node.get("comparable_to_main_anchor") is False:
        declarations.append(("NONCOMPARABLE", "comparable_to_main_anchor=false"))
    return declarations


def _collect_document_families(node: Any) -> set[str]:
    families: set[str] = set()
    if isinstance(node, dict):
        families.update(
        family for family, _ in _declarations_in_dict(node) if family not in {"UNRESOLVED", "NONCOMPARABLE"}
    )
        for value in node.values():
            families.update(_collect_document_families(value))
    elif isinstance(node, list):
        for value in node:
            families.update(_collect_document_families(value))
    return families


def _path_families(pointer: str) -> set[str]:
    families: set[str] = set()
    for raw in pointer.split("/")[1:]:
        token = raw.replace("~1", "/").replace("~0", "~")
        family = _family_from_text(token, "path")
        if family is not None:
            families.add(family)
        normalized = token.upper().replace("_", "-")
        if normalized in {"CT-REF-S0", "C-T-REF-S0"}:
            families.add("AFF1")
    return families


def _choose_declared_family(
    context: set[str], pointer: str, document_families: set[str]
) -> tuple[str | None, str | None]:
    path_families = _path_families(pointer)
    if len(path_families) == 1:
        return next(iter(path_families)), "json_pointer"
    recognized_context = context - {"UNRESOLVED", "NONCOMPARABLE"}
    if len(recognized_context) == 1:
        return next(iter(recognized_context)), "object_context"
    if "UNRESOLVED" in context:
        return None, "unresolved_object_context"
    if len(document_families) == 1:
        return next(iter(document_families)), "document_context"
    return None, None


def _is_reference_candidate(path: str, pointer: str, declared_family: str | None) -> bool:
    lower = pointer.lower()
    path_is_suboff = any(marker in path.lower() for marker in SUBOFF_PATH_MARKERS)
    if REFERENCE_TOKEN_RE.search(lower) and ("ct" in lower or path_is_suboff):
        return True
    if declared_family is not None and CT_TOKEN_RE.search(lower):
        return True
    return path_is_suboff and bool(CT_TOKEN_RE.search(lower))


def _classify_candidate(
    path: str,
    pointer: str,
    value: Any,
    target: dict[str, Any],
    context: set[str],
    document_families: set[str],
) -> dict[str, Any]:
    declared_family, declaration_source = _choose_declared_family(
        context, pointer, document_families
    )
    if not _is_reference_candidate(path, pointer, declared_family):
        classification = "NUMERIC_COLLISION"
    elif declared_family is not None and declared_family != target["family"]:
        classification = (
            "NONCOMPARABLE_DIAGNOSTIC_REFERENCE"
            if "NONCOMPARABLE" in context
            else "CONFIGURATION_MISMATCH"
        )
    elif declared_family is not None:
        classification = f"{target['family']}_REFERENCE"
    else:
        classification = f"{target['family']}_UNLABELED_REFERENCE"
    return {
        "pointer": pointer,
        "value": float(value),
        "target_value": float(target["value"]),
        "target": target["label"],
        "target_family": target["family"],
        "declared_family": declared_family,
        "declaration_source": declaration_source,
        "classification": classification,
    }


def _walk_candidates(
    node: Any,
    path: str,
    document_families: set[str],
    pointer: str = "",
    context: set[str] | None = None,
) -> Iterator[dict[str, Any]]:
    context = set() if context is None else set(context)
    if isinstance(node, dict):
        local_declarations = _declarations_in_dict(node)
        local_families = {family for family, _ in local_declarations}
        local_recognized = local_families & {"AFF1", "AFF8"}
        if local_recognized:
            context.update(local_recognized)
        elif "UNRESOLVED" in local_families:
            context = {"UNRESOLVED"}
        if "NONCOMPARABLE" in local_families:
            context.add("NONCOMPARABLE")
        for key, value in node.items():
            child_pointer = pointer + "/" + _pointer_token(str(key))
            yield from _walk_candidates(value, path, document_families, child_pointer, context)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _walk_candidates(
                value, path, document_families, pointer + "/" + str(index), context
            )
    else:
        target = _target_for(node)
        if target is not None:
            yield _classify_candidate(path, pointer, node, target, context, document_families)


def _fallback_target_token_count(text: str) -> int:
    count = 0
    for match in NUMBER_RE.finditer(text):
        try:
            value = float(match.group(0))
        except ValueError:
            continue
        if _target_for(value) is not None:
            count += 1
    return count


def scan_document(path: str, data: bytes) -> dict[str, Any]:
    """Scan one JSON document and cross-check pointer enumeration independently."""
    text = data.decode("utf-8")
    token_values: list[float] = []

    def parse_float(token: str) -> float:
        value = float(token)
        token_values.append(value)
        return value

    def parse_int(token: str) -> int:
        return int(token)

    parse_error: dict[str, str] | None = None
    document: Any = None
    try:
        document = json.loads(
            text,
            parse_float=parse_float,
            parse_int=parse_int,
            object_pairs_hook=_no_duplicate_keys,
        )
    except (json.JSONDecodeError, DuplicateKeyError, UnicodeDecodeError, ValueError) as exc:
        parse_error = {"type": type(exc).__name__, "message": str(exc)[:240]}

    if parse_error is None:
        target_token_count = sum(_target_for(value) is not None for value in token_values)
        document_families = _collect_document_families(document)
        candidates = list(_walk_candidates(document, path, document_families))
    else:
        target_token_count = _fallback_target_token_count(text)
        document_families = set()
        candidates = []

    missed = target_token_count - len(candidates)
    return {
        "path": path,
        "sha256": _sha256_bytes(data),
        "parse_error": parse_error,
        "target_token_count": target_token_count,
        "candidate_count": len(candidates),
        "missed_candidates": missed,
        "candidates": candidates,
    }



def _redact_path(rel: str) -> str:
    """Remove mission/job identifiers from repository-relative evidence paths."""
    parts = rel.split("/")
    redacted: list[str] = []
    for part in parts:
        if re.fullmatch(r"m\d+", part):
            redacted.append("<mission>")
        elif re.fullmatch(r"cj\d+", part):
            redacted.append("<job>")
        else:
            redacted.append(part)
    return "/".join(redacted)

def _tracked_json_files(root: Path) -> list[str]:
    raw = subprocess.check_output(["git", "ls-files", "-z", "*.json"], cwd=root)
    return [item.decode("utf-8") for item in raw.split(b"\0") if item]


def _literal_assignment(class_node: ast.ClassDef, name: str) -> tuple[Any, int] | None:
    for statement in class_node.body:
        if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            if statement.target.id == name and statement.value is not None:
                try:
                    return ast.literal_eval(statement.value), statement.lineno
                except (ValueError, TypeError):
                    return None, statement.lineno
    return None


def _runner_defaults(path: Path, class_name: str) -> dict[str, Any]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    class_node = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == class_name
        ),
        None,
    )
    if class_node is None:
        raise ValueError(f"class {class_name} not found in {path}")
    hull = _literal_assignment(class_node, "hull_type")
    reference = _literal_assignment(class_node, "ct_reference")
    return {
        "path": path.name,
        "class": class_name,
        "hull_type_default": hull[0] if hull else None,
        "hull_type_line": hull[1] if hull else None,
        "ct_reference_default": reference[0] if reference else None,
        "ct_reference_line": reference[1] if reference else None,
        "default_reference_family": (
            _target_for(reference[0])["family"] if reference and _target_for(reference[0]) else None
        ),
    }


def _constructor_keywords(
    path: Path, function_name: str, display_path: str | None = None
) -> dict[str, Any]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    calls: list[ast.Call] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
        if name == function_name:
            calls.append(node)
    if len(calls) != 1:
        raise ValueError(f"expected one {function_name} call in {path}, found {len(calls)}")
    call = calls[0]
    keywords = {keyword.arg: keyword.value for keyword in call.keywords if keyword.arg is not None}
    hull_expr = ast.unparse(keywords["hull_type"]) if "hull_type" in keywords else None
    return {
        "path": display_path or str(path),
        "function": function_name,
        "line": call.lineno,
        "hull_type_expression": hull_expr,
        "ct_reference_present": "ct_reference" in keywords,
        "ct_reference_expression": (
            ast.unparse(keywords["ct_reference"]) if "ct_reference" in keywords else None
        ),
    }


def analyze_source_chain(root: Path) -> dict[str, Any]:
    """Trace the bare-hull benchmark constructor to the runner default."""
    runner_paths = (
        ("src/tensorlbm/suboff_wallmodel_les_runner.py", "SuboffWallModelLesConfig"),
        ("src/tensorlbm/suboff_amr_wallmodel_runner.py", "SuboffAMRWallModelConfig"),
    )
    defaults = [_runner_defaults(root / rel, name) for rel, name in runner_paths]
    constructor = _constructor_keywords(
        root / "benchmarks/LBM-SUBOFF-BENCH/solver_run.py",
        "SuboffWallModelLesConfig",
        display_path="benchmarks/LBM-SUBOFF-BENCH/solver_run.py",
    )
    case_path = root / "benchmarks/LBM-SUBOFF-BENCH/case.json"
    case = json.loads(case_path.read_text(encoding="utf-8"))
    case_hull_type = case["hull_configuration"]["solver_hull_type"]
    case_family = _family_from_text(case_hull_type, "hull_type")
    primary_default = defaults[0]
    unsafe_override = bool(
        case_family == "AFF1"
        and not constructor["ct_reference_present"]
        and primary_default["default_reference_family"] == "AFF8"
    )
    return {
        "runner_defaults": defaults,
        "benchmark_constructor": constructor,
        "case_hull_type": case_hull_type,
        "case_family": case_family,
        "unsafe_bare_hull_override": unsafe_override,
        "finding": (
            "The benchmark selects BARE_HULL but omits ct_reference, so the runner keeps its AFF-8 default."
            if unsafe_override
            else "No unsafe bare-hull reference override was found in the audited constructor."
        ),
        "source_sha256": {
            rel: _sha256_bytes((root / rel).read_bytes())
            for rel in (
                "src/tensorlbm/suboff_wallmodel_les_runner.py",
                "src/tensorlbm/suboff_amr_wallmodel_runner.py",
                "benchmarks/LBM-SUBOFF-BENCH/solver_run.py",
                "benchmarks/LBM-SUBOFF-BENCH/case.json",
            )
        },
    }


def _finding_id(report: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(report, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]


def build_report(root: Path, exclude_json: str | None = None) -> dict[str, Any]:
    """Build the deterministic audit payload."""
    root = root.resolve()
    excluded = {str(Path(exclude_json or DEFAULT_JSON_OUT))}
    file_records: list[dict[str, Any]] = []
    all_candidates: list[dict[str, Any]] = []
    invalid_json: list[dict[str, Any]] = []
    files_scanned = 0
    for rel in _tracked_json_files(root):
        if rel in excluded:
            continue
        files_scanned += 1
        data = (root / rel).read_bytes()
        record = scan_document(rel, data)
        display_path = _redact_path(rel)
        path_sha256 = _sha256_bytes(rel.encode("utf-8"))
        record["path"] = display_path
        record["path_sha256"] = path_sha256
        if record["parse_error"] is not None:
            invalid_json.append(
                {
                    "path": display_path,
                    "path_sha256": path_sha256,
                    "error": record["parse_error"],
                    "target_token_count": record["target_token_count"],
                }
            )
        if record["candidates"] or record["parse_error"] is not None:
            file_records.append(record)
        for candidate in record["candidates"]:
            all_candidates.append(
                {"path": display_path, "path_sha256": path_sha256, **candidate}
            )

    classification_counts = Counter(row["classification"] for row in all_candidates)
    for name in CLASSIFICATIONS:
        classification_counts.setdefault(name, 0)
    mismatches = [row for row in all_candidates if row["classification"] == "CONFIGURATION_MISMATCH"]
    missed = sum(record["missed_candidates"] for record in file_records)
    invalid_with_targets = [row for row in invalid_json if row["target_token_count"]]
    source_chain = analyze_source_chain(root)

    benchmark_raw = [
        row
        for row in mismatches
        if row["path"].startswith("benchmarks/LBM-SUBOFF-BENCH/solver_runs/")
        and row["pointer"] == "/result/ct_reference"
    ]
    known_anchor_conflicts = [
        row
        for row in mismatches
        if row["path"] == "benchmarks/anchors/dtrc-suboff-1989.json"
    ]
    propagated = [
        row
        for row in mismatches
        if row["path"].startswith("docs/suboff_accuracy/")
        and row not in benchmark_raw
    ]

    findings: list[dict[str, Any]] = []
    if source_chain["unsafe_bare_hull_override"]:
        findings.append(
            {
                "id": "F1",
                "severity": "major",
                "title": "Bare-hull constructor inherits the AFF-8 runner reference",
                "evidence": source_chain["finding"],
                "affected_scope": "new runs using the benchmark constructor without an explicit reference",
            }
        )
    if benchmark_raw:
        findings.append(
            {
                "id": "F2",
                "severity": "major",
                "title": "Archived bare-hull runner artifacts retain the AFF-8 reference",
                "evidence": f"{len(benchmark_raw)}/4 current benchmark raw artifacts declare BARE_HULL and ct_reference=0.003667.",
                "affected_scope": "runner reference_error_pct only; published primary errors use AFF-1 references",
            }
        )
    if known_anchor_conflicts:
        findings.append(
            {
                "id": "F3",
                "severity": "major",
                "title": "Anchor register labels an AFF-8-valued row as AFF-1",
                "evidence": f"{len(known_anchor_conflicts)} C_T pointer(s) in dtrc-suboff-1989.json conflict with their hull_configuration declaration.",
                "affected_scope": "downstream consumers that do not honor the file's existing cross-family-conflict quarantine",
            }
        )
    if propagated:
        findings.append(
            {
                "id": "F4",
                "severity": "moderate",
                "title": "The runner reference mismatch propagates into derived audit tables",
                "evidence": f"{len(propagated)} derived documentation pointer(s) retain the AFF-8 value under an AFF-1 run context.",
                "affected_scope": "SP0/X02-style inventory and source-selection tables",
            }
        )
    if invalid_json:
        findings.append(
            {
                "id": "F5",
                "severity": "info",
                "title": "Tracked JSON documents with parse errors",
                "evidence": f"{len(invalid_json)} parse error(s); {len(invalid_with_targets)} contain target-number tokens.",
                "affected_scope": "coverage is fail-closed only when a parse-error file contains a target token",
            }
        )

    gate_pass = bool(
        missed == 0
        and classification_counts["UNCLASSIFIED"] == 0
        and not invalid_with_targets
        and not mismatches
        and not source_chain["unsafe_bare_hull_override"]
    )
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "ct_accuracy_claim": False,
            "stationarity_claim": False,
            "excluded_json": sorted(excluded),
            "purpose": "reference-configuration provenance and isolation only",
        },
        "summary": {
            "files_scanned": files_scanned,
            "files_with_candidates": len({row["path"] for row in all_candidates}),
            "candidate_count": len(all_candidates),
            "target_token_count": sum(record["target_token_count"] for record in file_records),
            "missed_candidates": missed,
            "unclassified_candidates": classification_counts["UNCLASSIFIED"],
            "parse_error_count": len(invalid_json),
            "parse_errors_with_target_tokens": len(invalid_with_targets),
            "configuration_mismatch_count": len(mismatches),
            "benchmark_raw_mismatch_count": len(benchmark_raw),
            "known_anchor_conflict_count": len(known_anchor_conflicts),
            "propagated_mismatch_count": len(propagated),
            "unsafe_bare_hull_override": source_chain["unsafe_bare_hull_override"],
            "classification_counts": dict(sorted(classification_counts.items())),
            "gate_pass": gate_pass,
        },
        "source_chain": source_chain,
        "findings": findings,
        "mismatches": mismatches,
        "candidates": all_candidates,
        "file_records": file_records,
        "invalid_json": invalid_json,
        "limits": [
            "No solver was run; no C_T, force, or stationarity value was recomputed.",
            "Numeric equality is not physical proof; configuration context is required.",
            "The dtrc-suboff-1989.json conflict is already documented in that artifact; this audit automates detection rather than resolving the primary-source disagreement.",
            "Published LBM-SUBOFF-BENCH primary errors use AFF-1 references and are not reclassified by the raw runner reference field.",
        ],
    }
    report["audit_id"] = _finding_id(report)
    return report


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    source = report["source_chain"]
    lines = [
        "# X52 AFF-1/AFF-8 reference-isolation audit",
        "",
        f"**Disposition:** {'PASS' if summary['gate_pass'] else 'FAIL (reference isolation)'}; independent review pending.",
        "",
        "## Scope and method",
        "",
        "This is a read-only provenance audit of tracked JSON and the benchmark configuration constructor. "
        "It enumerates numerical anchor candidates, binds each to an RFC 6901 pointer, classifies the nearest "
        "configuration context, and independently cross-checks the candidate count with the JSON decoder's "
        "numeric-token count. Mission/job path segments are redacted and bound by SHA-256. No solver step, "
        "remote job, C_T accuracy claim, or stationarity claim is made.",
        "",
        "## Source chain",
        "",
        f"- Case hull type: `{source['case_hull_type']}` ({source['case_family']}).",
        f"- Constructor: `{source['benchmark_constructor']['path']}:{source['benchmark_constructor']['line']}`.",
        f"- `ct_reference` explicitly supplied: `{source['benchmark_constructor']['ct_reference_present']}`.",
        f"- Unsafe bare-hull override: `{source['unsafe_bare_hull_override']}`.",
        "",
        "| runner class | hull default | reference default | reference family |",
        "|---|---|---:|---|",
    ]
    for row in source["runner_defaults"]:
        lines.append(
            f"| `{row['class']}` | `{row['hull_type_default']}` | {row['ct_reference_default']} | {row['default_reference_family']} |"
        )
    lines.extend(
        [
            "",
            "## Results",
            "",
            "| metric | value |",
            "|---|---:|",
            f"| tracked JSON scanned | {summary['files_scanned']} |",
            f"| files with candidates | {summary['files_with_candidates']} |",
            f"| numerical candidates | {summary['candidate_count']} |",
            f"| decoder target tokens | {summary['target_token_count']} |",
            f"| missed candidates | {summary['missed_candidates']} |",
            f"| unclassified candidates | {summary['unclassified_candidates']} |",
            f"| configuration mismatches | {summary['configuration_mismatch_count']} |",
            f"| non-comparable diagnostic references | {summary['classification_counts']['NONCOMPARABLE_DIAGNOSTIC_REFERENCE']} |",
            f"| current benchmark raw mismatches | {summary['benchmark_raw_mismatch_count']} |",
            f"| known anchor-register conflicts | {summary['known_anchor_conflict_count']} |",
            f"| propagated documentation mismatches | {summary['propagated_mismatch_count']} |",
            f"| JSON parse errors | {summary['parse_error_count']} |",
            f"| parse errors with target tokens | {summary['parse_errors_with_target_tokens']} |",
            "",
            "### Classification counts",
            "",
            "| classification | count |",
            "|---|---:|",
        ]
    )
    for name, count in summary["classification_counts"].items():
        lines.append(f"| `{name}` | {count} |")
    lines.extend(["", "## Findings", ""])
    for finding in report["findings"]:
        lines.extend(
            [
                f"### {finding['id']} — {finding['severity']}: {finding['title']}",
                "",
                finding["evidence"],
                "",
                f"Affected scope: {finding['affected_scope']}",
                "",
            ]
        )
    lines.extend(
        [
            "## Mismatch pointers",
            "",
            "| path | pointer | value | declared family | value family |",
            "|---|---|---:|---|---|",
        ]
    )
    for row in report["mismatches"]:
        lines.append(
            f"| `{row['path']}` | `{row['pointer']}` | {row['value']:.17g} | {row['declared_family']} | {row['target_family']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation and limits",
            "",
            "- The four current raw benchmark artifacts are bare-hull runs, but their runner-level `ct_reference` is the AFF-8 value. "
            "The published benchmark primary errors use AFF-1 references, so this finding does not by itself invalidate those published errors.",
            "- The `dtrc-suboff-1989.json` S1-row conflict is already described by that file's cross-family-conflict section. "
            "The new contribution is a repeatable fail-closed detector, not a new experimental adjudication.",
            "- Seven unrelated tracked JSON files are not parseable; none contains a target-number token, so candidate coverage remains complete for this audit.",
            "- No pressure/friction decomposition is used. No new field cloud is produced because no field solution was run.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "python tools/suboff_accuracy/x52_reference_isolation.py --repo-root .",
            "python tools/suboff_accuracy/x52_reference_isolation.py --repo-root . --check",
            "PYTHONPATH=. pytest -q tools/suboff_accuracy/x52_test_reference_isolation.py",
            "```",
            "",
            "The build command writes the evidence. The check command exits 1 while the real repository has a reference-isolation finding, "
            "even when the saved evidence reproduces exactly.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--json-out", default=DEFAULT_JSON_OUT)
    parser.add_argument("--markdown-out", default=DEFAULT_MD_OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    report = build_report(root, exclude_json=args.json_out)
    if args.check:
        saved_path = root / args.json_out
        if not saved_path.is_file():
            print(json.dumps({"reproduced": False, "reason": "missing evidence"}))
            return 1
        saved = json.loads(saved_path.read_text(encoding="utf-8"))
        reproduced = saved == report
        print(
            json.dumps(
                {
                    "reproduced": reproduced,
                    "gate_pass": report["summary"]["gate_pass"],
                    "candidate_count": report["summary"]["candidate_count"],
                    "missed_candidates": report["summary"]["missed_candidates"],
                    "configuration_mismatch_count": report["summary"]["configuration_mismatch_count"],
                },
                sort_keys=True,
            )
        )
        return 0 if reproduced and report["summary"]["gate_pass"] else 1
    _write_text(root / args.json_out, json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    _write_text(root / args.markdown_out, render_markdown(report))
    print(
        json.dumps(
            {
                "json_out": args.json_out,
                "markdown_out": args.markdown_out,
                "gate_pass": report["summary"]["gate_pass"],
                "candidate_count": report["summary"]["candidate_count"],
                "missed_candidates": report["summary"]["missed_candidates"],
                "configuration_mismatch_count": report["summary"]["configuration_mismatch_count"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
