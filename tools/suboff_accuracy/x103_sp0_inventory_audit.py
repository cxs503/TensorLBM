#!/usr/bin/env python3
"""Read-only adversarial audit of the saved SP0 SUBOFF inventory.

The audit binds the saved inventory to its recorded git snapshot, reconstructs
its file scope from the implementation rather than trusting the declaration,
and compares solver-run summary fields with the authoritative aggregated
benchmark results.  It never executes a solver or rewrites SP0 evidence.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

EXPECTED_SOURCE_COMMIT = "57007604ee42"
INVENTORY_PATH = "docs/suboff_accuracy/SP0_inventory.json"
RESULTS_PATH = "benchmarks/LBM-SUBOFF-BENCH/results.json"
SOLVER_PREFIX = "benchmarks/LBM-SUBOFF-BENCH/solver_runs/"
SEMANTIC_FIELDS = ("C_T", "C_T_ref", "rel_err", "ci95_pct")
LEGACY_POINTERS = {
    "C_T": "/result/Ct_cv",
    "C_T_ref": "/result/ct_reference",
    "rel_err": "/result/reference_error_pct",
    "ci95_pct": "/result/drag_stationarity/confidence95_half_width_pct",
}
MERGE_COMMITS = ("25e79e240", "0c1cc736c", "0c5d2e0b1")


class AuditMismatch(ValueError):
    """Raised when an evidence report differs from the recomputed audit."""


def _git(repo: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout


def _git_text(repo: Path, *args: str) -> str:
    return _git(repo, *args).decode("utf-8").strip()


def _load_json(repo: Path, rel: str) -> Any:
    return json.loads((repo / rel).read_text(encoding="utf-8"))


def _load_json_at_commit(repo: Path, commit: str, rel: str) -> Any:
    raw = _git(repo, "show", f"{commit}:{rel}")
    return json.loads(raw.decode("utf-8"))


def _extract_asset_patterns(source: str) -> list[str]:
    """Read the literal pattern list from the snapshot's _asset_paths."""
    tree = ast.parse(source)
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name != "_asset_paths":
            continue
        for child in node.body:
            if not isinstance(child, ast.Assign):
                continue
            if not any(isinstance(t, ast.Name) and t.id == "patterns" for t in child.targets):
                continue
            value = ast.literal_eval(child.value)
            if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
                raise ValueError("asset patterns are not a literal string list")
            return value
    raise ValueError("could not find _asset_paths patterns")


def _glob_regex(pattern: str) -> re.Pattern[str]:
    """Translate the glob subset used by SP0 without letting * cross '/'."""
    out: list[str] = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("^" + "".join(out) + "$")


def _expand_patterns(patterns: Iterable[str], paths: Iterable[str]) -> set[str]:
    path_list = list(paths)
    expanded: set[str] = set()
    for pattern in patterns:
        regex = _glob_regex(pattern)
        expanded.update(path for path in path_list if regex.fullmatch(path))
    return expanded


def _snapshot_paths(repo: Path, commit: str) -> set[str]:
    text = _git_text(repo, "ls-tree", "-r", "--name-only", commit)
    return set(text.splitlines())


def _pr_doc_paths(repo: Path, snapshot: set[str]) -> set[str]:
    paths: set[str] = set()
    for merge in MERGE_COMMITS:
        text = _git_text(repo, "diff", f"{merge}^1", merge, "--name-only", "--", "docs/")
        paths.update(path for path in text.splitlines() if path in snapshot)
    return paths


def _category(rel: str) -> str:
    if rel.startswith("examples/"):
        return "example"
    if rel.startswith("benchmarks/LBM-SUBOFF-BENCH/"):
        return "registered_benchmark"
    if rel.startswith("benchmarks/"):
        return "benchmark_asset"
    if rel.startswith("scripts/"):
        return "script"
    return "documentation"


def _batch_blobs(repo: Path, commit: str, paths: Iterable[str]) -> dict[str, bytes]:
    """Fetch many blobs through one git cat-file process."""
    proc = subprocess.Popen(
        ["git", "-C", str(repo), "cat-file", "--batch"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None
    blobs: dict[str, bytes] = {}
    try:
        for rel in paths:
            proc.stdin.write(f"{commit}:{rel}\n".encode("utf-8"))
            proc.stdin.flush()
            header = proc.stdout.readline().decode("utf-8").strip().split()
            if len(header) != 3 or header[1] != "blob":
                raise ValueError(f"missing blob for {rel}: {header}")
            size = int(header[2])
            data = proc.stdout.read(size)
            if len(data) != size:
                raise ValueError(f"short blob read for {rel}")
            if proc.stdout.read(1) != b"\n":
                raise ValueError(f"missing blob terminator for {rel}")
            blobs[rel] = data
    finally:
        proc.stdin.close()
        proc.wait(timeout=30)
    if proc.returncode != 0:
        raise ValueError("git cat-file failed")
    return blobs


def _source_binding(repo: Path, commit: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    blobs = _batch_blobs(repo, commit, [r["source_path"] for r in records])
    mismatches: list[dict[str, Any]] = []
    sha_matches = 0
    size_matches = 0
    for record in records:
        rel = record["source_path"]
        data = blobs[rel]
        sha = hashlib.sha256(data).hexdigest()
        sha_ok = sha == record["sha256"]
        size_ok = len(data) == record["size_bytes"]
        sha_matches += int(sha_ok)
        size_matches += int(size_ok)
        if not sha_ok or not size_ok:
            mismatches.append(
                {
                    "source_path": rel,
                    "saved_sha256": record["sha256"],
                    "recomputed_sha256": sha,
                    "saved_size_bytes": record["size_bytes"],
                    "recomputed_size_bytes": len(data),
                }
            )
    return {
        "records_checked": len(records),
        "sha256_match": sha_matches,
        "size_match": size_matches,
        "missing_paths": [],
        "mismatches": mismatches,
    }


def _scope_audit(
    repo: Path,
    commit: str,
    inventory: dict[str, Any],
    implemented_patterns: list[str],
) -> dict[str, Any]:
    records = inventory["records"]
    saved_paths = {r["source_path"] for r in records}
    snapshot = _snapshot_paths(repo, commit)
    expanded = _expand_patterns(implemented_patterns, snapshot)
    expanded.update(_pr_doc_paths(repo, snapshot))
    declared = list(inventory["scope"]["patterns"])
    declared_globs = [p for p in declared if not p.startswith("docs changed by PR")]
    undeclared = [p for p in implemented_patterns if p not in declared_globs]
    declared_not_implemented = [p for p in declared_globs if p not in implemented_patterns]
    undeclared_files: set[str] = set()
    for pattern in undeclared:
        undeclared_files.update(_expand_patterns([pattern], saved_paths))
    saved_counts = Counter(_category(path) for path in saved_paths)
    return {
        "saved_file_count": inventory["scope"]["file_count"],
        "saved_counts_by_type": inventory["scope"]["counts_by_type"],
        "recomputed_counts_by_type": dict(sorted(saved_counts.items())),
        "category_counts_match": dict(sorted(saved_counts.items())) == inventory["scope"]["counts_by_type"],
        "declared_patterns": declared,
        "implemented_patterns": implemented_patterns,
        "undeclared_patterns": undeclared,
        "declared_not_implemented": declared_not_implemented,
        "snapshot_expanded_file_count": len(expanded),
        "missing_from_inventory": sorted(expanded - saved_paths),
        "extra_in_inventory": sorted(saved_paths - expanded),
        "undeclared_pattern_file_count": len(undeclared_files),
        "undeclared_pattern_files": sorted(undeclared_files),
    }


def _authoritative_runs(results: dict[str, Any]) -> dict[str, dict[str, Any]]:
    runs: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(results["solver_runs"]):
        runs[row["run_id"]] = {
            "C_T": row["Ct_sim_primary"],
            "C_T_ref": row["CT_ref_S0"],
            "rel_err": row["err_pct_M1"],
            "ci95_pct": row["stationarity_post_warmup"]["confidence95_half_width_pct"],
            "pointers": {
                "C_T": f"/solver_runs/{index}/Ct_sim_primary",
                "C_T_ref": f"/solver_runs/{index}/CT_ref_S0",
                "rel_err": f"/solver_runs/{index}/err_pct_M1",
                "ci95_pct": f"/solver_runs/{index}/stationarity_post_warmup/confidence95_half_width_pct",
            },
        }
    return runs


def _pointer_value(data: Any, pointer: str) -> Any:
    if pointer in ("", "/"):
        return data
    node = data
    for part in pointer.split("/")[1:]:
        if isinstance(node, list):
            node = node[int(part)]
        else:
            node = node[part]
    return node


def _selected_pointer(record: dict[str, Any], field: str) -> str | None:
    hits = record.get("field_provenance", {}).get(field, [])
    for hit in hits:
        if hit.get("value") == record.get(field):
            return hit["pointer"]
    return None


def _difference(inventory_value: Any, authoritative_value: Any) -> dict[str, Any]:
    if isinstance(inventory_value, (int, float)) and not isinstance(inventory_value, bool):
        if isinstance(authoritative_value, (int, float)) and not isinstance(authoritative_value, bool):
            absolute = float(inventory_value) - float(authoritative_value)
            relative = absolute / float(authoritative_value) if authoritative_value else None
            return {"absolute_difference": absolute, "relative_difference": relative}
    return {"absolute_difference": None, "relative_difference": None}


def _semantic_audit(
    repo: Path,
    commit: str,
    inventory: dict[str, Any],
    authoritative: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    field_mismatches = 0
    for record in inventory["records"]:
        rel = record["source_path"]
        if not rel.startswith(SOLVER_PREFIX) or not rel.endswith(".json"):
            continue
        run_id = record.get("run_id")
        if run_id not in authoritative:
            raise ValueError(f"solver record has no authoritative run: {rel}")
        source = _load_json_at_commit(repo, commit, rel)
        mismatches: list[dict[str, Any]] = []
        for field in SEMANTIC_FIELDS:
            inventory_value = record.get(field)
            authoritative_value = authoritative[run_id][field]
            if inventory_value == authoritative_value:
                continue
            field_mismatches += 1
            pointer = _selected_pointer(record, field)
            legacy_match = (
                pointer == LEGACY_POINTERS[field]
                and _pointer_value(source, pointer) == inventory_value
            )
            mismatches.append(
                {
                    "field": field,
                    "inventory_value": inventory_value,
                    "inventory_pointer": pointer,
                    "authoritative_value": authoritative_value,
                    "authoritative_pointer": authoritative[run_id]["pointers"][field],
                    "legacy_source_match": legacy_match,
                    **_difference(inventory_value, authoritative_value),
                }
            )
        rows.append(
            {
                "source_path": rel,
                "run_id": run_id,
                "mismatch_count": len(mismatches),
                "mismatches": mismatches,
            }
        )
    return {
        "authoritative_source": RESULTS_PATH,
        "solver_records_checked": len(rows),
        "solver_records_with_mismatch": sum(row["mismatch_count"] > 0 for row in rows),
        "field_mismatch_count": field_mismatches,
        "fields": list(SEMANTIC_FIELDS),
        "records": rows,
    }


def _candidate_audit(
    inventory: dict[str, Any],
    authoritative: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in inventory["records"]:
        for candidate in record.get("run_candidates", []):
            run_id = candidate.get("run_id")
            if run_id not in authoritative:
                raise ValueError(f"candidate has no authoritative run: {run_id}")
            present_mismatches: list[str] = []
            for field in ("C_T", "C_T_ref", "rel_err"):
                if candidate.get(field) is not None and candidate[field] != authoritative[run_id][field]:
                    present_mismatches.append(field)
            row = {
                "inventory_source_path": record["source_path"],
                "source_pointer": candidate.get("source_pointer"),
                "run_id": run_id,
                "C_T": candidate.get("C_T"),
                "C_T_ref": candidate.get("C_T_ref"),
                "rel_err": candidate.get("rel_err"),
                "present_field_mismatches": present_mismatches,
            }
            rows.append(row)
            by_run[run_id].append(row)
    conflicting: list[str] = []
    for run_id, group in sorted(by_run.items()):
        signatures = {
            json.dumps([r["C_T"], r["C_T_ref"], r["rel_err"]], sort_keys=True)
            for r in group
        }
        if len(signatures) > 1:
            conflicting.append(run_id)
    return {
        "rows": len(rows),
        "unique_run_ids": len(by_run),
        "duplicate_rows": len(rows) - len(by_run),
        "rows_with_semantic_mismatch": sum(bool(r["present_field_mismatches"]) for r in rows),
        "rows_matching_authoritative_present_fields": sum(not r["present_field_mismatches"] for r in rows),
        "conflicting_duplicate_run_ids": conflicting,
        "by_run_id": {run_id: len(group) for run_id, group in sorted(by_run.items())},
        "details": rows,
    }


def build_audit(repo: Path) -> dict[str, Any]:
    inventory = _load_json(repo, INVENTORY_PATH)
    commit = inventory["source_commit"]
    if commit != EXPECTED_SOURCE_COMMIT:
        raise ValueError(f"unexpected inventory source commit: {commit}")
    script_source = _git_text(repo, "show", f"{commit}:tools/suboff_accuracy/sp0_inventory.py")
    implemented_patterns = _extract_asset_patterns(script_source)
    results = _load_json_at_commit(repo, commit, RESULTS_PATH)
    authoritative = _authoritative_runs(results)
    binding = _source_binding(repo, commit, inventory["records"])
    scope = _scope_audit(repo, commit, inventory, implemented_patterns)
    semantic = _semantic_audit(repo, commit, inventory, authoritative)
    candidates = _candidate_audit(inventory, authoritative)
    checks = {
        "hash_binding_pass": (
            binding["records_checked"] == len(inventory["records"])
            and binding["sha256_match"] == len(inventory["records"])
            and binding["size_match"] == len(inventory["records"])
            and not binding["mismatches"]
        ),
        "scope_reconstruction_pass": (
            scope["snapshot_expanded_file_count"] == scope["saved_file_count"]
            and not scope["missing_from_inventory"]
            and not scope["extra_in_inventory"]
            and scope["category_counts_match"]
        ),
        "scope_metadata_pass": not scope["undeclared_patterns"] and not scope["declared_not_implemented"],
        "semantic_pass": semantic["field_mismatch_count"] == 0,
        "candidate_uniqueness_pass": candidates["duplicate_rows"] == 0 and not candidates["conflicting_duplicate_run_ids"],
    }
    overall = "PASS" if all(checks.values()) else "REQUEST_CHANGES"
    return {
        "schema": "suboff-accuracy-x103-sp0-inventory-audit/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": commit,
        "inventory_path": INVENTORY_PATH,
        "scope": scope,
        "source_binding": binding,
        "semantic": semantic,
        "candidates": candidates,
        "checks": checks,
        "verdict": overall,
        "limitations": [
            "No solver was executed; this audit does not assess physical C_T accuracy or stationarity.",
            "The authoritative comparison is the saved aggregated results.json at the inventory snapshot, not a new experiment.",
            "Candidate duplication may be useful provenance, but flattening the rows without run_id canonicalization is unsafe.",
            "The SP0 analysis report reads results.json directly; this finding concerns the inventory as a machine-readable run table.",
            "The executor is not an independent reviewer; disposition remains pending independent review.",
            "Later inventory snapshots were not audited, so counts are not extrapolated beyond source commit 57007604ee42.",
        ],
    }


def _without_timestamp(report: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(report, dict):
        raise AuditMismatch("report is not an object")
    if "generated_utc" not in report or not isinstance(report["generated_utc"], str):
        raise AuditMismatch("generated_utc is missing or not a string")
    return {key: value for key, value in report.items() if key != "generated_utc"}


def _first_difference(actual: Any, expected: Any, path: str = "$") -> str | None:
    if type(actual) is not type(expected):
        return f"{path}: type {type(actual).__name__} != {type(expected).__name__}"
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            return f"{path}: keys differ"
        for key in expected:
            diff = _first_difference(actual[key], expected[key], f"{path}.{key}")
            if diff:
                return diff
        return None
    if isinstance(expected, list):
        if len(actual) != len(expected):
            return f"{path}: length {len(actual)} != {len(expected)}"
        for index, (left, right) in enumerate(zip(actual, expected)):
            diff = _first_difference(left, right, f"{path}[{index}]")
            if diff:
                return diff
        return None
    if actual != expected:
        return f"{path}: {actual!r} != {expected!r}"
    return None


def strict_compare_reports(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    """Fail closed on every difference except the generation timestamp."""
    diff = _first_difference(_without_timestamp(actual), _without_timestamp(expected))
    if diff:
        raise AuditMismatch(diff)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100.0:+.6f}%"


def render_md(audit: dict[str, Any]) -> str:
    scope = audit["scope"]
    binding = audit["source_binding"]
    semantic = audit["semantic"]
    candidates = audit["candidates"]
    lines = [
        "# X103 — SP0 inventory semantic and scope adversarial audit",
        "",
        f"**Headline — DONE —** {semantic['field_mismatch_count']}/{semantic['solver_records_checked'] * len(SEMANTIC_FIELDS)} solver-summary fields mismatch, {candidates['duplicate_rows']} duplicate candidate rows, {scope['undeclared_pattern_file_count']} files enter through an undeclared scope pattern.",
        "",
        "Status: **request changes before SP0 inventory is consumed as an automated run table**. Independent review is pending.",
        "",
        "## 1. Scope and baseline",
        "",
        f"The saved SP0 inventory contains {scope['saved_file_count']} files at source commit `{audit['source_commit']}`. The audit binds every saved path, size and SHA-256 to that snapshot, reconstructs the file set from the implementation, and compares the four registered solver-run summaries with `{RESULTS_PATH}`.",
        "",
        "No solver step, force evaluation, stationarity calculation, remote job, or physical-accuracy claim is made.",
        "",
        "## 2. Method",
        "",
        "1. Read the snapshot's `sp0_inventory.py` and extract the literal `_asset_paths` pattern list with AST parsing.",
        "2. Expand those patterns over the snapshot tree, add the three named documentation diffs, and compare the reconstructed set with the saved inventory.",
        "3. Stream all saved blobs through one `git cat-file --batch` process and recompute size and SHA-256.",
        "4. Compare `C_T`, `C_T_ref`, `rel_err`, and `ci95_pct` for every solver-run record with the aggregated `results.json` values and exact JSON pointers.",
        "5. Flatten all `run_candidates`, canonicalize by `run_id`, and detect duplicate or conflicting rows.",
        "",
        "## 3. Source binding and scope reconstruction",
        "",
        "| check | result |",
        "|---|---:|",
        f"| saved records | {scope['saved_file_count']} |",
        f"| SHA-256 matches | {binding['sha256_match']}/{binding['records_checked']} |",
        f"| size matches | {binding['size_match']}/{binding['records_checked']} |",
        f"| reconstructed snapshot files | {scope['snapshot_expanded_file_count']} |",
        f"| missing / extra paths | {len(scope['missing_from_inventory'])} / {len(scope['extra_in_inventory'])} |",
        f"| undeclared implemented patterns | {len(scope['undeclared_patterns'])} |",
        f"| files from undeclared patterns | {scope['undeclared_pattern_file_count']} |",
        "",
        "The undeclared pattern is `benchmarks/suboff_*/**/*`. It is active in the implementation but absent from `scope.patterns`; therefore the declared scope cannot reproduce the saved 317-file set.",
        "",
        "## 4. Solver-summary semantic mismatches",
        "",
        "| run | field | inventory value | inventory pointer | authoritative value | authoritative pointer | relative difference |",
        "|---|---|---:|---|---:|---|---:|",
    ]
    for record in semantic["records"]:
        for mismatch in record["mismatches"]:
            lines.append(
                f"| `{record['run_id']}` | `{mismatch['field']}` | {mismatch['inventory_value']!r} | `{mismatch['inventory_pointer']}` | {mismatch['authoritative_value']!r} | `{mismatch['authoritative_pointer']}` | {_pct(mismatch['relative_difference'])} |"
            )
    lines.extend(
        [
            "",
            f"All {semantic['solver_records_with_mismatch']}/{semantic['solver_records_checked']} solver records mismatch on all four fields. Each inventory value is byte-for-byte the legacy `/result` field named by its provenance pointer; the defect is semantic selection, not a stale hash or a transcription error in this audit.",
            "",
            "## 5. Candidate duplication and conflict",
            "",
            f"The inventory contains {candidates['rows']} candidate rows but only {candidates['unique_run_ids']} unique `run_id` values, giving {candidates['duplicate_rows']} duplicate rows. {candidates['rows_with_semantic_mismatch']} candidate rows contradict the authoritative present fields, while {candidates['rows_matching_authoritative_present_fields']} match. Conflicting duplicate groups: {', '.join('`' + x + '`' for x in candidates['conflicting_duplicate_run_ids'])}.",
            "",
            "| run_id | candidate rows |",
            "|---|---:|",
        ]
    )
    for run_id, count in candidates["by_run_id"].items():
        lines.append(f"| `{run_id}` | {count} |")
    lines.extend(
        [
            "",
            "## 6. Severity-ranked findings and disposition",
            "",
            "1. **High — solver-run records select legacy whole-series and non-primary reference fields.** The inventory's `C_T`, `C_T_ref`, `rel_err`, and `ci95_pct` disagree with the aggregated post-warmup primary values in 16/16 comparisons. A consumer that ranks or gates on these records can reverse the intended meaning of the benchmark.",
            "2. **Medium — candidate rows are not unique.** Eleven rows represent four runs; four groups contain conflicting numeric signatures. Flattening `run_candidates` without canonicalization double-counts evidence and can mix legacy and authoritative values.",
            "3. **Medium — declared scope is not reproducible.** Thirty-nine files enter through an implemented but undeclared glob. Hash binding passes, but scope metadata alone cannot reconstruct the inventory.",
            "",
            "**Disposition: request changes.** Keep SP0 inventory as a provenance index only until solver summaries are taken from the authoritative aggregation, candidates are deduplicated by `run_id`, and the active pattern is declared. The SP0 analysis report itself reads `results.json` directly; this audit does not show that its published main-anchor numbers are wrong.",
            "",
            "## 7. Reproduction and limits",
            "",
            "```bash",
            "PYTHONPATH=src python3 tools/suboff_accuracy/x103_sp0_inventory_audit.py --check",
            "PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x103_test_sp0_inventory_audit.py",
            "```",
            "",
            "The strict report comparator ignores only `generated_utc`; key order is normalized, while missing keys, extra keys, type changes, numeric changes, and list changes fail closed. The audit is bound to one saved snapshot and does not claim that later inventory snapshots have the same counts.",
            "",
            "## 8. Adversarial-review deliverables",
            "",
            "- **Independence limitations:** the same executor built the auditor and its tests; no second reviewer or independent physical model was available. The authoritative values are the saved aggregation, not a new experiment.",
            "- **Scope and checks performed:** 317 snapshot hash/size bindings, exact scope reconstruction, 16 field comparisons with JSON pointers, 11 candidate-row canonicalization, 44 predeclared evidence mutations, legal timestamp/key-order controls, and CLI `--check`.",
            "- **Checks not run (unknown, not passed):** no solver step, no force or C_T computation, no stationarity re-analysis, no remote job, no later-snapshot audit, and no physical-accuracy assessment.",
            "- **Overstated claims avoided:** the audit does not claim that SP0's published main-anchor analysis is wrong; it shows that the inventory's solver-run records and candidate table are unsafe for automated ranking or gating.",
            "- **Disposition:** request changes to the inventory semantics and scope metadata; pending independent review.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=Path("docs/suboff_accuracy/X103_sp0_inventory_audit.json"))
    parser.add_argument("--report", type=Path, default=Path("docs/suboff_accuracy/X103_sp0_inventory_audit.md"))
    parser.add_argument("--check", action="store_true", help="compare saved evidence with a fresh recomputation")
    args = parser.parse_args()
    repo = args.repo.resolve()
    audit = build_audit(repo)
    if args.check:
        saved = _load_json(repo, args.output)
        strict_compare_reports(saved, audit)
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "source_commit": audit["source_commit"],
                    "files": audit["scope"]["saved_file_count"],
                    "field_mismatches": audit["semantic"]["field_mismatch_count"],
                    "duplicate_candidates": audit["candidates"]["duplicate_rows"],
                    "undeclared_scope_files": audit["scope"]["undeclared_pattern_file_count"],
                },
                ensure_ascii=False,
            )
        )
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.report.write_text(render_md(audit), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "report": str(args.report),
                "files": audit["scope"]["saved_file_count"],
                "field_mismatches": audit["semantic"]["field_mismatch_count"],
                "duplicate_candidates": audit["candidates"]["duplicate_rows"],
                "undeclared_scope_files": audit["scope"]["undeclared_pattern_file_count"],
                "verdict": audit["verdict"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
