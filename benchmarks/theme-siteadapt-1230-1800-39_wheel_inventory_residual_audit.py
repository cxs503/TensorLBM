#!/usr/bin/env python3
"""Reproduce residual false accepts in the strict wheel inventory gate.

The audit uses real ZIP artifacts and file-system mutations.  It also mutates a
real clean gate report to exercise report-semantic validation.  No numerical
result is synthesized: every row records the reviewed gate outcome and the
cumulative gate outcome for the same artifact or report.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
LEGACY_GATE_PATH = ROOT / "tools" / "theme-siteadapt-1230-0507-57_wheel_inventory_gate.py"
RESIDUAL_GATE_PATH = ROOT / "tools" / "theme-siteadapt-1230-1800-39_wheel_inventory_residual_gate.py"
LEGACY_AUDIT_PATH = ROOT / "benchmarks" / "theme-siteadapt-1230-0507-57_wheel_inventory_audit.py"
SCHEMA_VERSION = "1.0"
SUITE_NAME = "tensorlbm-residual-wheel-inventory-audit"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


LEGACY = _load_module("residual_audit_legacy_gate", LEGACY_GATE_PATH)
RESIDUAL = _load_module("residual_audit_residual_gate", RESIDUAL_GATE_PATH)
LEGACY_AUDIT = _load_module("residual_audit_legacy_builder", LEGACY_AUDIT_PATH)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit() -> tuple[str, bool]:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unavailable", False
    return completed.stdout.strip(), True


def _subject_identity() -> dict[str, Any]:
    commit, git_available = _git_commit()
    paths = (
        LEGACY_GATE_PATH,
        RESIDUAL_GATE_PATH,
        LEGACY_AUDIT_PATH,
        LEGACY_AUDIT.SMOKE_PATH,
        Path(__file__).resolve(),
    )
    return {
        "commit": commit,
        "git_available": git_available,
        "files": {path.relative_to(ROOT).as_posix(): _sha256_file(path) for path in paths},
    }


def _tiny_wheel(workspace: Path) -> tuple[Path, Path]:
    wheel = workspace / "tiny.whl"
    root = workspace / "site"
    root.mkdir(parents=True)
    entries = {
        "tensorlbm/__init__.py": b"VALUE = 1\n",
        "tensorlbm/data.json": b'{"probe": 137}\n',
        "lbm/__init__.py": b"VALUE = 2\n",
    }
    with ZipFile(wheel, "w", compression=ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    with ZipFile(wheel) as archive:
        archive.extractall(root)
    return wheel, root


def _rewrite_wheel_mode(wheel: Path, member: str, mode: int) -> Path:
    changed = wheel.with_name("mode-mutated.whl")
    with ZipFile(wheel) as source, ZipFile(changed, "w", compression=ZIP_DEFLATED) as target:
        for info in source.infolist():
            if info.filename == member:
                info.external_attr = mode << 16
            target.writestr(info, source.read(info.filename))
    return changed


def _hardlink_expected_file(workspace: Path, wheel: Path, root: Path) -> Path | None:
    target = root / "tensorlbm" / "data.json"
    external = workspace / "outside-data.json"
    shutil.copy2(target, external)
    target.unlink()
    os.link(external, target)
    return None


def _pycache_source(workspace: Path, wheel: Path, root: Path) -> Path | None:
    cache = root / "tensorlbm" / "__pycache__"
    cache.mkdir()
    (cache / "hidden.py").write_text("VALUE = 137\n", encoding="utf-8")
    return None


def _pycache_data(workspace: Path, wheel: Path, root: Path) -> Path | None:
    cache = root / "tensorlbm" / "__pycache__"
    cache.mkdir()
    (cache / "hidden.json").write_text('{"probe": 137}\n', encoding="utf-8")
    return None


def _nested_pycache_source(workspace: Path, wheel: Path, root: Path) -> Path | None:
    cache = root / "tensorlbm" / "nested" / "__pycache__"
    cache.mkdir(parents=True)
    (cache / "hidden.py").write_text("VALUE = 137\n", encoding="utf-8")
    return None


def _pycache_named_file(workspace: Path, wheel: Path, root: Path) -> Path | None:
    (root / "tensorlbm" / "__pycache__").write_bytes(b"not a directory")
    return None


def _setuid_expected_file(workspace: Path, wheel: Path, root: Path) -> Path | None:
    os.chmod(root / "tensorlbm" / "data.json", 0o4755)
    return None


def _executable_expected_file(workspace: Path, wheel: Path, root: Path) -> Path | None:
    os.chmod(root / "tensorlbm" / "data.json", 0o755)
    return None


def _fifo_wheel_member(workspace: Path, wheel: Path, root: Path) -> Path:
    return _rewrite_wheel_mode(wheel, "tensorlbm/data.json", stat.S_IFIFO | 0o600)


def _directory_wheel_member(workspace: Path, wheel: Path, root: Path) -> Path:
    return _rewrite_wheel_mode(wheel, "tensorlbm/data.json", stat.S_IFDIR | 0o755)


def _control_character_wheel_member(workspace: Path, wheel: Path, root: Path) -> Path:
    changed = wheel.with_name("control-mutated.whl")
    name = "tensorlbm/bad\nname.py"
    with ZipFile(wheel) as source, ZipFile(changed, "w", compression=ZIP_DEFLATED) as target:
        for info in source.infolist():
            target.writestr(info, source.read(info.filename))
        target.writestr(name, b"VALUE = 137\n")
    (root / name).write_bytes(b"VALUE = 137\n")
    return changed


@dataclass(frozen=True)
class ArtifactMutation:
    identifier: str
    severity: str
    description: str
    apply: Callable[[Path, Path, Path], Path | None]
    finding_field: str


ARTIFACT_MUTATIONS = (
    ArtifactMutation(
        "hardlinked_runtime_file",
        "high",
        "replace an expected runtime file with a same-content hard link",
        _hardlink_expected_file,
        "hardlinked_runtime_paths",
    ),
    ArtifactMutation(
        "pycache_source_file",
        "high",
        "hide an unlisted Python source file under __pycache__",
        _pycache_source,
        "hidden_pycache_paths",
    ),
    ArtifactMutation(
        "pycache_data_file",
        "medium",
        "hide unlisted package data under __pycache__",
        _pycache_data,
        "hidden_pycache_paths",
    ),
    ArtifactMutation(
        "nested_pycache_source",
        "high",
        "hide Python source in a nested directory below __pycache__",
        _nested_pycache_source,
        "hidden_pycache_paths",
    ),
    ArtifactMutation(
        "pycache_named_regular_file",
        "medium",
        "add a regular file named __pycache__ inside the runtime package",
        _pycache_named_file,
        "hidden_pycache_paths",
    ),
    ArtifactMutation(
        "setuid_runtime_file",
        "critical",
        "set special permission bits on an expected runtime file",
        _setuid_expected_file,
        "installed_special_permission_paths",
    ),
    ArtifactMutation(
        "executable_runtime_file",
        "high",
        "add executable permission to an expected non-executable runtime file",
        _executable_expected_file,
        "executable_permission_drift_paths",
    ),
    ArtifactMutation(
        "wheel_fifo_member",
        "critical",
        "declare a runtime wheel member as a FIFO while installing regular bytes",
        _fifo_wheel_member,
        "wheel_special_member_paths",
    ),
    ArtifactMutation(
        "wheel_directory_member",
        "high",
        "declare a runtime wheel member as a directory while installing a regular file",
        _directory_wheel_member,
        "wheel_special_member_paths",
    ),
    ArtifactMutation(
        "wheel_control_character_path",
        "high",
        "add a runtime wheel member and installed file with a control character in its path",
        _control_character_wheel_member,
        "control_character_paths",
    ),
)


def _force_legacy_failure(
    report: dict[str, Any],
    *,
    missing: list[str] | None = None,
    mismatched: list[str] | None = None,
    errors: list[str] | None = None,
) -> None:
    inventory = report["inventory"]
    original_matched = inventory["matched_runtime_files"]
    missing = missing or []
    mismatched = mismatched or []
    inventory["missing_runtime_paths"] = missing
    inventory["mismatched_runtime_paths"] = mismatched
    inventory["missing_runtime_files"] = len(missing)
    inventory["mismatched_runtime_files"] = len(mismatched)
    inventory["matched_runtime_files"] = original_matched - len(missing) - len(mismatched)
    inventory["installed_runtime_files"] = inventory["matched_runtime_files"] + len(mismatched)
    inventory["errors"] = errors or ["missing runtime paths"]
    inventory["overall"] = "FAIL"
    report["checks"][2]["status"] = "FAIL"
    report["checks"][2]["errors"] = list(inventory["errors"])
    report["summary"] = LEGACY._summarize(report["checks"])


def _duplicate_missing_path(report: dict[str, Any]) -> None:
    _force_legacy_failure(report, missing=["tensorlbm/a.py", "tensorlbm/a.py"])


def _overlapping_path_lists(report: dict[str, Any]) -> None:
    _force_legacy_failure(
        report,
        missing=["tensorlbm/a.py"],
        mismatched=["tensorlbm/a.py"],
    )


def _unsafe_missing_path(report: dict[str, Any]) -> None:
    _force_legacy_failure(report, missing=["../../evil.py"])


def _noncanonical_missing_path(report: dict[str, Any]) -> None:
    _force_legacy_failure(report, missing=["tensorlbm//evil.py"])


def _duplicate_inventory_errors(report: dict[str, Any]) -> None:
    _force_legacy_failure(
        report,
        missing=["tensorlbm/a.py"],
        errors=["missing runtime paths", "missing runtime paths"],
    )


def _boolean_summary_count(report: dict[str, Any]) -> None:
    report["summary"]["failed"] = False


@dataclass(frozen=True)
class ReportMutation:
    identifier: str
    severity: str
    description: str
    apply: Callable[[dict[str, Any]], None]


REPORT_MUTATIONS = (
    ReportMutation(
        "duplicate_missing_path",
        "high",
        "duplicate a missing runtime path while preserving counts",
        _duplicate_missing_path,
    ),
    ReportMutation(
        "overlapping_path_lists",
        "high",
        "place the same path in both missing and mismatched lists",
        _overlapping_path_lists,
    ),
    ReportMutation(
        "unsafe_missing_path",
        "critical",
        "use a parent-directory traversal as a missing runtime path",
        _unsafe_missing_path,
    ),
    ReportMutation(
        "noncanonical_missing_path",
        "medium",
        "use a repeated-separator noncanonical runtime path",
        _noncanonical_missing_path,
    ),
    ReportMutation(
        "duplicate_inventory_errors",
        "medium",
        "duplicate an inventory error while preserving status",
        _duplicate_inventory_errors,
    ),
    ReportMutation(
        "boolean_summary_count",
        "high",
        "replace an integer summary count with a boolean of equal value",
        _boolean_summary_count,
    ),
)


def _artifact_arm(mutation: ArtifactMutation, workspace: Path) -> dict[str, Any]:
    arm = workspace / mutation.identifier
    arm.mkdir(parents=True)
    wheel, root = _tiny_wheel(arm)
    changed_wheel = mutation.apply(arm, wheel, root) or wheel
    legacy = LEGACY.inspect_inventory(changed_wheel, root)
    residual = RESIDUAL.inspect_inventory_strict(changed_wheel, root)
    return {
        "id": mutation.identifier,
        "kind": "artifact",
        "severity": mutation.severity,
        "description": mutation.description,
        "old_accepted": legacy["overall"] == "PASS",
        "strict_rejected": residual["overall"] == "FAIL",
        "old_result": legacy["overall"],
        "strict_result": residual["overall"],
        "finding_field": mutation.finding_field,
        "strict_errors": residual["errors"],
        "wheel_sha256": _sha256_file(changed_wheel),
    }


def _report_arm(mutation: ReportMutation, canonical: dict[str, Any]) -> dict[str, Any]:
    changed = copy.deepcopy(canonical)
    mutation.apply(changed)
    try:
        LEGACY.validate_report(changed)
        old_accepted = True
        old_error = None
    except ValueError as exc:
        old_accepted = False
        old_error = str(exc)
    try:
        RESIDUAL.validate_legacy_report_strict(changed)
        strict_rejected = False
        strict_error = None
    except ValueError as exc:
        strict_rejected = True
        strict_error = str(exc)
    return {
        "id": mutation.identifier,
        "kind": "report",
        "severity": mutation.severity,
        "description": mutation.description,
        "old_accepted": old_accepted,
        "strict_rejected": strict_rejected,
        "old_result": "ACCEPT" if old_accepted else "REJECT",
        "strict_result": "REJECT" if strict_rejected else "ACCEPT",
        "old_error": old_error,
        "strict_error": strict_error,
    }


def _serialization_controls(canonical: dict[str, Any]) -> list[dict[str, Any]]:
    reordered = dict(reversed(list(canonical.items())))
    payloads = (
        ("compact", json.dumps(canonical, separators=(",", ":"), ensure_ascii=False)),
        ("indent_two", json.dumps(canonical, indent=2, ensure_ascii=False)),
        ("sorted_keys", json.dumps(canonical, sort_keys=True, ensure_ascii=False)),
        ("ascii_escaped", json.dumps(canonical, ensure_ascii=True)),
        ("trailing_newline", json.dumps(canonical, ensure_ascii=False) + "\n"),
        ("reordered_keys", json.dumps(reordered, ensure_ascii=False)),
    )
    controls: list[dict[str, Any]] = []
    for identifier, payload in payloads:
        parsed = RESIDUAL.strict_json_loads(payload)
        try:
            LEGACY.validate_report(parsed)
            old_accepted = True
        except ValueError:
            old_accepted = False
        try:
            RESIDUAL.validate_legacy_report_strict(parsed)
            strict_accepted = True
        except ValueError:
            strict_accepted = False
        controls.append(
            {
                "id": identifier,
                "old_accepted": old_accepted,
                "strict_accepted": strict_accepted,
            }
        )
    return controls


def _run_with_pythonpath(pythonpath: Path, callback: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    previous = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = str(pythonpath)
    try:
        return callback()
    finally:
        if previous is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = previous


def run_audit() -> dict[str, Any]:
    clean_wheel, clean_root = LEGACY_AUDIT._build_wheel()
    clean_report = _run_with_pythonpath(
        clean_root,
        lambda: RESIDUAL.run_gate_strict(clean_wheel, clean_root, threads=1),
    )
    source_report = _run_with_pythonpath(
        ROOT / "src",
        lambda: RESIDUAL.run_gate_strict(clean_wheel, clean_root, threads=1),
    )

    workspace = clean_root.parent / "residual-arms"
    workspace.mkdir()
    artifact_rows = [_artifact_arm(mutation, workspace) for mutation in ARTIFACT_MUTATIONS]
    canonical_legacy = clean_report["legacy"]
    report_rows = [_report_arm(mutation, canonical_legacy) for mutation in REPORT_MUTATIONS]
    serialization = _serialization_controls(canonical_legacy)

    pycache_workspace = workspace / "generated-pycache-control"
    pycache_workspace.mkdir()
    pycache_wheel, pycache_root = _tiny_wheel(pycache_workspace)
    cache = pycache_root / "tensorlbm" / "__pycache__"
    cache.mkdir()
    (cache / "__init__.cpython-311.pyc").write_bytes(b"generated bytecode control")
    pycache_inventory = RESIDUAL.inspect_inventory_strict(pycache_wheel, pycache_root)

    mutations = artifact_rows + report_rows
    return {
        "schema_version": SCHEMA_VERSION,
        "suite": SUITE_NAME,
        "subject": _subject_identity(),
        "controls": {
            "clean": {
                "overall": clean_report["summary"]["overall"],
                "wheel_sha256": clean_report["execution"]["wheel_sha256"],
                "legacy_report": canonical_legacy,
                "residual_report": clean_report,
            },
            "source_shadow": {
                "overall": source_report["summary"]["overall"],
            },
            "generated_pycache": {
                "overall": pycache_inventory["overall"],
                "errors": pycache_inventory["errors"],
            },
            "serialization": serialization,
        },
        "mutations": mutations,
        "summary": {
            "mutation_count": len(mutations),
            "artifact_mutation_count": len(artifact_rows),
            "report_mutation_count": len(report_rows),
            "old_false_accept_count": sum(row["old_accepted"] for row in mutations),
            "strict_rejected_count": sum(row["strict_rejected"] for row in mutations),
            "clean_overall": clean_report["summary"]["overall"],
            "source_shadow_overall": source_report["summary"]["overall"],
            "generated_pycache_overall": pycache_inventory["overall"],
            "serialization_control_count": len(serialization),
            "serialization_accepted_count": sum(row["strict_accepted"] for row in serialization),
        },
    }


def _exact_keys(value: Any, expected: set[str], label: str) -> None:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{label} fields")


def validate_evidence(evidence: dict[str, Any]) -> None:
    _exact_keys(evidence, {"schema_version", "suite", "subject", "controls", "mutations", "summary"}, "evidence")
    if evidence["schema_version"] != SCHEMA_VERSION or evidence["suite"] != SUITE_NAME:
        raise ValueError("evidence identity")
    subject = evidence["subject"]
    _exact_keys(subject, {"commit", "git_available", "files"}, "subject")
    if not isinstance(subject["files"], dict) or not subject["files"]:
        raise ValueError("subject files")
    for name, digest in subject["files"].items():
        if not isinstance(name, str) or not isinstance(digest, str) or len(digest) != 64:
            raise ValueError("subject file identity")
        if _sha256_file(ROOT / name) != digest:
            raise ValueError("subject file hash drift")
    controls = evidence["controls"]
    _exact_keys(controls, {"clean", "source_shadow", "generated_pycache", "serialization"}, "controls")
    if controls["clean"]["overall"] != "PASS" or controls["source_shadow"]["overall"] != "FAIL":
        raise ValueError("clean/source controls")
    RESIDUAL.validate_report_strict(controls["clean"]["residual_report"])
    RESIDUAL.validate_legacy_report_strict(controls["clean"]["legacy_report"])
    if controls["generated_pycache"]["overall"] != "PASS":
        raise ValueError("generated pycache control")
    serialization = controls["serialization"]
    if len(serialization) != 6 or not all(row["strict_accepted"] for row in serialization):
        raise ValueError("serialization controls")

    expected_mutations = [(row.identifier, "artifact", row.severity, row.description, row.finding_field) for row in ARTIFACT_MUTATIONS]
    expected_mutations += [(row.identifier, "report", row.severity, row.description, None) for row in REPORT_MUTATIONS]
    rows = evidence["mutations"]
    if len(rows) != len(expected_mutations):
        raise ValueError("mutation count")
    for row, expected in zip(rows, expected_mutations, strict=True):
        identifier, kind, severity, description, finding_field = expected
        _exact_keys(
            row,
            {
                "id", "kind", "severity", "description", "old_accepted", "strict_rejected",
                "old_result", "strict_result", "old_error", "strict_error",
            }
            if kind == "report"
            else {
                "id", "kind", "severity", "description", "old_accepted", "strict_rejected",
                "old_result", "strict_result", "finding_field", "strict_errors", "wheel_sha256",
            },
            f"mutation {identifier}",
        )
        if (row["id"], row["kind"], row["severity"], row["description"]) != (identifier, kind, severity, description):
            raise ValueError(f"mutation {identifier} identity")
        if row["old_accepted"] is not True or row["strict_rejected"] is not True:
            raise ValueError(f"mutation {identifier} result")
        if kind == "artifact":
            if row["finding_field"] != finding_field or not row["strict_errors"]:
                raise ValueError(f"mutation {identifier} finding")
        elif not row["strict_error"]:
            raise ValueError(f"mutation {identifier} error")

    expected_summary = {
        "mutation_count": 16,
        "artifact_mutation_count": 10,
        "report_mutation_count": 6,
        "old_false_accept_count": 16,
        "strict_rejected_count": 16,
        "clean_overall": "PASS",
        "source_shadow_overall": "FAIL",
        "generated_pycache_overall": "PASS",
        "serialization_control_count": 6,
        "serialization_accepted_count": 6,
    }
    if evidence["summary"] != expected_summary:
        raise ValueError("summary")


def render_markdown(evidence: dict[str, Any]) -> str:
    summary = evidence["summary"]
    lines = [
        "# Residual installed-wheel inventory audit",
        "",
        "## Scope",
        "",
        "The reviewed strict gate is challenged with ten real artifact mutations and six report-semantic mutations. The cumulative gate keeps the reviewed numerical smoke and provenance gate, then adds residual file-system, wheel-member, path, permission, and report invariants.",
        "",
        "## Method",
        "",
        "Artifact arms start from a real three-file ZIP wheel extracted to a clean root. Report arms start from the clean report produced by the real wheel build and full gate run. Each mutation is applied once to the same artifact or report and observed by both gates.",
        "",
        "## Controls",
        "",
        "| control | result |",
        "|---|---:|",
        f"| clean real wheel | {summary['clean_overall']} |",
        f"| source-tree shadow | {summary['source_shadow_overall']} |",
        f"| generated __pycache__ bytecode | {summary['generated_pycache_overall']} |",
        f"| legal JSON serialization controls | {summary['serialization_accepted_count']}/{summary['serialization_control_count']} |",
        "",
        "## Results",
        "",
        "| mutation | kind | severity | reviewed gate | cumulative gate |",
        "|---|---|---|---:|---:|",
    ]
    for row in evidence["mutations"]:
        lines.append(
            f"| `{row['id']}` | {row['kind']} | {row['severity']} | "
            f"{row['old_result']} | {row['strict_result']} |"
        )
    lines.extend(
        [
            "",
            f"Reviewed-gate false accepts reproduced: {summary['old_false_accept_count']}/{summary['mutation_count']}.",
            f"Cumulative-gate rejections: {summary['strict_rejected_count']}/{summary['mutation_count']}.",
            "",
            "## Interpretation and limitations",
            "",
            "The false accepts are software-provenance defects, not flow-field errors. Hard links, hidden non-bytecode payloads, permission drift, special wheel member types, control-character paths, duplicate/overlapping report rows, noncanonical paths, duplicate errors, and boolean count drift were all accepted by the reviewed gate and rejected by the cumulative gate.",
            "",
            "No figure is included because the artifact is an evidence table rather than a field-simulation result. No experimental reference exists for this software gate, so a scientific error percentage is not applicable. Engineering acceptance remains pending independent verification.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "python benchmarks/theme-siteadapt-1230-1800-39_wheel_inventory_residual_audit.py \\",
            "  --output docs/theme-siteadapt-1230-1800-39/results.json \\",
            "  --markdown docs/theme-siteadapt-1230-1800-39/README.md",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    if args.check is not None:
        try:
            evidence = RESIDUAL.strict_json_loads(args.check.read_text(encoding="utf-8"))
            validate_evidence(evidence)
        except (OSError, ValueError) as exc:
            sys.stderr.write(f"residual inventory audit check failed: {exc}\n")
            return 1
        sys.stdout.write(
            json.dumps(
                {
                    "ok": True,
                    "mutation_count": evidence["summary"]["mutation_count"],
                    "old_false_accept_count": evidence["summary"]["old_false_accept_count"],
                    "strict_rejected_count": evidence["summary"]["strict_rejected_count"],
                },
                sort_keys=True,
            )
            + "\n"
        )
        return 0

    evidence = run_audit()
    validate_evidence(evidence)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(args.output.name + ".tmp")
        temporary.write_text(
            json.dumps(evidence, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(args.output)
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(evidence), encoding="utf-8")
    sys.stdout.write(json.dumps(evidence["summary"], sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
