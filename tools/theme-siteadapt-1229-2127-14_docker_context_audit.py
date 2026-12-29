#!/usr/bin/env python3
"""Audit the files that a Docker build context would contain.

The auditor is deliberately independent of a Docker daemon.  It implements the
documented ``.dockerignore`` pattern behaviour needed by this repository:
ordered rules, ``!`` negation, ``**``, ``*``, ``?``, character classes, and
parent-directory matching.  Dockerfile and ``.dockerignore`` are treated as
builder control files and are always reported as included.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

SCHEMA_VERSION = 1
DEFAULT_MAX_BYTES = 50 * 1024 * 1024
HEAVY_SUFFIXES = (
    ".bin",
    ".ckpt",
    ".dat",
    ".field.pt",
    ".h5",
    ".hdf5",
    ".npy",
    ".npz",
    ".onnx",
    ".pt",
    ".pth",
    ".safetensors",
    ".tar",
    ".tgz",
    ".zip",
)
SNAPSHOT_DIR_NAMES = {
    "checkpoint",
    "checkpoints",
    "field_snapshots",
    "snapshot",
    "snapshots",
}
RUN_DIR_NAMES = {
    ".scratch",
    ".stage",
    "_scratch",
    "agent_work",
    "logs",
    "outputs",
    "results",
    "runs",
    "runs_prop",
    "work",
}
CONTROL_FILES = {".dockerignore", "Dockerfile"}
POLICY_KEYS = (
    "allow_heavy",
    "allow_large",
    "allow_run",
    "allow_snapshot",
    "dockerignore_sha256",
    "exclude_paths",
    "max_bytes",
)
COUNT_KEYS = (
    "excluded_bytes",
    "excluded_entries",
    "heavy_binaries",
    "included_bytes",
    "included_entries",
    "large_files",
    "run_artifacts",
    "snapshot_paths",
    "total_entries",
    "total_findings",
)
FINDING_KEYS = {
    "heavy_binary": {"kind", "path", "reason", "severity", "size_bytes", "suffix"},
    "large_file": {
        "kind",
        "path",
        "reason",
        "severity",
        "size_bytes",
        "threshold_bytes",
    },
    "run_artifact": {"kind", "path", "reason", "severity", "size_bytes"},
    "snapshot_path": {"kind", "path", "reason", "severity", "size_bytes"},
}
FILE_KEYS = {"control", "included", "kind", "path", "size_bytes"}


class AuditError(ValueError):
    """Raised when an audit input or report is malformed."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _safe_relative_path(path: Any) -> bool:
    if not isinstance(path, str) or not path or path.startswith("/"):
        return False
    if "\\" in path or "\x00" in path:
        return False
    try:
        path.encode("utf-8")
    except UnicodeEncodeError:
        return False
    if any(ord(char) < 32 or ord(char) == 127 for char in path):
        return False
    return all(part not in {"", ".", ".."} for part in path.split("/"))


def _normalize_allowlist(values: Iterable[str], label: str) -> list[str]:
    normalized: set[str] = set()
    for value in values:
        if not _safe_relative_path(value):
            raise AuditError(f"{label} entries must be normalized relative paths")
        normalized.add(value)
    return sorted(normalized)


def _translate_glob(pattern: str) -> str:
    """Translate one Docker-style glob to an anchored regular expression."""
    out: list[str] = []
    i = 0
    while i < len(pattern):
        char = pattern[i]
        if char == "\\":
            i += 1
            if i >= len(pattern):
                raise AuditError("pattern ends with an incomplete escape")
            out.append(re.escape(pattern[i]))
            i += 1
            continue
        if char == "*":
            if i + 1 < len(pattern) and pattern[i + 1] == "*":
                i += 2
                if i < len(pattern) and pattern[i] == "/":
                    out.append("(?:.*/)?")
                    i += 1
                else:
                    out.append(".*")
                continue
            out.append("[^/]*")
            i += 1
            continue
        if char == "?":
            out.append("[^/]")
            i += 1
            continue
        if char == "[":
            end = i + 1
            if end < len(pattern) and pattern[end] in "!^":
                end += 1
            if end < len(pattern) and pattern[end] == "]":
                end += 1
            while end < len(pattern) and pattern[end] != "]":
                end += 1
            if end >= len(pattern):
                raise AuditError("pattern has an unterminated character class")
            body = pattern[i + 1 : end]
            if not body:
                raise AuditError("pattern has an empty character class")
            if body[0] == "!":
                body = "^" + body[1:]
            body = body.replace("\\", "\\\\")
            out.append("[" + body + "]")
            i = end + 1
            continue
        out.append(re.escape(char))
        i += 1
    return "".join(out)


@dataclass(frozen=True)
class _Pattern:
    raw: str
    negation: bool
    regex: re.Pattern[str]

    def matches(self, path: str) -> bool:
        candidate = path
        while True:
            if self.regex.fullmatch(candidate) is not None:
                return True
            if "/" not in candidate:
                return False
            candidate = candidate.rsplit("/", 1)[0]


class DockerIgnoreMatcher:
    """Ordered matcher for the supported ``.dockerignore`` syntax."""

    def __init__(self, patterns: Sequence[_Pattern]):
        self._patterns = tuple(patterns)

    @classmethod
    def from_lines(cls, lines: Iterable[str]) -> "DockerIgnoreMatcher":
        patterns: list[_Pattern] = []
        for line_number, raw_line in enumerate(lines, 1):
            line = raw_line.rstrip("\r\n")
            if line_number == 1:
                line = line.lstrip("\ufeff")
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            negation = stripped.startswith("!")
            if negation:
                stripped = stripped[1:]
                if not stripped:
                    raise AuditError(f"line {line_number}: negation has no pattern")
            elif stripped.startswith("\\!"):
                stripped = stripped[1:]
            elif stripped.startswith("\\#"):
                stripped = stripped[1:]
            stripped = stripped.strip("/")
            if not stripped or stripped == ".":
                continue
            if ".." in stripped.split("/"):
                raise AuditError(f"line {line_number}: parent traversal is not allowed")
            try:
                regex = re.compile(_translate_glob(stripped))
            except re.error as exc:
                raise AuditError(f"line {line_number}: invalid pattern: {exc}") from None
            patterns.append(_Pattern(stripped, negation, regex))
        return cls(patterns)

    @classmethod
    def from_file(cls, path: Path) -> "DockerIgnoreMatcher":
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise AuditError(f"unable to read {path.name}: {type(exc).__name__}") from None
        return cls.from_lines(text.splitlines())

    def ignored(self, path: str) -> bool:
        if not _safe_relative_path(path):
            raise AuditError("context paths must be normalized relative UTF-8 paths")
        ignored = False
        for pattern in self._patterns:
            if pattern.matches(path):
                ignored = not pattern.negation
        return ignored


def _walk_entries(root: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []

    def onerror(error: OSError) -> None:
        raise AuditError(f"unable to walk context: {type(error).__name__}")

    for directory, dirnames, filenames in os.walk(root, topdown=True, onerror=onerror, followlinks=False):
        dirnames.sort()
        filenames.sort()
        base = Path(directory)
        retained_dirs: list[str] = []
        for name in dirnames:
            path = base / name
            rel = path.relative_to(root).as_posix()
            if not _safe_relative_path(rel):
                raise AuditError("context contains an unsafe path")
            if path.is_symlink():
                entries.append(
                    {
                        "path": rel,
                        "size_bytes": int(path.lstat().st_size),
                        "kind": "symlink",
                    }
                )
            else:
                retained_dirs.append(name)
        dirnames[:] = retained_dirs
        for name in filenames:
            path = base / name
            rel = path.relative_to(root).as_posix()
            if not _safe_relative_path(rel):
                raise AuditError("context contains an unsafe path")
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                kind = "symlink"
            elif stat.S_ISREG(mode):
                kind = "file"
            else:
                kind = "special"
            entries.append(
                {
                    "path": rel,
                    "size_bytes": int(path.lstat().st_size),
                    "kind": kind,
                }
            )
    entries.sort(key=lambda item: item["path"])
    return entries


def _is_run_path(path: str) -> bool:
    parts = path.lower().split("/")
    for part in parts[:-1]:
        if part in RUN_DIR_NAMES or part.startswith("results_") or part.startswith("logs_"):
            return True
    return False


def _finding(kind: str, path: str, reason: str, **extra: Any) -> dict[str, Any]:
    return {"kind": kind, "path": path, "severity": "error", "reason": reason, **extra}


def audit_context(
    root: str | os.PathLike[str],
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    allow_large: Iterable[str] = (),
    allow_heavy: Iterable[str] = (),
    allow_snapshot: Iterable[str] = (),
    allow_run: Iterable[str] = (),
    exclude_paths: Iterable[str] = (),
    dockerignore_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Return a deterministic report for the context rooted at ``root``."""
    if not _is_int(max_bytes) or max_bytes <= 0:
        raise AuditError("max_bytes must be a positive integer")
    root_path = Path(root)
    if not root_path.is_dir():
        raise AuditError("context root must be an existing directory")
    dockerignore = (
        Path(dockerignore_path) if dockerignore_path is not None else root_path / ".dockerignore"
    )
    if not dockerignore.is_file():
        raise AuditError("context root must contain a .dockerignore file")
    try:
        dockerignore_bytes = dockerignore.read_bytes()
    except OSError as exc:
        raise AuditError(f"unable to read .dockerignore: {type(exc).__name__}") from None

    policy = {
        "allow_heavy": _normalize_allowlist(allow_heavy, "allow_heavy"),
        "allow_large": _normalize_allowlist(allow_large, "allow_large"),
        "allow_run": _normalize_allowlist(allow_run, "allow_run"),
        "allow_snapshot": _normalize_allowlist(allow_snapshot, "allow_snapshot"),
        "dockerignore_sha256": hashlib.sha256(dockerignore_bytes).hexdigest(),
        "exclude_paths": _normalize_allowlist(exclude_paths, "exclude_paths"),
        "max_bytes": max_bytes,
    }
    allow_heavy_set = set(policy["allow_heavy"])
    allow_large_set = set(policy["allow_large"])
    allow_run_set = set(policy["allow_run"])
    allow_snapshot_set = set(policy["allow_snapshot"])
    exclude_roots = tuple(policy["exclude_paths"])
    matcher = DockerIgnoreMatcher.from_file(dockerignore)

    files: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []
    counts = {
        "excluded_bytes": 0,
        "excluded_entries": 0,
        "heavy_binaries": 0,
        "included_bytes": 0,
        "included_entries": 0,
        "large_files": 0,
        "run_artifacts": 0,
        "snapshot_paths": 0,
        "total_entries": 0,
        "total_findings": 0,
    }
    for entry in _walk_entries(root_path):
        path = entry["path"]
        if any(path == root or path.startswith(root + "/") for root in exclude_roots):
            continue
        control = path in CONTROL_FILES
        included = control or not matcher.ignored(path)
        entry["control"] = control
        entry["included"] = included
        files.append(entry)
        counts["total_entries"] += 1
        if not included:
            counts["excluded_entries"] += 1
            counts["excluded_bytes"] += entry["size_bytes"]
            continue
        counts["included_entries"] += 1
        counts["included_bytes"] += entry["size_bytes"]
        size = entry["size_bytes"]
        if entry["kind"] == "file" and size >= max_bytes and path not in allow_large_set:
            counts["large_files"] += 1
            findings.append(
                _finding(
                    "large_file",
                    path,
                    "included file meets or exceeds the large-file threshold",
                    size_bytes=size,
                    threshold_bytes=max_bytes,
                )
            )
        suffix = next((item for item in HEAVY_SUFFIXES if path.lower().endswith(item)), None)
        if entry["kind"] == "file" and suffix is not None and path not in allow_heavy_set:
            counts["heavy_binaries"] += 1
            findings.append(
                _finding(
                    "heavy_binary",
                    path,
                    "included file has a heavy binary or archive suffix",
                    size_bytes=size,
                    suffix=suffix,
                )
            )
        parts = path.lower().split("/")
        snapshot = any(part in SNAPSHOT_DIR_NAMES for part in parts[:-1]) or path.lower().endswith(
            ".field.pt"
        )
        if snapshot and path not in allow_snapshot_set:
            counts["snapshot_paths"] += 1
            findings.append(
                _finding(
                    "snapshot_path",
                    path,
                    "included path is under a snapshot/checkout directory",
                    size_bytes=size,
                )
            )
        if _is_run_path(path) and path not in allow_run_set:
            counts["run_artifacts"] += 1
            findings.append(
                _finding(
                    "run_artifact",
                    path,
                    "included path is under a run/output working directory",
                    size_bytes=size,
                )
            )

    findings.sort(key=lambda item: (item["kind"], item["path"]))
    counts["total_findings"] = len(findings)
    return {
        "schema_version": SCHEMA_VERSION,
        "root": ".",
        "policy": policy,
        "counts": counts,
        "findings": findings,
        "files": files,
        "all_pass": not findings,
    }


def validate_report(report: Any) -> bool:
    """Validate the strict report schema and internal count consistency."""
    if not isinstance(report, dict) or set(report) != {
        "schema_version",
        "root",
        "policy",
        "counts",
        "findings",
        "files",
        "all_pass",
    }:
        raise AuditError("report top-level keys are invalid")
    if not _is_int(report["schema_version"]) or report["schema_version"] != SCHEMA_VERSION:
        raise AuditError("unsupported report schema")
    if report["root"] != ".":
        raise AuditError("report root must be '.'")
    policy = report["policy"]
    if not isinstance(policy, dict) or set(policy) != set(POLICY_KEYS):
        raise AuditError("report policy keys are invalid")
    digest = policy["dockerignore_sha256"]
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(char not in "0123456789abcdef" for char in digest)
    ):
        raise AuditError("policy dockerignore_sha256 must be a lowercase SHA-256")
    if not _is_int(policy["max_bytes"]) or policy["max_bytes"] <= 0:
        raise AuditError("policy max_bytes must be positive")
    for key in ("allow_heavy", "allow_large", "allow_run", "allow_snapshot", "exclude_paths"):
        values = policy[key]
        if not isinstance(values, list):
            raise AuditError(f"policy {key} must be a list")
        for value in values:
            if not _safe_relative_path(value):
                raise AuditError(f"policy {key} contains an unsafe path")
        if values != sorted(set(values)):
            raise AuditError(f"policy {key} must be sorted and unique")

    counts = report["counts"]
    if not isinstance(counts, dict) or set(counts) != set(COUNT_KEYS):
        raise AuditError("report count keys are invalid")
    for key in COUNT_KEYS:
        if not _is_int(counts[key]) or counts[key] < 0:
            raise AuditError(f"count {key} must be a non-negative integer")

    files = report["files"]
    if not isinstance(files, list):
        raise AuditError("report files must be a list")
    paths: set[str] = set()
    file_by_path: dict[str, dict[str, Any]] = {}
    exclude_roots = tuple(policy["exclude_paths"])
    observed = {key: 0 for key in COUNT_KEYS}
    for item in files:
        if not isinstance(item, dict) or set(item) != FILE_KEYS:
            raise AuditError("file entry keys are invalid")
        path = item["path"]
        if not _safe_relative_path(path) or path in paths:
            raise AuditError("file paths must be safe and unique")
        paths.add(path)
        file_by_path[path] = item
        if any(path == root or path.startswith(root + "/") for root in exclude_roots):
            raise AuditError("file entries cannot be under an excluded path")
        if not _is_int(item["size_bytes"]) or item["size_bytes"] < 0:
            raise AuditError("file size must be a non-negative integer")
        if item["kind"] not in {"file", "symlink", "special"}:
            raise AuditError("file kind is invalid")
        if not isinstance(item["included"], bool) or not isinstance(item["control"], bool):
            raise AuditError("file inclusion flags must be boolean")
        if item["control"] != (path in CONTROL_FILES):
            raise AuditError("control flag is inconsistent")
        if item["control"] and not item["included"]:
            raise AuditError("control files must be included")
        observed["total_entries"] += 1
        observed["included_entries" if item["included"] else "excluded_entries"] += 1
        observed["included_bytes" if item["included"] else "excluded_bytes"] += item["size_bytes"]
    if files != sorted(files, key=lambda item: item["path"]):
        raise AuditError("file entries must be sorted by path")
    for key in (
        "excluded_bytes",
        "excluded_entries",
        "included_bytes",
        "included_entries",
        "total_entries",
    ):
        if counts[key] != observed[key]:
            raise AuditError(f"count {key} does not match file entries")

    expected_findings: set[tuple[str, str]] = set()
    allow_large = set(policy["allow_large"])
    allow_heavy = set(policy["allow_heavy"])
    allow_snapshot = set(policy["allow_snapshot"])
    allow_run = set(policy["allow_run"])
    for path, item in file_by_path.items():
        if not item["included"]:
            continue
        size = item["size_bytes"]
        if item["kind"] == "file" and size >= policy["max_bytes"] and path not in allow_large:
            expected_findings.add(("large_file", path))
        suffix = next((value for value in HEAVY_SUFFIXES if path.lower().endswith(value)), None)
        if item["kind"] == "file" and suffix is not None and path not in allow_heavy:
            expected_findings.add(("heavy_binary", path))
        parts = path.lower().split("/")
        snapshot = any(part in SNAPSHOT_DIR_NAMES for part in parts[:-1]) or path.lower().endswith(
            ".field.pt"
        )
        if snapshot and path not in allow_snapshot:
            expected_findings.add(("snapshot_path", path))
        if _is_run_path(path) and path not in allow_run:
            expected_findings.add(("run_artifact", path))

    findings = report["findings"]
    if not isinstance(findings, list):
        raise AuditError("report findings must be a list")
    finding_counts = {
        "heavy_binary": "heavy_binaries",
        "large_file": "large_files",
        "run_artifact": "run_artifacts",
        "snapshot_path": "snapshot_paths",
    }
    observed_findings = {key: 0 for key in finding_counts.values()}
    identities: set[tuple[str, str]] = set()
    for item in findings:
        if not isinstance(item, dict) or item.get("kind") not in FINDING_KEYS:
            raise AuditError("finding kind is invalid")
        kind = item["kind"]
        if set(item) != FINDING_KEYS[kind]:
            raise AuditError("finding keys are invalid")
        if item["severity"] != "error" or not isinstance(item["reason"], str) or not item["reason"]:
            raise AuditError("finding severity/reason is invalid")
        path = item["path"]
        if not _safe_relative_path(path) or path not in paths:
            raise AuditError("finding path must identify a reported file")
        identity = (kind, path)
        if identity in identities:
            raise AuditError("duplicate finding identity")
        identities.add(identity)
        file_entry = file_by_path[path]
        if not file_entry["included"]:
            raise AuditError("excluded files cannot have findings")
        if "size_bytes" in item and item["size_bytes"] != file_entry["size_bytes"]:
            raise AuditError("finding size does not match file entry")
        if kind == "large_file":
            threshold = item["threshold_bytes"]
            if not _is_int(threshold) or threshold != policy["max_bytes"]:
                raise AuditError("large-file threshold is inconsistent")
            if file_entry["size_bytes"] < threshold:
                raise AuditError("large-file finding is below threshold")
        if kind == "heavy_binary":
            suffix = item["suffix"]
            if suffix not in HEAVY_SUFFIXES or not path.lower().endswith(suffix):
                raise AuditError("heavy suffix is inconsistent")
        observed_findings[finding_counts[kind]] += 1
    if identities != expected_findings:
        raise AuditError("findings do not exactly match the policy-derived expectation")
    if findings != sorted(findings, key=lambda item: (item["kind"], item["path"])):
        raise AuditError("findings must be sorted by kind and path")
    for key, value in observed_findings.items():
        if counts[key] != value:
            raise AuditError(f"count {key} does not match findings")
    if counts["total_findings"] != len(findings):
        raise AuditError("total_findings does not match findings")
    if not isinstance(report["all_pass"], bool) or report["all_pass"] != (not findings):
        raise AuditError("all_pass is inconsistent with findings")
    return True


def render_markdown(report: dict[str, Any]) -> str:
    """Render a compact report without absolute paths."""
    validate_report(report)
    counts = report["counts"]
    lines = [
        "# Docker build-context hygiene audit",
        "",
        f"- Schema version: {report['schema_version']}",
        f"- Total entries: {counts['total_entries']}",
        f"- Included entries: {counts['included_entries']}",
        f"- Excluded entries: {counts['excluded_entries']}",
        f"- Included bytes: {counts['included_bytes']}",
        f"- Excluded bytes: {counts['excluded_bytes']}",
        f"- Large files: {counts['large_files']}",
        f"- Heavy binaries: {counts['heavy_binaries']}",
        f"- Snapshot paths: {counts['snapshot_paths']}",
        f"- Run artifacts: {counts['run_artifacts']}",
        f"- Total findings: {counts['total_findings']}",
        f"- Verdict: {'PASS' if report['all_pass'] else 'FAIL'}",
        "",
        "## Findings",
        "",
        "| Kind | Path | Detail |",
        "|---|---|---|",
    ]
    for item in report["findings"]:
        detail = item["reason"]
        if "size_bytes" in item:
            detail += f" ({item['size_bytes']} bytes)"
        lines.append(f"| {item['kind']} | `{item['path']}` | {detail} |")
    if not report["findings"]:
        lines.append("| none | - | No build-context hygiene findings. |")
    return "\n".join(lines) + "\n"


def _write_json(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", help="build-context root")
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    parser.add_argument("--json", dest="json_path", help="write JSON report")
    parser.add_argument("--markdown", dest="markdown_path", help="write Markdown report")
    parser.add_argument("--dockerignore", help="alternate .dockerignore rules file")
    parser.add_argument(
        "--exclude-path",
        action="append",
        default=[],
        help="omit a file or directory subtree from the audit scope",
    )
    args = parser.parse_args(argv)
    try:
        report = audit_context(
            args.root,
            max_bytes=args.max_bytes,
            exclude_paths=args.exclude_path,
            dockerignore_path=args.dockerignore,
        )
        validate_report(report)
        if args.json_path:
            _write_json(Path(args.json_path), report)
        if args.markdown_path:
            path = Path(args.markdown_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(render_markdown(report), encoding="utf-8")
        if not args.json_path and not args.markdown_path:
            print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    except (AuditError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
