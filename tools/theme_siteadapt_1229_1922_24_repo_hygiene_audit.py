#!/usr/bin/env python3
"""Audit tracked-file hygiene that ``.gitignore`` cannot enforce.

The audit is intentionally read-only.  It binds three facts to the live Git
index: tracked paths, ignore-rule matches, and worktree file metadata.  A
tracked file remains in Git even when its name matches an ignore rule, so the
report treats that state as a review finding rather than as protection.

Only the Python standard library is used.  The CLI writes deterministic JSON
and an optional Markdown summary; it never mutates the repository.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

SCHEMA_VERSION = 1
DEFAULT_MAX_BYTES = 5 * 1024 * 1024

FINDING_KINDS = (
    "large_tracked",
    "tracked_ignored",
    "nested_checkout",
    "snapshot_path",
    "symlink",
    "missing_worktree",
    "gitlink",
    "unmerged",
    "path_anomaly",
)
COUNT_KEYS = (
    "tracked_entries",
    "unique_tracked_paths",
    "large_tracked",
    "tracked_ignored",
    "nested_checkouts",
    "snapshot_paths",
    "symlinks",
    "missing_worktree_files",
    "gitlinks",
    "unmerged_entries",
    "path_anomalies",
    "total_findings",
)
TOP_LEVEL_KEYS = {
    "schema_version",
    "repository",
    "policy",
    "counts",
    "findings",
    "all_pass",
}
POLICY_KEYS = {
    "max_bytes",
    "allow_large",
    "allow_tracked_ignored",
    "allow_nested",
    "allow_snapshot",
}
FINDING_EXTRA_KEYS = {
    "large_tracked": {"size_bytes", "threshold_bytes"},
    "tracked_ignored": set(),
    "nested_checkout": set(),
    "snapshot_path": set(),
    "symlink": set(),
    "missing_worktree": set(),
    "gitlink": {"mode"},
    "unmerged": {"stage"},
    "path_anomaly": {"raw_path_hex"},
}
SNAPSHOT_DIR_NAMES = frozenset(
    {"snapshot", "snapshots", "checkpoint", "checkpoints", "field_snapshots"}
)


class AuditError(ValueError):
    """Raised when an audit input or report violates the strict contract."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _safe_relative_path(path: Any) -> bool:
    if not isinstance(path, str) or not path:
        return False
    try:
        path.encode("utf-8")
    except UnicodeEncodeError:
        return False
    if path.startswith("/") or "\\" in path:
        return False
    if any(ord(char) < 32 or ord(char) == 127 for char in path):
        return False
    return all(part not in {"", ".", ".."} for part in path.split("/"))


def _require_safe_path(path: Any, label: str = "path") -> None:
    if not _safe_relative_path(path):
        raise AuditError(f"{label} must be a normalized relative UTF-8 path")


def _display_path(raw_path: bytes) -> tuple[str, str | None]:
    """Return a JSON-safe display path and an optional anomaly reason."""
    try:
        text = raw_path.decode("utf-8")
    except UnicodeDecodeError:
        return f"invalid-utf8:{raw_path.hex()}", "path is not valid UTF-8"
    if not _safe_relative_path(text):
        return f"unsafe-path:{raw_path.hex()}", "path is not normalized relative UTF-8"
    return text, None


def _run_git(root: Path, args: Sequence[str], *, input_bytes: bytes | None = None) -> bytes:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *args],
            input=input_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except OSError:
        raise AuditError("unable to execute Git") from None
    if completed.returncode != 0:
        raise AuditError(f"git {args[0]} failed with exit code {completed.returncode}")
    return completed.stdout


def _tracked_entries(root: Path) -> list[dict[str, Any]]:
    raw = _run_git(root, ("ls-files", "-z", "--stage"))
    entries: list[dict[str, Any]] = []
    for record in raw.split(b"\0"):
        if not record:
            continue
        try:
            metadata, path_bytes = record.split(b"\t", 1)
            mode_bytes, _sha_bytes, stage_bytes = metadata.split(b" ", 2)
            mode = mode_bytes.decode("ascii")
            stage = int(stage_bytes.decode("ascii"))
        except (ValueError, UnicodeDecodeError):
            raise AuditError("malformed git ls-files record") from None
        display, anomaly = _display_path(path_bytes)
        entries.append(
            {
                "mode": mode,
                "stage": stage,
                "path_bytes": path_bytes,
                "path": display,
                "path_anomaly": anomaly,
            }
        )
    entries.sort(key=lambda row: (row["path_bytes"], row["stage"]))
    return entries


def _ignored_paths(root: Path, path_bytes: Iterable[bytes]) -> set[bytes]:
    paths = list(path_bytes)
    if not paths:
        return set()
    payload = b"\0".join(paths) + b"\0"
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "check-ignore", "-z", "--no-index", "--stdin"],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except OSError:
        raise AuditError("unable to execute Git") from None
    if completed.returncode not in (0, 1):
        raise AuditError(
            f"git check-ignore failed with exit code {completed.returncode}"
        )
    return {item for item in completed.stdout.split(b"\0") if item}


def _normalize_allowlist(values: Iterable[str], label: str) -> list[str]:
    normalized: set[str] = set()
    for value in values:
        _require_safe_path(value, label)
        normalized.add(value)
    return sorted(normalized)


def _is_snapshot_path(path: str) -> bool:
    parts = path.split("/")
    if any(part.lower() in SNAPSHOT_DIR_NAMES for part in parts[:-1]):
        return True
    return parts[-1].lower().endswith(".field.pt")


def _nested_checkout_roots(entries: Sequence[dict[str, Any]]) -> list[str]:
    valid_paths = {
        row["path"] for row in entries if row["path_anomaly"] is None
    }
    roots: set[str] = set()
    for path in valid_paths:
        if path == "pyproject.toml" or not path.endswith("/pyproject.toml"):
            continue
        root = path[: -len("pyproject.toml")].rstrip("/")
        prefix = root + "/src/"
        if any(item.startswith(prefix) and item.endswith("/__init__.py") for item in valid_paths):
            roots.add(root)
    for path in valid_paths:
        if path.endswith("/.gitmodules"):
            roots.add(path[: -len("/.gitmodules")])
    return sorted(roots)


def _finding(kind: str, path: str, reason: str, **extra: Any) -> dict[str, Any]:
    return {
        "kind": kind,
        "path": path,
        "severity": "error",
        "reason": reason,
        **extra,
    }


def audit_repository(
    root: str | os.PathLike[str],
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    allow_large: Iterable[str] = (),
    allow_tracked_ignored: Iterable[str] = (),
    allow_nested: Iterable[str] = (),
    allow_snapshot: Iterable[str] = (),
) -> dict[str, Any]:
    """Return a deterministic, strict-schema audit report for ``root``."""
    if not _is_int(max_bytes) or max_bytes <= 0:
        raise AuditError("max_bytes must be a positive integer")
    root_path = Path(root)
    if not root_path.is_dir():
        raise AuditError("repository root must be an existing directory")

    policy = {
        "max_bytes": max_bytes,
        "allow_large": _normalize_allowlist(allow_large, "allow_large"),
        "allow_tracked_ignored": _normalize_allowlist(
            allow_tracked_ignored, "allow_tracked_ignored"
        ),
        "allow_nested": _normalize_allowlist(allow_nested, "allow_nested"),
        "allow_snapshot": _normalize_allowlist(allow_snapshot, "allow_snapshot"),
    }
    allow_large_set = set(policy["allow_large"])
    allow_ignored_set = set(policy["allow_tracked_ignored"])
    allow_nested_set = set(policy["allow_nested"])
    allow_snapshot_set = set(policy["allow_snapshot"])

    entries = _tracked_entries(root_path)
    ignored = _ignored_paths(root_path, (row["path_bytes"] for row in entries))
    findings: list[dict[str, Any]] = []

    for row in entries:
        path = row["path"]
        raw_path = row["path_bytes"]
        if row["path_anomaly"] is not None:
            findings.append(
                _finding(
                    "path_anomaly",
                    path,
                    row["path_anomaly"],
                    raw_path_hex=raw_path.hex(),
                )
            )
        if raw_path in ignored and path not in allow_ignored_set:
            findings.append(
                _finding(
                    "tracked_ignored",
                    path,
                    "tracked path matches an ignore rule; ignore rules do not untrack it",
                )
            )
        if row["path_anomaly"] is not None:
            continue
        if row["mode"] == "160000":
            findings.append(
                _finding("gitlink", path, "tracked gitlink embeds another repository", mode="160000")
            )
        if row["stage"] != 0:
            findings.append(
                _finding("unmerged", path, "index entry is unmerged", stage=row["stage"])
            )
        if _is_snapshot_path(path) and path not in allow_snapshot_set:
            findings.append(
                _finding(
                    "snapshot_path",
                    path,
                    "tracked path is a snapshot/checkpoint-style artifact",
                )
            )

        file_path = root_path / path
        try:
            stat_result = os.lstat(file_path)
        except OSError:
            findings.append(
                _finding("missing_worktree", path, "tracked path is missing from the worktree")
            )
            continue
        if os.path.islink(file_path):
            findings.append(
                _finding("symlink", path, "tracked symlink requires an explicit portability review")
            )
            continue
        if stat_result.st_size >= max_bytes and path not in allow_large_set:
            findings.append(
                _finding(
                    "large_tracked",
                    path,
                    "tracked file meets or exceeds the configured size threshold",
                    size_bytes=stat_result.st_size,
                    threshold_bytes=max_bytes,
                )
            )

    for nested_root in _nested_checkout_roots(entries):
        if nested_root not in allow_nested_set:
            findings.append(
                _finding(
                    "nested_checkout",
                    nested_root,
                    "tracked pyproject/src signature indicates a nested checkout snapshot",
                )
            )

    findings.sort(key=lambda item: (item["kind"], item["path"], item.get("stage", 0)))
    counts = {
        "tracked_entries": len(entries),
        "unique_tracked_paths": len({row["path_bytes"] for row in entries}),
        "large_tracked": 0,
        "tracked_ignored": 0,
        "nested_checkouts": 0,
        "snapshot_paths": 0,
        "symlinks": 0,
        "missing_worktree_files": 0,
        "gitlinks": 0,
        "unmerged_entries": 0,
        "path_anomalies": 0,
        "total_findings": len(findings),
    }
    count_field = {
        "large_tracked": "large_tracked",
        "tracked_ignored": "tracked_ignored",
        "nested_checkout": "nested_checkouts",
        "snapshot_path": "snapshot_paths",
        "symlink": "symlinks",
        "missing_worktree": "missing_worktree_files",
        "gitlink": "gitlinks",
        "unmerged": "unmerged_entries",
        "path_anomaly": "path_anomalies",
    }
    for item in findings:
        counts[count_field[item["kind"]]] += 1

    report = {
        "schema_version": SCHEMA_VERSION,
        "repository": ".",
        "policy": policy,
        "counts": counts,
        "findings": findings,
        "all_pass": not findings,
    }
    validate_report(report)
    return report


def _validate_finding(item: Any) -> None:
    if not isinstance(item, dict):
        raise AuditError("each finding must be an object")
    kind = item.get("kind")
    if kind not in FINDING_EXTRA_KEYS:
        raise AuditError("unknown finding kind")
    expected_keys = {"kind", "path", "severity", "reason"} | FINDING_EXTRA_KEYS[kind]
    if set(item) != expected_keys:
        raise AuditError("finding keys do not match its kind")
    _require_safe_path(item["path"], "finding path")
    if item["severity"] != "error":
        raise AuditError("finding severity must be error")
    if not isinstance(item["reason"], str) or not item["reason"]:
        raise AuditError("finding reason must be a non-empty string")
    if kind == "large_tracked":
        if not _is_int(item["size_bytes"]) or item["size_bytes"] < 0:
            raise AuditError("large-file size must be a non-negative integer")
        if not _is_int(item["threshold_bytes"]) or item["threshold_bytes"] <= 0:
            raise AuditError("large-file threshold must be a positive integer")
        if item["size_bytes"] < item["threshold_bytes"]:
            raise AuditError("large-file size is below its threshold")
    elif kind == "gitlink":
        if item["mode"] != "160000":
            raise AuditError("gitlink mode must be 160000")
    elif kind == "unmerged":
        if not _is_int(item["stage"]) or item["stage"] not in (1, 2, 3):
            raise AuditError("unmerged stage must be 1, 2, or 3")
    elif kind == "path_anomaly":
        raw_hex = item["raw_path_hex"]
        if not isinstance(raw_hex, str) or not raw_hex or len(raw_hex) % 2:
            raise AuditError("raw_path_hex must be non-empty even-length hexadecimal")
        try:
            bytes.fromhex(raw_hex)
        except ValueError:
            raise AuditError("raw_path_hex must be hexadecimal") from None


def validate_report(report: Any, expected: Any = None) -> bool:
    """Validate a report strictly, optionally against an independent report."""
    if not isinstance(report, dict) or set(report) != TOP_LEVEL_KEYS:
        raise AuditError("report top-level keys are invalid")
    if not _is_int(report["schema_version"]) or report["schema_version"] != SCHEMA_VERSION:
        raise AuditError("unsupported report schema")
    if report["repository"] != ".":
        raise AuditError("repository must be the relative marker '.'")

    policy = report["policy"]
    if not isinstance(policy, dict) or set(policy) != POLICY_KEYS:
        raise AuditError("policy keys are invalid")
    if not _is_int(policy["max_bytes"]) or policy["max_bytes"] <= 0:
        raise AuditError("policy max_bytes must be a positive integer")
    for key in ("allow_large", "allow_tracked_ignored", "allow_nested", "allow_snapshot"):
        values = policy[key]
        if not isinstance(values, list):
            raise AuditError(f"policy {key} must be a list")
        for value in values:
            _require_safe_path(value, f"policy {key}")
        if values != sorted(set(values)):
            raise AuditError(f"policy {key} must be sorted and unique")

    counts = report["counts"]
    if not isinstance(counts, dict) or set(counts) != set(COUNT_KEYS):
        raise AuditError("count keys are invalid")
    for key in COUNT_KEYS:
        if not _is_int(counts[key]) or counts[key] < 0:
            raise AuditError(f"count {key} must be a non-negative integer")
    if counts["unique_tracked_paths"] > counts["tracked_entries"]:
        raise AuditError("unique tracked paths cannot exceed tracked entries")

    findings = report["findings"]
    if not isinstance(findings, list):
        raise AuditError("findings must be a list")
    identities: set[tuple[str, str, int]] = set()
    observed = {key: 0 for key in COUNT_KEYS[2:-1]}
    count_field = {
        "large_tracked": "large_tracked",
        "tracked_ignored": "tracked_ignored",
        "nested_checkout": "nested_checkouts",
        "snapshot_path": "snapshot_paths",
        "symlink": "symlinks",
        "missing_worktree": "missing_worktree_files",
        "gitlink": "gitlinks",
        "unmerged": "unmerged_entries",
        "path_anomaly": "path_anomalies",
    }
    for item in findings:
        _validate_finding(item)
        identity = (item["kind"], item["path"], item.get("stage", 0))
        if identity in identities:
            raise AuditError("duplicate finding identity")
        identities.add(identity)
        observed[count_field[item["kind"]]] += 1
    if findings != sorted(
        findings, key=lambda item: (item["kind"], item["path"], item.get("stage", 0))
    ):
        raise AuditError("findings must be sorted by kind and path")
    for key, value in observed.items():
        if counts[key] != value:
            raise AuditError(f"count {key} does not match findings")
    if counts["total_findings"] != len(findings):
        raise AuditError("total_findings does not match findings")
    if not isinstance(report["all_pass"], bool):
        raise AuditError("all_pass must be boolean")
    if report["all_pass"] != (len(findings) == 0):
        raise AuditError("all_pass is inconsistent with findings")

    if expected is not None:
        validate_report(expected)
        for key in ("policy", "counts", "findings", "all_pass"):
            if report[key] != expected[key]:
                raise AuditError(f"report does not match independent expectation for {key}")
    return True


def render_markdown(report: dict[str, Any]) -> str:
    """Render a compact human-readable summary without absolute paths."""
    validate_report(report)
    counts = report["counts"]
    lines = [
        "# Repository tracked-file hygiene audit",
        "",
        f"- Schema version: {report['schema_version']}",
        f"- Tracked entries: {counts['tracked_entries']}",
        f"- Unique tracked paths: {counts['unique_tracked_paths']}",
        f"- Large tracked files: {counts['large_tracked']}",
        f"- Tracked paths matching ignore rules: {counts['tracked_ignored']}",
        f"- Nested checkout signatures: {counts['nested_checkouts']}",
        f"- Snapshot-style tracked paths: {counts['snapshot_paths']}",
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
        if item["kind"] == "large_tracked":
            detail += f" ({item['size_bytes']} bytes >= {item['threshold_bytes']} bytes)"
        lines.append(f"| {item['kind']} | `{item['path']}` | {detail} |")
    if not report["findings"]:
        lines.append("| none | - | No tracked-file hygiene findings. |")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Ignore rules affect untracked paths only. A tracked path that matches an "
            "ignore rule remains in the index and in repository history. Large tracked "
            "files and nested checkout signatures therefore require explicit review, "
            "allowlisting, or removal in a separate change.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", help="repository root (default: current directory)")
    parser.add_argument("--out", required=True, help="output JSON path")
    parser.add_argument("--md-out", help="optional output Markdown path")
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    parser.add_argument("--allow-large", action="append", default=[])
    parser.add_argument("--allow-tracked-ignored", action="append", default=[])
    parser.add_argument("--allow-nested", action="append", default=[])
    parser.add_argument("--allow-snapshot", action="append", default=[])
    args = parser.parse_args(argv)
    try:
        report = audit_repository(
            args.root,
            max_bytes=args.max_bytes,
            allow_large=args.allow_large,
            allow_tracked_ignored=args.allow_tracked_ignored,
            allow_nested=args.allow_nested,
            allow_snapshot=args.allow_snapshot,
        )
        _write_json(Path(args.out), report)
        if args.md_out:
            md_path = Path(args.md_out)
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(render_markdown(report), encoding="utf-8")
    except (AuditError, OSError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "all_pass": report["all_pass"],
                "counts": report["counts"],
                "out": args.out,
            },
            sort_keys=True,
        )
    )
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
