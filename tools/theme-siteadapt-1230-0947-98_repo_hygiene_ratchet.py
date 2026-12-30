#!/usr/bin/env python3
"""Tracked-inventory hygiene ratchet for heavy generated artifacts.

Complements the existing T15 audits (ignore-rule probe audits), which verify
that ``.gitignore`` covers synthetic probe paths.  This tool binds the *live*
tracked-file inventory to a frozen allowlist so that the repository can only
shrink, never silently grow:

* ``new_heavy_tracked``  -- a tracked file matches a heavy suffix or sits under
  a snapshot directory name but is not in the frozen allowlist.
* ``allowlist_drift``    -- an allowlisted file is still tracked but its size
  or SHA-256 differs from the frozen entry (silent replacement).
* ``allowlist_stale``    -- an allowlist entry is no longer tracked.
* ``oversize_tracked``   -- any tracked file (regardless of suffix) exceeds
  the hard size cap, catching e.g. a multi-GB ``.json`` field dump.

The frozen policy is a JSON document with per-entry ``size_bytes`` and
``sha256``.  Re-freezing (``--emit-policy``) is an explicit act that must be
committed on purpose; the CI test fails on any drift until then.

Only the Python standard library is used.  The tool is read-only: it never
mutates the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

TASK_KEY = "theme-siteadapt-1230-0947-98"
SCHEMA_VERSION = 1

# Legacy 12 heavy suffixes (shared with the 2301-90 / 0742-24 audits) plus the
# gaps this task closes: 3-D geometry, pickled objects, and the model-weight
# suffixes already ignored by the "Model weights & heavy binaries" section.
HEAVY_SUFFIXES = (
    ".bin",
    ".dat",
    ".h5",
    ".hdf5",
    ".npy",
    ".npz",
    ".tar",
    ".tgz",
    ".zip",
    ".gz",
    ".zst",
    ".7z",
    ".stl",
    ".pkl",
    ".pickle",
    ".pt",
    ".pth",
)

# Snapshot/checkpoint directory names (union of the 2301-90 and 1922-24 sets).
SNAPSHOT_DIR_NAMES = frozenset(
    {
        "checkpoint",
        "checkpoints",
        "field_snapshots",
        "snapshots",
        "restart",
        "restarts",
        "state_dumps",
        "state_snapshots",
    }
)

DEFAULT_MAX_BYTES = 20 * 1024 * 1024

FINDING_KINDS = (
    "new_heavy_tracked",
    "allowlist_drift",
    "allowlist_stale",
    "oversize_tracked",
)

COUNT_KEYS = (
    "tracked_entries",
    "heavy_tracked",
    "allowlist_entries",
    "new_heavy_tracked",
    "allowlist_drift",
    "allowlist_stale",
    "oversize_tracked",
    "total_findings",
)

TOP_LEVEL_KEYS = {
    "schema_version",
    "task_key",
    "policy",
    "counts",
    "findings",
    "all_pass",
}

POLICY_KEYS = {
    "schema_version",
    "task_key",
    "max_bytes",
    "heavy_suffixes",
    "snapshot_dir_names",
    "allowlist",
}

FINDING_EXTRA_KEYS = {
    "new_heavy_tracked": {"size_bytes", "reason"},
    "allowlist_drift": {"expected_size_bytes", "actual_size_bytes", "expected_sha256", "actual_sha256"},
    "allowlist_stale": set(),
    "oversize_tracked": {"size_bytes", "threshold_bytes"},
}


class RatchetError(ValueError):
    """Raised when a policy or report violates the ratchet contract."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _run_git(root: Path, args: Sequence[str]) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", "replace").strip()
        raise RatchetError(f"git {' '.join(args)} failed: {message}")
    return result.stdout


def tracked_paths(root: Path) -> list[str]:
    """Return the NUL-delimited tracked inventory as sorted unique paths."""

    raw = _run_git(root, ["ls-files", "-z"])
    paths = [item.decode("utf-8") for item in raw.split(b"\0") if item]
    return sorted(set(paths))


def is_heavy_path(path: str) -> bool:
    """True when *path* matches a heavy suffix or a snapshot directory name."""

    lowered = path.lower()
    for suffix in HEAVY_SUFFIXES:
        if lowered.endswith(suffix):
            return True
    parts = path.split("/")
    if any(part in SNAPSHOT_DIR_NAMES for part in parts[:-1]):
        return True
    return False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finding(kind: str, path: str, reason: str, **extra: Any) -> dict[str, Any]:
    item: dict[str, Any] = {"kind": kind, "path": path, "reason": reason}
    item.update(extra)
    return item


def load_policy(path: Path) -> dict[str, Any]:
    """Load and validate a frozen ratchet policy document."""

    with path.open("r", encoding="utf-8") as handle:
        policy = json.load(handle)
    if not isinstance(policy, dict):
        raise RatchetError("policy root must be an object")
    missing = POLICY_KEYS - set(policy)
    if missing:
        raise RatchetError(f"policy missing keys: {sorted(missing)}")
    if policy["schema_version"] != SCHEMA_VERSION:
        raise RatchetError(f"unsupported policy schema_version: {policy['schema_version']!r}")
    if not _is_int(policy["max_bytes"]) or policy["max_bytes"] <= 0:
        raise RatchetError("policy max_bytes must be a positive integer")
    for key in ("heavy_suffixes", "snapshot_dir_names"):
        value = policy[key]
        if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
            raise RatchetError(f"policy {key} must be a list of non-empty strings")
    allowlist = policy["allowlist"]
    if not isinstance(allowlist, list):
        raise RatchetError("policy allowlist must be a list")
    seen: set[str] = set()
    for entry in allowlist:
        if not isinstance(entry, dict) or set(entry) != {"path", "size_bytes", "sha256"}:
            raise RatchetError("allowlist entry must have exactly path/size_bytes/sha256")
        if not isinstance(entry["path"], str) or not entry["path"]:
            raise RatchetError("allowlist path must be a non-empty string")
        if not _is_int(entry["size_bytes"]) or entry["size_bytes"] < 0:
            raise RatchetError("allowlist size_bytes must be a non-negative integer")
        if not isinstance(entry["sha256"], str) or len(entry["sha256"]) != 64:
            raise RatchetError("allowlist sha256 must be a 64-hex string")
        if entry["path"] in seen:
            raise RatchetError(f"duplicate allowlist path: {entry['path']}")
        seen.add(entry["path"])
    return policy


def build_policy(root: Path, max_bytes: int = DEFAULT_MAX_BYTES) -> dict[str, Any]:
    """Freeze the current tracked inventory into a ratchet policy document."""

    allowlist: list[dict[str, Any]] = []
    for path in tracked_paths(root):
        if not is_heavy_path(path):
            continue
        full = root / path
        if not full.is_file():
            continue
        allowlist.append(
            {
                "path": path,
                "size_bytes": full.stat().st_size,
                "sha256": _sha256(full),
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "max_bytes": max_bytes,
        "heavy_suffixes": list(HEAVY_SUFFIXES),
        "snapshot_dir_names": sorted(SNAPSHOT_DIR_NAMES),
        "allowlist": allowlist,
    }


def audit_repository(root: Path, policy: dict[str, Any]) -> dict[str, Any]:
    """Audit the live tracked inventory against the frozen *policy*."""

    max_bytes = policy["max_bytes"]
    allowlist = {entry["path"]: entry for entry in policy["allowlist"]}
    inventory = tracked_paths(root)
    inventory_set = set(inventory)

    findings: list[dict[str, Any]] = []
    heavy_tracked = 0
    oversize = 0

    for path in inventory:
        full = root / path
        if not full.is_file():
            continue
        size = full.stat().st_size
        if size > max_bytes:
            oversize += 1
            findings.append(
                _finding(
                    "oversize_tracked",
                    path,
                    "tracked file exceeds the hard size cap",
                    size_bytes=size,
                    threshold_bytes=max_bytes,
                )
            )
        if not is_heavy_path(path):
            continue
        heavy_tracked += 1
        entry = allowlist.get(path)
        if entry is None:
            findings.append(
                _finding(
                    "new_heavy_tracked",
                    path,
                    "tracked heavy file is not in the frozen allowlist",
                    size_bytes=size,
                )
            )
            continue
        digest = _sha256(full)
        if entry["size_bytes"] != size or entry["sha256"] != digest:
            findings.append(
                _finding(
                    "allowlist_drift",
                    path,
                    "tracked heavy file differs from the frozen allowlist entry",
                    expected_size_bytes=entry["size_bytes"],
                    actual_size_bytes=size,
                    expected_sha256=entry["sha256"],
                    actual_sha256=digest,
                )
            )

    for path in sorted(allowlist):
        if path not in inventory_set:
            findings.append(
                _finding("allowlist_stale", path, "allowlist entry is no longer tracked")
            )

    findings.sort(key=lambda item: (item["kind"], item["path"]))
    counts = {
        "tracked_entries": len(inventory),
        "heavy_tracked": heavy_tracked,
        "allowlist_entries": len(allowlist),
        "new_heavy_tracked": sum(1 for f in findings if f["kind"] == "new_heavy_tracked"),
        "allowlist_drift": sum(1 for f in findings if f["kind"] == "allowlist_drift"),
        "allowlist_stale": sum(1 for f in findings if f["kind"] == "allowlist_stale"),
        "oversize_tracked": oversize,
        "total_findings": len(findings),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "policy": {
            "max_bytes": max_bytes,
            "heavy_suffixes": list(policy["heavy_suffixes"]),
            "snapshot_dir_names": list(policy["snapshot_dir_names"]),
            "allowlist_entries": len(allowlist),
        },
        "counts": counts,
        "findings": findings,
        "all_pass": not findings,
    }


def validate_report(report: Any, expected: Any = None) -> bool:
    """Structural validation of an audit report (tamper detection)."""

    if not isinstance(report, dict):
        return False
    if set(report) != TOP_LEVEL_KEYS:
        return False
    if report["schema_version"] != SCHEMA_VERSION:
        return False
    if report["task_key"] != TASK_KEY:
        return False
    policy = report.get("policy")
    if not isinstance(policy, dict):
        return False
    if not _is_int(policy.get("max_bytes")) or policy.get("max_bytes", 0) <= 0:
        return False
    for key in ("heavy_suffixes", "snapshot_dir_names"):
        value = policy.get(key)
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            return False
    if not _is_int(policy.get("allowlist_entries")):
        return False
    counts = report.get("counts")
    if not isinstance(counts, dict) or set(counts) != set(COUNT_KEYS):
        return False
    for key in COUNT_KEYS:
        if not _is_int(counts.get(key)) or counts.get(key, -1) < 0:
            return False
    findings = report.get("findings")
    if not isinstance(findings, list):
        return False
    for item in findings:
        if not isinstance(item, dict):
            return False
        if item.get("kind") not in FINDING_KINDS:
            return False
        if not isinstance(item.get("path"), str) or not item["path"]:
            return False
        if not isinstance(item.get("reason"), str) or not item["reason"]:
            return False
        extra = set(item) - {"kind", "path", "reason"}
        if extra - FINDING_EXTRA_KEYS[item["kind"]]:
            return False
    if counts["total_findings"] != len(findings):
        return False
    for kind in FINDING_KINDS:
        if counts[kind] != sum(1 for f in findings if f["kind"] == kind):
            return False
    if report["all_pass"] != (not findings):
        return False
    if expected is not None:
        if not isinstance(expected, dict):
            return False
        for key in COUNT_KEYS:
            if counts.get(key) != expected.get(key):
                return False
    return True


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository root")
    parser.add_argument("--policy", type=Path, help="frozen policy JSON (audit mode)")
    parser.add_argument("--emit-policy", type=Path, help="freeze the current inventory to this path")
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    parser.add_argument("--report", type=Path, help="write the audit report JSON here")
    args = parser.parse_args(argv)

    if args.emit_policy is not None:
        policy = build_policy(args.root, max_bytes=args.max_bytes)
        with args.emit_policy.open("w", encoding="utf-8") as handle:
            json.dump(policy, handle, indent=2, sort_keys=True)
            handle.write("\n")
        print(f"emitted policy with {len(policy['allowlist'])} allowlist entries")
        return 0

    if args.policy is None:
        parser.error("one of --policy or --emit-policy is required")
    policy = load_policy(args.policy)
    report = audit_repository(args.root, policy)
    if args.report is not None:
        with args.report.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
            handle.write("\n")
    print(json.dumps(report["counts"], sort_keys=True))
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
