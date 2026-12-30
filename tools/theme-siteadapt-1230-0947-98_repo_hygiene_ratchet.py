#!/usr/bin/env python3
"""Tracked-inventory hygiene ratchet for heavy generated artifacts.

Complements the existing T15 audits (ignore-rule probe audits), which verify
that ``.gitignore`` covers synthetic probe paths.  This tool binds the Git index
inventory (the content that will be committed) to a frozen allowlist so that the
repository can only shrink, never silently grow:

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
from pathlib import Path, PureWindowsPath
from typing import Any, Sequence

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
    ".ckpt",
    ".onnx",
    ".safetensors",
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


def _reject_duplicate_keys(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object while rejecting ambiguous duplicate keys."""

    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RatchetError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite(token: str) -> None:
    """Reject JavaScript-style non-finite JSON constants."""

    raise RatchetError(f"non-finite JSON constant: {token}")


def _validate_max_bytes(value: Any) -> None:
    if not _is_int(value) or not 0 < value <= DEFAULT_MAX_BYTES:
        raise RatchetError(
            f"policy max_bytes must be an integer in [1, {DEFAULT_MAX_BYTES}]"
        )


def _valid_policy_path(path: Any) -> bool:
    """Return whether *path* is a portable, canonical repository-relative path."""

    if not isinstance(path, str) or not path or "\x00" in path or "\\" in path:
        return False
    if path.startswith("/") or PureWindowsPath(path).drive:
        return False
    return all(part not in ("", ".", "..") for part in path.split("/"))


def _valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _run_git(
    root: Path, args: Sequence[str], input_bytes: bytes | None = None
) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", "replace").strip()
        raise RatchetError(f"git {' '.join(args)} failed: {message}")
    return result.stdout


def index_entries(root: Path) -> list[dict[str, Any]]:
    """Return stage-zero Git index entries with paths, modes, and object ids."""

    raw = _run_git(root, ["ls-files", "--stage", "-z"])
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in raw.split(b"\0"):
        if not record:
            continue
        try:
            metadata, path_bytes = record.split(b"\t", 1)
            mode, object_id, stage_text = metadata.decode("ascii").split()
            stage = int(stage_text)
            path = path_bytes.decode("utf-8")
        except (UnicodeDecodeError, ValueError) as exc:
            raise RatchetError("malformed git index entry") from exc
        if stage != 0:
            raise RatchetError(f"unmerged index entry: {path}")
        if path in seen:
            raise RatchetError(f"duplicate index path: {path}")
        seen.add(path)
        entries.append(
            {"mode": mode, "object_id": object_id, "stage": stage, "path": path}
        )
    return sorted(entries, key=lambda item: item["path"])


def tracked_paths(root: Path) -> list[str]:
    """Return the Git index inventory as sorted unique paths."""

    return [entry["path"] for entry in index_entries(root)]


def _blob_sizes(
    root: Path, entries: Sequence[dict[str, Any]]
) -> dict[str, int]:
    """Read indexed blob sizes in one Git batch, without touching the worktree."""

    object_ids = sorted(
        {entry["object_id"] for entry in entries if entry["mode"] != "160000"}
    )
    if not object_ids:
        return {}
    payload = ("\n".join(object_ids) + "\n").encode("ascii")
    raw = _run_git(
        root,
        ["cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)"],
        input_bytes=payload,
    )
    lines = raw.decode("ascii").splitlines()
    if len(lines) != len(object_ids):
        raise RatchetError("git cat-file returned an incomplete size batch")
    sizes: dict[str, int] = {}
    for object_id, line in zip(object_ids, lines):
        fields = line.split()
        if len(fields) != 3 or fields[0] != object_id or fields[1] != "blob":
            raise RatchetError(f"indexed object is not a readable blob: {object_id}")
        try:
            size = int(fields[2])
        except ValueError as exc:
            raise RatchetError(f"invalid blob size for {object_id}") from exc
        if size < 0:
            raise RatchetError(f"negative blob size for {object_id}")
        sizes[object_id] = size
    return sizes


def _blob_hashes(
    root: Path, object_ids: Sequence[str]
) -> dict[str, str]:
    """Hash indexed blob bytes in one Git batch, without touching the worktree."""

    unique_ids = list(dict.fromkeys(object_ids))
    if not unique_ids:
        return {}
    payload = ("\n".join(unique_ids) + "\n").encode("ascii")
    raw = _run_git(root, ["cat-file", "--batch"], input_bytes=payload)
    hashes: dict[str, str] = {}
    offset = 0
    view = memoryview(raw)
    for object_id in unique_ids:
        newline = raw.find(b"\n", offset)
        if newline < 0:
            raise RatchetError("git cat-file returned a truncated blob header")
        header = raw[offset:newline].decode("ascii").split()
        if len(header) != 3 or header[0] != object_id or header[1] != "blob":
            raise RatchetError(f"indexed object is not a readable blob: {object_id}")
        try:
            size = int(header[2])
        except ValueError as exc:
            raise RatchetError(f"invalid blob size for {object_id}") from exc
        start = newline + 1
        end = start + size
        if size < 0 or end >= len(raw) or raw[end : end + 1] != b"\n":
            raise RatchetError(f"git cat-file returned a truncated blob: {object_id}")
        hashes[object_id] = hashlib.sha256(view[start:end]).hexdigest()
        offset = end + 1
    if offset != len(raw):
        raise RatchetError("git cat-file returned trailing blob data")
    return hashes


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
    """Load and strictly validate a frozen ratchet policy document."""

    with path.open("r", encoding="utf-8") as handle:
        policy = json.load(
            handle,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite,
        )
    if not isinstance(policy, dict):
        raise RatchetError("policy root must be an object")
    if set(policy) != POLICY_KEYS:
        missing = sorted(POLICY_KEYS - set(policy))
        extra = sorted(set(policy) - POLICY_KEYS)
        raise RatchetError(f"policy keys mismatch: missing={missing}, extra={extra}")
    if (
        not _is_int(policy["schema_version"])
        or policy["schema_version"] != SCHEMA_VERSION
    ):
        raise RatchetError(
            f"unsupported policy schema_version: {policy['schema_version']!r}"
        )
    if policy["task_key"] != TASK_KEY:
        raise RatchetError("policy task_key does not match the ratchet contract")
    _validate_max_bytes(policy["max_bytes"])
    if policy["heavy_suffixes"] != list(HEAVY_SUFFIXES):
        raise RatchetError("policy heavy_suffixes does not match the ratchet contract")
    if policy["snapshot_dir_names"] != sorted(SNAPSHOT_DIR_NAMES):
        raise RatchetError(
            "policy snapshot_dir_names does not match the ratchet contract"
        )

    allowlist = policy["allowlist"]
    if not isinstance(allowlist, list):
        raise RatchetError("policy allowlist must be a list")
    previous: str | None = None
    for entry in allowlist:
        if not isinstance(entry, dict) or set(entry) != {"path", "size_bytes", "sha256"}:
            raise RatchetError(
                "allowlist entry must have exactly path/size_bytes/sha256"
            )
        entry_path = entry["path"]
        if not _valid_policy_path(entry_path):
            raise RatchetError(
                "allowlist path must be a canonical repository-relative path"
            )
        if not is_heavy_path(entry_path):
            raise RatchetError(f"allowlist path is not heavy: {entry_path}")
        if previous is not None and entry_path <= previous:
            raise RatchetError("allowlist paths must be unique and sorted")
        previous = entry_path
        if not _is_int(entry["size_bytes"]) or entry["size_bytes"] < 0:
            raise RatchetError("allowlist size_bytes must be a non-negative integer")
        if not _valid_sha256(entry["sha256"]):
            raise RatchetError(
                "allowlist sha256 must be a 64-character lowercase hex string"
            )
    return policy


def build_policy(root: Path, max_bytes: int = DEFAULT_MAX_BYTES) -> dict[str, Any]:
    """Freeze the current Git index inventory into a ratchet policy document."""

    _validate_max_bytes(max_bytes)
    entries = index_entries(root)
    sizes = _blob_sizes(root, entries)
    heavy_entries = [
        entry
        for entry in entries
        if entry["mode"] != "160000" and is_heavy_path(entry["path"])
    ]
    hashes = _blob_hashes(root, [entry["object_id"] for entry in heavy_entries])
    allowlist: list[dict[str, Any]] = []
    for entry in heavy_entries:
        object_id = entry["object_id"]
        allowlist.append(
            {
                "path": entry["path"],
                "size_bytes": sizes[object_id],
                "sha256": hashes[object_id],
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
    entries = index_entries(root)
    inventory = [entry["path"] for entry in entries]
    inventory_set = set(inventory)
    sizes = _blob_sizes(root, entries)
    heavy_entries = [
        entry
        for entry in entries
        if entry["mode"] != "160000" and is_heavy_path(entry["path"])
    ]
    hashes = _blob_hashes(
        root,
        [
            entry["object_id"]
            for entry in heavy_entries
            if entry["path"] in allowlist
        ],
    )

    findings: list[dict[str, Any]] = []
    heavy_tracked = 0
    oversize = 0

    for indexed in entries:
        path = indexed["path"]
        if indexed["mode"] == "160000":
            if path in allowlist or is_heavy_path(path):
                raise RatchetError(f"heavy tracked path is not a blob: {path}")
            continue
        object_id = indexed["object_id"]
        size = sizes[object_id]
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
        digest = hashes[object_id]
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
