"""Supplemental ratchet for singular ``snapshot/`` directories.

The legacy tracked-artifact ratchet intentionally covers regenerable solver-state
directory names such as ``snapshots/`` and ``restart/``.  This gate freezes the
small historical inventory under the singular ``snapshot/`` spelling without
putting those paths into the policy document.  Any added, removed, renamed, or
modified entry changes the canonical inventory digest and fails closed.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Sequence

TASK_KEY = "theme-siteadapt-1230-1632-81"
SCHEMA_VERSION = 1
SNAPSHOT_DIR_NAME = "snapshot"
DEFAULT_MAX_BYTES = 20 * 1024 * 1024
POLICY_KEYS = {
    "schema_version",
    "task_key",
    "snapshot_dir_name",
    "max_bytes",
    "entry_count",
    "inventory_sha256",
}
COUNT_KEYS = ("tracked_snapshot_entries", "oversize_snapshot_tracked", "total_findings")
FINDING_KINDS = ("snapshot_inventory_drift", "oversize_snapshot_tracked")


class SnapshotError(ValueError):
    """Raised when a snapshot policy or repository inventory is invalid."""


@functools.lru_cache(maxsize=1)
def _ratchet():
    path = Path(__file__).with_name("theme-siteadapt-1230-0947-98_repo_hygiene_ratchet.py")
    spec = importlib.util.spec_from_file_location("theme_siteadapt_1230_1632_81_legacy", path)
    if spec is None or spec.loader is None:  # pragma: no cover - installation guard
        raise SnapshotError("cannot load the legacy ratchet primitives")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _reject_duplicate_keys(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SnapshotError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite(token: str) -> None:
    raise SnapshotError(f"non-finite JSON constant: {token}")


def _validate_max_bytes(value: Any) -> None:
    if not _is_int(value) or not 0 < value <= DEFAULT_MAX_BYTES:
        raise SnapshotError(f"max_bytes must be an integer in [1, {DEFAULT_MAX_BYTES}]")


def _snapshot_entries(root: Path) -> list[dict[str, Any]]:
    ratchet = _ratchet()
    entries = ratchet.index_entries(root)
    selected = [
        entry
        for entry in entries
        if any(part.lower() == SNAPSHOT_DIR_NAME for part in entry["path"].split("/")[:-1])
    ]
    for entry in selected:
        if entry["mode"] == "160000":
            raise SnapshotError(f"snapshot path is not a blob: {entry['path']}")
    sizes = ratchet._blob_sizes(root, selected)
    hashes = ratchet._blob_hashes(root, [entry["object_id"] for entry in selected])
    inventory = [
        {
            "path": entry["path"],
            "mode": entry["mode"],
            "size_bytes": sizes[entry["object_id"]],
            "sha256": hashes[entry["object_id"]],
        }
        for entry in selected
    ]
    return sorted(inventory, key=lambda item: item["path"])


def _inventory_sha256(entries: Sequence[dict[str, Any]]) -> str:
    payload = json.dumps(list(entries), ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_policy(root: Path, max_bytes: int = DEFAULT_MAX_BYTES) -> dict[str, Any]:
    """Freeze the current singular-snapshot index inventory."""

    _validate_max_bytes(max_bytes)
    entries = _snapshot_entries(root)
    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "snapshot_dir_name": SNAPSHOT_DIR_NAME,
        "max_bytes": max_bytes,
        "entry_count": len(entries),
        "inventory_sha256": _inventory_sha256(entries),
    }


def load_policy(path: Path) -> dict[str, Any]:
    """Load a snapshot policy with strict JSON and contract validation."""

    with path.open("r", encoding="utf-8") as handle:
        policy = json.load(
            handle,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite,
        )
    if not isinstance(policy, dict) or set(policy) != POLICY_KEYS:
        raise SnapshotError("snapshot policy keys mismatch")
    if not _is_int(policy["schema_version"]) or policy["schema_version"] != SCHEMA_VERSION:
        raise SnapshotError("unsupported snapshot policy schema_version")
    if policy["task_key"] != TASK_KEY:
        raise SnapshotError("snapshot policy task_key mismatch")
    if policy["snapshot_dir_name"] != SNAPSHOT_DIR_NAME:
        raise SnapshotError("snapshot policy directory name mismatch")
    _validate_max_bytes(policy["max_bytes"])
    if not _is_int(policy["entry_count"]) or policy["entry_count"] < 0:
        raise SnapshotError("snapshot policy entry_count must be a non-negative integer")
    if not _valid_sha256(policy["inventory_sha256"]):
        raise SnapshotError("snapshot policy inventory_sha256 must be lowercase hex")
    return policy


def audit_repository(root: Path, policy: dict[str, Any]) -> dict[str, Any]:
    """Audit the singular-snapshot inventory against a frozen digest."""

    entries = _snapshot_entries(root)
    actual_digest = _inventory_sha256(entries)
    findings: list[dict[str, Any]] = []
    if len(entries) != policy["entry_count"] or actual_digest != policy["inventory_sha256"]:
        findings.append(
            {
                "kind": "snapshot_inventory_drift",
                "reason": "singular snapshot inventory differs from the frozen baseline",
                "expected_entry_count": policy["entry_count"],
                "actual_entry_count": len(entries),
                "expected_inventory_sha256": policy["inventory_sha256"],
                "actual_inventory_sha256": actual_digest,
            }
        )
    oversize = 0
    for entry in entries:
        if entry["size_bytes"] > policy["max_bytes"]:
            oversize += 1
            findings.append(
                {
                    "kind": "oversize_snapshot_tracked",
                    "path": entry["path"],
                    "reason": "singular snapshot file exceeds the hard size cap",
                    "size_bytes": entry["size_bytes"],
                    "threshold_bytes": policy["max_bytes"],
                }
            )
    findings.sort(key=lambda item: (item["kind"], item.get("path", "")))
    counts = {
        "tracked_snapshot_entries": len(entries),
        "oversize_snapshot_tracked": oversize,
        "total_findings": len(findings),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "policy": {
            "snapshot_dir_name": SNAPSHOT_DIR_NAME,
            "max_bytes": policy["max_bytes"],
            "entry_count": policy["entry_count"],
            "inventory_sha256": policy["inventory_sha256"],
        },
        "counts": counts,
        "findings": findings,
        "all_pass": not findings,
    }


def validate_report(report: Any) -> bool:
    """Validate the supplemental report structure and internal counts."""

    if not isinstance(report, dict) or set(report) != {
        "schema_version",
        "task_key",
        "policy",
        "counts",
        "findings",
        "all_pass",
    }:
        return False
    if report["schema_version"] != SCHEMA_VERSION or report["task_key"] != TASK_KEY:
        return False
    if not isinstance(report["counts"], dict) or set(report["counts"]) != set(COUNT_KEYS):
        return False
    if not all(_is_int(value) and value >= 0 for value in report["counts"].values()):
        return False
    findings = report["findings"]
    if not isinstance(findings, list):
        return False
    for finding in findings:
        if not isinstance(finding, dict) or finding.get("kind") not in FINDING_KINDS:
            return False
        if not isinstance(finding.get("reason"), str) or not finding["reason"]:
            return False
    if report["counts"]["total_findings"] != len(findings):
        return False
    if report["counts"]["oversize_snapshot_tracked"] != sum(
        finding["kind"] == "oversize_snapshot_tracked" for finding in findings
    ):
        return False
    return report["all_pass"] is (not findings)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--emit-policy", type=Path)
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    if args.emit_policy is not None:
        policy = build_policy(args.root, max_bytes=args.max_bytes)
        args.emit_policy.parent.mkdir(parents=True, exist_ok=True)
        args.emit_policy.write_text(json.dumps(policy, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(policy, sort_keys=True))
        return 0
    if args.policy is None:
        parser.error("one of --policy or --emit-policy is required")
    report = audit_repository(args.root, load_policy(args.policy))
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report["counts"], sort_keys=True))
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
