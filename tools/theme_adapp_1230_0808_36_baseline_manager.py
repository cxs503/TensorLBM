#!/usr/bin/env python3
"""CI regression baseline manager for differentiable microbenchmark reports.

Standalone tool that stores, queries, and compares microbenchmark baseline
reports. Independent of the求解器 implementation — only requires the JSON
schema for validation.

Usage:
    python3 theme_adapp_1230_0808_36_baseline_manager.py add <report.json> --key <sha>
    python3 theme_adapp_1230_0808_36_baseline_manager.py get <key>
    python3 theme_adapp_1230_0808_36_baseline_manager.py list
    python3 theme_adapp_1230_0808_36_baseline_manager.py delete <key>
    python3 theme_adapp_1230_0808_36_baseline_manager.py compare <report.json> --baseline <key> --max-ratio 1.35

Exit codes:
    0 = success (no regression for compare)
    1 = regression detected (compare) or key not found (get/delete)
    2 = validation error or other failure
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import jsonschema
    HAS_JSONSCHEMA = True
except ImportError:
    HAS_JSONSCHEMA = False

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STORE = ROOT / "artifacts" / "theme-adapp-1230-0808-36" / "baselines.json"
DEFAULT_SCHEMA = ROOT / "tools" / "theme_adapp_1229_2322_05_mrt_cumulant_micro.schema.json"


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------

_SCHEMA_CACHE: dict[str, dict[str, Any]] | None = None


def _load_schema(path: Path | None = None) -> dict[str, Any]:
    global _SCHEMA_CACHE
    if _SCHEMA_CACHE is not None:
        return _SCHEMA_CACHE
    if path is None:
        path = DEFAULT_SCHEMA
    if not path.exists():
        raise FileNotFoundError(f"schema not found: {path}")
    _SCHEMA_CACHE = json.loads(path.read_text(encoding="utf-8"))
    return _SCHEMA_CACHE


def validate_report(report: dict[str, Any], schema_path: Path | None = None) -> None:
    """Validate a microbenchmark report against the JSON schema."""
    if not HAS_JSONSCHEMA:
        # Fallback: basic structural check without jsonschema library
        _basic_validate(report)
        return
    schema = _load_schema(schema_path)
    jsonschema.validate(instance=report, schema=schema)


def _basic_validate(report: dict[str, Any]) -> None:
    """Basic structural validation without jsonschema library."""
    required_top = {
        "schema_version", "kind", "created_utc", "git_sha", "config",
        "environment", "summary", "workloads", "correctness", "regression",
    }
    if set(report) != required_top:
        missing = required_top - set(report)
        extra = set(report) - required_top
        raise ValueError(f"report keys mismatch: missing={missing}, extra={extra}")
    if report["schema_version"] != "tensorlbm.adapp.t13.mrt_cumulant_micro.v1":
        raise ValueError(f"unexpected schema_version: {report['schema_version']}")
    if report["kind"] != "differentiable_d3q19_collision_micro":
        raise ValueError(f"unexpected kind: {report['kind']}")
    if not isinstance(report["created_utc"], str) or not report["created_utc"]:
        raise ValueError("created_utc must be a non-empty string")
    if report["git_sha"] is not None:
        sha = report["git_sha"]
        if not isinstance(sha, str) or len(sha) != 40 or not all(c in "0123456789abcdef" for c in sha):
            raise ValueError("git_sha must be null or 40-char hex")
    if not isinstance(report["workloads"], list) or len(report["workloads"]) != 8:
        raise ValueError("workloads must have exactly 8 items")
    if not isinstance(report["correctness"], list) or len(report["correctness"]) != 8:
        raise ValueError("correctness must have exactly 8 items")


# ---------------------------------------------------------------------------
# Canonical hash
# ---------------------------------------------------------------------------

def _canonical_sha256(value: object) -> str:
    """SHA-256 of canonical JSON representation."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Baseline store
# ---------------------------------------------------------------------------

class BaselineStore:
    """JSON-file backed baseline store.

    Schema:
    {
        "schema_version": "tensorlbm.adapp.baseline_store.v1",
        "baselines": {
            "<key>": {
                "report_sha256": str,
                "report": dict,  # full report
                "added_utc": str,
                "metadata": dict | null
            }
        }
    }
    """

    SCHEMA_VERSION = "tensorlbm.adapp.baseline_store.v1"

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or DEFAULT_STORE
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.path.exists():
            raw = self.path.read_text(encoding="utf-8")
            data = json.loads(raw)
            if data.get("schema_version") != self.SCHEMA_VERSION:
                raise ValueError(f"baseline store schema version mismatch: {data.get('schema_version')}")
            return data
        return {"schema_version": self.SCHEMA_VERSION, "baselines": {}}

    def _save(self) -> None:
        self.path.write_text(
            json.dumps(self._data, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def add(self, key: str, report: dict[str, Any], metadata: dict[str, Any] | None = None) -> str:
        """Add a baseline report. Returns the report SHA-256."""
        validate_report(report)
        report_sha = _canonical_sha256(report)
        self._data["baselines"][key] = {
            "report_sha256": report_sha,
            "report": report,
            "added_utc": datetime.now(timezone.utc).isoformat(),
            "metadata": metadata,
        }
        self._save()
        return report_sha

    def get(self, key: str) -> dict[str, Any] | None:
        """Get a baseline report by key. Returns None if not found."""
        entry = self._data["baselines"].get(key)
        if entry is None:
            return None
        return entry["report"]

    def list_keys(self) -> list[str]:
        """List all baseline keys."""
        return sorted(self._data["baselines"].keys())

    def delete(self, key: str) -> bool:
        """Delete a baseline by key. Returns True if deleted."""
        if key not in self._data["baselines"]:
            return False
        del self._data["baselines"][key]
        self._save()
        return True

    def get_entry(self, key: str) -> dict[str, Any] | None:
        """Get the full entry (including metadata) by key."""
        return self._data["baselines"].get(key)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

PHASES = ("forward", "backward", "total")
WORKLOAD_IDS = tuple(
    f"{implementation}_{collision}_{geometry}"
    for implementation in ("eager", "gemm")
    for collision in ("mrt", "cumulant")
    for geometry in ("periodic", "soft")
)


def compare_reports(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    max_ratio: float = 1.35,
) -> dict[str, Any]:
    """Compare candidate against baseline. Returns comparison result."""
    compatible = (
        candidate["config"] == baseline["config"]
        and candidate["environment"] == baseline["environment"]
    )
    result: dict[str, Any] = {
        "baseline_sha256": _canonical_sha256(baseline),
        "candidate_sha256": _canonical_sha256(candidate),
        "max_allowed_ratio": float(max_ratio),
        "compatible": compatible,
        "reason": None if compatible else "baseline configuration or environment mismatch",
        "passed": False,
        "rows": [],
    }
    if not compatible:
        return result

    candidate_rows = {str(row["workload_id"]): row for row in candidate["workloads"]}
    baseline_rows = {str(row["workload_id"]): row for row in baseline["workloads"]}

    for workload_id in WORKLOAD_IDS:
        if workload_id not in candidate_rows or workload_id not in baseline_rows:
            continue
        c_row = candidate_rows[workload_id]
        b_row = baseline_rows[workload_id]
        for phase in PHASES:
            b_ms = float(b_row[f"{phase}_ms"]["median_ms"])
            c_ms = float(c_row[f"{phase}_ms"]["median_ms"])
            if b_ms <= 0:
                ratio = float("inf")
            else:
                ratio = c_ms / b_ms
            result["rows"].append({
                "workload_id": workload_id,
                "phase": phase,
                "baseline_median_ms": b_ms,
                "candidate_median_ms": c_ms,
                "ratio": ratio,
                "passed": ratio <= float(max_ratio),
            })

    result["passed"] = all(bool(row["passed"]) for row in result["rows"]) if result["rows"] else False
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def cmd_add(args: argparse.Namespace) -> int:
    """Add a baseline report."""
    store = BaselineStore(args.store)
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    try:
        sha = store.add(args.key, report, args.metadata)
        print(json.dumps({"status": "added", "key": args.key, "report_sha256": sha}, indent=2))
        return 0
    except (ValueError, FileNotFoundError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2))
        return 2


def cmd_get(args: argparse.Namespace) -> int:
    """Get a baseline report."""
    store = BaselineStore(args.store)
    report = store.get(args.key)
    if report is None:
        print(json.dumps({"status": "not_found", "key": args.key}, indent=2))
        return 1
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    """List all baseline keys."""
    store = BaselineStore(args.store)
    keys = store.list_keys()
    output = {"status": "ok", "keys": keys, "count": len(keys)}
    # Add metadata for each key
    entries = []
    for key in keys:
        entry = store.get_entry(key)
        if entry:
            entries.append({
                "key": key,
                "report_sha256": entry["report_sha256"],
                "added_utc": entry["added_utc"],
                "metadata": entry.get("metadata"),
            })
    output["entries"] = entries
    print(json.dumps(output, indent=2, allow_nan=False))
    return 0


def cmd_delete(args: argparse.Namespace) -> int:
    """Delete a baseline."""
    store = BaselineStore(args.store)
    deleted = store.delete(args.key)
    if not deleted:
        print(json.dumps({"status": "not_found", "key": args.key}, indent=2))
        return 1
    print(json.dumps({"status": "deleted", "key": args.key}, indent=2))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Compare a report against a baseline."""
    store = BaselineStore(args.store)
    candidate = json.loads(Path(args.report).read_text(encoding="utf-8"))
    baseline = store.get(args.baseline)
    if baseline is None:
        print(json.dumps({
            "status": "error",
            "error": f"baseline not found: {args.baseline}",
        }, indent=2))
        return 2

    try:
        result = compare_reports(candidate, baseline, args.max_ratio)
    except (ValueError, KeyError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2))
        return 2

    output = {
        "status": "regression" if not result["passed"] and result["compatible"] else "ok",
        "compatible": result["compatible"],
        "passed": result["passed"],
        "max_allowed_ratio": result["max_allowed_ratio"],
        "rows": result["rows"],
    }
    if not result["compatible"]:
        output["reason"] = result["reason"]
    print(json.dumps(output, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CI regression baseline manager for differentiable microbenchmark reports",
    )
    parser.add_argument("--store", type=Path, default=None, help="Baseline store path")
    sub = parser.add_subparsers(dest="command", required=True)

    # add
    p_add = sub.add_parser("add", help="Add a baseline report")
    p_add.add_argument("report", type=Path, help="Report JSON file")
    p_add.add_argument("--key", required=True, help="Baseline key")
    p_add.add_argument("--metadata", type=Path, default=None, help="Optional metadata JSON")

    # get
    p_get = sub.add_parser("get", help="Get a baseline report")
    p_get.add_argument("key", help="Baseline key")

    # list
    sub.add_parser("list", help="List all baseline keys")

    # delete
    p_del = sub.add_parser("delete", help="Delete a baseline")
    p_del.add_argument("key", help="Baseline key")

    # compare
    p_cmp = sub.add_parser("compare", help="Compare report against baseline")
    p_cmp.add_argument("report", type=Path, help="Report JSON file")
    p_cmp.add_argument("--baseline", required=True, help="Baseline key")
    p_cmp.add_argument("--max-ratio", type=float, default=1.35, help="Max allowed ratio")

    args = parser.parse_args(argv)

    if args.command == "add":
        return cmd_add(args)
    elif args.command == "get":
        return cmd_get(args)
    elif args.command == "list":
        return cmd_list(args)
    elif args.command == "delete":
        return cmd_delete(args)
    elif args.command == "compare":
        return cmd_compare(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
