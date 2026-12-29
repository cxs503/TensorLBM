#!/usr/bin/env python3
"""Audit multi-node request shapes and outcomes from raw JSON job records.

The tool is deliberately site-neutral.  It consumes the JSON schemas already
used by the repository's multi-node evidence and reports only fields that are
present in those records.  A queue timeout is not treated as proof that a
request shape is invalid; allocation observations and placement errors are
reported separately.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = "multinode-request-audit/v1"
_PLACEMENT_ERROR = re.compile(r"fail to schedule resource|required count:|total count:", re.I)
_QUEUE_ERROR = re.compile(r"did not start|queue|wait budget", re.I)


def _load(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _records_from_document(document: Any) -> list[dict[str, Any]]:
    if isinstance(document, list):
        return [item for item in document if isinstance(item, dict)]
    if not isinstance(document, dict):
        raise ValueError("input JSON must be an object or array")
    for key in ("machine_ledger", "submissions", "records", "rungs"):
        value = document.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    if "job_id" in document:
        return [document]
    raise ValueError("input JSON has no recognised job-record collection")


def _number(record: dict[str, Any], *names: str) -> float | int | None:
    for name in names:
        value = record.get(name)
        if value is not None and not isinstance(value, bool):
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                return value
    return None


def _merge_value(existing: Any, incoming: Any) -> Any:
    if existing is None:
        return incoming
    if incoming is None or existing == incoming:
        return existing
    if isinstance(existing, (int, float)) and isinstance(incoming, (int, float)):
        if math.isclose(float(existing), float(incoming), rel_tol=1e-12, abs_tol=1e-12):
            return existing
    raise ValueError(f"conflicting values: {existing!r} vs {incoming!r}")


def load_records(paths: Iterable[Path]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for path in paths:
        for raw in _records_from_document(_load(path)):
            job_id = raw.get("job_id")
            if not isinstance(job_id, str) or not job_id:
                raise ValueError(f"{path.name}: job_id must be a non-empty string")
            record = grouped.setdefault(job_id, {"job_id": job_id, "sources": []})
            record["sources"].append(path.name)
            for key, value in raw.items():
                if key == "job_id":
                    continue
                record[key] = _merge_value(record.get(key), value)
    return [grouped[key] for key in sorted(grouped)]


def classify(record: dict[str, Any]) -> str:
    outcome = str(record.get("outcome") or record.get("status") or "").lower()
    error = str(record.get("error") or "").lower()
    if "queue_timeout" in outcome or ("no_measurement" in outcome and _QUEUE_ERROR.search(error)):
        return "queue_timeout"
    if _PLACEMENT_ERROR.search(error):
        return "placement_failure"
    rc = _number(record, "rc")
    steps_done = _number(record, "steps_done")
    if rc == 0 and steps_done is not None and steps_done > 0:
        return "measured"
    if rc is not None and rc != 0:
        return "execution_failure"
    return "unknown"


def normalise_record(record: dict[str, Any]) -> dict[str, Any]:
    nodes = _number(record, "nodes", "n_nodes")
    cpus = _number(record, "cpus_per_node", "cpus")
    waited = _number(record, "waited_s", "wait_budget_s")
    wall = _number(record, "wall_s")
    reported_hours = _number(record, "node_hours_requested", "node_hours")
    time_basis = wall if wall is not None else waited
    recomputed_hours = None
    if nodes is not None and time_basis is not None:
        recomputed_hours = float(nodes) * float(time_basis) / 3600.0
    hours_delta = None
    if reported_hours is not None and recomputed_hours is not None:
        hours_delta = float(reported_hours) - recomputed_hours
    return {
        "job_id": record["job_id"],
        "sources": sorted(set(record.get("sources", []))),
        "nodes": nodes,
        "cpus_per_node": cpus,
        "waited_s": waited,
        "wall_s": wall,
        "rc": _number(record, "rc"),
        "reported_node_hours": reported_hours,
        "recomputed_node_hours": recomputed_hours,
        "node_hours_delta": hours_delta,
        "classification": classify(record),
        "outcome": record.get("outcome") or record.get("status"),
        "batch": record.get("batch"),
        "memtotal_gb": _number(record, "memtotal_gb"),
        "sres_present": record.get("sres_present"),
        "steps_done": _number(record, "steps_done"),
        "error": record.get("error"),
    }


def assess_request(
    nodes: int,
    cpus_per_node: int,
    scheduler_ranks_per_node: int,
    full_node_cpus: int | None = None,
) -> dict[str, Any]:
    values = (nodes, cpus_per_node, scheduler_ranks_per_node)
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in values):
        raise ValueError("nodes, cpus_per_node and scheduler_ranks_per_node must be positive integers")
    if full_node_cpus is not None and (
        isinstance(full_node_cpus, bool) or not isinstance(full_node_cpus, int) or full_node_cpus <= 0
    ):
        raise ValueError("full_node_cpus must be a positive integer or None")
    if full_node_cpus is None:
        request_class = "unknown"
        risk = "medium"
        reason = "full-node CPU capacity was not supplied"
    elif cpus_per_node == full_node_cpus:
        request_class = "whole_node"
        if scheduler_ranks_per_node == 1:
            risk = "low"
            reason = "one scheduler rank per node on a whole-node request"
        else:
            risk = "medium"
            reason = "multiple scheduler ranks per node on a whole-node request"
    elif cpus_per_node < full_node_cpus:
        request_class = "partial_node"
        if scheduler_ranks_per_node > 1:
            risk = "high"
            reason = "multiple scheduler ranks per node on a partial-node request"
        else:
            risk = "medium"
            reason = "one scheduler rank per node on a partial-node request"
    else:
        request_class = "exceeds_declared_full_node"
        risk = "high"
        reason = "requested CPUs exceed the declared full-node capacity"
    return {
        "nodes": nodes,
        "cpus_per_node": cpus_per_node,
        "scheduler_ranks_per_node": scheduler_ranks_per_node,
        "full_node_cpus": full_node_cpus,
        "request_class": request_class,
        "placement_risk": risk,
        "reason": reason,
    }


def build_report(paths: Iterable[Path], full_node_cpus: int | None = None) -> dict[str, Any]:
    raw_records = load_records(paths)
    records = [normalise_record(record) for record in raw_records]
    counts = Counter(record["classification"] for record in records)
    queue_records = [record for record in records if record["classification"] == "queue_timeout"]
    requested_cpus = sorted({int(record["cpus_per_node"]) for record in queue_records if record["cpus_per_node"]})
    observed_cpus = sorted(
        {
            int(record["cpus_per_node"])
            for record in records
            if record["classification"] in ("measured", "execution_failure")
            and record["cpus_per_node"] is not None
            and record["memtotal_gb"] is not None
        }
    )
    comparisons = []
    for requested in requested_cpus:
        for observed in observed_cpus:
            comparisons.append(
                {
                    "requested_cpus_per_node": requested,
                    "observed_cpus_per_node": observed,
                    "ratio": requested / observed,
                }
            )
    assessments = []
    if full_node_cpus is not None:
        assessments.append(assess_request(2, full_node_cpus, 1, full_node_cpus))
        if observed_cpus:
            assessments.append(assess_request(1, min(observed_cpus), 16, full_node_cpus))
    return {
        "schema": SCHEMA_VERSION,
        "summary": {
            "n_unique_jobs": len(records),
            "classification_counts": dict(sorted(counts.items())),
            "queue_timeout_jobs": [record["job_id"] for record in queue_records],
            "placement_failure_jobs": [
                record["job_id"] for record in records if record["classification"] == "placement_failure"
            ],
            "requested_cpus_per_node": requested_cpus,
            "observed_cpus_per_node": observed_cpus,
        },
        "records": records,
        "request_comparisons": comparisons,
        "request_assessments": assessments,
        "limitations": [
            "A queue timeout does not establish that the request shape was invalid.",
            "CPU counts are compared only with records that also report a memory observation.",
            "Missing scheduler rank counts remain unknown; the two assessments are explicit scenarios, not inferred facts.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", action="append", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--full-node-cpus", type=int, default=None)
    args = parser.parse_args(argv)
    report = build_report(args.input, args.full_node_cpus)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
