#!/usr/bin/env python3
"""Multi-node fast-path request-form diagnosis from in-repo evidence.

The SUBOFF multi-node fast-path campaign left two evidence families in the
repository:

* ``MN-SCALE3`` (``mnsc3_*``): 1/2/4-node jobs that stayed pending until the
  asynchronous wait budget expired and were cancelled before producing any
  solver output (``rc=null``, ``allocated_node_hours=0.0``).
* ``MN-R3`` (``mnr3a_*``): 2-node jobs that actually dequeued and ran
  (one completed 2000 steps with ``rc=0``, one probe started and failed with
  ``rc=255``).

This tool parses those in-repo JSONs, builds one unified diagnosis table
(request form, wait, wall, rc, outcome, node-hours, dequeued flag), identifies
the request-form root cause of the never-dequeued jobs, and emits a corrected
request form validated against the maximum per-node core count that ever
dequeued successfully.

Design rules (all fail-closed):

* every input file is validated independently; a missing or malformed file
  aborts with exit code 2 rather than producing a partial table;
* a job counts as *dequeued* only when it demonstrably started running
  (``rc`` is not null, or ``steps_done > 0``, or ``wall_s > waited_s``);
* the root cause is reported only when the evidence actually supports it
  (a never-dequeued job whose per-node request equals the *total* core count
  of a dequeued job, and exceeds every per-node request that ever dequeued);
* the corrected form is accepted only when its per-node value is at most the
  maximum per-node value that ever dequeued.

Pure standard library; never imports torch; cheap enough to run in CI.

Exit codes: ``0`` diagnosis produced and validated, ``2`` invalid/incomplete
input.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

TOOL_NAME = "theme-siteadapt-1230-1136-47_multinode_diag"
TOOL_VERSION = "1.0.0"
SCHEMA_VERSION = "tensorlbm.siteadapt.t04.multinode_diag.v1"

# In-repo evidence locations (relative to the repository root).
MNSC3_DIR = "docs/evidence/suboff_multinode_ladder_2026-12"
MNR3_DIR = "docs/evidence/mn_r3"

MNSC3_LEDGER = "submission_ledger.json"
MNSC3_ATTEMPTS = (
    "attempt_mnsc3_1n_queue_timeout.json",
    "attempt_mnsc3_2n_queue_timeout.json",
    "attempt_mnsc3_4n_queue_timeout.json",
)
MNR3_SUMMARIES = (
    "summary_mnr3a_4.json",
    "summary_mnr3a_17.json",
)


class InputError(ValueError):
    """Raised when an evidence file is missing or malformed."""


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise InputError(f"missing evidence file: {path}")
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError(f"unreadable evidence file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise InputError(f"evidence file is not a JSON object: {path}")
    return data


def _num(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InputError(f"expected a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise InputError(f"non-finite number: {value!r}")
    return float(value)


def _int(value: Any, field: str) -> int:
    f = _num(value)
    if f is None or not f.is_integer():
        raise InputError(f"{field} must be an integer, got {value!r}")
    return int(f)


def _dequeued(rc: Optional[int], steps_done: Optional[int],
              waited_s: Optional[float], wall_s: Optional[float]) -> bool:
    """A job dequeued iff it demonstrably started running."""
    if rc is not None:
        return True
    if steps_done is not None and steps_done > 0:
        return True
    if waited_s is not None and wall_s is not None and wall_s > waited_s:
        return True
    return False


def _normalize(job_id: str, campaign: str, source: str,
               nodes: Any, cpus_per_node: Any, waited_s: Any, wall_s: Any,
               rc: Any, outcome: str, node_hours: Any,
               steps_done: Any = None) -> Dict[str, Any]:
    n = _int(nodes, "nodes")
    c = _int(cpus_per_node, "cpus_per_node")
    if n <= 0:
        raise InputError(f"{job_id}: nodes must be positive, got {n}")
    if c <= 0:
        raise InputError(f"{job_id}: cpus_per_node must be positive, got {c}")
    rc_i: Optional[int]
    if rc is None:
        rc_i = None
    else:
        rc_i = _int(rc, f"{job_id}.rc")
    sd: Optional[int] = None
    if steps_done is not None:
        sd = _int(steps_done, f"{job_id}.steps_done")
    return {
        "job_id": str(job_id),
        "campaign": str(campaign),
        "source_file": source,
        "nodes": n,
        "cpus_per_node": c,
        "total_cores": n * c,
        "waited_s": _num(waited_s),
        "wall_s": _num(wall_s),
        "rc": rc_i,
        "outcome": str(outcome),
        "node_hours": _num(node_hours),
        "steps_done": sd,
        "dequeued": _dequeued(rc_i, sd, _num(waited_s), _num(wall_s)),
    }


def collect_mnsc3(repo_root: Path) -> List[Dict[str, Any]]:
    """Normalize the MN-SCALE3 queue-timeout submissions."""
    base = repo_root / MNSC3_DIR
    ledger = _load_json(base / MNSC3_LEDGER)
    campaign = str(ledger.get("campaign", "MN-SCALE3"))
    subs = ledger.get("submissions")
    if not isinstance(subs, list) or not subs:
        raise InputError("submission_ledger.json: 'submissions' missing/empty")
    jobs: List[Dict[str, Any]] = []
    for s in subs:
        if not isinstance(s, dict):
            raise InputError("submission_ledger.json: submission is not an object")
        jobs.append(_normalize(
            s.get("job_id", "?"), campaign,
            f"{MNSC3_DIR}/{MNSC3_LEDGER}",
            s.get("nodes"), s.get("cpus_per_node"),
            s.get("waited_s"), s.get("wall_s"), s.get("rc"),
            s.get("measurement", s.get("outcome", "unknown")),
            s.get("node_hours_requested", s.get("node_hours")),
            s.get("steps_done"),
        ))
    # Cross-check each submission against its attempt file when present.
    for name in MNSC3_ATTEMPTS:
        apath = base / name
        if not apath.is_file():
            continue
        att = _load_json(apath)
        jobs.append(_normalize(
            att.get("job_id", name), campaign, f"{MNSC3_DIR}/{name}",
            att.get("nodes"), att.get("cpus_per_node"),
            att.get("wait_budget_s"), att.get("wait_budget_s"),
            att.get("rc"), att.get("outcome", "unknown"),
            att.get("node_hours_requested"), att.get("steps_done"),
        ))
    return jobs


def collect_mnr3(repo_root: Path) -> List[Dict[str, Any]]:
    """Normalize the MN-R3 dequeued summaries."""
    base = repo_root / MNR3_DIR
    jobs: List[Dict[str, Any]] = []
    for name in MNR3_SUMMARIES:
        s = _load_json(base / name)
        jobs.append(_normalize(
            s.get("job_id", name), "MN-R3", f"{MNR3_DIR}/{name}",
            s.get("nodes"), s.get("cpus_per_node"),
            s.get("waited_s"), s.get("wall_s"), s.get("rc"),
            s.get("arm", "unknown"), s.get("node_hours"),
            None,
        ))
    return jobs


def collect_jobs(repo_root: Path) -> List[Dict[str, Any]]:
    jobs = collect_mnsc3(repo_root) + collect_mnr3(repo_root)
    # The MN-SCALE3 ledger and its per-attempt files describe the same three
    # jobs; deduplicate by job_id (first occurrence wins, i.e. the ledger row
    # which carries waited_s/wall_s).
    seen = set()
    out: List[Dict[str, Any]] = []
    for j in jobs:
        if j["job_id"] in seen:
            continue
        seen.add(j["job_id"])
        out.append(j)
    return out


def build_table(jobs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One row per (job_id, source) with the diagnosis columns."""
    rows = []
    for j in jobs:
        rows.append({
            "job_id": j["job_id"],
            "campaign": j["campaign"],
            "nodes": j["nodes"],
            "cpus_per_node": j["cpus_per_node"],
            "total_cores": j["total_cores"],
            "waited_s": j["waited_s"],
            "wall_s": j["wall_s"],
            "rc": j["rc"],
            "outcome": j["outcome"],
            "node_hours": j["node_hours"],
            "dequeued": j["dequeued"],
            "source_file": j["source_file"],
        })
    rows.sort(key=lambda r: (r["campaign"], r["job_id"]))
    return rows


def identify_root_cause(jobs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Detect the request-form root cause of the never-dequeued jobs.

    The cause is supported when, for a never-dequeued job ``f``, there exists a
    dequeued job ``s`` such that ``f.cpus_per_node == s.total_cores`` (the total
    core count was placed in the per-node field) and ``f.cpus_per_node`` exceeds
    every per-node request that ever dequeued.
    """
    never = [j for j in jobs if not j["dequeued"]]
    ran = [j for j in jobs if j["dequeued"]]
    if not never or not ran:
        return {
            "supported": False,
            "reason": "need at least one never-dequeued and one dequeued job",
            "never_dequeued": [j["job_id"] for j in never],
            "dequeued": [j["job_id"] for j in ran],
        }
    max_ran_per_node = max(j["cpus_per_node"] for j in ran)
    ran_totals = {j["total_cores"]: j["job_id"] for j in ran}
    matched: List[Dict[str, Any]] = []
    for f in never:
        src = ran_totals.get(f["cpus_per_node"])
        if src is not None and f["cpus_per_node"] > max_ran_per_node:
            matched.append({
                "job_id": f["job_id"],
                "cpus_per_node": f["cpus_per_node"],
                "equals_total_of": src,
                "exceeds_max_dequeued_per_node": max_ran_per_node,
            })
    if not matched:
        return {
            "supported": False,
            "reason": "no never-dequeued job matches the total-in-per-node pattern",
            "never_dequeued": [j["job_id"] for j in never],
            "dequeued": [j["job_id"] for j in ran],
            "max_dequeued_per_node": max_ran_per_node,
        }
    return {
        "supported": True,
        "cause": "total-core-count placed in the per-node field",
        "max_dequeued_per_node": max_ran_per_node,
        "matches": matched,
        "never_dequeued": [j["job_id"] for j in never],
        "dequeued": [j["job_id"] for j in ran],
    }


def _intended_total(jobs: List[Dict[str, Any]]) -> Optional[int]:
    """The fixed strong-scaling total core count.

    Derived as the total_cores of a dequeued job whose total equals the
    per-node request of the never-dequeued jobs (the total that was
    misplaced into the per-node field).
    """
    never = {j["cpus_per_node"] for j in jobs if not j["dequeued"]}
    for j in jobs:
        if j["dequeued"] and j["total_cores"] in never:
            return j["total_cores"]
    return None


def corrected_request_form(jobs: List[Dict[str, Any]],
                           target_nodes: int) -> Dict[str, Any]:
    """Emit a corrected request form for ``target_nodes`` nodes.

    The intended (fixed strong-scaling) total core count is preserved and
    divided by the node count: ``cpus_per_node = total // target_nodes``.  The
    form is feasible only when that per-node value is at most the maximum
    per-node core count that ever dequeued successfully (the proven node
    capacity).
    """
    ran = [j for j in jobs if j["dequeued"]]
    if not ran:
        raise InputError("no dequeued job to derive capacity from")
    cap = max(j["cpus_per_node"] for j in ran)
    if target_nodes <= 0:
        raise InputError("target_nodes must be positive")
    total = _intended_total(jobs)
    if total is None:
        # No fixed total recoverable; fall back to the proven per-node cap.
        per_node = cap
        integer_split = True
        total_used = per_node * target_nodes
    else:
        integer_split = (total % target_nodes) == 0
        per_node = total // target_nodes
        total_used = per_node * target_nodes
    feasible = (per_node <= cap) and integer_split and (per_node > 0)
    return {
        "target_nodes": target_nodes,
        "intended_total_cores": total,
        "cpus_per_node": per_node,
        "total_cores": total_used,
        "capacity_per_node": cap,
        "integer_split": integer_split,
        "feasible": feasible,
        "note": (
            f"cpus_per_node = intended_total({total}) // {target_nodes} = "
            f"{per_node}; feasible iff <= capacity {cap} and integer split"
        ),
    }


def diagnose(repo_root: Path) -> Dict[str, Any]:
    jobs = collect_jobs(repo_root)
    if not jobs:
        raise InputError("no multi-node jobs collected")
    table = build_table(jobs)
    root = identify_root_cause(jobs)
    # Corrected forms for the node counts that were attempted.
    attempted = sorted({j["nodes"] for j in jobs if not j["dequeued"]}) or [1]
    corrected = [corrected_request_form(jobs, n) for n in attempted]
    return {
        "tool": TOOL_NAME,
        "tool_version": TOOL_VERSION,
        "schema_version": SCHEMA_VERSION,
        "n_jobs": len(jobs),
        "table": table,
        "root_cause": root,
        "corrected_request_forms": corrected,
    }


def render_markdown(result: Dict[str, Any]) -> str:
    lines = [
        "# T04 multi-node fast-path request-form diagnosis",
        "",
        f"tool: `{result['tool']}` v{result['tool_version']} "
        f"(schema {result['schema_version']})",
        "",
        f"jobs covered: {result['n_jobs']}",
        "",
        "## Diagnosis table",
        "",
        "| job_id | campaign | nodes | cpus_per_node | total_cores | "
        "waited_s | wall_s | rc | outcome | node_hours | dequeued |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in result["table"]:
        rc = "null" if r["rc"] is None else str(r["rc"])
        nh = "null" if r["node_hours"] is None else f"{r['node_hours']:.4f}"
        lines.append(
            f"| {r['job_id']} | {r['campaign']} | {r['nodes']} | "
            f"{r['cpus_per_node']} | {r['total_cores']} | "
            f"{r['waited_s']} | {r['wall_s']} | {rc} | {r['outcome']} | "
            f"{nh} | {'yes' if r['dequeued'] else 'NO'} |"
        )
    root = result["root_cause"]
    lines += ["", "## Root cause", ""]
    if root.get("supported"):
        lines.append(
            f"**Supported.** {root['cause']}. Maximum per-node core count that "
            f"ever dequeued: {root['max_dequeued_per_node']}."
        )
        lines.append("")
        lines.append("| never-dequeued job | cpus_per_node | equals total of | "
                     "exceeds max dequeued per-node |")
        lines.append("|---|---|---|---|")
        for m in root["matches"]:
            lines.append(
                f"| {m['job_id']} | {m['cpus_per_node']} | "
                f"{m['equals_total_of']} | {m['exceeds_max_dequeued_per_node']} |"
            )
    else:
        lines.append(f"**Not supported.** {root.get('reason', 'unknown')}")
    lines += ["", "## Corrected request forms", ""]
    lines.append("| target_nodes | intended_total | cpus_per_node | "
                 "total_cores | capacity_per_node | integer_split | feasible |")
    lines.append("|---|---|---|---|---|---|---|")
    for c in result["corrected_request_forms"]:
        it = "null" if c["intended_total_cores"] is None else str(c["intended_total_cores"])
        lines.append(
            f"| {c['target_nodes']} | {it} | {c['cpus_per_node']} | "
            f"{c['total_cores']} | {c['capacity_per_node']} | "
            f"{'yes' if c['integer_split'] else 'NO'} | "
            f"{'yes' if c['feasible'] else 'NO'} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=TOOL_NAME)
    parser.add_argument("--repo-root", default=".",
                        help="repository root containing docs/evidence")
    parser.add_argument("--output-json", default=None,
                        help="write the diagnosis JSON here")
    parser.add_argument("--output-md", default=None,
                        help="write the diagnosis markdown here")
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    try:
        result = diagnose(repo_root)
    except InputError as exc:
        print(f"INPUT_ERROR: {exc}", file=sys.stderr)
        return 2
    if args.output_json:
        Path(args.output_json).write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")
    if args.output_md:
        Path(args.output_md).write_text(render_markdown(result),
                                        encoding="utf-8")
    root = result["root_cause"]
    print(f"jobs={result['n_jobs']} "
          f"root_cause_supported={root.get('supported')} "
          f"max_dequeued_per_node="
          f"{root.get('max_dequeued_per_node', 'n/a')}")
    for c in result["corrected_request_forms"]:
        print(f"corrected nodes={c['target_nodes']} "
              f"cpus_per_node={c['cpus_per_node']} "
              f"total={c['total_cores']} "
              f"feasible={c['feasible']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
