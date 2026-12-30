#!/usr/bin/env python3
"""Non-pinned retest execution and fail-closed evidence gate for SITE_ADAPT T14.

The tool has four small, dependency-free responsibilities:

* ``run`` executes an injected in-job command without selecting a node and writes a
  receipt with generic node-class metadata, wall time, return code and output hashes.
* ``check`` validates historical or new HYB retest metrics: execution metadata,
  complete counted rounds, the three-column ledger and its closing identity.
* ``audit-mutations`` applies predeclared semantic mutations to a real metrics file
  and proves that the gate rejects each one.
* ``template`` emits the ledger/evidence contract without synthetic result data.

All node labels are generic.  The tool never submits or pins a job; scheduling remains
the caller's responsibility.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterable

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from siteadapt_node_class import (  # noqa: E402
    DEFAULT_THRESHOLD_KB,
    GENERIC_CLASSES,
    classify_node,
    node_class_record,
)

SCHEMA_VERSION = "siteadapt-retest-gate/1"
MIN_REMOTE_AFFINITY = 64
NODE_SELECTION_FLAGS = {
    "--node",
    "--nodes",
    "--nodelist",
    "--host",
    "--hostname",
    "--partition",
    "--nl",
    "--exclude",
    "-N",
    "--nn",
    "--rpn",
}

LEDGER_DEFINITION = {
    "units": {
        "allocated_domain_s": "domain-seconds",
        "busy_domain_s": "domain-seconds",
        "t_serial_list_s": "domain-seconds on one domain",
        "waste_domain_s": "domain-seconds",
        "utilisation": "ratio",
        "effective_efficiency": "ratio",
        "waste_pct_of_allocated": "percent",
    },
    "formulas": {
        "allocated_domain_s": "n_domains * wall_s",
        "busy_domain_s": "sum(item_cpu_s) / cores_per_domain",
        "utilisation": "busy_domain_s / allocated_domain_s",
        "speedup_vs_single_domain": "t_serial_list_s / wall_s",
        "effective_efficiency": "speedup_vs_single_domain / n_domains",
        "waste_domain_s": "allocated_domain_s - t_serial_list_s",
        "waste_pct_of_allocated": "100 * waste_domain_s / allocated_domain_s",
        "waste_closure": "waste_domain_s = idle + interference - baseline_slack",
    },
    "counting_rule": "Only complete, non-truncated rounds with n_done == n_items and n_not_run == 0 count; n_ok is reported separately.",
    "execution_rule": "The in-job command must not contain node-selection flags.",
}

# field -> (absolute tolerance, unit).  Tolerances cover the stored rounding only.
AGGREGATE_TOLERANCES = {
    "utilisation": (1e-3, "ratio"),
    "effective_efficiency": (1e-3, "ratio"),
    "waste_pct_of_allocated": (1e-2, "percent"),
    "waste_domain_s": (0.15, "domain_s"),
    "wall_s": (1e-2, "s"),
    "idle_slot_fraction": (1e-3, "ratio"),
}


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _parse_utc(value: Any) -> dt.datetime:
    if not isinstance(value, str):
        raise ValueError("timestamp must be a string")
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous JSON objects instead of applying last-key-wins."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    """Reject NaN and infinities, which are not JSON numbers."""
    raise ValueError(f"non-finite JSON constant: {value}")


def _load_json_strict(path: str | Path) -> Any:
    return json.loads(
        Path(path).read_text(encoding="utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_json_constant,
    )


def _invalid_json_result(source: str, exc: Exception) -> dict[str, Any]:
    return {
        "source": source,
        "passed": False,
        "findings": [
            _finding(
                "ERROR",
                "invalid_json",
                "$",
                f"strict JSON parse failed: {type(exc).__name__}: {exc}",
            )
        ],
        "max_errors": {},
    }


def _command_hash(argv: list[str]) -> str:
    payload = json.dumps(argv, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return _sha256_bytes(payload)


def _node_selection_flags(argv: list[str]) -> list[str]:
    """Return scheduler node-selection tokens, including common attached forms."""
    bad: list[str] = []
    for token in argv:
        if token in NODE_SELECTION_FLAGS:
            bad.append(token)
        elif token.startswith("--") and "=" in token:
            flag = token.split("=", 1)[0]
            if flag in NODE_SELECTION_FLAGS:
                bad.append(token)
        elif token.startswith("-N") and len(token) > 2:
            # Scheduler short options accept attached values, e.g. -N2 or -N=2.
            bad.append(token)
    return sorted(set(bad))


def _display_path(path: str | Path) -> str:
    p = Path(path)
    try:
        return p.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except (ValueError, OSError):
        return p.name


def _atomic_write_json(path: str | Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)


def _finding(severity: str, code: str, path: str, message: str) -> dict[str, str]:
    return {"severity": severity, "code": code, "path": path, "message": message}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def _require_number(
    findings: list[dict[str, str]], obj: dict[str, Any], key: str, path: str,
    *, minimum: float | None = None, strictly_positive: bool = False,
) -> float | None:
    if key not in obj:
        findings.append(_finding("ERROR", "missing_field", f"{path}.{key}", "required field is missing"))
        return None
    value = _number(obj.get(key))
    if value is None:
        findings.append(_finding("ERROR", "invalid_number", f"{path}.{key}", "field must be a finite number"))
        return None
    if strictly_positive and value <= 0:
        findings.append(_finding("ERROR", "nonpositive_number", f"{path}.{key}", "field must be positive"))
    if minimum is not None and value < minimum:
        findings.append(_finding("ERROR", "below_minimum", f"{path}.{key}", f"field must be >= {minimum}"))
    return value


def _require_int(
    findings: list[dict[str, str]], obj: dict[str, Any], key: str, path: str,
    *, minimum: int | None = None, strictly_positive: bool = False,
) -> int | None:
    """Require an actual JSON integer, rejecting booleans and fractional numbers."""
    if key not in obj:
        findings.append(_finding("ERROR", "missing_field", f"{path}.{key}", "required field is missing"))
        return None
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        findings.append(_finding("ERROR", "invalid_integer", f"{path}.{key}", "field must be an integer"))
        return None
    if strictly_positive and value <= 0:
        findings.append(_finding("ERROR", "nonpositive_number", f"{path}.{key}", "field must be positive"))
    if minimum is not None and value < minimum:
        findings.append(_finding("ERROR", "below_minimum", f"{path}.{key}", f"field must be >= {minimum}"))
    return value


def _check_close(
    findings: list[dict[str, str]], path: str, stored: Any, expected: float,
    tolerance: float, code: str, unit: str,
) -> float | None:
    value = _number(stored)
    if value is None:
        findings.append(_finding("ERROR", "invalid_number", path, "field must be a finite number"))
        return None
    error = abs(value - expected)
    if error > tolerance * (1.0 + 1e-12) + 1e-12:
        findings.append(
            _finding(
                "ERROR", code, path,
                f"stored={value:.12g}, recomputed={expected:.12g}, abs_error={error:.6g} {unit}",
            )
        )
    return error


def _set_path(obj: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    cur: Any = obj
    for key in path[:-1]:
        cur = cur[key]
    cur[path[-1]] = value


def _delete_path(obj: dict[str, Any], path: tuple[str, ...]) -> None:
    cur: Any = obj
    for key in path[:-1]:
        cur = cur[key]
    del cur[path[-1]]


def _mutation(name: str, path: tuple[str, ...], value: Any, *, delete: bool = False) -> dict[str, Any]:
    if delete:
        fn: Callable[[dict[str, Any]], None] = lambda d, p=path: _delete_path(d, p)
    else:
        fn = lambda d, p=path, v=value: _set_path(d, p, v)
    return {"name": name, "apply": fn}


MUTATIONS: list[dict[str, Any]] = [
    _mutation("nonzero_rc", ("rc",), 1),
    _mutation("negative_waited", ("waited_s",), -1.0),
    _mutation("zero_wall", ("wall_s",), 0.0),
    _mutation("unknown_batch", ("batch",), "unknown"),
    _mutation("zero_memtotal", ("node_meminfo_total_gb",), 0.0),
    _mutation("low_affinity", ("node", "affinity"), 32),
    _mutation("empty_counted_rounds", ("counted_rounds",), []),
    _mutation("truncated_round", ("counted_rounds", 0, "budget_truncated"), True),
    _mutation("incomplete_done", ("counted_rounds", 0, "n_done"), 0),
    _mutation("ok_above_items", ("counted_rounds", 0, "n_ok"), 10**9),
    _mutation("ledger_count_mismatch", ("ledger_counted", "n_rounds_counted"), 99),
    _mutation("utilisation_tamper", ("counted_rounds", 0, "utilisation"), 0.5),
    _mutation("effective_efficiency_tamper", ("counted_rounds", 0, "effective_efficiency"), 0.5),
    _mutation("waste_tamper", ("counted_rounds", 0, "waste_domain_s"), 1.0),
    _mutation(
        "closure_tamper", ("counted_rounds", 0, "waste_components_domain_s", "idle"), 1.0
    ),
    _mutation("missing_batch", ("batch",), None, delete=True),
    _mutation("missing_waited", ("waited_s",), None, delete=True),
    _mutation("missing_rc", ("rc",), None, delete=True),
    _mutation("batch_mem_mismatch", ("batch",), "slow"),
    _mutation("aggregate_mean_tamper", ("ledger_counted", "utilisation", "mean"), 0.5),
]


def validate_metrics(data: Any, source: str = "<memory>") -> dict[str, Any]:
    """Validate one HYB retest metrics file and recompute its three-column ledger."""
    findings: list[dict[str, str]] = []
    max_errors: dict[str, float] = {}
    if not isinstance(data, dict):
        return {
            "source": source,
            "passed": False,
            "findings": [_finding("ERROR", "invalid_root", "$", "metrics root must be an object")],
            "max_errors": max_errors,
        }

    for key in ("generated_utc", "batch_detected_utc"):
        if key not in data:
            findings.append(_finding("ERROR", "missing_field", f"$.{key}", "required field is missing"))
        else:
            try:
                _parse_utc(data[key])
            except (ValueError, TypeError):
                findings.append(_finding("ERROR", "invalid_timestamp", f"$.{key}", "field must be an ISO-8601 UTC timestamp"))

    if not isinstance(data.get("job"), str) or not data["job"].strip():
        findings.append(_finding("ERROR", "invalid_job", "$.job", "job identifier must be a non-empty string"))

    batch = data.get("batch")
    if batch not in GENERIC_CLASSES:
        findings.append(_finding("ERROR", "invalid_batch", "$.batch", "batch must be 'fast' or 'slow'"))

    mem_gb = _require_number(
        findings, data, "node_meminfo_total_gb", "$", strictly_positive=True
    )
    if mem_gb is not None and batch in GENERIC_CLASSES:
        # Historical evidence records MemTotal in GiB, rounded to the nearest GiB.
        expected_batch = classify_node(int(round(mem_gb * 1024 * 1024)))
        if expected_batch != batch:
            findings.append(
                _finding(
                    "ERROR", "batch_mem_mismatch", "$.batch",
                    f"batch={batch!r} but MemTotal={mem_gb:g} GiB implies {expected_batch!r}",
                )
            )

    waited = _require_number(findings, data, "waited_s", "$", minimum=0.0)
    wall = _require_number(findings, data, "wall_s", "$", strictly_positive=True)
    rc = _require_number(findings, data, "rc", "$", minimum=0.0)
    if rc is not None and rc != 0:
        findings.append(_finding("ERROR", "nonzero_rc", "$.rc", "retest evidence requires rc=0"))
    if waited is not None and wall is not None and wall < waited:
        findings.append(
            _finding("ERROR", "wall_below_wait", "$.wall_s", "wall_s must include waited_s")
        )

    node = data.get("node")
    if not isinstance(node, dict):
        findings.append(_finding("ERROR", "invalid_node", "$.node", "node metadata must be an object"))
        node = {}
    n_domains = _require_int(findings, node, "n_domains", "$.node", strictly_positive=True)
    _require_int(findings, node, "cores_per_domain", "$.node", strictly_positive=True)
    _require_int(findings, node, "slots_per_domain", "$.node", strictly_positive=True)
    _require_int(findings, node, "threads_per_item", "$.node", strictly_positive=True)
    _require_int(findings, node, "affinity", "$.node", minimum=MIN_REMOTE_AFFINITY)

    counted = data.get("counted_rounds")
    if not isinstance(counted, list) or not counted:
        findings.append(_finding("ERROR", "no_counted_rounds", "$.counted_rounds", "at least one complete counted round is required"))
        counted = []
    ledger_counted = data.get("ledger_counted")
    if not isinstance(ledger_counted, dict):
        findings.append(_finding("ERROR", "invalid_ledger", "$.ledger_counted", "ledger_counted must be an object"))
        ledger_counted = {}

    n_counted = _require_int(
        findings, ledger_counted, "n_rounds_counted", "$.ledger_counted", strictly_positive=True
    )
    if n_counted is not None and n_counted != len(counted):
        findings.append(
            _finding(
                "ERROR", "ledger_count_mismatch", "$.ledger_counted.n_rounds_counted",
                f"stored={n_counted:g}, counted_rounds={len(counted)}",
            )
        )

    all_rounds = data.get("rounds")
    if not isinstance(all_rounds, list) or not all_rounds:
        findings.append(_finding("ERROR", "invalid_rounds", "$.rounds", "rounds must be a non-empty list"))
        all_rounds = []
    rounds_by_id: dict[int, dict[str, Any]] = {}
    for idx, rec in enumerate(all_rounds):
        path = f"$.rounds[{idx}]"
        if not isinstance(rec, dict):
            findings.append(_finding("ERROR", "invalid_round", path, "round must be an object"))
            continue
        rid = rec.get("round")
        if type(rid) is not int or rid <= 0:
            findings.append(_finding("ERROR", "invalid_round_id", f"{path}.round", "round id must be a positive integer"))
            continue
        if rid in rounds_by_id:
            findings.append(_finding("ERROR", "duplicate_round_id", f"{path}.round", "round id must be unique"))
            continue
        rounds_by_id[rid] = rec

    seen_round_ids: set[int] = set()
    for idx, rec in enumerate(counted):
        path = f"$.counted_rounds[{idx}]"
        if not isinstance(rec, dict):
            findings.append(_finding("ERROR", "invalid_round", path, "round must be an object"))
            continue
        rid = rec.get("round")
        if type(rid) is not int or rid <= 0 or rid in seen_round_ids:
            findings.append(_finding("ERROR", "invalid_round_id", f"{path}.round", "round id must be a unique positive integer"))
        else:
            seen_round_ids.add(rid)
        if type(rid) is int:
            source_round = rounds_by_id.get(rid)
            if source_round is None:
                findings.append(_finding("ERROR", "counted_round_not_in_rounds", path, "counted round is absent from rounds"))
            elif rec != source_round:
                findings.append(_finding("ERROR", "counted_round_mismatch", path, "counted round must exactly match its rounds entry"))

        n_items = _require_int(findings, rec, "n_items", path, strictly_positive=True)
        n_done = _require_int(findings, rec, "n_done", path, minimum=0)
        n_ok = _require_int(findings, rec, "n_ok", path, minimum=0)
        n_not_run = _require_int(findings, rec, "n_not_run", path, minimum=0)
        if n_items is not None and n_done is not None and n_done != n_items:
            findings.append(_finding("ERROR", "incomplete_round", f"{path}.n_done", "n_done must equal n_items"))
        if n_items is not None and n_ok is not None:
            if n_ok > n_items:
                findings.append(_finding("ERROR", "invalid_ok_count", f"{path}.n_ok", "n_ok must not exceed n_items"))
            elif n_ok < n_items:
                findings.append(_finding(
                    "WARNING", "items_not_ok", f"{path}.n_ok",
                    f"{int(n_items - n_ok)} item(s) executed but failed their internal check; "
                    "execution/ledger gate passes, correctness acceptance remains separate",
                ))
        if n_not_run is not None and n_not_run != 0:
            findings.append(_finding("ERROR", "items_not_run", f"{path}.n_not_run", "n_not_run must be zero"))
        if rec.get("budget_truncated") is not False:
            findings.append(_finding("ERROR", "truncated_round", f"{path}.budget_truncated", "budget_truncated must be false"))
        if rec.get("classes_without_baseline") != []:
            findings.append(_finding("ERROR", "missing_baseline", f"{path}.classes_without_baseline", "every class needs a single-domain baseline"))

        rwall = _require_number(findings, rec, "wall_s", path, strictly_positive=True)
        alloc = _require_number(findings, rec, "allocated_domain_s", path, strictly_positive=True)
        busy = _require_number(findings, rec, "busy_domain_s", path, minimum=0.0)
        t_serial = _require_number(findings, rec, "t_serial_list_s", path, minimum=0.0)
        waste = _require_number(findings, rec, "waste_domain_s", path, minimum=0.0)
        util = _require_number(findings, rec, "utilisation", path, minimum=0.0)
        eff = _require_number(findings, rec, "effective_efficiency", path, minimum=0.0)
        waste_pct = _require_number(findings, rec, "waste_pct_of_allocated", path, minimum=0.0)

        if util is not None and util > 1.0 + 1e-3:
            findings.append(_finding("ERROR", "utilisation_range", f"{path}.utilisation", "utilisation must be <= 1"))
        if eff is not None and eff > 1.0 + 1e-3:
            findings.append(_finding("ERROR", "efficiency_range", f"{path}.effective_efficiency", "effective efficiency must be <= 1"))

        if n_domains is not None and rwall is not None and alloc is not None:
            err = _check_close(findings, f"{path}.allocated_domain_s", alloc, n_domains * rwall, 0.15, "allocated_mismatch", "domain_s")
            if err is not None:
                max_errors["allocated_domain_s"] = max(max_errors.get("allocated_domain_s", 0.0), err)
        if alloc and busy is not None and util is not None:
            err = _check_close(findings, f"{path}.utilisation", util, busy / alloc, 1e-3, "utilisation_mismatch", "ratio")
            if err is not None:
                max_errors["utilisation"] = max(max_errors.get("utilisation", 0.0), err)
        if rwall and t_serial is not None and n_domains and eff is not None:
            expected_eff = (t_serial / rwall) / n_domains
            err = _check_close(findings, f"{path}.effective_efficiency", eff, expected_eff, 1e-3, "efficiency_mismatch", "ratio")
            if err is not None:
                max_errors["effective_efficiency"] = max(max_errors.get("effective_efficiency", 0.0), err)
        if alloc is not None and t_serial is not None and waste is not None:
            err = _check_close(findings, f"{path}.waste_domain_s", waste, alloc - t_serial, 0.15, "waste_mismatch", "domain_s")
            if err is not None:
                max_errors["waste_domain_s"] = max(max_errors.get("waste_domain_s", 0.0), err)
        if alloc and waste is not None and waste_pct is not None:
            err = _check_close(findings, f"{path}.waste_pct_of_allocated", waste_pct, 100.0 * waste / alloc, 1e-2, "waste_pct_mismatch", "percent")
            if err is not None:
                max_errors["waste_pct_of_allocated"] = max(max_errors.get("waste_pct_of_allocated", 0.0), err)

        comps = rec.get("waste_components_domain_s")
        if not isinstance(comps, dict):
            findings.append(_finding("ERROR", "invalid_components", f"{path}.waste_components_domain_s", "components must be an object"))
            comps = {}
        idle = _require_number(findings, comps, "idle", f"{path}.waste_components_domain_s", minimum=0.0)
        interference = _require_number(findings, comps, "interference", f"{path}.waste_components_domain_s", minimum=0.0)
        slack = _require_number(findings, comps, "baseline_slack", f"{path}.waste_components_domain_s", minimum=0.0)
        if None not in (idle, interference, slack) and waste is not None:
            expected_waste = float(idle) + float(interference) - float(slack)
            err = _check_close(findings, f"{path}.waste_domain_s", waste, expected_waste, 0.15, "waste_closure", "domain_s")
            if err is not None:
                max_errors["waste_closure"] = max(max_errors.get("waste_closure", 0.0), err)

    for field, (tol, unit) in AGGREGATE_TOLERANCES.items():
        vals = [_number(r.get(field)) for r in counted if isinstance(r, dict)]
        vals = [v for v in vals if v is not None]
        agg = ledger_counted.get(field)
        if not vals:
            findings.append(_finding("ERROR", "missing_aggregate_values", f"$.ledger_counted.{field}", "no finite round values"))
            continue
        if not isinstance(agg, dict):
            findings.append(_finding("ERROR", "invalid_aggregate", f"$.ledger_counted.{field}", "aggregate must be an object"))
            continue
        expected = {"mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals), "n": len(vals)}
        for stat, exp in expected.items():
            if stat == "n":
                got = agg.get(stat)
                if type(got) is not int or got != exp:
                    findings.append(_finding("ERROR", "aggregate_count_mismatch", f"$.ledger_counted.{field}.n", f"stored={agg.get(stat)!r}, recomputed={exp}"))
            else:
                err = _check_close(findings, f"$.ledger_counted.{field}.{stat}", agg.get(stat), float(exp), tol, "aggregate_mismatch", unit)
                if err is not None:
                    key = f"aggregate_{field}_{stat}"
                    max_errors[key] = max(max_errors.get(key, 0.0), err)

    repro = data.get("reproducibility_across_rounds")
    if not isinstance(repro, dict):
        findings.append(_finding("ERROR", "invalid_reproducibility", "$.reproducibility_across_rounds", "reproducibility evidence must be an object"))
    else:
        n_compared = _require_int(
            findings, repro, "n_items_compared",
            "$.reproducibility_across_rounds", minimum=0,
        )
        rel = _require_number(
            findings, repro, "max_rel_diff_fx_last",
            "$.reproducibility_across_rounds", minimum=0.0,
        )
        if n_compared is not None:
            if len(counted) >= 2 and n_compared == 0:
                findings.append(_finding(
                    "ERROR", "reproducibility_no_comparisons",
                    "$.reproducibility_across_rounds.n_items_compared",
                    "repeated retest rounds must compare at least one shared item",
                ))
            elif len(counted) == 1 and n_compared != 0:
                findings.append(_finding(
                    "ERROR", "single_round_reproducibility",
                    "$.reproducibility_across_rounds.n_items_compared",
                    "a single round cannot provide cross-round comparisons",
                ))
            round_item_counts = [
                r.get("n_items") for r in counted
                if isinstance(r, dict)
                and type(r.get("n_items")) is int
                and r.get("n_items") > 0
            ]
            if (
                counted
                and len(round_item_counts) == len(counted)
                and n_compared > min(round_item_counts)
            ):
                findings.append(_finding(
                    "ERROR", "reproducibility_count_exceeds_items",
                    "$.reproducibility_across_rounds.n_items_compared",
                    "compared items cannot exceed the smallest counted round",
                ))
            if n_compared == 0 and rel is not None and rel != 0.0:
                findings.append(_finding(
                    "ERROR", "reproducibility_diff_without_comparisons",
                    "$.reproducibility_across_rounds.max_rel_diff_fx_last",
                    "zero comparisons require a zero maximum relative difference",
                ))
        if rel is not None and rel > 1e-8:
            findings.append(_finding("ERROR", "reproducibility", "$.reproducibility_across_rounds.max_rel_diff_fx_last", "cross-round drag reproducibility must be <= 1e-8"))

    errors = [f for f in findings if f["severity"] == "ERROR"]
    return {
        "source": source,
        "passed": not errors,
        "n_counted_rounds": len(counted),
        "max_errors": max_errors,
        "findings": findings,
    }


def validate_receipt(receipt: Any, receipt_dir: str | Path | None = None) -> dict[str, Any]:
    """Validate a receipt produced by :func:`run_command`."""
    findings: list[dict[str, str]] = []
    if not isinstance(receipt, dict):
        return {"passed": False, "findings": [_finding("ERROR", "invalid_root", "$", "receipt root must be an object")]}
    if receipt.get("schema_version") != SCHEMA_VERSION:
        findings.append(_finding("ERROR", "schema_version", "$.schema_version", "unsupported or missing schema version"))
    if receipt.get("execution_mode") != "in_job_non_pinned":
        findings.append(_finding("ERROR", "execution_mode", "$.execution_mode", "execution_mode must be in_job_non_pinned"))
    batch = receipt.get("node_class")
    if batch not in GENERIC_CLASSES:
        findings.append(_finding("ERROR", "invalid_node_class", "$.node_class", "node_class must be 'fast' or 'slow'"))
    mem_kb = _require_number(findings, receipt, "mem_total_kb", "$", strictly_positive=True)
    if mem_kb is not None and batch in GENERIC_CLASSES:
        expected = classify_node(int(mem_kb))
        if expected != batch:
            findings.append(_finding("ERROR", "node_class_mismatch", "$.node_class", f"MemTotal implies {expected!r}"))
    _require_number(findings, receipt, "affinity_cpus", "$", strictly_positive=True)
    wall = _require_number(findings, receipt, "wall_s", "$", strictly_positive=True)
    rc = _require_number(findings, receipt, "rc", "$", minimum=0.0)
    if rc is not None and rc != 0:
        findings.append(_finding("ERROR", "nonzero_rc", "$.rc", "receipt requires rc=0"))
    if receipt.get("timed_out") is not False:
        findings.append(_finding("ERROR", "timed_out", "$.timed_out", "timed_out must be false"))

    cleanup = receipt.get("descendant_cleanup")
    if cleanup is not None:
        if not isinstance(cleanup, dict):
            findings.append(_finding("ERROR", "invalid_descendant_cleanup", "$.descendant_cleanup", "descendant cleanup metadata must be an object"))
        else:
            enabled = cleanup.get("subreaper_enabled")
            if type(enabled) is not bool:
                findings.append(_finding("ERROR", "invalid_subreaper_flag", "$.descendant_cleanup.subreaper_enabled", "subreaper_enabled must be boolean"))
            remaining = cleanup.get("remaining_new_children")
            if enabled is True:
                if not isinstance(remaining, list) or any(type(pid) is not int or pid <= 0 for pid in remaining):
                    findings.append(_finding("ERROR", "invalid_remaining_children", "$.descendant_cleanup.remaining_new_children", "remaining_new_children must be a list of positive integer pids"))
                elif remaining:
                    findings.append(_finding("ERROR", "descendant_cleanup_incomplete", "$.descendant_cleanup.remaining_new_children", "new descendant processes remain after cleanup"))
            elif enabled is False and remaining is not None:
                findings.append(_finding("ERROR", "unexpected_remaining_children", "$.descendant_cleanup.remaining_new_children", "disabled subreaper requires null remaining_new_children"))

    argv = receipt.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) and x for x in argv):
        findings.append(_finding("ERROR", "invalid_argv", "$.argv", "argv must be a non-empty string list"))
        argv = []
    else:
        bad = _node_selection_flags(argv)
        if bad:
            findings.append(_finding("ERROR", "node_selection_flag", "$.argv", f"node-selection flags are forbidden: {bad}"))
        expected_hash = _command_hash(argv)
        if receipt.get("command_sha256") != expected_hash:
            findings.append(_finding("ERROR", "command_hash_mismatch", "$.command_sha256", "argv hash does not match command_sha256"))

    try:
        started = _parse_utc(receipt.get("started_utc"))
        finished = _parse_utc(receipt.get("finished_utc"))
        span = (finished - started).total_seconds()
        if span < 0:
            findings.append(_finding("ERROR", "timestamp_order", "$.finished_utc", "finished_utc precedes started_utc"))
        elif wall is not None and abs(span - wall) > 0.1:
            findings.append(_finding("ERROR", "wall_timestamp_mismatch", "$.wall_s", f"timestamp span={span:.6f}s, wall_s={wall:.6f}s"))
    except (ValueError, TypeError):
        findings.append(_finding("ERROR", "invalid_timestamp", "$.started_utc", "start/finish timestamps must be ISO-8601 UTC"))

    if receipt_dir is not None:
        root = Path(receipt_dir)
        for stream in ("stdout", "stderr"):
            meta = receipt.get(stream)
            if not isinstance(meta, dict):
                findings.append(_finding("ERROR", "invalid_stream_meta", f"$.{stream}", "stream metadata must be an object"))
                continue
            name = meta.get("file")
            if not isinstance(name, str) or Path(name).name != name:
                findings.append(_finding("ERROR", "invalid_stream_name", f"$.{stream}.file", "stream file must be a basename"))
                continue
            p = root / name
            if not p.is_file():
                findings.append(_finding("ERROR", "missing_stream_file", f"$.{stream}.file", "captured stream file is missing"))
                continue
            raw = p.read_bytes()
            if meta.get("bytes") != len(raw):
                findings.append(_finding("ERROR", "stream_size_mismatch", f"$.{stream}.bytes", "captured stream size does not match receipt"))
            if meta.get("sha256") != _sha256_bytes(raw):
                findings.append(_finding("ERROR", "stream_hash_mismatch", f"$.{stream}.sha256", "captured stream hash does not match receipt"))

    errors = [f for f in findings if f["severity"] == "ERROR"]
    return {"passed": not errors, "findings": findings}


_PR_SET_CHILD_SUBREAPER = 36
_PR_GET_CHILD_SUBREAPER = 37


@contextmanager
def _child_subreaper():
    """Temporarily adopt orphaned descendants on Linux."""
    if os.name != "posix" or not Path("/proc/self/task").is_dir():
        yield False
        return
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        prctl = libc.prctl
    except AttributeError:
        yield False
        return
    prctl.restype = ctypes.c_int
    previous = ctypes.c_int()
    if prctl(_PR_GET_CHILD_SUBREAPER, ctypes.byref(previous), 0, 0, 0) != 0:
        yield False
        return
    if prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        yield False
        return
    try:
        yield True
    finally:
        prctl(_PR_SET_CHILD_SUBREAPER, previous.value, 0, 0, 0)


def _child_pids() -> set[int]:
    """Return direct children of every thread in this process."""
    root = Path("/proc/%d/task" % os.getpid())
    try:
        tasks = list(root.iterdir())
    except OSError:
        return set()
    children: set[int] = set()
    for task in tasks:
        try:
            values = (task / "children").read_text(encoding="utf-8").split()
        except OSError:
            continue
        for value in values:
            try:
                children.add(int(value))
            except ValueError:
                continue
    return children


def _terminate_child_processes(protected_pids: set[int], timeout_s: float = 0.5) -> set[int]:
    """Kill and reap newly adopted descendants without unbounded waiting."""
    deadline = time.monotonic() + timeout_s
    while True:
        children = _child_pids() - protected_pids
        if not children:
            return set()
        for pid in children:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        for pid in children:
            try:
                os.waitpid(pid, os.WNOHANG)
            except (ChildProcessError, OSError):
                pass
        if time.monotonic() >= deadline:
            return _child_pids() - protected_pids
        time.sleep(0.01)


def run_command(argv: list[str], out_dir: str | Path, timeout: float | None = None) -> tuple[dict[str, Any], int]:
    """Execute ``argv`` locally/in-job and write a non-pinned receipt."""
    if not argv or not all(isinstance(x, str) and x for x in argv):
        raise ValueError("argv must be a non-empty list of non-empty strings")
    bad = _node_selection_flags(argv)
    if bad:
        raise ValueError(f"node-selection flags are forbidden: {bad}")
    if timeout is not None:
        timeout_value = _number(timeout)
        if timeout_value is None or timeout_value <= 0:
            raise ValueError("timeout must be a finite positive number")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    node = node_class_record()
    protected_children = _child_pids()
    cleanup = {"subreaper_enabled": False, "remaining_new_children": None}
    started_utc = _utc_now()
    t0 = time.perf_counter()
    timed_out = False
    launch_error: str | None = None
    stdout_path = out / "stdout.txt"
    stderr_path = out / "stderr.txt"

    with _child_subreaper() as subreaper_enabled:
        cleanup["subreaper_enabled"] = subreaper_enabled
        with stdout_path.open("wb") as stdout_fh, stderr_path.open("wb") as stderr_fh:
            try:
                proc = subprocess.Popen(
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout_fh,
                    stderr=stderr_fh,
                    start_new_session=True,
                )
                try:
                    rc = proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        try:
                            proc.wait(timeout=1.0)
                        except subprocess.TimeoutExpired:
                            pass
                    rc = 124
            except OSError as exc:
                launch_error = f"{type(exc).__name__}: {exc}"
                stderr_fh.write((launch_error + "\n").encode("utf-8", errors="replace"))
                stderr_fh.flush()
                rc = 127
        if subreaper_enabled:
            remaining = _terminate_child_processes(protected_children)
            cleanup["remaining_new_children"] = sorted(remaining)
            if remaining and rc == 0:
                rc = 125

    wall_s = time.perf_counter() - t0
    finished_utc = _utc_now()
    stdout_raw = stdout_path.read_bytes()
    stderr_raw = stderr_path.read_bytes()
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "execution_mode": "in_job_non_pinned",
        "argv": argv,
        "command_sha256": _command_hash(argv),
        "node_class": node["node_class"],
        "mem_total_kb": node["mem_total_kb"],
        "mem_total_gb_decimal": node["mem_total_gb_decimal"],
        "threshold_kb": node["threshold_kb"],
        "affinity_cpus": node.get("affinity_cpus", len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 1),
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "wall_s": round(wall_s, 6),
        "rc": int(rc),
        "timed_out": timed_out,
        "descendant_cleanup": cleanup,
        "stdout": {"file": stdout_path.name, "bytes": len(stdout_raw), "sha256": _sha256_bytes(stdout_raw)},
        "stderr": {"file": stderr_path.name, "bytes": len(stderr_raw), "sha256": _sha256_bytes(stderr_raw)},
    }
    if launch_error is not None:
        receipt["launch_error_type"] = launch_error.split(":", 1)[0]
    _atomic_write_json(out / "receipt.json", receipt)
    return receipt, int(rc)


def audit_mutations(data: Any, source: str = "<memory>") -> dict[str, Any]:
    """Run the predeclared mutation audit against a real, passing metrics file."""
    baseline = validate_metrics(data, source)
    if not baseline["passed"]:
        return {
            "source": source,
            "baseline_passed": False,
            "n_mutations": len(MUTATIONS),
            "n_detected": 0,
            "all_detected": False,
            "baseline_findings": baseline["findings"],
            "mutations": [],
        }
    results = []
    for spec in MUTATIONS:
        mutated = copy.deepcopy(data)
        spec["apply"](mutated)
        checked = validate_metrics(mutated, source)
        codes = sorted({f["code"] for f in checked["findings"] if f["severity"] == "ERROR"})
        results.append({"name": spec["name"], "detected": not checked["passed"], "finding_codes": codes})
    n_detected = sum(1 for r in results if r["detected"])
    return {
        "source": source,
        "baseline_passed": True,
        "n_mutations": len(MUTATIONS),
        "n_detected": n_detected,
        "all_detected": n_detected == len(MUTATIONS),
        "mutations": results,
    }


def _write_md(path: str | Path, title: str, lines: Iterable[str]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join([f"# {title}", ""] + list(lines)) + "\n", encoding="utf-8")


def _report_md(report: dict[str, Any]) -> list[str]:
    lines = [
        f"- Passed: `{report['passed']}`",
        f"- Metrics files: `{report['n_metrics']}`",
        f"- Receipts: `{report['n_receipts']}`",
        f"- Error findings: `{sum(1 for f in report['findings'] if f['severity'] == 'ERROR')}`",
        "",
        "## Ledger contract",
        "",
        "```text",
        json.dumps(LEDGER_DEFINITION, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Findings",
        "",
    ]
    if not report["findings"]:
        lines.append("No blocking findings.")
    else:
        lines += ["| severity | code | path | message |", "|---|---|---|---|"]
        for f in report["findings"]:
            msg = f["message"].replace("|", "\\|")
            lines.append(f"| {f['severity']} | {f['code']} | `{f['path']}` | {msg} |")
    return lines


def _template() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "template_only_no_result_data",
        "ledger": LEDGER_DEFINITION,
        "required_execution_fields": [
            "job", "batch", "node_meminfo_total_gb", "waited_s", "wall_s", "rc",
            "node.n_domains", "node.cores_per_domain", "node.affinity",
        ],
        "required_round_fields": [
            "round", "wall_s", "n_items", "n_done", "n_ok", "n_not_run",
            "budget_truncated", "allocated_domain_s", "busy_domain_s",
            "t_serial_list_s", "utilisation", "effective_efficiency",
            "waste_domain_s", "waste_pct_of_allocated", "waste_components_domain_s",
        ],
        "required_aggregate_fields": list(AGGREGATE_TOLERANCES),
        "acceptance": {
            "min_remote_affinity": MIN_REMOTE_AFFINITY,
            "ratio_tolerance": 1e-3,
            "domain_second_tolerance": 0.15,
            "complete_rounds_only": True,
            "node_selection_allowed": False,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="execute an injected in-job command without node selection")
    run_p.add_argument("--out-dir", required=True)
    run_p.add_argument("--timeout", type=float, default=None)
    run_p.add_argument("command_argv", nargs=argparse.REMAINDER)

    check_p = sub.add_parser("check", help="validate metrics files and/or run receipts")
    check_p.add_argument("--metrics", action="append", default=[])
    check_p.add_argument("--receipt", action="append", default=[])
    check_p.add_argument("--out", required=True)
    check_p.add_argument("--md", required=True)

    audit_p = sub.add_parser("audit-mutations", help="prove that predeclared mutations are rejected")
    audit_p.add_argument("--metrics", required=True)
    audit_p.add_argument("--out", required=True)
    audit_p.add_argument("--md", required=True)

    template_p = sub.add_parser("template", help="write the evidence/ledger contract")
    template_p.add_argument("--out", required=True)

    args = parser.parse_args(argv)

    if args.command == "run":
        command_argv = list(args.command_argv)
        if command_argv and command_argv[0] == "--":
            command_argv.pop(0)
        try:
            receipt, rc = run_command(command_argv, args.out_dir, timeout=args.timeout)
        except ValueError as exc:
            print(f"RUN_REJECTED {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"receipt": _display_path(Path(args.out_dir) / "receipt.json"), "rc": rc, "node_class": receipt["node_class"], "wall_s": receipt["wall_s"]}, sort_keys=True))
        return rc

    if args.command == "template":
        _atomic_write_json(args.out, _template())
        print(json.dumps({"template": _display_path(args.out), "result_data": False}, sort_keys=True))
        return 0

    if args.command == "audit-mutations":
        source = _display_path(args.metrics)
        try:
            data = _load_json_strict(args.metrics)
        except (OSError, UnicodeError, ValueError) as exc:
            report = {
                "source": source,
                "baseline_passed": False,
                "n_mutations": len(MUTATIONS),
                "n_detected": 0,
                "all_detected": False,
                "parse_error": f"{type(exc).__name__}: {exc}",
                "mutations": [],
            }
        else:
            report = audit_mutations(data, source)
        report["generated_utc"] = _utc_now()
        _atomic_write_json(args.out, report)
        lines = [
            f"- Baseline passed: `{report['baseline_passed']}`",
            f"- Mutations detected: `{report['n_detected']}/{report['n_mutations']}`",
            f"- All detected: `{report['all_detected']}`",
            "",
            "| mutation | detected | finding codes |",
            "|---|---|---|",
        ]
        for r in report["mutations"]:
            lines.append(f"| {r['name']} | {r['detected']} | {', '.join(r['finding_codes'])} |")
        _write_md(args.md, "T14 retest gate mutation audit", lines)
        print(json.dumps({"out": _display_path(args.out), "n_detected": report["n_detected"], "n_mutations": report["n_mutations"], "all_detected": report["all_detected"]}, sort_keys=True))
        return 0 if report["all_detected"] else 1

    # check
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": _utc_now(),
        "n_metrics": len(args.metrics),
        "n_receipts": len(args.receipt),
        "files": [],
        "findings": [],
        "ledger_definition": LEDGER_DEFINITION,
    }
    for path in args.metrics:
        source = _display_path(path)
        try:
            data = _load_json_strict(path)
        except (OSError, UnicodeError, ValueError) as exc:
            result = _invalid_json_result(source, exc)
        else:
            result = validate_metrics(data, source)
        report["files"].append(result)
        for f in result["findings"]:
            f = dict(f)
            f["source"] = result["source"]
            report["findings"].append(f)
    for path in args.receipt:
        receipt_path = Path(path)
        source = _display_path(path)
        try:
            data = _load_json_strict(receipt_path)
        except (OSError, UnicodeError, ValueError) as exc:
            result = _invalid_json_result(source, exc)
        else:
            result = validate_receipt(data, receipt_path.parent)
            result["source"] = source
        report["files"].append(result)
        for f in result["findings"]:
            f = dict(f)
            f["source"] = result["source"]
            report["findings"].append(f)
    if not args.metrics and not args.receipt:
        report["findings"].append(_finding("ERROR", "no_inputs", "$", "at least one --metrics or --receipt is required"))
    report["passed"] = not any(f["severity"] == "ERROR" for f in report["findings"])
    _atomic_write_json(args.out, report)
    _write_md(args.md, "T14 non-pinned retest evidence check", _report_md(report))
    print(json.dumps({"out": _display_path(args.out), "passed": report["passed"], "n_files": len(report["files"]), "n_errors": sum(1 for f in report["findings"] if f["severity"] == "ERROR")}, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
