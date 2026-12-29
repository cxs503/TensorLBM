#!/usr/bin/env python3
"""X93: audit raw single- and multi-node dispatch evidence without site details.

The builder consumes generic adapter reports, fetched script archives, and an
optional sanitized ledger.  It emits only request/consistency fields and
cryptographic hashes.  The auditor is deliberately fail-closed: malformed or
internally inconsistent evidence is rejected, while valid contrary evidence
(for example, an actual two-node request) changes the conclusion instead of
being rejected.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import statistics
import tarfile
from pathlib import Path
from typing import Any, Iterable

SCHEMA_IN = "x93.dispatch-evidence.v1"
SCHEMA_OUT = "x93.dispatch-audit.v1"
BASE_OVERHEAD_S = 600.0
HASH_RE = re.compile(r"^[0-9a-f]{64}$")
MEM_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)GB$")
WAIT_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*s")


class AuditError(ValueError):
    """Raised when evidence is malformed or internally inconsistent."""


def _fail(message: str) -> None:
    raise AuditError(message)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require_keys(obj: Any, allowed: set[str], required: set[str], where: str) -> None:
    if not isinstance(obj, dict):
        _fail(f"{where} must be an object")
    missing = required - set(obj)
    extra = set(obj) - allowed
    if missing:
        _fail(f"{where} missing keys: {sorted(missing)}")
    if extra:
        _fail(f"{where} has unknown keys: {sorted(extra)}")


def _positive_int(value: Any, where: str) -> int:
    if not _is_int(value) or value <= 0:
        _fail(f"{where} must be a positive integer")
    return value


def _positive_number(value: Any, where: str) -> float:
    if not _is_number(value) or value <= 0:
        _fail(f"{where} must be a positive finite number")
    return float(value)


def _nonnegative_number(value: Any, where: str) -> float:
    if not _is_number(value) or value < 0:
        _fail(f"{where} must be a non-negative finite number")
    return float(value)


def _hash(value: Any, where: str) -> str:
    if not isinstance(value, str) or not HASH_RE.fullmatch(value):
        _fail(f"{where} must be a lowercase SHA-256 hex digest")
    return value


def _close(actual: Any, expected: float, where: str, tol: float = 1.0e-9) -> None:
    if not _is_number(actual) or not math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=tol):
        _fail(f"{where} mismatch: got {actual!r}, expected {expected!r}")


def _memory_gb(value: Any) -> float:
    if not isinstance(value, str):
        _fail("ledger cores/memory representation is unsupported")
    match = MEM_RE.fullmatch(value)
    if not match:
        _fail("ledger memory must use a generic GB value")
    return float(match.group(1))


def _parse_job_sh(text: str) -> dict[str, Any]:
    directives: list[str] = []
    omp_fallback: int | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#DSUB"):
            directives.append(stripped)
        match = re.search(r"OMP_NUM_THREADS=\$\{[A-Za-z_][A-Za-z0-9_]*:-([0-9]+)\}", stripped)
        if match:
            omp_fallback = int(match.group(1))
    keys: list[str] = []
    for directive in directives:
        match = re.match(r"#DSUB\s+-{1,2}([A-Za-z]+)", directive)
        if match:
            keys.append(match.group(1))
    return {
        "sha256": _sha256_bytes(text.encode("utf-8")),
        "submit_directive_count": len(directives),
        "has_node_count_directive": any(key in {"nn", "nodes"} for key in keys),
        "has_resource_directive": any(key in {"R", "r", "cpu", "mem"} for key in keys),
        "omp_fallback": omp_fallback,
    }


def _archive_script(path: Path) -> tuple[str, list[str]]:
    try:
        with tarfile.open(path, "r:*") as archive:
            members = archive.getmembers()
            names = [Path(member.name).name for member in members if member.isfile()]
            scripts = [member for member in members if member.isfile() and Path(member.name).name == "job.sh"]
            if len(scripts) != 1:
                _fail(f"{path.name}: expected exactly one job.sh")
            handle = archive.extractfile(scripts[0])
            if handle is None:
                _fail(f"{path.name}: job.sh is unreadable")
            raw = handle.read(2 * 1024 * 1024 + 1)
            if len(raw) > 2 * 1024 * 1024:
                _fail(f"{path.name}: job.sh exceeds the audit limit")
            text = raw.decode("utf-8")
            return text, names
    except AuditError:
        raise
    except (OSError, tarfile.TarError, UnicodeDecodeError) as exc:
        raise AuditError(f"{path.name}: unreadable archive: {type(exc).__name__}") from exc


def _ledger_claim(row: dict[str, Any]) -> dict[str, Any]:
    cores = row.get("cores")
    if _is_int(cores):
        cores_value: int | float = cores
    elif isinstance(cores, str) and cores.isdigit():
        cores_value = int(cores)
    else:
        _fail("ledger cores must be an integer or integer string")
    return {
        "cores": cores_value,
        "exclusive": row.get("exclusive"),
        "timeout_s": row.get("timeout_s"),
        "waited_s": row.get("waited_s"),
        "rc": row.get("rc"),
        "node_hours": row.get("node_hours"),
    }


def build_evidence(
    report_paths: Iterable[Path],
    fetch_dirs: Iterable[Path],
    ledger_path: Path | None = None,
    expected_node_counts: Iterable[int] = (1, 2, 4),
) -> dict[str, Any]:
    reports = sorted((Path(path) for path in report_paths), key=lambda path: path.name)
    if not reports:
        _fail("at least one adapter report is required")
    report_job_ids: set[str] = set()
    for report_path in reports:
        try:
            preview = json.loads(report_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AuditError(f"{report_path.name}: invalid JSON") from exc
        if not isinstance(preview, dict) or not isinstance(preview.get("job_id"), str) or not preview["job_id"]:
            _fail(f"{report_path.name}: missing job id")
        report_job_ids.add(preview["job_id"])
    archives: dict[str, Path] = {}
    for directory in fetch_dirs:
        for path in Path(directory).glob("*.tar.gz"):
            try:
                with tarfile.open(path, "r:*") as archive:
                    tops = {Path(member.name).parts[0] for member in archive.getmembers() if member.name}
            except (OSError, tarfile.TarError) as exc:
                raise AuditError(f"unreadable fetched archive: {type(exc).__name__}") from exc
            if len(tops) != 1:
                _fail(f"{path.name}: expected one top-level job directory")
            top = next(iter(tops))
            if top in report_job_ids:
                if top in archives:
                    _fail("duplicate fetched archive for one job")
                archives[top] = path

    ledger: dict[str, dict[str, Any]] = {}
    if ledger_path is not None:
        raw = json.loads(Path(ledger_path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("jobs"), list):
            _fail("ledger must contain a jobs list")
        for row in raw["jobs"]:
            if not isinstance(row, dict) or not isinstance(row.get("job_id"), str):
                _fail("ledger job row is malformed")
            if row["job_id"] in ledger:
                _fail("ledger contains duplicate job ids")
            ledger[row["job_id"]] = row

    records: list[dict[str, Any]] = []
    seen_jobs: set[str] = set()
    for index, report_path in enumerate(reports, start=1):
        raw_bytes = report_path.read_bytes()
        try:
            raw = json.loads(raw_bytes)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AuditError(f"{report_path.name}: invalid JSON") from exc
        if not isinstance(raw, dict):
            _fail(f"{report_path.name}: report must be an object")
        job_id = raw.get("job_id")
        request = raw.get("request")
        if not isinstance(job_id, str) or not job_id:
            _fail(f"{report_path.name}: missing job id")
        if job_id in seen_jobs:
            _fail("duplicate job id in reports")
        seen_jobs.add(job_id)
        if not isinstance(request, dict):
            _fail(f"{report_path.name}: missing request object")
        nodes = _positive_int(request.get("nodes"), "request.nodes")
        cpus = _positive_int(request.get("cpu"), "request.cpu")
        timeout_s = _positive_number(request.get("timeout"), "request.timeout")
        exclusive = request.get("x") == "job"
        memory_gb = _memory_gb(str(request.get("mem")))
        error = raw.get("error")
        output = raw.get("output")
        if not isinstance(error, str) or not isinstance(output, str):
            _fail(f"{report_path.name}: error/output must be strings")
        waited_match = WAIT_RE.search(error)
        if not waited_match:
            _fail(f"{report_path.name}: no adapter wait duration")
        waited_s = float(waited_match.group(1))
        error_kind = "adapter_timeout_kill" if "kill" in error else "failed"
        if job_id not in archives:
            _fail(f"{report_path.name}: no fetched script archive")
        archive_path = archives[job_id]
        script_text, fetch_entries = _archive_script(archive_path)
        job_sh = _parse_job_sh(script_text)
        label = f"{'exclusive' if exclusive else 'shared'}_{cpus}cpu_{memory_gb:g}gb_{index:02d}"
        record: dict[str, Any] = {
            "label": label,
            "report_sha256": _sha256_bytes(raw_bytes),
            "archive_sha256": _sha256_file(archive_path),
            "request": {
                "nodes": nodes,
                "cpus": cpus,
                "memory_gb": memory_gb,
                "timeout_s": timeout_s,
                "exclusive": exclusive,
            },
            "adapter": {
                "waited_s": waited_s,
                "error_kind": error_kind,
                "output_empty": output == "",
                "scheduler_reason_present": any("reason" in key.lower() for key in raw),
                "fetch_entries": sorted(fetch_entries),
            },
            "job_sh": job_sh,
        }
        if job_id in ledger:
            record["ledger_claim"] = _ledger_claim(ledger[job_id])
        records.append(record)

    unreported: list[dict[str, Any]] = []
    for index, job_id in enumerate(sorted(set(ledger) - seen_jobs), start=1):
        row = ledger[job_id]
        unreported.append(
            {
                "label": f"unreported_{index:02d}",
                "claimed_exclusive": row.get("exclusive"),
                "claimed_timeout_s": row.get("timeout_s"),
                "raw_report_present": False,
                "raw_script_present": False,
                "evidence_level": "WITHHELD",
            }
        )

    expected = sorted({_positive_int(value, "expected node count") for value in expected_node_counts})
    return {
        "schema": SCHEMA_IN,
        "adapter_model": {"base_overhead_s": BASE_OVERHEAD_S},
        "expected_node_counts": expected,
        "records": sorted(records, key=lambda row: row["label"]),
        "unreported_ledger_claims": unreported,
    }


def _validate_record(record: Any, where: str) -> dict[str, Any]:
    _require_keys(
        record,
        {"label", "report_sha256", "archive_sha256", "request", "adapter", "job_sh", "ledger_claim"},
        {"label", "report_sha256", "archive_sha256", "request", "adapter", "job_sh"},
        where,
    )
    label = record["label"]
    if not isinstance(label, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", label):
        _fail(f"{where}.label is invalid")
    _hash(record["report_sha256"], f"{where}.report_sha256")
    _hash(record["archive_sha256"], f"{where}.archive_sha256")

    request = record["request"]
    _require_keys(
        request,
        {"nodes", "cpus", "memory_gb", "timeout_s", "exclusive"},
        {"nodes", "cpus", "memory_gb", "timeout_s", "exclusive"},
        f"{where}.request",
    )
    nodes = _positive_int(request["nodes"], f"{where}.request.nodes")
    cpus = _positive_int(request["cpus"], f"{where}.request.cpus")
    _positive_number(request["memory_gb"], f"{where}.request.memory_gb")
    timeout_s = _positive_number(request["timeout_s"], f"{where}.request.timeout_s")
    if not isinstance(request["exclusive"], bool):
        _fail(f"{where}.request.exclusive must be boolean")

    adapter = record["adapter"]
    _require_keys(
        adapter,
        {"waited_s", "error_kind", "output_empty", "scheduler_reason_present", "fetch_entries"},
        {"waited_s", "error_kind", "output_empty", "scheduler_reason_present", "fetch_entries"},
        f"{where}.adapter",
    )
    waited_s = _nonnegative_number(adapter["waited_s"], f"{where}.adapter.waited_s")
    if adapter["error_kind"] not in {"adapter_timeout_kill", "completed", "failed"}:
        _fail(f"{where}.adapter.error_kind is invalid")
    if not isinstance(adapter["output_empty"], bool):
        _fail(f"{where}.adapter.output_empty must be boolean")
    if not isinstance(adapter["scheduler_reason_present"], bool):
        _fail(f"{where}.adapter.scheduler_reason_present must be boolean")
    entries = adapter["fetch_entries"]
    if not isinstance(entries, list) or not entries:
        _fail(f"{where}.adapter.fetch_entries must be a non-empty list")
    if any(not isinstance(name, str) or not name or Path(name).name != name for name in entries):
        _fail(f"{where}.adapter.fetch_entries must contain bare file names")
    if len(entries) != len(set(entries)):
        _fail(f"{where}.adapter.fetch_entries contains duplicates")
    if "job.sh" not in entries:
        _fail(f"{where}.adapter.fetch_entries lacks job.sh")

    job_sh = record["job_sh"]
    _require_keys(
        job_sh,
        {"sha256", "submit_directive_count", "has_node_count_directive", "has_resource_directive", "omp_fallback"},
        {"sha256", "submit_directive_count", "has_node_count_directive", "has_resource_directive", "omp_fallback"},
        f"{where}.job_sh",
    )
    _hash(job_sh["sha256"], f"{where}.job_sh.sha256")
    if not _is_int(job_sh["submit_directive_count"]) or job_sh["submit_directive_count"] < 0:
        _fail(f"{where}.job_sh.submit_directive_count must be a non-negative integer")
    if not isinstance(job_sh["has_node_count_directive"], bool):
        _fail(f"{where}.job_sh.has_node_count_directive must be boolean")
    if not isinstance(job_sh["has_resource_directive"], bool):
        _fail(f"{where}.job_sh.has_resource_directive must be boolean")
    if job_sh["omp_fallback"] is not None:
        _positive_int(job_sh["omp_fallback"], f"{where}.job_sh.omp_fallback")
        if not job_sh["has_resource_directive"]:
            _close(job_sh["omp_fallback"], cpus, f"{where}.job_sh.omp_fallback")

    overhead = waited_s - timeout_s
    if overhead < -1.0e-9:
        _fail(f"{where}: waited_s precedes timeout_s")
    residual = BASE_OVERHEAD_S - overhead
    if residual < -1.0e-9 or residual > BASE_OVERHEAD_S + 1.0e-9:
        _fail(f"{where}: leash overhead is outside the adapter model")

    if "ledger_claim" in record:
        claim = record["ledger_claim"]
        _require_keys(
            claim,
            {"cores", "exclusive", "timeout_s", "waited_s", "rc", "node_hours"},
            {"cores", "exclusive", "timeout_s", "waited_s", "rc", "node_hours"},
            f"{where}.ledger_claim",
        )
        _positive_int(claim["cores"], f"{where}.ledger_claim.cores")
        if not isinstance(claim["exclusive"], bool):
            _fail(f"{where}.ledger_claim.exclusive must be boolean")
        _close(claim["cores"], cpus, f"{where}.ledger_claim.cores")
        if claim["exclusive"] is not request["exclusive"]:
            _fail(f"{where}: ledger exclusivity mismatch")
        _close(claim["timeout_s"], timeout_s, f"{where}.ledger_claim.timeout_s")
        _close(claim["waited_s"], waited_s, f"{where}.ledger_claim.waited_s")
        node_hours = _nonnegative_number(claim["node_hours"], f"{where}.ledger_claim.node_hours")

    execution_evidence = (not adapter["output_empty"]) or any(name in {"out.txt", "rc"} for name in entries)
    if "ledger_claim" in record:
        claim = record["ledger_claim"]
        if claim["rc"] is not None and not _is_int(claim["rc"]):
            _fail(f"{where}.ledger_claim.rc must be an integer or null")
        if claim["rc"] == 0 and not execution_evidence:
            _fail(f"{where}.ledger_claim.rc=0 without execution evidence")
        if not execution_evidence:
            _close(node_hours, 0.0, f"{where}.ledger_claim.node_hours")
    if adapter["error_kind"] == "completed" and not execution_evidence:
        _fail(f"{where}: completed status without execution evidence")
    return {
        "label": label,
        "nodes": nodes,
        "cpus": cpus,
        "memory_gb": float(request["memory_gb"]),
        "timeout_s": timeout_s,
        "waited_s": waited_s,
        "leash_overhead_s": overhead,
        "staging_residual_s": residual,
        "execution_evidence": execution_evidence,
        "scheduler_reason_present": adapter["scheduler_reason_present"],
        "ledger_match": "ledger_claim" in record,
    }


def audit_evidence(data: Any, expected_records: int | None = None) -> dict[str, Any]:
    _require_keys(
        data,
        {"schema", "adapter_model", "expected_node_counts", "records", "unreported_ledger_claims"},
        {"schema", "adapter_model", "expected_node_counts", "records", "unreported_ledger_claims"},
        "evidence",
    )
    if data["schema"] != SCHEMA_IN:
        _fail("unsupported evidence schema")
    _require_keys(
        data["adapter_model"],
        {"base_overhead_s"},
        {"base_overhead_s"},
        "evidence.adapter_model",
    )
    _close(data["adapter_model"]["base_overhead_s"], BASE_OVERHEAD_S, "adapter base overhead")
    expected_nodes = data["expected_node_counts"]
    if not isinstance(expected_nodes, list) or not expected_nodes:
        _fail("expected_node_counts must be a non-empty list")
    for value in expected_nodes:
        _positive_int(value, "expected node count")
    if len(expected_nodes) != len(set(expected_nodes)):
        _fail("expected_node_counts contains duplicates")
    records = data["records"]
    if not isinstance(records, list) or not records:
        _fail("records must be a non-empty list")
    if expected_records is not None:
        _positive_int(expected_records, "expected_records")
        if len(records) != expected_records:
            _fail(f"expected {expected_records} records, got {len(records)}")

    validated: list[dict[str, Any]] = []
    labels: set[str] = set()
    report_hashes: set[str] = set()
    archive_hashes: set[str] = set()
    for index, record in enumerate(records):
        row = _validate_record(record, f"records[{index}]")
        if row["label"] in labels:
            _fail("duplicate record label")
        labels.add(row["label"])
        if record["report_sha256"] in report_hashes:
            _fail("duplicate report hash")
        report_hashes.add(record["report_sha256"])
        if record["archive_sha256"] in archive_hashes:
            _fail("duplicate archive hash")
        archive_hashes.add(record["archive_sha256"])
        validated.append(row)

    unreported = data["unreported_ledger_claims"]
    if not isinstance(unreported, list):
        _fail("unreported_ledger_claims must be a list")
    unreported_labels: set[str] = set()
    for index, claim in enumerate(unreported):
        where = f"unreported_ledger_claims[{index}]"
        _require_keys(
            claim,
            {"label", "claimed_exclusive", "claimed_timeout_s", "raw_report_present", "raw_script_present", "evidence_level"},
            {"label", "claimed_exclusive", "claimed_timeout_s", "raw_report_present", "raw_script_present", "evidence_level"},
            where,
        )
        if not isinstance(claim["label"], str) or not re.fullmatch(r"[A-Za-z0-9_-]+", claim["label"]):
            _fail(f"{where}.label is invalid")
        if claim["label"] in unreported_labels:
            _fail("duplicate unreported claim label")
        unreported_labels.add(claim["label"])
        if not isinstance(claim["claimed_exclusive"], bool):
            _fail(f"{where}.claimed_exclusive must be boolean")
        _positive_number(claim["claimed_timeout_s"], f"{where}.claimed_timeout_s")
        if claim["raw_report_present"] is not False or claim["raw_script_present"] is not False:
            _fail(f"{where}: unreported claim has raw evidence")
        if claim["evidence_level"] != "WITHHELD":
            _fail(f"{where}: unreported claim must remain WITHHELD")

    node_counts = sorted({row["nodes"] for row in validated})
    multi_node = [row for row in validated if row["nodes"] > 1]
    no_execution = [row for row in validated if not row["execution_evidence"]]
    no_reason = [row for row in validated if not row["scheduler_reason_present"]]
    ledger_matches = [row for row in validated if row["ledger_match"]]
    overheads = [row["leash_overhead_s"] for row in validated]
    residuals = [row["staging_residual_s"] for row in validated]
    missing_nodes = sorted(set(expected_nodes) - set(node_counts))
    all_single_node = not multi_node
    all_no_execution = len(no_execution) == len(validated)
    all_no_reason = len(no_reason) == len(validated)
    all_ledger_match = len(ledger_matches) == len(validated)
    overhead_near_model = all(0.0 <= value <= 60.0 for value in residuals)

    findings = [
        {
            "id": "F1",
            "severity": "HIGH",
            "status": "CONFIRMED" if all_single_node else "REFUTED",
            "claim": "all raw requests are single-node",
            "value": {"single_node_records": len(validated) - len(multi_node), "multi_node_records": len(multi_node), "observed_node_counts": node_counts},
        },
        {
            "id": "F2",
            "severity": "HIGH",
            "status": "CONFIRMED" if all_no_execution else "REFUTED",
            "claim": "no record contains script-execution evidence",
            "value": {"records_without_execution_evidence": len(no_execution), "records_total": len(validated)},
        },
        {
            "id": "F3",
            "severity": "MEDIUM",
            "status": "CONFIRMED" if overhead_near_model else "REFUTED",
            "claim": "adapter wait is timeout plus approximately 600 s",
            "value": {
                "overhead_min_s": min(overheads),
                "overhead_max_s": max(overheads),
                "overhead_mean_s": statistics.mean(overheads),
                "staging_residual_min_s": min(residuals),
                "staging_residual_max_s": max(residuals),
            },
        },
        {
            "id": "F4",
            "severity": "HIGH",
            "status": "WITHHELD" if all_no_reason else "PARTIAL",
            "claim": "raw scheduler reason supports the reported queue cause",
            "value": {"records_without_reason": len(no_reason), "records_total": len(validated)},
        },
        {
            "id": "F5",
            "severity": "MEDIUM",
            "status": "CONFIRMED" if all_ledger_match else "REFUTED",
            "claim": "ledger claims match raw request and wait fields",
            "value": {"matched_records": len(ledger_matches), "records_total": len(validated)},
        },
        {
            "id": "F6",
            "severity": "HIGH",
            "status": "WITHHELD" if unreported else "NOT_APPLICABLE",
            "claim": "multi-node dispatch failure can be diagnosed from this bundle",
            "value": {"expected_node_counts": sorted(expected_nodes), "observed_node_counts": node_counts, "missing_node_counts": missing_nodes, "unreported_ledger_claims": len(unreported)},
        },
    ]
    return {
        "schema": SCHEMA_OUT,
        "verdict": "PASS",
        "summary": {
            "records_total": len(validated),
            "observed_node_counts": node_counts,
            "expected_node_counts": sorted(expected_nodes),
            "missing_node_counts": missing_nodes,
            "multi_node_records": len(multi_node),
            "records_without_execution_evidence": len(no_execution),
            "records_without_scheduler_reason": len(no_reason),
            "ledger_matched_records": len(ledger_matches),
            "unreported_ledger_claims": len(unreported),
            "leash_overhead_s": {
                "min": min(overheads),
                "max": max(overheads),
                "mean": statistics.mean(overheads),
                "median": statistics.median(overheads),
            },
            "staging_residual_s": {"min": min(residuals), "max": max(residuals)},
            "supports_multinode_diagnosis": bool(multi_node),
        },
        "records": validated,
        "findings": findings,
        "disposition": "INSUFFICIENT_FOR_MULTINODE_DIAGNOSIS" if not multi_node else "MULTINODE_EVIDENCE_PRESENT",
    }


def render_json(report: dict[str, Any]) -> str:
    return json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def render_md(report: dict[str, Any]) -> str:
    summary = report["summary"]
    overhead = summary["leash_overhead_s"]
    residual = summary["staging_residual_s"]
    lines = [
        "# X93 — raw dispatch-evidence audit",
        "",
        "## Scope and method",
        "",
        "This is a container-only static audit of generic adapter reports, fetched script archives, and an optional ledger. No solver run and no remote job were performed. The builder retains only request/consistency fields and SHA-256 hashes; site identifiers, paths, account data, queue names, and node names are discarded.",
        "",
        "The auditor reconstructs each request from the raw report, checks the fetched script for execution artifacts, recomputes the adapter leash as `waited_s - timeout_s`, and compares the sanitized fields with the ledger. Malformed or internally inconsistent bundles fail closed; valid contrary evidence changes the finding.",
        "",
        "## Results",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| raw records | {summary['records_total']} |",
        f"| observed node counts | {summary['observed_node_counts']} |",
        f"| expected node counts | {summary['expected_node_counts']} |",
        f"| missing node counts | {summary['missing_node_counts']} |",
        f"| multi-node records | {summary['multi_node_records']} |",
        f"| records without execution evidence | {summary['records_without_execution_evidence']} |",
        f"| records without scheduler reason | {summary['records_without_scheduler_reason']} |",
        f"| ledger-matched records | {summary['ledger_matched_records']} |",
        f"| unreported ledger claims | {summary['unreported_ledger_claims']} |",
        f"| leash overhead min / mean / max (s) | {overhead['min']:.6f} / {overhead['mean']:.6f} / {overhead['max']:.6f} |",
        f"| staging residual min / max (s) | {residual['min']:.6f} / {residual['max']:.6f} |",
        "",
        "## Findings",
        "",
    ]
    for finding in report["findings"]:
        lines.append(f"- **{finding['id']} [{finding['severity']}; {finding['status']}]** {finding['claim']}: `{json.dumps(finding['value'], ensure_ascii=False, sort_keys=True)}`")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"The bundle supports only the observed node-count set `{summary['observed_node_counts']}`. It does **not** support a 1/2/4-node dispatch diagnosis because the missing node counts are `{summary['missing_node_counts']}`. Empty output plus a fetched script without `out.txt`/`rc` is recorded as *no execution evidence*, not as a recovered scheduler cause.",
            "",
            f"Disposition: **{report['disposition']}**. Independent review remains pending.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "python tools/suboff_accuracy/x93_dispatch_audit.py audit --evidence docs/suboff_accuracy/X93_dispatch_evidence.json --out-json docs/suboff_accuracy/X93_dispatch_audit.json --out-md docs/suboff_accuracy/X93_dispatch_audit.md",
            "python tools/suboff_accuracy/x93_dispatch_audit.py check --evidence docs/suboff_accuracy/X93_dispatch_evidence.json --out-json docs/suboff_accuracy/X93_dispatch_audit.json --out-md docs/suboff_accuracy/X93_dispatch_audit.md",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def check_outputs(evidence_path: Path, json_path: Path, md_path: Path, expected_records: int | None = None) -> None:
    raw = evidence_path.read_bytes()
    data = json.loads(raw)
    report = audit_evidence(data, expected_records=expected_records)
    report["evidence_sha256"] = _sha256_bytes(raw)
    expected_json = render_json(report)
    expected_md = render_md(report)
    if not json_path.exists() or json_path.read_text(encoding="utf-8") != expected_json:
        _fail("audit JSON is missing or stale")
    if not md_path.exists() or md_path.read_text(encoding="utf-8") != expected_md:
        _fail("audit Markdown is missing or stale")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="build sanitized evidence from raw reports and fetched scripts")
    build.add_argument("--reports", nargs="+", required=True, type=Path)
    build.add_argument("--fetches", nargs="+", required=True, type=Path)
    build.add_argument("--ledger", type=Path)
    build.add_argument("--expected-node-counts", nargs="+", type=int, default=[1, 2, 4])
    build.add_argument("--out", required=True, type=Path)
    audit = sub.add_parser("audit", help="audit sanitized evidence")
    audit.add_argument("--evidence", required=True, type=Path)
    audit.add_argument("--expected-records", type=int)
    audit.add_argument("--out-json", required=True, type=Path)
    audit.add_argument("--out-md", required=True, type=Path)
    check = sub.add_parser("check", help="check that committed audit outputs are current")
    check.add_argument("--evidence", required=True, type=Path)
    check.add_argument("--expected-records", type=int)
    check.add_argument("--out-json", required=True, type=Path)
    check.add_argument("--out-md", required=True, type=Path)
    args = parser.parse_args(argv)

    if args.command == "build":
        evidence = build_evidence(args.reports, args.fetches, args.ledger, args.expected_node_counts)
        args.out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"ok": True, "records": len(evidence["records"]), "out": str(args.out)}, ensure_ascii=False))
        return 0

    raw = args.evidence.read_bytes()
    report = audit_evidence(json.loads(raw), expected_records=args.expected_records)
    report["evidence_sha256"] = _sha256_bytes(raw)
    if args.command == "check":
        check_outputs(args.evidence, args.out_json, args.out_md, args.expected_records)
        print(json.dumps({"ok": True, "records": report["summary"]["records_total"]}, ensure_ascii=False))
        return 0
    args.out_json.write_text(render_json(report), encoding="utf-8")
    args.out_md.write_text(render_md(report), encoding="utf-8")
    print(json.dumps({"ok": True, "records": report["summary"]["records_total"], "disposition": report["disposition"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
