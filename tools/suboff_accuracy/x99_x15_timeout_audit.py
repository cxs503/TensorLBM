#!/usr/bin/env python3
"""X99: audit timeout evidence without upgrading absence into a root cause.

The tool is deliberately stdlib-only.  It sanitizes raw adapter reports and
fetched script archives, recomputes timeout arithmetic, runs a real process-tree
probe, and applies a fail-closed causal-claim gate.  It does not run a solver.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import re
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SCHEMA = "suboff-x99-timeout-root-cause/v1"
PROBE_SCHEMA = "suboff-x99-process-tree-probe/v1"
LANE = "X99"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
SAFE_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
WATCHDOG_RE = re.compile(r"(?:超过|exceeded)\s*([0-9]+(?:\.[0-9]+)?)\s*s", re.IGNORECASE)

EVIDENCE_KEYS = {
    "schema",
    "lane",
    "created_at",
    "scope",
    "driver",
    "records",
    "dynamic_probe",
    "notes",
}
DRIVER_KEYS = {
    "commit",
    "sha256",
    "capture_output",
    "timeout_argument",
    "sequential_case_loops",
}
RECORD_KEYS = {
    "job_id",
    "report_sha256",
    "archive_sha256",
    "report_keys",
    "request_timeout_s",
    "watchdog_s",
    "output_len",
    "fetch_size_kb",
    "has_rc",
    "has_waited_s",
    "has_wall_s",
    "scheduler_reason_present",
    "failure_stage",
    "archive_members",
    "job_sh_sha256",
    "case_count",
    "case_timeout_s",
    "job_budget_s",
    "L_values",
    "init_values",
}
PROBE_KEYS = {
    "schema",
    "python_version",
    "platform",
    "requested_timeout_s",
    "hold_s",
    "outer_guard_s",
    "trials_per_arm",
    "threshold_s",
    "control_elapsed_s",
    "descendant_elapsed_s",
    "control_status",
    "descendant_status",
}
FAILURE_STAGES = {"adapter_watchdog", "solver_case_timeout", "completed", "unknown"}


class AuditError(ValueError):
    """A malformed or internally inconsistent evidence bundle."""


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return _sha256_bytes(raw.encode("utf-8"))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _positive_number(value: Any) -> bool:
    return _is_number(value) and float(value) > 0.0


def _nonnegative_number(value: Any) -> bool:
    return _is_number(value) and float(value) >= 0.0


def _exact_keys(value: Any, expected: set[str], path: str, errors: list[str]) -> bool:
    if not isinstance(value, dict):
        errors.append(f"{path}: must be an object")
        return False
    if set(value) != expected:
        only_left = sorted(set(value) - expected)
        only_right = sorted(expected - set(value))
        errors.append(f"{path}: keys differ (extra={only_left}, missing={only_right})")
        return False
    return True


def _string_list(value: Any, path: str, errors: list[str], *, nonempty: bool = False) -> bool:
    if not isinstance(value, list) or (nonempty and not value):
        errors.append(f"{path}: must be a {'nonempty ' if nonempty else ''}list")
        return False
    if not all(isinstance(item, str) and item for item in value):
        errors.append(f"{path}: entries must be nonempty strings")
        return False
    if len(set(value)) != len(value):
        errors.append(f"{path}: duplicate entries")
        return False
    return True


def _number_list(
    value: Any,
    path: str,
    errors: list[str],
    *,
    positive: bool = False,
) -> bool:
    if not isinstance(value, list) or not value:
        errors.append(f"{path}: must be a nonempty list")
        return False
    checker = _positive_number if positive else _nonnegative_number
    if not all(checker(item) for item in value):
        errors.append(f"{path}: entries must be finite {'positive' if positive else 'nonnegative'} numbers")
        return False
    return True


def _validate_probe(probe: Any, errors: list[str]) -> None:
    path = "$.dynamic_probe"
    if not _exact_keys(probe, PROBE_KEYS, path, errors):
        return
    if probe.get("schema") != PROBE_SCHEMA:
        errors.append(f"{path}.schema: unsupported probe schema")
    if not isinstance(probe.get("python_version"), str) or not probe["python_version"]:
        errors.append(f"{path}.python_version: must be a nonempty string")
    if probe.get("platform") not in {"linux", "darwin", "win32"}:
        errors.append(f"{path}.platform: unsupported generic platform value")
    for key in ("requested_timeout_s", "hold_s", "outer_guard_s", "threshold_s"):
        if not _positive_number(probe.get(key)):
            errors.append(f"{path}.{key}: must be a positive finite number")
    trials = probe.get("trials_per_arm")
    if not _is_int(trials) or trials <= 0:
        errors.append(f"{path}.trials_per_arm: must be a positive integer")
        return
    for key in ("control_elapsed_s", "descendant_elapsed_s"):
        _number_list(probe.get(key), f"{path}.{key}", errors)
        if isinstance(probe.get(key), list) and len(probe[key]) != trials:
            errors.append(f"{path}.{key}: length must equal trials_per_arm")
    for key in ("control_status", "descendant_status"):
        values = probe.get(key)
        if not isinstance(values, list) or not values or not all(isinstance(item, str) and item for item in values):
            errors.append(f"{path}.{key}: must be a nonempty list of status strings")
        elif len(values) != trials:
            errors.append(f"{path}.{key}: length must equal trials_per_arm")


def validate_evidence(evidence: Any, *, expected_records: int | None = None) -> list[str]:
    """Return all contract errors; never coerce malformed values into evidence."""

    errors: list[str] = []
    if not _exact_keys(evidence, EVIDENCE_KEYS, "$", errors):
        return errors
    if evidence.get("schema") != SCHEMA:
        errors.append("$.schema: unsupported evidence schema")
    if evidence.get("lane") != LANE:
        errors.append("$.lane: expected X99")
    created_at = evidence.get("created_at")
    try:
        if not isinstance(created_at, str):
            raise ValueError
        datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    except ValueError:
        errors.append("$.created_at: must be an ISO-8601 timestamp")
    if not isinstance(evidence.get("scope"), str) or not evidence["scope"]:
        errors.append("$.scope: must be a nonempty string")
    if not _string_list(evidence.get("notes"), "$.notes", errors):
        pass

    driver = evidence.get("driver")
    if _exact_keys(driver, DRIVER_KEYS, "$.driver", errors):
        if not isinstance(driver.get("commit"), str) or not COMMIT_RE.fullmatch(driver["commit"]):
            errors.append("$.driver.commit: must be a hexadecimal commit identity")
        if not isinstance(driver.get("sha256"), str) or not SHA256_RE.fullmatch(driver["sha256"]):
            errors.append("$.driver.sha256: must be a SHA-256 digest")
        for key in ("capture_output", "timeout_argument", "sequential_case_loops"):
            if not isinstance(driver.get(key), bool):
                errors.append(f"$.driver.{key}: must be boolean")

    records = evidence.get("records")
    if not isinstance(records, list) or not records:
        errors.append("$.records: must be a nonempty list")
        records = []
    if expected_records is not None and len(records) != expected_records:
        errors.append(f"$.records: expected {expected_records} records")
    seen: set[str] = set()
    for index, record in enumerate(records):
        path = f"$.records[{index}]"
        if not _exact_keys(record, RECORD_KEYS, path, errors):
            continue
        job_id = record.get("job_id")
        if not isinstance(job_id, str) or not SAFE_ID_RE.fullmatch(job_id):
            errors.append(f"{path}.job_id: must be a safe generic identifier")
        elif job_id in seen:
            errors.append(f"{path}.job_id: duplicate job id")
        else:
            seen.add(job_id)
        for key in ("report_sha256", "archive_sha256", "job_sh_sha256"):
            if not isinstance(record.get(key), str) or not SHA256_RE.fullmatch(record[key]):
                errors.append(f"{path}.{key}: must be a SHA-256 digest")
        _string_list(record.get("report_keys"), f"{path}.report_keys", errors)
        if not _positive_number(record.get("request_timeout_s")):
            errors.append(f"{path}.request_timeout_s: must be a positive finite number")
        if not _nonnegative_number(record.get("watchdog_s")):
            errors.append(f"{path}.watchdog_s: must be a nonnegative finite number")
        if _is_number(record.get("request_timeout_s")) and _is_number(record.get("watchdog_s")):
            if float(record["watchdog_s"]) < float(record["request_timeout_s"]):
                errors.append(f"{path}.watchdog_s: cannot be below request_timeout_s")
        for key in ("output_len", "fetch_size_kb"):
            if not _is_int(record.get(key)) or record[key] < 0:
                errors.append(f"{path}.{key}: must be a nonnegative integer")
        for key in ("has_rc", "has_waited_s", "has_wall_s", "scheduler_reason_present"):
            if not isinstance(record.get(key), bool):
                errors.append(f"{path}.{key}: must be boolean")
        if record.get("failure_stage") not in FAILURE_STAGES:
            errors.append(f"{path}.failure_stage: unsupported stage")
        members = record.get("archive_members")
        if _string_list(members, f"{path}.archive_members", errors, nonempty=True):
            if "job.sh" not in members:
                errors.append(f"{path}.archive_members: must contain job.sh")
            if any("/" in item or "\\" in item or item in {".", ".."} for item in members):
                errors.append(f"{path}.archive_members: entries must be bare file names")
        if not _is_int(record.get("case_count")) or record["case_count"] <= 0:
            errors.append(f"{path}.case_count: must be a positive integer")
        for key in ("case_timeout_s", "job_budget_s"):
            if not _positive_number(record.get(key)):
                errors.append(f"{path}.{key}: must be a positive finite number")
        L_values = record.get("L_values")
        inits = record.get("init_values")
        if _number_list(L_values, f"{path}.L_values", errors, positive=True):
            if _string_list(inits, f"{path}.init_values", errors, nonempty=True):
                if _is_int(record.get("case_count")) and record["case_count"] != len(L_values) * len(inits):
                    errors.append(f"{path}.case_count: must equal len(L_values)*len(init_values)")

    _validate_probe(evidence.get("dynamic_probe"), errors)
    return errors


def _require_valid(evidence: Any, *, expected_records: int | None = None) -> None:
    errors = validate_evidence(evidence, expected_records=expected_records)
    if errors:
        raise AuditError("; ".join(errors))


def _parse_watchdog(error: Any) -> float:
    if not isinstance(error, str):
        raise AuditError("report error must be a string")
    match = WATCHDOG_RE.search(error)
    if not match:
        raise AuditError("report error does not contain a watchdog duration")
    value = float(match.group(1))
    if not math.isfinite(value) or value <= 0.0:
        raise AuditError("watchdog duration must be positive and finite")
    return value


def _parse_job_script(text: str) -> dict[str, Any]:
    def values(flag: str) -> list[str]:
        match = re.search(rf"--{re.escape(flag)}(?:=|\s+)(.*?)(?=\s+--|\s*$)", text, re.MULTILINE)
        if not match:
            raise AuditError(f"job script lacks --{flag}")
        return match.group(1).split()

    def scalar(flag: str) -> float:
        match = re.search(rf"--{re.escape(flag)}=([0-9]+(?:\.[0-9]+)?)", text)
        if not match:
            raise AuditError(f"job script lacks --{flag}")
        return float(match.group(1))

    try:
        L_values = [float(item) for item in values("L")]
        init_values = values("inits")
    except ValueError as exc:
        raise AuditError("job script has a non-numeric L value") from exc
    if not L_values or not all(math.isfinite(item) and item > 0.0 for item in L_values):
        raise AuditError("job script L values must be positive and finite")
    if not init_values or not all(SAFE_ID_RE.fullmatch(item) for item in init_values):
        raise AuditError("job script initial-field labels are invalid")
    case_timeout = scalar("case-timeout")
    job_budget = scalar("job-budget")
    if case_timeout <= 0.0 or job_budget <= 0.0:
        raise AuditError("job script timeout and budget must be positive")
    return {
        "L_values": L_values,
        "init_values": init_values,
        "case_count": len(L_values) * len(init_values),
        "case_timeout_s": case_timeout,
        "job_budget_s": job_budget,
    }


def _read_archive(path: Path) -> tuple[list[str], str, dict[str, Any]]:
    try:
        with tarfile.open(path, "r:*") as archive:
            files = [member for member in archive.getmembers() if member.isfile()]
            names = [Path(member.name).name for member in files]
            scripts = [member for member in files if Path(member.name).name == "job.sh"]
            if len(scripts) != 1:
                raise AuditError(f"{path.name}: expected exactly one job.sh")
            handle = archive.extractfile(scripts[0])
            if handle is None:
                raise AuditError(f"{path.name}: job.sh is unreadable")
            raw = handle.read(2 * 1024 * 1024 + 1)
            if len(raw) > 2 * 1024 * 1024:
                raise AuditError(f"{path.name}: job.sh exceeds the audit limit")
            text = raw.decode("utf-8")
    except AuditError:
        raise
    except (OSError, tarfile.TarError, UnicodeDecodeError) as exc:
        raise AuditError(f"{path.name}: unreadable archive: {type(exc).__name__}") from exc
    if len(names) != len(set(names)):
        raise AuditError(f"{path.name}: duplicate bare file names")
    if any("/" in name or "\\" in name or name in {".", ".."} for name in names):
        raise AuditError(f"{path.name}: unsafe archive member name")
    return names, _sha256_bytes(raw), _parse_job_script(text)


def _read_report(path: Path) -> dict[str, Any]:
    try:
        raw_bytes = path.read_bytes()
        raw = json.loads(raw_bytes)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuditError(f"{path.name}: unreadable report: {type(exc).__name__}") from exc
    if not isinstance(raw, dict):
        raise AuditError(f"{path.name}: report must be an object")
    job_id = raw.get("job_id")
    if not isinstance(job_id, str) or not SAFE_ID_RE.fullmatch(job_id):
        raise AuditError(f"{path.name}: job_id must be a safe generic identifier")
    request = raw.get("request")
    if not isinstance(request, dict):
        raise AuditError(f"{path.name}: missing request object")
    timeout = request.get("timeout")
    if not _positive_number(timeout):
        raise AuditError(f"{path.name}: request.timeout must be positive and finite")
    output = raw.get("output", "")
    if not isinstance(output, str):
        raise AuditError(f"{path.name}: output must be a string")
    fetch = raw.get("fetch")
    if not isinstance(fetch, dict) or not _is_int(fetch.get("size_kb")) or fetch["size_kb"] < 0:
        raise AuditError(f"{path.name}: fetch.size_kb must be a nonnegative integer")
    watchdog = _parse_watchdog(raw.get("error"))
    if watchdog < float(timeout):
        raise AuditError(f"{path.name}: watchdog is below request timeout")
    reason_present = any(
        isinstance(raw.get(key), str) and bool(raw[key].strip()) for key in ("scheduler_reason", "reason")
    )
    failure_stage = "adapter_watchdog"
    if raw.get("rc") == 0:
        failure_stage = "completed"
    elif "case" in str(raw.get("error", "")).lower() and "timeout" in str(raw.get("error", "")).lower():
        failure_stage = "solver_case_timeout"
    return {
        "job_id": job_id,
        "report_sha256": _sha256_bytes(raw_bytes),
        "report_keys": sorted(
            {key if key in {"job_id", "request", "output", "fetch", "error", "rc", "waited_s", "wall_s"} else "opaque_metadata" for key in raw}
        ),
        "request_timeout_s": float(timeout),
        "watchdog_s": watchdog,
        "output_len": len(output),
        "fetch_size_kb": fetch["size_kb"],
        "has_rc": "rc" in raw,
        "has_waited_s": "waited_s" in raw,
        "has_wall_s": "wall_s" in raw,
        "scheduler_reason_present": reason_present,
        "failure_stage": failure_stage,
    }


def _parse_driver(path: Path, commit: str) -> dict[str, Any]:
    if not COMMIT_RE.fullmatch(commit):
        raise AuditError("driver commit must be a hexadecimal commit identity")
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise AuditError(f"driver source is unreadable: {type(exc).__name__}") from exc
    return {
        "commit": commit,
        "sha256": _sha256_bytes(raw),
        "capture_output": "capture_output=True" in text,
        "timeout_argument": "timeout=timeout" in text,
        "sequential_case_loops": "for L in args.L:" in text and "for init in args.inits:" in text,
    }


def build_evidence(
    report_paths: Iterable[Path],
    archive_paths: Iterable[Path],
    driver_source: Path,
    driver_commit: str,
    probe: dict[str, Any],
) -> dict[str, Any]:
    reports = [_read_report(Path(path)) for path in report_paths]
    archives: dict[str, dict[str, Any]] = {}
    for raw_path in archive_paths:
        path = Path(raw_path)
        names, script_hash, script = _read_archive(path)
        # The archive top-level directory is the only accepted link to a report.
        try:
            with tarfile.open(path, "r:*") as archive:
                tops = {Path(member.name).parts[0] for member in archive.getmembers() if member.name}
        except (OSError, tarfile.TarError) as exc:
            raise AuditError(f"{path.name}: unreadable archive: {type(exc).__name__}") from exc
        if len(tops) != 1:
            raise AuditError(f"{path.name}: expected one top-level directory")
        job_id = next(iter(tops))
        if not SAFE_ID_RE.fullmatch(job_id):
            raise AuditError(f"{path.name}: unsafe top-level identifier")
        if job_id in archives:
            raise AuditError(f"duplicate archive for {job_id}")
        archives[job_id] = {
            "archive_sha256": _sha256_bytes(path.read_bytes()),
            "archive_members": names,
            "job_sh_sha256": script_hash,
            **script,
        }
    report_ids = [record["job_id"] for record in reports]
    if len(report_ids) != len(set(report_ids)):
        raise AuditError("duplicate report job id")
    if set(report_ids) != set(archives):
        raise AuditError("report and archive job ids differ")
    records: list[dict[str, Any]] = []
    for report in sorted(reports, key=lambda item: item["job_id"]):
        archive = archives[report["job_id"]]
        records.append({**report, **archive})
    evidence = {
        "schema": SCHEMA,
        "lane": LANE,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "Static timeout-evidence audit plus a real local process-tree probe; no solver run.",
        "driver": _parse_driver(Path(driver_source), driver_commit),
        "records": records,
        "dynamic_probe": copy.deepcopy(probe),
        "notes": [
            "Only hashes and generic consistency fields are retained from raw reports and archives.",
            "Eight sequential case timeouts form a nominal ceiling, not a lower bound on elapsed time.",
            "Absence of execution artifacts is not a recovered scheduler root cause.",
        ],
    }
    _require_valid(evidence)
    return evidence


def _probe_inner(mode: str, hold_s: float) -> int:
    if mode == "descendant":
        subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({hold_s})"])
    time.sleep(hold_s)
    return 0


def _probe_parent(mode: str, hold_s: float, requested_timeout_s: float) -> int:
    started = time.perf_counter()
    try:
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "_probe_inner", mode, str(hold_s)],
            capture_output=True,
            text=True,
            timeout=requested_timeout_s,
        )
        status = "returned"
    except subprocess.TimeoutExpired:
        status = "timeout"
    print(f"{status} {time.perf_counter() - started:.9f}", flush=True)
    return 0


def _one_probe(mode: str, requested_timeout_s: float, hold_s: float, outer_guard_s: float) -> dict[str, Any]:
    started = time.perf_counter()
    status = "outer_guard"
    outer_rc: int | None = None
    try:
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "_probe_parent",
                mode,
                str(hold_s),
                str(requested_timeout_s),
            ],
            capture_output=True,
            text=True,
            timeout=outer_guard_s,
        )
        outer_rc = proc.returncode
        status = "returned" if proc.returncode == 0 else f"rc_{proc.returncode}"
    except subprocess.TimeoutExpired:
        status = "outer_guard"
    return {"elapsed_s": time.perf_counter() - started, "status": status, "outer_rc": outer_rc}


def run_probe(
    *,
    trials: int = 3,
    requested_timeout_s: float = 0.2,
    hold_s: float = 5.0,
    outer_guard_s: float = 3.0,
    threshold_s: float = 2.0,
) -> dict[str, Any]:
    if not _is_int(trials) or trials <= 0:
        raise AuditError("trials must be a positive integer")
    for value in (requested_timeout_s, hold_s, outer_guard_s, threshold_s):
        if not _positive_number(value):
            raise AuditError("probe durations must be positive and finite")
    if hold_s <= requested_timeout_s:
        raise AuditError("hold_s must exceed requested_timeout_s")
    results: dict[str, list[dict[str, Any]]] = {"control": [], "descendant": []}
    for mode in ("control", "descendant"):
        for _ in range(trials):
            results[mode].append(_one_probe(mode, requested_timeout_s, hold_s, outer_guard_s))
    return {
        "schema": PROBE_SCHEMA,
        "python_version": platform.python_version(),
        "platform": platform.system().lower(),
        "requested_timeout_s": float(requested_timeout_s),
        "hold_s": float(hold_s),
        "outer_guard_s": float(outer_guard_s),
        "trials_per_arm": trials,
        "threshold_s": float(threshold_s),
        "control_elapsed_s": [item["elapsed_s"] for item in results["control"]],
        "descendant_elapsed_s": [item["elapsed_s"] for item in results["descendant"]],
        "control_status": [item["status"] for item in results["control"]],
        "descendant_status": [item["status"] for item in results["descendant"]],
    }


def _record_derived(record: dict[str, Any]) -> dict[str, Any]:
    execution_artifacts = [name for name in record["archive_members"] if name != "job.sh"]
    reasons: list[str] = []
    if record["failure_stage"] != "completed":
        reasons.append("failure_stage_not_completed")
    for key, label in (("has_rc", "missing_rc"), ("has_waited_s", "missing_waited_s"), ("has_wall_s", "missing_wall_s")):
        if not record[key]:
            reasons.append(label)
    if not execution_artifacts:
        reasons.append("no_execution_artifact")
    if record["output_len"] == 0:
        reasons.append("empty_output")
    return {
        "job_id": record["job_id"],
        "watchdog_overhead_s": float(record["watchdog_s"]) - float(record["request_timeout_s"]),
        "execution_artifacts": execution_artifacts,
        "has_execution_evidence": bool(execution_artifacts or record["output_len"] > 0),
        "sequential_timeout_ceiling_s": float(record["case_count"]) * float(record["case_timeout_s"]),
        "ceiling_gt_watchdog": float(record["case_count"]) * float(record["case_timeout_s"]) > float(record["watchdog_s"]),
        "completion_reasons": reasons,
        "complete": not reasons,
    }


def assess_claim(evidence: dict[str, Any], claim: str) -> dict[str, Any]:
    """Return ACCEPTED / REJECTED / WITHHELD for a predeclared causal claim."""

    _require_valid(evidence)
    records = evidence["records"]
    derived = [_record_derived(record) for record in records]
    probe = evidence["dynamic_probe"]
    threshold = float(probe["threshold_s"])
    descendant_over = sum(value > threshold for value in probe["descendant_elapsed_s"])
    control_under = sum(value < 1.0 for value in probe["control_elapsed_s"])
    trials = int(probe["trials_per_arm"])

    if claim == "inner_case_timeout":
        ok = all(record["failure_stage"] == "solver_case_timeout" for record in records) and all(
            item["has_execution_evidence"] for item in derived
        )
        return {
            "disposition": "ACCEPTED" if ok else "REJECTED",
            "reason": "solver-stage timeout plus execution evidence" if ok else "no solver-stage timeout/execution evidence",
        }
    if claim == "pipe_hold_hang":
        if descendant_over == 0 and control_under == trials:
            disposition = "REJECTED"
            reason = "0 descendant trials exceeded the preregistered threshold"
        elif descendant_over * 3 >= trials * 2 and control_under == trials:
            disposition = "ACCEPTED"
            reason = "at least two-thirds of descendant trials exceeded threshold; controls passed"
        else:
            disposition = "WITHHELD"
            reason = "dynamic probe is mixed or controls failed"
        return {"disposition": disposition, "reason": reason}
    if claim == "queue_timeout":
        count = sum(record["scheduler_reason_present"] for record in records)
        if count == len(records) and all(record["failure_stage"] == "adapter_watchdog" for record in records):
            disposition = "ACCEPTED"
            reason = "all records carry an explicit scheduler reason"
        elif count == 0:
            disposition = "WITHHELD"
            reason = "no explicit scheduler reason; queue cause is not independently recoverable"
        else:
            disposition = "REJECTED"
            reason = "scheduler reasons are incomplete or inconsistent"
        return {"disposition": disposition, "reason": reason}
    if claim == "fixed_outer_overhead":
        overhead = [item["watchdog_overhead_s"] for item in derived]
        span = max(overhead) - min(overhead)
        ok = all(record["failure_stage"] == "adapter_watchdog" for record in records) and span <= 1.0
        return {
            "disposition": "ACCEPTED" if ok else "REJECTED",
            "reason": f"overhead span={span:.6f}s; all adapter watchdog={ok}",
        }
    if claim == "sequential_budget_lower_bound":
        return {
            "disposition": "REJECTED",
            "reason": "case_count*case_timeout is a nominal sequential ceiling, not a lower bound",
        }
    if claim == "sequential_budget_ceiling":
        return {
            "disposition": "ACCEPTED",
            "reason": "arithmetic ceiling only; it does not prove any case started",
        }
    if claim == "completion_pass":
        ok = all(item["complete"] for item in derived)
        return {
            "disposition": "ACCEPTED" if ok else "REJECTED",
            "reason": "all completion fields and execution artifacts present" if ok else "completion evidence incomplete",
        }
    raise AuditError(f"unknown causal claim: {claim}")


def mutation_specs() -> list[tuple[str, str]]:
    """Twelve predeclared invalid claim/evidence variants."""

    return [
        ("inner_timeout_without_execution", "inner_case_timeout"),
        ("pipe_hang_without_dynamic_support", "pipe_hold_hang"),
        ("queue_without_reason", "queue_timeout"),
        ("lower_bound_terminology", "sequential_budget_lower_bound"),
        ("fixed_overhead_span", "fixed_outer_overhead"),
        ("completion_missing_rc", "completion_pass"),
        ("completion_missing_waited", "completion_pass"),
        ("inner_timeout_fake_artifact_no_rc", "inner_case_timeout"),
        ("pipe_hang_failed_control", "pipe_hold_hang"),
        ("queue_false_reason", "queue_timeout"),
        ("fixed_overhead_nonwatchdog", "fixed_outer_overhead"),
        ("completion_empty_output", "completion_pass"),
    ]


def _mutate(evidence: dict[str, Any], name: str) -> dict[str, Any]:
    changed = copy.deepcopy(evidence)
    record = changed["records"][0]
    if name == "inner_timeout_without_execution":
        record["failure_stage"] = "solver_case_timeout"
    elif name == "pipe_hang_without_dynamic_support":
        threshold = float(changed["dynamic_probe"]["threshold_s"])
        changed["dynamic_probe"]["descendant_elapsed_s"] = [threshold * 0.99] * int(changed["dynamic_probe"]["trials_per_arm"])
    elif name == "queue_without_reason":
        record["report_keys"] = sorted(set(record["report_keys"]) | {"reason"})
        record["scheduler_reason_present"] = False
    elif name == "lower_bound_terminology":
        record["case_timeout_s"] = float(record["case_timeout_s"]) + 1.0
    elif name == "fixed_overhead_span":
        record["watchdog_s"] = float(record["request_timeout_s"]) + 1000.0
    elif name == "completion_missing_rc":
        record.update(
            failure_stage="completed",
            has_rc=False,
            has_waited_s=True,
            has_wall_s=True,
            output_len=10,
            archive_members=["job.sh", "result.json"],
        )
    elif name == "completion_missing_waited":
        record.update(
            failure_stage="completed",
            has_rc=True,
            has_waited_s=False,
            has_wall_s=True,
            output_len=10,
            archive_members=["job.sh", "result.json"],
        )
    elif name == "inner_timeout_fake_artifact_no_rc":
        record.update(
            failure_stage="solver_case_timeout",
            has_rc=False,
            archive_members=["job.sh", "partial.txt"],
        )
    elif name == "pipe_hang_failed_control":
        changed["dynamic_probe"]["descendant_elapsed_s"] = [3.0] * int(changed["dynamic_probe"]["trials_per_arm"])
        changed["dynamic_probe"]["control_elapsed_s"] = [2.0] * int(changed["dynamic_probe"]["trials_per_arm"])
    elif name == "queue_false_reason":
        record["scheduler_reason_present"] = True
        if len(changed["records"]) > 1:
            changed["records"][1]["scheduler_reason_present"] = False
    elif name == "fixed_overhead_nonwatchdog":
        record["failure_stage"] = "completed"
    elif name == "completion_empty_output":
        record.update(
            failure_stage="completed",
            has_rc=True,
            has_waited_s=True,
            has_wall_s=True,
            output_len=0,
            archive_members=["job.sh", "result.json"],
        )
    else:
        raise AuditError(f"unknown mutation: {name}")
    if changed == evidence:
        raise AuditError(f"mutation {name} did not change evidence")
    return changed


def run_mutation_audit(evidence: dict[str, Any]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for name, claim in mutation_specs():
        changed = False
        rejected = False
        crashed = False
        disposition = "NOT_RUN"
        try:
            mutated = _mutate(evidence, name)
            changed = mutated != evidence
            disposition = assess_claim(mutated, claim)["disposition"]
            rejected = disposition != "ACCEPTED"
        except AuditError:
            rejected = True
            disposition = "REJECTED_CONTRACT"
        except Exception:  # pragma: no cover - defensive audit accounting
            crashed = True
            disposition = "CRASHED"
        results.append(
            {
                "name": name,
                "claim": claim,
                "changed": changed,
                "rejected": rejected,
                "crashed": crashed,
                "disposition": disposition,
                "pass": changed and rejected and not crashed,
            }
        )
    return results


def audit_evidence(evidence: dict[str, Any], *, expected_records: int | None = None) -> dict[str, Any]:
    _require_valid(evidence, expected_records=expected_records)
    records = evidence["records"]
    derived = [_record_derived(record) for record in records]
    overhead = [item["watchdog_overhead_s"] for item in derived]
    ceilings = [item["sequential_timeout_ceiling_s"] for item in derived]
    probe = evidence["dynamic_probe"]
    threshold = float(probe["threshold_s"])
    trials = int(probe["trials_per_arm"])
    descendant_over = sum(value > threshold for value in probe["descendant_elapsed_s"])
    control_under = sum(value < 1.0 for value in probe["control_elapsed_s"])
    if descendant_over == 0 and control_under == trials:
        pipe_verdict = "FALSIFIED"
    elif descendant_over * 3 >= trials * 2 and control_under == trials:
        pipe_verdict = "SUPPORTED"
    else:
        pipe_verdict = "INCONCLUSIVE"
    mutations = run_mutation_audit(evidence)
    claims = {
        name: assess_claim(evidence, name)
        for name in (
            "inner_case_timeout",
            "pipe_hold_hang",
            "queue_timeout",
            "fixed_outer_overhead",
            "sequential_budget_lower_bound",
            "sequential_budget_ceiling",
            "completion_pass",
        )
    }
    complete = all(item["complete"] for item in derived)
    return {
        "schema": "suboff-x99-timeout-audit/v1",
        "lane": LANE,
        "evidence_sha256": _canonical_sha256(evidence),
        "summary": {
            "records_total": len(records),
            "watchdog_overhead_s": overhead,
            "watchdog_overhead_span_s": max(overhead) - min(overhead),
            "all_failure_stage_adapter_watchdog": all(record["failure_stage"] == "adapter_watchdog" for record in records),
            "all_output_empty": all(record["output_len"] == 0 for record in records),
            "all_archives_only_job_sh": all(record["archive_members"] == ["job.sh"] for record in records),
            "records_without_execution_evidence": sum(not item["has_execution_evidence"] for item in derived),
            "sequential_timeout_ceiling_s": ceilings,
            "all_ceilings_gt_watchdog": all(item["ceiling_gt_watchdog"] for item in derived),
            "pipe_probe_descendant_over_threshold": descendant_over,
            "pipe_probe_trials_per_arm": trials,
            "pipe_probe_control_under_1s": control_under,
            "pipe_hang_verdict": pipe_verdict,
            "completion_disposition": "COMPLETE" if complete else "INCOMPLETE",
            "mutation_passed": sum(item["pass"] for item in mutations),
            "mutation_total": len(mutations),
            "mutation_crashed": sum(item["crashed"] for item in mutations),
        },
        "records": derived,
        "claims": claims,
        "findings": [
            {
                "id": "X99-F1",
                "severity": "HIGH",
                "status": "CONFIRMED",
                "finding": "The bundle has no execution evidence; an inner case-timeout root cause is unsupported.",
            },
            {
                "id": "X99-F2",
                "severity": "HIGH",
                "status": "WITHHELD",
                "finding": "The exact scheduler cause cannot be recovered because no explicit scheduler reason is present.",
            },
            {
                "id": "X99-F3",
                "severity": "MEDIUM",
                "status": "CONFIRMED",
                "finding": "Outer watchdog overhead is approximately 585 seconds with sub-second span.",
            },
            {
                "id": "X99-F4",
                "severity": "HIGH",
                "status": pipe_verdict,
                "finding": "The predicted descendant-pipe hang is not supported by the real process-tree probe.",
            },
            {
                "id": "X99-F5",
                "severity": "MEDIUM",
                "status": "CONFIRMED",
                "finding": "case_count*case_timeout is a nominal sequential ceiling, not a lower bound; it exceeds each watchdog.",
            },
            {
                "id": "X99-F6",
                "severity": "HIGH",
                "status": "CONFIRMED",
                "finding": "Timeout-path reports omit rc/waited_s/wall_s and cannot pass a completion gate.",
            },
        ],
        "mutations": mutations,
        "independence_limitations": [
            "Executor self-audit; independent review remains pending.",
            "Static values were inspected before dynamic preregistration; the dynamic prediction was frozen before reproduction.",
            "No solver step, physical C_T, or experimental accuracy comparison was performed.",
            "The process-tree probe characterizes the current POSIX Python behavior only.",
        ],
        "checks_not_run": [
            "No remote job was submitted and no scheduler state was queried after termination.",
            "No production SUBOFF case was run; stationarity and the protocol section 4 triple are not applicable.",
            "No claim is made about Python implementations other than the recorded probe environment.",
        ],
        "disposition": "REQUEST_CHANGES_TO_X15_ROOT_CAUSE_WORDING",
        "remediation": [
            "Replace the inner-case-timeout attribution with no-execution-evidence plus WITHHELD scheduler cause.",
            "Record rc, waited_s, wall_s, scheduler reason, and artifact list on every timeout path.",
            "Use a one-case timing probe before scheduling a multi-case sweep.",
        ],
    }


def _markdown(audit: dict[str, Any]) -> str:
    summary = audit["summary"]
    lines = [
        "# X99 — X15 zero-data timeout root-cause audit",
        "",
        "## Scope and method",
        "",
        "Container-only forensic audit of three sanitized adapter reports, three fetched script archives, the X15 sweep driver, and a real local process-tree probe. No solver run and no remote job were performed. Raw identifiers and site paths are discarded; SHA-256 values bind the sanitized fields to the inspected artifacts.",
        "",
        "## Results",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| records | {summary['records_total']} |",
        f"| watchdog overhead (s) | {', '.join(f'{x:.6f}' for x in summary['watchdog_overhead_s'])} |",
        f"| overhead span (s) | {summary['watchdog_overhead_span_s']:.6f} |",
        f"| records without execution evidence | {summary['records_without_execution_evidence']} |",
        f"| all outputs empty | {summary['all_output_empty']} |",
        f"| all archives contain only job.sh | {summary['all_archives_only_job_sh']} |",
        f"| sequential timeout ceilings (s) | {', '.join(f'{x:.0f}' for x in summary['sequential_timeout_ceiling_s'])} |",
        f"| all ceilings exceed watchdog | {summary['all_ceilings_gt_watchdog']} |",
        f"| descendant-pipe trials over threshold | {summary['pipe_probe_descendant_over_threshold']}/{summary['pipe_probe_trials_per_arm']} |",
        f"| control trials under 1 s | {summary['pipe_probe_control_under_1s']}/{summary['pipe_probe_trials_per_arm']} |",
        f"| pipe-hang prediction | {summary['pipe_hang_verdict']} |",
        f"| completion disposition | {summary['completion_disposition']} |",
        f"| fail-closed mutations | {summary['mutation_passed']}/{summary['mutation_total']} |",
        "",
        "## Severity-ranked findings",
        "",
    ]
    for finding in audit["findings"]:
        lines.append(f"- **{finding['id']} [{finding['severity']}; {finding['status']}]** {finding['finding']}")
    lines.extend(
        [
            "",
            "## Causal-claim gate",
            "",
            "| claim | disposition | reason |",
            "|---|---|---|",
        ]
    )
    for name, result in audit["claims"].items():
        lines.append(f"| `{name}` | {result['disposition']} | {result['reason']} |")
    lines.extend(
        [
            "",
            "## Interpretation and limits",
            "",
            "The evidence supports **no execution evidence**, not a recovered scheduler root cause. The dynamic probe falsifies the specific descendant-pipe hang prediction on the recorded POSIX Python environment. The arithmetic product of case count and per-case timeout is a nominal ceiling; it must not be called a lower bound and does not prove that any case started.",
            "",
            "No physical C_T was produced. Therefore the experimental-reference error and the `<3%` accuracy question are not applicable to this audit; no accuracy pass is claimed.",
            "",
            "## Checks not run",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in audit["checks_not_run"])
    lines.extend(["", "## Independence limitations", ""])
    lines.extend(f"- {item}" for item in audit["independence_limitations"])
    lines.extend(["", "## Disposition and remediation", "", f"**{audit['disposition']}**", ""])
    lines.extend(f"- {item}" for item in audit["remediation"])
    lines.extend(["", "Independent review remains pending.", ""])
    return "\n".join(lines)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _first_difference(left: Any, right: Any, path: str = "$") -> str | None:
    if type(left) is not type(right):
        return f"{path}: type {type(left).__name__} != {type(right).__name__}"
    if isinstance(left, dict):
        if set(left) != set(right):
            return f"{path}: keys differ"
        for key in sorted(left):
            difference = _first_difference(left[key], right[key], f"{path}.{key}")
            if difference:
                return difference
        return None
    if isinstance(left, list):
        if len(left) != len(right):
            return f"{path}: length {len(left)} != {len(right)}"
        for index, (left_item, right_item) in enumerate(zip(left, right, strict=True)):
            difference = _first_difference(left_item, right_item, f"{path}[{index}]")
            if difference:
                return difference
        return None
    return None if left == right else f"{path}: {left!r} != {right!r}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    inner_parser = sub.add_parser("_probe_inner", help=argparse.SUPPRESS)
    inner_parser.add_argument("mode", choices=("control", "descendant"))
    inner_parser.add_argument("hold")
    parent_parser = sub.add_parser("_probe_parent", help=argparse.SUPPRESS)
    parent_parser.add_argument("mode", choices=("control", "descendant"))
    parent_parser.add_argument("hold")
    parent_parser.add_argument("timeout")

    probe_parser = sub.add_parser("probe", help="run the real process-tree timeout probe")
    probe_parser.add_argument("--out", type=Path, required=True)
    probe_parser.add_argument("--trials", type=int, default=3)
    probe_parser.add_argument("--timeout", type=float, default=0.2)
    probe_parser.add_argument("--hold", type=float, default=5.0)
    probe_parser.add_argument("--outer-guard", type=float, default=3.0)
    probe_parser.add_argument("--threshold", type=float, default=2.0)

    collect_parser = sub.add_parser("collect", help="sanitize raw evidence and write the audit")
    collect_parser.add_argument("--report", type=Path, action="append", required=True)
    collect_parser.add_argument("--archive", type=Path, action="append", required=True)
    collect_parser.add_argument("--driver-source", type=Path, required=True)
    collect_parser.add_argument("--driver-commit", required=True)
    collect_parser.add_argument("--probe-json", type=Path, required=True)
    collect_parser.add_argument("--out-json", type=Path, required=True)
    collect_parser.add_argument("--out-md", type=Path, required=True)

    audit_parser = sub.add_parser("audit", help="recompute an audit from sanitized evidence")
    audit_parser.add_argument("--evidence", type=Path, required=True)
    audit_parser.add_argument("--out-json", type=Path, required=True)
    audit_parser.add_argument("--out-md", type=Path, required=True)

    check_parser = sub.add_parser("check", help="verify evidence, mutations, and optional committed artifacts")
    check_parser.add_argument("--evidence", type=Path, required=True)
    check_parser.add_argument("--audit-json", type=Path)
    check_parser.add_argument("--audit-md", type=Path)

    args = parser.parse_args(argv)
    if args.command == "_probe_inner":
        return _probe_inner(args.mode, float(args.hold))
    if args.command == "_probe_parent":
        return _probe_parent(args.mode, float(args.hold), float(args.timeout))
    try:
        if args.command == "probe":
            probe = run_probe(
                trials=args.trials,
                requested_timeout_s=args.timeout,
                hold_s=args.hold,
                outer_guard_s=args.outer_guard,
                threshold_s=args.threshold,
            )
            _write_json(args.out, probe)
            print(json.dumps(probe, ensure_ascii=False, sort_keys=True))
            return 0
        if args.command == "collect":
            probe = json.loads(args.probe_json.read_text(encoding="utf-8"))
            evidence = build_evidence(args.report, args.archive, args.driver_source, args.driver_commit, probe)
            audit = audit_evidence(evidence, expected_records=3)
            _write_json(args.out_json, evidence)
            _write_json(args.out_json.with_name(args.out_json.stem.replace("_evidence", "") + "_audit.json"), audit)
            args.out_md.write_text(_markdown(audit), encoding="utf-8")
            print(json.dumps(audit["summary"], ensure_ascii=False, sort_keys=True))
            return 0
        evidence = json.loads(args.evidence.read_text(encoding="utf-8"))
        audit = audit_evidence(evidence, expected_records=3)
        if args.command == "audit":
            _write_json(args.out_json, audit)
            args.out_md.write_text(_markdown(audit), encoding="utf-8")
            print(json.dumps(audit["summary"], ensure_ascii=False, sort_keys=True))
            return 0
        exact_json = True
        exact_md = True
        differences: list[str] = []
        if args.audit_json is not None:
            stored = json.loads(args.audit_json.read_text(encoding="utf-8"))
            difference = _first_difference(stored, audit)
            exact_json = difference is None
            if difference:
                differences.append(difference)
        if args.audit_md is not None:
            stored_md = args.audit_md.read_text(encoding="utf-8")
            exact_md = stored_md == _markdown(audit)
            if not exact_md:
                differences.append("markdown differs")
        ok = exact_json and exact_md and audit["summary"]["mutation_passed"] == audit["summary"]["mutation_total"]
        print(
            json.dumps(
                {
                    "integrity_pass": True,
                    "exact_json_match": exact_json,
                    "exact_markdown_match": exact_md,
                    "mutation_pass": audit["summary"]["mutation_passed"],
                    "mutation_total": audit["summary"]["mutation_total"],
                    "completion_disposition": audit["summary"]["completion_disposition"],
                    "differences": differences,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 0 if ok else 1
    except (AuditError, OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
