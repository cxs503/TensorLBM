#!/usr/bin/env python3
"""Strict receipt evidence gate for SITE_ADAPT T14 retests.

The original T14 receipt validator checks the execution metadata but accepts
numeric type aliases, naive/non-UTC timestamps, unknown fields, and stream files
through symbolic or hard links.  This gate keeps the original checks and adds a
closed schema, exact integer/boolean types, explicit UTC timestamps, and
single-link no-follow snapshots for captured streams.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import re
from pathlib import Path
from typing import Any

SCHEMA = "siteadapt-t14-strict-receipt-gate/1"
TASK_KEY = "theme-siteadapt-1230-2130-92"
ROOT = Path(__file__).resolve().parents[1]
BASE_TOOL = ROOT / "tools" / "theme-siteadapt-1229-1820-70_retest_gate.py"
SNAPSHOT_TOOL = ROOT / "tools" / "theme-siteadapt-1230-1929-02_t14_snapshot_gate.py"

ALLOWED_ROOT_FIELDS = frozenset(
    {
        "schema_version",
        "execution_mode",
        "argv",
        "command_sha256",
        "node_class",
        "mem_total_kb",
        "mem_total_gb_decimal",
        "threshold_kb",
        "affinity_cpus",
        "started_utc",
        "finished_utc",
        "wall_s",
        "rc",
        "timed_out",
        "descendant_cleanup",
        "stdout",
        "stderr",
        "launch_error_type",
    }
)
STREAM_FIELDS = frozenset({"file", "bytes", "sha256"})
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE = _load("t14_strict_receipt_base", BASE_TOOL)
SNAPSHOT = _load("t14_strict_receipt_snapshot", SNAPSHOT_TOOL)


def _finding(code: str, path: str, message: str) -> dict[str, str]:
    return {"severity": "ERROR", "code": code, "path": path, "message": message}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _utc(value: Any) -> dt.datetime:
    if not isinstance(value, str):
        raise ValueError("timestamp must be a string")
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() != dt.timedelta(0):
        raise ValueError("timestamp must carry an explicit UTC offset")
    return parsed.astimezone(dt.timezone.utc)


def _valid_stream_name(value: Any) -> bool:
    return (
        isinstance(value, str)
        and value not in {"", ".", ".."}
        and "/" not in value
        and "\\" not in value
        and "\x00" not in value
        and Path(value).name == value
    )


def _read_snapshot(path: str | Path) -> tuple[bytes | None, dict[str, Any] | None, str | None]:
    """Read one regular single-link file and bind bytes to its snapshot metadata."""
    file_fd: int | None = None
    dir_fd: int | None = None
    check_fd: int | None = None
    check_dir: int | None = None
    try:
        file_fd, dir_fd, _name, before = SNAPSHOT._open_snapshot(path)
        raw = SNAPSHOT._read_once(file_fd)
        after = os.fstat(file_fd)
        if SNAPSHOT._identity(after) != SNAPSHOT._identity(before):
            raise SNAPSHOT.SnapshotError(
                "source_changed_during_read",
                "file metadata changed while its bytes were being read",
                SNAPSHOT._snapshot_record(after),
            )
        check_fd, check_dir, _check_name, current = SNAPSHOT._open_snapshot(path)
        if SNAPSHOT._identity(current) != SNAPSHOT._identity(before):
            raise SNAPSHOT.SnapshotError(
                "source_changed_during_read",
                "source path no longer resolves to the snapshot that was read",
                SNAPSHOT._snapshot_record(current),
            )
        digest = hashlib.sha256(raw).hexdigest()
        return raw, SNAPSHOT._snapshot_record(before, digest), None
    except SNAPSHOT.SnapshotError as exc:
        return None, exc.snapshot or None, exc.code
    except OSError as exc:
        return None, None, f"snapshot_read_failed:{type(exc).__name__}"
    finally:
        if check_fd is not None:
            os.close(check_fd)
        if check_dir is not None:
            os.close(check_dir)
        if file_fd is not None:
            os.close(file_fd)
        if dir_fd is not None:
            os.close(dir_fd)


def _stream_snapshot_code(code: str) -> str:
    if code == "source_symlink":
        return "stream_symlink"
    if code == "source_hardlinked":
        return "stream_hardlinked"
    return "stream_snapshot_invalid"


def _invalid_json_result(source: str, message: str, digest: str | None = None) -> dict[str, Any]:
    return {
        "source": source,
        "schema": SCHEMA,
        "passed": False,
        "findings": [_finding("invalid_json", "$", message)],
        "source_sha256": digest,
        "source_snapshot": None,
        "strict_findings": [],
    }


def validate_receipt(receipt: Any, receipt_dir: str | Path | None = None) -> dict[str, Any]:
    """Validate a receipt without allowing the base gate to follow stream links."""
    base_result = BASE.validate_receipt(receipt, None)
    findings = copy.deepcopy(base_result.get("findings", []))
    strict: list[dict[str, str]] = []
    stream_snapshots: dict[str, Any] = {}

    if not isinstance(receipt, dict):
        findings.extend(strict)
        errors = [finding for finding in findings if finding.get("severity") == "ERROR"]
        return {
            **base_result,
            "schema": SCHEMA,
            "passed": not errors,
            "findings": findings,
            "strict_findings": strict,
            "stream_snapshots": stream_snapshots,
        }

    unknown_root = sorted(set(receipt) - ALLOWED_ROOT_FIELDS)
    if unknown_root:
        strict.append(_finding("unknown_root_field", "$", f"unknown receipt fields: {unknown_root}"))

    for field, minimum in (("mem_total_kb", 1), ("threshold_kb", 1), ("affinity_cpus", 1)):
        value = receipt.get(field)
        if type(value) is not int:
            strict.append(_finding(f"{field}_type", f"$.{field}", f"{field} must be an integer"))
        elif value < minimum:
            strict.append(_finding(f"{field}_range", f"$.{field}", f"{field} must be >= {minimum}"))

    rc = receipt.get("rc")
    if type(rc) is not int:
        strict.append(_finding("rc_type", "$.rc", "rc must be an integer"))
    elif rc != 0:
        strict.append(_finding("nonzero_rc", "$.rc", "receipt requires rc=0"))

    mem_kb = receipt.get("mem_total_kb")
    mem_gb = _number(receipt.get("mem_total_gb_decimal"))
    if mem_gb is None or mem_gb <= 0.0:
        strict.append(_finding("invalid_mem_total_gb", "$.mem_total_gb_decimal", "value must be a finite positive number"))
    elif type(mem_kb) is int and mem_kb > 0:
        expected = float(mem_kb) / 1.0e6
        if not math.isclose(mem_gb, expected, rel_tol=1.0e-12, abs_tol=1.0e-12):
            strict.append(
                _finding(
                    "mem_total_gb_mismatch",
                    "$.mem_total_gb_decimal",
                    f"stored={mem_gb:.12g}, recomputed={expected:.12g}",
                )
            )

    for field in ("started_utc", "finished_utc"):
        try:
            _utc(receipt.get(field))
        except (ValueError, TypeError):
            strict.append(_finding("non_utc_timestamp", f"$.{field}", "timestamp must be ISO-8601 with explicit UTC offset"))

    if "launch_error_type" in receipt and not isinstance(receipt["launch_error_type"], str):
        strict.append(_finding("launch_error_type_type", "$.launch_error_type", "launch_error_type must be a string"))

    cleanup = receipt.get("descendant_cleanup")
    if isinstance(cleanup, dict):
        unknown_cleanup = sorted(set(cleanup) - {"subreaper_enabled", "remaining_new_children"})
        if unknown_cleanup:
            strict.append(
                _finding(
                    "unknown_cleanup_field",
                    "$.descendant_cleanup",
                    f"unknown cleanup fields: {unknown_cleanup}",
                )
            )

    stream_names: list[str] = []
    for stream in ("stdout", "stderr"):
        meta = receipt.get(stream)
        if not isinstance(meta, dict):
            continue
        path = f"$.{stream}"
        unknown_stream = sorted(set(meta) - STREAM_FIELDS)
        if unknown_stream:
            strict.append(_finding("unknown_stream_field", path, f"unknown stream fields: {unknown_stream}"))
        name = meta.get("file")
        if not _valid_stream_name(name):
            strict.append(_finding("invalid_stream_name", f"{path}.file", "stream file must be a plain basename"))
        else:
            stream_names.append(str(name))
        byte_count = meta.get("bytes")
        if type(byte_count) is not int:
            strict.append(_finding("stream_bytes_type", f"{path}.bytes", "stream byte count must be an integer"))
        elif byte_count < 0:
            strict.append(_finding("stream_bytes_range", f"{path}.bytes", "stream byte count must be non-negative"))
        digest = meta.get("sha256")
        if not isinstance(digest, str) or SHA256_RE.fullmatch(digest) is None:
            strict.append(_finding("stream_sha256_format", f"{path}.sha256", "stream hash must be 64 lowercase hexadecimal characters"))

    if len(stream_names) == 2 and stream_names[0] == stream_names[1]:
        strict.append(_finding("stream_files_not_distinct", "$.stderr.file", "stdout and stderr must use distinct files"))

    if receipt_dir is not None:
        root = Path(receipt_dir)
        for stream in ("stdout", "stderr"):
            meta = receipt.get(stream)
            if not isinstance(meta, dict) or not _valid_stream_name(meta.get("file")):
                continue
            name = str(meta["file"])
            raw, snapshot, error_code = _read_snapshot(root / name)
            if error_code is not None:
                strict.append(
                    _finding(
                        _stream_snapshot_code(error_code),
                        f"$.{stream}.file",
                        f"stream snapshot rejected: {error_code}",
                    )
                )
                continue
            if raw is None or snapshot is None:
                strict.append(_finding("stream_snapshot_invalid", f"$.{stream}.file", "stream snapshot was not read"))
                continue
            stream_snapshots[stream] = snapshot
            if type(meta.get("bytes")) is int and len(raw) != meta["bytes"]:
                strict.append(
                    _finding(
                        "stream_size_mismatch",
                        f"$.{stream}.bytes",
                        f"captured stream size={len(raw)}, receipt={meta['bytes']}",
                    )
                )
            actual_digest = hashlib.sha256(raw).hexdigest()
            if meta.get("sha256") != actual_digest:
                strict.append(
                    _finding(
                        "stream_hash_mismatch",
                        f"$.{stream}.sha256",
                        f"captured stream hash={actual_digest}, receipt={meta.get('sha256')!r}",
                    )
                )

    findings.extend(strict)
    errors = [finding for finding in findings if finding.get("severity") == "ERROR"]
    return {
        **base_result,
        "schema": SCHEMA,
        "passed": not errors,
        "findings": findings,
        "strict_findings": strict,
        "stream_snapshots": stream_snapshots,
    }


def validate_receipt_file(
    path: str | Path,
    receipt_dir: str | Path | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate a receipt JSON file from one no-follow snapshot."""
    source = Path(path).as_posix()
    raw, snapshot, error_code = _read_snapshot(path)
    if error_code is not None or raw is None:
        result = _invalid_json_result(source, f"receipt snapshot rejected: {error_code}")
        result["source_snapshot"] = snapshot
        return result
    digest = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8")
        data = json.loads(
            text,
            object_pairs_hook=BASE._reject_duplicate_keys,
            parse_constant=BASE._reject_json_constant,
        )
    except (UnicodeError, ValueError, TypeError) as exc:
        return _invalid_json_result(source, f"strict JSON parse failed: {type(exc).__name__}: {exc}", digest)

    result = validate_receipt(data, receipt_dir)
    result["source"] = source
    result["source_sha256"] = digest
    result["source_snapshot"] = snapshot
    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or expected_sha256.lower() != digest:
            result["findings"].append(
                _finding("source_hash_mismatch", "$", f"expected={expected_sha256!r}, actual={digest}")
            )
            result["passed"] = False
    result["passed"] = not any(finding.get("severity") == "ERROR" for finding in result["findings"])
    return result


def _write_json(path: str | Path, data: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)


def _write_md(path: str | Path, report: dict[str, Any]) -> None:
    lines = [
        "# T14 strict receipt evidence check",
        "",
        f"- Passed: `{report['passed']}`",
        f"- Source SHA-256: `{report.get('source_sha256')}`",
        f"- Error findings: {sum(1 for finding in report['findings'] if finding.get('severity') == 'ERROR')}",
        "",
        "| severity | code | path | message |",
        "|---|---|---|---|",
    ]
    for finding in report["findings"]:
        message = str(finding.get("message", "")).replace("|", "\\|")
        lines.append(
            f"| {finding.get('severity', '')} | {finding.get('code', '')} | "
            f"`{finding.get('path', '')}` | {message} |"
        )
    lines.extend(["", "Independent review remains pending.", ""])
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    check = subparsers.add_parser("check", help="validate one receipt and its captured streams")
    check.add_argument("--receipt", required=True)
    check.add_argument("--receipt-dir")
    check.add_argument("--expected-sha256")
    check.add_argument("--out", required=True)
    check.add_argument("--md", required=True)
    args = parser.parse_args(argv)

    receipt_dir = args.receipt_dir if args.receipt_dir is not None else Path(args.receipt).parent
    report = validate_receipt_file(args.receipt, receipt_dir, args.expected_sha256)
    _write_json(args.out, report)
    _write_md(args.md, report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
