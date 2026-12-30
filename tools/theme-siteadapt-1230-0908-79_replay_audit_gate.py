#!/usr/bin/env python3
"""Strict provenance and receipt gate for wheel-smoke replay-audit evidence."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "benchmarks" / "theme-siteadapt-1230-0737-20_replay_evidence_audit.py"
SCHEMA_VERSION = "1.0"
SUITE_NAME = "tensorlbm.torch_wheel_smoke.replay_evidence_audit"
MAX_EVIDENCE_BYTES = 5 * 1024 * 1024

ROOT_KEYS = {
    "schema_version",
    "suite",
    "subject",
    "environment",
    "baseline_evidence",
    "controls",
    "mutations",
    "actual_old_cli",
    "strict_cli",
    "summary",
}
SUBJECT_KEYS = {"commit", "files", "git_available"}
SUBJECT_FILES = (
    "benchmarks/theme-siteadapt-1230-0737-20_replay_evidence_audit.py",
    "tools/theme-siteadapt-1230-0737-20_replay_evidence_gate.py",
    "tools/theme_siteadapt_1229_1625_80_wheel_smoke.py",
    "tools/theme_siteadapt_1229_1809_61_wheel_smoke_audit.py",
    "tools/theme_siteadapt_1229_2107_05_wheel_smoke_replay_audit.py",
)
ENVIRONMENT_KEYS = {
    "python_version",
    "torch_version",
    "numpy_version",
    "tensorlbm_version",
    "torch_num_threads",
}
CONTROL_KEYS = {"id", "accepted", "error", "mismatches"}
MUTATION_KEYS = {
    "id",
    "severity",
    "description",
    "old_check_accepted",
    "old_check_error",
    "strict_accepted",
    "strict_error",
    "strict_mismatches",
}
CLI_RUN_KEYS = {"id", "returncode", "stdout", "stderr_tail"}
STRICT_CLI_RUN_KEYS = {"returncode", "stdout", "stderr_tail"}
OLD_CLI_STDOUT_KEYS = {"checked_mutations", "mismatches", "ok"}
STRICT_CLI_KEYS = {"real", "representative_mutation"}
STRICT_REAL_STDOUT_KEYS = {"checked_mutations", "evidence_sha256", "mismatches", "ok"}
STRICT_MUTATION_STDOUT_KEYS = {"error", "mismatches", "ok"}
SUMMARY_KEYS = {
    "mutation_count",
    "old_check_accepted_count",
    "old_check_crash_count",
    "actual_old_cli_count",
    "actual_old_cli_accepted_count",
    "strict_rejected_count",
    "control_count",
    "strict_control_accepted_count",
    "strict_cli_real_returncode",
    "strict_cli_mutation_returncode",
    "all_old_accepted",
    "all_strict_rejected",
    "all_controls_accepted",
}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load required module: {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


AUDIT = _load_module("theme_siteadapt_1230_0908_79_subject_audit", AUDIT_PATH)
BASELINE_GATE = AUDIT.GATE


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _exact_keys(value: Any, expected: set[str], field: str) -> dict[str, Any]:
    _require(type(value) is dict, f"{field} must be an object")
    actual = set(value)
    _require(
        actual == expected,
        f"{field} fields: missing={sorted(expected - actual)}, extra={sorted(actual - expected)}",
    )
    return value


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_bool(value: Any) -> bool:
    return type(value) is bool


def _is_sha256(value: Any) -> bool:
    return type(value) is str and SHA256_RE.fullmatch(value) is not None


def _is_commit(value: Any) -> bool:
    return type(value) is str and COMMIT_RE.fullmatch(value) is not None


def _nonempty_string(value: Any) -> bool:
    return type(value) is str and bool(value.strip())


def _string_list(value: Any, field: str, *, nonempty: bool = False) -> list[str]:
    _require(type(value) is list, f"{field} must be a list")
    _require(not nonempty or bool(value), f"{field} must not be empty")
    _require(all(_nonempty_string(item) for item in value), field)
    return value


def _no_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        _require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant: {value}")


def _ensure_finite_json(value: Any, path: str = "$") -> None:
    if type(value) is float:
        _require(math.isfinite(value), f"{path} must be finite")
    elif type(value) is dict:
        for key, item in value.items():
            _ensure_finite_json(item, f"{path}.{key}")
    elif type(value) is list:
        for index, item in enumerate(value):
            _ensure_finite_json(item, f"{path}[{index}]")


def parse_evidence_strict(raw: bytes) -> dict[str, Any]:
    """Parse one finite, duplicate-free JSON object from exact bytes."""

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("evidence must be UTF-8") from exc
    value = json.loads(
        text,
        object_pairs_hook=_no_duplicate_pairs,
        parse_constant=_reject_constant,
    )
    _require(type(value) is dict, "evidence root must be an object")
    _ensure_finite_json(value)
    return value


def read_evidence_strict(path: Path) -> tuple[dict[str, Any], bytes]:
    """Read a bounded regular file once and return the parsed object and raw bytes."""

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"evidence path must be a regular non-symbolic file: {exc}") from exc
    try:
        metadata = os.fstat(descriptor)
        _require(stat.S_ISREG(metadata.st_mode), "evidence path must be a regular file")
        _require(
            0 < metadata.st_size <= MAX_EVIDENCE_BYTES,
            "evidence size is outside the allowed range",
        )
        chunks: list[bytes] = []
        remaining = MAX_EVIDENCE_BYTES + 1
        while remaining > 0:
            chunk = os.read(descriptor, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        _require(0 < len(raw) <= MAX_EVIDENCE_BYTES, "evidence size is outside the allowed range")
    finally:
        os.close(descriptor)
    return parse_evidence_strict(raw), raw


def load_evidence_strict(path: Path) -> dict[str, Any]:
    """Load one unambiguous, finite JSON evidence object."""

    value, _raw = read_evidence_strict(path)
    return value


def source_identity() -> dict[str, Any]:
    """Return the last commit touching the five bound sources and their hashes."""

    try:
        completed = subprocess.run(
            ["git", "log", "-1", "--format=%H", "--", *SUBJECT_FILES],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"unable to determine source commit: {type(exc).__name__}") from exc
    commit = completed.stdout.strip()
    _require(_is_commit(commit), "source commit must be a full lowercase commit id")
    files = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in SUBJECT_FILES
    }
    return {"commit": commit, "files": files, "git_available": True}


def canonicalize_fresh(evidence: dict[str, Any]) -> dict[str, Any]:
    """Bind a fresh audit result to the stable source commit, not the current HEAD."""

    changed = copy.deepcopy(evidence)
    changed["subject"] = source_identity()
    return changed


def _validate_subject(subject: Any) -> None:
    subject = _exact_keys(subject, SUBJECT_KEYS, "subject")
    _require(_is_commit(subject["commit"]), "subject.commit must be a full lowercase commit id")
    _require(subject["git_available"] is True, "subject.git_available must be true")
    files = _exact_keys(subject["files"], set(SUBJECT_FILES), "subject.files")
    for name, digest in files.items():
        _require(_is_sha256(digest), f"subject.files.{name} must be a SHA-256 digest")
    expected = source_identity()
    mismatches = BASELINE_GATE._typed_equal(expected, subject, "subject")
    _require(not mismatches, "; ".join(mismatches))


def _validate_environment(environment: Any, baseline: dict[str, Any]) -> None:
    environment = _exact_keys(environment, ENVIRONMENT_KEYS, "environment")
    for key in ("python_version", "torch_version", "numpy_version", "tensorlbm_version"):
        _require(_nonempty_string(environment[key]), f"environment.{key}")
    _require(
        _is_int(environment["torch_num_threads"]) and environment["torch_num_threads"] == 1,
        "environment.torch_num_threads must be integer 1",
    )
    expected = baseline["baseline"]["environment"]
    mismatches = BASELINE_GATE._typed_equal(expected, environment, "environment")
    _require(not mismatches, "; ".join(mismatches))


def _validate_controls(controls: Any) -> None:
    _require(type(controls) is list and len(controls) == 4, "controls count")
    expected_ids = ["real_evidence", "timestamp_shift", "duration_rescale", "format_key_order"]
    for index, (row, expected_id) in enumerate(zip(controls, expected_ids)):
        field = f"controls[{index}]"
        row = _exact_keys(row, CONTROL_KEYS, field)
        _require(row["id"] == expected_id, f"{field}.id order")
        _require(row["accepted"] is True, f"{field}.accepted must be true")
        _require(row["error"] is None, f"{field}.error must be null")
        _require(type(row["mismatches"]) is list and row["mismatches"] == [], f"{field}.mismatches")


def _validate_mutations(rows: Any) -> None:
    _require(type(rows) is list and len(rows) == len(AUDIT.MUTATIONS), "mutations count")
    for index, (row, expected) in enumerate(zip(rows, AUDIT.MUTATIONS)):
        field = f"mutations[{index}]"
        row = _exact_keys(row, MUTATION_KEYS, field)
        _require(row["id"] == expected.identifier, f"{field}.id order")
        _require(row["severity"] == expected.severity, f"{field}.severity")
        _require(row["description"] == expected.description, f"{field}.description")
        _require(row["old_check_accepted"] is True, f"{field}.old_check_accepted must be true")
        _require(row["old_check_error"] is None, f"{field}.old_check_error must be null")
        _require(row["strict_accepted"] is False, f"{field}.strict_accepted must be false")
        _require(
            _nonempty_string(row["strict_error"]) and row["strict_error"].startswith("ValueError:"),
            f"{field}.strict_error",
        )
        _string_list(row["strict_mismatches"], f"{field}.strict_mismatches")


def _validate_old_cli_row(row: Any, expected_id: str, index: int) -> None:
    field = f"actual_old_cli[{index}]"
    row = _exact_keys(row, CLI_RUN_KEYS, field)
    _require(row["id"] == expected_id, f"{field}.id order")
    _require(_is_int(row["returncode"]) and row["returncode"] == 0, f"{field}.returncode")
    _require(type(row["stderr_tail"]) is str, f"{field}.stderr_tail")
    stdout = _exact_keys(row["stdout"], OLD_CLI_STDOUT_KEYS, f"{field}.stdout")
    _require(_is_int(stdout["checked_mutations"]) and stdout["checked_mutations"] == 12, f"{field}.stdout.checked_mutations")
    _require(type(stdout["mismatches"]) is list and stdout["mismatches"] == [], f"{field}.stdout.mismatches")
    _require(stdout["ok"] is True, f"{field}.stdout.ok")


def _validate_actual_old_cli(rows: Any) -> None:
    _require(type(rows) is list and len(rows) == len(AUDIT.ACTUAL_OLD_CLI_IDS), "actual_old_cli count")
    for index, (row, expected_id) in enumerate(zip(rows, AUDIT.ACTUAL_OLD_CLI_IDS)):
        _validate_old_cli_row(row, expected_id, index)


def _baseline_payload_hash(baseline_evidence: dict[str, Any]) -> str:
    payload = (json.dumps(baseline_evidence, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_strict_cli(strict_cli: Any, baseline_evidence: dict[str, Any]) -> None:
    strict_cli = _exact_keys(strict_cli, STRICT_CLI_KEYS, "strict_cli")
    real = _exact_keys(strict_cli["real"], STRICT_CLI_RUN_KEYS, "strict_cli.real")
    _require(_is_int(real["returncode"]) and real["returncode"] == 0, "strict_cli.real.returncode")
    _require(type(real["stderr_tail"]) is str, "strict_cli.real.stderr_tail")
    stdout = _exact_keys(real["stdout"], STRICT_REAL_STDOUT_KEYS, "strict_cli.real.stdout")
    _require(_is_int(stdout["checked_mutations"]) and stdout["checked_mutations"] == 12, "strict_cli.real.stdout.checked_mutations")
    _require(_is_sha256(stdout["evidence_sha256"]), "strict_cli.real.stdout.evidence_sha256")
    _require(
        stdout["evidence_sha256"] == _baseline_payload_hash(baseline_evidence),
        "strict_cli.real.stdout.evidence_sha256 does not match baseline evidence bytes",
    )
    _require(type(stdout["mismatches"]) is list and stdout["mismatches"] == [], "strict_cli.real.stdout.mismatches")
    _require(stdout["ok"] is True, "strict_cli.real.stdout.ok")

    mutation = _exact_keys(
        strict_cli["representative_mutation"], STRICT_CLI_RUN_KEYS, "strict_cli.representative_mutation"
    )
    _require(
        _is_int(mutation["returncode"]) and mutation["returncode"] == 1,
        "strict_cli.representative_mutation.returncode",
    )
    _require(type(mutation["stderr_tail"]) is str, "strict_cli.representative_mutation.stderr_tail")
    stdout = _exact_keys(
        mutation["stdout"], STRICT_MUTATION_STDOUT_KEYS, "strict_cli.representative_mutation.stdout"
    )
    _require(
        _nonempty_string(stdout["error"]) and stdout["error"].startswith("ValueError:"),
        "strict_cli.representative_mutation.stdout.error",
    )
    _require(
        type(stdout["mismatches"]) is list and stdout["mismatches"] == [],
        "strict_cli.representative_mutation.stdout.mismatches",
    )
    _require(stdout["ok"] is False, "strict_cli.representative_mutation.stdout.ok")


def _expected_summary(evidence: dict[str, Any]) -> dict[str, Any]:
    rows = evidence["mutations"]
    controls = evidence["controls"]
    old_cli = evidence["actual_old_cli"]
    return {
        "mutation_count": len(rows),
        "old_check_accepted_count": sum(row["old_check_accepted"] for row in rows),
        "old_check_crash_count": sum(row["old_check_error"] is not None for row in rows),
        "actual_old_cli_count": len(old_cli),
        "actual_old_cli_accepted_count": sum(row["returncode"] == 0 for row in old_cli),
        "strict_rejected_count": sum(not row["strict_accepted"] for row in rows),
        "control_count": len(controls),
        "strict_control_accepted_count": sum(row["accepted"] for row in controls),
        "strict_cli_real_returncode": evidence["strict_cli"]["real"]["returncode"],
        "strict_cli_mutation_returncode": evidence["strict_cli"]["representative_mutation"]["returncode"],
        "all_old_accepted": all(row["old_check_accepted"] for row in rows),
        "all_strict_rejected": all(not row["strict_accepted"] for row in rows),
        "all_controls_accepted": all(row["accepted"] for row in controls),
    }


def _validate_summary(summary: Any, evidence: dict[str, Any]) -> None:
    summary = _exact_keys(summary, SUMMARY_KEYS, "summary")
    expected = _expected_summary(evidence)
    mismatches = BASELINE_GATE._typed_equal(expected, summary, "summary")
    _require(not mismatches, "; ".join(mismatches))
    _require(summary["all_old_accepted"] is True, "summary.all_old_accepted must be true")
    _require(summary["all_strict_rejected"] is True, "summary.all_strict_rejected must be true")
    _require(summary["all_controls_accepted"] is True, "summary.all_controls_accepted must be true")


def validate_evidence_strict(evidence: dict[str, Any]) -> None:
    """Validate the complete top-level replay-audit evidence and source binding."""

    evidence = _exact_keys(evidence, ROOT_KEYS, "evidence")
    _require(evidence["schema_version"] == SCHEMA_VERSION, "schema_version")
    _require(evidence["suite"] == SUITE_NAME, "suite")
    _validate_subject(evidence["subject"])
    BASELINE_GATE.validate_evidence_strict(evidence["baseline_evidence"])
    _validate_environment(evidence["environment"], evidence["baseline_evidence"])
    _validate_controls(evidence["controls"])
    _validate_mutations(evidence["mutations"])
    _validate_actual_old_cli(evidence["actual_old_cli"])
    _validate_strict_cli(evidence["strict_cli"], evidence["baseline_evidence"])
    _validate_summary(evidence["summary"], evidence)


def stable_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    """Remove only clocks and the hashes that are validated against those clocks."""

    stable = copy.deepcopy(evidence)
    baseline = stable["baseline_evidence"]
    report = baseline["baseline"]
    for key in ("started_at", "finished_at", "duration_s"):
        report.pop(key, None)
    for row in report["checks"]:
        row.pop("duration_s", None)
    baseline["cli"].pop("stdout_sha256", None)
    baseline["cli"].pop("file_sha256", None)
    stable["strict_cli"]["real"]["stdout"].pop("evidence_sha256", None)
    return stable


def compare_evidence(saved: dict[str, Any], fresh: dict[str, Any]) -> list[str]:
    """Compare every stable claim against a fresh audit result."""

    validate_evidence_strict(saved)
    validate_evidence_strict(fresh)
    return BASELINE_GATE._typed_equal(stable_evidence(saved), stable_evidence(fresh), "evidence")


def check_evidence(
    path: Path,
    *,
    fresh_factory: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Replay and compare saved evidence while hashing the exact bytes validated."""

    saved, raw = read_evidence_strict(path)
    validate_evidence_strict(saved)
    factory = fresh_factory or AUDIT.run_audit
    fresh = canonicalize_fresh(factory())
    mismatches = compare_evidence(saved, fresh)
    return {
        "ok": not mismatches,
        "mismatches": mismatches,
        "checked_mutations": len(fresh["mutations"]),
        "evidence_sha256": hashlib.sha256(raw).hexdigest(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, required=True, help="replay and strictly compare saved evidence")
    args = parser.parse_args(argv)
    try:
        result = check_evidence(args.check)
    except Exception as exc:
        result = {
            "ok": False,
            "mismatches": [],
            "error": f"{type(exc).__name__}: {exc}",
        }
        sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return 1
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
