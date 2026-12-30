#!/usr/bin/env python3
"""Strict, replay-bound evidence gate for torch-wheel smoke audit artifacts."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
REPLAY_PATH = ROOT / "tools" / "theme_siteadapt_1229_2107_05_wheel_smoke_replay_audit.py"
SCHEMA_VERSION = "1.0"
SUITE_NAME = "tensorlbm.torch_wheel_smoke.replay_audit"
MAX_EVIDENCE_BYTES = 5 * 1024 * 1024

ROOT_KEYS = {
    "schema_version",
    "suite",
    "subject",
    "baseline",
    "baseline_replay",
    "cli",
    "mutations",
    "thread_control",
    "summary",
}
SUBJECT_KEYS = {"commit", "files", "subject_suite", "strict_suite"}
SUBJECT_FILES = {
    "tools/theme_siteadapt_1229_1625_80_wheel_smoke.py",
    "tools/theme_siteadapt_1229_1809_61_wheel_smoke_audit.py",
}
BASELINE_REPLAY_KEYS = {"accepted", "error", "mismatches"}
CLI_KEYS = {
    "returncode",
    "stdout_sha256",
    "file_sha256",
    "stdout_file_bytes_equal",
    "stderr_bytes",
}
MUTATION_KEYS = {
    "id",
    "severity",
    "description",
    "strict_validator_accepted",
    "strict_validator_error",
    "replay_accepted",
    "replay_error",
    "replay_mismatches",
}
THREAD_KEYS = {
    "threads",
    "replay_accepted",
    "replay_error",
    "mismatches",
    "cross_thread_rejected",
    "cross_thread_error",
}
SUMMARY_KEYS = {
    "baseline_overall",
    "baseline_passed",
    "baseline_mismatch_count",
    "mutation_count",
    "strict_accepted_count",
    "replay_rejected_count",
    "all_replay_rejected",
    "stdout_file_bytes_equal",
    "thread_control_passed",
    "cross_thread_rejected",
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


REPLAY = _load_module("theme_siteadapt_1230_0737_20_replay", REPLAY_PATH)
STRICT = REPLAY.STRICT
MUTATION_IDS = tuple(item.identifier for item in REPLAY.MUTATIONS)
MUTATION_SEVERITY = {item.identifier: item.severity for item in REPLAY.MUTATIONS}
MUTATION_DESCRIPTION = {item.identifier: item.description for item in REPLAY.MUTATIONS}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _exact_keys(value: Any, expected: set[str], field: str) -> dict[str, Any]:
    _require(type(value) is dict, f"{field} must be an object")
    actual = set(value)
    _require(actual == expected, f"{field} fields: missing={sorted(expected - actual)}, extra={sorted(actual - expected)}")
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


def _typed_equal(expected: Any, actual: Any, path: str = "$") -> list[str]:
    """Type-sensitive recursive equality; bool is never equal to int here."""

    if type(expected) is not type(actual):
        return [f"{path}: type {type(expected).__name__} != {type(actual).__name__}"]
    if type(expected) is dict:
        mismatches: list[str] = []
        if set(expected) != set(actual):
            mismatches.append(f"{path}: keys {sorted(expected)} != {sorted(actual)}")
        for key in sorted(set(expected) & set(actual)):
            mismatches.extend(_typed_equal(expected[key], actual[key], f"{path}.{key}"))
        return mismatches
    if type(expected) is list:
        mismatches = []
        if len(expected) != len(actual):
            mismatches.append(f"{path}: length {len(expected)} != {len(actual)}")
        for index, (left, right) in enumerate(zip(expected, actual)):
            mismatches.extend(_typed_equal(left, right, f"{path}[{index}]"))
        return mismatches
    if expected != actual:
        return [f"{path}: {expected!r} != {actual!r}"]
    return []


def _ensure_finite_json(value: Any, path: str = "$") -> None:
    if type(value) is float:
        _require(math.isfinite(value), f"{path} must be finite")
    elif type(value) is dict:
        for key, item in value.items():
            _ensure_finite_json(item, f"{path}.{key}")
    elif type(value) is list:
        for index, item in enumerate(value):
            _ensure_finite_json(item, f"{path}[{index}]")


def _no_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        _require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant: {value}")


def load_evidence_strict(path: Path) -> dict[str, Any]:
    """Load one unambiguous, finite JSON evidence object."""

    _require(not path.is_symlink(), "evidence path must not be a symbolic link")
    _require(path.is_file(), "evidence path must be a regular file")
    size = path.stat().st_size
    _require(0 < size <= MAX_EVIDENCE_BYTES, "evidence size is outside the allowed range")
    raw = path.read_bytes()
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


def _validate_subject(subject: Any) -> None:
    subject = _exact_keys(subject, SUBJECT_KEYS, "subject")
    _require(_is_commit(subject["commit"]), "subject.commit must be a full lowercase commit id")
    _require(subject["subject_suite"] == REPLAY.SUBJECT.SUITE_NAME, "subject.subject_suite")
    _require(subject["strict_suite"] == REPLAY.STRICT.AUDIT_SUITE, "subject.strict_suite")
    files = _exact_keys(subject["files"], SUBJECT_FILES, "subject.files")
    for name, digest in files.items():
        _require(_is_sha256(digest), f"subject.files.{name} must be a SHA-256 digest")


def _validate_baseline_replay(replay: Any) -> None:
    replay = _exact_keys(replay, BASELINE_REPLAY_KEYS, "baseline_replay")
    _require(replay["accepted"] is True, "baseline_replay.accepted must be true")
    _require(replay["error"] is None, "baseline_replay.error must be null")
    _require(type(replay["mismatches"]) is list and replay["mismatches"] == [], "baseline_replay.mismatches must be empty")


def _validate_cli(cli: Any, baseline: dict[str, Any]) -> None:
    cli = _exact_keys(cli, CLI_KEYS, "cli")
    _require(_is_int(cli["returncode"]) and cli["returncode"] == 0, "cli.returncode must be integer zero")
    _require(_is_sha256(cli["stdout_sha256"]), "cli.stdout_sha256 must be a SHA-256 digest")
    _require(_is_sha256(cli["file_sha256"]), "cli.file_sha256 must be a SHA-256 digest")
    payload = (json.dumps(baseline, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    expected_hash = hashlib.sha256(payload).hexdigest()
    _require(cli["stdout_sha256"] == expected_hash, "cli.stdout_sha256 does not match baseline bytes")
    _require(cli["file_sha256"] == expected_hash, "cli.file_sha256 does not match baseline bytes")
    _require(cli["stdout_sha256"] == cli["file_sha256"], "cli stdout/file hashes must match")
    _require(cli["stdout_file_bytes_equal"] is True, "cli.stdout_file_bytes_equal must be true")
    _require(_is_int(cli["stderr_bytes"]) and cli["stderr_bytes"] >= 0, "cli.stderr_bytes must be a non-negative integer")


def _validate_mutations(rows: Any) -> None:
    _require(type(rows) is list and len(rows) == len(MUTATION_IDS), "mutations count")
    for index, (row, expected_id) in enumerate(zip(rows, MUTATION_IDS)):
        field = f"mutations[{index}]"
        row = _exact_keys(row, MUTATION_KEYS, field)
        _require(row["id"] == expected_id, f"{field}.id order")
        _require(row["severity"] == MUTATION_SEVERITY[expected_id], f"{field}.severity")
        _require(row["description"] == MUTATION_DESCRIPTION[expected_id], f"{field}.description")
        _require(row["strict_validator_accepted"] is True, f"{field}.strict_validator_accepted must be true")
        _require(row["strict_validator_error"] is None, f"{field}.strict_validator_error must be null")
        _require(row["replay_accepted"] is False, f"{field}.replay_accepted must be false")
        _require(
            _nonempty_string(row["replay_error"]) and row["replay_error"].startswith("ValueError:"),
            f"{field}.replay_error",
        )
        mismatches = row["replay_mismatches"]
        _require(
            type(mismatches) is list
            and bool(mismatches)
            and all(_nonempty_string(item) for item in mismatches),
            f"{field}.replay_mismatches",
        )


def _validate_thread_control(thread: Any) -> None:
    thread = _exact_keys(thread, THREAD_KEYS, "thread_control")
    _require(_is_int(thread["threads"]) and thread["threads"] == 2, "thread_control.threads must be integer 2")
    _require(thread["replay_accepted"] is True, "thread_control.replay_accepted must be true")
    _require(thread["replay_error"] is None, "thread_control.replay_error must be null")
    _require(type(thread["mismatches"]) is list and thread["mismatches"] == [], "thread_control.mismatches must be empty")
    _require(thread["cross_thread_rejected"] is True, "thread_control.cross_thread_rejected must be true")
    _require(
        _nonempty_string(thread["cross_thread_error"])
        and thread["cross_thread_error"].startswith("ValueError:"),
        "thread_control.cross_thread_error",
    )


def _expected_summary(evidence: dict[str, Any]) -> dict[str, Any]:
    rows = evidence["mutations"]
    thread = evidence["thread_control"]
    return {
        "baseline_overall": evidence["baseline"]["summary"]["overall"],
        "baseline_passed": evidence["baseline"]["summary"]["passed"],
        "baseline_mismatch_count": len(evidence["baseline_replay"]["mismatches"]),
        "mutation_count": len(rows),
        "strict_accepted_count": sum(row["strict_validator_accepted"] for row in rows),
        "replay_rejected_count": sum(not row["replay_accepted"] for row in rows),
        "all_replay_rejected": all(not row["replay_accepted"] for row in rows),
        "stdout_file_bytes_equal": evidence["cli"]["stdout_file_bytes_equal"],
        "thread_control_passed": thread["replay_accepted"],
        "cross_thread_rejected": thread["cross_thread_rejected"],
    }


def _validate_summary(summary: Any, evidence: dict[str, Any]) -> None:
    summary = _exact_keys(summary, SUMMARY_KEYS, "summary")
    expected = _expected_summary(evidence)
    mismatches = _typed_equal(expected, summary, "summary")
    _require(not mismatches, "; ".join(mismatches))
    _require(summary["baseline_overall"] == "PASS", "summary.baseline_overall must be PASS")
    _require(_is_int(summary["baseline_passed"]) and summary["baseline_passed"] == 4, "summary.baseline_passed")
    _require(_is_int(summary["mutation_count"]) and summary["mutation_count"] == len(MUTATION_IDS), "summary.mutation_count")
    _require(summary["all_replay_rejected"] is True, "summary.all_replay_rejected")


def validate_evidence_strict(evidence: dict[str, Any]) -> None:
    """Validate the complete replay-evidence schema without trusting summaries."""

    evidence = _exact_keys(evidence, ROOT_KEYS, "evidence")
    _require(evidence["schema_version"] == SCHEMA_VERSION, "schema_version")
    _require(evidence["suite"] == SUITE_NAME, "suite")
    _validate_subject(evidence["subject"])
    STRICT.validate_report_strict(evidence["baseline"])
    _require(evidence["baseline"]["summary"]["overall"] == "PASS", "baseline must pass")
    _validate_baseline_replay(evidence["baseline_replay"])
    _validate_cli(evidence["cli"], evidence["baseline"])
    _validate_mutations(evidence["mutations"])
    _validate_thread_control(evidence["thread_control"])
    _validate_summary(evidence["summary"], evidence)


def stable_baseline(report: dict[str, Any]) -> dict[str, Any]:
    """Copy every semantic baseline field except wall-clock measurements."""

    stable = copy.deepcopy(report)
    for key in ("started_at", "finished_at", "duration_s"):
        stable.pop(key)
    for row in stable["checks"]:
        row.pop("duration_s")
    return stable


def _cli_semantics(cli: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in cli.items() if key not in {"stdout_sha256", "file_sha256"}}


def compare_evidence(saved: dict[str, Any], fresh: dict[str, Any]) -> list[str]:
    """Compare all saved claims against a fresh replay, except baseline clocks."""

    validate_evidence_strict(saved)
    validate_evidence_strict(fresh)
    comparisons = (
        ("subject", saved["subject"], fresh["subject"]),
        ("summary", saved["summary"], fresh["summary"]),
        ("baseline", stable_baseline(saved["baseline"]), stable_baseline(fresh["baseline"])),
        ("baseline_replay", saved["baseline_replay"], fresh["baseline_replay"]),
        ("cli", _cli_semantics(saved["cli"]), _cli_semantics(fresh["cli"])),
        ("mutations", saved["mutations"], fresh["mutations"]),
        ("thread_control", saved["thread_control"], fresh["thread_control"]),
    )
    mismatches: list[str] = []
    for name, left, right in comparisons:
        mismatches.extend(_typed_equal(left, right, name))
    return mismatches


def check_evidence(path: Path) -> dict[str, Any]:
    saved = load_evidence_strict(path)
    validate_evidence_strict(saved)
    fresh = REPLAY.run_audit()
    mismatches = compare_evidence(saved, fresh)
    return {
        "ok": not mismatches,
        "mismatches": mismatches,
        "checked_mutations": len(fresh["mutations"]),
        "evidence_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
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
