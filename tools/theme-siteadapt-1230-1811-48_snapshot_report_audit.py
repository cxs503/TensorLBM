"""Adversarial audit of the singular-snapshot report validator.

The existing snapshot ratchet computes a repository inventory, but its report
validator only checks a small part of the report contract.  This tool freezes a
set of single-concept report mutations, measures the old validator's false
accepts, and provides a strict validator that binds the report to the audited
source files, policy bytes, and a fresh typed recomputation.

Only the Python standard library is used.  The live repository is audited
read-only; synthetic failure controls are created in temporary Git repositories.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence

TASK_KEY = "theme-siteadapt-1230-1811-48"
SCHEMA_VERSION = 1
SNAPSHOT_TOOL_REL = "tools/theme-siteadapt-1230-1632-81_snapshot_ratchet.py"
LEGACY_TOOL_REL = "tools/theme-siteadapt-1230-0947-98_repo_hygiene_ratchet.py"
SNAPSHOT_POLICY_REL = "tools/theme-siteadapt-1230-1632-81_snapshot_policy.json"

CASE_NAMES = (
    "policy_max_bytes_bool",
    "policy_entry_count_negative",
    "policy_inventory_digest_bad",
    "policy_snapshot_dir_wrong",
    "policy_extra_key",
    "counts_tracked_mismatch",
    "schema_version_bool",
    "schema_version_float",
    "policy_not_object",
    "counts_tracked_zero",
    "policy_digest_uppercase",
    "policy_max_bytes_zero",
    "drift_missing_fields",
    "oversize_missing_fields",
    "finding_extra_key",
    "finding_reason_whitespace",
)

CONTROL_NAMES = (
    "canonical",
    "compact_json",
    "reordered_keys",
    "legitimate_inventory_drift",
    "legitimate_oversize",
)


class AuditError(ValueError):
    """Raised when an audit input violates the strict evidence contract."""


def _reject_duplicate_keys(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise AuditError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite(token: str) -> None:
    raise AuditError(f"non-finite JSON constant: {token}")


def load_json_strict(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(
            handle,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite,
        )


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes(tool_root: Path) -> dict[str, str]:
    return {
        "snapshot_tool_sha256": sha256_file(tool_root / SNAPSHOT_TOOL_REL),
        "legacy_tool_sha256": sha256_file(tool_root / LEGACY_TOOL_REL),
    }


def load_snapshot_tool(tool_root: Path) -> Any:
    path = tool_root / SNAPSHOT_TOOL_REL
    spec = importlib.util.spec_from_file_location(
        "theme_siteadapt_1230_1811_48_snapshot_target", path
    )
    if spec is None or spec.loader is None:  # pragma: no cover - installation guard
        raise AuditError("cannot load the snapshot ratchet")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def typed_equal(left: Any, right: Any) -> bool:
    """Recursive equality without Python's bool/int or int/float aliases."""

    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        if set(left) != set(right):
            return False
        return all(typed_equal(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(
            typed_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, float):
        return math.isfinite(left) and left == right
    return left == right


def validate_report_strict(
    report: Any,
    audit_root: Path,
    tool_root: Path,
    policy_path: Path,
    expected_source_hashes: dict[str, str],
    expected_policy_sha256: str | None = None,
) -> bool:
    """Accept only a typed exact match to a fresh, source-bound audit."""

    try:
        if source_hashes(tool_root) != expected_source_hashes:
            return False
        if (
            expected_policy_sha256 is not None
            and sha256_file(policy_path) != expected_policy_sha256
        ):
            return False
        snapshot = load_snapshot_tool(tool_root)
        policy = snapshot.load_policy(policy_path)
        fresh = snapshot.audit_repository(audit_root, policy)
        if not snapshot.validate_report(fresh):
            return False
        return typed_equal(report, fresh)
    except (AuditError, OSError, ValueError, TypeError, KeyError):
        return False


def _with_findings(base: dict[str, Any], finding: dict[str, Any]) -> dict[str, Any]:
    report = copy.deepcopy(base)
    report["findings"] = [finding]
    report["counts"]["total_findings"] = 1
    report["counts"]["oversize_snapshot_tracked"] = int(
        finding["kind"] == "oversize_snapshot_tracked"
    )
    report["all_pass"] = False
    return report


def mutate_report(base: dict[str, Any], name: str) -> dict[str, Any]:
    report = copy.deepcopy(base)
    if name == "policy_max_bytes_bool":
        report["policy"]["max_bytes"] = True
    elif name == "policy_entry_count_negative":
        report["policy"]["entry_count"] = -1
    elif name == "policy_inventory_digest_bad":
        report["policy"]["inventory_sha256"] = "g" * 64
    elif name == "policy_snapshot_dir_wrong":
        report["policy"]["snapshot_dir_name"] = "snapshots"
    elif name == "policy_extra_key":
        report["policy"]["extra"] = 1
    elif name == "counts_tracked_mismatch":
        report["counts"]["tracked_snapshot_entries"] = 999
    elif name == "schema_version_bool":
        report["schema_version"] = True
    elif name == "schema_version_float":
        report["schema_version"] = 1.0
    elif name == "policy_not_object":
        report["policy"] = []
    elif name == "counts_tracked_zero":
        report["counts"]["tracked_snapshot_entries"] = 0
    elif name == "policy_digest_uppercase":
        report["policy"]["inventory_sha256"] = report["policy"][
            "inventory_sha256"
        ].upper()
    elif name == "policy_max_bytes_zero":
        report["policy"]["max_bytes"] = 0
    elif name == "drift_missing_fields":
        return _with_findings(
            base,
            {"kind": "snapshot_inventory_drift", "reason": "forged drift"},
        )
    elif name == "oversize_missing_fields":
        return _with_findings(
            base,
            {"kind": "oversize_snapshot_tracked", "reason": "forged oversize"},
        )
    elif name == "finding_extra_key":
        report = _with_findings(
            base,
            {
                "kind": "snapshot_inventory_drift",
                "reason": "forged drift",
                "extra": 1,
            },
        )
    elif name == "finding_reason_whitespace":
        return _with_findings(
            base,
            {"kind": "snapshot_inventory_drift", "reason": " "},
        )
    else:  # pragma: no cover - table guard
        raise AssertionError(name)
    return report


def _reverse_mapping_order(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _reverse_mapping_order(item)
            for key, item in reversed(list(value.items()))
        }
    if isinstance(value, list):
        return [_reverse_mapping_order(item) for item in value]
    return value


def _git(root: Path, *args: str) -> bytes:
    env = os.environ.copy()
    env.update(
        {
            "GIT_AUTHOR_NAME": "Snapshot Audit",
            "GIT_AUTHOR_EMAIL": "snapshot-audit@example.invalid",
            "GIT_COMMITTER_NAME": "Snapshot Audit",
            "GIT_COMMITTER_EMAIL": "snapshot-audit@example.invalid",
        }
    )
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        check=False,
    )
    if result.returncode != 0:
        raise AuditError(result.stderr.decode("utf-8", "replace").strip())
    return result.stdout


def _init_repo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-q")
    (root / "src").mkdir()
    (root / "src" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "initial")


def _add(root: Path, relative: str, data: bytes) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    _git(root, "add", relative)


def _failure_controls(
    tool_root: Path, expected_source_hashes: dict[str, str]
) -> list[dict[str, Any]]:
    snapshot = load_snapshot_tool(tool_root)
    controls: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="snapshot-report-audit-") as temporary:
        temp_root = Path(temporary)

        drift_root = temp_root / "drift"
        _init_repo(drift_root)
        drift_policy = snapshot.build_policy(drift_root, max_bytes=1024)
        drift_policy_path = drift_root / "policy.json"
        write_json(drift_policy_path, drift_policy)
        _add(drift_root, "snapshot/state.json", b"{}")
        drift_report = snapshot.audit_repository(drift_root, drift_policy)
        controls.append(
            {
                "name": "legitimate_inventory_drift",
                "report": drift_report,
                "policy_sha256": sha256_file(drift_policy_path),
                "strict_accepted": validate_report_strict(
                    drift_report,
                    drift_root,
                    tool_root,
                    drift_policy_path,
                    expected_source_hashes,
                    sha256_file(drift_policy_path),
                ),
            }
        )

        oversize_root = temp_root / "oversize"
        _init_repo(oversize_root)
        _add(oversize_root, "snapshot/state.bin", b"x" * 2048)
        oversize_policy = snapshot.build_policy(oversize_root, max_bytes=1024)
        oversize_policy_path = oversize_root / "policy.json"
        write_json(oversize_policy_path, oversize_policy)
        oversize_report = snapshot.audit_repository(oversize_root, oversize_policy)
        controls.append(
            {
                "name": "legitimate_oversize",
                "report": oversize_report,
                "policy_sha256": sha256_file(oversize_policy_path),
                "strict_accepted": validate_report_strict(
                    oversize_report,
                    oversize_root,
                    tool_root,
                    oversize_policy_path,
                    expected_source_hashes,
                    sha256_file(oversize_policy_path),
                ),
            }
        )
    return controls


def _contract() -> dict[str, Any]:
    return {
        "decision": (
            "Whether the existing singular-snapshot report validator is a "
            "fail-closed evidence gate."
        ),
        "alternatives": [
            "retain the structural-only report validator",
            "require typed equality with a fresh source-bound repository audit",
        ],
        "hypothesis": (
            "The old validator accepts all 16 predeclared single-concept "
            "mutations; strict recomputation rejects 16/16 and accepts 5/5 "
            "legitimate controls."
        ),
        "metrics": [
            "old_false_accept_count",
            "strict_rejection_count",
            "strict_control_accept_count",
        ],
        "baseline": (
            "validate_report from the snapshot ratchet identified by the "
            "recorded source SHA-256 values"
        ),
        "predeclared_thresholds": {
            "old_false_accept_count": 16,
            "strict_rejection_count": 16,
            "strict_control_accept_count": 5,
        },
        "variables": [
            "report policy fields",
            "report count fields",
            "report schema type",
            "finding required fields and reason text",
        ],
        "confounders": [
            "Python bool/int and int/float equality aliases",
            "JSON object key order",
            "temporary repository identity",
        ],
        "repetition_rationale": (
            "All cases are deterministic pure-function checks; one run per case "
            "is sufficient, and --check performs a complete independent rerun."
        ),
        "environment": (
            "Python standard library and Git CLI; pytest is used only by the "
            "test suite; no remote compute."
        ),
        "analysis": (
            "Exact counts plus recursive type-sensitive equality; no sampling "
            "or statistical inference."
        ),
        "safety_and_limits": (
            "The live repository is read-only. Synthetic controls use temporary "
            "Git repositories. This is a software evidence-gate audit, not a "
            "physics or engineering validation."
        ),
        "reference_qualification": (
            "The baseline is the reviewed implementation, not an experimental "
            "or scientific reference."
        ),
    }


def run(tool_root: Path) -> dict[str, Any]:
    tool_root = tool_root.resolve()
    hashes = source_hashes(tool_root)
    snapshot = load_snapshot_tool(tool_root)
    policy_path = tool_root / SNAPSHOT_POLICY_REL
    policy_hash = sha256_file(policy_path)
    policy = snapshot.load_policy(policy_path)
    live = snapshot.audit_repository(tool_root, policy)
    if not snapshot.validate_report(live):
        raise AuditError("the live snapshot report failed its own validator")

    cases: list[dict[str, Any]] = []
    for name in CASE_NAMES:
        mutated = mutate_report(live, name)
        cases.append(
            {
                "name": name,
                "old_accepted": snapshot.validate_report(mutated),
                "strict_accepted": validate_report_strict(
                    mutated,
                    tool_root,
                    tool_root,
                    policy_path,
                    hashes,
                    policy_hash,
                ),
            }
        )

    compact = json.loads(json.dumps(live, separators=(",", ":")))
    reordered = _reverse_mapping_order(live)
    controls: list[dict[str, Any]] = [
        {
            "name": "canonical",
            "report": live,
            "strict_accepted": validate_report_strict(
                live, tool_root, tool_root, policy_path, hashes, policy_hash
            ),
        },
        {
            "name": "compact_json",
            "report": compact,
            "strict_accepted": validate_report_strict(
                compact, tool_root, tool_root, policy_path, hashes, policy_hash
            ),
        },
        {
            "name": "reordered_keys",
            "report": reordered,
            "strict_accepted": validate_report_strict(
                reordered, tool_root, tool_root, policy_path, hashes, policy_hash
            ),
        },
    ]
    controls.extend(_failure_controls(tool_root, hashes))

    old_false_accepts = sum(case["old_accepted"] for case in cases)
    strict_rejections = sum(not case["strict_accepted"] for case in cases)
    strict_control_accepts = sum(control["strict_accepted"] for control in controls)
    summary = {
        "cases": len(cases),
        "old_false_accepts": old_false_accepts,
        "strict_rejections": strict_rejections,
        "controls": len(controls),
        "strict_control_accepts": strict_control_accepts,
        "live_findings": live["counts"]["total_findings"],
    }
    all_expectations = (
        old_false_accepts == len(CASE_NAMES)
        and strict_rejections == len(CASE_NAMES)
        and strict_control_accepts == len(CONTROL_NAMES)
        and live["all_pass"] is True
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "contract": _contract(),
        "sources": {
            "snapshot_tool": {
                "path": SNAPSHOT_TOOL_REL,
                "sha256": hashes["snapshot_tool_sha256"],
            },
            "legacy_tool": {
                "path": LEGACY_TOOL_REL,
                "sha256": hashes["legacy_tool_sha256"],
            },
            "policy": {
                "path": SNAPSHOT_POLICY_REL,
                "sha256": policy_hash,
            },
        },
        "cases": cases,
        "controls": controls,
        "live": live,
        "summary": summary,
        "all_expectations": all_expectations,
    }


def check(path: Path, tool_root: Path) -> list[str]:
    try:
        evidence = load_json_strict(path)
        rerun = run(tool_root)
    except (AuditError, OSError, ValueError, TypeError, KeyError) as exc:
        return [f"strict load or rerun failed: {type(exc).__name__}: {exc}"]
    errors: list[str] = []
    if not typed_equal(evidence, rerun):
        errors.append("evidence does not match a fresh typed rerun")
    if rerun.get("all_expectations") is not True:
        errors.append("one or more predeclared expectations failed")
    return errors


def _verdict(evidence: dict[str, Any], evidence_path: Path) -> dict[str, Any]:
    complete = evidence["all_expectations"] is True
    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "status": "COMPLETE_PENDING_INDEPENDENT_REVIEW" if complete else "FAIL",
        "summary": evidence["summary"],
        "evidence_sha256": sha256_file(evidence_path),
        "sources": evidence["sources"],
        "limitations": [
            "The audit covers the reviewed report-validator semantics only.",
            "No physics, performance, or engineering acceptance is claimed.",
            "Independent review remains required.",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verdict", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve()

    if args.check is not None:
        errors = check(args.check, root)
        if errors:
            for error in errors:
                print(error, file=sys.stderr)
            return 2
        print(json.dumps({"status": "MATCH", "task_key": TASK_KEY}, sort_keys=True))
        return 0

    if not args.audit:
        parser.error("one of --audit or --check is required")
    if args.output is None or args.verdict is None:
        parser.error("--audit requires --output and --verdict")

    evidence = run(root)
    write_json(args.output, evidence)
    verdict = _verdict(evidence, args.output)
    write_json(args.verdict, verdict)
    print(json.dumps(evidence["summary"], sort_keys=True))
    return 0 if evidence["all_expectations"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
