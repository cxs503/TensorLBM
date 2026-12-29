#!/usr/bin/env python3
"""Independently replay and authenticate torch-wheel smoke reports.

The existing strict validator checks whether a report is internally coherent.
This auditor adds the missing execution binding: it runs the subject CLI in a
fresh process, compares every stable report field, and verifies that stdout and
the optional output file are byte-identical.  Timing and timestamp fields are
deliberately excluded from cross-run comparison.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
SUBJECT_PATH = ROOT / "tools" / "theme_siteadapt_1229_1625_80_wheel_smoke.py"
STRICT_PATH = ROOT / "tools" / "theme_siteadapt_1229_1809_61_wheel_smoke_audit.py"
SCHEMA_VERSION = "1.0"
SUITE_NAME = "tensorlbm.torch_wheel_smoke.replay_audit"
MUTATION_COUNT = 12


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load required module: {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


SUBJECT = _load_module("theme_siteadapt_1229_2107_05_subject", SUBJECT_PATH)
STRICT = _load_module("theme_siteadapt_1229_2107_05_strict", STRICT_PATH)


def _row(report: dict[str, Any], name: str) -> dict[str, Any]:
    return next(item for item in report["checks"] if item["name"] == name)


def _set_import_field(report: dict[str, Any], key: str, value: Any) -> None:
    report["environment"][key] = value
    _row(report, "import")["metrics"][key] = value


def _forge_python_version(report: dict[str, Any]) -> None:
    _set_import_field(report, "python_version", "0.0.0")


def _forge_torch_version(report: dict[str, Any]) -> None:
    _set_import_field(report, "torch_version", "0.0.0")


def _forge_numpy_version(report: dict[str, Any]) -> None:
    _set_import_field(report, "numpy_version", "0.0.0")


def _forge_tensorlbm_version(report: dict[str, Any]) -> None:
    _set_import_field(report, "tensorlbm_version", "0.0.0")


def _forge_thread_count(report: dict[str, Any]) -> None:
    _set_import_field(report, "torch_num_threads", 2)


def _forge_linalg_residual(report: dict[str, Any]) -> None:
    _row(report, "linalg")["metrics"]["inverse_residual_max"] = 5e-13


def _forge_linalg_backends(report: dict[str, Any]) -> None:
    metrics = _row(report, "linalg")["metrics"]
    metrics["torch_linalg_inv_available"] = False
    metrics["numpy_linalg_inv_available"] = False


def _forge_gemm_absolute_error(report: dict[str, Any]) -> None:
    metrics = _row(report, "gemm")["metrics"]
    metrics["absolute_max_error"] = metrics["absolute_max_error"] + 1.0


def _forge_gemm_relative_error(report: dict[str, Any]) -> None:
    _row(report, "gemm")["metrics"]["relative_max_error"] = 5e-13


def _forge_single_step_mass_scale(report: dict[str, Any]) -> None:
    metrics = _row(report, "single_step")["metrics"]
    metrics["mass_before"] *= 2.0
    metrics["mass_after"] *= 2.0


def _forge_single_step_reference_error(report: dict[str, Any]) -> None:
    _row(report, "single_step")["metrics"]["reference_max_abs_error"] = 5e-13


def _forge_coherent_import_failure(report: dict[str, Any]) -> None:
    report["checks"] = [
        {
            "name": "import",
            "status": "FAIL",
            "duration_s": 0.0,
            "error": {"type": "RuntimeError", "message": "candidate import failed"},
        },
        *[
            {
                "name": name,
                "status": "SKIP",
                "duration_s": 0.0,
                "reason": "import check failed",
            }
            for name in SUBJECT.CHECK_NAMES[1:]
        ],
    ]
    report["environment"] = {
        "python_version": None,
        "torch_version": None,
        "numpy_version": None,
        "tensorlbm_version": None,
        "torch_num_threads": None,
    }
    report["summary"] = SUBJECT.summarize(report["checks"])


@dataclass(frozen=True)
class Mutation:
    identifier: str
    severity: str
    description: str
    apply: Callable[[dict[str, Any]], None]


MUTATIONS: tuple[Mutation, ...] = (
    Mutation("python_version", "high", "coherently forged Python version", _forge_python_version),
    Mutation("torch_version", "high", "coherently forged torch version", _forge_torch_version),
    Mutation("numpy_version", "high", "coherently forged NumPy version", _forge_numpy_version),
    Mutation("tensorlbm_version", "high", "coherently forged TensorLBM version", _forge_tensorlbm_version),
    Mutation("thread_count", "high", "coherently forged thread count", _forge_thread_count),
    Mutation("linalg_residual", "medium", "valid-range but non-executed inverse residual", _forge_linalg_residual),
    Mutation("linalg_backends", "medium", "valid but non-executed backend availability flags", _forge_linalg_backends),
    Mutation("gemm_absolute_error", "medium", "valid-range but non-executed absolute GEMM error", _forge_gemm_absolute_error),
    Mutation("gemm_relative_error", "medium", "valid-range but non-executed relative GEMM error", _forge_gemm_relative_error),
    Mutation("single_step_mass_scale", "high", "coherently scaled mass values with unchanged drift", _forge_single_step_mass_scale),
    Mutation("single_step_reference_error", "medium", "valid-range but non-executed reference error", _forge_single_step_reference_error),
    Mutation("coherent_import_failure", "high", "self-consistent import-failure report replacing a real pass", _forge_coherent_import_failure),
)


def _stable_report(report: dict[str, Any]) -> dict[str, Any]:
    """Return all semantic fields except wall-clock timestamps and durations."""

    return {
        "schema_version": report["schema_version"],
        "suite": report["suite"],
        "environment": copy.deepcopy(report["environment"]),
        "checks": [
            {key: copy.deepcopy(value) for key, value in row.items() if key != "duration_s"}
            for row in report["checks"]
        ],
        "summary": copy.deepcopy(report["summary"]),
    }


def _diff(expected: Any, actual: Any, path: str = "$") -> list[str]:
    if type(expected) is not type(actual):
        return [f"{path}: type {type(expected).__name__} != {type(actual).__name__}"]
    if isinstance(expected, dict):
        mismatches: list[str] = []
        expected_keys = set(expected)
        actual_keys = set(actual)
        for key in sorted(expected_keys - actual_keys):
            mismatches.append(f"{path}.{key}: missing")
        for key in sorted(actual_keys - expected_keys):
            mismatches.append(f"{path}.{key}: unexpected")
        for key in sorted(expected_keys & actual_keys):
            mismatches.extend(_diff(expected[key], actual[key], f"{path}.{key}"))
        return mismatches
    if isinstance(expected, (list, tuple)):
        mismatches = []
        if len(expected) != len(actual):
            mismatches.append(f"{path}: length {len(expected)} != {len(actual)}")
        for index, (left, right) in enumerate(zip(expected, actual)):
            mismatches.extend(_diff(left, right, f"{path}[{index}]"))
        return mismatches
    if expected != actual:
        return [f"{path}: {expected!r} != {actual!r}"]
    return []


def _strict_result(report: dict[str, Any]) -> tuple[bool, str | None]:
    try:
        STRICT.validate_report_strict(report)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, None


def replay_check(
    candidate: dict[str, Any],
    fresh: dict[str, Any],
    expected_threads: int = 1,
) -> dict[str, Any]:
    """Return a fail-closed comparison of a candidate against a fresh run."""

    try:
        STRICT.validate_report_strict(candidate)
        STRICT.validate_report_strict(fresh)
        mismatches: list[str] = []
        if candidate["environment"]["torch_num_threads"] != expected_threads:
            mismatches.append(
                "$.environment.torch_num_threads: "
                f"{candidate['environment']['torch_num_threads']!r} != {expected_threads!r}"
            )
        if fresh["environment"]["torch_num_threads"] != expected_threads:
            raise ValueError("fresh thread count does not match the requested replay")
        mismatches.extend(_diff(_stable_report(fresh), _stable_report(candidate)))
    except Exception as exc:
        return {
            "accepted": False,
            "error": f"{type(exc).__name__}: {exc}",
            "mismatches": [],
        }
    return {
        "accepted": not mismatches,
        "error": None if not mismatches else "ValueError: stable report mismatch",
        "mismatches": mismatches,
    }


def run_cli(threads: int = 1, output_path: Path | None = None) -> dict[str, Any]:
    if type(threads) is not int or threads < 1:
        raise ValueError("threads must be a positive integer")
    command = [sys.executable, str(SUBJECT_PATH), "--threads", str(threads)]
    if output_path is not None:
        command.extend(["--output", str(output_path)])
    environment = os.environ.copy()
    source_path = str(ROOT / "src")
    if environment.get("PYTHONPATH"):
        environment["PYTHONPATH"] = source_path + os.pathsep + environment["PYTHONPATH"]
    else:
        environment["PYTHONPATH"] = source_path
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[name] = str(threads)
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        capture_output=True,
        timeout=60,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"subject CLI returned {completed.returncode}")
    report = json.loads(completed.stdout.decode("utf-8"))
    STRICT.validate_report_strict(report)
    if report["summary"]["overall"] != "PASS":
        raise RuntimeError("subject CLI did not pass all checks")
    file_bytes: bytes | None = None
    if output_path is not None:
        file_bytes = output_path.read_bytes()
    return {
        "report": report,
        "returncode": completed.returncode,
        "stdout_sha256": hashlib.sha256(completed.stdout).hexdigest(),
        "file_sha256": None if file_bytes is None else hashlib.sha256(file_bytes).hexdigest(),
        "stdout_file_bytes_equal": None if file_bytes is None else completed.stdout == file_bytes,
        "stderr_bytes": len(completed.stderr),
    }


def _subject_identity() -> dict[str, Any]:
    paths = (SUBJECT_PATH, STRICT_PATH)
    relative_paths = [path.relative_to(ROOT).as_posix() for path in paths]
    commit = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", *relative_paths],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {
        "commit": commit,
        "files": {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths
        },
        "subject_suite": SUBJECT.SUITE_NAME,
        "strict_suite": STRICT.AUDIT_SUITE,
    }


def run_audit() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as temporary:
        output_path = Path(temporary) / "wheel-smoke.json"
        cli = run_cli(threads=1, output_path=output_path)
    fresh = cli["report"]
    baseline_replay = replay_check(fresh, fresh, expected_threads=1)
    rows: list[dict[str, Any]] = []
    for mutation in MUTATIONS:
        changed = copy.deepcopy(fresh)
        mutation.apply(changed)
        strict_accepted, strict_error = _strict_result(changed)
        replay = replay_check(changed, fresh, expected_threads=1)
        rows.append(
            {
                "id": mutation.identifier,
                "severity": mutation.severity,
                "description": mutation.description,
                "strict_validator_accepted": strict_accepted,
                "strict_validator_error": strict_error,
                "replay_accepted": replay["accepted"],
                "replay_error": replay["error"],
                "replay_mismatches": replay["mismatches"],
            }
        )

    thread_cli = run_cli(threads=2)
    thread_report = thread_cli["report"]
    thread_control = replay_check(thread_report, thread_report, expected_threads=2)
    cross_thread = replay_check(thread_report, fresh, expected_threads=1)

    strict_accepted_count = sum(row["strict_validator_accepted"] for row in rows)
    replay_rejected_count = sum(not row["replay_accepted"] for row in rows)
    return {
        "schema_version": SCHEMA_VERSION,
        "suite": SUITE_NAME,
        "subject": _subject_identity(),
        "baseline": fresh,
        "baseline_replay": baseline_replay,
        "cli": {
            "returncode": cli["returncode"],
            "stdout_sha256": cli["stdout_sha256"],
            "file_sha256": cli["file_sha256"],
            "stdout_file_bytes_equal": cli["stdout_file_bytes_equal"],
            "stderr_bytes": cli["stderr_bytes"],
        },
        "mutations": rows,
        "thread_control": {
            "threads": 2,
            "replay_accepted": thread_control["accepted"],
            "replay_error": thread_control["error"],
            "mismatches": thread_control["mismatches"],
            "cross_thread_rejected": not cross_thread["accepted"],
            "cross_thread_error": cross_thread["error"],
        },
        "summary": {
            "baseline_overall": fresh["summary"]["overall"],
            "baseline_passed": fresh["summary"]["passed"],
            "baseline_mismatch_count": len(baseline_replay["mismatches"]),
            "mutation_count": len(rows),
            "strict_accepted_count": strict_accepted_count,
            "replay_rejected_count": replay_rejected_count,
            "all_replay_rejected": replay_rejected_count == len(rows),
            "stdout_file_bytes_equal": cli["stdout_file_bytes_equal"],
            "thread_control_passed": thread_control["accepted"],
            "cross_thread_rejected": not cross_thread["accepted"],
        },
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_evidence(evidence: dict[str, Any]) -> None:
    _require(isinstance(evidence, dict), "evidence must be an object")
    _require(evidence.get("schema_version") == SCHEMA_VERSION, "schema_version")
    _require(evidence.get("suite") == SUITE_NAME, "suite")
    STRICT.validate_report_strict(evidence["baseline"])
    _require(evidence["baseline_replay"]["accepted"] is True, "baseline replay")
    _require(evidence["baseline_replay"]["mismatches"] == [], "baseline mismatches")
    _require(evidence["cli"]["stdout_file_bytes_equal"] is True, "stdout/file equality")
    rows = evidence["mutations"]
    _require(isinstance(rows, list) and len(rows) == MUTATION_COUNT, "mutation count")
    _require([row["id"] for row in rows] == [item.identifier for item in MUTATIONS], "mutation order")
    for row in rows:
        _require(row["strict_validator_accepted"] is True, f"{row['id']} strict acceptance")
        _require(row["replay_accepted"] is False, f"{row['id']} replay acceptance")
        _require(bool(row["replay_mismatches"]), f"{row['id']} replay mismatches")
        _require(
            isinstance(row["replay_error"], str) and row["replay_error"].startswith("ValueError:"),
            f"{row['id']} replay error",
        )
    thread = evidence["thread_control"]
    _require(thread["threads"] == 2, "thread control count")
    _require(thread["replay_accepted"] is True, "thread control replay")
    _require(thread["cross_thread_rejected"] is True, "cross-thread rejection")
    expected_summary = {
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
    _require(evidence["summary"] == expected_summary, "summary")


def check_evidence(path: Path) -> dict[str, Any]:
    evidence = json.loads(path.read_text(encoding="utf-8"))
    validate_evidence(evidence)
    fresh = run_audit()
    mismatches: list[str] = []
    if evidence["subject"] != fresh["subject"]:
        mismatches.append("subject identity")
    if evidence["summary"] != fresh["summary"]:
        mismatches.append("summary")
    if _stable_report(evidence["baseline"]) != _stable_report(fresh["baseline"]):
        mismatches.append("baseline")
    saved_rows = [
        (row["id"], row["strict_validator_accepted"], row["replay_accepted"], row["replay_mismatches"])
        for row in evidence["mutations"]
    ]
    fresh_rows = [
        (row["id"], row["strict_validator_accepted"], row["replay_accepted"], row["replay_mismatches"])
        for row in fresh["mutations"]
    ]
    if saved_rows != fresh_rows:
        mismatches.append("mutation outcomes")
    if evidence["thread_control"] != fresh["thread_control"]:
        mismatches.append("thread control")
    return {
        "ok": not mismatches,
        "mismatches": mismatches,
        "checked_mutations": len(fresh["mutations"]),
    }


def render_markdown(evidence: dict[str, Any]) -> str:
    summary = evidence["summary"]
    lines = [
        "# Torch-wheel smoke replay audit",
        "",
        "## Scope",
        "",
        "This audit binds a candidate wheel-smoke report to a fresh CLI execution. "
        "It compares all semantic fields exactly while excluding timestamps and durations. "
        "The subject and strict validator are identified by commit and SHA-256 in the JSON evidence.",
        "",
        "## Results",
        "",
        f"- Real baseline: {summary['baseline_passed']}/4 checks passed; "
        f"{summary['baseline_mismatch_count']} stable-field mismatches.",
        f"- stdout and `--output` bytes equal: `{summary['stdout_file_bytes_equal']}`.",
        f"- Strict validator accepted {summary['strict_accepted_count']}/{summary['mutation_count']} "
        "predeclared coherent forgeries.",
        f"- Replay auditor rejected {summary['replay_rejected_count']}/{summary['mutation_count']} forgeries.",
        f"- Two-thread positive control passed: `{summary['thread_control_passed']}`; "
        f"cross-thread stale report rejected: `{summary['cross_thread_rejected']}`.",
        "",
        "| Mutation | Severity | Strict accepted | Replay accepted | First mismatch |",
        "|---|---|---:|---:|---|",
    ]
    for row in evidence["mutations"]:
        first = row["replay_mismatches"][0] if row["replay_mismatches"] else "none"
        lines.append(
            f"| `{row['id']}` | {row['severity']} | {row['strict_validator_accepted']} | "
            f"{row['replay_accepted']} | `{first}` |"
        )
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src python3 tools/theme_siteadapt_1229_2107_05_wheel_smoke_replay_audit.py \\",
            "  --output docs/theme_siteadapt_1229_2107_05_wheel_smoke_replay_evidence.json \\",
            "  --markdown docs/theme_siteadapt_1229_2107_05_wheel_smoke_replay_audit.md",
            "```",
            "",
            "## Limitations",
            "",
            "Exact replay detects reports that differ from the current execution, but it is not a "
            "cryptographic signature. A report copied from an identical fresh execution is intentionally "
            "indistinguishable. No figure is included because this is a software-contract audit rather "
            "than a field-simulation result.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write audit JSON evidence")
    parser.add_argument("--markdown", type=Path, help="write the rendered audit report")
    parser.add_argument("--check", type=Path, help="re-run and compare saved evidence")
    args = parser.parse_args(argv)
    if args.check is not None:
        result = check_evidence(args.check)
        sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return 0 if result["ok"] else 1
    if args.output is None:
        parser.error("--output is required unless --check is used")
    evidence = run_audit()
    validate_evidence(evidence)
    payload = json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(evidence), encoding="utf-8")
    sys.stdout.write(json.dumps(evidence["summary"], indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
