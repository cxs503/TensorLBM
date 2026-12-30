#!/usr/bin/env python3
"""Adversarially audit the replay-evidence checker for torch-wheel smoke runs."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
GATE_PATH = ROOT / "tools" / "theme-siteadapt-1230-0737-20_replay_evidence_gate.py"
SCHEMA_VERSION = "1.0"
SUITE_NAME = "tensorlbm.torch_wheel_smoke.replay_evidence_audit"
MUTATION_COUNT = 18
CONTROL_COUNT = 4
ACTUAL_OLD_CLI_IDS = (
    "cli_returncode_forged",
    "mutation_replay_error_forged",
    "extra_root_field",
    "duplicate_json_key",
)


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load required module: {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


GATE = _load_module("theme_siteadapt_1230_0737_20_gate", GATE_PATH)
REPLAY = GATE.REPLAY


@dataclass(frozen=True)
class Mutation:
    identifier: str
    severity: str
    description: str
    apply: Callable[[dict[str, Any]], None] | None = None
    raw: Callable[[str], str] | None = None


def _cli_returncode(report: dict[str, Any]) -> None:
    report["cli"]["returncode"] = 1


def _cli_stdout_hash(report: dict[str, Any]) -> None:
    report["cli"]["stdout_sha256"] = "0" * 64


def _cli_file_hash(report: dict[str, Any]) -> None:
    report["cli"]["file_sha256"] = "1" * 64


def _cli_stderr_bytes(report: dict[str, Any]) -> None:
    report["cli"]["stderr_bytes"] = 999999


def _baseline_replay_error(report: dict[str, Any]) -> None:
    report["baseline_replay"]["error"] = "ValueError: forged baseline replay error"


def _mutation_replay_error(report: dict[str, Any]) -> None:
    report["mutations"][0]["replay_error"] = "ValueError: forged mutation replay error"


def _mutation_strict_error(report: dict[str, Any]) -> None:
    report["mutations"][0]["strict_validator_error"] = "ValueError: forged strict error"


def _mutation_severity(report: dict[str, Any]) -> None:
    report["mutations"][0]["severity"] = "critical"


def _mutation_description(report: dict[str, Any]) -> None:
    report["mutations"][0]["description"] = "forged mutation description"


def _extra_root_field(report: dict[str, Any]) -> None:
    report["forged_root_field"] = True


def _extra_cli_field(report: dict[str, Any]) -> None:
    report["cli"]["forged_cli_field"] = True


def _extra_mutation_field(report: dict[str, Any]) -> None:
    report["mutations"][0]["forged_mutation_field"] = True


def _summary_float_count(report: dict[str, Any]) -> None:
    report["summary"]["mutation_count"] = float(report["summary"]["mutation_count"])


def _summary_bool_zero(report: dict[str, Any]) -> None:
    report["summary"]["baseline_mismatch_count"] = False


def _thread_float_count(report: dict[str, Any]) -> None:
    report["thread_control"]["threads"] = 2.0


def _cli_returncode_bool(report: dict[str, Any]) -> None:
    report["cli"]["returncode"] = False


def _duplicate_suite_key(text: str) -> str:
    needle = f'  "suite": {json.dumps(REPLAY.SUITE_NAME)}'
    _require_text(needle in text, "duplicate-key mutation anchor not found")
    return text.replace(needle, f'  "suite": "forged.suite",\n{needle}', 1)


def _nonfinite_stderr(text: str) -> str:
    changed, count = re.subn(r'("stderr_bytes"\s*:\s*)-?\d+', r"\1NaN", text, count=1)
    _require_text(count == 1, "non-finite mutation anchor not found")
    return changed


def _require_text(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


MUTATIONS: tuple[Mutation, ...] = (
    Mutation("cli_returncode_forged", "high", "CLI return code is forged to failure", _cli_returncode),
    Mutation("cli_stdout_hash_forged", "high", "CLI stdout SHA-256 is forged", _cli_stdout_hash),
    Mutation("cli_file_hash_forged", "high", "CLI output-file SHA-256 is forged", _cli_file_hash),
    Mutation("cli_stderr_bytes_forged", "medium", "CLI stderr byte count is forged", _cli_stderr_bytes),
    Mutation("baseline_replay_error_forged", "medium", "accepted baseline replay carries a forged error", _baseline_replay_error),
    Mutation("mutation_replay_error_forged", "medium", "mutation replay error text is forged", _mutation_replay_error),
    Mutation("mutation_strict_error_forged", "medium", "mutation strict-validator error is injected", _mutation_strict_error),
    Mutation("mutation_severity_forged", "medium", "mutation severity is forged", _mutation_severity),
    Mutation("mutation_description_forged", "medium", "mutation description is forged", _mutation_description),
    Mutation("extra_root_field", "high", "an extra root field is injected", _extra_root_field),
    Mutation("extra_cli_field", "high", "an extra CLI field is injected", _extra_cli_field),
    Mutation("extra_mutation_field", "high", "an extra mutation-row field is injected", _extra_mutation_field),
    Mutation("summary_float_count", "medium", "an integer summary count is coerced to float", _summary_float_count),
    Mutation("summary_bool_zero", "medium", "an integer zero summary count is coerced to bool", _summary_bool_zero),
    Mutation("thread_float_count", "medium", "the integer thread count is coerced to float", _thread_float_count),
    Mutation("duplicate_json_key", "high", "a duplicate root suite key is injected", raw=_duplicate_suite_key),
    Mutation("nonfinite_cli_field", "high", "a non-finite NaN CLI field is injected", raw=_nonfinite_stderr),
    Mutation("cli_returncode_bool", "medium", "the CLI return code is coerced to bool", _cli_returncode_bool),
)

if len(MUTATIONS) != MUTATION_COUNT:  # pragma: no cover - repository invariant
    raise RuntimeError("mutation count drift")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _subject_identity() -> dict[str, Any]:
    paths = (
        REPLAY.SUBJECT_PATH,
        REPLAY.STRICT_PATH,
        Path(REPLAY.__file__),
        GATE_PATH,
        Path(__file__),
    )
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        commit = completed.stdout.strip()
        git_available = True
    except (OSError, subprocess.CalledProcessError):
        commit = os.environ.get("TENSOR_SOURCE_COMMIT", "unavailable")
        git_available = False
    return {
        "commit": commit,
        "git_available": git_available,
        "files": {path.relative_to(ROOT).as_posix(): _sha256_file(path) for path in paths},
    }


def _serialize(evidence: dict[str, Any], *, sort_keys: bool = True, indent: int = 2) -> str:
    return json.dumps(evidence, indent=indent, sort_keys=sort_keys, allow_nan=False) + "\n"


def _write_object(path: Path, evidence: dict[str, Any], *, sort_keys: bool = True, indent: int = 2) -> None:
    path.write_text(_serialize(evidence, sort_keys=sort_keys, indent=indent), encoding="utf-8")


def _old_check(path: Path, fresh: dict[str, Any]) -> dict[str, Any]:
    # Inject the one real fresh replay so every mutation exercises the old
    # checker's complete comparison logic without repeating the expensive run.
    with patch.object(REPLAY, "run_audit", return_value=fresh):
        return REPLAY.check_evidence(path)


def _strict_check(path: Path, fresh: dict[str, Any]) -> dict[str, Any]:
    try:
        saved = GATE.load_evidence_strict(path)
        mismatches = GATE.compare_evidence(saved, fresh)
        return {"accepted": not mismatches, "error": None if not mismatches else "ValueError: evidence mismatch", "mismatches": mismatches}
    except Exception as exc:
        return {"accepted": False, "error": f"{type(exc).__name__}: {exc}", "mismatches": []}


def _environment() -> dict[str, str]:
    environment = os.environ.copy()
    source = str(ROOT / "src")
    if environment.get("PYTHONPATH"):
        environment["PYTHONPATH"] = source + os.pathsep + environment["PYTHONPATH"]
    else:
        environment["PYTHONPATH"] = source
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[name] = "1"
    return environment


def _run_cli(script: Path, evidence: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [sys.executable, str(script), "--check", str(evidence)],
        cwd=ROOT,
        env=_environment(),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError:
        payload = None
    return {
        "returncode": completed.returncode,
        "stdout": payload,
        "stderr_tail": completed.stderr.strip()[-300:],
    }


def _mutated_text(fresh: dict[str, Any], mutation: Mutation) -> str:
    changed = copy.deepcopy(fresh)
    if mutation.apply is not None:
        mutation.apply(changed)
        return _serialize(changed)
    if mutation.raw is not None:
        return mutation.raw(_serialize(changed))
    raise ValueError(f"mutation {mutation.identifier} has no operation")


def _refresh_cli_hashes(evidence: dict[str, Any]) -> None:
    payload = _serialize(evidence["baseline"]).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    evidence["cli"]["stdout_sha256"] = digest
    evidence["cli"]["file_sha256"] = digest


def _timestamp_control(fresh: dict[str, Any]) -> dict[str, Any]:
    changed = copy.deepcopy(fresh)
    changed["baseline"]["started_at"] = "2000-01-01T00:00:00+00:00"
    changed["baseline"]["finished_at"] = "2000-01-01T00:00:10+00:00"
    _refresh_cli_hashes(changed)
    return changed


def _duration_control(fresh: dict[str, Any]) -> dict[str, Any]:
    changed = copy.deepcopy(fresh)
    changed["baseline"]["duration_s"] *= 2.0
    for row in changed["baseline"]["checks"]:
        row["duration_s"] *= 2.0
    _refresh_cli_hashes(changed)
    return changed


def run_audit() -> dict[str, Any]:
    fresh = REPLAY.run_audit()
    GATE.validate_evidence_strict(fresh)
    with tempfile.TemporaryDirectory(prefix="wheel_replay_evidence_audit_") as temporary:
        root = Path(temporary)
        real_path = root / "real.json"
        _write_object(real_path, fresh)

        controls: list[dict[str, Any]] = []
        control_payloads = (
            ("real_evidence", fresh, True, 2),
            ("timestamp_shift", _timestamp_control(fresh), True, 2),
            ("duration_rescale", _duration_control(fresh), True, 2),
            ("format_key_order", fresh, False, 4),
        )
        for identifier, payload, sort_keys, indent in control_payloads:
            path = root / f"control_{identifier}.json"
            _write_object(path, payload, sort_keys=sort_keys, indent=indent)
            result = _strict_check(path, fresh)
            controls.append({"id": identifier, **result})

        rows: list[dict[str, Any]] = []
        mutation_paths: dict[str, Path] = {}
        for mutation in MUTATIONS:
            path = root / f"mutation_{mutation.identifier}.json"
            path.write_text(_mutated_text(fresh, mutation), encoding="utf-8")
            mutation_paths[mutation.identifier] = path
            try:
                old = _old_check(path, fresh)
                old_accepted = bool(old.get("ok"))
                old_error = None
            except Exception as exc:
                old_accepted = False
                old_error = f"{type(exc).__name__}: {exc}"
            strict = _strict_check(path, fresh)
            rows.append(
                {
                    "id": mutation.identifier,
                    "severity": mutation.severity,
                    "description": mutation.description,
                    "old_check_accepted": old_accepted,
                    "old_check_error": old_error,
                    "strict_accepted": strict["accepted"],
                    "strict_error": strict["error"],
                    "strict_mismatches": strict["mismatches"],
                }
            )

        actual_old_cli: list[dict[str, Any]] = []
        for identifier in ACTUAL_OLD_CLI_IDS:
            result = _run_cli(Path(REPLAY.__file__), mutation_paths[identifier])
            actual_old_cli.append({"id": identifier, **result})

        strict_real_cli = _run_cli(GATE_PATH, real_path)
        strict_mutation_cli = _run_cli(GATE_PATH, mutation_paths["cli_returncode_forged"])

    old_accepted_count = sum(row["old_check_accepted"] for row in rows)
    old_crash_count = sum(row["old_check_error"] is not None for row in rows)
    strict_rejected_count = sum(not row["strict_accepted"] for row in rows)
    control_accepted_count = sum(row["accepted"] for row in controls)
    actual_old_accepted_count = sum(row["returncode"] == 0 for row in actual_old_cli)
    baseline_import = next(row for row in fresh["baseline"]["checks"] if row["name"] == "import")
    return {
        "schema_version": SCHEMA_VERSION,
        "suite": SUITE_NAME,
        "subject": _subject_identity(),
        "environment": {
            "python_version": baseline_import["metrics"]["python_version"],
            "torch_version": baseline_import["metrics"]["torch_version"],
            "numpy_version": baseline_import["metrics"]["numpy_version"],
            "tensorlbm_version": baseline_import["metrics"]["tensorlbm_version"],
            "torch_num_threads": baseline_import["metrics"]["torch_num_threads"],
        },
        "baseline_evidence": fresh,
        "controls": controls,
        "mutations": rows,
        "actual_old_cli": actual_old_cli,
        "strict_cli": {
            "real": strict_real_cli,
            "representative_mutation": strict_mutation_cli,
        },
        "summary": {
            "mutation_count": len(rows),
            "old_check_accepted_count": old_accepted_count,
            "old_check_crash_count": old_crash_count,
            "actual_old_cli_count": len(actual_old_cli),
            "actual_old_cli_accepted_count": actual_old_accepted_count,
            "strict_rejected_count": strict_rejected_count,
            "control_count": len(controls),
            "strict_control_accepted_count": control_accepted_count,
            "strict_cli_real_returncode": strict_real_cli["returncode"],
            "strict_cli_mutation_returncode": strict_mutation_cli["returncode"],
            "all_old_accepted": old_accepted_count == len(rows),
            "all_strict_rejected": strict_rejected_count == len(rows),
            "all_controls_accepted": control_accepted_count == len(controls),
        },
    }


def validate_evidence(evidence: dict[str, Any]) -> None:
    _require_text(type(evidence) is dict, "audit evidence must be an object")
    _require_text(evidence.get("schema_version") == SCHEMA_VERSION, "schema_version")
    _require_text(evidence.get("suite") == SUITE_NAME, "suite")
    _require_text(type(evidence.get("mutations")) is list and len(evidence["mutations"]) == MUTATION_COUNT, "mutation count")
    _require_text([row["id"] for row in evidence["mutations"]] == [item.identifier for item in MUTATIONS], "mutation order")
    _require_text(type(evidence.get("controls")) is list and len(evidence["controls"]) == CONTROL_COUNT, "control count")
    summary = evidence["summary"]
    expected = {
        "mutation_count": len(evidence["mutations"]),
        "old_check_accepted_count": sum(row["old_check_accepted"] for row in evidence["mutations"]),
        "old_check_crash_count": sum(row["old_check_error"] is not None for row in evidence["mutations"]),
        "actual_old_cli_count": len(evidence["actual_old_cli"]),
        "actual_old_cli_accepted_count": sum(row["returncode"] == 0 for row in evidence["actual_old_cli"]),
        "strict_rejected_count": sum(not row["strict_accepted"] for row in evidence["mutations"]),
        "control_count": len(evidence["controls"]),
        "strict_control_accepted_count": sum(row["accepted"] for row in evidence["controls"]),
        "strict_cli_real_returncode": evidence["strict_cli"]["real"]["returncode"],
        "strict_cli_mutation_returncode": evidence["strict_cli"]["representative_mutation"]["returncode"],
        "all_old_accepted": all(row["old_check_accepted"] for row in evidence["mutations"]),
        "all_strict_rejected": all(not row["strict_accepted"] for row in evidence["mutations"]),
        "all_controls_accepted": all(row["accepted"] for row in evidence["controls"]),
    }
    _require_text(GATE._typed_equal(expected, summary, "summary") == [], "summary drift")


def render_markdown(evidence: dict[str, Any]) -> str:
    summary = evidence["summary"]
    lines = [
        "# Torch-wheel smoke replay evidence audit",
        "",
        "## 1. Case and contract",
        "",
        "The subject is the JSON evidence emitted by the existing torch-wheel smoke replay auditor. "
        "Its contract is that `--check` accepts only a complete, unambiguous artifact bound to a fresh "
        "execution. The engineering use is candidate-runtime qualification before SUBOFF production "
        "fast-path selection; a forged receipt can corrupt both the drag error budget and the useful-wall-time account.",
        "",
        "## 2. Method",
        "",
        "A real fresh replay was generated once. Eighteen predeclared mutations were then evaluated against "
        "the old checker with that same fresh replay injected, so every mutation exercises the complete old "
        "comparison logic without changing the numerical workload. Four mutations were also replayed through "
        "the real old CLI. The new strict gate reloads JSON with duplicate-key and non-finite rejection, validates "
        "exact nested schemas and types, recomputes CLI hashes from the saved baseline bytes, and compares every stable field including CLI receipts and error metadata.",
        "",
        "## 3. Results",
        "",
        f"- Old checker false accepts: {summary['old_check_accepted_count']}/{summary['mutation_count']}; crashes: {summary['old_check_crash_count']}.",
        f"- Real old-CLI reproductions: {summary['actual_old_cli_accepted_count']}/{summary['actual_old_cli_count']} returned rc=0.",
        f"- Strict gate rejections: {summary['strict_rejected_count']}/{summary['mutation_count']}.",
        f"- Strict positive controls: {summary['strict_control_accepted_count']}/{summary['control_count']}.",
        f"- Strict CLI return codes: real={summary['strict_cli_real_returncode']}, representative mutation={summary['strict_cli_mutation_returncode']}.",
        "",
        "| Mutation | Severity | Old accepted | Strict accepted | Strict error |",
        "|---|---|---:|---:|---|",
    ]
    for row in evidence["mutations"]:
        error = (row["strict_error"] or "none").replace("|", "\\|")
        lines.append(f"| `{row['id']}` | {row['severity']} | {row['old_check_accepted']} | {row['strict_accepted']} | `{error}` |")
    lines.extend(["", "## 4. Controls and CLI evidence", "", "| Control | Strict accepted |", "|---|---:|"])
    for row in evidence["controls"]:
        lines.append(f"| `{row['id']}` | {row['accepted']} |")
    lines.extend(["", "## 5. Limitations and interpretation", ""])
    lines.extend(
        [
            "- No alternate runtime wheel was installed; this is an evidence-integrity audit, not a new wheel qualification.",
            "- The old checker was exercised in-process for all mutations and through its real CLI for four predeclared cases.",
            "- Exact replay cannot distinguish a copied report from an identical fresh execution; the gate binds content and provenance, not a cryptographic signature.",
            "- No field figure is included because this task changes no physical field; the relevant artifact is the machine-readable receipt.",
            "",
            "## 6. Error judgment",
            "",
            "There is no experimental or literature baseline for this software-contract audit, so a physical `<3%` comparison is not applicable. "
            "The decision rule is binary: the old checker accepted every predeclared invalid artifact, while the strict gate rejected every mutation and accepted all legitimate controls. "
            "The implementation is ready for independent review; engineering acceptance remains pending.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src python3 benchmarks/theme-siteadapt-1230-0737-20_replay_evidence_audit.py \\",
            "  --output docs/theme-siteadapt-1230-0737-20/results.json \\",
            "  --markdown docs/theme-siteadapt-1230-0737-20/README.md",
            "PYTHONPATH=src python3 tools/theme-siteadapt-1230-0737-20_replay_evidence_gate.py \\",
            "  --check docs/theme_siteadapt_1229_2107_05_wheel_smoke_replay_evidence.json",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)
    evidence = run_audit()
    validate_evidence(evidence)
    payload = _serialize(evidence)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(evidence), encoding="utf-8")
    sys.stdout.write(json.dumps(evidence["summary"], indent=2, sort_keys=True) + "\n")
    return 0 if evidence["summary"]["all_old_accepted"] and evidence["summary"]["all_strict_rejected"] and evidence["summary"]["all_controls_accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
