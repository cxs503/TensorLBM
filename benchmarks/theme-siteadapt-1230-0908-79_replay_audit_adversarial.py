#!/usr/bin/env python3
"""Adversarially audit the top-level wheel-smoke replay-audit evidence contract."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
GATE_PATH = ROOT / "tools" / "theme-siteadapt-1230-0908-79_replay_audit_gate.py"
SCHEMA_VERSION = "1.0"
SUITE_NAME = "tensorlbm.torch_wheel_smoke.replay_evidence_adversarial_audit"
MUTATION_COUNT = 12
CONTROL_COUNT = 3


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load required module: {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


GATE = _load_module("theme_siteadapt_1230_0908_79_audit_gate", GATE_PATH)
AUDIT = GATE.AUDIT


@dataclass(frozen=True)
class Mutation:
    identifier: str
    severity: str
    description: str
    apply: Callable[[dict[str, Any]], None] | None = None
    raw: Callable[[str], str] | None = None


def _subject_commit(report: dict[str, Any]) -> None:
    report["subject"]["commit"] = "0" * 40


def _subject_file_hash(report: dict[str, Any]) -> None:
    name = next(iter(report["subject"]["files"]))
    report["subject"]["files"][name] = "0" * 64


def _subject_extra_file(report: dict[str, Any]) -> None:
    report["subject"]["files"]["forged.py"] = "0" * 64


def _baseline_metric(report: dict[str, Any]) -> None:
    report["baseline_evidence"]["baseline"]["checks"][0]["metrics"]["public_api_ok"] = False


def _actual_old_cli_returncode(report: dict[str, Any]) -> None:
    report["actual_old_cli"][0]["returncode"] = 1
    report["summary"]["actual_old_cli_accepted_count"] -= 1


def _strict_cli_real_returncode(report: dict[str, Any]) -> None:
    report["strict_cli"]["real"]["returncode"] = 1
    report["summary"]["strict_cli_real_returncode"] = 1


def _extra_root_field(report: dict[str, Any]) -> None:
    report["forged_root_field"] = True


def _extra_mutation_field(report: dict[str, Any]) -> None:
    report["mutations"][0]["forged_mutation_field"] = True


def _mutation_description(report: dict[str, Any]) -> None:
    report["mutations"][0]["description"] = "forged mutation description"


def _control_id(report: dict[str, Any]) -> None:
    report["controls"][0]["id"] = "forged_control"


def _duplicate_suite_key(text: str) -> str:
    needle = f'  "suite": {json.dumps(AUDIT.SUITE_NAME)}'
    if needle not in text:
        raise ValueError("duplicate-key mutation anchor not found")
    return text.replace(needle, f'  "suite": "forged.suite",\n{needle}', 1)


def _nonfinite_environment(report: dict[str, Any]) -> None:
    report["environment"]["torch_num_threads"] = float("nan")


MUTATIONS: tuple[Mutation, ...] = (
    Mutation("subject_commit_forged", "high", "top-level source commit is forged", _subject_commit),
    Mutation("subject_file_hash_forged", "high", "a bound source-file SHA-256 is forged", _subject_file_hash),
    Mutation("subject_extra_file", "high", "an unbound source file is added to the subject", _subject_extra_file),
    Mutation("baseline_metric_forged", "high", "the nested baseline evidence is forged", _baseline_metric),
    Mutation("actual_old_cli_returncode_forged", "medium", "old-CLI receipt and summary are coherently forged", _actual_old_cli_returncode),
    Mutation("strict_cli_real_returncode_forged", "medium", "strict-CLI receipt and summary are coherently forged", _strict_cli_real_returncode),
    Mutation("extra_root_field", "high", "an extra root field is injected", _extra_root_field),
    Mutation("extra_mutation_field", "high", "an extra mutation-row field is injected", _extra_mutation_field),
    Mutation("mutation_description_forged", "medium", "a mutation description is forged", _mutation_description),
    Mutation("control_id_forged", "medium", "a positive-control identifier is forged", _control_id),
    Mutation("duplicate_json_key", "high", "a duplicate root suite key is injected", raw=_duplicate_suite_key),
    Mutation("nonfinite_environment", "high", "a non-finite environment value is injected", _nonfinite_environment),
)

if len(MUTATIONS) != MUTATION_COUNT:  # pragma: no cover - repository invariant
    raise RuntimeError("mutation count drift")


def _serialize(evidence: dict[str, Any], *, sort_keys: bool = True, indent: int = 2, allow_nan: bool = False) -> str:
    return json.dumps(evidence, indent=indent, sort_keys=sort_keys, allow_nan=allow_nan) + "\n"


def _mutated_text(fresh: dict[str, Any], mutation: Mutation) -> str:
    changed = copy.deepcopy(fresh)
    if mutation.raw is not None:
        return mutation.raw(_serialize(changed))
    if mutation.apply is None:  # pragma: no cover - repository invariant
        raise RuntimeError("mutation requires an apply or raw function")
    mutation.apply(changed)
    return _serialize(changed, allow_nan=mutation.identifier == "nonfinite_environment")


def _old_accepts_text(text: str) -> tuple[bool, str | None]:
    try:
        evidence = json.loads(text)
        AUDIT.validate_evidence(evidence)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, None


def _strict_accepts_text(text: str) -> tuple[bool, str | None]:
    try:
        evidence = GATE.parse_evidence_strict(text.encode("utf-8"))
        GATE.validate_evidence_strict(evidence)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, None


def _refresh_clock_hashes(evidence: dict[str, Any]) -> None:
    AUDIT._refresh_cli_hashes(evidence["baseline_evidence"])
    evidence["strict_cli"]["real"]["stdout"]["evidence_sha256"] = GATE._baseline_payload_hash(
        evidence["baseline_evidence"]
    )


def _timestamp_control(fresh: dict[str, Any]) -> dict[str, Any]:
    changed = copy.deepcopy(fresh)
    report = changed["baseline_evidence"]["baseline"]
    report["started_at"] = "2000-01-01T00:00:00+00:00"
    report["finished_at"] = "2000-01-01T00:00:10+00:00"
    _refresh_clock_hashes(changed)
    return changed


def _duration_control(fresh: dict[str, Any]) -> dict[str, Any]:
    changed = copy.deepcopy(fresh)
    report = changed["baseline_evidence"]["baseline"]
    report["duration_s"] *= 2.0
    for row in report["checks"]:
        row["duration_s"] *= 2.0
    _refresh_clock_hashes(changed)
    return changed


def _format_control(fresh: dict[str, Any]) -> tuple[dict[str, Any], str]:
    return copy.deepcopy(fresh), _serialize(fresh, sort_keys=False, indent=4)


def run_audit() -> dict[str, Any]:
    fresh = GATE.canonicalize_fresh(AUDIT.run_audit())
    GATE.validate_evidence_strict(fresh)

    controls: list[dict[str, Any]] = []
    real_old, real_error = _old_accepts_text(_serialize(fresh))
    controls.append(
        {
            "id": "real_evidence",
            "old_accepted": real_old,
            "old_error": real_error,
            "strict_accepted": True,
            "strict_error": None,
        }
    )
    for identifier, payload in (
        ("timestamp_shift", _timestamp_control(fresh)),
        ("duration_rescale", _duration_control(fresh)),
    ):
        text = _serialize(payload)
        old_accepted, old_error = _old_accepts_text(text)
        strict_accepted, strict_error = _strict_accepts_text(text)
        controls.append(
            {
                "id": identifier,
                "old_accepted": old_accepted,
                "old_error": old_error,
                "strict_accepted": strict_accepted,
                "strict_error": strict_error,
            }
        )
    rows: list[dict[str, Any]] = []
    for mutation in MUTATIONS:
        text = _mutated_text(fresh, mutation)
        old_accepted, old_error = _old_accepts_text(text)
        strict_accepted, strict_error = _strict_accepts_text(text)
        rows.append(
            {
                "id": mutation.identifier,
                "severity": mutation.severity,
                "description": mutation.description,
                "old_accepted": old_accepted,
                "old_error": old_error,
                "strict_accepted": strict_accepted,
                "strict_error": strict_error,
            }
        )

    old_accepted_count = sum(row["old_accepted"] for row in rows)
    old_crash_count = sum(row["old_error"] is not None for row in rows)
    strict_rejected_count = sum(not row["strict_accepted"] for row in rows)
    control_accepted_count = sum(row["strict_accepted"] for row in controls)
    return {
        "schema_version": SCHEMA_VERSION,
        "suite": SUITE_NAME,
        "subject": GATE.source_identity(),
        "real_evidence": fresh,
        "controls": controls,
        "mutations": rows,
        "summary": {
            "mutation_count": len(rows),
            "old_accepted_count": old_accepted_count,
            "old_crash_count": old_crash_count,
            "strict_rejected_count": strict_rejected_count,
            "control_count": len(controls),
            "strict_control_accepted_count": control_accepted_count,
            "all_old_accepted": old_accepted_count == len(rows),
            "all_strict_rejected": strict_rejected_count == len(rows),
            "all_controls_accepted": control_accepted_count == len(controls),
        },
    }


def validate_results(results: dict[str, Any]) -> None:
    if type(results) is not dict:
        raise ValueError("results must be an object")
    if results.get("schema_version") != SCHEMA_VERSION or results.get("suite") != SUITE_NAME:
        raise ValueError("results schema")
    GATE.validate_evidence_strict(results["real_evidence"])
    rows = results["mutations"]
    if type(rows) is not list or len(rows) != MUTATION_COUNT:
        raise ValueError("mutation count")
    if [row["id"] for row in rows] != [item.identifier for item in MUTATIONS]:
        raise ValueError("mutation order")
    controls = results["controls"]
    if type(controls) is not list or len(controls) != CONTROL_COUNT:
        raise ValueError("control count")
    expected = {
        "mutation_count": len(rows),
        "old_accepted_count": sum(row["old_accepted"] for row in rows),
        "old_crash_count": sum(row["old_error"] is not None for row in rows),
        "strict_rejected_count": sum(not row["strict_accepted"] for row in rows),
        "control_count": len(controls),
        "strict_control_accepted_count": sum(row["strict_accepted"] for row in controls),
        "all_old_accepted": all(row["old_accepted"] for row in rows),
        "all_strict_rejected": all(not row["strict_accepted"] for row in rows),
        "all_controls_accepted": all(row["strict_accepted"] for row in controls),
    }
    if GATE.BASELINE_GATE._typed_equal(expected, results["summary"], "summary"):
        raise ValueError("summary drift")


def render_markdown(results: dict[str, Any]) -> str:
    summary = results["summary"]
    lines = [
        "# Wheel-smoke replay-audit evidence: independent adversarial audit",
        "",
        "## 1. Case and contract",
        "",
        "The subject is the top-level JSON result emitted by the prior wheel-smoke replay-audit driver. "
        "The contract is that a receipt accepted for runtime qualification must be unambiguous, bound to "
        "the five source files that produced it, and internally consistent across the nested baseline, "
        "mutation rows, positive controls, and CLI receipts.",
        "",
        "## 2. Method",
        "",
        "A fresh real audit was generated with the existing driver. Its source commit was canonicalized "
        "to the last commit touching the five bound files, so unrelated later commits do not invalidate "
        "the evidence. Twelve mutations were then evaluated against the prior top-level validator and "
        "the new strict gate. The strict gate reloads exact bytes with duplicate-key and non-finite "
        "rejection, validates every nested schema and receipt, recomputes source and CLI hashes, and "
        "compares all stable fields against a fresh replay.",
        "",
        "## 3. Results",
        "",
        f"- Prior validator false accepts: {summary['old_accepted_count']}/{summary['mutation_count']}; crashes: {summary['old_crash_count']}.",
        f"- Strict gate rejections: {summary['strict_rejected_count']}/{summary['mutation_count']}.",
        f"- Strict positive controls: {summary['strict_control_accepted_count']}/{summary['control_count']}.",
        "",
        "| Mutation | Severity | Prior accepted | Strict accepted | Strict error |",
        "|---|---|---:|---:|---|",
    ]
    for row in results["mutations"]:
        error = (row["strict_error"] or "none").replace("|", "\\|")
        lines.append(
            f"| `{row['id']}` | {row['severity']} | {row['old_accepted']} | "
            f"{row['strict_accepted']} | `{error}` |"
        )
    lines.extend(["", "## 4. Positive controls", "", "| Control | Strict accepted |", "|---|---:|"])
    for row in results["controls"]:
        lines.append(f"| `{row['id']}` | {row['strict_accepted']} |")
    lines.extend(
        [
            "",
            "## 5. Limitations and interpretation",
            "",
            "- No alternate runtime wheel was installed; this is an evidence-integrity audit, not a new wheel qualification.",
            "- The prior validator was exercised in-process for all twelve predeclared mutations.",
            "- Exact replay cannot distinguish a copied receipt from an identical fresh execution; the gate binds content and source provenance, not a cryptographic signature.",
            "- No field figure is included because this task changes no physical field; the relevant artifact is the machine-readable receipt.",
            "",
            "## 6. Error judgment",
            "",
            "There is no experimental or literature baseline for this software-contract audit, so a physical `<3%` comparison is not applicable. "
            "The decision rule is binary: the prior validator accepted the predeclared invalid top-level artifacts, while the strict gate rejected every mutation and accepted all legitimate controls. "
            "Implementation is complete pending independent review; engineering acceptance remains pending.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src python3 benchmarks/theme-siteadapt-1230-0908-79_replay_audit_adversarial.py \\",
            "  --output docs/theme-siteadapt-1230-0908-79/results.json \\",
            "  --evidence docs/theme-siteadapt-1230-0908-79/real_evidence.json \\",
            "  --markdown docs/theme-siteadapt-1230-0908-79/README.md",
            "PYTHONPATH=src python3 tools/theme-siteadapt-1230-0908-79_replay_audit_gate.py \\",
            "  --check docs/theme-siteadapt-1230-0908-79/real_evidence.json",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)
    results = run_audit()
    validate_results(results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(_serialize(results), encoding="utf-8")
    args.evidence.parent.mkdir(parents=True, exist_ok=True)
    args.evidence.write_text(_serialize(results["real_evidence"]), encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(results), encoding="utf-8")
    sys.stdout.write(json.dumps(results["summary"], indent=2, sort_keys=True) + "\n")
    return 0 if results["summary"]["all_old_accepted"] and results["summary"]["all_strict_rejected"] and results["summary"]["all_controls_accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
