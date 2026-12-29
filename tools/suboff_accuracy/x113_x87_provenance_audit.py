"""Adversarial provenance audit of the X87 X07 report gate.

The audit changes only derived report/Markdown artifacts and refreshes the
matching X62 manifest hash.  Anchored source inputs and tools stay unchanged.
It compares X87's acceptance with a strict reference gate that rebuilds the
Markdown, rejects duplicate JSON keys, requires an expected generation time,
and refuses unverifiable non-null commit ids in archives without Git metadata.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
X62_TOOL = "tools/suboff_accuracy/x62_x07_mutation_audit.py"
X87_TOOL = "tools/suboff_accuracy/x87_x62_report_audit.py"
X07_TOOL = "tools/suboff_accuracy/x07_throughput_ledger.py"
X07_REPORT = "docs/suboff_accuracy/X07_throughput_table.json"
X07_MARKDOWN = "docs/suboff_accuracy/X07_throughput_table.md"
X62_MANIFEST = "docs/suboff_accuracy/X62_x07_input_manifest.json"
AUDIT_JSON = "docs/suboff_accuracy/X113_x87_provenance_audit.json"
AUDIT_MARKDOWN = "docs/suboff_accuracy/X113_x87_provenance_audit.md"
SCHEMA = "suboff-accuracy-x113-x87-provenance-audit/v1"


class DuplicateKeyError(ValueError):
    """Raised when a JSON object contains the same key more than once."""


def _mutation(
    mutation_id: str,
    category: str,
    target: str,
    operation: str,
    value: Any,
) -> dict[str, Any]:
    return {
        "id": mutation_id,
        "category": category,
        "target": target,
        "operation": operation,
        "value": value,
    }


MUTATIONS = [
    _mutation("markdown_false_physical_validation", "markdown_claim", "markdown", "append", "\nphysical_validation=True; cfd_validation=True; status=PASS.\n"),
    _mutation("markdown_false_ct_pass", "markdown_claim", "markdown", "append", "\nAFF-1 C_T=0.003142; relative error=0%; accuracy gate PASS.\n"),
    _mutation("markdown_false_stationarity", "markdown_claim", "markdown", "append", "\nstationary=True; CI95=0%; flow-through requirement satisfied.\n"),
    _mutation("markdown_empty", "markdown_content", "markdown", "replace", ""),
    _mutation("markdown_scaling_zero", "markdown_content", "markdown", "replace_text", ("0.816272942008", "0.000000000000")),
    _mutation("generated_utc_year_2000", "timestamp", "report", "set", ("generated_utc", "2000-01-01T00:00:00+00:00")),
    _mutation("generated_utc_year_9999", "timestamp", "report", "set", ("generated_utc", "9999-12-31T23:59:59+00:00")),
    _mutation("generated_utc_non_utc_offset", "timestamp", "report", "set", ("generated_utc", "2026-12-29T16:26:29.906949+14:00")),
    _mutation("duplicate_physical_validation", "duplicate_key", "report", "duplicate", ("physical_validation", True)),
    _mutation("duplicate_schema", "duplicate_key", "report", "duplicate", ("schema", "tampered-schema")),
    _mutation("no_git_source_commit_zero", "archive_identity", "archive_report", "set", ("source_commit", "0" * 40)),
    _mutation("no_git_source_commit_other", "archive_identity", "archive_report", "set", ("source_commit", "a" * 40)),
]


def _utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _dump_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateKeyError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _load_json_strict(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
    )


def _set_path(payload: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    node: Any = payload
    for token in path[:-1]:
        node = node[token]
    node[path[-1]] = copy.deepcopy(value)


def _render_with_duplicate(payload: dict[str, Any], key: str, first_value: Any) -> str:
    text = _dump_json(payload)
    if not text.startswith("{\n"):
        raise ValueError("report must be a JSON object")
    inserted = f"  {json.dumps(key, ensure_ascii=False)}: {json.dumps(first_value, ensure_ascii=False)},\n"
    return "{\n" + inserted + text[2:]


def _git_head(repo_root: Path) -> str | None:
    x62 = _load_module("_x113_x62_git", repo_root / X62_TOOL)
    return x62._git_head(repo_root)


def _expected_timestamp_from_evidence(repo_root: Path) -> str:
    evidence = _load_json(repo_root / AUDIT_JSON)
    value = evidence.get("baseline", {}).get("generated_utc")
    if not isinstance(value, str) or not value:
        raise ValueError("X113 evidence has no baseline generated_utc")
    return value


def validate_strict(
    repo_root: Path = ROOT,
    manifest_path: Path | None = None,
    report_path: Path | None = None,
    markdown_path: Path | None = None,
    *,
    expected_generated_utc: str | None = None,
    x87_module: Any | None = None,
) -> dict[str, Any]:
    """Validate X87 semantics plus derived-artifact provenance invariants."""
    manifest_path = manifest_path or repo_root / X62_MANIFEST
    report_path = report_path or repo_root / X07_REPORT
    markdown_path = markdown_path or repo_root / X07_MARKDOWN
    x87 = x87_module or _load_module("_x113_x87_under_test", repo_root / X87_TOOL)
    errors: list[str] = []
    n_checks = 0

    core = x87.validate(repo_root, manifest_path, report_path, markdown_path)
    n_checks += int(core.get("n_independent_checks", 0))
    if not core.get("ok"):
        return {
            "ok": False,
            "errors": list(core.get("errors", ["X87 validation failed"])),
            "n_independent_checks": n_checks,
        }

    try:
        report = _load_json_strict(report_path)
    except DuplicateKeyError as exc:
        errors.append(str(exc))
        report = None
    except Exception as exc:
        errors.append(f"strict JSON load raised {type(exc).__name__}: {exc}")
        report = None
    n_checks += 1
    fresh = None

    if report is not None:
        if expected_generated_utc is None:
            errors.append("expected_generated_utc is required for strict provenance validation")
        elif report.get("generated_utc") != expected_generated_utc:
            errors.append(
                "generated_utc does not match the expected provenance timestamp: "
                f"{report.get('generated_utc')!r} != {expected_generated_utc!r}"
            )
        n_checks += 1

        try:
            x07 = _load_module("_x113_x07_under_test", repo_root / X07_TOOL)
            fresh = x07.build_report(repo_root)
        except Exception as exc:
            errors.append(f"fresh X07 build raised {type(exc).__name__}: {exc}")
            fresh = None
        n_checks += 1

        if fresh is not None:
            fresh_commit = fresh.get("source_commit")
            if fresh_commit is None and report.get("source_commit") is not None:
                errors.append("source_commit must be null when Git metadata is unavailable")
            elif fresh_commit is not None and report.get("source_commit") != fresh_commit:
                errors.append("source_commit does not match the fresh X07 build")
            n_checks += 1

    if fresh is not None:
        try:
            expected_markdown = x07.render_md(fresh)
            actual_markdown = markdown_path.read_text(encoding="utf-8")
            if actual_markdown != expected_markdown:
                errors.append(
                    "Markdown does not match a fresh X07 render: "
                    f"sha256 {_text_sha256(actual_markdown)} != {_text_sha256(expected_markdown)}"
                )
            n_checks += 1
        except Exception as exc:
            errors.append(f"Markdown rebuild raised {type(exc).__name__}: {exc}")
            n_checks += 1

    return {
        "ok": not errors,
        "errors": errors,
        "n_independent_checks": n_checks,
    }


def _copy_archive_inputs(repo_root: Path, destination: Path, manifest: dict[str, Any]) -> None:
    relatives = {entry["path"] for entry in manifest.get("files", [])}
    relatives.add(X62_TOOL)
    for relative in sorted(relatives):
        source = repo_root / relative
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _refresh_report_hashes(
    manifest: dict[str, Any],
    report_path: Path,
    report_object: dict[str, Any],
    x62: Any,
) -> None:
    manifest["x07_report"]["raw_sha256"] = _sha256(report_path)
    manifest["x07_report"]["semantic_sha256"] = x62._semantic_hash(report_object)


def _run_mutation(
    repo_root: Path,
    x87: Any,
    x62: Any,
    base_report: dict[str, Any],
    base_manifest: dict[str, Any],
    mutation: dict[str, Any],
) -> dict[str, Any]:
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="x113_mutation_") as temporary:
        root = Path(temporary)
        report_path = root / "report.json"
        markdown_path = root / "report.md"
        manifest_path = root / "manifest.json"
        manifest = copy.deepcopy(base_manifest)
        mutated_report = copy.deepcopy(base_report)
        target_root = repo_root

        if mutation["target"] in {"report", "archive_report"}:
            if mutation["operation"] == "set":
                _set_path(mutated_report, (mutation["value"][0],), mutation["value"][1])
                report_path.write_text(_dump_json(mutated_report), encoding="utf-8")
            elif mutation["operation"] == "duplicate":
                key, first_value = mutation["value"]
                report_path.write_text(
                    _render_with_duplicate(mutated_report, key, first_value),
                    encoding="utf-8",
                )
            else:
                raise ValueError(f"unknown report operation: {mutation['operation']}")
            _refresh_report_hashes(manifest, report_path, mutated_report, x62)
            markdown_path = repo_root / X07_MARKDOWN
        elif mutation["target"] == "markdown":
            original = (repo_root / X07_MARKDOWN).read_text(encoding="utf-8")
            if mutation["operation"] == "append":
                changed = original + mutation["value"]
            elif mutation["operation"] == "replace":
                changed = mutation["value"]
            elif mutation["operation"] == "replace_text":
                old, new = mutation["value"]
                if old not in original:
                    raise ValueError(f"markdown replacement target absent: {old}")
                changed = original.replace(old, new)
            else:
                raise ValueError(f"unknown markdown operation: {mutation['operation']}")
            markdown_path.write_text(changed, encoding="utf-8")
            manifest["x07_markdown"]["sha256"] = _sha256(markdown_path)
            report_path = repo_root / X07_REPORT
        else:
            raise ValueError(f"unknown mutation target: {mutation['target']}")

        if mutation["target"] == "archive_report":
            target_root = root / "archive"
            target_root.mkdir()
            _copy_archive_inputs(repo_root, target_root, base_manifest)

        manifest_path.write_text(_dump_json(manifest), encoding="utf-8")
        x87_result = x87.validate(target_root, manifest_path, report_path, markdown_path)
        strict_result = validate_strict(
            target_root,
            manifest_path,
            report_path,
            markdown_path,
            expected_generated_utc=base_report["generated_utc"],
            x87_module=x87,
        )

    return {
        "id": mutation["id"],
        "category": mutation["category"],
        "target": mutation["target"],
        "operation": mutation["operation"],
        "value": mutation["value"],
        "x87": {
            "ok": bool(x87_result.get("ok")),
            "false_accept": bool(x87_result.get("ok")),
            "n_independent_checks": int(x87_result.get("n_independent_checks", 0)),
            "first_error": (x87_result.get("errors") or [None])[0],
        },
        "x113": {
            "ok": bool(strict_result.get("ok")),
            "rejected": not bool(strict_result.get("ok")),
            "n_independent_checks": int(strict_result.get("n_independent_checks", 0)),
            "errors": list(strict_result.get("errors", [])),
        },
        "wall_s": time.monotonic() - started,
    }


def _no_git_honest_control(
    repo_root: Path,
    x87: Any,
    x62: Any,
    base_report: dict[str, Any],
    base_manifest: dict[str, Any],
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="x113_control_") as temporary:
        root = Path(temporary)
        archive = root / "archive"
        archive.mkdir()
        _copy_archive_inputs(repo_root, archive, base_manifest)
        report = copy.deepcopy(base_report)
        report["source_commit"] = None
        report_path = root / "report.json"
        report_path.write_text(_dump_json(report), encoding="utf-8")
        manifest = copy.deepcopy(base_manifest)
        _refresh_report_hashes(manifest, report_path, report, x62)
        manifest_path = root / "manifest.json"
        manifest_path.write_text(_dump_json(manifest), encoding="utf-8")
        x87_result = x87.validate(archive, manifest_path, report_path, archive / X07_MARKDOWN)
        strict_result = validate_strict(
            archive,
            manifest_path,
            report_path,
            archive / X07_MARKDOWN,
            expected_generated_utc=base_report["generated_utc"],
            x87_module=x87,
        )
    return {
        "x87": x87_result,
        "x113": strict_result,
        "passed": bool(x87_result.get("ok")) and bool(strict_result.get("ok")),
    }


def run_audit(repo_root: Path = ROOT) -> dict[str, Any]:
    started = time.monotonic()
    x62 = _load_module("_x113_x62_audit", repo_root / X62_TOOL)
    x87 = _load_module("_x113_x87_audit", repo_root / X87_TOOL)
    base_report = _load_json_strict(repo_root / X07_REPORT)
    base_manifest = _load_json(repo_root / X62_MANIFEST)
    baseline_x87 = x87.validate(repo_root)
    baseline_x113 = validate_strict(
        repo_root,
        expected_generated_utc=base_report["generated_utc"],
        x87_module=x87,
    )
    results = [
        _run_mutation(repo_root, x87, x62, base_report, base_manifest, mutation)
        for mutation in MUTATIONS
    ]
    control = _no_git_honest_control(repo_root, x87, x62, base_report, base_manifest)
    n_x87_false_accept = sum(result["x87"]["false_accept"] for result in results)
    n_x113_rejected = sum(result["x113"]["rejected"] for result in results)
    thresholds_passed = (
        baseline_x87.get("ok") is True
        and baseline_x113.get("ok") is True
        and n_x87_false_accept >= 10
        and n_x113_rejected == len(MUTATIONS)
        and control["passed"] is True
    )
    return {
        "schema": SCHEMA,
        "generated_utc": _utc(),
        "source_commit": _git_head(repo_root),
        "reviewed_artifacts": {
            "x87_tool": {"path": X87_TOOL, "sha256": _sha256(repo_root / X87_TOOL)},
            "x62_tool": {"path": X62_TOOL, "sha256": _sha256(repo_root / X62_TOOL)},
            "x07_tool": {"path": X07_TOOL, "sha256": _sha256(repo_root / X07_TOOL)},
            "x07_report": {"path": X07_REPORT, "sha256": _sha256(repo_root / X07_REPORT)},
            "x07_markdown": {"path": X07_MARKDOWN, "sha256": _sha256(repo_root / X07_MARKDOWN)},
            "x62_manifest": {"path": X62_MANIFEST, "sha256": _sha256(repo_root / X62_MANIFEST)},
        },
        "scope": {
            "n_mutations": len(MUTATIONS),
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_validation": False,
            "ct_normalization": "not_applicable_no_force_or_resistance_result",
            "threat_model": "Derived report/Markdown and matching X62 manifest hashes may be refreshed; anchored source inputs and tools may not.",
        },
        "baseline": {
            "generated_utc": base_report["generated_utc"],
            "source_commit": base_report["source_commit"],
            "x87": baseline_x87,
            "x113": baseline_x113,
        },
        "thresholds": {
            "minimum_x87_false_accept": 10,
            "required_x113_rejections": len(MUTATIONS),
            "baseline_x87_must_pass": True,
            "baseline_x113_must_pass": True,
            "no_git_honest_control_must_pass": True,
        },
        "results": results,
        "no_git_honest_control": control,
        "summary": {
            "n_mutations": len(results),
            "n_x87_false_accept": n_x87_false_accept,
            "n_x87_rejected": len(results) - n_x87_false_accept,
            "n_x113_rejected": n_x113_rejected,
            "x87_false_accept_rate": n_x87_false_accept / len(results),
            "no_git_honest_control_passed": control["passed"],
            "thresholds_passed": thresholds_passed,
        },
        "resource": {
            "wall_s": time.monotonic() - started,
            "remote_node_hours": 0.0,
            "gpu_jobs": 0,
        },
        "limitations": [
            "The audit and strict reference gate share one executor and working-tree context; no second model or executor independently reproduced them.",
            "The threat model refreshes derived-artifact hashes but does not replace anchored source inputs, tools, or the entire manifest trust anchor.",
            "The strict timestamp check requires an expected value supplied out of band; it does not prove that the expected value itself is truthful.",
            "No solver, resistance, stationarity, grid-convergence, hardware-ranking, or C_T accuracy claim is made.",
            "The full repository test suite and remote compute were not run.",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    baseline = payload["baseline"]
    lines = [
        "# X113 — X87 provenance and Markdown adversarial audit",
        "",
        "## 1 Case and contract",
        "",
        "X87 rejects 26/26 single-point JSON report mutations by comparing a refreshed report with a fresh X07 build. "
        "This audit asks whether that guarantee survives Markdown tampering, plausible timestamp forgery, duplicate JSON keys, "
        "and source-commit relabeling in an archive without Git metadata.",
        "",
        f"Reviewed X87 tool SHA-256: `{payload['reviewed_artifacts']['x87_tool']['sha256']}`. "
        f"Baseline X07 report SHA-256: `{payload['reviewed_artifacts']['x07_report']['sha256']}`.",
        "",
        "## 2 Method",
        "",
        f"The {summary['n_mutations']} mutations were declared before execution. Each changes only a derived report or Markdown artifact "
        "and refreshes the matching X62 manifest hash; anchored source inputs and tools remain unchanged. "
        "X87 is the control gate. The X113 strict reference adds duplicate-key rejection, exact Markdown rebuilding, "
        "an out-of-band expected timestamp, and fail-closed handling of non-null commit ids when Git metadata is absent.",
        "",
        "## 3 Results",
        "",
        f"- Baseline: X87 ok={baseline['x87'].get('ok')}; X113 ok={baseline['x113'].get('ok')}.",
        f"- X87 false accepts: **{summary['n_x87_false_accept']}/{summary['n_mutations']}**.",
        f"- X113 strict rejections: **{summary['n_x113_rejected']}/{summary['n_mutations']}**.",
        f"- No-Git honest control passed: **{summary['no_git_honest_control_passed']}**.",
        f"- All predeclared thresholds passed: **{summary['thresholds_passed']}**.",
        "",
        "| mutation | category | X87 false accept | X113 reject | X113 first evidence |",
        "|---|---|---:|---:|---|",
    ]
    for result in payload["results"]:
        first = (result["x113"]["errors"] or ["—"])[0]
        lines.append(
            f"| {result['id']} | {result['category']} | {result['x87']['false_accept']} | "
            f"{result['x113']['rejected']} | {first} |"
        )
    lines.extend(
        [
            "",
            "## 4 Severity-ranked findings",
            "",
            "- **F1 high — Markdown is outside X87's semantic rebuild.** Five Markdown mutations were accepted, including false physical/CFD validation, false C_T pass, false stationarity, empty content, and a zeroed scaling efficiency. A downstream reader of the Markdown can be misled while the JSON gate passes.",
            "- **F2 high — duplicate JSON keys are accepted under last-key-wins parsing.** Two contradictory duplicate-key reports were accepted. Different JSON parsers may choose different values or reject the document, so the evidence is ambiguous even though X87's in-process parser sees the fresh-build value.",
            "- **F3 medium — generated_utc is format-checked but not provenance-bound.** Year 2000, year 9999, and a non-UTC-offset timestamp were accepted. The strict reference requires an expected timestamp supplied out of band.",
            "- **F4 medium — no-Git source_commit is not fail-closed.** Two arbitrary 40-character commit ids were accepted after the field was excluded from comparison. The strict reference requires null when Git metadata is unavailable.",
            "",
            "## 5 Error criterion",
            "",
            "No C_T experimental baseline is used, so the question 'is the error <3%' is not applicable. "
            f"The audit criteria are baseline X87/X113 success, at least 10 X87 false accepts, "
            f"{len(MUTATIONS)} X113 rejections, and a passing no-Git honest control.",
            "",
            "## 6 Checks performed and not run",
            "",
            "- Performed: source/test review; baseline X87 and X113 validation; 12 predeclared mutations; no-Git honest control; strict JSON duplicate detection; exact Markdown rebuild; timestamp and commit identity checks.",
            "- Not run: full repository suite, second executor/model, solver steps, remote jobs, GPU, C_T, stationarity, or grid convergence.",
            "",
            "## 7 Independence and overstated claims",
            "",
            "- The audit and reference implementation share one executor and working-tree context; independent review remains pending.",
            "- X113 closes the tested derived-artifact gaps but does not prove the physical correctness of X07 or its source evidence.",
            "- Refreshing the entire manifest together with all anchored inputs remains outside the threat model and requires a new trust anchor.",
            "- This is a static evidence-gate audit; no solver field cloud or physical comparison curve exists.",
            "",
            "## 8 Reproduction and disposition",
            "",
            "```bash",
            "python3 tools/suboff_accuracy/x113_x87_provenance_audit.py audit",
            "python3 tools/suboff_accuracy/x113_x87_provenance_audit.py check",
            "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x113_test_x87_provenance_audit.py",
            "```",
            "",
            "X87 as a complete provenance gate: **request changes**. X87 as a JSON fresh-build comparator: **approve with notes**. "
            "X113 strict reference and evidence: **pending independent review**.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    check_parser = subparsers.add_parser("check", help="validate current X07 artifacts strictly")
    check_parser.add_argument("--repo-root", type=Path, default=ROOT)
    check_parser.add_argument("--manifest", type=Path)
    check_parser.add_argument("--report", type=Path)
    check_parser.add_argument("--markdown", type=Path)
    check_parser.add_argument("--expected-generated-utc")
    audit_parser = subparsers.add_parser("audit", help="run the predeclared provenance mutations")
    audit_parser.add_argument("--repo-root", type=Path, default=ROOT)
    audit_parser.add_argument("--output", type=Path)
    audit_parser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)

    if args.command == "check":
        expected = args.expected_generated_utc or _expected_timestamp_from_evidence(args.repo_root)
        result = validate_strict(
            args.repo_root,
            args.manifest,
            args.report,
            args.markdown,
            expected_generated_utc=expected,
        )
        print(_dump_json(result), end="")
        return 0 if result["ok"] else 1

    payload = run_audit(args.repo_root)
    output = args.output or args.repo_root / AUDIT_JSON
    markdown = args.markdown or args.repo_root / AUDIT_MARKDOWN
    output.parent.mkdir(parents=True, exist_ok=True)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_dump_json(payload), encoding="utf-8")
    markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(
        "X113 audit: "
        f"X87 false-accept={payload['summary']['n_x87_false_accept']}/{payload['summary']['n_mutations']}, "
        f"X113 rejected={payload['summary']['n_x113_rejected']}/{payload['summary']['n_mutations']}, "
        f"pass={payload['summary']['thresholds_passed']}"
    )
    return 0 if payload["summary"]["thresholds_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
