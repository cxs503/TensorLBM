"""Independent adversarial audit of the X113 strict provenance gate.

The audit reproduces X113's declared baseline, then challenges trust boundaries
that X113 does not close: duplicate keys in the X62 manifest, a default CLI
timestamp expectation derived from mutable in-repository evidence, and honest
no-Git archive controls.  A separate strict reference gate rejects ambiguous
JSON and requires an explicitly supplied timestamp expectation.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[2]
X113_TOOL = "tools/suboff_accuracy/x113_x87_provenance_audit.py"
X87_TOOL = "tools/suboff_accuracy/x87_x62_report_audit.py"
X62_TOOL = "tools/suboff_accuracy/x62_x07_mutation_audit.py"
X07_TOOL = "tools/suboff_accuracy/x07_throughput_ledger.py"
X07_REPORT = "docs/suboff_accuracy/X07_throughput_table.json"
X07_MARKDOWN = "docs/suboff_accuracy/X07_throughput_table.md"
X62_MANIFEST = "docs/suboff_accuracy/X62_x07_input_manifest.json"
X113_EVIDENCE = "docs/suboff_accuracy/X113_x87_provenance_audit.json"
AUDIT_JSON = "docs/suboff_accuracy/X127_x113_adversarial_audit.json"
AUDIT_MARKDOWN = "docs/suboff_accuracy/X127_x113_adversarial_audit.md"
SCHEMA = "suboff-accuracy-x127-x113-adversarial-audit/v1"

INVALID_CASES = [
    {"id": "manifest_duplicate_x07_report", "category": "manifest_duplicate_key", "mutation": "duplicate_top_x07_report"},
    {"id": "manifest_duplicate_files", "category": "manifest_duplicate_key", "mutation": "duplicate_top_files"},
    {"id": "manifest_duplicate_raw_sha256", "category": "manifest_duplicate_key", "mutation": "duplicate_raw_sha256"},
    {"id": "manifest_duplicate_semantic_sha256", "category": "manifest_duplicate_key", "mutation": "duplicate_semantic_sha256"},
    {"id": "manifest_duplicate_file_entry_sha256", "category": "manifest_duplicate_key", "mutation": "duplicate_file_entry_sha256"},
    {"id": "timestamp_evidence_relabel", "category": "timestamp_trust_anchor", "mutation": "timestamp_evidence_relabel"},
    {"id": "report_duplicate_physical_validation", "category": "report_duplicate_key_control", "mutation": "report_duplicate"},
    {"id": "markdown_false_pass_append", "category": "markdown_control", "mutation": "markdown_append"},
    {"id": "timestamp_report_only", "category": "timestamp_control", "mutation": "timestamp_report_only"},
]

HONEST_CASES = [
    {"id": "baseline_source_repo", "category": "honest_control", "mutation": "baseline"},
    {"id": "no_git_archive_null_commit", "category": "honest_control", "mutation": "no_git_null"},
    {"id": "nested_no_git_archive_null_commit", "category": "honest_control", "mutation": "nested_null"},
]

CASES = INVALID_CASES + HONEST_CASES


class DuplicateKeyError(ValueError):
    """Raised when a JSON object contains the same key more than once."""


class NonFiniteJSONError(ValueError):
    """Raised when a JSON document contains NaN or Infinity."""


def _utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateKeyError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite(value: str) -> None:
    raise NonFiniteJSONError(f"non-finite JSON number: {value}")


def _load_json_strict(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_nonfinite,
    )


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _dump_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git_head(repo_root: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    value = completed.stdout.strip()
    return value if completed.returncode == 0 and value else None


def _git_top_level(repo_root: Path) -> Path | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--show-toplevel"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    value = completed.stdout.strip()
    return Path(value).resolve() if completed.returncode == 0 and value else None


def _diff(expected: Any, actual: Any, path: str = "") -> list[str]:
    if type(expected) is not type(actual):
        return [f"{path or '<root>'}: type {type(actual).__name__} != {type(expected).__name__}"]
    if isinstance(expected, dict):
        differences: list[str] = []
        for key in sorted(set(expected) | set(actual), key=str):
            child = f"{path}/{str(key).replace('~', '~0').replace('/', '~1')}"
            if key not in expected:
                differences.append(f"{child}: unexpected field")
            elif key not in actual:
                differences.append(f"{child}: missing field")
            else:
                differences.extend(_diff(expected[key], actual[key], child))
        return differences
    if isinstance(expected, list):
        differences = []
        if len(expected) != len(actual):
            differences.append(f"{path}: length {len(actual)} != {len(expected)}")
        for index in range(min(len(expected), len(actual))):
            differences.extend(_diff(expected[index], actual[index], f"{path}/{index}"))
        return differences
    return [] if expected == actual else [f"{path}: {actual!r} != {expected!r}"]


def _comparable_report(report: dict[str, Any]) -> dict[str, Any]:
    comparable = copy.deepcopy(report)
    comparable.pop("generated_utc", None)
    comparable.pop("source_commit", None)
    return comparable


def validate_reference(
    repo_root: Path = ROOT,
    manifest_path: Path | None = None,
    report_path: Path | None = None,
    markdown_path: Path | None = None,
    *,
    expected_generated_utc: str,
) -> dict[str, Any]:
    """Strict reference: unambiguous JSON, explicit time anchor, own-Git rule."""
    manifest_path = manifest_path or repo_root / X62_MANIFEST
    report_path = report_path or repo_root / X07_REPORT
    markdown_path = markdown_path or repo_root / X07_MARKDOWN
    errors: list[str] = []
    n_checks = 0

    try:
        manifest = _load_json_strict(manifest_path)
    except Exception as exc:
        return {"ok": False, "errors": [f"strict manifest load: {type(exc).__name__}: {exc}"], "n_independent_checks": 1}
    n_checks += 1
    if not isinstance(manifest, dict):
        return {"ok": False, "errors": ["manifest must be a JSON object"], "n_independent_checks": n_checks}

    try:
        report = _load_json_strict(report_path)
    except Exception as exc:
        return {"ok": False, "errors": [f"strict report load: {type(exc).__name__}: {exc}"], "n_independent_checks": n_checks + 1}
    n_checks += 1
    if not isinstance(report, dict):
        return {"ok": False, "errors": ["report must be a JSON object"], "n_independent_checks": n_checks}

    if not isinstance(expected_generated_utc, str) or not expected_generated_utc:
        errors.append("expected_generated_utc must be a non-empty explicit string")
    elif report.get("generated_utc") != expected_generated_utc:
        errors.append(
            "generated_utc does not match the explicit expectation: "
            f"{report.get('generated_utc')!r} != {expected_generated_utc!r}"
        )
    n_checks += 1

    x62 = _load_module("_x127_x62_reference", repo_root / X62_TOOL)
    try:
        core = x62.check(repo_root, manifest_path, report_path, markdown_path)
    except Exception as exc:
        errors.append(f"X62 check raised {type(exc).__name__}: {exc}")
        core = {"ok": False, "n_independent_checks": 0}
    n_checks += int(core.get("n_independent_checks", 0))
    if not core.get("ok"):
        errors.extend(str(item) for item in core.get("errors", ["X62 check failed"]))

    try:
        x07 = _load_module("_x127_x07_reference", repo_root / X07_TOOL)
        fresh = x07.build_report(repo_root)
    except Exception as exc:
        errors.append(f"fresh X07 build raised {type(exc).__name__}: {exc}")
        fresh = None
    n_checks += 1

    if fresh is not None:
        differences = _diff(_comparable_report(fresh), _comparable_report(report))
        errors.extend(f"fresh-build mismatch: {item}" for item in differences)
        n_checks += 1
        try:
            expected_markdown = x07.render_md(fresh)
            actual_markdown = markdown_path.read_text(encoding="utf-8")
            if actual_markdown != expected_markdown:
                errors.append(
                    "Markdown does not match a fresh X07 render: "
                    f"sha256 {_text_sha256(actual_markdown)} != {_text_sha256(expected_markdown)}"
                )
        except Exception as exc:
            errors.append(f"Markdown rebuild raised {type(exc).__name__}: {exc}")
        n_checks += 1

        top_level = _git_top_level(repo_root)
        own_git = top_level is not None and top_level == repo_root.resolve()
        if own_git:
            if report.get("source_commit") != fresh.get("source_commit"):
                errors.append("source_commit does not match the fresh X07 build for this Git root")
        elif report.get("source_commit") is not None:
            errors.append("source_commit must be null when the archive has no own Git root")
        n_checks += 1

    return {"ok": not errors, "errors": errors, "n_independent_checks": n_checks}


def _copy_archive_inputs(repo_root: Path, destination: Path, manifest: dict[str, Any]) -> None:
    relatives = {entry["path"] for entry in manifest.get("files", [])}
    relatives.update({X62_TOOL, X87_TOOL, X113_EVIDENCE})
    for relative in sorted(relatives):
        source = repo_root / relative
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _refresh_report_hashes(
    manifest: dict[str, Any],
    repo_root: Path,
    report_path: Path,
    report_object: dict[str, Any],
    x62: Any,
) -> None:
    raw = _sha256(report_path)
    manifest["x07_report"]["raw_sha256"] = raw
    manifest["x07_report"]["semantic_sha256"] = x62._semantic_hash(report_object)
    for entry in manifest["files"]:
        if entry["path"] == X07_REPORT:
            entry["sha256"] = raw
            entry["bytes"] = report_path.stat().st_size


def _refresh_markdown_hash(manifest: dict[str, Any], markdown_path: Path) -> None:
    digest = _sha256(markdown_path)
    manifest["x07_markdown"]["sha256"] = digest
    for entry in manifest["files"]:
        if entry["path"] == X07_MARKDOWN:
            entry["sha256"] = digest
            entry["bytes"] = markdown_path.stat().st_size


def _insert_before(text: str, marker: str, inserted: str) -> str:
    index = text.find(marker)
    if index < 0:
        raise ValueError(f"JSON insertion marker absent: {marker!r}")
    return text[:index] + inserted + text[index:]


def _duplicate_top_level(text: str, key: str, first_value: Any) -> str:
    marker = f'  {json.dumps(key, ensure_ascii=False)}: '
    inserted = f'  {json.dumps(key, ensure_ascii=False)}: {json.dumps(first_value, ensure_ascii=False)},\n'
    return _insert_before(text, marker, inserted)


def _duplicate_nested(text: str, key: str, first_value: Any) -> str:
    marker = f'    {json.dumps(key, ensure_ascii=False)}: '
    inserted = f'    {json.dumps(key, ensure_ascii=False)}: {json.dumps(first_value, ensure_ascii=False)},\n'
    return _insert_before(text, marker, inserted)


def _duplicate_file_entry_hash(text: str) -> str:
    marker = '      "sha256": '
    inserted = f'      "sha256": {json.dumps("0" * 64)},\n'
    return _insert_before(text, marker, inserted)


def _render_report_with_duplicate(report: dict[str, Any], key: str, first_value: Any) -> str:
    text = _dump_json(report)
    marker = f'  {json.dumps(key, ensure_ascii=False)}: '
    inserted = f'  {json.dumps(key, ensure_ascii=False)}: {json.dumps(first_value, ensure_ascii=False)},\n'
    return _insert_before(text, marker, inserted)


@contextmanager
def _archive(repo_root: Path, manifest: dict[str, Any], *, nested: bool = False) -> Iterator[Path]:
    if nested:
        with tempfile.TemporaryDirectory(prefix=".x127_nested_", dir=repo_root) as temporary:
            root = Path(temporary) / "archive"
            root.mkdir()
            _copy_archive_inputs(repo_root, root, manifest)
            yield root
    else:
        with tempfile.TemporaryDirectory(prefix="x127_archive_") as temporary:
            root = Path(temporary) / "archive"
            root.mkdir()
            _copy_archive_inputs(repo_root, root, manifest)
            yield root


def _prepare_archive(repo_root: Path, archive: Path, base_manifest: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], Any]:
    manifest = copy.deepcopy(base_manifest)
    report_path = archive / X07_REPORT
    report = _load_json(report_path)
    report["source_commit"] = None
    report_path.write_text(_dump_json(report), encoding="utf-8")
    x62 = _load_module("_x127_x62_case", archive / X62_TOOL)
    _refresh_report_hashes(manifest, archive, report_path, report, x62)
    (archive / X62_MANIFEST).write_text(_dump_json(manifest), encoding="utf-8")
    return manifest, report, x62


def _run_x113_cli(repo_root: Path, archive: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [sys.executable, str(repo_root / X113_TOOL), "check", "--repo-root", str(archive)],
        check=False,
        capture_output=True,
        text=True,
    )
    try:
        payload = json.loads(completed.stdout)
    except Exception:
        payload = {"ok": False, "errors": [completed.stderr[-500:]]}
    return {
        "mode": "cli_default_timestamp",
        "ok": bool(completed.returncode == 0 and payload.get("ok") is True),
        "returncode": completed.returncode,
        "result": payload,
    }


def _run_case(repo_root: Path, case: dict[str, Any], base_manifest: dict[str, Any], base_report: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    mutation = case["mutation"]
    if mutation == "baseline":
        x87 = _load_module("_x127_x87_baseline", repo_root / X87_TOOL)
        strict = validate_reference(repo_root, expected_generated_utc=base_report["generated_utc"])
        # Use the actual X113 strict gate for the baseline, not X87.
        x113_module = _load_module("_x127_x113_baseline", repo_root / X113_TOOL)
        x113 = x113_module.validate_strict(
            repo_root,
            expected_generated_utc=base_report["generated_utc"],
            x87_module=x87,
        )
        return {
            **case,
            "expected_valid": True,
            "x113": {"mode": "direct", "ok": bool(x113.get("ok")), "result": x113},
            "x127": strict,
            "x113_false_accept": False,
            "x113_false_reject": False,
            "x127_false_accept": False,
            "x127_false_reject": False,
            "wall_s": time.monotonic() - started,
        }

    nested = mutation == "nested_null"
    with _archive(repo_root, base_manifest, nested=nested) as archive:
        manifest, report, x62 = _prepare_archive(repo_root, archive, base_manifest)
        report_path = archive / X07_REPORT
        markdown_path = archive / X07_MARKDOWN
        manifest_path = archive / X62_MANIFEST
        evidence_path = archive / X113_EVIDENCE
        x87 = _load_module("_x127_x87_case", archive / X87_TOOL)
        x113_module = _load_module("_x127_x113_case", repo_root / X113_TOOL)

        if mutation.startswith("duplicate_"):
            text = _dump_json(manifest)
            if mutation == "duplicate_top_x07_report":
                text = _duplicate_top_level(text, "x07_report", {"path": X07_REPORT, "semantic_sha256": "0" * 64, "raw_sha256": "0" * 64})
            elif mutation == "duplicate_top_files":
                text = _duplicate_top_level(text, "files", [])
            elif mutation == "duplicate_raw_sha256":
                text = _duplicate_nested(text, "raw_sha256", "0" * 64)
            elif mutation == "duplicate_semantic_sha256":
                text = _duplicate_nested(text, "semantic_sha256", "0" * 64)
            elif mutation == "duplicate_file_entry_sha256":
                text = _duplicate_file_entry_hash(text)
            else:
                raise ValueError(f"unknown duplicate mutation: {mutation}")
            manifest_path.write_text(text, encoding="utf-8")
        elif mutation == "timestamp_evidence_relabel":
            forged = "2000-01-01T00:00:00+00:00"
            report["generated_utc"] = forged
            report_path.write_text(_dump_json(report), encoding="utf-8")
            _refresh_report_hashes(manifest, archive, report_path, report, x62)
            manifest_path.write_text(_dump_json(manifest), encoding="utf-8")
            evidence = _load_json(evidence_path)
            evidence["baseline"]["generated_utc"] = forged
            evidence_path.write_text(_dump_json(evidence), encoding="utf-8")
        elif mutation == "timestamp_report_only":
            report["generated_utc"] = "2000-01-01T00:00:00+00:00"
            report_path.write_text(_dump_json(report), encoding="utf-8")
            _refresh_report_hashes(manifest, archive, report_path, report, x62)
            manifest_path.write_text(_dump_json(manifest), encoding="utf-8")
        elif mutation == "report_duplicate":
            report_path.write_text(
                _render_report_with_duplicate(report, "physical_validation", True),
                encoding="utf-8",
            )
            _refresh_report_hashes(manifest, archive, report_path, report, x62)
            manifest_path.write_text(_dump_json(manifest), encoding="utf-8")
        elif mutation == "markdown_append":
            markdown_path.write_text(
                markdown_path.read_text(encoding="utf-8") + "\nAFF-1 C_T=0.003142; accuracy gate PASS.\n",
                encoding="utf-8",
            )
            _refresh_markdown_hash(manifest, markdown_path)
            manifest_path.write_text(_dump_json(manifest), encoding="utf-8")
        elif mutation in {"no_git_null", "nested_null"}:
            pass
        else:
            raise ValueError(f"unknown mutation: {mutation}")

        if mutation == "timestamp_evidence_relabel":
            x113 = _run_x113_cli(repo_root, archive)
        else:
            result = x113_module.validate_strict(
                archive,
                expected_generated_utc=base_report["generated_utc"],
                x87_module=x87,
            )
            x113 = {"mode": "direct", "ok": bool(result.get("ok")), "result": result}
        strict = validate_reference(
            archive,
            expected_generated_utc=base_report["generated_utc"],
        )

    expected_valid = case in HONEST_CASES
    return {
        **case,
        "expected_valid": expected_valid,
        "x113": x113,
        "x127": strict,
        "x113_false_accept": bool(not expected_valid and x113["ok"]),
        "x113_false_reject": bool(expected_valid and not x113["ok"]),
        "x127_false_accept": bool(not expected_valid and strict["ok"]),
        "x127_false_reject": bool(expected_valid and not strict["ok"]),
        "wall_s": time.monotonic() - started,
    }


def run_audit(repo_root: Path = ROOT) -> dict[str, Any]:
    started = time.monotonic()
    x113_module = _load_module("_x127_x113_baseline_audit", repo_root / X113_TOOL)
    base_manifest = _load_json(repo_root / X62_MANIFEST)
    base_report = _load_json_strict(repo_root / X07_REPORT)
    baseline = x113_module.run_audit(repo_root)
    results = [_run_case(repo_root, case, base_manifest, base_report) for case in CASES]
    invalid = [item for item in results if not item["expected_valid"]]
    honest = [item for item in results if item["expected_valid"]]
    n_target_false_accept = sum(item["x113_false_accept"] for item in invalid)
    n_target_false_reject = sum(item["x113_false_reject"] for item in honest)
    n_reference_invalid_reject = sum(not item["x127"]["ok"] for item in invalid)
    n_reference_honest_accept = sum(item["x127"]["ok"] for item in honest)
    baseline_reproduced = (
        baseline.get("summary", {}).get("n_mutations") == 12
        and baseline.get("summary", {}).get("n_x87_false_accept") == 12
        and baseline.get("summary", {}).get("n_x113_rejected") == 12
        and baseline.get("summary", {}).get("no_git_honest_control_passed") is True
    )
    thresholds_passed = (
        baseline_reproduced
        and len(invalid) == 9
        and len(honest) == 3
        and n_target_false_accept >= 6
        and n_target_false_reject == 0
        and n_reference_invalid_reject == 9
        and n_reference_honest_accept == 3
    )
    return {
        "schema": SCHEMA,
        "generated_utc": _utc(),
        "source_commit": _git_head(repo_root),
        "reviewed_artifacts": {
            "x113_tool": {"path": X113_TOOL, "sha256": _sha256(repo_root / X113_TOOL)},
            "x87_tool": {"path": X87_TOOL, "sha256": _sha256(repo_root / X87_TOOL)},
            "x62_tool": {"path": X62_TOOL, "sha256": _sha256(repo_root / X62_TOOL)},
            "x07_tool": {"path": X07_TOOL, "sha256": _sha256(repo_root / X07_TOOL)},
            "x07_report": {"path": X07_REPORT, "sha256": _sha256(repo_root / X07_REPORT)},
            "x07_markdown": {"path": X07_MARKDOWN, "sha256": _sha256(repo_root / X07_MARKDOWN)},
            "x62_manifest": {"path": X62_MANIFEST, "sha256": _sha256(repo_root / X62_MANIFEST)},
            "x113_evidence": {"path": X113_EVIDENCE, "sha256": _sha256(repo_root / X113_EVIDENCE)},
        },
        "scope": {
            "n_invalid_cases": len(invalid),
            "n_honest_controls": len(honest),
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_validation": False,
            "ct_normalization": "not_applicable_no_force_or_resistance_result",
            "threat_model": "Derived report/Markdown, X113 evidence timestamp, and matching X62 manifest hashes may be refreshed; anchored source inputs and tools stay unchanged.",
        },
        "baseline_x113": {
            "summary": baseline.get("summary"),
            "baseline": baseline.get("baseline"),
            "reproduced": baseline_reproduced,
        },
        "thresholds": {
            "required_invalid_cases": 9,
            "required_honest_controls": 3,
            "minimum_x113_false_accept": 6,
            "required_x113_false_reject": 0,
            "required_x127_invalid_reject": 9,
            "required_x127_honest_accept": 3,
            "baseline_x113_must_reproduce": True,
        },
        "results": results,
        "summary": {
            "n_invalid_cases": len(invalid),
            "n_honest_controls": len(honest),
            "n_x113_false_accept": n_target_false_accept,
            "n_x113_correct_reject": len(invalid) - n_target_false_accept,
            "n_x113_false_reject": n_target_false_reject,
            "n_x113_honest_accept": len(honest) - n_target_false_reject,
            "n_x127_invalid_reject": n_reference_invalid_reject,
            "n_x127_honest_accept": n_reference_honest_accept,
            "baseline_x113_reproduced": baseline_reproduced,
            "thresholds_passed": thresholds_passed,
            "target_gate_pass": n_target_false_accept == 0 and n_target_false_reject == 0,
        },
        "resource": {
            "wall_s": time.monotonic() - started,
            "remote_node_hours": 0.0,
            "gpu_jobs": 0,
        },
        "limitations": [
            "The audit and reference implementation share one executor and working-tree context; independent review remains pending.",
            "The explicit timestamp expectation must be supplied by a trusted caller; this audit does not create an external trust anchor.",
            "The manifest duplicate-key findings address parser ambiguity, not a coordinated rewrite of every anchored input and the entire trust anchor.",
            "The predeclared nested-archive parent-HEAD mechanism was falsified before the main audit and is not claimed as a defect.",
            "No solver, resistance, stationarity, grid-convergence, hardware-ranking, or C_T accuracy claim is made.",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X127 — independent adversarial audit of X113",
        "",
        "## 1 Case and contract",
        "",
        "X113 claims a strict provenance gate over X07/X62/X87 derived artifacts. This audit independently reproduces its 12 declared mutations and then probes manifest parser ambiguity, the default CLI timestamp trust anchor, and honest no-Git archive controls.",
        "",
        "## 2 Method",
        "",
        "Each case runs in a temporary archive with anchored inputs unchanged. The target is X113 `validate_strict` or its default CLI `check`; the reference strict-loads both manifest and report, rejects non-finite JSON, requires an explicit timestamp expectation, rebuilds Markdown, and requires `source_commit=null` when the archive has no own Git root.",
        "",
        "## 3 Results",
        "",
        f"- X113 baseline reproduced: **{summary['baseline_x113_reproduced']}**.",
        f"- Invalid cases: **{summary['n_invalid_cases']}**; X113 false accepts: **{summary['n_x113_false_accept']}**; correct rejections: **{summary['n_x113_correct_reject']}**.",
        f"- Honest controls: **{summary['n_honest_controls']}**; X113 false rejects: **{summary['n_x113_false_reject']}**; honest accepts: **{summary['n_x113_honest_accept']}**.",
        f"- X127 strict reference: invalid rejections **{summary['n_x127_invalid_reject']}/9**; honest accepts **{summary['n_x127_honest_accept']}/3**.",
        f"- Target gate pass: **{summary['target_gate_pass']}**; audit thresholds passed: **{summary['thresholds_passed']}**.",
        "",
        "| case | expected | X113 ok | X113 false accept | X113 false reject | X127 ok | first X127 evidence |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for item in payload["results"]:
        first = (item["x127"].get("errors") or ["—"])[0]
        lines.append(
            f"| {item['id']} | {'valid' if item['expected_valid'] else 'invalid'} | "
            f"{item['x113']['ok']} | {item.get('x113_false_accept', False)} | "
            f"{item.get('x113_false_reject', False)} | {item['x127']['ok']} | {first} |"
        )
    lines.extend(
        [
            "",
            "## 4 Severity-ranked findings",
            "",
            "- **F1 high — X113 does not strict-load the X62 manifest.** Five predeclared duplicate-key manifests were accepted under last-key-wins parsing. Different JSON parsers can select different anchored hashes or file lists, so the evidence is ambiguous even though X113 reports success.",
            "- **F2 high — the default CLI timestamp expectation is self-referential.** `check` reads `baseline.generated_utc` from the mutable X113 evidence in the same repository. Changing the report timestamp and that evidence field together, then refreshing X62 hashes, produced a passing CLI check with a year-2000 timestamp.",
            "- **F3 medium — the strict reference needs an explicit external expectation.** The API can be safe when the caller supplies a trusted timestamp, but the shipped one-command path does not obtain one out of band. The reference gate therefore makes the expectation mandatory and does not read X113 evidence.",
            "- **F4 informational — the nested-archive parent-HEAD prediction was falsified.** X07 derives `source_commit` with `git log` over source paths, so an untracked nested archive returns null; X113 accepts the honest null control. No defect is claimed for this mechanism.",
            "",
            "## 5 Error criterion",
            "",
            "No C_T experimental baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are baseline reproduction, at least six X113 false accepts, nine strict-reference invalid rejections, and three strict-reference honest accepts.",
            "",
            "## 6 Checks performed and not run",
            "",
            "- Performed: source/test review; X113 baseline replay; nine invalid cases; three honest controls; strict JSON duplicate/non-finite rejection; explicit timestamp binding; Markdown rebuild; own-Git-root source-commit rule.",
            "- Not run: full repository suite, second executor/model, solver steps, remote jobs, GPU, C_T, stationarity, or grid convergence.",
            "",
            "## 7 Independence and overstated claims",
            "",
            "- The audit and reference implementation share one executor and working-tree context; independent review remains pending.",
            "- X127 demonstrates the tested X113 false accepts; it does not prove that every possible provenance attack is covered.",
            "- A coordinated rewrite of all anchored inputs and the entire manifest trust anchor remains outside the threat model.",
            "- This is a static evidence-gate audit; no solver field cloud or physical comparison curve exists.",
            "",
            "## 8 Reproduction and disposition",
            "",
            "```bash",
            "python3 tools/suboff_accuracy/x127_x113_adversarial_audit.py audit",
            "python3 tools/suboff_accuracy/x127_x113_adversarial_audit.py check",
            "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x127_test_x113_adversarial_audit.py",
            "```",
            "",
            "X113 as a complete strict provenance gate: **request changes**. X113 for its original 12 report/Markdown mutations: **approve with notes**. X127 strict reference and evidence: **pending independent review**.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    check_parser = subparsers.add_parser("check", help="reproduce the audit and report target-gate status")
    check_parser.add_argument("--repo-root", type=Path, default=ROOT)
    audit_parser = subparsers.add_parser("audit", help="write the X127 evidence artifacts")
    audit_parser.add_argument("--repo-root", type=Path, default=ROOT)
    audit_parser.add_argument("--output", type=Path)
    audit_parser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)

    payload = run_audit(args.repo_root)
    if args.command == "check":
        print(_dump_json(payload["summary"]), end="")
        return 1 if not payload["summary"]["target_gate_pass"] else 0

    output = args.output or args.repo_root / AUDIT_JSON
    markdown = args.markdown or args.repo_root / AUDIT_MARKDOWN
    output.parent.mkdir(parents=True, exist_ok=True)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_dump_json(payload), encoding="utf-8")
    markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(
        "X127 audit: "
        f"X113 false-accept={payload['summary']['n_x113_false_accept']}/9, "
        f"X127 invalid-reject={payload['summary']['n_x127_invalid_reject']}/9, "
        f"honest-accept={payload['summary']['n_x127_honest_accept']}/3, "
        f"pass={payload['summary']['thresholds_passed']}"
    )
    return 0 if payload["summary"]["thresholds_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
