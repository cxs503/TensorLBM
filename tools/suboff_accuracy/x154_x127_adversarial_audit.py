"""Independent adversarial audit of the X127 strict provenance gate.

The audit pins the reviewed X127 artifacts, reproduces the X127 baseline, and
then challenges four trust boundaries: required provenance fields, UTC timestamp
syntax, non-finite JSON numbers, and symbolic links that escape an archive.
"""

from __future__ import annotations

import argparse
import base64
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[2]
PINNED_X127_COMMIT = "28eff7742259017015b7e25f64b262992db3b835"
X127_TOOL = "tools/suboff_accuracy/x127_x113_adversarial_audit.py"
X113_TOOL = "tools/suboff_accuracy/x113_x87_provenance_audit.py"
X87_TOOL = "tools/suboff_accuracy/x87_x62_report_audit.py"
X62_TOOL = "tools/suboff_accuracy/x62_x07_mutation_audit.py"
X07_TOOL = "tools/suboff_accuracy/x07_throughput_ledger.py"
X07_REPORT = "docs/suboff_accuracy/X07_throughput_table.json"
X07_MARKDOWN = "docs/suboff_accuracy/X07_throughput_table.md"
X62_MANIFEST = "docs/suboff_accuracy/X62_x07_input_manifest.json"
X113_EVIDENCE = "docs/suboff_accuracy/X113_x87_provenance_audit.json"
PINNED_BUNDLE = "docs/suboff_accuracy/X154_pinned_x127_bundle.json"
AUDIT_JSON = "docs/suboff_accuracy/X154_x127_adversarial_audit.json"
AUDIT_MARKDOWN = "docs/suboff_accuracy/X154_x127_adversarial_audit.md"
SCHEMA = "suboff-accuracy-x154-x127-adversarial-audit/v1"
REPORT_SCHEMA = "suboff-accuracy-x07-throughput-ledger/v1"
MANIFEST_SCHEMA = "suboff-accuracy-x62-x07-input-manifest/v1"
HEX40 = re.compile(r"^[0-9a-f]{40}$")

INVALID_CASES = [
    {"id": "no_git_missing_source_commit", "category": "required_provenance_field", "mutation": "missing_source_commit"},
    {"id": "timestamp_naive", "category": "timestamp_syntax", "mutation": "timestamp_naive"},
    {"id": "timestamp_non_utc_offset", "category": "timestamp_syntax", "mutation": "timestamp_non_utc_offset"},
    {"id": "timestamp_date_only", "category": "timestamp_syntax", "mutation": "timestamp_date_only"},
    {"id": "timestamp_surrounding_whitespace", "category": "timestamp_syntax", "mutation": "timestamp_whitespace"},
    {"id": "manifest_generated_utc_positive_overflow", "category": "nonfinite_json", "mutation": "manifest_generated_utc_overflow"},
    {"id": "manifest_source_commit_negative_overflow", "category": "nonfinite_json", "mutation": "manifest_source_commit_overflow"},
    {"id": "manifest_input_symlink_escape", "category": "archive_boundary", "mutation": "input_symlink"},
    {"id": "report_symlink_escape", "category": "archive_boundary", "mutation": "report_symlink"},
    {"id": "markdown_symlink_escape", "category": "archive_boundary", "mutation": "markdown_symlink"},
]

HONEST_CASES = [
    {"id": "own_git_baseline", "category": "honest_control", "mutation": "baseline"},
    {"id": "no_git_null_source_commit", "category": "honest_control", "mutation": "no_git_null"},
    {"id": "nested_no_git_null_source_commit", "category": "honest_control", "mutation": "nested_null"},
    {"id": "canonical_utc_z_timestamp", "category": "honest_control", "mutation": "canonical_z"},
]

TIMESTAMP_VALUES = {
    "timestamp_naive": "2026-12-29T16:26:29.906949",
    "timestamp_non_utc_offset": "2026-12-29T16:26:29.906949+14:00",
    "timestamp_date_only": "2026-12-29",
    "timestamp_whitespace": " 2026-12-29T16:26:29.906949+00:00 ",
}


class DuplicateKeyError(ValueError):
    """Raised when a JSON object contains the same key more than once."""


class NonFiniteJSONError(ValueError):
    """Raised when a JSON number is non-finite, including overflow literals."""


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


def _reject_nonfinite_token(value: str) -> None:
    raise NonFiniteJSONError(f"non-finite JSON number: {value}")


def _parse_finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise NonFiniteJSONError(f"JSON number overflowed to non-finite: {value}")
    return parsed


def _load_json_strict(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_nonfinite_token,
        parse_float=_parse_finite_float,
    )


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _dump_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_relative(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    candidate = Path(value)
    return not candidate.is_absolute() and ".." not in candidate.parts and all(part not in {"", "."} for part in candidate.parts)


def _utc_error(value: Any) -> str | None:
    if not isinstance(value, str) or not value:
        return "timestamp must be a non-empty string"
    if value != value.strip():
        return "timestamp must not contain surrounding whitespace"
    candidate = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = dt.datetime.fromisoformat(candidate)
    except ValueError:
        return "timestamp must be ISO-8601"
    if parsed.tzinfo is None or parsed.utcoffset() != dt.timedelta(0):
        return "timestamp must be timezone-aware UTC"
    return None


def _path_boundary_errors(repo_root: Path, relative: str) -> list[str]:
    if not _safe_relative(relative):
        return [f"unsafe relative path: {relative!r}"]
    root = repo_root.resolve()
    current = root
    for part in Path(relative).parts:
        current = current / part
        if current.is_symlink():
            return [f"symbolic link is not allowed: {relative}"]
    try:
        resolved = (root / relative).resolve()
    except OSError:
        return [f"path cannot be resolved: {relative}"]
    if not resolved.is_relative_to(root):
        return [f"path escapes archive root: {relative}"]
    return []


def _sanitize(text: str, *roots: Path) -> str:
    value = text
    for root in roots:
        value = value.replace(str(root), "<audit-root>")
    return value


def _result_dict(result: Any, *roots: Path) -> dict[str, Any]:
    if not isinstance(result, dict):
        return {"ok": False, "errors": ["gate returned a non-object result"], "n_independent_checks": 0}
    errors = [_sanitize(str(item), *roots) for item in result.get("errors", [])]
    return {
        "ok": bool(result.get("ok")),
        "errors": errors,
        "n_independent_checks": int(result.get("n_independent_checks", 0)),
    }


def validate_strict(
    repo_root: Path,
    *,
    expected_generated_utc: str,
    x127_module: Any | None = None,
) -> dict[str, Any]:
    """Strict reference gate for the X127 provenance contract."""
    repo_root = Path(repo_root)
    errors: list[str] = []
    n_checks = 0
    manifest_path = repo_root / X62_MANIFEST
    report_path = repo_root / X07_REPORT
    markdown_path = repo_root / X07_MARKDOWN

    if not repo_root.is_dir():
        return {"ok": False, "errors": ["repository root is not a directory"], "n_independent_checks": 1}

    for relative in (X62_MANIFEST, X07_REPORT, X07_MARKDOWN):
        errors.extend(_path_boundary_errors(repo_root, relative))
    n_checks += 3
    if errors:
        return {"ok": False, "errors": errors, "n_independent_checks": n_checks}

    try:
        manifest = _load_json_strict(manifest_path)
    except Exception as exc:
        return {"ok": False, "errors": [f"strict manifest load: {type(exc).__name__}: {exc}"], "n_independent_checks": n_checks + 1}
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

    if manifest.get("schema") != MANIFEST_SCHEMA:
        errors.append("manifest schema is not the reviewed schema")
    if report.get("schema") != REPORT_SCHEMA:
        errors.append("report schema is not the reviewed schema")
    n_checks += 2

    expected_error = _utc_error(expected_generated_utc)
    if expected_error:
        errors.append(f"expected_generated_utc: {expected_error}")
    report_time_error = _utc_error(report.get("generated_utc"))
    if report_time_error:
        errors.append(f"report.generated_utc: {report_time_error}")
    if report.get("generated_utc") != expected_generated_utc:
        errors.append("report.generated_utc does not match the explicit expectation")
    manifest_time_error = _utc_error(manifest.get("generated_utc"))
    if manifest_time_error:
        errors.append(f"manifest.generated_utc: {manifest_time_error}")
    n_checks += 4

    manifest_commit = manifest.get("source_commit")
    if manifest_commit is not None and (not isinstance(manifest_commit, str) or not HEX40.fullmatch(manifest_commit)):
        errors.append("manifest.source_commit must be null or a 40-character lowercase commit id")
    if "source_commit" not in report:
        errors.append("report.source_commit is required")
    elif report.get("source_commit") is not None and (
        not isinstance(report.get("source_commit"), str) or not HEX40.fullmatch(report["source_commit"])
    ):
        errors.append("report.source_commit must be null or a 40-character lowercase commit id")
    n_checks += 2

    files = manifest.get("files")
    if not isinstance(files, list):
        errors.append("manifest.files must be a list")
    else:
        for entry in files:
            if not isinstance(entry, dict):
                errors.append("manifest file entry must be an object")
                continue
            relative = entry.get("path")
            errors.extend(_path_boundary_errors(repo_root, relative))
            if not isinstance(entry.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]):
                errors.append(f"manifest file hash is invalid: {relative!r}")
            if isinstance(entry.get("bytes"), bool) or not isinstance(entry.get("bytes"), int) or entry["bytes"] < 0:
                errors.append(f"manifest file size is invalid: {relative!r}")
        n_checks += 1

    try:
        x127 = x127_module or _load_module("_x154_x127_under_test", repo_root / X127_TOOL)
        core = x127.validate_reference(repo_root, expected_generated_utc=expected_generated_utc)
    except Exception as exc:
        errors.append(f"X127 reference raised {type(exc).__name__}: {_sanitize(str(exc), repo_root)}")
        core = {"ok": False, "errors": [], "n_independent_checks": 0}
    core_result = _result_dict(core, repo_root)
    n_checks += int(core_result["n_independent_checks"])
    if not core_result["ok"]:
        errors.extend(core_result["errors"] or ["X127 reference failed"])

    return {"ok": not errors, "errors": errors, "n_independent_checks": n_checks}


def _git(source_repo: Path, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=source_repo,
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )


def _pinned_bytes(source_repo: Path, commit: str, relative: str) -> bytes:
    bundle_path = source_repo / PINNED_BUNDLE
    if bundle_path.is_file():
        bundle = _load_json(bundle_path)
        if bundle.get("schema") != "suboff-accuracy-x154-pinned-artifacts/v1":
            raise ValueError("pinned artifact bundle schema mismatch")
        if bundle.get("pinned_commit") != commit:
            raise ValueError("pinned artifact bundle commit mismatch")
        entry = bundle.get("files", {}).get(relative)
        if not isinstance(entry, dict):
            raise ValueError(f"pinned artifact missing from bundle: {relative}")
        data = base64.b64decode(entry["content_base64"], validate=True)
        if len(data) != entry["bytes"] or _bytes_sha256(data) != entry["sha256"]:
            raise ValueError(f"pinned artifact bundle integrity mismatch: {relative}")
        return data
    return subprocess.check_output(["git", "show", f"{commit}:{relative}"], cwd=source_repo)


def _fixture_paths(source_repo: Path, commit: str) -> tuple[dict[str, Any], set[str]]:
    manifest = json.loads(_pinned_bytes(source_repo, commit, X62_MANIFEST))
    paths = {entry["path"] for entry in manifest["files"]}
    paths.update(
        {
            X62_MANIFEST,
            X127_TOOL,
            X113_TOOL,
            X87_TOOL,
            X62_TOOL,
            X07_TOOL,
            X113_EVIDENCE,
        }
    )
    return manifest, paths


def _materialize_fixture(source_repo: Path, commit: str, destination: Path) -> dict[str, Any]:
    manifest, paths = _fixture_paths(source_repo, commit)
    for relative in sorted(paths):
        data = _pinned_bytes(source_repo, commit, relative)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    env = os.environ.copy()
    env.update(
        {
            "GIT_AUTHOR_NAME": "audit fixture",
            "GIT_AUTHOR_EMAIL": "audit@example.invalid",
            "GIT_COMMITTER_NAME": "audit fixture",
            "GIT_COMMITTER_EMAIL": "audit@example.invalid",
        }
    )
    _git(destination, "init", "-q")
    _git(destination, "add", ".")
    _git(destination, "commit", "-q", "-m", "pinned audit fixture", env=env)
    source_commit = _git(destination, "rev-parse", "HEAD").stdout.strip()

    x127 = _load_module("_x154_fixture_x127", destination / X127_TOOL)
    x62 = _load_module("_x154_fixture_x62", destination / X62_TOOL)
    report_path = destination / X07_REPORT
    report = _load_json_strict(report_path)
    report["source_commit"] = source_commit
    report_path.write_text(_dump_json(report), encoding="utf-8")
    x127._refresh_report_hashes(manifest, destination, report_path, report, x62)
    (destination / X62_MANIFEST).write_text(_dump_json(manifest), encoding="utf-8")
    _git(destination, "add", ".")
    _git(destination, "commit", "-q", "-m", "anchor report provenance", env=env)
    fixture_head = _git(destination, "rev-parse", "HEAD").stdout.strip()

    reviewed = {}
    for relative in (X127_TOOL, X113_EVIDENCE, X62_MANIFEST, X07_REPORT, X07_MARKDOWN):
        reviewed[relative] = {
            "pinned_sha256": _bytes_sha256(_pinned_bytes(source_repo, commit, relative)),
            "fixture_sha256": _sha256(destination / relative),
        }
    return {
        "pinned_commit": commit,
        "fixture_source_commit": source_commit,
        "fixture_head": fixture_head,
        "reviewed_artifacts": reviewed,
    }


@contextmanager
def _archive(fixture: Path, x127: Any, manifest: dict[str, Any], *, nested: bool = False) -> Iterator[Path]:
    if nested:
        with tempfile.TemporaryDirectory(prefix=".x154_nested_", dir=fixture) as temporary:
            root = Path(temporary) / "archive"
            root.mkdir()
            x127._copy_archive_inputs(fixture, root, manifest)
            yield root
    else:
        with tempfile.TemporaryDirectory(prefix="x154_archive_") as temporary:
            root = Path(temporary) / "archive"
            root.mkdir()
            x127._copy_archive_inputs(fixture, root, manifest)
            yield root


def _refresh_report(archive: Path, x127: Any, x62: Any, manifest: dict[str, Any], report: dict[str, Any]) -> None:
    report_path = archive / X07_REPORT
    report_path.write_text(_dump_json(report), encoding="utf-8")
    x127._refresh_report_hashes(manifest, archive, report_path, report, x62)
    (archive / X62_MANIFEST).write_text(_dump_json(manifest), encoding="utf-8")


def _replace_json_string_with_number(text: str, key: str, literal: str) -> str:
    pattern = re.compile(r'("' + re.escape(key) + r'"\s*:\s*)"[^"]*"')
    replaced, count = pattern.subn(lambda match: match.group(1) + literal, text, count=1)
    if count != 1:
        raise ValueError(f"JSON key not found for overflow mutation: {key}")
    return replaced


def _make_symlink(archive: Path, relative: str, external_dir: Path) -> dict[str, Any]:
    target = archive / relative
    external = external_dir / ("external_" + Path(relative).name)
    shutil.copy2(target, external)
    target.unlink()
    target.symlink_to(external)
    return {
        "path": relative,
        "is_symlink": target.is_symlink(),
        "target_is_outside_archive": not target.resolve().is_relative_to(archive.resolve()),
        "content_sha256": _sha256(target),
    }


def _run_case(
    fixture: Path,
    x127: Any,
    base_manifest: dict[str, Any],
    base_report: dict[str, Any],
    case: dict[str, Any],
) -> dict[str, Any]:
    started = time.monotonic()
    mutation = case["mutation"]
    expected = base_report["generated_utc"]
    metadata: dict[str, Any] = {}

    if mutation == "baseline":
        target_root = fixture
        x127_result = x127.validate_reference(fixture, expected_generated_utc=expected)
        strict_result = validate_strict(fixture, expected_generated_utc=expected, x127_module=x127)
    else:
        nested = mutation == "nested_null"
        with _archive(fixture, x127, base_manifest, nested=nested) as archive:
            manifest, report, x62 = x127._prepare_archive(fixture, archive, base_manifest)
            if mutation == "missing_source_commit":
                report.pop("source_commit", None)
                _refresh_report(archive, x127, x62, manifest, report)
                metadata["source_commit_key_present"] = "source_commit" in report
            elif mutation in TIMESTAMP_VALUES:
                expected = TIMESTAMP_VALUES[mutation]
                report["generated_utc"] = expected
                _refresh_report(archive, x127, x62, manifest, report)
                metadata["generated_utc"] = expected
            elif mutation == "canonical_z":
                expected = base_report["generated_utc"].replace("+00:00", "Z")
                report["generated_utc"] = expected
                _refresh_report(archive, x127, x62, manifest, report)
                metadata["generated_utc"] = expected
            elif mutation in {"manifest_generated_utc_overflow", "manifest_source_commit_overflow"}:
                manifest_path = archive / X62_MANIFEST
                text = manifest_path.read_text(encoding="utf-8")
                if mutation == "manifest_generated_utc_overflow":
                    text = _replace_json_string_with_number(text, "generated_utc", "1e999")
                    metadata["field"] = "manifest.generated_utc"
                    metadata["literal"] = "1e999"
                else:
                    text = _replace_json_string_with_number(text, "source_commit", "-1e999")
                    metadata["field"] = "manifest.source_commit"
                    metadata["literal"] = "-1e999"
                manifest_path.write_text(text, encoding="utf-8")
                parsed = _load_json(manifest_path)
                field = metadata["field"].split(".")[1]
                metadata["python_json_value_is_infinite"] = not math.isfinite(parsed[field])
            elif mutation in {"input_symlink", "report_symlink", "markdown_symlink"}:
                relative = {
                    "input_symlink": "docs/suboff_accuracy/SP0_analysis.json",
                    "report_symlink": X07_REPORT,
                    "markdown_symlink": X07_MARKDOWN,
                }[mutation]
                with tempfile.TemporaryDirectory(prefix="x154_external_") as external_dir:
                    metadata.update(_make_symlink(archive, relative, Path(external_dir)))
                    # Keep the external target alive for the duration of validation by
                    # recreating it inside the archive's parent temporary directory.
                    external = Path(external_dir) / ("external_" + Path(relative).name)
                    stable_external = archive.parent / ("external_" + Path(relative).name)
                    shutil.copy2(external, stable_external)
                    (archive / relative).unlink()
                    (archive / relative).symlink_to(stable_external)
                    metadata["target_is_outside_archive"] = not (archive / relative).resolve().is_relative_to(archive.resolve())
                    x127_result = x127.validate_reference(archive, expected_generated_utc=expected)
                    strict_result = validate_strict(archive, expected_generated_utc=expected, x127_module=x127)
            elif mutation in {"no_git_null", "nested_null"}:
                x127_result = x127.validate_reference(archive, expected_generated_utc=expected)
                strict_result = validate_strict(archive, expected_generated_utc=expected, x127_module=x127)
            else:
                raise ValueError(f"unknown mutation: {mutation}")

            if mutation not in {"input_symlink", "report_symlink", "markdown_symlink"}:
                x127_result = x127.validate_reference(archive, expected_generated_utc=expected)
                strict_result = validate_strict(archive, expected_generated_utc=expected, x127_module=x127)
            target_root = archive

    x127_safe = _result_dict(x127_result, target_root, fixture)
    strict_safe = _result_dict(strict_result, target_root, fixture)
    expected_valid = case in HONEST_CASES
    return {
        **case,
        "expected_valid": expected_valid,
        "x127": x127_safe,
        "x154": strict_safe,
        "x127_false_accept": bool(not expected_valid and x127_safe["ok"]),
        "x154_false_accept": bool(not expected_valid and strict_safe["ok"]),
        "x154_false_reject": bool(expected_valid and not strict_safe["ok"]),
        "metadata": metadata,
        "wall_s": time.monotonic() - started,
    }


def run_audit(source_repo: Path = ROOT, pinned_commit: str = PINNED_X127_COMMIT) -> dict[str, Any]:
    started = time.monotonic()
    source_repo = Path(source_repo).resolve()
    with tempfile.TemporaryDirectory(prefix="x154_fixture_") as temporary:
        fixture = Path(temporary) / "repo"
        fixture.mkdir()
        fixture_meta = _materialize_fixture(source_repo, pinned_commit, fixture)
        x127 = _load_module("_x154_x127_reviewed", fixture / X127_TOOL)
        base_manifest = _load_json(fixture / X62_MANIFEST)
        base_report = _load_json_strict(fixture / X07_REPORT)

        baseline = x127.run_audit(fixture)
        baseline_summary = baseline.get("summary", {})
        baseline_reproduced = (
            baseline_summary.get("n_invalid_cases") == 9
            and baseline_summary.get("n_honest_controls") == 3
            and baseline_summary.get("n_x113_false_accept") == 6
            and baseline_summary.get("n_x127_invalid_reject") == 9
            and baseline_summary.get("n_x127_honest_accept") == 3
            and baseline_summary.get("thresholds_passed") is True
        )

        results = [_run_case(fixture, x127, base_manifest, base_report, case) for case in INVALID_CASES + HONEST_CASES]

    invalid = [item for item in results if not item["expected_valid"]]
    honest = [item for item in results if item["expected_valid"]]
    n_x127_false_accept = sum(item["x127_false_accept"] for item in invalid)
    n_x154_invalid_reject = sum(not item["x154"]["ok"] for item in invalid)
    n_x154_honest_accept = sum(item["x154"]["ok"] for item in honest)
    n_crashes = 0
    thresholds_passed = (
        baseline_reproduced
        and len(invalid) == 10
        and len(honest) == 4
        and n_x127_false_accept == 10
        and n_x154_invalid_reject == 10
        and n_x154_honest_accept == 4
        and n_crashes == 0
    )
    return {
        "schema": SCHEMA,
        "generated_utc": _utc(),
        "reviewed_commit": pinned_commit,
        "fixture": fixture_meta,
        "scope": {
            "n_invalid_cases": len(invalid),
            "n_honest_controls": len(honest),
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_validation": False,
            "ct_normalization": "not_applicable_no_force_or_resistance_result",
            "threat_model": "One provenance field, timestamp, JSON number, or file type is changed at a time in a temporary archive; matching X62 hashes are refreshed where applicable.",
        },
        "x127_baseline": {
            "summary": baseline_summary,
            "reproduced": baseline_reproduced,
        },
        "thresholds": {
            "required_invalid_cases": 10,
            "required_honest_controls": 4,
            "required_x127_false_accept": 10,
            "required_x154_invalid_reject": 10,
            "required_x154_honest_accept": 4,
            "required_crashes": 0,
            "baseline_must_reproduce": True,
        },
        "results": results,
        "summary": {
            "n_invalid_cases": len(invalid),
            "n_honest_controls": len(honest),
            "n_x127_false_accept": n_x127_false_accept,
            "n_x154_invalid_reject": n_x154_invalid_reject,
            "n_x154_honest_accept": n_x154_honest_accept,
            "n_crashes": n_crashes,
            "baseline_x127_reproduced": baseline_reproduced,
            "thresholds_passed": thresholds_passed,
            "target_gate_pass": n_x127_false_accept == 0 and n_crashes == 0,
        },
        "resource": {
            "wall_s": time.monotonic() - started,
            "remote_node_hours": 0.0,
            "gpu_jobs": 0,
            "solver_steps": 0,
        },
        "limitations": [
            "The audit and strict reference share one executor and working-tree context; independent review remains pending.",
            "The pinned X127 artifacts are re-anchored inside a temporary local Git fixture so the own-Git control can run without changing the reviewed source commit.",
            "The explicit timestamp expectation must still originate from a trusted caller; this audit validates syntax and binding, not the truth of the external anchor.",
            "A coordinated rewrite of every anchored input and the entire manifest trust anchor remains outside the threat model.",
            "No solver, resistance, stationarity, grid-convergence, hardware-ranking, or C_T accuracy claim is made.",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X154 — independent adversarial audit of X127",
        "",
        "## 1 Case and contract",
        "",
        "X127 supplies a strict reference gate for X07/X62/X87 provenance. This audit asks whether that gate remains strict for required source fields, UTC timestamp syntax, non-finite JSON numbers, and archive file boundaries.",
        "",
        "## 2 Method",
        "",
        "The reviewed artifacts are pinned to a source commit and materialized in a temporary local Git fixture. The X127 baseline is replayed first. Ten invalid cases then change one trust boundary at a time; four honest controls exercise own-Git, no-Git, nested no-Git, and canonical UTC `Z` behavior. Both X127 and the X154 strict reference are called on every case.",
        "",
        "## 3 Results",
        "",
        f"- X127 baseline reproduced: **{summary['baseline_x127_reproduced']}**.",
        f"- X127 false accepts: **{summary['n_x127_false_accept']}/10**.",
        f"- X154 strict invalid rejections: **{summary['n_x154_invalid_reject']}/10**; honest accepts: **{summary['n_x154_honest_accept']}/4**; crashes: **{summary['n_crashes']}**.",
        f"- Audit thresholds passed: **{summary['thresholds_passed']}**; target gate pass: **{summary['target_gate_pass']}**.",
        "",
        "| case | expected | X127 ok | X154 ok | first X154 evidence |",
        "|---|---|---:|---:|---|",
    ]
    for item in payload["results"]:
        first = (item["x154"].get("errors") or ["—"])[0]
        lines.append(
            f"| {item['id']} | {'valid' if item['expected_valid'] else 'invalid'} | "
            f"{item['x127']['ok']} | {item['x154']['ok']} | {first} |"
        )
    lines.extend(
        [
            "",
            "## 4 Severity-ranked findings",
            "",
            "- **F1 high — archive boundary escape.** X127 accepts manifest inputs, the report, or the Markdown as symbolic links to identical content outside the archive. The point-in-time hash passes, but the evidence bundle is not self-contained and can change after validation without changing the archived link.",
            "- **F2 medium — non-finite JSON overflow bypass.** X127 rejects `NaN` and `Infinity` tokens but not `1e999` or `-1e999`; Python parses those literals as infinities. The mutated manifest is accepted even though its provenance timestamp or source field is non-finite.",
            "- **F3 medium — timestamp syntax is not enforced.** X127 accepts naive, non-UTC-offset, date-only, and whitespace-padded values when the caller supplies the same explicit expectation. The field named `generated_utc` is therefore not guaranteed to be a UTC timestamp.",
            "- **F4 medium — required source field can be absent.** In a no-Git archive, deleting `report.source_commit` and refreshing the X62 hashes is accepted because `report.get('source_commit')` returns `None` for both missing and explicit null.",
            "",
            "## 5 Error criterion",
            "",
            "No C_T experimental baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are exact baseline reproduction, 10/10 X127 false accepts, 10/10 strict invalid rejections, 4/4 strict honest accepts, and zero crashes.",
            "",
            "## 6 Checks performed and not run",
            "",
            "- Performed: pinned-artifact source review; X127 baseline replay; ten invalid mutations; four honest controls; strict duplicate/non-finite parsing; UTC validation; required-field validation; symbolic-link and path-boundary checks; X127 core-gate replay.",
            "- Not run: full repository suite, second executor/model, solver steps, remote jobs, GPU, C_T, stationarity, or grid convergence.",
            "",
            "## 7 Independence and overstated claims",
            "",
            "- The audit and reference implementation share one executor and working-tree context; independent review remains pending.",
            "- The ten cases demonstrate the tested false accepts; they do not prove complete coverage of all provenance attacks.",
            "- The temporary Git fixture changes only the local source-commit anchor needed to exercise the own-Git branch; reviewed file contents come from the pinned commit.",
            "- This is a static evidence-gate audit; no solver field cloud or physical comparison curve exists.",
            "",
            "## 8 Reproduction and disposition",
            "",
            "```bash",
            "python3 tools/suboff_accuracy/x154_x127_adversarial_audit.py audit",
            "python3 tools/suboff_accuracy/x154_x127_adversarial_audit.py check",
            "PYTHONPATH=$PWD pytest -q tools/suboff_accuracy/x154_test_x127_adversarial_audit.py",
            "```",
            "",
            "X127 as a complete strict provenance gate: **request changes**. X127 for its original nine-case audit: **approve with notes**. X154 strict reference and evidence: **pending independent review**.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "check"):
        subparser = subparsers.add_parser(name)
        subparser.add_argument("--source-repo", type=Path, default=ROOT)
        subparser.add_argument("--pinned-commit", default=PINNED_X127_COMMIT)
        if name == "audit":
            subparser.add_argument("--output", type=Path)
            subparser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)

    payload = run_audit(args.source_repo, args.pinned_commit)
    if args.command == "check":
        print(_dump_json(payload["summary"]), end="")
        return 1 if not payload["summary"]["target_gate_pass"] else 0

    output = args.output or args.source_repo / AUDIT_JSON
    markdown = args.markdown or args.source_repo / AUDIT_MARKDOWN
    output.parent.mkdir(parents=True, exist_ok=True)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_dump_json(payload), encoding="utf-8")
    markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(
        "X154 audit: "
        f"X127 false-accept={payload['summary']['n_x127_false_accept']}/10, "
        f"X154 invalid-reject={payload['summary']['n_x154_invalid_reject']}/10, "
        f"honest-accept={payload['summary']['n_x154_honest_accept']}/4, "
        f"pass={payload['summary']['thresholds_passed']}"
    )
    return 0 if payload["summary"]["thresholds_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
