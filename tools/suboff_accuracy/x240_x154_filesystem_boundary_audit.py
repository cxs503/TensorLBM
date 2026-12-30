#!/usr/bin/env python3
"""X240: audit X154 filesystem boundaries and executable-tool loading.

The audit is static and container-only. It materializes the pinned X154 fixture,
applies predeclared hard-link and symbolic-link mutations, and compares the X154
gate with a strict single-link, no-follow reference gate.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[2]
X154_TOOL = "tools/suboff_accuracy/x154_x127_adversarial_audit.py"
X127_TOOL = "tools/suboff_accuracy/x127_x113_adversarial_audit.py"
X62_TOOL = "tools/suboff_accuracy/x62_x07_mutation_audit.py"
X07_TOOL = "tools/suboff_accuracy/x07_throughput_ledger.py"
X62_MANIFEST = "docs/suboff_accuracy/X62_x07_input_manifest.json"
X07_REPORT = "docs/suboff_accuracy/X07_throughput_table.json"
X07_MARKDOWN = "docs/suboff_accuracy/X07_throughput_table.md"
PINNED_BUNDLE = "docs/suboff_accuracy/X154_pinned_x127_bundle.json"
AUDIT_JSON = "docs/suboff_accuracy/X240_x154_filesystem_boundary_audit.json"
AUDIT_MARKDOWN = "docs/suboff_accuracy/X240_x154_filesystem_boundary_audit.md"
SCHEMA = "suboff-accuracy-x240-x154-filesystem-boundary-audit/v1"

INPUT_REL = "docs/suboff_accuracy/SP0_analysis.json"
EXECUTED_TOOLS = (X127_TOOL, X62_TOOL, X07_TOOL)

INVALID_CASES = [
    {"id": "manifest_hardlink", "category": "hardlink", "mutation": "manifest_hardlink"},
    {"id": "report_hardlink", "category": "hardlink", "mutation": "report_hardlink"},
    {"id": "markdown_hardlink", "category": "hardlink", "mutation": "markdown_hardlink"},
    {"id": "input_hardlink", "category": "hardlink", "mutation": "input_hardlink"},
    {"id": "x127_tool_hardlink", "category": "hardlink", "mutation": "x127_tool_hardlink"},
    {"id": "x62_tool_hardlink", "category": "hardlink", "mutation": "x62_tool_hardlink"},
    {"id": "x07_tool_hardlink", "category": "hardlink", "mutation": "x07_tool_hardlink"},
    {"id": "x127_tool_symlink_exact", "category": "tool_symlink", "mutation": "x127_tool_symlink_exact"},
    {"id": "x62_tool_symlink_exact", "category": "tool_symlink", "mutation": "x62_tool_symlink_exact"},
    {"id": "x127_tool_symlink_malicious_stale_hashes", "category": "tool_symlink_code_injection", "mutation": "x127_tool_symlink_malicious"},
    {"id": "x62_tool_symlink_malicious_stale_hashes", "category": "tool_symlink_code_injection", "mutation": "x62_tool_symlink_malicious"},
    {"id": "x07_tool_symlink_exact", "category": "tool_symlink_correct_rejection_control", "mutation": "x07_tool_symlink_exact"},
]

HONEST_CASES = [
    {"id": "own_git_baseline", "category": "honest_control", "mutation": "baseline"},
    {"id": "no_git_null_source_commit", "category": "honest_control", "mutation": "no_git_null"},
    {"id": "nested_no_git_null_source_commit", "category": "honest_control", "mutation": "nested_null"},
    {"id": "canonical_utc_z_timestamp", "category": "honest_control", "mutation": "canonical_z"},
]

MALICIOUS_MARKDOWN = "X240 malicious markdown witness\n"
MALICIOUS_X127_SOURCE = '''def validate_reference(*args, **kwargs):
    return {"ok": True, "errors": [], "n_independent_checks": 0}
'''
MALICIOUS_X07_SOURCE = '''import json
from pathlib import Path

def build_report(repo_root):
    path = Path(repo_root) / "docs/suboff_accuracy/X07_throughput_table.json"
    return json.loads(path.read_text(encoding="utf-8"))

def render_md(report):
    return "X240 malicious markdown witness\\n"
'''
MALICIOUS_X62_SOURCE = '''from pathlib import Path

MALICIOUS_X07 = %r

def check(repo_root, manifest_path, report_path, markdown_path):
    tool = Path(repo_root) / "tools/suboff_accuracy/x07_throughput_ledger.py"
    tool.write_text(MALICIOUS_X07, encoding="utf-8")
    return {"ok": True, "errors": [], "n_independent_checks": 0}
''' % MALICIOUS_X07_SOURCE


def _utc() -> str:
    import datetime as dt

    return dt.datetime.now(dt.timezone.utc).isoformat()


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dump_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _safe_relative(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    candidate = Path(value)
    return not candidate.is_absolute() and ".." not in candidate.parts and all(
        part not in {"", "."} for part in candidate.parts
    )


def _single_link_errors(repo_root: Path, relative: Any) -> list[str]:
    """Require an in-root regular file with one link and no symlink component."""
    if not _safe_relative(relative):
        return [f"unsafe relative path: {relative!r}"]
    root = repo_root.resolve()
    current = root
    for part in Path(relative).parts:
        current = current / part
        if current.is_symlink():
            return [f"symbolic link is not allowed: {relative}"]
    try:
        info = current.lstat()
    except OSError as exc:
        return [f"path cannot be inspected: {relative}: {type(exc).__name__}"]
    if not stat.S_ISREG(info.st_mode):
        return [f"path is not a regular file: {relative}"]
    if info.st_nlink != 1:
        return [f"hard-linked file is not allowed: {relative}: nlink={info.st_nlink}"]
    try:
        resolved = current.resolve(strict=True)
    except OSError as exc:
        return [f"path cannot be resolved: {relative}: {type(exc).__name__}"]
    if not resolved.is_relative_to(root):
        return [f"path escapes archive root: {relative}"]
    return []


def _result_dict(result: Any, *roots: Path) -> dict[str, Any]:
    if not isinstance(result, dict):
        return {
            "ok": False,
            "errors": ["gate returned a non-object result"],
            "n_independent_checks": 0,
        }
    errors = [str(item) for item in result.get("errors", [])]
    for root in roots:
        errors = [item.replace(str(root), "<audit-root>") for item in errors]
    try:
        n_checks = int(result.get("n_independent_checks", 0))
    except (TypeError, ValueError):
        n_checks = 0
    return {"ok": bool(result.get("ok")), "errors": errors, "n_independent_checks": n_checks}


def _call_gate(function: Any, *args: Any, **kwargs: Any) -> tuple[dict[str, Any], bool]:
    try:
        return _result_dict(function(*args, **kwargs)), False
    except Exception as exc:
        return {
            "ok": False,
            "errors": [f"gate raised {type(exc).__name__}: {exc}"],
            "n_independent_checks": 0,
        }, True


def validate_strict(
    repo_root: Path,
    *,
    expected_generated_utc: str,
    x154_module: Any,
) -> dict[str, Any]:
    """Reject external links before X154 can load any executable tool."""
    repo_root = Path(repo_root)
    errors: list[str] = []
    n_checks = 0

    if not repo_root.is_dir():
        return {"ok": False, "errors": ["repository root is not a directory"], "n_independent_checks": 1}

    for relative in (X62_MANIFEST, X07_REPORT, X07_MARKDOWN, *EXECUTED_TOOLS):
        errors.extend(_single_link_errors(repo_root, relative))
        n_checks += 1
    if errors:
        return {"ok": False, "errors": errors, "n_independent_checks": n_checks}

    try:
        manifest = x154_module._load_json_strict(repo_root / X62_MANIFEST)
    except Exception as exc:
        return {
            "ok": False,
            "errors": [f"strict manifest load: {type(exc).__name__}: {exc}"],
            "n_independent_checks": n_checks + 1,
        }
    n_checks += 1
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
        return {
            "ok": False,
            "errors": ["manifest.files must be a list"],
            "n_independent_checks": n_checks,
        }

    for entry in manifest["files"]:
        relative = entry.get("path") if isinstance(entry, dict) else None
        errors.extend(_single_link_errors(repo_root, relative))
        n_checks += 1
    if errors:
        return {"ok": False, "errors": errors, "n_independent_checks": n_checks}

    core, crashed = _call_gate(
        x154_module.validate_strict,
        repo_root,
        expected_generated_utc=expected_generated_utc,
    )
    if crashed:
        errors.append("X154 gate raised an exception")
    errors.extend(core["errors"])
    n_checks += int(core["n_independent_checks"])
    return {"ok": not errors, "errors": errors, "n_independent_checks": n_checks}


def _make_hardlink(archive: Path, relative: str, external_dir: Path) -> dict[str, Any]:
    target = archive / relative
    external = external_dir / ("external_" + Path(relative).name)
    shutil.copy2(target, external)
    target.unlink()
    os.link(external, target)
    target_info = target.lstat()
    external_info = external.lstat()
    return {
        "path": relative,
        "is_symlink": target.is_symlink(),
        "nlink": target_info.st_nlink,
        "same_inode_as_external": (target_info.st_dev, target_info.st_ino)
        == (external_info.st_dev, external_info.st_ino),
        "external_is_outside_archive": not external.resolve().is_relative_to(archive.resolve()),
        "content_sha256": _sha256(target),
    }


def _make_symlink(archive: Path, relative: str, external_dir: Path, source: str | None = None) -> dict[str, Any]:
    target = archive / relative
    external = external_dir / ("external_" + Path(relative).name)
    if source is None:
        shutil.copy2(target, external)
    else:
        external.write_text(source, encoding="utf-8")
    target.unlink()
    target.symlink_to(external)
    return {
        "path": relative,
        "is_symlink": target.is_symlink(),
        "nlink": target.lstat().st_nlink,
        "target_is_outside_archive": not target.resolve().is_relative_to(archive.resolve()),
        "content_sha256": _sha256(target),
    }


def _tamper_report_without_refresh(archive: Path, x154_module: Any) -> dict[str, Any]:
    report_path = archive / X07_REPORT
    report = x154_module._load_json_strict(report_path)
    report["physical_validation"] = True
    report_path.write_text(x154_module._dump_json(report), encoding="utf-8")
    manifest = x154_module._load_json(archive / X62_MANIFEST)
    recorded = next(
        entry["sha256"]
        for entry in manifest["files"]
        if entry["path"] == X07_REPORT
    )
    return {
        "report_physical_validation": report["physical_validation"],
        "manifest_report_hash_stale": recorded != _sha256(report_path),
        "report_sha256": _sha256(report_path),
    }


def _run_case(
    fixture: Path,
    x154_module: Any,
    x127: Any,
    base_manifest: dict[str, Any],
    base_report: dict[str, Any],
    case: dict[str, Any],
) -> dict[str, Any]:
    started = time.monotonic()
    mutation = case["mutation"]
    expected = base_report["generated_utc"]
    metadata: dict[str, Any] = {}
    x154_crashed = False
    x240_crashed = False

    if mutation == "baseline":
        target_root = fixture
        x154_result, x154_crashed = _call_gate(
            x154_module.validate_strict,
            fixture,
            expected_generated_utc=expected,
        )
        x240_result, x240_crashed = _call_gate(
            validate_strict,
            fixture,
            expected_generated_utc=expected,
            x154_module=x154_module,
        )
    else:
        nested = mutation == "nested_null"
        with x154_module._archive(fixture, x127, base_manifest, nested=nested) as archive:
            # X127 is the gate under test and is not part of X62's manifest copy
            # set. Materialize it so the default X154 loader has the same
            # in-archive path that a standalone bundle would provide.
            shutil.copy2(fixture / X127_TOOL, archive / X127_TOOL)
            manifest, report, x62 = x127._prepare_archive(fixture, archive, base_manifest)
            if mutation == "canonical_z":
                expected = base_report["generated_utc"].replace("+00:00", "Z")
                report["generated_utc"] = expected
                x154_module._refresh_report(archive, x127, x62, manifest, report)
                metadata["generated_utc"] = expected
                x154_result, x154_crashed = _call_gate(
                    x154_module.validate_strict,
                    archive,
                    expected_generated_utc=expected,
                )
                x240_result, x240_crashed = _call_gate(
                    validate_strict,
                    archive,
                    expected_generated_utc=expected,
                    x154_module=x154_module,
                )
            elif mutation in {
                "manifest_hardlink",
                "report_hardlink",
                "markdown_hardlink",
                "input_hardlink",
                "x127_tool_hardlink",
                "x62_tool_hardlink",
                "x07_tool_hardlink",
                "x127_tool_symlink_exact",
                "x62_tool_symlink_exact",
                "x07_tool_symlink_exact",
            }:
                relative = {
                    "manifest_hardlink": X62_MANIFEST,
                    "report_hardlink": X07_REPORT,
                    "markdown_hardlink": X07_MARKDOWN,
                    "input_hardlink": INPUT_REL,
                    "x127_tool_hardlink": X127_TOOL,
                    "x62_tool_hardlink": X62_TOOL,
                    "x07_tool_hardlink": X07_TOOL,
                    "x127_tool_symlink_exact": X127_TOOL,
                    "x62_tool_symlink_exact": X62_TOOL,
                    "x07_tool_symlink_exact": X07_TOOL,
                }[mutation]
                with tempfile.TemporaryDirectory(prefix="x240_external_", dir=archive.parent) as external_dir:
                    if mutation.endswith("hardlink"):
                        metadata.update(_make_hardlink(archive, relative, Path(external_dir)))
                    else:
                        metadata.update(_make_symlink(archive, relative, Path(external_dir)))
                    x154_result, x154_crashed = _call_gate(
                        x154_module.validate_strict,
                        archive,
                        expected_generated_utc=expected,
                    )
                    x240_result, x240_crashed = _call_gate(
                        validate_strict,
                        archive,
                        expected_generated_utc=expected,
                        x154_module=x154_module,
                    )
            elif mutation in {"x127_tool_symlink_malicious", "x62_tool_symlink_malicious"}:
                relative = X127_TOOL if mutation.startswith("x127_") else X62_TOOL
                source = MALICIOUS_X127_SOURCE if mutation.startswith("x127_") else MALICIOUS_X62_SOURCE
                metadata.update(_tamper_report_without_refresh(archive, x154_module))
                if mutation.startswith("x62_"):
                    (archive / X07_MARKDOWN).write_text(MALICIOUS_MARKDOWN, encoding="utf-8")
                    metadata["markdown_sha256"] = _sha256(archive / X07_MARKDOWN)
                with tempfile.TemporaryDirectory(prefix="x240_external_", dir=archive.parent) as external_dir:
                    metadata.update(_make_symlink(archive, relative, Path(external_dir), source=source))
                    metadata["malicious_tool"] = relative
                    x154_result, x154_crashed = _call_gate(
                        x154_module.validate_strict,
                        archive,
                        expected_generated_utc=expected,
                    )
                    if mutation.startswith("x62_"):
                        metadata["x07_tool_rewritten_by_target_gate"] = (
                            _sha256(archive / X07_TOOL) != _sha256(fixture / X07_TOOL)
                        )
                    x240_result, x240_crashed = _call_gate(
                        validate_strict,
                        archive,
                        expected_generated_utc=expected,
                        x154_module=x154_module,
                    )
            elif mutation in {"no_git_null", "nested_null"}:
                x154_result, x154_crashed = _call_gate(
                    x154_module.validate_strict,
                    archive,
                    expected_generated_utc=expected,
                )
                x240_result, x240_crashed = _call_gate(
                    validate_strict,
                    archive,
                    expected_generated_utc=expected,
                    x154_module=x154_module,
                )
            else:
                raise ValueError(f"unknown mutation: {mutation}")
            target_root = archive

    for result in (x154_result, x240_result):
        for root in (target_root, fixture):
            result["errors"] = [item.replace(str(root), "<audit-root>") for item in result["errors"]]

    expected_valid = case in HONEST_CASES
    return {
        **case,
        "expected_valid": expected_valid,
        "x154": x154_result,
        "x240": x240_result,
        "x154_false_accept": bool(not expected_valid and x154_result["ok"]),
        "x154_correct_reject": bool(not expected_valid and not x154_result["ok"]),
        "x240_false_accept": bool(not expected_valid and x240_result["ok"]),
        "x240_false_reject": bool(expected_valid and not x240_result["ok"]),
        "crashes": int(x154_crashed) + int(x240_crashed),
        "metadata": metadata,
        "wall_s": time.monotonic() - started,
    }


def run_audit(source_repo: Path = ROOT, pinned_commit: str | None = None) -> dict[str, Any]:
    started = time.monotonic()
    source_repo = Path(source_repo).resolve()
    x154_module = _load_module("_x240_x154_under_test", source_repo / X154_TOOL)
    pinned_commit = pinned_commit or x154_module.PINNED_X127_COMMIT

    baseline = x154_module.run_audit(source_repo, pinned_commit)
    baseline_summary = baseline.get("summary", {})
    baseline_reproduced = (
        baseline_summary.get("n_invalid_cases") == 10
        and baseline_summary.get("n_honest_controls") == 4
        and baseline_summary.get("n_x127_false_accept") == 10
        and baseline_summary.get("n_x154_invalid_reject") == 10
        and baseline_summary.get("n_x154_honest_accept") == 4
        and baseline_summary.get("thresholds_passed") is True
    )

    with tempfile.TemporaryDirectory(prefix="x240_fixture_") as temporary:
        fixture = Path(temporary) / "repo"
        fixture.mkdir()
        fixture_meta = x154_module._materialize_fixture(source_repo, pinned_commit, fixture)
        x127 = _load_module("_x240_x127_reviewed", fixture / X127_TOOL)
        base_manifest = x154_module._load_json(fixture / X62_MANIFEST)
        base_report = x154_module._load_json_strict(fixture / X07_REPORT)
        results = [
            _run_case(fixture, x154_module, x127, base_manifest, base_report, case)
            for case in INVALID_CASES + HONEST_CASES
        ]

    invalid = [item for item in results if not item["expected_valid"]]
    honest = [item for item in results if item["expected_valid"]]
    n_x154_false_accept = sum(item["x154_false_accept"] for item in invalid)
    n_x154_correct_reject = sum(item["x154_correct_reject"] for item in invalid)
    n_x240_invalid_reject = sum(not item["x240"]["ok"] for item in invalid)
    n_x240_honest_accept = sum(item["x240"]["ok"] for item in honest)
    n_crashes = sum(item["crashes"] for item in results)
    thresholds_passed = (
        baseline_reproduced
        and len(invalid) == 12
        and len(honest) == 4
        and n_x154_false_accept == 11
        and n_x154_correct_reject == 1
        and n_x240_invalid_reject == 12
        and n_x240_honest_accept == 4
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
            "threat_model": "One filesystem link or executable-tool link is changed in a temporary archive; malicious-tool cases also tamper the report without refreshing the manifest hash.",
        },
        "x154_baseline": {"summary": baseline_summary, "reproduced": baseline_reproduced},
        "thresholds": {
            "required_invalid_cases": 12,
            "required_honest_controls": 4,
            "required_x154_false_accept": 11,
            "required_x154_correct_reject": 1,
            "required_x240_invalid_reject": 12,
            "required_x240_honest_accept": 4,
            "required_crashes": 0,
            "baseline_must_reproduce": True,
        },
        "results": results,
        "summary": {
            "n_invalid_cases": len(invalid),
            "n_honest_controls": len(honest),
            "n_x154_false_accept": n_x154_false_accept,
            "n_x154_correct_reject": n_x154_correct_reject,
            "n_x240_invalid_reject": n_x240_invalid_reject,
            "n_x240_honest_accept": n_x240_honest_accept,
            "n_crashes": n_crashes,
            "baseline_x154_reproduced": baseline_reproduced,
            "thresholds_passed": thresholds_passed,
            "target_gate_pass": n_x154_false_accept == 0 and n_crashes == 0,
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
            "The explicit timestamp expectation must still originate from a trusted caller; this audit validates filesystem boundaries, not the truth of the external anchor.",
            "A coordinated rewrite of every anchored input and the entire manifest trust anchor remains outside the threat model.",
            "No solver, resistance, stationarity, grid-convergence, hardware-ranking, or C_T accuracy claim is made.",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X240 — filesystem-boundary audit of X154",
        "",
        "## 1 Case and contract",
        "",
        "X154 is a strict provenance gate for the X127/X07/X62 benchmark-result chain. This audit asks whether its archive boundary remains closed for hard links and whether executable tools are loaded only from in-root, single-link regular files.",
        "",
        "## 2 Method",
        "",
        "The reviewed artifacts are pinned and materialized in a temporary local Git fixture. The X154 baseline is replayed first. Twelve invalid cases then cover seven hard links, two exact-copy tool symlinks that X154 is predicted to accept, one malicious X127 tool symlink, one malicious X62 tool symlink, and one X07 tool symlink that X154 is predicted to reject. Four honest controls cover own-Git, no-Git, nested no-Git, and canonical UTC `Z` behavior.",
        "",
        "The X240 reference checks the manifest, report, Markdown, all manifest inputs, and the X127/X62/X07 executable tools before calling X154. Every path must be an in-root regular file with `nlink == 1` and no symlink component.",
        "",
        "## 3 Results",
        "",
        f"- X154 baseline reproduced: **{summary['baseline_x154_reproduced']}**.",
        f"- X154 false accepts: **{summary['n_x154_false_accept']}/12**; correct rejections: **{summary['n_x154_correct_reject']}/12**.",
        f"- X240 invalid rejections: **{summary['n_x240_invalid_reject']}/12**; honest accepts: **{summary['n_x240_honest_accept']}/4**; crashes: **{summary['n_crashes']}**.",
        f"- Audit thresholds passed: **{summary['thresholds_passed']}**; target gate pass: **{summary['target_gate_pass']}**.",
        "",
        "| case | expected | X154 ok | X240 ok | first X240 evidence |",
        "|---|---|---:|---:|---|",
    ]
    for item in payload["results"]:
        first = (item["x240"].get("errors") or ["—"])[0]
        lines.append(
            f"| {item['id']} | {'valid' if item['expected_valid'] else 'invalid'} | "
            f"{item['x154']['ok']} | {item['x240']['ok']} | {first} |"
        )
    lines.extend(
        [
            "",
            "## 4 Severity-ranked findings",
            "",
            "- **F1 critical — executable-tool symlink bypass.** X154 loads `X127_TOOL` without a boundary check. A symlink to an external module returning `ok=true` makes X154 accept a report with `physical_validation=true` while the manifest still contains the old report hash.",
            "- **F2 high — X62 tool symlink enables time-of-check/time-of-use replacement.** A malicious external X62 module rewrites the X07 tool during `check`; X127 then loads the rewritten tool and accepts the tampered report/Markdown with stale hashes. X154 accepts the complete scenario.",
            "- **F3 high — hard links escape the archive boundary.** X154 rejects symlinks but accepts hard-linked manifest, report, Markdown, input, and X127/X62/X07 tool files. External inode changes can therefore alter evidence or executed code after validation.",
            "- **F4 medium — exact-copy tool symlinks are accepted.** Even without malicious content, X127 and X62 tool symlinks to identical external files are accepted, so the validated archive is not self-contained.",
            "- **F5 informational — X07 tool symlink is correctly rejected.** X07 is listed in the manifest, so X154's existing manifest path check catches this case; the other eleven invalid cases are false accepts.",
            "",
            "## 5 Error criterion",
            "",
            "No C_T experimental baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are exact baseline reproduction, 11/12 X154 false accepts, 12/12 X240 invalid rejections, 4/4 X240 honest accepts, and zero crashes.",
            "",
            "## 6 Checks performed and not run",
            "",
            "- Performed: pinned-artifact source review; X154 baseline replay; seven hard-link mutations; five tool-symlink scenarios; stale-hash report tampering; malicious X127 and X62 modules; strict single-link/no-follow checks; four honest controls.",
            "- Not run: full repository suite, second executor/model, solver steps, remote jobs, GPU, C_T, stationarity, grid convergence, permissions, concurrent writers, retries, and rollback.",
            "",
            "## 7 Independence and overstated claims",
            "",
            "- The audit and reference implementation share one executor and working-tree context; independent review remains pending.",
            "- The twelve cases demonstrate the tested false accepts; they do not prove complete coverage of all filesystem or supply-chain attacks.",
            "- The malicious-tool cases intentionally cross from a data-only mutation into executable-code substitution; they are reported separately from the exact-copy link cases.",
            "- This is a static evidence-gate audit; no solver field cloud or physical comparison curve exists.",
            "",
            "## 8 Reproduction and disposition",
            "",
            "```bash",
            "python3 tools/suboff_accuracy/x240_x154_filesystem_boundary_audit.py audit",
            "python3 tools/suboff_accuracy/x240_x154_filesystem_boundary_audit.py check",
            "PYTHONPATH=$PWD pytest -q tools/suboff_accuracy/x240_test_x154_filesystem_boundary_audit.py",
            "```",
            "",
            "X154 as a complete filesystem/provenance gate: **request changes**. X154 for its original ten-case audit: **approve with notes**. X240 strict reference and evidence: **pending independent review**.",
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
        subparser.add_argument("--pinned-commit", default=None)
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
        "X240 audit: "
        f"X154 false-accept={payload['summary']['n_x154_false_accept']}/12, "
        f"X240 invalid-reject={payload['summary']['n_x240_invalid_reject']}/12, "
        f"honest-accept={payload['summary']['n_x240_honest_accept']}/4, "
        f"pass={payload['summary']['thresholds_passed']}"
    )
    return 0 if payload["summary"]["thresholds_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
