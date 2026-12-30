#!/usr/bin/env python3
"""X137 - adversarial audit of the X126 evidence gates.

The audit replays the frozen X126 baseline, mutates ignored bundle artifacts in
temporary copies, and provides a stricter all-artifact reference gate.  It does
not execute a flow solver or submit remote work.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = Path(__file__).resolve().parent
X126_TOOL = TOOLS_DIR / "x126_x124_adversarial_audit.py"
X126_TEST = TOOLS_DIR / "x126_test_x124_adversarial_audit.py"
X126_JSON = REPO_ROOT / "docs/suboff_accuracy/X126_x124_adversarial_audit.json"
X126_MD = REPO_ROOT / "docs/suboff_accuracy/X126_x124_adversarial_audit.md"
X126_VERIFICATION = REPO_ROOT / "docs/suboff_accuracy/X126_verification.json"
X126_PREREG = REPO_ROOT / "docs/suboff_accuracy/X126_prereg.json"
X137_PREREG = REPO_ROOT / "docs/suboff_accuracy/X137_prereg.json"
X137_VERIFICATION = REPO_ROOT / "docs/suboff_accuracy/X137_verification.json"
DEFAULT_OUT = REPO_ROOT / "docs/suboff_accuracy/X137_x126_adversarial_audit.json"
DEFAULT_MD = REPO_ROOT / "docs/suboff_accuracy/X137_x126_adversarial_audit.md"
SCHEMA = "suboff-accuracy-x137-x126-adversarial-audit/v1"
REVIEWED_TARGET_COMMIT = "fe886ebf1c74b385432bc9a2b5ad1e8bbcab1e4a"
REVIEWED_HEAD = "f6bda8ce57c6374bd2cb61d322b696c0b418636d"
EXPECTED_PYTEST_PASSED = 67

SPEC = importlib.util.spec_from_file_location("x126_x124_adversarial_audit", X126_TOOL)
assert SPEC is not None and SPEC.loader is not None
x126 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x126)

X137_FILES = [
    Path(__file__),
    TOOLS_DIR / "x137_test_x126_adversarial_audit.py",
    X137_PREREG,
    DEFAULT_OUT,
    DEFAULT_MD,
    X137_VERIFICATION,
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def _load_json_strict(path: Path) -> Any:
    return x126._load_json_strict_text(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _copy_pairs(directory: Path, pairs: list[tuple[str, Path]]) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for key, source in pairs:
        target = directory / source.name
        target.write_bytes(source.read_bytes())
        paths[key] = target
    return paths


def _copy_x124_bundle(directory: Path) -> dict[str, Path]:
    return _copy_pairs(
        directory,
        [
            ("tool", x126.TARGET_TOOL),
            ("test", x126.TARGET_TEST),
            ("main_json", x126.TARGET_JSON),
            ("main_md", x126.TARGET_MD),
            ("verification", x126.TARGET_VERIFICATION),
        ],
    )


def _copy_x126_bundle(directory: Path) -> dict[str, Path]:
    return _copy_pairs(
        directory,
        [
            ("tool", X126_TOOL),
            ("test", X126_TEST),
            ("main_json", X126_JSON),
            ("main_md", X126_MD),
            ("verification", X126_VERIFICATION),
            ("prereg", X126_PREREG),
        ],
    )


def _reformat_json(path: Path, *, reverse: bool = False) -> None:
    blob = _load_json_strict(path)
    if reverse and isinstance(blob, dict):
        blob = dict(reversed(list(blob.items())))
    path.write_text(
        json.dumps(blob, ensure_ascii=False, indent=4, sort_keys=False) + "\n",
        encoding="utf-8",
    )


def _x124_mutation_specs() -> list[dict[str, Any]]:
    return [
        {"id": "A01", "description": "X124 bundle tool appended with a comment", "expected_target_accept": True},
        {"id": "A02", "description": "X124 bundle test appended with a comment", "expected_target_accept": True},
        {"id": "A03", "description": "X124 verification pytest command forged", "expected_target_accept": True},
        {"id": "A04", "description": "X124 verification pytest passed count 39 -> 40", "expected_target_accept": True},
        {"id": "A05", "description": "X124 verification gains a failing regression record", "expected_target_accept": True},
        {"id": "A06", "description": "X124 verification timestamp replaced", "expected_target_accept": True},
        {"id": "A07", "description": "X124 verification gains nonzero remote resource use", "expected_target_accept": True},
        {"id": "A08", "description": "X124 independence limitations erased", "expected_target_accept": True},
        {"id": "A09", "description": "X124 checks-not-run list erased", "expected_target_accept": True},
        {"id": "A10", "description": "X124 disposition changed to approved", "expected_target_accept": True},
        {"id": "A11", "description": "X124 tool-check command forged", "expected_target_accept": True},
        {"id": "A12", "description": "X124 site-gate invocation forged", "expected_target_accept": True},
        {"id": "A13", "description": "X124 verification gains an unvalidated key", "expected_target_accept": True},
        {"id": "A14", "description": "X124 bundle tool and test contents swapped", "expected_target_accept": True},
        {"id": "A15", "description": "X124 main JSON gains an extra key", "expected_target_accept": False},
        {"id": "A16", "description": "X124 Markdown appended with a marker", "expected_target_accept": False},
        {"id": "A17", "description": "X124 verification summary run count 28 -> 27", "expected_target_accept": False},
        {"id": "A18", "description": "X124 main JSON duplicates its schema key", "expected_target_accept": False},
    ]


def _x126_mutation_specs() -> list[dict[str, Any]]:
    return [
        {"id": "B01", "description": "X126 verification regression passed 100 -> 0", "expected_target_accept": True},
        {"id": "B02", "description": "X126 verification regression command forged", "expected_target_accept": True},
        {"id": "B03", "description": "X126 verification timestamp replaced", "expected_target_accept": True},
        {"id": "B04", "description": "X126 verification remote resource use 0 -> 1", "expected_target_accept": True},
        {"id": "B05", "description": "X126 independence limitations erased", "expected_target_accept": True},
        {"id": "B06", "description": "X126 checks-not-run list erased", "expected_target_accept": True},
        {"id": "B07", "description": "X126 progress-report readback flag true -> false", "expected_target_accept": True},
        {"id": "B08", "description": "X126 verification pytest command forged", "expected_target_accept": True},
        {"id": "B09", "description": "X126 verification pytest passed 61 -> 40", "expected_target_accept": True},
        {"id": "B10", "description": "X126 disposition changed to approved", "expected_target_accept": True},
        {"id": "B11", "description": "X126 verification gains an unvalidated key", "expected_target_accept": True},
        {"id": "B12", "description": "X126 site-gate invocation forged", "expected_target_accept": True},
        {"id": "B13", "description": "X126 tool-check command forged", "expected_target_accept": True},
        {"id": "B14", "description": "X126 preregistration hypothesis replaced", "expected_target_accept": True},
    ]


def _apply_x124_mutation(case_id: str, paths: dict[str, Path]) -> None:
    if case_id == "A01":
        paths["tool"].write_text(paths["tool"].read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
        return
    if case_id == "A02":
        paths["test"].write_text(paths["test"].read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
        return
    if case_id == "A14":
        tool = paths["tool"].read_bytes()
        test = paths["test"].read_bytes()
        paths["tool"].write_bytes(test)
        paths["test"].write_bytes(tool)
        return
    if case_id == "A15":
        path = paths["main_json"]
        blob = _load_json_strict(path)
        blob["extra_key"] = True
        _write_json(path, blob)
        return
    if case_id == "A16":
        paths["main_md"].write_text(paths["main_md"].read_text(encoding="utf-8") + "\nTAMPERED\n", encoding="utf-8")
        return
    if case_id == "A18":
        path = paths["main_json"]
        text = path.read_text(encoding="utf-8")
        marker = '"schema": "suboff-accuracy-x124-archive-stationarity-extension/v1",'
        if marker not in text:
            raise ValueError("X124 schema marker missing")
        path.write_text(text.replace(marker, marker + "\n  " + marker, 1), encoding="utf-8")
        return
    path = paths["verification"]
    blob = _load_json_strict(path)
    if case_id == "A03":
        blob["pytest"]["command"] = "false"
    elif case_id == "A04":
        blob["pytest"]["passed"] = 40
    elif case_id == "A05":
        blob["regression"] = {"command": "false", "exit_code": 1, "passed": 0}
    elif case_id == "A06":
        blob["generated_utc"] = "1970-01-01T00:00:00+00:00"
    elif case_id == "A07":
        blob["resource_usage"] = {"remote_jobs": 1, "node_hours": 1.0, "solver_steps": 1}
    elif case_id == "A08":
        blob["independence_limitations"] = []
    elif case_id == "A09":
        blob["checks_not_run"] = []
    elif case_id == "A10":
        blob["disposition"] = "approved"
    elif case_id == "A11":
        blob["tool_check"]["command"] = "false"
    elif case_id == "A12":
        blob["site_gate"]["invocation"] = "forged"
    elif case_id == "A13":
        blob["unvalidated_key"] = "forged"
    elif case_id == "A17":
        blob["summary"]["n_unique_run_units"] = 27
    else:
        raise ValueError(f"unknown X124 mutation: {case_id}")
    _write_json(path, blob)


def _apply_x126_mutation(case_id: str, paths: dict[str, Path]) -> None:
    if case_id == "B14":
        path = paths["prereg"]
        blob = _load_json_strict(path)
        blob["hypothesis"] = "forged hypothesis"
        _write_json(path, blob)
        return
    path = paths["verification"]
    blob = _load_json_strict(path)
    if case_id == "B01":
        blob["regression"]["passed"] = 0
    elif case_id == "B02":
        blob["regression"]["command"] = "false"
    elif case_id == "B03":
        blob["generated_utc"] = "1970-01-01T00:00:00+00:00"
    elif case_id == "B04":
        blob["resource_usage"]["remote_jobs"] = 1
    elif case_id == "B05":
        blob["independence_limitations"] = []
    elif case_id == "B06":
        blob["checks_not_run"] = []
    elif case_id == "B07":
        blob["progress_report"]["readback_ok"] = False
    elif case_id == "B08":
        blob["pytest"]["command"] = "false"
    elif case_id == "B09":
        blob["pytest"]["passed"] = 40
    elif case_id == "B10":
        blob["disposition"] = "approved"
    elif case_id == "B11":
        blob["unvalidated_key"] = "forged"
    elif case_id == "B12":
        blob["site_gate"]["invocation"] = "forged"
    elif case_id == "B13":
        blob["tool_check"]["command"] = "false"
    else:
        raise ValueError(f"unknown X126 mutation: {case_id}")
    _write_json(path, blob)


@contextlib.contextmanager
def _frozen_x126_payload(payload: dict[str, Any]):
    original = x126.build_payload
    x126.build_payload = lambda: payload
    try:
        yield
    finally:
        x126.build_payload = original


def _target_check_x124(paths: dict[str, Path], payload: dict[str, Any], hashes: dict[str, str]) -> tuple[bool, list[str]]:
    return x126.strict_check_bundle(paths, payload, hashes)


def _target_check_x126(paths: dict[str, Path], payload: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    stream = io.StringIO()
    original_verification = x126.X126_VERIFICATION
    x126.X126_VERIFICATION = paths["verification"]
    try:
        with _frozen_x126_payload(payload), contextlib.redirect_stdout(stream):
            accepted = x126.check_evidence(paths["main_json"], paths["main_md"])
    finally:
        x126.X126_VERIFICATION = original_verification
    return bool(accepted), json.loads(stream.getvalue())


def strict_check_x124_bundle(
    paths: dict[str, Path],
    target_payload: dict[str, Any],
    target_hashes: dict[str, str],
    expected_verification: dict[str, Any],
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    trusted_payload = x126.x124.build_payload()
    trusted_hashes = {_relative(path): _sha256(path) for path in x126.TARGET_FILES}
    trusted_verification = _load_json_strict(x126.TARGET_VERIFICATION)
    if x126._canonical(target_payload) != x126._canonical(trusted_payload):
        errors.append("reference payload mismatch")
    if target_hashes != trusted_hashes:
        errors.append("reference hash map mismatch")
    if x126._canonical(expected_verification) != x126._canonical(trusted_verification):
        errors.append("reference verification mismatch")
    try:
        stored = _load_json_strict(paths["main_json"])
        if x126._canonical(stored) != x126._canonical(target_payload):
            errors.append("main JSON mismatch")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"main JSON parse failed: {type(exc).__name__}")
    try:
        if paths["main_md"].read_text(encoding="utf-8") != x126.x124.render_markdown(target_payload):
            errors.append("Markdown mismatch")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Markdown read failed: {type(exc).__name__}")
    try:
        verification = _load_json_strict(paths["verification"])
        if x126._canonical(verification) != x126._canonical(expected_verification):
            errors.append("verification artifact mismatch")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"verification parse failed: {type(exc).__name__}")
    for key, rel in (("tool", _relative(x126.TARGET_TOOL)), ("test", _relative(x126.TARGET_TEST))):
        if _sha256(paths[key]) != target_hashes[rel]:
            errors.append(f"{key} source hash mismatch")
    return not errors, errors


def strict_check_x126_bundle(
    paths: dict[str, Path],
    target_payload: dict[str, Any],
    target_hashes: dict[str, str],
    expected_verification: dict[str, Any],
    expected_prereg: dict[str, Any],
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    trusted_payload = x126.build_payload()
    trusted_hashes = {_relative(path): _sha256(path) for path in x126.X126_FILES}
    trusted_verification = _load_json_strict(X126_VERIFICATION)
    trusted_prereg = _load_json_strict(X126_PREREG)
    if x126._canonical(target_payload) != x126._canonical(trusted_payload):
        errors.append("reference payload mismatch")
    if target_hashes != trusted_hashes:
        errors.append("reference hash map mismatch")
    if x126._canonical(expected_verification) != x126._canonical(trusted_verification):
        errors.append("reference verification mismatch")
    if x126._canonical(expected_prereg) != x126._canonical(trusted_prereg):
        errors.append("reference preregistration mismatch")
    try:
        stored = _load_json_strict(paths["main_json"])
        if x126._canonical(stored) != x126._canonical(target_payload):
            errors.append("main JSON mismatch")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"main JSON parse failed: {type(exc).__name__}")
    try:
        if paths["main_md"].read_text(encoding="utf-8") != x126.render_markdown(target_payload):
            errors.append("Markdown mismatch")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Markdown read failed: {type(exc).__name__}")
    try:
        verification = _load_json_strict(paths["verification"])
        if x126._canonical(verification) != x126._canonical(expected_verification):
            errors.append("verification artifact mismatch")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"verification parse failed: {type(exc).__name__}")
    try:
        prereg = _load_json_strict(paths["prereg"])
        if x126._canonical(prereg) != x126._canonical(expected_prereg):
            errors.append("preregistration artifact mismatch")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"preregistration parse failed: {type(exc).__name__}")
    for key, rel in (("tool", _relative(X126_TOOL)), ("test", _relative(X126_TEST))):
        if _sha256(paths[key]) != target_hashes[rel]:
            errors.append(f"{key} source hash mismatch")
    return not errors, errors


def _baseline(x124_payload: dict[str, Any], x124_hashes: dict[str, str], x126_payload: dict[str, Any]) -> dict[str, Any]:
    stored = _load_json_strict(X126_JSON)
    x124_paths = _copy_x124_bundle(Path(tempfile.mkdtemp(prefix="x137_baseline_")))
    x124_original_accepted, x124_original_errors = _target_check_x124(x124_paths, x124_payload, x124_hashes)
    x126_paths = _copy_x126_bundle(Path(tempfile.mkdtemp(prefix="x137_baseline_")))
    x126_original_accepted, x126_original_output = _target_check_x126(x126_paths, x126_payload)
    summary = x126_payload["summary"]
    expected = {
        "n_runs_reconstructed": 28,
        "n_fields_compared": 633,
        "n_evidence_mutations": 14,
        "n_target_false_accepts": 11,
        "n_strict_rejections": 14,
        "n_numeric_probes": 10,
        "n_numeric_defects": 8,
        "n_numeric_controls": 2,
        "n_current_ct_evidence_eligible": 0,
        "max_relative_difference": 1.3714285714239998e-16,
    }
    return {
        "stored_json_matches_fresh": x126._canonical(stored) == x126._canonical(x126_payload),
        "stored_markdown_matches_fresh": X126_MD.read_text(encoding="utf-8") == x126.render_markdown(x126_payload),
        "x124_original_strict_accepted": x124_original_accepted,
        "x124_original_errors": x124_original_errors,
        "x126_original_check_accepted": x126_original_accepted,
        "x126_original_output": x126_original_output,
        "summary": summary,
        "expected_summary": expected,
        "summary_matches_expected": x126._canonical(summary) == x126._canonical(expected),
        "target_gate_pass": x126_payload["target_gate_pass"] is False,
        "strict_gate_pass": x126_payload["strict_gate_pass"] is True,
    }


def _mutation_audit(
    x124_payload: dict[str, Any],
    x124_hashes: dict[str, str],
    x124_verification: dict[str, Any],
    x126_payload: dict[str, Any],
    x126_hashes: dict[str, str],
    x126_verification: dict[str, Any],
    x126_prereg: dict[str, Any],
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="x137_mutations_") as root:
        for spec in _x124_mutation_specs():
            paths = _copy_x124_bundle(Path(root) / spec["id"])
            _apply_x124_mutation(spec["id"], paths)
            target_accepted, target_errors = _target_check_x124(paths, x124_payload, x124_hashes)
            strict_accepted, strict_errors = strict_check_x124_bundle(
                paths, x124_payload, x124_hashes, x124_verification
            )
            results.append({
                **spec,
                "gate": "X126.strict_check_bundle",
                "target_accepted": target_accepted,
                "target_errors": target_errors,
                "target_false_accept": target_accepted,
                "strict_accepted": strict_accepted,
                "strict_errors": strict_errors,
            })
        for spec in _x126_mutation_specs():
            paths = _copy_x126_bundle(Path(root) / spec["id"])
            _apply_x126_mutation(spec["id"], paths)
            target_accepted, target_output = _target_check_x126(paths, x126_payload)
            strict_accepted, strict_errors = strict_check_x126_bundle(
                paths, x126_payload, x126_hashes, x126_verification, x126_prereg
            )
            results.append({
                **spec,
                "gate": "X126.check_evidence",
                "target_accepted": target_accepted,
                "target_output": target_output,
                "target_false_accept": target_accepted,
                "strict_accepted": strict_accepted,
                "strict_errors": strict_errors,
            })
    return {
        "n_predeclared": len(results),
        "n_target_false_accepts": sum(row["target_false_accept"] for row in results),
        "n_target_rejections": sum(not row["target_accepted"] for row in results),
        "n_strict_rejections": sum(not row["strict_accepted"] for row in results),
        "cases": results,
    }


def _legal_controls(
    x124_payload: dict[str, Any],
    x124_hashes: dict[str, str],
    x124_verification: dict[str, Any],
    x126_payload: dict[str, Any],
    x126_hashes: dict[str, str],
    x126_verification: dict[str, Any],
    x126_prereg: dict[str, Any],
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="x137_controls_") as root:
        for control_id in ("L01", "L02", "L03", "L04"):
            paths = _copy_x124_bundle(Path(root) / control_id)
            if control_id == "L02":
                _reformat_json(paths["main_json"])
            elif control_id == "L03":
                _reformat_json(paths["verification"], reverse=True)
            elif control_id == "L04":
                _reformat_json(paths["main_json"], reverse=True)
            target_accepted, target_errors = _target_check_x124(paths, x124_payload, x124_hashes)
            strict_accepted, strict_errors = strict_check_x124_bundle(
                paths, x124_payload, x124_hashes, x124_verification
            )
            results.append({
                "id": control_id,
                "gate": "X126.strict_check_bundle",
                "target_accepted": target_accepted,
                "strict_accepted": strict_accepted,
                "target_errors": target_errors,
                "strict_errors": strict_errors,
            })
        for control_id in ("L05", "L06", "L07", "L08"):
            paths = _copy_x126_bundle(Path(root) / control_id)
            if control_id == "L06":
                _reformat_json(paths["main_json"])
            elif control_id == "L07":
                _reformat_json(paths["verification"], reverse=True)
            elif control_id == "L08":
                _reformat_json(paths["prereg"], reverse=True)
            target_accepted, target_output = _target_check_x126(paths, x126_payload)
            strict_accepted, strict_errors = strict_check_x126_bundle(
                paths, x126_payload, x126_hashes, x126_verification, x126_prereg
            )
            results.append({
                "id": control_id,
                "gate": "X126.check_evidence",
                "target_accepted": target_accepted,
                "strict_accepted": strict_accepted,
                "target_output": target_output,
                "strict_errors": strict_errors,
            })
    return {
        "n_predeclared": len(results),
        "n_target_accepts": sum(row["target_accepted"] for row in results),
        "n_strict_accepts": sum(row["strict_accepted"] for row in results),
        "cases": results,
    }


def _findings() -> list[dict[str, Any]]:
    return [
        {
            "id": "X137-F1",
            "severity": "high_blocking",
            "title": "X126 strict bundle gate ignores the bundled solver tool and test",
            "evidence": {"mutations": ["A01", "A02", "A14"]},
            "remediation": "Bind tool and test bytes to the reviewed source hashes.",
        },
        {
            "id": "X137-F2",
            "severity": "high_blocking",
            "title": "X126 gates ignore material verification metadata",
            "evidence": {"mutations": ["A03", "A04", "A05", "A06", "A07", "A08", "A09", "A10", "A11", "A12", "A13", "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B09", "B10", "B11", "B12", "B13"]},
            "remediation": "Compare the complete canonical verification artifact, not selected fields.",
        },
        {
            "id": "X137-F3",
            "severity": "high_blocking",
            "title": "X126 check_evidence does not bind preregistration content",
            "evidence": {"mutations": ["B14"]},
            "remediation": "Include the preregistration artifact in the evidence bundle and compare it exactly.",
        },
        {
            "id": "X137-F4",
            "severity": "medium",
            "title": "Core JSON, Markdown, summary and duplicate-key controls remain effective",
            "evidence": {"mutations": ["A15", "A16", "A17", "A18"]},
            "remediation": "Preserve these checks in the replacement gate.",
        },
    ]


def build_payload() -> dict[str, Any]:
    x124_payload = x126.x124.build_payload()
    x124_hashes = {_relative(path): _sha256(path) for path in x126.TARGET_FILES}
    x126_payload = x126.build_payload()
    x126_hashes = {_relative(path): _sha256(path) for path in x126.X126_FILES}
    x124_verification = _load_json_strict(x126.TARGET_VERIFICATION)
    x126_verification = _load_json_strict(X126_VERIFICATION)
    x126_prereg = _load_json_strict(X126_PREREG)
    baseline = _baseline(x124_payload, x124_hashes, x126_payload)
    mutations = _mutation_audit(
        x124_payload,
        x124_hashes,
        x124_verification,
        x126_payload,
        x126_hashes,
        x126_verification,
        x126_prereg,
    )
    controls = _legal_controls(
        x124_payload,
        x124_hashes,
        x124_verification,
        x126_payload,
        x126_hashes,
        x126_verification,
        x126_prereg,
    )
    baseline_pass = all(
        baseline[key]
        for key in (
            "stored_json_matches_fresh",
            "stored_markdown_matches_fresh",
            "x124_original_strict_accepted",
            "x126_original_check_accepted",
            "summary_matches_expected",
            "target_gate_pass",
            "strict_gate_pass",
        )
    )
    summary = {
        "n_baseline_runs_reconstructed": baseline["summary"]["n_runs_reconstructed"],
        "n_baseline_fields_compared": baseline["summary"]["n_fields_compared"],
        "n_baseline_evidence_mutations": baseline["summary"]["n_evidence_mutations"],
        "n_baseline_numeric_probes": baseline["summary"]["n_numeric_probes"],
        "n_new_mutations": mutations["n_predeclared"],
        "n_target_false_accepts": mutations["n_target_false_accepts"],
        "n_target_rejections": mutations["n_target_rejections"],
        "n_strict_rejections": mutations["n_strict_rejections"],
        "n_legal_controls": controls["n_predeclared"],
        "n_legal_control_strict_accepts": controls["n_strict_accepts"],
    }
    target_gate_pass = mutations["n_target_false_accepts"] == 0
    strict_gate_pass = (
        baseline_pass
        and mutations["n_strict_rejections"] == mutations["n_predeclared"]
        and controls["n_strict_accepts"] == controls["n_predeclared"]
        and controls["n_target_accepts"] == controls["n_predeclared"]
    )
    source_files: dict[str, str] = {}
    for path in x126.TARGET_FILES + x126.X126_FILES + [Path(__file__), TOOLS_DIR / "x137_test_x126_adversarial_audit.py", X137_PREREG]:
        if path.exists():
            source_files[_relative(path)] = _sha256(path)
    return {
        "schema": SCHEMA,
        "target": "X126",
        "reviewed_target_commit": REVIEWED_TARGET_COMMIT,
        "reviewed_head": REVIEWED_HEAD,
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_C_T_claim": False,
            "target_checker_isolation": "X126.build_payload frozen to the fresh replayed payload while evidence-validation logic was mutated",
        },
        "summary": summary,
        "baseline_reproduction": baseline,
        "mutation_audit": mutations,
        "legal_controls": controls,
        "findings": _findings(),
        "source_files": dict(sorted(source_files.items())),
        "independence_limitations": [
            "The same executor performed the review; no second model or human repeated it.",
            "The X126 baseline is replayed, but the frozen X59 statistical gate is not reimplemented.",
            "No solver step, remote job, grid-convergence study, or experimental accuracy comparison was performed.",
        ],
        "overstated_claims_avoided": [
            "No archived C_T is claimed accurate or stationary.",
            "No mutation is claimed to prove that the original archived data were fabricated.",
            "No extension plan is claimed to guarantee future statistical passage.",
        ],
        "checks_not_run": [
            "flow-solver execution",
            "remote compute",
            "AFF-1 experimental accuracy comparison",
            "future stationarity after extension",
            "independent human review",
        ],
        "disposition": "request_changes_to_X126_evidence_gates",
        "target_gate_pass": target_gate_pass,
        "strict_gate_pass": strict_gate_pass,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X137 — adversarial audit of X126 evidence gates",
        "",
        "## Result",
        "",
        f"- X126 baseline replayed: **{summary['n_baseline_runs_reconstructed']}/28** run units, "
        f"**{summary['n_baseline_fields_compared']}** fields, "
        f"**{summary['n_baseline_evidence_mutations']}/14** evidence mutations, "
        f"**{summary['n_baseline_numeric_probes']}/10** numeric probes.",
        f"- New predeclared mutations: X126 false accepts **{summary['n_target_false_accepts']}/{summary['n_new_mutations']}**; "
        f"X137 strict rejections **{summary['n_strict_rejections']}/{summary['n_new_mutations']}**.",
        f"- Legal controls: X137 strict accepts **{summary['n_legal_control_strict_accepts']}/{summary['n_legal_controls']}**.",
        "",
        "## Severity-ranked findings",
        "",
    ]
    for finding in payload["findings"]:
        lines.append(f"### {finding['id']} — {finding['severity']} — {finding['title']}")
        lines.append("")
        lines.append(f"Evidence mutations: `{', '.join(finding['evidence']['mutations'])}`.")
        lines.append("")
        lines.append(f"Remediation: {finding['remediation']}")
        lines.append("")
    lines.extend([
        "## Mutation table",
        "",
        "| id | gate | target accepted | X137 accepted | description |",
        "|---|---|---:|---:|---|",
    ])
    for row in payload["mutation_audit"]["cases"]:
        lines.append(
            f"| {row['id']} | {row['gate']} | {row['target_accepted']} | {row['strict_accepted']} | {row['description']} |"
        )
    lines.extend([
        "",
        "## Interpretation and limits",
        "",
        "The current X126 numerical conclusions remain reproduced: 28/28 archived run units, "
        "14/14 original evidence mutations, and 10/10 numeric probes. The defects are latent "
        "evidence-integrity failures: a coherently altered tool, test, verification metadata, "
        "resource account, independence statement, report receipt, or preregistration can pass "
        "the X126 gates even though the main numerical payload is unchanged.",
        "",
        "No solver step, remote job, grid-convergence study, or experimental accuracy comparison "
        "was performed. The audit does not establish that any existing archived datum was fabricated.",
        "",
        "## Disposition",
        "",
        "**REQUEST_CHANGES** to X126 before its gates are used as production evidence validators. "
        "Status: **待独立复核**.",
        "",
    ])
    return "\n".join(lines)


def write_evidence(payload: dict[str, Any], out: Path = DEFAULT_OUT, md_out: Path = DEFAULT_MD) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_out.write_text(render_markdown(payload), encoding="utf-8")


def _expected_verification(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": "suboff-accuracy-x137-verification/v1",
        "summary": payload["summary"],
        "pytest": {
            "command": "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x137_test_x126_adversarial_audit.py",
            "exit_code": 0,
            "passed": EXPECTED_PYTEST_PASSED,
            "failed": 0,
            "skipped": 0,
        },
        "site_gate": {
            "invocation": "site_gate.scan_strict(file_text)",
            "results": {_relative(path): [] for path in X137_FILES},
        },
        "tool_check": {
            "command": "python3 tools/suboff_accuracy/x137_x126_adversarial_audit.py --check",
            "evidence_match": True,
            "exit_code": 1,
            "target_gate_pass": False,
            "strict_gate_pass": True,
        },
        "resource_usage": {"solver_steps": 0, "remote_jobs": 0, "gpu_jobs": 0, "node_hours": 0.0},
        "independence_limitations": payload["independence_limitations"],
        "checks_not_run": payload["checks_not_run"],
    }


def check_evidence(out: Path = DEFAULT_OUT, md_out: Path = DEFAULT_MD) -> tuple[bool, dict[str, Any]]:
    payload = build_payload()
    stored = _load_json_strict(out)
    json_ok = x126._canonical(stored) == x126._canonical(payload)
    markdown_ok = md_out.read_text(encoding="utf-8") == render_markdown(payload)
    verification_errors: list[str] = []
    try:
        verification = _load_json_strict(X137_VERIFICATION)
        if x126._canonical(verification) != x126._canonical(_expected_verification(payload)):
            verification_errors.append("X137 verification artifact mismatch")
    except Exception as exc:  # noqa: BLE001
        verification_errors.append(f"X137 verification parse failed: {type(exc).__name__}")
    prereg = _load_json_strict(X137_PREREG)
    prereg_ok = prereg.get("lane") == "X137" and prereg.get("kind") == "audit" and prereg.get("target") == "X126"
    evidence_match = json_ok and markdown_ok and not verification_errors and prereg_ok
    result = {
        "json_match": json_ok,
        "markdown_match": markdown_ok,
        "verification_errors": verification_errors,
        "prereg_contract_ok": prereg_ok,
        "evidence_match": evidence_match,
        "target_gate_pass": payload["target_gate_pass"],
        "strict_gate_pass": payload["strict_gate_pass"],
        "summary": payload["summary"],
    }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return evidence_match, payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.write:
        payload = build_payload()
        write_evidence(payload)
        print(json.dumps({"written": [_relative(DEFAULT_OUT), _relative(DEFAULT_MD)], "summary": payload["summary"]}, ensure_ascii=False, sort_keys=True))
        return 0
    evidence_match, payload = check_evidence()
    if not evidence_match:
        return 2
    return 1 if not payload["target_gate_pass"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
