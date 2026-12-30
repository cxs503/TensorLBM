#!/usr/bin/env python3
"""X165 - adversarial audit of the X137 self-evidence gate.

The audit replays the frozen X137 baseline, mutates preregistration semantics,
source hashes, and reviewed-commit metadata in temporary bundles, and provides a
strict self-bundle gate.  It executes no flow-solver step and submits no remote
work.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = Path(__file__).resolve().parent
X137_TOOL = TOOLS_DIR / "x137_x126_adversarial_audit.py"
X137_TEST = TOOLS_DIR / "x137_test_x126_adversarial_audit.py"
X137_JSON = REPO_ROOT / "docs/suboff_accuracy/X137_x126_adversarial_audit.json"
X137_MD = REPO_ROOT / "docs/suboff_accuracy/X137_x126_adversarial_audit.md"
X137_VERIFICATION = REPO_ROOT / "docs/suboff_accuracy/X137_verification.json"
X137_PREREG = REPO_ROOT / "docs/suboff_accuracy/X137_prereg.json"
X165_PREREG = REPO_ROOT / "docs/suboff_accuracy/X165_prereg.json"
X165_VERIFICATION = REPO_ROOT / "docs/suboff_accuracy/X165_verification.json"
DEFAULT_OUT = REPO_ROOT / "docs/suboff_accuracy/X165_x137_self_gate_audit.json"
DEFAULT_MD = REPO_ROOT / "docs/suboff_accuracy/X165_x137_self_gate_audit.md"
SCHEMA = "suboff-accuracy-x165-x137-self-gate-audit/v1"
EXPECTED_PYTEST_PASSED = 42
EXPECTED_TARGET_COMMIT = "fe886ebf1c74b385432bc9a2b5ad1e8bbcab1e4a"
EXPECTED_REVIEWED_HEAD = "f6bda8ce57c6374bd2cb61d322b696c0b418636d"
TRUSTED_X165_PREREG_SHA256 = "e6b5154480d09e7b6affbad79203666c6ab222481096caef6fda3741eeca3665"

TRUSTED_X137_SHA256 = {
    "tools/suboff_accuracy/x137_x126_adversarial_audit.py": "db8c9e2ca2f6270b7f337381612e671ee9b6a306ad7fc31075d22ef29d1036df",
    "tools/suboff_accuracy/x137_test_x126_adversarial_audit.py": "cccd34894aef425faaabcef6c01af4d1cc04ca0b2804a56833ba634372562bc0",
    "docs/suboff_accuracy/X137_prereg.json": "3bdac9d12ccc5b8e95d44f216ceba72536b26c9d462325627fb0686634539b00",
    "docs/suboff_accuracy/X137_verification.json": "2f3cf328cb536b64abac9dabe7614f01a250e13a6f04ff9088f85bb8ac779d37",
    "docs/suboff_accuracy/X137_x126_adversarial_audit.json": "387c027339d35ea5b3703fdcf99c9c7f72ea6209748859369132257cec7163d6",
    "docs/suboff_accuracy/X137_x126_adversarial_audit.md": "aee9c9cbf2a6e4489398530dbcb7aa4095f8f99a936a5a1bd7b432f9cd212ec3",
}

SPEC = importlib.util.spec_from_file_location("x137_x126_adversarial_audit", X137_TOOL)
assert SPEC is not None and SPEC.loader is not None
x137 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x137)

X165_FILES = [
    Path(__file__),
    TOOLS_DIR / "x165_test_x137_self_gate_audit.py",
    X165_PREREG,
    DEFAULT_OUT,
    DEFAULT_MD,
    X165_VERIFICATION,
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _load_json_strict(path: Path) -> Any:
    return x137.x126._load_json_strict_text(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _copy_bundle(directory: Path) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    pairs = [
        ("tool", X137_TOOL),
        ("test", X137_TEST),
        ("main_json", X137_JSON),
        ("main_md", X137_MD),
        ("verification", X137_VERIFICATION),
        ("prereg", X137_PREREG),
    ]
    paths: dict[str, Path] = {}
    for key, source in pairs:
        target = directory / source.name
        target.write_bytes(source.read_bytes())
        paths[key] = target
    return paths


def _reformat_json(path: Path, *, reverse: bool = False, compact: bool = False) -> None:
    blob = _load_json_strict(path)
    if reverse and isinstance(blob, dict):
        blob = dict(reversed(list(blob.items())))
    if compact:
        text = json.dumps(blob, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    else:
        text = json.dumps(blob, ensure_ascii=False, indent=4, sort_keys=False) + "\n"
    path.write_text(text, encoding="utf-8")


def _mutation_specs() -> list[dict[str, Any]]:
    return [
        {"id": "M01", "class": "prereg_semantics", "description": "prereg hypothesis replaced", "expected_target_accept": True},
        {"id": "M02", "class": "prereg_semantics", "description": "prereg predicted_sign replaced", "expected_target_accept": True},
        {"id": "M03", "class": "prereg_semantics", "description": "prereg predicted_magnitude replaced", "expected_target_accept": True},
        {"id": "M04", "class": "prereg_semantics", "description": "prereg distinguishing_experiment replaced", "expected_target_accept": True},
        {"id": "M05", "class": "prereg_semantics", "description": "prereg falsification_condition replaced", "expected_target_accept": True},
        {"id": "M06", "class": "prereg_semantics", "description": "prereg planned_runs replaced", "expected_target_accept": True},
        {"id": "M07", "class": "prereg_semantics", "description": "prereg created_at replaced", "expected_target_accept": True},
        {"id": "M08", "class": "prereg_semantics", "description": "prereg gains an unvalidated key", "expected_target_accept": True},
        {"id": "M09", "class": "source_hash_rebinding", "description": "tool appended with a comment and source hash refreshed", "expected_target_accept": True},
        {"id": "M10", "class": "source_hash_rebinding", "description": "test appended with a comment and source hash refreshed", "expected_target_accept": True},
        {"id": "M11", "class": "commit_binding", "description": "reviewed_target_commit constant replaced", "expected_target_accept": True},
        {"id": "M12", "class": "commit_binding", "description": "reviewed_head constant replaced", "expected_target_accept": True},
        {"id": "M13", "class": "core_control", "description": "verification pytest passed count changed", "expected_target_accept": False},
        {"id": "M14", "class": "core_control", "description": "verification gains an extra key", "expected_target_accept": False},
        {"id": "M15", "class": "core_control", "description": "main JSON gains an extra key", "expected_target_accept": False},
        {"id": "M16", "class": "core_control", "description": "Markdown appended with a marker", "expected_target_accept": False},
        {"id": "M17", "class": "core_control", "description": "main JSON duplicates its schema key", "expected_target_accept": False},
        {"id": "M18", "class": "core_control", "description": "prereg lane changed with source hash refreshed", "expected_target_accept": False},
    ]


def _apply_mutation(case_id: str, paths: dict[str, Path]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if case_id in {"M01", "M02", "M03", "M04", "M05", "M06", "M07", "M08", "M18"}:
        path = paths["prereg"]
        blob = _load_json_strict(path)
        if case_id == "M01":
            blob["hypothesis"] = "forged hypothesis"
        elif case_id == "M02":
            blob["predicted_sign"] = "forged sign"
        elif case_id == "M03":
            blob["predicted_magnitude"] = "forged magnitude"
        elif case_id == "M04":
            blob["distinguishing_experiment"] = "forged experiment"
        elif case_id == "M05":
            blob["falsification_condition"] = "forged falsification condition"
        elif case_id == "M06":
            blob["planned_runs"] = ["false"]
        elif case_id == "M07":
            blob["created_at"] = "1970-01-01T00:00:00+00:00"
        elif case_id == "M08":
            blob["unvalidated_key"] = "forged"
        elif case_id == "M18":
            blob["lane"] = "X999"
        _write_json(path, blob)
        return overrides
    if case_id == "M09":
        path = paths["tool"]
        path.write_text(path.read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
        return overrides
    if case_id == "M10":
        path = paths["test"]
        path.write_text(path.read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
        return overrides
    if case_id in {"M11", "M12"}:
        path = paths["tool"]
        text = path.read_text(encoding="utf-8")
        if case_id == "M11":
            text = text.replace(EXPECTED_TARGET_COMMIT, "0" * 40, 1)
            overrides["REVIEWED_TARGET_COMMIT"] = "0" * 40
        else:
            text = text.replace(EXPECTED_REVIEWED_HEAD, "1" * 40, 1)
            overrides["REVIEWED_HEAD"] = "1" * 40
        path.write_text(text, encoding="utf-8")
        return overrides
    if case_id in {"M13", "M14"}:
        path = paths["verification"]
        blob = _load_json_strict(path)
        if case_id == "M13":
            blob["pytest"]["passed"] = 0
        else:
            blob["unvalidated_key"] = "forged"
        _write_json(path, blob)
        return overrides
    if case_id == "M15":
        path = paths["main_json"]
        blob = _load_json_strict(path)
        blob["unvalidated_key"] = "forged"
        _write_json(path, blob)
        return overrides
    if case_id == "M16":
        path = paths["main_md"]
        path.write_text(path.read_text(encoding="utf-8") + "\nTAMPERED\n", encoding="utf-8")
        return overrides
    if case_id == "M17":
        path = paths["main_json"]
        text = path.read_text(encoding="utf-8")
        marker = '"schema": "suboff-accuracy-x137-x126-adversarial-audit/v1",'
        if marker not in text:
            raise ValueError("X137 schema marker missing")
        path.write_text(text.replace(marker, marker + "\n  " + marker, 1), encoding="utf-8")
        return overrides
    raise ValueError(f"unknown mutation: {case_id}")


def _synthesize_payload(original: dict[str, Any], paths: dict[str, Path], overrides: dict[str, Any]) -> dict[str, Any]:
    payload = copy.deepcopy(original)
    for key, rel in (
        ("tool", "tools/suboff_accuracy/x137_x126_adversarial_audit.py"),
        ("test", "tools/suboff_accuracy/x137_test_x126_adversarial_audit.py"),
        ("prereg", "docs/suboff_accuracy/X137_prereg.json"),
    ):
        payload["source_files"][rel] = _sha256(paths[key])
    if "REVIEWED_TARGET_COMMIT" in overrides:
        payload["reviewed_target_commit"] = overrides["REVIEWED_TARGET_COMMIT"]
    if "REVIEWED_HEAD" in overrides:
        payload["reviewed_head"] = overrides["REVIEWED_HEAD"]
    return payload


@contextlib.contextmanager
def _candidate_environment(paths: dict[str, Path], overrides: dict[str, Any]):
    original_file = x137.__file__
    original_tools_dir = x137.TOOLS_DIR
    original_prereg = x137.X137_PREREG
    original_verification = x137.X137_VERIFICATION
    original_relative = x137._relative
    original_target_commit = x137.REVIEWED_TARGET_COMMIT
    original_head = x137.REVIEWED_HEAD
    candidate_root = paths["tool"].parent.resolve()
    rel_map = {
        paths["tool"].resolve(): "tools/suboff_accuracy/x137_x126_adversarial_audit.py",
        paths["test"].resolve(): "tools/suboff_accuracy/x137_test_x126_adversarial_audit.py",
        paths["prereg"].resolve(): "docs/suboff_accuracy/X137_prereg.json",
    }

    def mapped_relative(path: Path) -> str:
        resolved = Path(path).resolve()
        if resolved in rel_map:
            return rel_map[resolved]
        if candidate_root in resolved.parents:
            return "docs/suboff_accuracy/" + resolved.name
        return original_relative(path)

    x137.__file__ = str(paths["tool"])
    x137.TOOLS_DIR = paths["tool"].parent
    x137.X137_PREREG = paths["prereg"]
    x137.X137_VERIFICATION = paths["verification"]
    x137._relative = mapped_relative
    if "REVIEWED_TARGET_COMMIT" in overrides:
        x137.REVIEWED_TARGET_COMMIT = overrides["REVIEWED_TARGET_COMMIT"]
    if "REVIEWED_HEAD" in overrides:
        x137.REVIEWED_HEAD = overrides["REVIEWED_HEAD"]
    try:
        yield
    finally:
        x137.__file__ = original_file
        x137.TOOLS_DIR = original_tools_dir
        x137.X137_PREREG = original_prereg
        x137.X137_VERIFICATION = original_verification
        x137._relative = original_relative
        x137.REVIEWED_TARGET_COMMIT = original_target_commit
        x137.REVIEWED_HEAD = original_head


def _target_check(paths: dict[str, Path], payload: dict[str, Any], overrides: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    stream = io.StringIO()
    original_build = x137.build_payload
    try:
        with _candidate_environment(paths, overrides):
            x137.build_payload = lambda: payload
            with contextlib.redirect_stdout(stream):
                accepted, _ = x137.check_evidence(paths["main_json"], paths["main_md"])
        return bool(accepted), json.loads(stream.getvalue())
    except Exception as exc:  # noqa: BLE001
        return False, {"exception": type(exc).__name__, "message": str(exc)[:300]}
    finally:
        x137.build_payload = original_build


def _git(args: list[str]) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=15,
        check=False,
    )


def _git_binding(payload: dict[str, Any]) -> dict[str, Any]:
    target = str(payload["reviewed_target_commit"])
    head = str(payload["reviewed_head"])
    checks: dict[str, bool] = {}
    checks["target_commit_expected"] = target == EXPECTED_TARGET_COMMIT
    checks["reviewed_head_expected"] = head == EXPECTED_REVIEWED_HEAD
    checks["target_commit_exists"] = _git(["cat-file", "-e", target + "^{commit}"]).returncode == 0
    checks["reviewed_head_exists"] = _git(["cat-file", "-e", head + "^{commit}"]).returncode == 0
    checks["target_is_ancestor_of_reviewed_head"] = _git(["merge-base", "--is-ancestor", target, head]).returncode == 0
    checks["reviewed_head_is_ancestor_of_current_head"] = _git(["merge-base", "--is-ancestor", head, "HEAD"]).returncode == 0
    for rel in (
        "tools/suboff_accuracy/x126_x124_adversarial_audit.py",
        "tools/suboff_accuracy/x126_test_x124_adversarial_audit.py",
    ):
        result = _git(["show", f"{target}:{rel}"])
        checks[f"target_source_matches::{rel}"] = (
            result.returncode == 0
            and hashlib.sha256(result.stdout).hexdigest() == payload["source_files"][rel]
        )
    self_tool = _git(["show", f"{head}:tools/suboff_accuracy/x137_x126_adversarial_audit.py"])
    return {
        "reviewed_target_commit": target,
        "reviewed_head": head,
        "checks": checks,
        "all_required_pass": all(checks.values()),
        "reviewed_head_contains_x137_tool": self_tool.returncode == 0,
    }


def strict_check_self_bundle(
    paths: dict[str, Path],
    trusted_payload: dict[str, Any],
    trusted_verification: dict[str, Any],
    trusted_prereg: dict[str, Any],
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    for rel, digest in TRUSTED_X137_SHA256.items():
        if _sha256(REPO_ROOT / rel) != digest:
            errors.append(f"trusted X137 source drift: {rel}")
    for key, rel in (
        ("tool", "tools/suboff_accuracy/x137_x126_adversarial_audit.py"),
        ("test", "tools/suboff_accuracy/x137_test_x126_adversarial_audit.py"),
    ):
        if _sha256(paths[key]) != TRUSTED_X137_SHA256[rel]:
            errors.append(f"{key} source bytes mismatch")
    try:
        stored = _load_json_strict(paths["main_json"])
        if _canonical(stored) != _canonical(trusted_payload):
            errors.append("main JSON mismatch")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"main JSON parse failed: {type(exc).__name__}")
    try:
        if paths["main_md"].read_text(encoding="utf-8") != x137.render_markdown(trusted_payload):
            errors.append("Markdown mismatch")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Markdown read failed: {type(exc).__name__}")
    try:
        verification = _load_json_strict(paths["verification"])
        if _canonical(verification) != _canonical(trusted_verification):
            errors.append("verification artifact mismatch")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"verification parse failed: {type(exc).__name__}")
    try:
        prereg = _load_json_strict(paths["prereg"])
        if _canonical(prereg) != _canonical(trusted_prereg):
            errors.append("preregistration artifact mismatch")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"preregistration parse failed: {type(exc).__name__}")
    for rel, digest in trusted_payload["source_files"].items():
        path = REPO_ROOT / rel
        if not path.exists() or _sha256(path) != digest:
            errors.append(f"source hash mismatch: {rel}")
    for key, rel in (
        ("tool", "tools/suboff_accuracy/x137_x126_adversarial_audit.py"),
        ("test", "tools/suboff_accuracy/x137_test_x126_adversarial_audit.py"),
        ("prereg", "docs/suboff_accuracy/X137_prereg.json"),
    ):
        if _sha256(paths[key]) != trusted_payload["source_files"][rel]:
            errors.append(f"candidate source hash mismatch: {rel}")
    binding = _git_binding(trusted_payload)
    if not binding["all_required_pass"]:
        errors.append("reviewed commit binding mismatch")
    return not errors, errors


def _prepare_candidate(directory: Path, spec: dict[str, Any], trusted_payload: dict[str, Any]) -> tuple[dict[str, Path], dict[str, Any], dict[str, Any]]:
    paths = _copy_bundle(directory)
    if spec["id"] in {"M01", "M02", "M03", "M04", "M05", "M06", "M07", "M08", "M09", "M10", "M11", "M12", "M18"}:
        overrides = _apply_mutation(spec["id"], paths)
        payload = _synthesize_payload(trusted_payload, paths, overrides)
        _write_json(paths["main_json"], payload)
        paths["main_md"].write_text(x137.render_markdown(payload), encoding="utf-8")
    else:
        overrides = {}
        _write_json(paths["main_json"], trusted_payload)
        paths["main_md"].write_text(x137.render_markdown(trusted_payload), encoding="utf-8")
        _apply_mutation(spec["id"], paths)
        payload = copy.deepcopy(trusted_payload)
    return paths, payload, overrides


def _mutation_audit(trusted_payload: dict[str, Any], trusted_verification: dict[str, Any], trusted_prereg: dict[str, Any]) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="x165_mutations_") as root:
        for spec in _mutation_specs():
            paths, payload, overrides = _prepare_candidate(Path(root) / spec["id"], spec, trusted_payload)
            target_accepted, target_output = _target_check(paths, payload, overrides)
            strict_accepted, strict_errors = strict_check_self_bundle(paths, trusted_payload, trusted_verification, trusted_prereg)
            results.append({
                **spec,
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


def _legal_controls(trusted_payload: dict[str, Any], trusted_verification: dict[str, Any], trusted_prereg: dict[str, Any]) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="x165_controls_") as root:
        for control_id in ("L01", "L02", "L03", "L04", "L05", "L06"):
            paths = _copy_bundle(Path(root) / control_id)
            _write_json(paths["main_json"], trusted_payload)
            paths["main_md"].write_text(x137.render_markdown(trusted_payload), encoding="utf-8")
            if control_id == "L02":
                _reformat_json(paths["main_json"])
            elif control_id == "L03":
                _reformat_json(paths["verification"])
            elif control_id == "L04":
                _reformat_json(paths["main_json"], reverse=True)
            elif control_id == "L05":
                _reformat_json(paths["verification"], reverse=True)
            elif control_id == "L06":
                _reformat_json(paths["main_json"], compact=True)
            target_accepted, target_output = _target_check(paths, copy.deepcopy(trusted_payload), {})
            strict_accepted, strict_errors = strict_check_self_bundle(paths, trusted_payload, trusted_verification, trusted_prereg)
            results.append({
                "id": control_id,
                "target_accepted": target_accepted,
                "target_output": target_output,
                "strict_accepted": strict_accepted,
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
            "id": "X165-F1",
            "severity": "high_blocking",
            "title": "X137 accepts preregistration semantic drift when the source hash is refreshed",
            "evidence": {"mutations": [f"M{i:02d}" for i in range(1, 9)]},
            "remediation": "Compare the complete canonical preregistration artifact, not only lane/kind/target.",
        },
        {
            "id": "X165-F2",
            "severity": "high_blocking",
            "title": "X137 accepts tool and test source-hash rebinding",
            "evidence": {"mutations": ["M09", "M10"]},
            "remediation": "Bind candidate tool and test bytes to independently trusted source hashes.",
        },
        {
            "id": "X165-F3",
            "severity": "high_blocking",
            "title": "X137 does not bind reviewed commit metadata to Git objects or target source bytes",
            "evidence": {"mutations": ["M11", "M12"]},
            "remediation": "Verify commit existence, ancestry, and target tool/test bytes with Git.",
        },
        {
            "id": "X165-F4",
            "severity": "medium",
            "title": "Core verification, JSON, Markdown, duplicate-key, and lane controls remain effective",
            "evidence": {"mutations": [f"M{i:02d}" for i in range(13, 19)]},
            "remediation": "Preserve these checks in the replacement self-bundle gate.",
        },
        {
            "id": "X165-F5",
            "severity": "medium",
            "title": "The reviewed head predates the X137 tool and cannot bind the audit itself",
            "evidence": {"git_check": "reviewed_head_contains_x137_tool=false"},
            "remediation": "Use independent source hashes for self-binding; retain reviewed_head only as target ancestry metadata.",
        },
    ]


def build_payload() -> dict[str, Any]:
    trusted_payload = x137.build_payload()
    trusted_verification = _load_json_strict(X137_VERIFICATION)
    trusted_prereg = _load_json_strict(X137_PREREG)
    expected_summary = {
        "n_baseline_runs_reconstructed": 28,
        "n_baseline_fields_compared": 633,
        "n_baseline_evidence_mutations": 14,
        "n_baseline_numeric_probes": 10,
        "n_new_mutations": 32,
        "n_target_false_accepts": 28,
        "n_target_rejections": 4,
        "n_strict_rejections": 32,
        "n_legal_controls": 8,
        "n_legal_control_strict_accepts": 8,
    }
    baseline_summary_ok = _canonical(trusted_payload["summary"]) == _canonical(expected_summary)
    original_paths = {
        "tool": X137_TOOL,
        "test": X137_TEST,
        "main_json": X137_JSON,
        "main_md": X137_MD,
        "verification": X137_VERIFICATION,
        "prereg": X137_PREREG,
    }
    original_target_accepted, original_target_output = _target_check(original_paths, copy.deepcopy(trusted_payload), {})
    original_strict_accepted, original_strict_errors = strict_check_self_bundle(
        original_paths, trusted_payload, trusted_verification, trusted_prereg
    )
    binding = _git_binding(trusted_payload)
    mutations = _mutation_audit(trusted_payload, trusted_verification, trusted_prereg)
    controls = _legal_controls(trusted_payload, trusted_verification, trusted_prereg)
    source_hashes_ok = all(_sha256(REPO_ROOT / rel) == digest for rel, digest in TRUSTED_X137_SHA256.items())
    baseline_pass = (
        baseline_summary_ok
        and original_target_accepted
        and original_strict_accepted
        and source_hashes_ok
        and binding["all_required_pass"]
    )
    summary = {
        "n_baseline_runs_reconstructed": trusted_payload["summary"]["n_baseline_runs_reconstructed"],
        "n_baseline_fields_compared": trusted_payload["summary"]["n_baseline_fields_compared"],
        "n_baseline_evidence_mutations": trusted_payload["summary"]["n_baseline_evidence_mutations"],
        "n_baseline_numeric_probes": trusted_payload["summary"]["n_baseline_numeric_probes"],
        "n_baseline_strict_rejections": trusted_payload["summary"]["n_strict_rejections"],
        "n_baseline_legal_controls": trusted_payload["summary"]["n_legal_controls"],
        "n_new_mutations": mutations["n_predeclared"],
        "n_target_false_accepts": mutations["n_target_false_accepts"],
        "n_target_rejections": mutations["n_target_rejections"],
        "n_strict_rejections": mutations["n_strict_rejections"],
        "n_legal_controls": controls["n_predeclared"],
        "n_legal_control_target_accepts": controls["n_target_accepts"],
        "n_legal_control_strict_accepts": controls["n_strict_accepts"],
        "n_trusted_source_hashes": len(TRUSTED_X137_SHA256),
    }
    target_gate_pass = mutations["n_target_false_accepts"] == 0
    strict_gate_pass = (
        baseline_pass
        and mutations["n_strict_rejections"] == mutations["n_predeclared"]
        and controls["n_target_accepts"] == controls["n_predeclared"]
        and controls["n_strict_accepts"] == controls["n_predeclared"]
    )
    source_files: dict[str, str] = {}
    for path in [X137_TOOL, X137_TEST, X137_PREREG, X137_VERIFICATION, X137_JSON, X137_MD, Path(__file__), TOOLS_DIR / "x165_test_x137_self_gate_audit.py", X165_PREREG]:
        if path.exists():
            source_files[_relative(path)] = _sha256(path)
    return {
        "schema": SCHEMA,
        "target": "X137",
        "reviewed_target_commit": trusted_payload["reviewed_target_commit"],
        "reviewed_head": trusted_payload["reviewed_head"],
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_C_T_claim": False,
            "target_checker_isolation": "X137.build_payload frozen to the deterministic candidate payload while check_evidence validation logic was mutated",
        },
        "summary": summary,
        "baseline_reproduction": {
            "x137_summary": trusted_payload["summary"],
            "expected_summary": expected_summary,
            "summary_matches_expected": baseline_summary_ok,
            "original_target_accepted": original_target_accepted,
            "original_target_output": original_target_output,
            "original_strict_accepted": original_strict_accepted,
            "original_strict_errors": original_strict_errors,
            "trusted_source_hashes_match": source_hashes_ok,
            "git_binding": binding,
        },
        "mutation_audit": mutations,
        "legal_controls": controls,
        "findings": _findings(),
        "source_files": dict(sorted(source_files.items())),
        "independence_limitations": [
            "The same executor performed the review; no second model or human repeated it.",
            "The X137 baseline is replayed, but the frozen X59 statistical gate is not reimplemented.",
            "Candidate payloads are synthesized from the deterministic trusted payload; one-to-one real-builder equivalence is regression-tested.",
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
        "disposition": "request_changes_to_X137_self_evidence_gate",
        "target_gate_pass": target_gate_pass,
        "strict_gate_pass": strict_gate_pass,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X165 — adversarial audit of the X137 self-evidence gate",
        "",
        "## Result",
        "",
        f"- X137 baseline replayed: **{summary['n_baseline_runs_reconstructed']}/28** run units, "
        f"**{summary['n_baseline_fields_compared']}** fields, "
        f"**{summary['n_baseline_strict_rejections']}/32** strict rejections, "
        f"**{summary['n_baseline_legal_controls']}/8** legal controls.",
        f"- New predeclared mutations: X137 false accepts **{summary['n_target_false_accepts']}/{summary['n_new_mutations']}**; "
        f"X165 strict rejections **{summary['n_strict_rejections']}/{summary['n_new_mutations']}**.",
        f"- Legal controls: X137 accepts **{summary['n_legal_control_target_accepts']}/{summary['n_legal_controls']}**; "
        f"X165 strict accepts **{summary['n_legal_control_strict_accepts']}/{summary['n_legal_controls']}**.",
        "",
        "## Severity-ranked findings",
        "",
    ]
    for finding in payload["findings"]:
        lines.append(f"### {finding['id']} — {finding['severity']} — {finding['title']}")
        lines.append("")
        evidence = finding["evidence"]
        if "mutations" in evidence:
            lines.append(f"Evidence mutations: `{', '.join(evidence['mutations'])}`.")
        else:
            lines.append(f"Evidence: `{evidence['git_check']}`.")
        lines.append("")
        lines.append(f"Remediation: {finding['remediation']}")
        lines.append("")
    lines.extend([
        "## Mutation table",
        "",
        "| id | class | X137 accepted | X165 accepted | description |",
        "|---|---|---:|---:|---|",
    ])
    for row in payload["mutation_audit"]["cases"]:
        lines.append(
            f"| {row['id']} | {row['class']} | {row['target_accepted']} | {row['strict_accepted']} | {row['description']} |"
        )
    lines.extend([
        "",
        "## Interpretation and limits",
        "",
        "The X137 numerical conclusions remain reproduced. The defects are latent self-evidence "
        "failures: preregistration semantics, tool/test bytes, or reviewed-commit metadata can "
        "be changed together with the recorded source hash and still pass X137 check_evidence. "
        "The strict gate binds complete canonical artifacts, exact source bytes, and Git objects.",
        "",
        "No solver step, remote job, grid-convergence study, or experimental accuracy comparison "
        "was performed. The audit does not establish that any existing archived datum was fabricated.",
        "",
        "## Disposition",
        "",
        "**REQUEST_CHANGES** to the X137 self-evidence gate before it is used as a production "
        "evidence validator. Status: **待独立复核**.",
        "",
    ])
    return "\n".join(lines)


def write_evidence(payload: dict[str, Any], out: Path = DEFAULT_OUT, md_out: Path = DEFAULT_MD) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_out.write_text(render_markdown(payload), encoding="utf-8")


def _expected_verification(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": "suboff-accuracy-x165-verification/v1",
        "summary": payload["summary"],
        "pytest": {
            "command": "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x165_test_x137_self_gate_audit.py",
            "exit_code": 0,
            "passed": EXPECTED_PYTEST_PASSED,
            "failed": 0,
            "skipped": 0,
        },
        "site_gate": {
            "invocation": "site_gate.scan_strict(file_text)",
            "results": {_relative(path): [] for path in X165_FILES},
        },
        "tool_check": {
            "command": "python3 tools/suboff_accuracy/x165_x137_self_gate_audit.py --check",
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
    json_ok = _canonical(stored) == _canonical(payload)
    markdown_ok = md_out.read_text(encoding="utf-8") == render_markdown(payload)
    verification_errors: list[str] = []
    try:
        verification = _load_json_strict(X165_VERIFICATION)
        if _canonical(verification) != _canonical(_expected_verification(payload)):
            verification_errors.append("X165 verification artifact mismatch")
    except Exception as exc:  # noqa: BLE001
        verification_errors.append(f"X165 verification parse failed: {type(exc).__name__}")
    prereg = _load_json_strict(X165_PREREG)
    prereg_ok = (
        _sha256(X165_PREREG) == TRUSTED_X165_PREREG_SHA256
        and prereg.get("lane") == "X165"
        and prereg.get("kind") == "audit"
        and prereg.get("target") == "X137"
    )
    source_hash_errors: list[str] = []
    for rel, digest in payload["source_files"].items():
        path = REPO_ROOT / rel
        if not path.exists() or _sha256(path) != digest:
            source_hash_errors.append(rel)
    evidence_match = json_ok and markdown_ok and not verification_errors and prereg_ok and not source_hash_errors
    result = {
        "json_match": json_ok,
        "markdown_match": markdown_ok,
        "verification_errors": verification_errors,
        "prereg_contract_ok": prereg_ok,
        "source_hash_errors": source_hash_errors,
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
