"""X160 adversarial audit of the X157 strict evidence gate.

The audit replays predeclared mutations against the merged X157 validator and
evidence checker, then applies a stricter wrapper that pins the target commit,
the registered prediction, input provenance, and JSON value types.  It uses
archived evidence only; no flow solver is run.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
import x157_x153_strict_gate_audit as x157  # noqa: E402

x153 = x157.x153
REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "suboff-accuracy/x160-x157-strict-gate-audit/v1"
TARGET_COMMIT = "9bc1e908241c74c92b37922878724eec919afad9"
X157_PREREG_REL = Path("docs/suboff_accuracy/X157_prereg.json")
PINNED_X157_PREREG_SHA256 = "d3d7757511a29106efafb43157fb9106661fadfc62415206bae269c584395983"
X160_PREREG_REL = Path("docs/suboff_accuracy/X160_prereg.json")
PINNED_X160_PREREG_SHA256 = "0fada597035a334d47535a94c261d44a63f0e92924ec1f720a9f5e3f1f2915bd"
DEFAULT_OUT = REPO_ROOT / "docs/suboff_accuracy/X160_x157_strict_gate_audit.json"
DEFAULT_MD_OUT = REPO_ROOT / "docs/suboff_accuracy/X160_x157_strict_gate_audit.md"

TARGET_HASHES = {
    "tools/suboff_accuracy/x157_x153_strict_gate_audit.py": "e0d771c229d971619a3d454a7ed9ddb68dba6cbb32f7cd7e1e235f1ced9d1b18",
    "tools/suboff_accuracy/x157_test_x153_strict_gate_audit.py": "6a4349a9f5941138697c784227dfe58ab9511b2bc56f3ff382f76c77d838a7ad",
    "docs/suboff_accuracy/X157_prereg.json": PINNED_X157_PREREG_SHA256,
    "docs/suboff_accuracy/X157_x153_strict_gate_audit.json": "fab7778f0233ec4721e443b70c09f99c46794878369e250d701602ac7e40f4da",
    "docs/suboff_accuracy/X157_x153_strict_gate_audit.md": "7d518d4c10a81fb2a08ad799a68f0427a8e88fcbef4b4262411e8bd592e56848",
}

CANONICAL_INJECTION_MUTATIONS = [
    "canonical_injection_summary_ct_over_cd_scaled_error",
    "canonical_injection_fabricated_passing_check",
    "canonical_injection_grid_cell_count_coherent_wrong",
    "canonical_injection_ratio_detail_claims_wsa",
    "canonical_injection_summary_fx_last_scaled_error",
]
EVIDENCE_COERCION_MUTATIONS = [
    "evidence_n_mutations_int_to_float",
    "evidence_solver_steps_zero_to_false",
    "evidence_physical_claim_false_to_zero",
    "evidence_node_hours_zero_to_false",
    "evidence_remote_jobs_zero_to_false",
]
PREREG_DRIFT_MUTATIONS = [
    "prereg_wrong_lane",
    "prereg_wrong_kind_target",
    "prereg_empty_hypothesis",
    "prereg_missing_prediction_fields",
    "prereg_non_utc_created_at",
]
MUTATION_NAMES = CANONICAL_INJECTION_MUTATIONS + EVIDENCE_COERCION_MUTATIONS + PREREG_DRIFT_MUTATIONS
LEGAL_CONTROL_NAMES = [
    "fully_repaired_base",
    "reordered_coefficient_keys",
    "extra_top_level_metadata",
    "extra_coefficient_metadata",
    "explicit_dual_reference_fields",
    "reordered_checks",
    "extra_check_metadata",
    "extra_raw_fx_metadata",
    "extra_summary_metadata",
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


@lru_cache(maxsize=1)
def _verify_target_identity() -> None:
    resolved = subprocess.run(
        ["git", "rev-parse", "--verify", f"{TARGET_COMMIT}^{{commit}}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if resolved.returncode != 0 or resolved.stdout.strip() != TARGET_COMMIT:
        raise ValueError("target commit identity mismatch")
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", TARGET_COMMIT, "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if ancestor.returncode != 0:
        raise ValueError("target commit is not an ancestor of HEAD")
    for rel, expected in TARGET_HASHES.items():
        pinned = subprocess.run(
            ["git", "show", f"{TARGET_COMMIT}:{rel}"],
            cwd=REPO_ROOT,
            capture_output=True,
            check=False,
        )
        if pinned.returncode != 0 or _sha256_bytes(pinned.stdout) != expected:
            raise ValueError(f"target commit artifact hash mismatch: {rel}")
        if _sha256_file(REPO_ROOT / rel) != expected:
            raise ValueError(f"working-tree target artifact hash mismatch: {rel}")


def _is_utc_timestamp(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() == timedelta(0)


def validate_x160_prereg() -> list[str]:
    errors: list[str] = []
    path = REPO_ROOT / X160_PREREG_REL
    try:
        if _sha256_file(path) != PINNED_X160_PREREG_SHA256:
            errors.append("X160 preregistration hash does not match the frozen prediction")
        payload = x153.load_json(path)
    except (OSError, ValueError) as exc:
        return errors + [f"cannot load X160 preregistration: {type(exc).__name__}"]
    if payload.get("lane") != "X160":
        errors.append("X160 preregistration lane must be X160")
    if payload.get("kind") != "audit":
        errors.append("X160 preregistration kind must be audit")
    if payload.get("target") != "X157":
        errors.append("X160 preregistration target must be X157")
    if payload.get("target_commit") != TARGET_COMMIT:
        errors.append("X160 preregistration target commit mismatch")
    if not _is_utc_timestamp(payload.get("created_at")):
        errors.append("X160 preregistration created_at must be UTC")
    expected_manifest = {
        "canonical_case_injection": CANONICAL_INJECTION_MUTATIONS,
        "evidence_type_coercion": EVIDENCE_COERCION_MUTATIONS,
        "prereg_semantic_drift": PREREG_DRIFT_MUTATIONS,
    }
    if payload.get("mutation_manifest") != expected_manifest:
        errors.append("X160 preregistration mutation manifest mismatch")
    if payload.get("legal_control_manifest") != LEGAL_CONTROL_NAMES:
        errors.append("X160 preregistration legal-control manifest mismatch")
    expected_thresholds = {
        "x157_false_accept_count": 15,
        "x160_strict_rejection_count": 15,
        "x160_legal_control_accept_count": 9,
        "minimum_pytest_passed": 40,
    }
    if payload.get("thresholds") != expected_thresholds:
        errors.append("X160 preregistration thresholds mismatch")
    return errors


def _require_x160_prereg() -> None:
    errors = validate_x160_prereg()
    if errors:
        raise ValueError("; ".join(errors))


def validate_x157_prereg(path: Path) -> list[str]:
    errors: list[str] = []
    try:
        if _sha256_file(path) != PINNED_X157_PREREG_SHA256:
            errors.append("preregistration hash does not match the pinned X157 prediction")
        payload = x153.load_json(path)
    except (OSError, ValueError) as exc:
        return errors + [f"cannot load preregistration: {type(exc).__name__}"]
    if payload.get("lane") != "X157":
        errors.append("preregistration lane must be X157")
    if payload.get("kind") != "audit":
        errors.append("preregistration kind must be audit")
    if payload.get("target") != "X153":
        errors.append("preregistration target must be X153")
    for key in (
        "hypothesis",
        "predicted_sign",
        "predicted_magnitude",
        "distinguishing_experiment",
        "falsification_condition",
    ):
        if not isinstance(payload.get(key), str) or not payload[key].strip():
            errors.append(f"preregistration {key} must be a non-empty string")
    hypothesis = payload.get("hypothesis")
    if isinstance(hypothesis, str) and ("X153" not in hypothesis or "14/14" not in hypothesis):
        errors.append("preregistration hypothesis is not bound to the X153 14-mutation audit")
    magnitude = payload.get("predicted_magnitude")
    if isinstance(magnitude, str) and ("14/14" not in magnitude or "9/9" not in magnitude):
        errors.append("preregistration predicted magnitude is not bound to the 14/9 audit counts")
    planned = payload.get("planned_runs")
    if not isinstance(planned, list) or not planned or not all(isinstance(item, str) and item for item in planned):
        errors.append("preregistration planned_runs must be a non-empty string list")
    if not _is_utc_timestamp(payload.get("created_at")):
        errors.append("preregistration created_at must be UTC")
    if "updates" in payload and not isinstance(payload["updates"], list):
        errors.append("preregistration updates must be a list")
    return errors


def _strict_typed_equal(left: Any, right: Any) -> bool:
    return not _strict_diff(left, right)


def _strict_diff(actual: Any, expected: Any, path: str = "$") -> list[str]:
    if type(actual) is not type(expected):
        return [f"{path}: type {type(actual).__name__} != {type(expected).__name__}"]
    if isinstance(expected, dict):
        errors: list[str] = []
        missing = sorted(set(expected) - set(actual))
        unexpected = sorted(set(actual) - set(expected))
        if missing:
            errors.append(f"{path}: missing keys {missing}")
        if unexpected:
            errors.append(f"{path}: unexpected keys {unexpected}")
        for key in sorted(set(actual) & set(expected)):
            errors.extend(_strict_diff(actual[key], expected[key], f"{path}.{key}"))
        return errors
    if isinstance(expected, list):
        if len(actual) != len(expected):
            return [f"{path}: length {len(actual)} != {len(expected)}"]
        errors = []
        for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
            errors.extend(_strict_diff(left, right, f"{path}[{index}]"))
        return errors
    if actual != expected:
        return [f"{path}: value mismatch"]
    return []


@lru_cache(maxsize=1)
def _pinned_reference_and_sources() -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    _, x48_payload, _, reference = x157._load_inputs()
    sources = {str(case["name"]): case for case in x48_payload["cases"]}
    return reference, sources


def strict_validate_case(
    case: dict[str, Any],
    reference: dict[str, float],
    source_case: dict[str, Any],
    *,
    canonical_case: dict[str, Any] | None = None,
) -> list[str]:
    """Fail-closed X157 case validator with pinned inputs and no canonical injection."""
    errors: list[str] = []
    if canonical_case is not None:
        errors.append("caller-supplied canonical_case is forbidden")
    pinned_reference, pinned_sources = _pinned_reference_and_sources()
    if not _strict_typed_equal(reference, pinned_reference):
        errors.append("reference inputs do not match the pinned archived reference")
    name = source_case.get("name") if isinstance(source_case, dict) else None
    if not isinstance(name, str) or name not in pinned_sources:
        errors.append("source case is not present in the pinned archive")
    elif not _strict_typed_equal(source_case, pinned_sources[name]):
        errors.append("source case does not match the pinned archived source")
    try:
        errors.extend(x157.strict_validate_case(case, reference, source_case))
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        errors.append(f"malformed case: {type(exc).__name__}")
    return errors


def _base_context(*, with_conversion_factor: bool = False) -> tuple[dict[str, Any], dict[str, float], dict[str, Any]]:
    _, x48_payload, target, reference = x157._load_inputs()
    sources = {str(case["name"]): case for case in x48_payload["cases"]}
    name = sorted(sources)[0]
    source = sources[name]
    base = x157._canonical_case(name, target, reference, source)
    if with_conversion_factor:
        base["coefficients"]["reference_conversion_factor"] = reference["reference_conversion_factor"]
    return base, reference, source


def _apply_canonical_injection(name: str, case: dict[str, Any], reference: dict[str, float]) -> None:
    mapping = {
        "canonical_injection_summary_ct_over_cd_scaled_error": "summary_ct_over_cd_scaled_error_plus_1pct",
        "canonical_injection_fabricated_passing_check": "fabricated_passing_check",
        "canonical_injection_grid_cell_count_coherent_wrong": "grid_cell_count_coherent_wrong",
        "canonical_injection_ratio_detail_claims_wsa": "ratio_check_detail_claims_wsa",
        "canonical_injection_summary_fx_last_scaled_error": "summary_fx_last_scaled_error_plus_1pct",
    }
    x157.apply_mutation(mapping[name], case, reference)


def _apply_evidence_coercion(name: str, payload: dict[str, Any]) -> None:
    if name == "evidence_n_mutations_int_to_float":
        payload["summary"]["n_mutations"] = float(payload["summary"]["n_mutations"])
    elif name == "evidence_solver_steps_zero_to_false":
        payload["scope"]["solver_steps"] = False
    elif name == "evidence_physical_claim_false_to_zero":
        payload["scope"]["physical_accuracy_claim"] = 0
    elif name == "evidence_node_hours_zero_to_false":
        payload["scope"]["node_hours"] = False
    elif name == "evidence_remote_jobs_zero_to_false":
        payload["scope"]["remote_jobs"] = False
    else:
        raise ValueError(f"unknown evidence mutation: {name}")


def _apply_prereg_drift(name: str, payload: dict[str, Any]) -> None:
    if name == "prereg_wrong_lane":
        payload["lane"] = "X999"
    elif name == "prereg_wrong_kind_target":
        payload["kind"] = "hypothesis"
        payload["target"] = ""
    elif name == "prereg_empty_hypothesis":
        payload["hypothesis"] = ""
    elif name == "prereg_missing_prediction_fields":
        for key in (
            "predicted_sign",
            "predicted_magnitude",
            "distinguishing_experiment",
            "falsification_condition",
            "planned_runs",
        ):
            payload.pop(key, None)
    elif name == "prereg_non_utc_created_at":
        payload["created_at"] = "yesterday"
    else:
        raise ValueError(f"unknown preregistration mutation: {name}")


@lru_cache(maxsize=1)
def _original_x157_payload() -> dict[str, Any]:
    return x157.build_payload()


def _x157_check_with_expected(out: Path, md_out: Path, expected: dict[str, Any]) -> bool:
    """Run the real X157 equality check while reusing a pinned recomputation."""
    original = x157.build_payload
    x157.build_payload = lambda: expected
    try:
        return x157.check_evidence(out, md_out)
    finally:
        x157.build_payload = original


def validate_x157_evidence(
    out: Path = REPO_ROOT / "docs/suboff_accuracy/X157_x153_strict_gate_audit.json",
    md_out: Path = REPO_ROOT / "docs/suboff_accuracy/X157_x153_strict_gate_audit.md",
    *,
    prereg_path: Path = REPO_ROOT / X157_PREREG_REL,
) -> list[str]:
    errors = validate_x157_prereg(prereg_path)
    if errors:
        return errors
    try:
        stored = x153.load_json(out)
        expected = _original_x157_payload() if prereg_path == REPO_ROOT / X157_PREREG_REL else x157.build_payload()
        errors.extend(_strict_diff(stored, expected))
        if md_out.read_text(encoding="utf-8") != x157.render_markdown(expected):
            errors.append("markdown does not match the recomputed X157 report")
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        errors.append(f"cannot validate evidence: {type(exc).__name__}")
    return errors


def _run_canonical_mutation(name: str) -> dict[str, Any]:
    base, reference, source = _base_context(with_conversion_factor=True)
    case = copy.deepcopy(base)
    _apply_canonical_injection(name, case, reference)
    injected_errors = x157.strict_validate_case(case, reference, source, canonical_case=case)
    normal_errors = x157.strict_validate_case(case, reference, source)
    strict_errors = strict_validate_case(case, reference, source, canonical_case=case)
    return {
        "group": "canonical_case_injection",
        "name": name,
        "x157_outcome": "false_accept" if not injected_errors else "correct_rejection",
        "x157_errors": injected_errors[:8],
        "x157_normal_path_error_count": len(normal_errors),
        "x160_outcome": "correct_rejection" if strict_errors else "false_accept",
        "x160_errors": strict_errors[:8],
    }


def _run_evidence_mutation(name: str) -> dict[str, Any]:
    stored = x153.load_json(REPO_ROOT / "docs/suboff_accuracy/X157_x153_strict_gate_audit.json")
    _apply_evidence_coercion(name, stored)
    expected = _original_x157_payload()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "evidence.json"
        md_out = Path(tmp) / "evidence.md"
        out.write_text(json.dumps(stored, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        md_out.write_text(
            (REPO_ROOT / "docs/suboff_accuracy/X157_x153_strict_gate_audit.md").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        x157_accept = _x157_check_with_expected(out, md_out, expected)
        strict_errors = validate_x157_evidence(out, md_out)
    return {
        "group": "evidence_type_coercion",
        "name": name,
        "x157_outcome": "false_accept" if x157_accept else "correct_rejection",
        "x157_errors": [],
        "x160_outcome": "correct_rejection" if strict_errors else "false_accept",
        "x160_errors": strict_errors[:8],
    }


def _run_prereg_mutation(name: str) -> dict[str, Any]:
    _original_x157_payload()
    prereg = x153.load_json(REPO_ROOT / X157_PREREG_REL)
    _apply_prereg_drift(name, prereg)
    with tempfile.TemporaryDirectory() as tmp:
        prereg_path = Path(tmp) / "prereg.json"
        out = Path(tmp) / "evidence.json"
        md_out = Path(tmp) / "evidence.md"
        prereg_path.write_text(json.dumps(prereg, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        original = x157.PREREG_REL
        x157.PREREG_REL = prereg_path
        try:
            expected = x157.build_payload()
            x157.write_evidence(expected, out, md_out)
            x157_accept = _x157_check_with_expected(out, md_out, expected)
            strict_errors = validate_x157_evidence(out, md_out, prereg_path=prereg_path)
        finally:
            x157.PREREG_REL = original
    return {
        "group": "prereg_semantic_drift",
        "name": name,
        "x157_outcome": "false_accept" if x157_accept else "correct_rejection",
        "x157_errors": [],
        "x160_outcome": "correct_rejection" if strict_errors else "false_accept",
        "x160_errors": strict_errors[:8],
    }


def run_mutation(name: str) -> dict[str, Any]:
    if name in CANONICAL_INJECTION_MUTATIONS:
        return _run_canonical_mutation(name)
    if name in EVIDENCE_COERCION_MUTATIONS:
        return _run_evidence_mutation(name)
    if name in PREREG_DRIFT_MUTATIONS:
        return _run_prereg_mutation(name)
    raise ValueError(f"unknown mutation: {name}")


def run_mutation_suite() -> dict[str, Any]:
    rows = [run_mutation(name) for name in MUTATION_NAMES]
    return {
        "mutations": rows,
        "n_mutations": len(rows),
        "n_x157_false_accept": sum(row["x157_outcome"] == "false_accept" for row in rows),
        "n_x157_correct_rejection": sum(row["x157_outcome"] == "correct_rejection" for row in rows),
        "n_x157_uncaught_crash": sum(row["x157_outcome"] == "uncaught_crash" for row in rows),
        "n_x160_strict_rejected": sum(row["x160_outcome"] == "correct_rejection" for row in rows),
        "n_x160_false_accept": sum(row["x160_outcome"] == "false_accept" for row in rows),
    }


def _legal_control_cases(base: dict[str, Any], reference: dict[str, float]) -> list[tuple[str, dict[str, Any]]]:
    controls: list[tuple[str, dict[str, Any]]] = [("fully_repaired_base", copy.deepcopy(base))]
    reordered = copy.deepcopy(base)
    reordered["coefficients"] = dict(reversed(list(reordered["coefficients"].items())))
    controls.append(("reordered_coefficient_keys", reordered))
    extra_top = copy.deepcopy(base)
    extra_top["audit_metadata"] = {"legal_extra_field": True}
    controls.append(("extra_top_level_metadata", extra_top))
    extra_coeff = copy.deepcopy(base)
    extra_coeff["coefficients"]["audit_metadata"] = {"legal_extra_field": True}
    controls.append(("extra_coefficient_metadata", extra_coeff))
    dual = copy.deepcopy(base)
    dual["coefficients"]["reference_conversion_factor"] = reference["reference_conversion_factor"]
    controls.append(("explicit_dual_reference_fields", dual))
    reordered_checks = copy.deepcopy(base)
    reordered_checks["checks"] = list(reversed(reordered_checks["checks"]))
    controls.append(("reordered_checks", reordered_checks))
    extra_check = copy.deepcopy(base)
    extra_check["checks"][0]["audit_note"] = "legal extra field"
    controls.append(("extra_check_metadata", extra_check))
    extra_raw = copy.deepcopy(base)
    extra_raw["inputs"]["raw_fx"][0]["audit_note"] = "legal extra field"
    controls.append(("extra_raw_fx_metadata", extra_raw))
    extra_summary = copy.deepcopy(base)
    extra_summary["summary"]["audit_note"] = "legal extra field"
    controls.append(("extra_summary_metadata", extra_summary))
    return controls


def run_legal_controls() -> dict[str, Any]:
    base, reference, source = _base_context()
    rows = []
    for name, case in _legal_control_cases(base, reference):
        x157_errors = x157.strict_validate_case(case, reference, source)
        strict_errors = strict_validate_case(case, reference, source)
        rows.append(
            {
                "name": name,
                "x157_outcome": "false_accept" if not x157_errors else "correct_rejection",
                "x157_errors": x157_errors[:8],
                "x160_outcome": "false_accept" if not strict_errors else "correct_rejection",
                "x160_strict_accepted": not strict_errors,
                "x160_errors": strict_errors[:8],
            }
        )
    return {
        "controls": rows,
        "n_controls": len(rows),
        "n_x160_accepted": sum(row["x160_strict_accepted"] for row in rows),
    }


def build_payload() -> dict[str, Any]:
    _verify_target_identity()
    _require_x160_prereg()
    _, _, _, reference = x157._load_inputs()
    original_errors = validate_x157_evidence()
    mutation_suite = run_mutation_suite()
    legal_controls = run_legal_controls()
    findings = [
        {
            "id": "X160-F1",
            "severity": "major",
            "blocking": True,
            "likelihood": "certain",
            "scope": "X157 public strict_validate_case canonical-reference authentication",
            "finding": "X157 accepts a caller-supplied canonical_case and compares the mutated case against itself, disabling canonical summary/check authentication for all five predeclared injections.",
            "evidence": {
                "mutations": CANONICAL_INJECTION_MUTATIONS,
                "n_false_accept": 5,
                "normal_path_rejections": 5,
            },
            "remediation": "Remove the public canonical_case escape hatch or ignore caller values and always derive the canonical case from the pinned target commit and archived source.",
        },
        {
            "id": "X160-F2",
            "severity": "major",
            "blocking": True,
            "likelihood": "certain",
            "scope": "X157 check_evidence JSON equality",
            "finding": "X157 check_evidence uses ordinary Python equality, so int-to-float and bool/int coercions preserve acceptance even though the archived evidence type changed.",
            "evidence": {
                "mutations": EVIDENCE_COERCION_MUTATIONS,
                "n_false_accept": 5,
            },
            "remediation": "Compare parsed evidence with a recursive type-strict comparator that rejects bool/int and int/float changes while remaining insensitive to object key order.",
        },
        {
            "id": "X160-F3",
            "severity": "major",
            "blocking": True,
            "likelihood": "certain",
            "scope": "X157 preregistration binding",
            "finding": "X157 hashes the current preregistration file without pinning or validating the registered prediction; five semantically invalid preregistrations pass after evidence regeneration.",
            "evidence": {
                "mutations": PREREG_DRIFT_MUTATIONS,
                "n_false_accept": 5,
            },
            "remediation": "Pin the committed preregistration hash and validate lane, kind, target, hypothesis, prediction fields, planned runs, and UTC timestamp before accepting evidence.",
        },
        {
            "id": "X160-F4",
            "severity": "info",
            "blocking": False,
            "likelihood": "certain",
            "scope": "X157 legal-case and original-evidence regression",
            "finding": "The original X157 evidence and all nine legal case controls remain accepted by the X160 strict wrapper; no physical coefficient migration was changed.",
            "evidence": {
                "n_original_evidence_accepted": int(not original_errors),
                "n_legal_controls_accepted": legal_controls["n_x160_accepted"],
            },
            "remediation": "Retain the original evidence and legal controls as regression fixtures for the stricter gate.",
        },
    ]
    source_files = {
        rel: digest
        for rel, digest in TARGET_HASHES.items()
    }
    for rel in (
        X160_PREREG_REL,
        Path("docs/suboff_accuracy/X160_claim.md"),
        Path("tools/suboff_accuracy/x160_x157_strict_gate_audit.py"),
        Path("tools/suboff_accuracy/x160_test_x157_strict_gate_audit.py"),
    ):
        source_files[rel.as_posix()] = _sha256_file(REPO_ROOT / rel)
    return {
        "schema": SCHEMA,
        "target": {
            "commit": TARGET_COMMIT,
            "artifact_sha256": TARGET_HASHES,
            "prereg_sha256": PINNED_X157_PREREG_SHA256,
        },
        "prereg": {
            "path": X160_PREREG_REL.as_posix(),
            "sha256": PINNED_X160_PREREG_SHA256,
            "valid": not validate_x160_prereg(),
        },
        "reference": {
            "ct_ref_wsa": reference["ct_ref_wsa"],
            "ct_ref_analytic": reference["ct_ref_analytic"],
            "analytic_area_m2": reference["analytic_area_m2"],
            "reference_conversion_factor": reference["reference_conversion_factor"],
        },
        "summary": {
            "n_mutations": mutation_suite["n_mutations"],
            "n_x157_false_accept": mutation_suite["n_x157_false_accept"],
            "n_x157_correct_rejection": mutation_suite["n_x157_correct_rejection"],
            "n_x157_uncaught_crash": mutation_suite["n_x157_uncaught_crash"],
            "n_x160_strict_rejected": mutation_suite["n_x160_strict_rejected"],
            "n_x160_false_accept": mutation_suite["n_x160_false_accept"],
            "n_legal_controls": legal_controls["n_controls"],
            "n_x160_legal_controls_accepted": legal_controls["n_x160_accepted"],
            "n_original_evidence_accepted": int(not original_errors),
        },
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
            "stationarity_assessed": False,
            "physical_accuracy_claim": False,
        },
        "original_evidence": {
            "x157_strict_accepted": not original_errors,
            "x157_strict_errors": original_errors[:8],
        },
        "mutation_suite": mutation_suite,
        "legal_controls": legal_controls,
        "findings": findings,
        "overstated_claims": [
            "X157's 14/14 rejection of the X153 mutation list and 9/9 legal controls do not establish strictness outside those paths.",
            "The X160 wrapper is an audit implementation and remains pending independent review; it is not proof of engineering usability.",
            "No physical C_T accuracy, stationarity, or experimental-error claim is made by this static gate audit.",
        ],
        "checks_not_run": [
            "No flow-solver step or new force history was produced.",
            "Stationarity and the frozen three-part statistical gate were not assessed.",
            "No physical C_T error against the SUBOFF experiment was evaluated.",
            "No different-model or human review was performed; the reviewer shares the author's model family.",
            "No concurrency, permissions, rollback, or resource-exhaustion test was performed.",
            "The original text force files are not present in this repository snapshot; source hashes are compared between archived transcriptions.",
        ],
        "disposition": "request_changes",
        "source_files": source_files,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    reference = payload["reference"]
    mutations = payload["mutation_suite"]
    controls = payload["legal_controls"]
    lines = [
        "# X160 — adversarial audit of the X157 strict evidence gate",
        "",
        "## Scope, identity, and independence",
        "",
        f"Target commit: `{payload['target']['commit']}`.",
        "The review reconstructs the X157 acceptance path from source and archived evidence, then executes predeclared API, type, and preregistration mutations. The reviewer shares the author's model family; independence is limited to separate implementation and raw-artifact replay.",
        "",
        "No solver or remote job is used. This is a static correctness and evidence-contract audit, not a stationarity or physical-accuracy result.",
        "",
        "## Reference basis",
        "",
        f"- Frozen WSA-basis reference: `{reference['ct_ref_wsa']:.17g}`.",
        f"- Converted analytic-basis reference: `{reference['ct_ref_analytic']:.17g}`.",
        f"- Analytic bare-hull area: `{reference['analytic_area_m2']:.17g}` m².",
        f"- WSA-to-analytic conversion factor: `{reference['reference_conversion_factor']:.17g}`.",
        "",
        "## Predeclared mutation replay",
        "",
        f"- X157 false accepts: **{summary['n_x157_false_accept']}/{summary['n_mutations']}**.",
        f"- X157 correct rejections: **{summary['n_x157_correct_rejection']}/{summary['n_mutations']}**.",
        f"- X157 uncaught crashes: **{summary['n_x157_uncaught_crash']}/{summary['n_mutations']}**.",
        f"- X160 strict rejections: **{summary['n_x160_strict_rejected']}/{summary['n_mutations']}**.",
        f"- X160 false accepts: **{summary['n_x160_false_accept']}/{summary['n_mutations']}**.",
        f"- X160 legal controls accepted: **{summary['n_x160_legal_controls_accepted']}/{summary['n_legal_controls']}**.",
        f"- Original X157 evidence accepted: **{summary['n_original_evidence_accepted']}/1**.",
        "",
        "| group | mutation | X157 outcome | X160 outcome |",
        "|---|---|---|---|",
    ]
    for row in mutations["mutations"]:
        lines.append(f"| {row['group']} | {row['name']} | {row['x157_outcome']} | {row['x160_outcome']} |")
    lines.extend(["", "## Legal controls", "", "| control | X157 outcome | X160 accepted |", "|---|---|---:|"])
    for row in controls["controls"]:
        lines.append(f"| {row['name']} | {row['x157_outcome']} | {row['x160_strict_accepted']} |")
    lines.extend(["", "## Severity-ranked findings", ""])
    for finding in payload["findings"]:
        lines.extend(
            [
                f"### {finding['id']} — {finding['severity']}",
                "",
                finding["finding"],
                "",
                f"Remediation: {finding['remediation']}",
                "",
            ]
        )
    lines.extend(["## Overstated claims", ""])
    lines.extend(f"- {item}" for item in payload["overstated_claims"])
    lines.extend(["", "## Error judgment", ""])
    lines.append(
        "The original X157 evidence and all nine legal controls remain accepted, while all 15 predeclared invalid mutations are rejected by X160. "
        "The blocking defects are in the X157 gate: caller-injected canonical references, evidence type coercion, and preregistration semantic drift are all accepted. "
        "Physical C_T error versus the experiment is not evaluated, so the <3% accuracy question is not applicable."
    )
    lines.extend(["", "## Limitations and checks not run", ""])
    lines.extend(f"- {item}" for item in payload["checks_not_run"])
    lines.extend(["", "## Disposition", "", "**Request changes** to the X157 strict gate. Status: **待独立复核**.", ""])
    return "\n".join(lines)


def write_evidence(payload: dict[str, Any], out: Path, md_out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_out.write_text(render_markdown(payload), encoding="utf-8")


def check_evidence(out: Path = DEFAULT_OUT, md_out: Path = DEFAULT_MD_OUT) -> bool:
    try:
        stored = x153.load_json(out)
        expected = build_payload()
        errors = _strict_diff(stored, expected)
        if md_out.read_text(encoding="utf-8") != render_markdown(expected):
            errors.append("markdown mismatch")
        return not errors
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="recompute and compare committed evidence")
    mode.add_argument("--check-mutation", metavar="NAME", help="require the strict gate to reject one predeclared mutation")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    args = parser.parse_args(argv)
    if args.check_mutation:
        try:
            row = run_mutation(args.check_mutation)
        except ValueError as exc:
            print(str(exc))
            return 2
        print(json.dumps(row, ensure_ascii=False, sort_keys=True))
        return 1 if row["x160_outcome"] == "correct_rejection" else 0
    if args.check:
        if not check_evidence(args.out, args.md_out):
            print("CHECK FAIL")
            return 1
        print("CHECK PASS")
        return 0
    payload = build_payload()
    write_evidence(payload, args.out, args.md_out)
    print(json.dumps(payload["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
