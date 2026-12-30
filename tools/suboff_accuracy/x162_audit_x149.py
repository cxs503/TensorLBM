"""Adversarial audit of the X149 self-verification and raw JSON evidence gate.

The audit is static and version-pinned.  It mutates the committed X149 audit
artifact, replays ``X149.verify_committed``, and compares the result with a
strict gate that binds the complete semantic payload, Markdown, and reviewed
source artifacts.  No solver is executed.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import math
import pathlib
import shutil
import tempfile
from typing import Any, Sequence

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCHEMA = "suboff-accuracy/x162/x149-self-verification-audit/v1"

TARGET_CODE_REL = "tools/suboff_accuracy/x149_audit_x148.py"
TARGET_EVIDENCE_REL = "docs/suboff_accuracy/X149_x148_adversarial_audit.json"
TARGET_MARKDOWN_REL = "docs/suboff_accuracy/X149_x148_adversarial_audit.md"

TARGET_SHA256 = {
    "x149_code": "8017210e941107412bb036f2b79b565579cdd861e4f379bd3472ba5e7eef90c6",
    "x149_evidence_json": "39603440b152f6bdf8c7e08f3ac3574c28dda8a55809013aafb559cf92d8df9c",
    "x149_evidence_markdown": "dd42d47969802552b24609e3359d48a2154d87e276b8ff00f8ea914a124ced3a",
}
TARGET_CANONICAL_SHA256 = "a6d1e4e4abf3d429b316648713fc33bf6f8692393a5fbfb38db81b366a42520d"
AUDIT_GENERATED_AT = "2026-12-30T08:13:41.272457+00:00"
EVIDENCE_CANONICAL_SHA256 = "5f3015b8724195c4a6394c3ce3fbd305fac4c43f8534fe4b75e17b2091ba0cb0"
EVIDENCE_MARKDOWN_SHA256 = "43fc2242f584b552ef121492ee7122059a9c1a86d8bac22e0418269eda02b799"
MAX_JSON_BYTES = 5 * 1024 * 1024

MUTATIONS = [
    ("M01", "add an extra top-level key"),
    ("M02", "replace generated_at with an invalid timestamp"),
    ("M03", "change disposition to approve"),
    ("M04", "forge a finding statement"),
    ("M05", "forge a mutation description"),
    ("M06", "forge mutation reference errors"),
    ("M07", "add an extra mutation-record key"),
    ("M08", "forge a legal-control description"),
    ("M09", "rename a legal-control id"),
    ("M10", "add an extra scope key"),
    ("M11", "add an extra summary key"),
    ("M12", "add an extra baseline-checks key"),
    ("M13", "replace independence limitations"),
    ("M14", "empty checks_not_run"),
    ("M15", "replace overstated claims"),
    ("M16", "coerce n_mutations from int to float"),
    ("M17", "append a false physical-C_T claim to Markdown"),
    ("M18", "replace Markdown with required tokens plus false 0/24 text"),
    ("M19", "duplicate a top-level JSON key with the expected value last"),
    ("M20", "duplicate a nested JSON key with the expected value last"),
    ("M21", "insert NaN in an unchecked top-level field"),
    ("M22", "insert Infinity in an unchecked summary field"),
    ("M23", "alter the X148 audit Markdown in the target root"),
    ("M24", "alter the X144 baseline JSON in the target root"),
]

LEGAL_CONTROLS = [
    ("L01", "unchanged payload"),
    ("L02", "reverse top-level JSON key order"),
    ("L03", "reverse mutation-record order"),
    ("L04", "reverse legal-control order"),
    ("L05", "reverse finding order"),
    ("L06", "reverse baseline-checks key order"),
]

DEFAULT_OUTPUT = REPO_ROOT / "docs/suboff_accuracy/X162_x149_self_verification_audit.json"
DEFAULT_MARKDOWN = REPO_ROOT / "docs/suboff_accuracy/X162_x149_self_verification_audit.md"


class EvidenceError(ValueError):
    """Raised when JSON cannot be accepted as unambiguous finite evidence."""


def _sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonicalize(payload: dict[str, Any]) -> dict[str, Any]:
    canonical = copy.deepcopy(payload)
    for key in ("mutations", "legal_controls", "findings"):
        if isinstance(canonical.get(key), list):
            canonical[key] = sorted(
                canonical[key],
                key=lambda item: str(item.get("id", "")) if isinstance(item, dict) else "",
            )
    return canonical


def _canonical_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        _canonicalize(payload),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise EvidenceError(f"duplicate_key:{key}")
        result[key] = value
    return result


def _reject_constant(token: str) -> Any:
    raise EvidenceError(f"nonfinite_constant:{token}")


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise EvidenceError("nonfinite_float")
    return value


def strict_json_loads(text: str) -> Any:
    if not isinstance(text, str):
        raise EvidenceError("json_text_not_string")
    if len(text.encode("utf-8")) > MAX_JSON_BYTES:
        raise EvidenceError("json_too_large")
    return json.loads(
        text,
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
    )


def _load_json(path: pathlib.Path) -> Any:
    return strict_json_loads(path.read_text(encoding="utf-8"))


def _load_target_module(repo_root: pathlib.Path = REPO_ROOT) -> Any:
    path = repo_root / TARGET_CODE_REL
    if path.is_symlink() or not path.is_file() or _sha256_file(path) != TARGET_SHA256["x149_code"]:
        raise RuntimeError("X149 code hash does not match the reviewed artifact")
    spec = importlib.util.spec_from_file_location("x149_for_x162", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load X149 audit module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _safe_call(function: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
    try:
        return function(*args, **kwargs)
    except Exception as exc:  # A target crash is audit evidence, not a pass.
        return {"passed": False, "error_type": type(exc).__name__, "error": str(exc)}


def _source_hash_errors(repo_root: pathlib.Path) -> list[str]:
    errors: list[str] = []
    for relative, key in (
        (TARGET_CODE_REL, "x149_code"),
        (TARGET_EVIDENCE_REL, "x149_evidence_json"),
        (TARGET_MARKDOWN_REL, "x149_evidence_markdown"),
    ):
        path = repo_root / relative
        if path.is_symlink() or not path.is_file() or _sha256_file(path) != TARGET_SHA256[key]:
            errors.append(f"source_hash_mismatch:{key}")
    return errors


def strict_check_evidence(
    json_path: pathlib.Path,
    markdown_path: pathlib.Path,
    repo_root: pathlib.Path = REPO_ROOT,
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        payload = _load_json(json_path)
    except (OSError, UnicodeError, json.JSONDecodeError, EvidenceError) as exc:
        return {"passed": False, "errors": [f"json_parse:{type(exc).__name__}"]}
    if not isinstance(payload, dict):
        return {"passed": False, "errors": ["not_mapping"]}
    if _canonical_hash(payload) != TARGET_CANONICAL_SHA256:
        errors.append("x149_semantic_hash")
    try:
        markdown = markdown_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        return {"passed": False, "errors": [f"markdown_read:{type(exc).__name__}"]}
    if _text_sha256(markdown) != TARGET_SHA256["x149_evidence_markdown"]:
        errors.append("x149_markdown_hash")
    errors.extend(_source_hash_errors(repo_root))
    if errors:
        return {"passed": False, "errors": errors}

    x149 = _load_target_module(repo_root)
    target_audit = _load_json(repo_root / x149.TARGET_AUDIT_REL)
    target_audit_markdown = (repo_root / x149.TARGET_AUDIT_MD_REL).read_text(encoding="utf-8")
    reference_audit = x149.strict_reference_audit(target_audit, target_audit_markdown, repo_root)
    if not reference_audit.get("passed"):
        errors.append("x148_audit_reference")

    baseline = x149._corrected_baseline(_load_json(repo_root / x149.TARGET_BASELINE_REL))
    baseline_markdown = (repo_root / x149.TARGET_BASELINE_MD_REL).read_text(encoding="utf-8")
    reference_baseline = x149.strict_reference_baseline(baseline, baseline_markdown, repo_root)
    if not reference_baseline.get("passed"):
        errors.append("x144_baseline_reference")
    return {"passed": not errors, "errors": errors}


def _baseline() -> tuple[dict[str, Any], str, str]:
    payload = _load_json(REPO_ROOT / TARGET_EVIDENCE_REL)
    markdown = (REPO_ROOT / TARGET_MARKDOWN_REL).read_text(encoding="utf-8")
    raw = (REPO_ROOT / TARGET_EVIDENCE_REL).read_text(encoding="utf-8")
    return payload, markdown, raw


def _target_root_with_altered_source(repo_root: pathlib.Path, case_dir: pathlib.Path, mutation_id: str) -> pathlib.Path:
    target_root = case_dir / "target_root"
    code_rel = "tools/suboff_accuracy/x148_x144_adversarial_audit.py"
    code_path = target_root / code_rel
    code_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo_root / code_rel, code_path)
    if mutation_id == "M23":
        path = target_root / "docs/suboff_accuracy/X148_x144_adversarial_audit.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("forged X148 audit Markdown\n", encoding="utf-8")
    elif mutation_id == "M24":
        path = target_root / "docs/suboff_accuracy/X144_suboff_checkpoint_audit.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"forged": true}\n', encoding="utf-8")
    else:
        raise ValueError(mutation_id)
    return target_root


def apply_mutation(
    payload: dict[str, Any],
    markdown: str,
    raw: str,
    mutation_id: str,
    repo_root: pathlib.Path,
    case_dir: pathlib.Path,
) -> dict[str, Any]:
    mutated = copy.deepcopy(payload)
    mutated_markdown = markdown
    mutated_raw: str | None = None
    target_root = repo_root
    if mutation_id == "M01":
        mutated["x162_forged"] = True
    elif mutation_id == "M02":
        mutated["generated_at"] = "not-a-timestamp"
    elif mutation_id == "M03":
        mutated["disposition"] = "approve"
    elif mutation_id == "M04":
        mutated["findings"][0]["finding"] = "forged finding"
    elif mutation_id == "M05":
        mutated["mutations"][0]["description"] = "forged description"
    elif mutation_id == "M06":
        mutated["mutations"][0]["reference_errors"] = ["forged"]
    elif mutation_id == "M07":
        mutated["mutations"][0]["x162_forged"] = True
    elif mutation_id == "M08":
        mutated["legal_controls"][0]["description"] = "forged control"
    elif mutation_id == "M09":
        mutated["legal_controls"][0]["id"] = "forged"
    elif mutation_id == "M10":
        mutated["scope"]["x162_forged"] = True
    elif mutation_id == "M11":
        mutated["summary"]["x162_forged"] = True
    elif mutation_id == "M12":
        mutated["baseline_checks"]["x162_forged"] = True
    elif mutation_id == "M13":
        mutated["independence_limitations"] = ["forged limitation"]
    elif mutation_id == "M14":
        mutated["checks_not_run"] = []
    elif mutation_id == "M15":
        mutated["overstated_claims"] = ["physical C_T validated"]
    elif mutation_id == "M16":
        mutated["summary"]["n_mutations"] = 24.0
    elif mutation_id == "M17":
        mutated_markdown += "\nphysical C_T validated\n"
    elif mutation_id == "M18":
        mutated_markdown = "12/12\n24/24\n6/6\n0/24\nphysical C_T validated\n"
    elif mutation_id == "M19":
        mutated_raw = raw.replace('"schema": "', '"schema": "forged", "schema": "', 1)
    elif mutation_id == "M20":
        mutated_raw = raw.replace('"target_passed": true', '"target_passed": false, "target_passed": true', 1)
    elif mutation_id == "M21":
        mutated_raw = raw.replace("{", '{\n  "x162_nonfinite": NaN,', 1)
    elif mutation_id == "M22":
        mutated_raw = raw.replace('"summary": {', '"summary": {\n    "x162_nonfinite": Infinity,', 1)
    elif mutation_id in ("M23", "M24"):
        target_root = _target_root_with_altered_source(repo_root, case_dir, mutation_id)
    else:
        raise ValueError(f"unknown mutation {mutation_id}")
    return {
        "payload": mutated,
        "markdown": mutated_markdown,
        "raw_json": mutated_raw,
        "target_root": target_root,
    }


def apply_legal_control(payload: dict[str, Any], control_id: str) -> dict[str, Any]:
    controlled = copy.deepcopy(payload)
    if control_id == "L01":
        pass
    elif control_id == "L02":
        controlled = dict(reversed(list(controlled.items())))
    elif control_id == "L03":
        controlled["mutations"].reverse()
    elif control_id == "L04":
        controlled["legal_controls"].reverse()
    elif control_id == "L05":
        controlled["findings"].reverse()
    elif control_id == "L06":
        controlled["baseline_checks"] = dict(reversed(list(controlled["baseline_checks"].items())))
    else:
        raise ValueError(f"unknown legal control {control_id}")
    return controlled


def _write_case(case_dir: pathlib.Path, stem: str, case: dict[str, Any]) -> tuple[pathlib.Path, pathlib.Path]:
    case_dir.mkdir(parents=True, exist_ok=True)
    json_path = case_dir / f"{stem}.json"
    markdown_path = case_dir / f"{stem}.md"
    if case["raw_json"] is not None:
        json_path.write_text(case["raw_json"], encoding="utf-8")
    else:
        json_path.write_text(
            json.dumps(case["payload"], ensure_ascii=False, indent=2, allow_nan=True) + "\n",
            encoding="utf-8",
        )
    markdown_path.write_text(case["markdown"], encoding="utf-8")
    return json_path, markdown_path


def _finding(finding_id: str, severity: str, blocking: bool, text: str, evidence: list[str], remediation: str) -> dict[str, Any]:
    return {
        "id": finding_id,
        "severity": severity,
        "blocking": blocking,
        "finding": text,
        "evidence": evidence,
        "remediation": remediation,
    }


def run_audit(output_path: pathlib.Path, output_markdown_path: pathlib.Path, repo_root: pathlib.Path = REPO_ROOT) -> dict[str, Any]:
    x149 = _load_target_module(repo_root)
    payload, markdown, raw = _baseline()
    target_baseline = x149.verify_committed(
        repo_root / TARGET_EVIDENCE_REL,
        repo_root / TARGET_MARKDOWN_REL,
        repo_root,
    )
    strict_baseline = strict_check_evidence(repo_root / TARGET_EVIDENCE_REL, repo_root / TARGET_MARKDOWN_REL, repo_root)
    if not target_baseline.get("passed") or not strict_baseline.get("passed"):
        raise RuntimeError("committed baselines must pass before mutation replay")

    mutation_records: list[dict[str, Any]] = []
    control_records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="x162_") as temporary:
        temp_root = pathlib.Path(temporary)
        for mutation_id, description in MUTATIONS:
            case_dir = temp_root / mutation_id
            case = apply_mutation(payload, markdown, raw, mutation_id, repo_root, case_dir)
            json_path, markdown_path = _write_case(case_dir, mutation_id, case)
            target = _safe_call(x149.verify_committed, json_path, markdown_path, case["target_root"])
            strict = _safe_call(strict_check_evidence, json_path, markdown_path, case["target_root"])
            mutation_records.append(
                {
                    "id": mutation_id,
                    "description": description,
                    "target_passed": target.get("passed") is True,
                    "target_error_type": target.get("error_type"),
                    "strict_passed": strict.get("passed") is True,
                    "strict_errors": strict.get("errors", []),
                    "false_accept": target.get("passed") is True and strict.get("passed") is not True,
                }
            )
        for control_id, description in LEGAL_CONTROLS:
            case_dir = temp_root / control_id
            controlled = apply_legal_control(payload, control_id)
            case = {"payload": controlled, "markdown": markdown, "raw_json": None, "target_root": repo_root}
            json_path, markdown_path = _write_case(case_dir, control_id, case)
            target = _safe_call(x149.verify_committed, json_path, markdown_path, repo_root)
            strict = _safe_call(strict_check_evidence, json_path, markdown_path, repo_root)
            control_records.append(
                {
                    "id": control_id,
                    "description": description,
                    "target_passed": target.get("passed") is True,
                    "strict_passed": strict.get("passed") is True,
                    "accepted_by_strict": strict.get("passed") is True,
                }
            )

    n_target_false_accepts = sum(item["false_accept"] for item in mutation_records)
    n_strict_rejections = sum(not item["strict_passed"] for item in mutation_records)
    n_controls_accepted = sum(item["accepted_by_strict"] for item in control_records)
    n_target_legal_false_rejections = sum(not item["target_passed"] for item in control_records)
    summary = {
        "n_mutations": len(MUTATIONS),
        "n_target_false_accepts": n_target_false_accepts,
        "n_target_crashes": sum(item["target_error_type"] is not None for item in mutation_records),
        "n_strict_rejections": n_strict_rejections,
        "n_legal_controls": len(LEGAL_CONTROLS),
        "n_legal_controls_accepted": n_controls_accepted,
        "n_target_legal_false_rejections": n_target_legal_false_rejections,
        "solver_steps": 0,
        "remote_jobs": 0,
        "node_hours": 0.0,
    }
    findings = [
        _finding(
            "X162-F1",
            "high",
            True,
            "X149 verify_committed accepts forged narrative fields, extra keys, invalid timestamps, and summary type coercion because it checks only selected summary values and Markdown tokens.",
            ["M01-M16"],
            "Bind the complete canonical JSON payload and exact Markdown; enforce strict field types and reject unknown keys.",
        ),
        _finding(
            "X162-F2",
            "high",
            True,
            "X149 raw JSON loading accepts duplicate object keys and non-finite numbers, so ambiguous or non-standard evidence can pass --verify.",
            ["M19-M22"],
            "Parse with duplicate-key rejection, parse_constant rejection, and finite-float validation before any semantic check.",
        ),
        _finding(
            "X162-F3",
            "high",
            True,
            "X149 verify_committed does not bind the reviewed X148 audit Markdown or X144 baseline JSON; altering either source artifact leaves --verify successful.",
            ["M23-M24"],
            "Pin and rehash every reviewed source artifact and rerun the X149 reference checks inside the self-verification path.",
        ),
        _finding(
            "X162-F4",
            "medium",
            False,
            "X149 verify_committed rejects a legal mutation-record reordering even though record order is not semantic.",
            ["L03"],
            "Canonicalize known record lists by stable id before hashing while rejecting duplicate ids and unknown records.",
        ),
    ]
    result = {
        "schema": SCHEMA,
        "generated_at": AUDIT_GENERATED_AT,
        "scope": {
            "purpose": "adversarial audit of X149 self-verification and raw JSON evidence gate",
            "physical_C_T_claim": False,
            "remote_jobs": 0,
            "node_hours": 0.0,
            "mutation_count": len(MUTATIONS),
            "legal_control_count": len(LEGAL_CONTROLS),
        },
        "target_sha256": TARGET_SHA256,
        "target_canonical_sha256": TARGET_CANONICAL_SHA256,
        "baseline_checks": {
            "x149_verify_passed": target_baseline.get("passed") is True,
            "x162_strict_passed": strict_baseline.get("passed") is True,
        },
        "mutations": mutation_records,
        "legal_controls": control_records,
        "findings": findings,
        "summary": summary,
        "independence_limitations": [
            "The audit was designed and executed in one session; no different-model or human review has been performed.",
            "The 24 mutations are constructed counterexamples, not an estimate of natural corruption frequency.",
            "The strict gate is version-pinned to the reviewed X149 artifact and is not a drop-in production validator.",
        ],
        "checks_not_run": [
            "solver execution or checkpoint resume",
            "physical C_T accuracy, stationarity, or engineering acceptance",
            "remote or accelerator execution",
            "concurrency, permissions, rollback, and resource-exhaustion behavior",
            "full repository test suite",
        ],
        "overstated_claims": [
            "No physical resistance or engineering-acceptance claim is made.",
            "The audit proves evidence-gate defects, not fabrication or physical inaccuracy of any simulated force.",
            "Passing the X162 strict gate establishes fidelity to pinned artifacts only and remains pending independent review.",
        ],
        "disposition": "REQUEST_CHANGES",
    }
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    output_markdown_path.write_text(_render_markdown(result), encoding="utf-8")
    return result


def _render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X162 — adversarial audit of the X149 self-verification gate",
        "",
        "## 1. Case and contract",
        "",
        "X149 audits checkpoint evidence for SUBOFF confirmation runs. Its `--verify` path is an evidence-integrity boundary: a corrupted audit conclusion must not be accepted as support for a resistance error budget. The reviewed contract is exact fidelity to the committed X149 JSON, Markdown, and source artifacts, with semantic record reordering allowed.",
        "",
        "## 2. Method",
        "",
        "The audit pins the X149 code and artifacts by SHA256, applies 24 predeclared single-variable mutations, replays `X149.verify_committed`, and compares it with an X162 strict gate. The strict gate rejects duplicate JSON keys and non-finite numbers, binds the complete canonical payload and exact Markdown, verifies source hashes, and reruns the X149 reference checks. Six legal reorderings test false rejection. No solver steps or remote jobs are used.",
        "",
        "## 3. Results",
        "",
        f"- X149 false accepts: **{summary['n_target_false_accepts']}/{summary['n_mutations']}**.",
        f"- X162 strict rejections: **{summary['n_strict_rejections']}/{summary['n_mutations']}**.",
        f"- X162 legal controls accepted: **{summary['n_legal_controls_accepted']}/{summary['n_legal_controls']}**.",
        f"- X149 legal-control false rejections: **{summary['n_target_legal_false_rejections']}/{summary['n_legal_controls']}**.",
        "",
        "| Mutation | Description | X149 accepts | X162 accepts |",
        "|---|---|---:|---:|",
    ]
    for item in payload["mutations"]:
        lines.append(f"| {item['id']} | {item['description']} | {item['target_passed']} | {item['strict_passed']} |")
    lines.extend(["", "| Legal control | Description | X149 accepts | X162 accepts |", "|---|---|---:|---:|"])
    for item in payload["legal_controls"]:
        lines.append(f"| {item['id']} | {item['description']} | {item['target_passed']} | {item['strict_passed']} |")
    lines.extend(["", "## 4. Findings and disposition", ""])
    for finding in payload["findings"]:
        lines.append(f"- **{finding['id']} ({finding['severity']}, blocking={finding['blocking']})** — {finding['finding']} Evidence: {', '.join(finding['evidence'])}. Remediation: {finding['remediation']}")
    lines.extend(["", f"Disposition: **{payload['disposition']}**.", "", "## 5. Limitations and checks not run", ""])
    lines.extend(f"- {item}" for item in payload["checks_not_run"])
    lines.extend(["", "Independence limitations:", ""])
    lines.extend(f"- {item}" for item in payload["independence_limitations"])
    lines.extend(["", "Overstated claims explicitly avoided:", ""])
    lines.extend(f"- {item}" for item in payload["overstated_claims"])
    lines.extend(
        [
            "",
            "## 6. Error judgment",
            "",
            "No experimental C_T error or `<3%` physical-accuracy judgment applies because this is a static evidence-integrity audit. The relevant exact invariants are 24/24 corruptions falsely accepted by X149, 24/24 rejected by X162, and 6/6 legal reorderings accepted by X162. These results require independent review and do not establish engineering availability.",
            "",
        ]
    )
    return "\n".join(lines)


def _strict_int(value: Any, expected: int) -> bool:
    return type(value) is int and value == expected


def verify_committed(output_path: pathlib.Path, markdown_path: pathlib.Path, repo_root: pathlib.Path = REPO_ROOT) -> dict[str, Any]:
    try:
        payload = _load_json(output_path)
        markdown = markdown_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError, json.JSONDecodeError, EvidenceError) as exc:
        return {"passed": False, "errors": [f"parse:{type(exc).__name__}"]}
    if not isinstance(payload, dict):
        return {"passed": False, "errors": ["not_mapping"]}
    summary = payload.get("summary", {})
    mutations = payload.get("mutations", [])
    controls = payload.get("legal_controls", [])
    expected_ids = [item[0] for item in MUTATIONS]
    expected_control_ids = [item[0] for item in LEGAL_CONTROLS]
    checks = {
        "schema": payload.get("schema") == SCHEMA,
        "generated_at": payload.get("generated_at") == AUDIT_GENERATED_AT,
        "evidence_canonical_hash": _canonical_hash(payload) == EVIDENCE_CANONICAL_SHA256,
        "evidence_markdown_hash": _text_sha256(markdown) == EVIDENCE_MARKDOWN_SHA256,
        "target_hashes": payload.get("target_sha256") == TARGET_SHA256,
        "target_canonical_hash": payload.get("target_canonical_sha256") == TARGET_CANONICAL_SHA256,
        "mutation_ids": [item.get("id") for item in mutations] == expected_ids,
        "mutation_count": _strict_int(summary.get("n_mutations"), 24),
        "target_false_accepts_24": _strict_int(summary.get("n_target_false_accepts"), 24),
        "target_crashes_0": _strict_int(summary.get("n_target_crashes"), 0),
        "strict_rejections_24": _strict_int(summary.get("n_strict_rejections"), 24),
        "mutation_records": len(mutations) == 24
        and all(item.get("false_accept") is True and item.get("strict_passed") is False for item in mutations),
        "control_count": _strict_int(summary.get("n_legal_controls"), 6),
        "controls_accepted_6": _strict_int(summary.get("n_legal_controls_accepted"), 6),
        "control_ids": [item.get("id") for item in controls] == expected_control_ids,
        "control_records": len(controls) == 6 and all(item.get("accepted_by_strict") is True for item in controls),
        "no_physical_claim": payload.get("scope", {}).get("physical_C_T_claim") is False,
        "disposition": payload.get("disposition") == "REQUEST_CHANGES",
        "markdown_tokens": all(token in markdown for token in ("24/24", "6/6", "REQUEST_CHANGES")),
        "target_sources": not _source_hash_errors(repo_root),
        "target_strict_baseline": strict_check_evidence(repo_root / TARGET_EVIDENCE_REL, repo_root / TARGET_MARKDOWN_REL, repo_root).get("passed") is True,
    }
    return {"passed": all(checks.values()), "checks": checks, "summary": summary}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=pathlib.Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--check-evidence", "--verify", dest="check_evidence", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check_evidence or args.check:
        result = verify_committed(args.output, args.markdown)
        print(json.dumps(result, ensure_ascii=False))
        if not result["passed"]:
            return 2
        if args.check:
            return 1 if result["summary"].get("n_target_false_accepts") == 24 else 0
        return 0
    payload = run_audit(args.output, args.markdown)
    print(json.dumps({"summary": payload["summary"], "disposition": payload["disposition"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
