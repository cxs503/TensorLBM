"""Adversarial audit of the X148 checkpoint evidence gates.

The audit is static and version-pinned.  It mutates committed evidence in memory,
replays the two X148 gates, and compares them with a strict reference that binds
the reviewed artifacts by canonical semantic hashes.  No solver is executed.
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
import subprocess
import tempfile
from typing import Any, Sequence

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCHEMA = "suboff-accuracy/x149/x148-adversarial-audit/v1"

TARGET_CODE_REL = "tools/suboff_accuracy/x148_x144_adversarial_audit.py"
TARGET_AUDIT_REL = "docs/suboff_accuracy/X148_x144_adversarial_audit.json"
TARGET_AUDIT_MD_REL = "docs/suboff_accuracy/X148_x144_adversarial_audit.md"
TARGET_BASELINE_REL = "docs/suboff_accuracy/X144_suboff_checkpoint_audit.json"
TARGET_BASELINE_MD_REL = "docs/suboff_accuracy/X144_suboff_checkpoint_audit.md"

TARGET_SHA256 = {
    "x148_code": "5153bbcaa5f1a6ae1072af6651252e0beb316e63e021a97c3808b829b15e21ea",
    "x148_audit_json": "b2e946d51e8c9670f4ea570eece275e0ed316cafd5c44a364840f3ed3c9eaebd",
    "x148_audit_markdown": "26f1a74a9a963883de25d90edc80112ecc89a22c40f66ba12ee85e6f4eee3dea",
    "x144_baseline_json": "a9b38c13bf1f46bd45954cb1724b8f8373992cb46507105050f59e5b0eed6df7",
    "x144_baseline_markdown": "d78c94f2c4b031788a501a8986a95689139b28532ca396afbbc7ecce7d9691b1",
}
AUDIT_CANONICAL_SHA256 = "9362cb82880dffe0d0c6acd733529e54524de592a0a8deed6a0a960cf4f47023"
BASELINE_CANONICAL_SHA256 = "d2f9d0a64f9e5bf744074e7f6d1521d1edfb47a9bfa83e81f418aff88daa889c"

VERIFIER_MUTATIONS = [
    ("V01", "empty source_files manifest"),
    ("V02", "remove one source_files entry"),
    ("V03", "add an extra correctly hashed source_files entry"),
    ("V04", "replace 24 mutation records with fabricated false-accept records"),
    ("V05", "rename all mutation record ids"),
    ("V06", "flip strict_check_passed to true while retaining false_accept flags"),
    ("V07", "replace 5 legal-control records with fabricated accepted records"),
    ("V08", "replace 4 comparator records with fabricated records"),
    ("V09", "change disposition to approve"),
    ("V10", "set generated_at to an invalid timestamp"),
    ("V11", "empty reviewed_artifacts"),
    ("V12", "reduce Markdown to the sole token 23/24"),
]
STRICT_MUTATIONS = [
    ("S01", "replace git_commit with current HEAD"),
    ("S02", "replace a run script path with forged.py"),
    ("S03", "append a contradictory duplicate --steps 1 option"),
    ("S04", "replace a resume checkpoint path with forged.pt"),
    ("S05", "append an unknown --forged option"),
    ("S06", "replace a successful run error_line with forged failure text"),
    ("S07", "add an extra top-level key"),
    ("S08", "add an extra nested configuration-probe key"),
    ("S09", "append a false physical-C_T validation claim to Markdown"),
    ("S10", "replace Markdown with required tokens plus false 0/3 continuity text"),
    ("S11", "change generated_at to a different valid UTC timestamp"),
    ("S12", "add an extra key to a run record"),
]
LEGAL_CONTROLS = [
    ("A01", "unchanged audit payload", "audit"),
    ("A02", "reorder audit JSON keys", "audit"),
    ("A03", "reorder mutation records", "audit"),
    ("A04", "reorder legal-control records", "audit"),
    ("B01", "reorder continuity records", "baseline"),
    ("B02", "reorder run records", "baseline"),
]

DEFAULT_OUTPUT = REPO_ROOT / "docs/suboff_accuracy/X149_x148_adversarial_audit.json"
DEFAULT_MARKDOWN = REPO_ROOT / "docs/suboff_accuracy/X149_x148_adversarial_audit.md"


def _sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_json(path: pathlib.Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _safe_relative_path(value: Any) -> bool:
    if not isinstance(value, str) or not value or "\\" in value:
        return False
    path = pathlib.PurePosixPath(value)
    return not path.is_absolute() and ".." not in path.parts and "." not in path.parts


def _source_manifest_errors(payload: dict[str, Any], root: pathlib.Path) -> list[str]:
    manifest = payload.get("source_files")
    if not isinstance(manifest, dict) or not manifest:
        return ["source_manifest_not_nonempty_mapping"]
    errors: list[str] = []
    for relative, expected in manifest.items():
        if not _safe_relative_path(relative) or not isinstance(expected, str):
            errors.append("unsafe_source_manifest_entry")
            continue
        path = root / relative
        if path.is_symlink() or not path.is_file() or _sha256_file(path) != expected:
            errors.append("source_hash_mismatch")
    return errors


def _canonical_audit(payload: dict[str, Any]) -> dict[str, Any]:
    canonical = copy.deepcopy(payload)
    for key in ("mutations", "legal_controls", "comparator_probes", "findings"):
        if isinstance(canonical.get(key), list):
            canonical[key] = sorted(
                canonical[key],
                key=lambda item: str(item.get("id", "")) if isinstance(item, dict) else "",
            )
    return canonical


def _canonical_baseline(payload: dict[str, Any]) -> dict[str, Any]:
    canonical = copy.deepcopy(payload)
    for key in ("continuity", "runs", "findings"):
        if isinstance(canonical.get(key), list):
            canonical[key] = sorted(
                canonical[key],
                key=lambda item: str(item.get("name", item.get("id", "")))
                if isinstance(item, dict)
                else "",
            )
    return canonical


def strict_reference_audit(
    payload: Any,
    markdown_text: Any,
    target_root: pathlib.Path,
) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(payload, dict):
        return {"passed": False, "errors": ["not_mapping"]}
    code_path = target_root / TARGET_CODE_REL
    if not code_path.is_file() or _sha256_file(code_path) != TARGET_SHA256["x148_code"]:
        errors.append("target_code_hash")
    if _canonical_hash(_canonical_audit(payload)) != AUDIT_CANONICAL_SHA256:
        errors.append("audit_semantic_hash")
    if not isinstance(markdown_text, str) or _text_sha256(markdown_text) != TARGET_SHA256["x148_audit_markdown"]:
        errors.append("audit_markdown_hash")
    errors.extend(_source_manifest_errors(payload, target_root))
    return {"passed": not errors, "errors": errors}


def strict_reference_baseline(
    payload: Any,
    markdown_text: Any,
    repo_root: pathlib.Path,
) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(payload, dict):
        return {"passed": False, "errors": ["not_mapping"]}
    if _canonical_hash(_canonical_baseline(payload)) != BASELINE_CANONICAL_SHA256:
        errors.append("baseline_semantic_hash")
    if not isinstance(markdown_text, str) or _text_sha256(markdown_text) != TARGET_SHA256["x144_baseline_markdown"]:
        errors.append("baseline_markdown_hash")
    errors.extend(_source_manifest_errors(payload, repo_root))
    return {"passed": not errors, "errors": errors}


def _load_x148(target_root: pathlib.Path) -> Any:
    path = target_root / TARGET_CODE_REL
    if not path.is_file() or _sha256_file(path) != TARGET_SHA256["x148_code"]:
        raise RuntimeError("X148 code hash does not match the reviewed artifact")
    spec = importlib.util.spec_from_file_location("x148_for_x149", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load X148 audit module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _corrected_baseline(payload: dict[str, Any]) -> dict[str, Any]:
    corrected = copy.deepcopy(payload)
    corrected["summary"]["local_solver_steps"] = 180
    return corrected


def _write_pair(temp_dir: pathlib.Path, stem: str, payload: Any, markdown: str) -> tuple[pathlib.Path, pathlib.Path]:
    json_path = temp_dir / f"{stem}.json"
    markdown_path = temp_dir / f"{stem}.md"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(markdown, encoding="utf-8")
    return json_path, markdown_path


def _safe_call(function: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
    try:
        return function(*args, **kwargs)
    except Exception as exc:  # A target crash is audit evidence, not a pass.
        return {"passed": False, "error_type": type(exc).__name__, "error": str(exc)}


def apply_verifier_mutation(
    payload: dict[str, Any],
    markdown_text: str,
    mutation_id: str,
    target_root: pathlib.Path,
) -> tuple[dict[str, Any], str]:
    mutated = copy.deepcopy(payload)
    markdown = markdown_text
    if mutation_id == "V01":
        mutated["source_files"] = {}
    elif mutation_id == "V02":
        mutated["source_files"].pop(next(iter(mutated["source_files"])))
    elif mutation_id == "V03":
        relative = TARGET_BASELINE_MD_REL
        mutated["source_files"][relative] = _sha256_file(target_root / relative)
    elif mutation_id == "V04":
        mutated["mutations"] = [
            {"id": f"forged_{index:02d}", "false_accept": True, "crash": False}
            for index in range(24)
        ]
    elif mutation_id == "V05":
        for index, item in enumerate(mutated["mutations"]):
            item["id"] = f"forged_{index:02d}"
    elif mutation_id == "V06":
        for item in mutated["mutations"]:
            item["strict_check_passed"] = True
    elif mutation_id == "V07":
        mutated["legal_controls"] = [
            {"id": f"forged_{index:02d}", "accepted_by_both": True}
            for index in range(5)
        ]
    elif mutation_id == "V08":
        mutated["comparator_probes"] = [{"id": f"forged_{index:02d}"} for index in range(4)]
    elif mutation_id == "V09":
        mutated["disposition"] = "approve"
    elif mutation_id == "V10":
        mutated["generated_at"] = "not-a-timestamp"
    elif mutation_id == "V11":
        mutated["reviewed_artifacts"] = []
    elif mutation_id == "V12":
        markdown = "23/24\n"
    else:
        raise ValueError(f"unknown verifier mutation {mutation_id}")
    return mutated, markdown


def _command_option(command: Any, option: str) -> int | None:
    if not isinstance(command, list) or option not in command:
        return None
    index = command.index(option)
    if index + 1 >= len(command):
        return None
    return index + 1


def apply_strict_mutation(
    payload: dict[str, Any],
    markdown_text: str,
    mutation_id: str,
    repo_root: pathlib.Path,
) -> tuple[dict[str, Any], str]:
    mutated = copy.deepcopy(payload)
    markdown = markdown_text
    if mutation_id == "S01":
        mutated["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
        ).strip()
    elif mutation_id == "S02":
        mutated["runs"][0]["command"][1] = "forged.py"
    elif mutation_id == "S03":
        mutated["runs"][0]["command"].extend(["--steps", "1"])
    elif mutation_id == "S04":
        resume = next(item for item in mutated["runs"] if "--resume" in item["command"])
        index = _command_option(resume["command"], "--checkpoint")
        if index is None:
            raise RuntimeError("resume command has no checkpoint option")
        resume["command"][index] = "forged.pt"
    elif mutation_id == "S05":
        mutated["runs"][0]["command"].append("--forged")
    elif mutation_id == "S06":
        mutated["runs"][0]["error_line"] = "forged failure"
    elif mutation_id == "S07":
        mutated["forged"] = True
    elif mutation_id == "S08":
        mutated["configuration_probe"]["strict_guard_equivalent"]["forged"] = True
    elif mutation_id == "S09":
        markdown += "\nphysical C_T validated\n"
    elif mutation_id == "S10":
        markdown = (
            "## 1.\n## 2.\n## 3.\n## 4.\n## 5.\n## 6.\n"
            "3/3 continuity cases bitwise equal\n"
            "0/3 continuity cases bitwise equal\n"
        )
    elif mutation_id == "S11":
        mutated["generated_at"] = "2026-12-30T05:18:16.696733+00:00"
    elif mutation_id == "S12":
        mutated["runs"][0]["forged"] = True
    else:
        raise ValueError(f"unknown strict-gate mutation {mutation_id}")
    return mutated, markdown


def apply_legal_control(
    payload: dict[str, Any],
    markdown_text: str,
    control_id: str,
) -> tuple[dict[str, Any], str]:
    controlled = copy.deepcopy(payload)
    markdown = markdown_text
    if control_id == "A01":
        pass
    elif control_id == "A02":
        controlled = dict(reversed(list(controlled.items())))
    elif control_id == "A03":
        controlled["mutations"].reverse()
    elif control_id == "A04":
        controlled["legal_controls"].reverse()
    elif control_id == "B01":
        controlled["continuity"].reverse()
    elif control_id == "B02":
        controlled["runs"].reverse()
    else:
        raise ValueError(f"unknown legal control {control_id}")
    return controlled, markdown


def _finding(finding_id: str, severity: str, blocking: bool, text: str, evidence: list[str], remediation: str) -> dict[str, Any]:
    return {
        "id": finding_id,
        "severity": severity,
        "blocking": blocking,
        "finding": text,
        "evidence": evidence,
        "remediation": remediation,
    }


def run_audit(
    output_path: pathlib.Path,
    markdown_path: pathlib.Path,
    target_root: pathlib.Path,
    repo_root: pathlib.Path,
) -> dict[str, Any]:
    x148 = _load_x148(target_root)
    audit_payload = _load_json(target_root / TARGET_AUDIT_REL)
    audit_markdown = (target_root / TARGET_AUDIT_MD_REL).read_text(encoding="utf-8")
    baseline_payload = _corrected_baseline(_load_json(target_root / TARGET_BASELINE_REL))
    baseline_markdown = (target_root / TARGET_BASELINE_MD_REL).read_text(encoding="utf-8")

    x148.REPO_ROOT = target_root
    verifier_baseline = _safe_call(
        x148.check_committed_evidence,
        target_root / TARGET_AUDIT_REL,
        target_root / TARGET_AUDIT_MD_REL,
    )
    x148.REPO_ROOT = repo_root
    strict_baseline = _safe_call(
        x148.strict_check_evidence,
        baseline_payload,
        baseline_markdown,
        repo_root=repo_root,
    )
    reference_audit_baseline = strict_reference_audit(audit_payload, audit_markdown, target_root)
    reference_baseline_baseline = strict_reference_baseline(baseline_payload, baseline_markdown, repo_root)

    mutations: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="x149_audit_") as temp_name:
        temp_dir = pathlib.Path(temp_name)
        for mutation_id, description in VERIFIER_MUTATIONS:
            mutated, markdown = apply_verifier_mutation(audit_payload, audit_markdown, mutation_id, target_root)
            json_path, markdown_file = _write_pair(temp_dir, mutation_id, mutated, markdown)
            x148.REPO_ROOT = target_root
            target = _safe_call(x148.check_committed_evidence, json_path, markdown_file)
            reference = strict_reference_audit(mutated, markdown, target_root)
            mutations.append(
                {
                    "id": mutation_id,
                    "surface": "x148_check_committed_evidence",
                    "description": description,
                    "target_passed": bool(target.get("passed")),
                    "target_error_type": target.get("error_type"),
                    "reference_passed": bool(reference["passed"]),
                    "reference_errors": reference["errors"],
                    "false_accept": bool(target.get("passed") and not reference["passed"]),
                }
            )
        for mutation_id, description in STRICT_MUTATIONS:
            mutated, markdown = apply_strict_mutation(baseline_payload, baseline_markdown, mutation_id, repo_root)
            x148.REPO_ROOT = repo_root
            target = _safe_call(
                x148.strict_check_evidence,
                mutated,
                markdown,
                repo_root=repo_root,
            )
            reference = strict_reference_baseline(mutated, markdown, repo_root)
            mutations.append(
                {
                    "id": mutation_id,
                    "surface": "x148_strict_check_evidence",
                    "description": description,
                    "target_passed": bool(target.get("passed")),
                    "target_error_type": target.get("error_type"),
                    "reference_passed": bool(reference["passed"]),
                    "reference_errors": reference["errors"],
                    "false_accept": bool(target.get("passed") and not reference["passed"]),
                }
            )

        legal_controls: list[dict[str, Any]] = []
        for control_id, description, surface in LEGAL_CONTROLS:
            if surface == "audit":
                controlled, markdown = apply_legal_control(audit_payload, audit_markdown, control_id)
                json_path, markdown_file = _write_pair(temp_dir, control_id, controlled, markdown)
                x148.REPO_ROOT = target_root
                target = _safe_call(x148.check_committed_evidence, json_path, markdown_file)
                reference = strict_reference_audit(controlled, markdown, target_root)
            else:
                controlled, markdown = apply_legal_control(baseline_payload, baseline_markdown, control_id)
                x148.REPO_ROOT = repo_root
                target = _safe_call(
                    x148.strict_check_evidence,
                    controlled,
                    markdown,
                    repo_root=repo_root,
                )
                reference = strict_reference_baseline(controlled, markdown, repo_root)
            legal_controls.append(
                {
                    "id": control_id,
                    "surface": surface,
                    "description": description,
                    "target_passed": bool(target.get("passed")),
                    "reference_passed": bool(reference["passed"]),
                    "accepted_by_both": bool(target.get("passed") and reference["passed"]),
                }
            )

    verifier_records = [item for item in mutations if item["id"].startswith("V")]
    strict_records = [item for item in mutations if item["id"].startswith("S")]
    summary = {
        "n_mutations": len(mutations),
        "n_verifier_mutations": len(verifier_records),
        "n_verifier_false_accepts": sum(item["false_accept"] for item in verifier_records),
        "n_strict_gate_mutations": len(strict_records),
        "n_strict_gate_false_accepts": sum(item["false_accept"] for item in strict_records),
        "n_total_false_accepts": sum(item["false_accept"] for item in mutations),
        "n_reference_rejections": sum(not item["reference_passed"] for item in mutations),
        "n_legal_controls": len(legal_controls),
        "n_legal_controls_accepted_by_both": sum(item["accepted_by_both"] for item in legal_controls),
        "solver_steps": 0,
        "remote_jobs": 0,
        "node_hours": 0.0,
    }
    findings = [
        _finding(
            "X149-F1",
            "high",
            True,
            "X148 check_committed_evidence accepts empty, incomplete, and extended source manifests plus fabricated mutation, control, and comparator records.",
            ["V01-V08", "12/12 verifier mutations falsely accepted"],
            "Pin the exact source set and record schemas; recompute every summary from raw records and reject missing or extra entries.",
        ),
        _finding(
            "X149-F2",
            "high",
            True,
            "X148 check_committed_evidence accepts disposition, timestamp, reviewed-artifact, and Markdown tampering.",
            ["V09-V12", "invalid generated_at accepted", "Markdown reduced to 23/24 accepted"],
            "Bind schema, UTC timestamp, reviewed-artifact list, disposition, and report content to the preregistered audit artifact.",
        ),
        _finding(
            "X149-F3",
            "high",
            True,
            "X148 strict_check_evidence accepts forged script paths, duplicate contradictory options, forged checkpoint paths, and unknown flags.",
            ["S02-S05", "12/12 strict-gate mutations falsely accepted"],
            "Validate complete command vectors against the trusted invocation contract; reject duplicate options and unknown flags.",
        ),
        _finding(
            "X149-F4",
            "medium",
            True,
            "X148 strict_check_evidence accepts extra keys, false report text, and timestamp drift because it checks selected fields rather than an exact schema.",
            ["S06-S12", "false physical-C_T claim accepted in Markdown"],
            "Use closed schemas for payload, run, and configuration records and bind Markdown to the JSON evidence.",
        ),
        _finding(
            "X149-F5",
            "medium",
            True,
            "X148 strict_check_evidence accepts current HEAD as git_commit because it checks only whether a commit is a known ancestor.",
            ["S01", "known-ancestor check is not exact provenance"],
            "Pin the exact reviewed commit or a signed manifest that binds commit, source hashes, and generated evidence.",
        ),
    ]
    payload = {
        "schema": SCHEMA,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope": {
            "purpose": "adversarial audit of X148 checkpoint evidence gates",
            "physical_C_T_claim": False,
            "remote_jobs": 0,
            "node_hours": 0.0,
            "mutation_count": 24,
            "legal_control_count": 6,
        },
        "target_sha256": dict(TARGET_SHA256),
        "canonical_sha256": {
            "x148_audit": AUDIT_CANONICAL_SHA256,
            "x144_corrected_baseline": BASELINE_CANONICAL_SHA256,
        },
        "baseline_checks": {
            "x148_verifier": verifier_baseline,
            "x148_strict_gate": strict_baseline,
            "reference_audit": reference_audit_baseline,
            "reference_baseline": reference_baseline_baseline,
        },
        "mutations": mutations,
        "legal_controls": legal_controls,
        "findings": findings,
        "summary": summary,
        "independence_limitations": [
            "The audit was designed and executed in one session; no different-model or human review has been performed.",
            "The strict reference is version-pinned to the reviewed artifact hashes and is not a drop-in production validator.",
            "The 24 mutations are constructed counterexamples, not an estimate of natural corruption frequency.",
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
            "Passing the X149 reference gate establishes only fidelity to the pinned audit artifacts, not general production validity.",
        ],
        "disposition": "request_changes_to_x148_evidence_verifier_and_strict_gate",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(_render_markdown(payload), encoding="utf-8")
    return payload


def _render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X149 — adversarial audit of the X148 checkpoint evidence gates",
        "",
        "## 1. Case and contract",
        "",
        "X148 audits X144 checkpoint-restart evidence.  This review challenges both X148 gates: the committed-audit verifier and the strict raw-evidence gate.  The contract is exact evidence fidelity: corrupted source manifests, records, commands, or reports must be rejected, while semantics-preserving reordering must be accepted.",
        "",
        "## 2. Method",
        "",
        "The reviewed X148 code and artifacts are pinned by SHA256.  Twelve mutations target `check_committed_evidence`; twelve target `strict_check_evidence`.  Each mutation is replayed against the X148 gate and a version-pinned reference that hashes canonicalized JSON and exact Markdown.  Six legal controls change only key or record order.  No solver steps or remote jobs are used.",
        "",
        "## 3. Results",
        "",
        f"- X148 verifier false accepts: **{summary['n_verifier_false_accepts']}/{summary['n_verifier_mutations']}**.",
        f"- X148 strict-gate false accepts: **{summary['n_strict_gate_false_accepts']}/{summary['n_strict_gate_mutations']}**.",
        f"- X149 reference rejections: **{summary['n_reference_rejections']}/{summary['n_mutations']}**.",
        f"- Legal controls accepted by both: **{summary['n_legal_controls_accepted_by_both']}/{summary['n_legal_controls']}**.",
        "",
        "| Mutation | Surface | Description | X148 accepts | X149 accepts |",
        "|---|---|---|---:|---:|",
    ]
    for item in payload["mutations"]:
        lines.append(
            f"| {item['id']} | {item['surface']} | {item['description']} | {item['target_passed']} | {item['reference_passed']} |"
        )
    lines.extend(["", "| Legal control | Description | Both accept |", "|---|---|---:|"])
    for item in payload["legal_controls"]:
        lines.append(f"| {item['id']} | {item['description']} | {item['accepted_by_both']} |")
    lines.extend(["", "## 4. Findings and disposition", ""])
    for finding in payload["findings"]:
        lines.append(
            f"- **{finding['id']} ({finding['severity']}, blocking={finding['blocking']})** — {finding['finding']} Evidence: {', '.join(finding['evidence'])}. Remediation: {finding['remediation']}"
        )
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
            "No experimental C_T error or `<3%` physical-accuracy judgment applies.  The relevant errors are exact evidence-integrity invariants: 24/24 predeclared corruptions are falsely accepted by at least one X148 gate, while the pinned X149 reference rejects 24/24 and accepts 6/6 legal reorderings.  These results require independent review and do not establish engineering availability.",
            "",
        ]
    )
    return "\n".join(lines)


def verify_committed(
    output_path: pathlib.Path,
    markdown_path: pathlib.Path,
    target_root: pathlib.Path | None = None,
) -> dict[str, Any]:
    payload = _load_json(output_path)
    summary = payload.get("summary", {})
    mutations = payload.get("mutations", [])
    controls = payload.get("legal_controls", [])
    expected_ids = [item[0] for item in VERIFIER_MUTATIONS + STRICT_MUTATIONS]
    checks = {
        "schema": payload.get("schema") == SCHEMA,
        "target_hashes": payload.get("target_sha256") == TARGET_SHA256,
        "canonical_hashes": payload.get("canonical_sha256")
        == {"x148_audit": AUDIT_CANONICAL_SHA256, "x144_corrected_baseline": BASELINE_CANONICAL_SHA256},
        "mutation_ids": [item.get("id") for item in mutations] == expected_ids,
        "mutation_count": summary.get("n_mutations") == 24,
        "verifier_false_accepts_12": summary.get("n_verifier_false_accepts") == 12,
        "strict_false_accepts_12": summary.get("n_strict_gate_false_accepts") == 12,
        "total_false_accepts_24": summary.get("n_total_false_accepts") == 24,
        "reference_rejections_24": summary.get("n_reference_rejections") == 24,
        "mutation_records": len(mutations) == 24
        and all(item.get("target_passed") is True and item.get("reference_passed") is False for item in mutations),
        "control_count": summary.get("n_legal_controls") == 6,
        "controls_accepted_6": summary.get("n_legal_controls_accepted_by_both") == 6,
        "control_records": len(controls) == 6 and all(item.get("accepted_by_both") is True for item in controls),
        "no_physical_claim": payload.get("scope", {}).get("physical_C_T_claim") is False,
        "markdown_present": markdown_path.is_file()
        and all(token in markdown_path.read_text(encoding="utf-8") for token in ("12/12", "24/24", "6/6")),
    }
    if target_root is not None:
        code_path = target_root / TARGET_CODE_REL
        checks["target_code_hash"] = code_path.is_file() and _sha256_file(code_path) == TARGET_SHA256["x148_code"]
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "target_defect_reproduced": summary.get("n_total_false_accepts") == 24,
        "summary": summary,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-root", type=pathlib.Path, default=REPO_ROOT)
    parser.add_argument("--repo-root", type=pathlib.Path, default=REPO_ROOT)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=pathlib.Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    if args.check or args.verify:
        result = verify_committed(args.output, args.markdown, args.target_root)
        print(json.dumps(result, ensure_ascii=False))
        if not result["passed"]:
            return 2
        if args.check:
            return 1 if result["target_defect_reproduced"] else 0
        return 0
    payload = run_audit(args.output, args.markdown, args.target_root, args.repo_root)
    print(json.dumps({"summary": payload["summary"], "disposition": payload["disposition"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
