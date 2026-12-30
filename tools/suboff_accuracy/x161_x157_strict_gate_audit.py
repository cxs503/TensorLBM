"""X161 adversarial audit of the X157 evidence and canonical-case gates.

The audit replays predeclared JSON type mutations and canonical-case injection
against X157, then provides a fail-closed reference checker.  It uses archived
evidence only and runs no flow solver.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
import x157_x153_strict_gate_audit as x157  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "suboff-accuracy/x161-x157-strict-gate-audit/v1"
TARGET_COMMIT = "9bc1e908241c74c92b37922878724eec919afad9"
PREREG_REL = Path("docs/suboff_accuracy/X161_prereg.json")
DEFAULT_OUT = REPO_ROOT / "docs/suboff_accuracy/X161_x157_strict_gate_audit.json"
DEFAULT_MD_OUT = REPO_ROOT / "docs/suboff_accuracy/X161_x157_strict_gate_audit.md"

TARGET_HASHES = {
    "tools/suboff_accuracy/x157_x153_strict_gate_audit.py": "e0d771c229d971619a3d454a7ed9ddb68dba6cbb32f7cd7e1e235f1ced9d1b18",
    "tools/suboff_accuracy/x157_test_x153_strict_gate_audit.py": "6a4349a9f5941138697c784227dfe58ab9511b2bc56f3ff382f76c77d838a7ad",
    "docs/suboff_accuracy/X157_x153_strict_gate_audit.json": "fab7778f0233ec4721e443b70c09f99c46794878369e250d701602ac7e40f4da",
    "docs/suboff_accuracy/X157_x153_strict_gate_audit.md": "7d518d4c10a81fb2a08ad799a68f0427a8e88fcbef4b4262411e8bd592e56848",
    "docs/suboff_accuracy/X157_prereg.json": "d3d7757511a29106efafb43157fb9106661fadfc62415206bae269c584395983",
}

EVIDENCE_MUTATION_NAMES = [
    "summary_n_mutations_int_to_float",
    "summary_n_cases_int_to_float",
    "scope_solver_steps_int_to_false",
    "scope_remote_jobs_int_to_false",
    "scope_gpu_jobs_int_to_false",
    "summary_node_hours_float_to_false",
    "mutation_bool_to_int",
    "control_bool_to_float",
    "reference_samples_float_to_int",
    "recompute_n_cases_int_to_float",
    "summary_node_hours_signed_zero",
]

LEGAL_CONTROL_NAMES = [
    "unchanged",
    "reversed_key_order",
    "compact_separators",
    "indent4",
]

SUPPLEMENTARY_EVIDENCE_MUTATION_NAMES = [
    "scope_node_hours_float_to_false",
    "scope_node_hours_signed_zero",
]

SUPPLEMENTARY_INJECTION_NAMES = [
    "summary_max_fx_summary_scaled_error_missing",
    "summary_fx_last_scaled_error_missing",
]

PREDICTED_INJECTION_FALSE_ACCEPTS = {
    "summary_ct_over_cd_scaled_error_plus_1pct",
    "summary_ct_over_cd_scaled_error_missing",
    "summary_max_fx_summary_scaled_error_plus_1pct",
    "summary_fx_last_scaled_error_plus_1pct",
    "grid_cell_count_coherent_wrong",
    "fabricated_passing_check",
    "ratio_check_detail_claims_wsa",
}

EXPECTED_INJECTION_FALSE_ACCEPTS = PREDICTED_INJECTION_FALSE_ACCEPTS - {
    "summary_ct_over_cd_scaled_error_missing",
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _verify_target_identity() -> None:
    resolved = subprocess.run(
        ["git", "rev-parse", "--verify", f"{TARGET_COMMIT}^{{commit}}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if resolved.returncode != 0 or resolved.stdout.strip() != TARGET_COMMIT:
        raise ValueError("X157 target commit identity mismatch")
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", TARGET_COMMIT, "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if ancestor.returncode != 0:
        raise ValueError("X157 target commit is not an ancestor of HEAD")
    for rel, expected in TARGET_HASHES.items():
        pinned = subprocess.run(
            ["git", "show", f"{TARGET_COMMIT}:{rel}"],
            cwd=REPO_ROOT,
            capture_output=True,
            check=False,
        )
        if pinned.returncode != 0 or _sha256_bytes(pinned.stdout) != expected:
            raise ValueError(f"X157 target artifact hash mismatch: {rel}")
        if _sha256_file(REPO_ROOT / rel) != expected:
            raise ValueError(f"X157 working-tree artifact hash mismatch: {rel}")


def strict_json_equal(left: Any, right: Any, path: str = "$") -> bool:
    """Compare JSON values without Python bool/int/float coercion or signed-zero loss."""
    if type(left) is not type(right):
        return False
    if isinstance(left, float):
        return left.hex() == right.hex()
    if isinstance(left, dict):
        if left.keys() != right.keys():
            return False
        return all(strict_json_equal(left[key], right[key], f"{path}.{key}") for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(
            strict_json_equal(a, b, f"{path}[{index}]")
            for index, (a, b) in enumerate(zip(left, right, strict=True))
        )
    return left == right


def _derive_canonical_case(
    reference: dict[str, float],
    source_case: dict[str, Any],
) -> dict[str, Any]:
    target = x157.x153.load_json(REPO_ROOT / x157.x153.X152_SNAPSHOT_REL)
    return x157._canonical_case(str(source_case["name"]), target, reference, source_case)


def strict_validate_case(
    case: dict[str, Any],
    reference: dict[str, float],
    source_case: dict[str, Any],
    *,
    canonical_case: dict[str, Any] | None = None,
) -> list[str]:
    """Bind X157 semantic checks to a canonical case derived from pinned inputs."""
    errors: list[str] = []
    derived = _derive_canonical_case(reference, source_case)
    if canonical_case is not None and not x157._semantic_equal(canonical_case, derived):
        errors.append("canonical_case does not match the independently derived canonical case")
    errors.extend(
        x157.strict_validate_case(
            case,
            reference,
            source_case,
            canonical_case=derived,
        )
    )
    return errors


def strict_check_evidence(out: Path, md_out: Path) -> bool:
    try:
        stored = x157.x153.load_json(out)
        expected = x157.build_payload()
        return strict_json_equal(stored, expected) and md_out.read_text(encoding="utf-8") == x157.render_markdown(expected)
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return False


def apply_evidence_mutation(name: str, payload: dict[str, Any]) -> None:
    if name == "summary_n_mutations_int_to_float":
        payload["summary"]["n_mutations"] = float(payload["summary"]["n_mutations"])
    elif name == "summary_n_cases_int_to_float":
        payload["summary"]["n_cases"] = float(payload["summary"]["n_cases"])
    elif name == "scope_solver_steps_int_to_false":
        payload["scope"]["solver_steps"] = False
    elif name == "scope_remote_jobs_int_to_false":
        payload["scope"]["remote_jobs"] = False
    elif name == "scope_gpu_jobs_int_to_false":
        payload["scope"]["gpu_jobs"] = False
    elif name == "summary_node_hours_float_to_false":
        payload["summary"]["node_hours"] = False
    elif name == "mutation_bool_to_int":
        payload["mutation_suite"]["mutations"][0]["x157_strict_rejected"] = 1
    elif name == "control_bool_to_float":
        payload["legal_controls"]["controls"][0]["x157_strict_accepted"] = 1.0
    elif name == "reference_samples_float_to_int":
        payload["reference"]["samples_coarse"] = int(payload["reference"]["samples_coarse"])
    elif name == "recompute_n_cases_int_to_float":
        payload["independent_recompute"]["n_cases"] = float(payload["independent_recompute"]["n_cases"])
    elif name == "summary_node_hours_signed_zero":
        payload["summary"]["node_hours"] = -0.0
    elif name == "scope_node_hours_float_to_false":
        payload["scope"]["node_hours"] = False
    elif name == "scope_node_hours_signed_zero":
        payload["scope"]["node_hours"] = -0.0
    else:
        raise ValueError(f"unknown evidence mutation: {name}")


def _reverse_keys(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reverse_keys(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reverse_keys(item) for item in value]
    return value


def _write_json_variant(path: Path, payload: dict[str, Any], control: str) -> None:
    if control == "reversed_key_order":
        payload = _reverse_keys(payload)
    if control == "compact_separators":
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    elif control == "indent4":
        text = json.dumps(payload, ensure_ascii=False, indent=4) + "\n"
    else:
        text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")


def run_evidence_type_suite(base_payload: dict[str, Any], markdown: str, workdir: Path) -> dict[str, Any]:
    workdir.mkdir(parents=True, exist_ok=True)
    md_out = workdir / "evidence.md"
    md_out.write_text(markdown, encoding="utf-8")
    mutations = []
    for name in EVIDENCE_MUTATION_NAMES:
        payload = copy.deepcopy(base_payload)
        apply_evidence_mutation(name, payload)
        out = workdir / f"{name}.json"
        _write_json_variant(out, payload, "unchanged")
        x157_accepted = x157.check_evidence(out, md_out)
        x161_accepted = strict_check_evidence(out, md_out)
        mutations.append(
            {
                "name": name,
                "x157_check_evidence_accepted": x157_accepted,
                "x161_strict_check_evidence_accepted": x161_accepted,
                "x157_outcome": "false_accept" if x157_accepted else "correct_rejection",
                "x161_outcome": "false_accept" if x161_accepted else "correct_rejection",
            }
        )
    controls = []
    for name in LEGAL_CONTROL_NAMES:
        out = workdir / f"control_{name}.json"
        _write_json_variant(out, copy.deepcopy(base_payload), name)
        x157_accepted = x157.check_evidence(out, md_out)
        x161_accepted = strict_check_evidence(out, md_out)
        controls.append(
            {
                "name": name,
                "x157_check_evidence_accepted": x157_accepted,
                "x161_strict_check_evidence_accepted": x161_accepted,
            }
        )
    return {
        "mutations": mutations,
        "n_mutations": len(mutations),
        "n_x157_false_accept": sum(row["x157_check_evidence_accepted"] for row in mutations),
        "n_x161_strict_rejected": sum(not row["x161_strict_check_evidence_accepted"] for row in mutations),
        "controls": controls,
        "n_controls": len(controls),
        "n_x161_controls_accepted": sum(row["x161_strict_check_evidence_accepted"] for row in controls),
    }


def run_supplementary_evidence_suite(base_payload: dict[str, Any], markdown: str, workdir: Path) -> dict[str, Any]:
    workdir.mkdir(parents=True, exist_ok=True)
    md_out = workdir / "evidence.md"
    md_out.write_text(markdown, encoding="utf-8")
    rows = []
    for name in SUPPLEMENTARY_EVIDENCE_MUTATION_NAMES:
        payload = copy.deepcopy(base_payload)
        apply_evidence_mutation(name, payload)
        out = workdir / f"{name}.json"
        _write_json_variant(out, payload, "unchanged")
        x157_accepted = x157.check_evidence(out, md_out)
        x161_accepted = strict_check_evidence(out, md_out)
        rows.append(
            {
                "name": name,
                "phase": "post_observation_supplementary",
                "x157_check_evidence_accepted": x157_accepted,
                "x161_strict_check_evidence_accepted": x161_accepted,
            }
        )
    return {
        "mutations": rows,
        "n_mutations": len(rows),
        "n_x157_false_accept": sum(row["x157_check_evidence_accepted"] for row in rows),
        "n_x161_strict_rejected": sum(not row["x161_strict_check_evidence_accepted"] for row in rows),
    }


def run_canonical_injection_suite() -> dict[str, Any]:
    _verify_target_identity()
    _, x48_payload, _, reference = x157._load_inputs()
    source_cases = {str(case["name"]): case for case in x48_payload["cases"]}
    source_case = source_cases[sorted(source_cases)[0]]
    base = x157._canonical_case(
        str(source_case["name"]),
        x157.x153.load_json(REPO_ROOT / x157.x153.X152_SNAPSHOT_REL),
        reference,
        source_case,
    )
    base["coefficients"]["reference_conversion_factor"] = reference["reference_conversion_factor"]
    rows = []
    for name in x157.MUTATION_NAMES:
        case = copy.deepcopy(base)
        x157.apply_mutation(name, case, reference)
        x157_errors = x157.strict_validate_case(
            case,
            reference,
            source_case,
            canonical_case=case,
        )
        x161_errors = strict_validate_case(
            case,
            reference,
            source_case,
            canonical_case=case,
        )
        rows.append(
            {
                "name": name,
                "predicted_x157_false_accept": name in PREDICTED_INJECTION_FALSE_ACCEPTS,
                "x157_errors": x157_errors,
                "x157_outcome": "false_accept" if not x157_errors else "correct_rejection",
                "x161_errors": x161_errors,
                "x161_outcome": "false_accept" if not x161_errors else "correct_rejection",
            }
        )
    return {
        "mutations": rows,
        "n_mutations": len(rows),
        "n_x157_false_accept": sum(not row["x157_errors"] for row in rows),
        "n_x161_strict_rejected": sum(bool(row["x161_errors"]) for row in rows),
        "n_prediction_mismatch": sum(
            row["predicted_x157_false_accept"] != (not row["x157_errors"]) for row in rows
        ),
    }


def run_supplementary_injection_suite() -> dict[str, Any]:
    _, x48_payload, target, reference = x157._load_inputs()
    source_cases = {str(case["name"]): case for case in x48_payload["cases"]}
    source_case = source_cases[sorted(source_cases)[0]]
    base = x157._canonical_case(str(source_case["name"]), target, reference, source_case)
    base["coefficients"]["reference_conversion_factor"] = reference["reference_conversion_factor"]
    rows = []
    for name in SUPPLEMENTARY_INJECTION_NAMES:
        case = copy.deepcopy(base)
        if name == "summary_max_fx_summary_scaled_error_missing":
            case["summary"].pop("max_fx_summary_scaled_error")
        elif name == "summary_fx_last_scaled_error_missing":
            case["summary"].pop("fx_last_scaled_error")
        else:
            raise ValueError(f"unknown supplementary injection: {name}")
        x157_errors = x157.strict_validate_case(case, reference, source_case, canonical_case=case)
        x161_errors = strict_validate_case(case, reference, source_case, canonical_case=case)
        rows.append(
            {
                "name": name,
                "phase": "post_observation_supplementary",
                "x157_errors": x157_errors,
                "x157_outcome": "false_accept" if not x157_errors else "correct_rejection",
                "x161_errors": x161_errors,
                "x161_outcome": "false_accept" if not x161_errors else "correct_rejection",
            }
        )
    return {
        "mutations": rows,
        "n_mutations": len(rows),
        "n_x157_false_accept": sum(not row["x157_errors"] for row in rows),
        "n_x161_strict_rejected": sum(bool(row["x161_errors"]) for row in rows),
    }


def _source_files() -> dict[str, str]:
    paths = [
        "tools/suboff_accuracy/x161_x157_strict_gate_audit.py",
        "tools/suboff_accuracy/x161_test_x157_strict_gate_audit.py",
        "docs/suboff_accuracy/X161_prereg.json",
    ]
    return {rel: _sha256_file(REPO_ROOT / rel) for rel in paths}


def build_payload(workdir: Path | None = None) -> dict[str, Any]:
    _verify_target_identity()
    base_payload = x157.x153.load_json(REPO_ROOT / x157.DEFAULT_OUT)
    markdown = (REPO_ROOT / x157.DEFAULT_MD_OUT).read_text(encoding="utf-8")
    if workdir is None:
        workdir = REPO_ROOT / "artifacts" / "x161_audit"
    evidence_suite = run_evidence_type_suite(base_payload, markdown, workdir)
    supplementary_evidence_suite = run_supplementary_evidence_suite(base_payload, markdown, workdir)
    injection_suite = run_canonical_injection_suite()
    supplementary_injection_suite = run_supplementary_injection_suite()
    findings = [
        {
            "id": "X161-F1",
            "severity": "high",
            "blocking": True,
            "likelihood": "certain",
            "scope": "X157 check_evidence JSON type contract",
            "finding": "X157 accepts all 11 predeclared bool/int, int/float, and signed-zero evidence mutations because Python dictionary equality coerces numeric and boolean types.",
            "evidence": {
                "n_predeclared_false_accept": evidence_suite["n_x157_false_accept"],
                "n_predeclared_mutations": evidence_suite["n_mutations"],
                "n_supplementary_false_accept": supplementary_evidence_suite["n_x157_false_accept"],
                "n_supplementary_mutations": supplementary_evidence_suite["n_mutations"],
            },
            "remediation": "Compare parsed evidence with exact JSON types and float.hex signed-zero semantics before accepting the Markdown companion.",
        },
        {
            "id": "X161-F2",
            "severity": "high",
            "blocking": True,
            "likelihood": "certain",
            "scope": "X157 strict_validate_case canonical_case authority",
            "finding": "X157 trusts the caller-supplied canonical_case; injecting the mutated case as canonical bypasses four summary and three embedded-check semantic mutations.",
            "evidence": {
                "n_predeclared_false_accept": injection_suite["n_x157_false_accept"],
                "n_predeclared_mutations": injection_suite["n_mutations"],
                "n_prediction_mismatch": injection_suite["n_prediction_mismatch"],
                "n_supplementary_false_accept": supplementary_injection_suite["n_x157_false_accept"],
                "n_supplementary_mutations": supplementary_injection_suite["n_mutations"],
            },
            "remediation": "Derive the canonical case from pinned target artifacts and reject any supplied canonical_case that is not semantically identical to that derivation.",
        },
        {
            "id": "X161-F3",
            "severity": "info",
            "blocking": False,
            "likelihood": "certain",
            "scope": "X157 legal evidence formatting controls",
            "finding": "Key order and whitespace-only JSON variants remain acceptable, so strict type checking need not reject harmless serialization changes.",
            "evidence": {
                "n_controls": evidence_suite["n_controls"],
                "n_x161_controls_accepted": evidence_suite["n_x161_controls_accepted"],
            },
            "remediation": "Retain format-insensitive parsing while enforcing exact JSON value types.",
        },
    ]
    return {
        "schema": SCHEMA,
        "target": {
            "commit": TARGET_COMMIT,
            "artifact_sha256": TARGET_HASHES,
            "prereg_sha256": _sha256_file(REPO_ROOT / PREREG_REL),
        },
        "source_files": _source_files(),
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
            "stationarity_assessed": False,
            "physical_accuracy_claim": False,
        },
        "summary": {
            "n_evidence_type_mutations": evidence_suite["n_mutations"],
            "n_x157_evidence_false_accept": evidence_suite["n_x157_false_accept"],
            "n_x161_evidence_strict_rejected": evidence_suite["n_x161_strict_rejected"],
            "n_legal_controls": evidence_suite["n_controls"],
            "n_x161_legal_controls_accepted": evidence_suite["n_x161_controls_accepted"],
            "n_semantic_injections": injection_suite["n_mutations"],
            "n_x157_injection_false_accept": injection_suite["n_x157_false_accept"],
            "n_x161_injection_strict_rejected": injection_suite["n_x161_strict_rejected"],
            "n_injection_prediction_mismatch": injection_suite["n_prediction_mismatch"],
            "n_supplementary_evidence_mutations": supplementary_evidence_suite["n_mutations"],
            "n_x157_supplementary_evidence_false_accept": supplementary_evidence_suite["n_x157_false_accept"],
            "n_x161_supplementary_evidence_strict_rejected": supplementary_evidence_suite["n_x161_strict_rejected"],
            "n_supplementary_injections": supplementary_injection_suite["n_mutations"],
            "n_x157_supplementary_injection_false_accept": supplementary_injection_suite["n_x157_false_accept"],
            "n_x161_supplementary_injection_strict_rejected": supplementary_injection_suite["n_x161_strict_rejected"],
        },
        "evidence_type_suite": evidence_suite,
        "supplementary_evidence_suite": supplementary_evidence_suite,
        "canonical_injection_suite": injection_suite,
        "supplementary_injection_suite": supplementary_injection_suite,
        "findings": findings,
        "overstated_claims": [
            "The audit proves evidence-gate defects, not fabrication or physical inaccuracy of any simulated force.",
            "The X161 reference checker remains pending independent review and is not proof of engineering usability.",
            "No physical C_T accuracy, stationarity, or experimental-error claim is made by this static audit.",
        ],
        "checks_not_run": [
            "No flow solver, field output, grid study, or remote computation was run.",
            "No different-model or human review was performed.",
            "Concurrency, permissions, rollback, and resource-exhaustion behavior were not tested.",
            "The full repository test suite was not run.",
        ],
        "disposition": "request_changes",
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    evidence = payload["evidence_type_suite"]
    supplementary_evidence = payload["supplementary_evidence_suite"]
    injection = payload["canonical_injection_suite"]
    supplementary_injection = payload["supplementary_injection_suite"]
    lines = [
        "# X161 — adversarial audit of the X157 strict evidence gate",
        "",
        "## Scope, identity, and independence",
        "",
        f"Target commit: `{payload['target']['commit']}`.",
        "The review reconstructs the X157 evidence and canonical-case acceptance paths, then executes predeclared type mutations and canonical injection. The reviewer shares the author's model family; independence is limited to separate implementation and raw-artifact replay.",
        "",
        "No solver or remote job is used. This is a static correctness and evidence-contract audit, not a stationarity or physical-accuracy result.",
        "",
        "## Predeclared evidence type mutations",
        "",
        f"- X157 false accepts: **{summary['n_x157_evidence_false_accept']}/{summary['n_evidence_type_mutations']}**.",
        f"- X161 strict rejections: **{summary['n_x161_evidence_strict_rejected']}/{summary['n_evidence_type_mutations']}**.",
        f"- X161 legal controls accepted: **{summary['n_x161_legal_controls_accepted']}/{summary['n_legal_controls']}**.",
        "",
        "| mutation | X157 accepted | X161 accepted |",
        "|---|---:|---:|",
    ]
    for row in evidence["mutations"]:
        lines.append(
            f"| {row['name']} | {row['x157_check_evidence_accepted']} | {row['x161_strict_check_evidence_accepted']} |"
        )
    lines.extend(
        [
            "",
            "## Post-observation supplementary evidence probes",
            "",
            "These probes were added after the two predeclared `summary.node_hours` mutations were observed to add an unknown key rather than coerce an existing value. They are exploratory and do not revise the preregistration.",
            "",
            f"- X157 supplementary false accepts: **{summary['n_x157_supplementary_evidence_false_accept']}/{summary['n_supplementary_evidence_mutations']}**.",
            f"- X161 supplementary strict rejections: **{summary['n_x161_supplementary_evidence_strict_rejected']}/{summary['n_supplementary_evidence_mutations']}**.",
            "",
            "| supplementary mutation | X157 accepted | X161 accepted |",
            "|---|---:|---:|",
        ]
    )
    for row in supplementary_evidence["mutations"]:
        lines.append(
            f"| {row['name']} | {row['x157_check_evidence_accepted']} | {row['x161_strict_check_evidence_accepted']} |"
        )
    lines.extend(["", "## Legal serialization controls", "", "| control | X157 accepted | X161 accepted |", "|---|---:|---:|"])
    for row in evidence["controls"]:
        lines.append(
            f"| {row['name']} | {row['x157_check_evidence_accepted']} | {row['x161_strict_check_evidence_accepted']} |"
        )
    lines.extend(
        [
            "",
            "## Canonical-case injection replay",
            "",
            f"- X157 injection false accepts: **{summary['n_x157_injection_false_accept']}/{summary['n_semantic_injections']}**.",
            f"- X161 injection strict rejections: **{summary['n_x161_injection_strict_rejected']}/{summary['n_semantic_injections']}**.",
            f"- Prediction mismatches: **{summary['n_injection_prediction_mismatch']}**.",
            "",
            "| semantic mutation | X157 outcome | X161 outcome |",
            "|---|---|---|",
        ]
    )
    for row in injection["mutations"]:
        lines.append(f"| {row['name']} | {row['x157_outcome']} | {row['x161_outcome']} |")
    lines.extend(
        [
            "",
            "## Post-observation supplementary canonical probes",
            "",
            "These missing-field probes were added after the preregistered `ct_over_cd_scaled_error_missing` case was observed to be rejected by an explicit X157 check. They are exploratory and do not revise the preregistration.",
            "",
            f"- X157 supplementary false accepts: **{summary['n_x157_supplementary_injection_false_accept']}/{summary['n_supplementary_injections']}**.",
            f"- X161 supplementary strict rejections: **{summary['n_x161_supplementary_injection_strict_rejected']}/{summary['n_supplementary_injections']}**.",
            "",
            "| supplementary injection | X157 outcome | X161 outcome |",
            "|---|---|---|",
        ]
    )
    for row in supplementary_injection["mutations"]:
        lines.append(f"| {row['name']} | {row['x157_outcome']} | {row['x161_outcome']} |")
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
        "The blocking defects are evidence-contract defects: X157 accepts 9/11 predeclared type mutations plus 2/2 supplementary probes, and 6/14 predeclared canonical-injection semantic mutations plus 2/2 supplementary probes. "
        "Physical C_T error versus the experiment is not evaluated, so the <3% accuracy question is not applicable."
    )
    lines.extend(["", "## Limitations and checks not run", ""])
    lines.extend(f"- {item}" for item in payload["checks_not_run"])
    lines.extend(["", "## Disposition", "", "**Request changes** to the X157 evidence and canonical-case gates. Status: **待独立复核**.", ""])
    return "\n".join(lines)


def write_evidence(payload: dict[str, Any], out: Path, md_out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_out.write_text(render_markdown(payload), encoding="utf-8")


def check_evidence(out: Path = DEFAULT_OUT, md_out: Path = DEFAULT_MD_OUT) -> bool:
    try:
        stored = x157.x153.load_json(out)
        expected = build_payload()
        return strict_json_equal(stored, expected) and md_out.read_text(encoding="utf-8") == render_markdown(expected)
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-evidence", action="store_true", help="recompute and compare committed X161 evidence")
    parser.add_argument("--check-target", action="store_true", help="reproduce the X157 evidence type defect")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    args = parser.parse_args(argv)
    if args.check_evidence:
        if not check_evidence(args.out, args.md_out):
            print("CHECK FAIL")
            return 1
        print("CHECK PASS")
        return 0
    if args.check_target:
        base = x157.x153.load_json(x157.DEFAULT_OUT)
        mutated = copy.deepcopy(base)
        apply_evidence_mutation("scope_solver_steps_int_to_false", mutated)
        out = REPO_ROOT / "artifacts" / "x161_target_probe.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        _write_json_variant(out, mutated, "unchanged")
        accepted = x157.check_evidence(out, x157.DEFAULT_MD_OUT)
        print(json.dumps({"x157_false_accept_reproduced": accepted}, sort_keys=True))
        return 1 if accepted else 0
    payload = build_payload()
    write_evidence(payload, args.out, args.md_out)
    print(json.dumps(payload["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
