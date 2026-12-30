"""X256: audit residual benchmark_meta decision-declaration injection in X252."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from tools.suboff_accuracy import x235_x231_output_binding_audit as x235
from tools.suboff_accuracy import x252_x235_coherent_schema_audit as x252

ROOT = Path(__file__).resolve().parents[2]
PREREG = ROOT / "docs/suboff_accuracy/X256_prereg.json"
DEFAULT_JSON = ROOT / "docs/suboff_accuracy/X256_x252_meta_schema_audit.json"
DEFAULT_MD = ROOT / "docs/suboff_accuracy/X256_x252_meta_schema_audit.md"
X252_TOOL = ROOT / "tools/suboff_accuracy/x252_x235_coherent_schema_audit.py"
X252_TEST = ROOT / "tools/suboff_accuracy/x252_test_x235_coherent_schema_audit.py"
X252_EVIDENCE = ROOT / "docs/suboff_accuracy/X252_x235_coherent_schema_audit.json"
X235_TOOL = ROOT / "tools/suboff_accuracy/x235_x231_output_binding_audit.py"

SCHEMA = "suboff-accuracy/x256/x252-meta-schema-audit/v1"
REVIEWED_X252_COMMIT = "4ccc3796e24141c7776b4cc7174cce2856cb9724"
MUTATION_NAMES = (
    "meta_engineering_acceptance",
    "meta_independent_verdict",
    "meta_reference_qualification",
    "meta_stationarity_status",
)
CONTROL_NAMES = (
    "canonical_safe_merge",
    "json_roundtrip",
    "reordered_keys",
    "runner_carried_prefix",
    "one_then_three_chunks",
    "benign_audit_note",
)
CANONICAL_META_KEYS = frozenset(
    {
        "L_max_m",
        "anchor",
        "anchor_RT_N",
        "anchor_source_citation",
        "anchor_speed_kn",
        "anchor_speed_mps",
        "chunks",
        "ct_reference",
        "ct_reference_formula",
        "ct_reference_registry",
        "ct_reference_source",
        "device",
        "grid",
        "grid_shape",
        "hull_configuration",
        "hull_length_lu",
        "hull_type",
        "mesh_source",
        "n_series_samples",
        "nu_m2_s",
        "re_anchor",
        "re_anchor_formula",
        "resolved_reynolds",
        "rho_kg_m3",
        "run_id",
        "steps",
        "window_start_steps",
        "wsa_m2",
    }
)
ALLOWED_META_EXTRA_KEYS = frozenset({"audit_note"})
TARGET_SHA256 = {
    "tools/suboff_accuracy/x252_x235_coherent_schema_audit.py": "9a701687453a66761d63bef862df22c06b2ee94ab02208a08eae096ae25f2d10",
    "tools/suboff_accuracy/x252_test_x235_coherent_schema_audit.py": "6c66fac4fb7908e0e9ec23909e6a14db5aeea1e692d5c7405af96e6c5c00824c",
    "docs/suboff_accuracy/X252_x235_coherent_schema_audit.json": "a53c9ef05b7a1a36720eee33cb267eb447c001021298c954131459621b23c6c6",
    "tools/suboff_accuracy/x235_x231_output_binding_audit.py": "15fc1b2567e79cc5fd9dd1f3236cba4126ed7afd2b8bf3528bcbdd029ac64f54",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def verify_target_sources() -> None:
    for relative, expected in TARGET_SHA256.items():
        path = ROOT / relative
        if not path.is_file():
            raise ValueError(f"target source is missing: {relative}")
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(f"target source hash mismatch: {relative}")


def _verify_prereg() -> dict[str, Any]:
    prereg = json.loads(PREREG.read_text(encoding="utf-8"))
    if prereg.get("lane") != "X256" or prereg.get("kind") != "audit":
        raise ValueError("X256 preregistration lane/kind mismatch")
    if prereg.get("target_commit") != REVIEWED_X252_COMMIT:
        raise ValueError("X256 preregistration target commit mismatch")
    if tuple(prereg.get("mutations", ())) != MUTATION_NAMES:
        raise ValueError("preregistered mutation set differs from implementation")
    if tuple(prereg.get("controls", ())) != CONTROL_NAMES:
        raise ValueError("preregistered control set differs from implementation")
    return prereg


def _load_inputs() -> dict[str, Any]:
    return x252._load_inputs()


def _safe_merge(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    merged, _ = x252.x231.merge_resume_artifacts(previous, current)
    return merged


def _mutate_current(base: dict[str, Any], name: str) -> tuple[dict[str, Any], str, Any]:
    values = {
        "meta_engineering_acceptance": ("engineering_acceptance", True),
        "meta_independent_verdict": ("independent_verdict", "PASS"),
        "meta_reference_qualification": ("reference_qualification", "QUALIFIED"),
        "meta_stationarity_status": ("stationarity_status", "PASS"),
    }
    if name not in values:
        raise ValueError(f"unknown mutation: {name}")
    key, value = values[name]
    mutated = copy.deepcopy(base)
    mutated["benchmark_meta"][key] = value
    return mutated, key, value


def _meta_key_errors(artifact: dict[str, Any], label: str) -> list[str]:
    meta = artifact.get("benchmark_meta")
    if not isinstance(meta, dict):
        return [f"{label}.benchmark_meta: must be an object"]
    keys = set(meta)
    allowed = CANONICAL_META_KEYS | ALLOWED_META_EXTRA_KEYS
    errors = [f"{label}.benchmark_meta.{key}: missing" for key in sorted(CANONICAL_META_KEYS - keys)]
    errors.extend(
        f"{label}.benchmark_meta.{key}: unbound extra key"
        for key in sorted(keys - allowed)
    )
    return errors


def strict_validate_residual_meta(
    previous: dict[str, Any],
    current: dict[str, Any],
    merged: dict[str, Any],
    current_meta: dict[str, Any] | None = None,
    current_config: dict[str, Any] | None = None,
) -> list[str]:
    """X252 plus an exact benchmark_meta key contract with one benign extension."""

    errors = x252.strict_validate_coherent_schema(
        previous, current, merged, current_meta, current_config
    )
    if errors:
        return errors
    errors.extend(_meta_key_errors(previous, "previous"))
    errors.extend(_meta_key_errors(current, "current"))
    errors.extend(_meta_key_errors(merged, "merged"))
    return list(dict.fromkeys(errors))


def _mutation_case(inputs: dict[str, Any], name: str) -> dict[str, Any]:
    previous = inputs["previous"]
    current, key, value = _mutate_current(inputs["raw_current"], name)
    merged = _safe_merge(previous, current)
    x235_errors = x235.strict_validate_merged_artifact(previous, current, merged)
    x252_errors = x252.strict_validate_coherent_schema(previous, current, merged)
    strict_errors = strict_validate_residual_meta(previous, current, merged)
    persisted = merged["benchmark_meta"].get(key) == value
    return {
        "name": name,
        "path": f"benchmark_meta.{key}",
        "value": value,
        "x235_errors": x235_errors,
        "x235_accepted": not x235_errors,
        "x252_errors": x252_errors,
        "x252_accepted": not x252_errors,
        "persisted_in_merged": persisted,
        "strict_errors": strict_errors,
        "strict_rejected": bool(strict_errors),
    }


def _control_case(
    inputs: dict[str, Any], case: tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]
) -> dict[str, Any]:
    name, previous, current, merged = case
    x235_errors = x235.strict_validate_merged_artifact(previous, current, merged)
    x252_errors = x252.strict_validate_coherent_schema(previous, current, merged)
    strict_errors = strict_validate_residual_meta(previous, current, merged)
    return {
        "name": name,
        "x235_errors": x235_errors,
        "x235_accepted": not x235_errors,
        "x252_errors": x252_errors,
        "x252_accepted": not x252_errors,
        "strict_errors": strict_errors,
        "strict_accepted": not strict_errors,
        "n_samples": len(merged["ct_time_series"]),
    }


def _findings() -> list[dict[str, Any]]:
    return [
        {
            "id": "X256-F1",
            "severity": "high",
            "title": "X252 leaves decision-bearing benchmark_meta keys unbound",
            "evidence": {"mutations": list(MUTATION_NAMES)},
            "impact": "A coherent resume artifact can persist acceptance, verdict, reference-qualification, or stationarity declarations that no gate computed or bound.",
            "remediation": "Apply the X256 strict residual meta-key gate, or extend X252 with the same canonical-plus-audit_note key contract.",
        }
    ]


def build_evidence(inputs: dict[str, Any] | None = None) -> dict[str, Any]:
    prereg = _verify_prereg()
    verify_target_sources()
    if inputs is None:
        inputs = _load_inputs()
    mutations = [_mutation_case(inputs, name) for name in MUTATION_NAMES]
    controls_by_name = {case[0]: case for case in x252._control_cases(inputs)}
    controls = [_control_case(inputs, controls_by_name[name]) for name in CONTROL_NAMES]
    summary = {
        "mutation_total": len(mutations),
        "x235_false_accepts": sum(row["x235_accepted"] for row in mutations),
        "x252_false_accepts": sum(row["x252_accepted"] for row in mutations),
        "persisted_output_mutations": sum(row["persisted_in_merged"] for row in mutations),
        "x256_strict_rejections": sum(row["strict_rejected"] for row in mutations),
        "legal_control_total": len(controls),
        "x235_legal_accepts": sum(row["x235_accepted"] for row in controls),
        "x252_legal_accepts": sum(row["x252_accepted"] for row in controls),
        "x256_strict_legal_accepts": sum(row["strict_accepted"] for row in controls),
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }
    expected_summary = {
        "mutation_total": 4,
        "x235_false_accepts": 4,
        "x252_false_accepts": 4,
        "persisted_output_mutations": 4,
        "x256_strict_rejections": 4,
        "legal_control_total": 6,
        "x235_legal_accepts": 6,
        "x252_legal_accepts": 6,
        "x256_strict_legal_accepts": 6,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }
    source_files = {
        _relative(path): _sha256(path)
        for path in (
            X252_TOOL,
            X252_TEST,
            X252_EVIDENCE,
            X235_TOOL,
            Path(__file__),
            ROOT / "tools/suboff_accuracy/x256_test_x252_meta_schema_audit.py",
            PREREG,
        )
    }
    return {
        "schema": SCHEMA,
        "target": "X252",
        "reviewed_target_commit": REVIEWED_X252_COMMIT,
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_C_T_claim": False,
            "threat_model": "Coherent decision-declaration injection into current.benchmark_meta with a safe recomputed merge.",
        },
        "summary": summary,
        "expected_summary": expected_summary,
        "prediction_match": summary == expected_summary,
        "mutation_audit": mutations,
        "legal_controls": controls,
        "findings": _findings(),
        "source_files": dict(sorted(source_files.items())),
        "prereg_sha256": _sha256(PREREG),
        "independence_limitations": [
            "The same executor performed the audit; no second model or human repeated it.",
            "The audit exercises the Python artifact contract, not filesystem races or solver physics.",
            "The real X252 evidence snapshot is read in place; no production file is modified.",
        ],
        "overstated_claims_avoided": [
            "No archived C_T is claimed accurate or stationary.",
            "No mutation is claimed to prove that original archived data were fabricated.",
            "No claim is made that the strict gate detects transient mutate-and-restore races.",
        ],
        "checks_not_run": [
            "flow-solver execution",
            "remote compute",
            "AFF-1 experimental accuracy comparison",
            "filesystem TOCTOU stress",
            "independent human review",
        ],
        "disposition": "request_changes_to_X252_benchmark_meta_schema",
        "target_gate_pass": summary["x235_false_accepts"] == 0 and summary["x252_false_accepts"] == 0,
        "strict_gate_pass": (
            summary["x256_strict_rejections"] == 4
            and summary["x256_strict_legal_accepts"] == 6
            and summary["persisted_output_mutations"] == 4
        ),
    }


def validate_evidence(value: Any) -> list[str]:
    try:
        expected = build_evidence()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [f"cannot rebuild canonical evidence: {exc}"]
    return x235._strict_json_equal(value, expected, "evidence")


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X256 — X252 residual benchmark_meta schema-injection audit",
        "",
        "**Disposition: REQUEST_CHANGES；待异模型独立复核。**",
        "",
        "## 1. Case, contract, and reference qualification",
        "",
        f"The reviewed target is X252 commit `{payload['reviewed_target_commit']}`. X252 extends X235 with canonical key sets for the artifact top level, `result`, `configuration`, and `benchmark_meta.chunks`, but it does not constrain the `benchmark_meta` key set itself. The four archived inputs are computational evidence, not experimental reference data; this audit makes no physical C_T accuracy claim.",
        "",
        "## 2. Method",
        "",
        "Four preregistered mutations inject decision-bearing declarations into `current.benchmark_meta`, recompute the safe resume merge, and replay X235, X252, and the X256 strict residual gate. Six existing X252 legal controls verify that canonical data, serialization/order changes, resume modes, and the benign `audit_note` extension remain accepted.",
        "",
        "## 3. Results",
        "",
        f"- X235 false accepts: **{summary['x235_false_accepts']}/4**; X252 false accepts: **{summary['x252_false_accepts']}/4**; persisted mutations: **{summary['persisted_output_mutations']}/4**.",
        f"- X256 strict rejections: **{summary['x256_strict_rejections']}/4**; legal controls accepted: **{summary['x256_strict_legal_accepts']}/6**.",
        f"- Prediction match: **{payload['prediction_match']}**; target gate pass: **{payload['target_gate_pass']}**; strict gate pass: **{payload['strict_gate_pass']}**.",
        "",
        "| mutation | injected path | X235 | X252 | persisted | X256 strict |",
        "|---|---|---|---|---|---|",
    ]
    for row in payload["mutation_audit"]:
        lines.append(
            f"| {row['name']} | `{row['path']}` | {'accept' if row['x235_accepted'] else 'reject'} | {'accept' if row['x252_accepted'] else 'reject'} | {row['persisted_in_merged']} | {'reject' if row['strict_rejected'] else 'accept'} |"
        )
    lines.extend(
        [
            "",
            "## 4. Severity-ranked findings",
            "",
        ]
    )
    for finding in payload["findings"]:
        lines.append(
            f"- **{finding['id']} {finding['severity']} — {finding['title']}** Impact: {finding['impact']} Remediation: {finding['remediation']}"
        )
    lines.extend(
        [
            "",
            "## 5. Error criterion",
            "",
            "No C_T experimental baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are exact preregistered counts: 4/4 target false accepts and persistence, 4/4 strict rejections, and 6/6 legal-control acceptances.",
            "",
            "## 6. Checks performed and not run",
            "",
            "- Performed: source review; four coherent meta-key injections; six legal controls; strict residual gate implementation; deterministic evidence generation.",
            "- Not run: solver steps, remote compute, GPU, physical C_T, stationarity, grid convergence, filesystem TOCTOU stress, and independent human review.",
            "",
            "## 7. Independence and overstated claims",
            "",
            "- Same-executor audit; independent verification remains pending.",
            "- The result identifies a contract gap, not fabricated archived data.",
            "- The strict gate is fail-closed for the pinned X252 schema plus the explicit benign `audit_note` extension; future schema additions require an audited update.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="regenerate JSON and Markdown evidence")
    mode.add_argument("--check", nargs="?", const=str(DEFAULT_JSON), help="validate evidence (default: canonical JSON)")
    args = parser.parse_args(argv)
    if args.write:
        payload = build_evidence()
        _write_json(DEFAULT_JSON, payload)
        DEFAULT_MD.write_text(render_markdown(payload), encoding="utf-8")
        print(json.dumps({"ok": payload["prediction_match"] and payload["strict_gate_pass"], "summary": payload["summary"]}, sort_keys=True))
        return 0 if payload["prediction_match"] and payload["strict_gate_pass"] else 1
    path = Path(args.check)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        errors = validate_evidence(value)
    except (OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"ok": False, "errors": [str(exc)]}, ensure_ascii=False))
        return 1
    print(json.dumps({"ok": not errors, "errors": errors}, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
