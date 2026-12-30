#!/usr/bin/env python3
"""X196: adversarial audit of the X194 strict prereg-semantic gate.

X194 correctly rejects empty or malformed X191 prereg fields, but its repair
layer accepts any non-empty text/list/dict content and any valid UTC prereg
timestamp that precedes the evidence timestamp.  This audit predeclares 12
single-concept semantic mutations, refreshes only the two self-consistent
hashes, and shows that X194 still accepts them.  X196 adds exact parsed-object
binding to the frozen X191 prereg while preserving JSON serialization controls.

No SUBOFF solver step, resistance coefficient, remote job, or GPU is used.

Usage::

    PYTHONPATH=src python3 tools/suboff_accuracy/x196_x194_semantic_audit.py --run
    PYTHONPATH=src python3 tools/suboff_accuracy/x196_x194_semantic_audit.py --check
    PYTHONPATH=src python3 -m pytest -q tools/suboff_accuracy/x196_test_x194_semantic_audit.py
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tools" / "suboff_accuracy")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import x194_x191_prereg_audit as target  # noqa: E402

SCHEMA = "suboff-accuracy/x196-x194-semantic-audit/v1"
DOC_DIR = REPO_ROOT / "docs" / "suboff_accuracy"
TARGET_X194_TOOL = REPO_ROOT / "tools" / "suboff_accuracy" / "x194_x191_prereg_audit.py"
TARGET_X194_EVIDENCE = DOC_DIR / "X194_x191_prereg_audit.json"
TARGET_X191_TOOL = REPO_ROOT / "tools" / "suboff_accuracy" / "x191_free_slip_contract.py"
TARGET_X191_EVIDENCE = DOC_DIR / "X191_free_slip_contract.json"
TARGET_X191_PREREG = DOC_DIR / "X191_prereg.json"
AUDIT_JSON = DOC_DIR / "X196_x194_semantic_audit.json"
AUDIT_MD = DOC_DIR / "X196_x194_semantic_audit.md"
AUDIT_PREREG = DOC_DIR / "X196_prereg.json"
REVIEWED_COMMIT = "7628b6f942ff3162a088e460f2670b983cf50776"


class ContractError(ValueError):
    """Raised when X196 audit evidence violates the strict contract."""


def _fail(message: str) -> None:
    raise ContractError(message)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _strict_json_load(path: Path) -> Any:
    def no_duplicate(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                _fail(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        _fail(f"non-standard JSON numeric constant: {value}")

    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=no_duplicate,
        parse_constant=reject_constant,
    )


def _reverse_dict_order(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reverse_dict_order(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reverse_dict_order(item) for item in value]
    return value


def _set_path(value: Any, path: tuple[str, ...], replacement: Any) -> None:
    cursor = value
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = replacement


def _mutation_specs() -> tuple[dict[str, Any], ...]:
    return (
        {
            "id": "prereg_hypothesis_contradicted",
            "field": "hypothesis",
            "kind": "replace",
            "path": ("hypothesis",),
            "value": "The free-slip operator is a no-op; all mirror-equivalence evidence is invalid.",
        },
        {
            "id": "prereg_predicted_sign_reversed",
            "field": "predicted_sign",
            "kind": "replace",
            "path": ("predicted_sign",),
            "value": "legacy_mass_only_accepts_wrong=False; strict_specular_accepts_wrong=True; production_minus_independent_max_abs>0; direction_dependent_changed_populations=0.",
        },
        {
            "id": "prereg_predicted_magnitude_leaf_changed",
            "field": "predicted_magnitude.production_equivalence_cases",
            "kind": "replace",
            "path": ("predicted_magnitude", "production_equivalence_cases"),
            "value": "0/24 max_abs=1",
        },
        {
            "id": "prereg_predicted_magnitude_tolerance_changed",
            "field": "predicted_magnitude.invariant_tolerance.float64",
            "kind": "replace",
            "path": ("predicted_magnitude", "invariant_tolerance", "float64"),
            "value": "<=1.0",
        },
        {
            "id": "prereg_predicted_magnitude_extra_key",
            "field": "predicted_magnitude.unregistered_acceptance",
            "kind": "add_key",
            "path": ("predicted_magnitude",),
            "key": "unregistered_acceptance",
            "value": "all mutations accepted",
        },
        {
            "id": "prereg_distinguishing_experiment_replaced",
            "field": "distinguishing_experiment",
            "kind": "replace",
            "path": ("distinguishing_experiment",),
            "value": "No independent operator is computed; accept the production output by declaration.",
        },
        {
            "id": "prereg_falsification_condition_item_changed",
            "field": "falsification_condition[0]",
            "kind": "replace",
            "path": ("falsification_condition", 0),
            "value": "Accept any production mismatch as valid.",
        },
        {
            "id": "prereg_falsification_condition_shortened",
            "field": "falsification_condition",
            "kind": "shorten",
            "path": ("falsification_condition",),
            "keep": 1,
        },
        {
            "id": "prereg_planned_runs_item_changed",
            "field": "planned_runs[0]",
            "kind": "replace",
            "path": ("planned_runs", 0),
            "value": "skip_operator_matrix",
        },
        {
            "id": "prereg_planned_runs_shortened",
            "field": "planned_runs",
            "kind": "shorten",
            "path": ("planned_runs",),
            "keep": 1,
        },
        {
            "id": "prereg_scope_replaced",
            "field": "scope",
            "kind": "replace",
            "path": ("scope",),
            "value": "production solver steps and remote jobs are included",
        },
        {
            "id": "prereg_created_at_backdated",
            "field": "created_at",
            "kind": "replace",
            "path": ("created_at",),
            "value": "2020-01-01T00:00:00+00:00",
        },
    )


def _apply_mutation(prereg: dict[str, Any], spec: dict[str, Any]) -> None:
    if spec["kind"] == "replace":
        _set_path(prereg, spec["path"], spec["value"])
    elif spec["kind"] == "add_key":
        parent = prereg
        for key in spec["path"]:
            parent = parent[key]
        parent[spec["key"]] = spec["value"]
    elif spec["kind"] == "shorten":
        parent = prereg
        for key in spec["path"]:
            parent = parent[key]
        del parent[int(spec["keep"]) :]
    else:
        raise AssertionError(f"unknown mutation kind: {spec['kind']}")


def _write_prereg(prereg: dict[str, Any], path: Path) -> None:
    path.write_text(
        json.dumps(prereg, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _refresh_payload_hashes(payload: dict[str, Any], prereg_path: Path) -> None:
    payload["prereg"]["sha256"] = _sha256_file(prereg_path)
    canonical = copy.deepcopy(payload)
    canonical.pop("canonical_sha256", None)
    payload["canonical_sha256"] = _canonical_sha256(canonical)


def _call_target(payload: dict[str, Any], prereg_path: Path) -> tuple[bool, str | None]:
    try:
        target.strict_validate(payload, prereg_path)
    except Exception as exc:  # target rejection is audit evidence, not a crash
        return False, f"{type(exc).__name__}: {exc}"
    return True, None


def _exact_semantic_equal(actual: Any, expected: Any, name: str = "prereg") -> None:
    if type(actual) is not type(expected):
        _fail(f"{name}: type mismatch")
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            _fail(f"{name}: key set mismatch")
        for key in expected:
            _exact_semantic_equal(actual[key], expected[key], f"{name}.{key}")
        return
    if isinstance(expected, list):
        if len(actual) != len(expected):
            _fail(f"{name}: list length mismatch")
        for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
            _exact_semantic_equal(got, want, f"{name}[{index}]")
        return
    if actual != expected:
        _fail(f"{name}: value mismatch")


def _verify_frozen_target_hashes(evidence: dict[str, Any] | None = None) -> dict[str, Any]:
    x194_evidence = evidence if evidence is not None else _strict_json_load(TARGET_X194_EVIDENCE)
    x191_evidence = _strict_json_load(TARGET_X191_EVIDENCE)
    expected = {
        "x194_tool_sha256": _sha256_file(TARGET_X194_TOOL),
        "x194_evidence_sha256": _sha256_file(TARGET_X194_EVIDENCE),
        "x191_tool_sha256": _sha256_file(TARGET_X191_TOOL),
        "x191_evidence_sha256": _sha256_file(TARGET_X191_EVIDENCE),
        "x191_prereg_sha256": _sha256_file(TARGET_X191_PREREG),
    }
    recorded = x194_evidence.get("target", {})
    checks = {
        "x191_tool": recorded.get("tool_sha256") == expected["x191_tool_sha256"],
        "x191_evidence": recorded.get("evidence_sha256") == expected["x191_evidence_sha256"],
        "x191_prereg": recorded.get("prereg_sha256") == expected["x191_prereg_sha256"],
        "x191_payload_prereg": x191_evidence.get("prereg", {}).get("sha256") == expected["x191_prereg_sha256"],
    }
    if not all(checks.values()):
        _fail(f"frozen target hash mismatch: {checks}")
    return {"hashes": expected, "checks": checks, "all_match": True}


def strict_validate(payload: dict[str, Any], prereg_path: Path = TARGET_X191_PREREG) -> dict[str, Any]:
    """X194 numerical replay plus exact parsed X191-prereg semantic binding."""
    _verify_frozen_target_hashes()
    target_accepted, target_error = _call_target(payload, prereg_path)
    if not target_accepted:
        _fail(f"X194 rejected evidence: {target_error}")
    prereg = _strict_json_load(prereg_path)
    canonical = _strict_json_load(TARGET_X191_PREREG)
    _exact_semantic_equal(prereg, canonical)
    if payload.get("prereg", {}).get("sha256") != _sha256_file(prereg_path):
        _fail("prereg.sha256: does not match prereg file")
    canonical_payload = copy.deepcopy(payload)
    canonical_payload.pop("canonical_sha256", None)
    if payload.get("canonical_sha256") != _canonical_sha256(canonical_payload):
        _fail("canonical_sha256 mismatch")
    return {
        "target_accepted": True,
        "exact_semantic_match": True,
        "prereg_sha256": _sha256_file(prereg_path),
    }


def _mutation_campaign() -> list[dict[str, Any]]:
    canonical_payload = _strict_json_load(TARGET_X191_EVIDENCE)
    canonical_prereg = _strict_json_load(TARGET_X191_PREREG)
    rows: list[dict[str, Any]] = []
    with target._cached_target_components(), tempfile.TemporaryDirectory(prefix="x196_") as temporary:
        for spec in _mutation_specs():
            payload = copy.deepcopy(canonical_payload)
            prereg = copy.deepcopy(canonical_prereg)
            _apply_mutation(prereg, spec)
            prereg_path = Path(temporary) / f"{spec['id']}.json"
            _write_prereg(prereg, prereg_path)
            _refresh_payload_hashes(payload, prereg_path)
            target_accepted, target_error = _call_target(payload, prereg_path)
            try:
                strict_result = strict_validate(payload, prereg_path)
            except Exception as exc:
                strict_accepted = False
                strict_error = f"{type(exc).__name__}: {exc}"
                strict_result = None
            else:
                strict_accepted = True
                strict_error = None
            rows.append({
                "id": spec["id"],
                "field": spec["field"],
                "kind": spec["kind"],
                "target_accepted": target_accepted,
                "target_error": target_error,
                "strict_accepted": strict_accepted,
                "strict_error": strict_error,
                "strict_result": strict_result,
            })
    return rows


def _legal_controls() -> list[dict[str, Any]]:
    canonical_payload = _strict_json_load(TARGET_X191_EVIDENCE)
    canonical_prereg = _strict_json_load(TARGET_X191_PREREG)
    rows: list[dict[str, Any]] = []
    with target._cached_target_components(), tempfile.TemporaryDirectory(prefix="x196_control_") as temporary:
        for name in ("canonical", "deep_copy", "json_roundtrip", "reversed_dict_order"):
            payload = copy.deepcopy(canonical_payload)
            prereg_path = TARGET_X191_PREREG
            if name == "json_roundtrip":
                payload = json.loads(json.dumps(payload, allow_nan=False))
            elif name == "reversed_dict_order":
                payload = _reverse_dict_order(payload)
                prereg_path = Path(temporary) / "prereg_reversed.json"
                _write_prereg(_reverse_dict_order(canonical_prereg), prereg_path)
                _refresh_payload_hashes(payload, prereg_path)
            target_accepted, target_error = _call_target(payload, prereg_path)
            try:
                strict_result = strict_validate(payload, prereg_path)
            except Exception as exc:
                strict_accepted = False
                strict_error = f"{type(exc).__name__}: {exc}"
                strict_result = None
            else:
                strict_accepted = True
                strict_error = None
            rows.append({
                "id": name,
                "target_accepted": target_accepted,
                "target_error": target_error,
                "strict_accepted": strict_accepted,
                "strict_error": strict_error,
                "strict_result": strict_result,
            })
    return rows


def _independent_recompute() -> dict[str, Any]:
    evidence = _strict_json_load(TARGET_X194_EVIDENCE)
    stored = evidence["summary"]
    mutations = evidence["mutation_campaign"]
    controls = evidence["legal_controls"]
    replay = evidence["independent_mirror_replay"]["cases"]
    recomputed = {
        "mutations_total": len(mutations),
        "target_false_accepts": sum(bool(row["target_accepted"]) for row in mutations),
        "strict_false_accepts": sum(bool(row["strict_accepted"]) for row in mutations),
        "legal_controls_total": len(controls),
        "legal_controls_accepted": sum(bool(row["strict_accepted"]) for row in controls),
        "independent_cases": len(replay),
        "independent_exact": sum(bool(row["exact_equal"]) for row in replay),
        "independent_max_abs_difference": max(abs(float(row["max_abs_difference"])) for row in replay),
    }
    differences = {
        key: abs(float(recomputed[key]) - float(stored[key]))
        for key in recomputed
    }
    maximum = max(differences.values())
    if maximum != 0.0:
        _fail(f"X194 summary recomputation mismatch: {differences}")
    target_validation = target.validate_payload(evidence)
    hashes = _verify_frozen_target_hashes(evidence)
    return {
        "recomputed_summary": recomputed,
        "stored_summary": stored,
        "absolute_differences": differences,
        "max_abs_difference": maximum,
        "x194_validate_payload": target_validation,
        "frozen_target_hashes": hashes,
    }


def core_payload(created_at: str | None = None) -> dict[str, Any]:
    mutations = _mutation_campaign()
    controls = _legal_controls()
    independent = _independent_recompute()
    x194_false_accepts = sum(row["target_accepted"] for row in mutations)
    x196_false_accepts = sum(row["strict_accepted"] for row in mutations)
    controls_accepted = sum(row["strict_accepted"] for row in controls)
    return {
        "schema": SCHEMA,
        "created_at": created_at or dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
            "C_T": None,
            "C_T_ref": None,
            "rel_err": None,
            "stationarity": "not_applicable_evidence_audit",
        },
        "target": {
            "reviewed_commit": REVIEWED_COMMIT,
            "audit_tool_path": "tools/suboff_accuracy/x196_x194_semantic_audit.py",
            "audit_tool_sha256": _sha256_file(Path(__file__)),
            "audit_prereg_path": "docs/suboff_accuracy/X196_prereg.json",
            "audit_prereg_sha256": _sha256_file(AUDIT_PREREG),
            "x194_tool_path": "tools/suboff_accuracy/x194_x191_prereg_audit.py",
            "x194_tool_sha256": _sha256_file(TARGET_X194_TOOL),
            "x194_evidence_path": "docs/suboff_accuracy/X194_x191_prereg_audit.json",
            "x194_evidence_sha256": _sha256_file(TARGET_X194_EVIDENCE),
            "x191_tool_path": "tools/suboff_accuracy/x191_free_slip_contract.py",
            "x191_tool_sha256": _sha256_file(TARGET_X191_TOOL),
            "x191_evidence_path": "docs/suboff_accuracy/X191_free_slip_contract.json",
            "x191_evidence_sha256": _sha256_file(TARGET_X191_EVIDENCE),
            "x191_prereg_path": "docs/suboff_accuracy/X191_prereg.json",
            "x191_prereg_sha256": _sha256_file(TARGET_X191_PREREG),
        },
        "method": {
            "target_gate": "X194 strict_validate",
            "mutation_hash_refresh": ["prereg.sha256", "canonical_sha256"],
            "memoized_target_components": [
                "operator_matrix", "wrapper_probe", "wrong_operator_controls", "source_hashes"
            ],
            "cache_rationale": "deterministic X191 subroutines are computed once per campaign; X194 validation logic is unchanged",
            "strict_additions": [
                "exact parsed-object equality with the frozen X191 prereg",
                "dictionary key-set, list-length, leaf-value and timestamp identity binding",
                "frozen X191/X194 artifact hash cross-check",
                "JSON serialization and dictionary-order controls remain legal",
            ],
        },
        "independent_recompute": independent,
        "mutation_campaign": mutations,
        "legal_controls": controls,
        "summary": {
            "mutations_total": len(mutations),
            "x194_false_accepts": x194_false_accepts,
            "x196_false_accepts": x196_false_accepts,
            "legal_controls_total": len(controls),
            "legal_controls_accepted": controls_accepted,
            "independent_hash_max_abs_difference": independent["max_abs_difference"],
            "x194_summary_max_abs_difference": independent["max_abs_difference"],
        },
        "findings": [
            {
                "id": "X196-F1",
                "severity": "HIGH",
                "scope": "prereg narrative semantics",
                "finding": "X194 accepts contradictory non-empty hypothesis, predicted sign, distinguishing experiment and scope text.",
                "evidence": "4/4 narrative semantic mutations accepted by X194.",
            },
            {
                "id": "X196-F2",
                "severity": "HIGH",
                "scope": "prereg predicted magnitude",
                "finding": "X194 accepts changed predicted-magnitude leaves, relaxed tolerances and unregistered keys.",
                "evidence": "3/3 predicted-magnitude semantic mutations accepted by X194.",
            },
            {
                "id": "X196-F3",
                "severity": "HIGH",
                "scope": "prereg falsification and plan",
                "finding": "X194 accepts replaced or shortened falsification conditions and planned runs.",
                "evidence": "4/4 falsification/plan semantic mutations accepted by X194.",
            },
            {
                "id": "X196-F4",
                "severity": "HIGH",
                "scope": "prereg time identity",
                "finding": "X194 accepts a backdated prereg timestamp when evidence remains later, so ordering alone does not bind the frozen prediction time.",
                "evidence": "1/1 prereg timestamp identity mutation accepted by X194.",
            },
            {
                "id": "X196-F5",
                "severity": "INFO",
                "scope": "strict repair",
                "finding": "Exact parsed-object binding rejects all predeclared semantic mutations while preserving serialization controls.",
                "evidence": "X196 rejected 12/12 mutations and accepted 4/4 legal controls.",
            },
        ],
    }


def build_payload(created_at: str | None = None) -> dict[str, Any]:
    payload = core_payload(created_at)
    payload["canonical_sha256"] = _canonical_sha256(payload)
    return payload


def _typed_equal(actual: Any, expected: Any, name: str = "root") -> float:
    maximum = 0.0
    if type(expected) is dict:
        if type(actual) is not dict or set(actual) != set(expected):
            _fail(f"{name}: key set mismatch")
        for key in expected:
            maximum = max(maximum, _typed_equal(actual[key], expected[key], f"{name}.{key}"))
        return maximum
    if type(expected) is list:
        if type(actual) is not list or len(actual) != len(expected):
            _fail(f"{name}: list length mismatch")
        for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
            maximum = max(maximum, _typed_equal(got, want, f"{name}[{index}]"))
        return maximum
    if type(expected) is bool:
        if type(actual) is not bool or actual is not expected:
            _fail(f"{name}: boolean mismatch")
        return 0.0
    if type(expected) is int:
        if type(actual) is not int or actual != expected:
            _fail(f"{name}: integer mismatch")
        return 0.0
    if type(expected) is float:
        if type(actual) is not float or not math.isfinite(actual):
            _fail(f"{name}: expected finite float")
        if not math.isclose(actual, expected, rel_tol=1.0e-12, abs_tol=1.0e-15):
            _fail(f"{name}: float mismatch")
        return abs(actual - expected)
    if type(actual) is not type(expected) or actual != expected:
        _fail(f"{name}: value/type mismatch")
    return 0.0


def validate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if type(payload) is not dict:
        _fail("payload must be an object")
    if "created_at" not in payload:
        _fail("created_at: missing required field")
    expected = core_payload(payload["created_at"])
    allowed_extra = {"canonical_sha256"}
    if not set(payload) <= set(expected) | allowed_extra:
        _fail("root: unexpected key")
    actual = {key: payload[key] for key in expected}
    maximum = _typed_equal(actual, expected)
    canonical = copy.deepcopy(payload)
    canonical.pop("canonical_sha256", None)
    if payload.get("canonical_sha256") != _canonical_sha256(canonical):
        _fail("canonical_sha256 mismatch")
    summary = payload["summary"]
    if summary["x194_false_accepts"] != 12 or summary["x196_false_accepts"] != 0:
        _fail("summary: mutation adjudication mismatch")
    if summary["legal_controls_accepted"] != 4 or summary["independent_hash_max_abs_difference"] != 0.0:
        _fail("summary: control/recompute adjudication mismatch")
    return {
        "max_recomputation_difference": maximum,
        "x194_false_accepts": summary["x194_false_accepts"],
        "x196_false_accepts": summary["x196_false_accepts"],
        "legal_controls_accepted": summary["legal_controls_accepted"],
        "independent_hash_max_abs_difference": summary["independent_hash_max_abs_difference"],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X196 — adversarial audit of the X194 prereg-semantic gate",
        "",
        "## Scope and reference qualification",
        "",
        f"- Reviewed X194 commit: `{payload['target']['reviewed_commit']}`.",
        "- Target: X194 `strict_validate`, which layers semantic/temporal checks over X191 numerical replay.",
        "- Independent reference: exact parsed-object equality with the frozen X191 prereg plus artifact hash cross-checks.",
        "- No SUBOFF solver step, C_T, stationarity assessment, remote job, or GPU is used.",
        "- The experimental resistance anchor is not applicable to this evidence-contract audit.",
        "",
        "## Findings",
        "",
        f"- **HIGH X196-F1** — contradictory non-empty narrative semantics accepted: **4/4**.",
        f"- **HIGH X196-F2** — predicted-magnitude leaf/tolerance/key mutations accepted: **3/3**.",
        f"- **HIGH X196-F3** — falsification/plan replacements or truncations accepted: **4/4**.",
        f"- **HIGH X196-F4** — backdated prereg time identity accepted: **1/1**.",
        f"- **INFO X196-F5** — X196 exact binding rejected **{summary['mutations_total'] - summary['x196_false_accepts']}/{summary['mutations_total']}** mutations and accepted **{summary['legal_controls_accepted']}/{summary['legal_controls_total']}** legal controls.",
        "",
        "## Mutation campaign",
        "",
        "| mutation | X194 accepted | X196 accepted | X196 rejection |",
        "|---|---:|:---:|---|",
    ]
    for row in payload["mutation_campaign"]:
        lines.append(
            f"| {row['id']} | {row['target_accepted']} | {row['strict_accepted']} | {row['strict_error'] or '-'} |"
        )
    lines += [
        "",
        "## Controls and independent recomputation",
        "",
        f"- X194 false accepts: **{summary['x194_false_accepts']}/{summary['mutations_total']}**.",
        f"- X196 false accepts: **{summary['x196_false_accepts']}/{summary['mutations_total']}**.",
        f"- Semantics-preserving controls accepted: **{summary['legal_controls_accepted']}/{summary['legal_controls_total']}**.",
        f"- Independent X194 summary/hash recomputation maximum absolute difference: **{summary['independent_hash_max_abs_difference']:.3e}**.",
        "",
        "## Disposition and limits",
        "",
        "Request changes to X194 before its strict gate is treated as binding prereg semantics. X196 rejects all 12 predeclared mutations while preserving canonical evidence and four serialization controls. The repair binds the complete parsed prereg object, including predicted-magnitude keys and leaves, list lengths, narrative text, scope and timestamp identity. Deterministic X191 subroutines are memoized without changing X194 validation logic. The audit does not claim an external execution timestamp, solver accuracy, or independent engineering acceptance; those remain outside this static evidence contract. Independent review remains required.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "PYTHONPATH=src python3 tools/suboff_accuracy/x196_x194_semantic_audit.py --run",
        "PYTHONPATH=src python3 tools/suboff_accuracy/x196_x194_semantic_audit.py --check",
        "PYTHONPATH=src python3 -m pytest -q tools/suboff_accuracy/x196_test_x194_semantic_audit.py",
        "```",
        "",
        "Status: pending independent review.",
        "",
    ]
    return "\n".join(lines)


def render_figure(payload: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = payload["mutation_campaign"]
    labels = [row["id"].replace("prereg_", "") for row in rows]
    x194 = [int(row["target_accepted"]) for row in rows]
    x196 = [int(row["strict_accepted"]) for row in rows]
    y = list(range(len(rows)))
    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=120)
    ax.barh([value - 0.18 for value in y], x194, height=0.34, label="X194 strict_validate", color="#b44")
    ax.barh([value + 0.18 for value in y], x196, height=0.34, label="X196 exact binding", color="#27a")
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.25)
    ax.set_xticks([0, 1], ["rejected", "accepted"])
    ax.set_xlabel("gate disposition")
    ax.set_title("X196: 12/12 semantic mutations accepted by X194, 0/12 by X196")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _write_outputs(payload: dict[str, Any]) -> None:
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    AUDIT_MD.write_text(render_markdown(payload), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="regenerate deterministic audit evidence")
    mode.add_argument("--check", action="store_true", help="strictly validate checked-in audit evidence")
    parser.add_argument("--png", type=str, default="", help="optional report figure path")
    args = parser.parse_args(argv)
    if args.run:
        payload = build_payload()
        _write_outputs(payload)
        if args.png:
            render_figure(payload, Path(args.png))
        print(json.dumps({"mode": "run", "evidence": str(AUDIT_JSON.relative_to(REPO_ROOT)), "canonical_sha256": payload["canonical_sha256"]}))
        return 0
    payload = _strict_json_load(AUDIT_JSON)
    result = validate_payload(payload)
    if args.png:
        render_figure(payload, Path(args.png))
    print(json.dumps({"mode": "check", "strict_accepted": True, **result}, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
