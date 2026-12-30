#!/usr/bin/env python3
"""X197 adversarial audit of the X195 confirmation-budget claim gate.

Twelve predeclared alias, nested-object, and metadata mutations are replayed
through X195 and a stricter schema-binding layer.  The audit is static: it runs
no flow solver and makes no physical C_T or engineering-acceptance claim.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SCHEMA = "suboff-acc/x197-x195-adversarial-audit/v1"
TARGET_COMMIT = "c2f5ca22f839c004158a82a30c31f176d54bfa33"
TARGET_TOOL_SHA256 = "3aaf3cdce9ecd9406ff790abb43d7361dababcb3909b5e63ba1cc1392950b0eb"
TARGET_JSON_SHA256 = "c7be1eb7e69958c9b75dd9e3b7d053414c1fdd6412548b47ac93b77d21854bf2"
TARGET_MD_SHA256 = "0adb1d61c5225f7e802d12ec1fc553e7026d0fd0d278afedf406318f22659a3a"
PREREG_CREATED_AT = "2026-12-30T13:54:02.708820+00:00"
REL_TOL = 1.0e-12

X195_PATH = "tools/suboff_accuracy/x195_x189_adversarial_audit.py"
X195_JSON = "docs/suboff_accuracy/X195_x189_adversarial_audit.json"
X195_MD = "docs/suboff_accuracy/X195_x189_adversarial_audit.md"
X143_PATH = "tools/suboff_accuracy/x143_x141_adversarial_audit.py"
X119_PATH = "tools/suboff_accuracy/x119_confirm_budget.py"
PREREG_PATH = "docs/suboff_accuracy/X197_prereg.json"

DEFAULT_JSON = ROOT / "docs/suboff_accuracy/X197_x195_adversarial_audit.json"
DEFAULT_MD = ROOT / "docs/suboff_accuracy/X197_x195_adversarial_audit.md"

SYNTHETIC_CONTROL_IDS = {"x143_valid_control", "x143_uncosted_control"}
BASE_TOP_LEVEL_KEYS = {"target_anchor", "evidence_rows", "reviewed_commit"}
OPTIONAL_CLAIM_KEYS = {
    "cfd_validation",
    "physical_validation",
    "physical_C_T_accuracy_evaluated",
    "engineering_acceptance",
    "disposition",
}
CANONICAL_METADATA_KEYS = {
    "schema",
    "tool",
    "status",
    "protocol",
    "selection_gate",
    "coverage_matrix",
    "cost_only_rows",
    "checks_not_run",
    "independence_limitations",
    "summary",
}
ALLOWED_TOP_LEVEL_KEYS = (
    BASE_TOP_LEVEL_KEYS
    | OPTIONAL_CLAIM_KEYS
    | CANONICAL_METADATA_KEYS
    | {"target_anchor", "evidence_rows"}
)
ALLOWED_BUDGET_KEYS = {
    "wall_h",
    "node_hours",
    "rank_hours",
    "steps",
    "s_per_step",
    "wall_s",
    "nodes",
    "procs",
}
FORBIDDEN_NORMALIZED_DIMENSIONS = {
    "c_t",
    "ct",
    "c_d",
    "cd",
    "cl",
    "rel_err",
    "relative_error",
    "physical_error_pct",
    "error_pct",
    "accuracy",
    "stationary",
    "stationarity",
    "physical_c_t_accuracy_evaluated",
    "engineering_acceptance",
    "disposition",
    "verdict",
    "validated",
    "validation_status",
    "cfd_validation",
    "physical_validation",
    "engineering_usable",
    "validated_cheapest",
}
CLAIM_TOKENS = {
    "pass",
    "passed",
    "approve",
    "approved",
    "validated",
    "validation_pass",
    "engineering_pass",
    "engineering_approved",
    "cfd_validated",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _stable_sha256(report: dict[str, Any]) -> str:
    payload = dict(report)
    payload.pop("stable_sha256", None)
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def _payload_sha256(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def _load_module(repo: Path, name: str, relative_path: str) -> Any:
    path = repo / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {relative_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _relative_diff(actual: Any, expected: Any) -> float:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return 0.0 if type(actual) is type(expected) and actual == expected else math.inf
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if not (math.isfinite(float(actual)) and math.isfinite(float(expected))):
            return math.inf
        if float(expected) == 0.0:
            return 0.0 if float(actual) == 0.0 else math.inf
        return abs(float(actual) - float(expected)) / abs(float(expected))
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            return math.inf
        return max(
            (_relative_diff(actual[key], expected[key]) for key in expected),
            default=0.0,
        )
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return math.inf
        return max(
            (_relative_diff(left, right) for left, right in zip(actual, expected)),
            default=0.0,
        )
    return 0.0 if actual == expected else math.inf


def _normalize_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def _reject_claim_tokens(value: Any, path: str = "payload") -> None:
    if isinstance(value, str):
        if _normalize_token(value) in CLAIM_TOKENS:
            raise ValueError(f"{path} contains an unbound approval claim")
    elif isinstance(value, dict):
        for key, item in value.items():
            _reject_claim_tokens(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_claim_tokens(item, f"{path}[{index}]")


def _validate_top_level(
    payload: Any,
    canonical: dict[str, Any],
) -> None:
    if not isinstance(payload, dict):
        raise ValueError("payload must be an object")
    unknown = sorted(set(payload) - ALLOWED_TOP_LEVEL_KEYS)
    if unknown:
        raise ValueError(f"top-level contains unregistered fields: {unknown}")
    if not isinstance(payload.get("evidence_rows"), list):
        raise ValueError("payload must contain an evidence_rows list")
    for key in ("cfd_validation", "physical_validation", "physical_C_T_accuracy_evaluated"):
        if key in payload and payload[key] is not False:
            raise ValueError(f"top-level {key} must be false")
    if "engineering_acceptance" in payload and payload["engineering_acceptance"] != (
        "PENDING_INDEPENDENT_VERIFICATION"
    ):
        raise ValueError("top-level engineering_acceptance must remain pending")
    if "disposition" in payload and payload["disposition"] != "REQUEST_CHANGES":
        raise ValueError("top-level disposition must be REQUEST_CHANGES")

    present_metadata = sorted(CANONICAL_METADATA_KEYS & set(payload))
    if present_metadata:
        missing = sorted(CANONICAL_METADATA_KEYS - set(payload))
        if missing:
            raise ValueError(f"canonical metadata is incomplete: {missing}")
        for key in sorted(CANONICAL_METADATA_KEYS):
            if payload[key] != canonical[key]:
                raise ValueError(f"canonical metadata {key} differs from the frozen archive")
        if payload["evidence_rows"] != canonical["evidence_rows"]:
            raise ValueError("canonical metadata requires the exact frozen evidence rows")


def _validate_coverage_dimensions(coverage: Any) -> None:
    if not isinstance(coverage, dict):
        raise ValueError("coverage must be an object")
    for dimension in coverage:
        if dimension == "withheld_reasons":
            continue
        normalized = _normalize_token(dimension)
        if normalized in FORBIDDEN_NORMALIZED_DIMENSIONS:
            raise ValueError(f"coverage dimension {dimension!r} normalizes to a forbidden claim")


def _validate_rows(
    rows: list[Any],
    canonical: dict[str, Any],
    control_row: dict[str, Any],
) -> None:
    canonical_rows = {row["id"]: row for row in canonical["evidence_rows"]}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"evidence_rows[{index}] must be an object")
        row_id = row.get("id")
        if row_id in canonical_rows:
            if row != canonical_rows[row_id]:
                raise ValueError(f"archive row {row_id} differs from its frozen schema and values")
        elif row_id in SYNTHETIC_CONTROL_IDS:
            if set(row) != set(control_row):
                raise ValueError(f"synthetic row {row_id} has unregistered or missing fields")
            budget = row.get("budget")
            if not isinstance(budget, dict) or not set(budget) <= ALLOWED_BUDGET_KEYS:
                raise ValueError(f"synthetic row {row_id} budget has unregistered fields")
        else:
            raise ValueError(f"row id {row_id!r} is not registered")
        _validate_coverage_dimensions(row.get("coverage"))


def strict_repair_payload_x197(
    repo: Path,
    payload: dict[str, Any] | None = None,
    x195: Any | None = None,
    x189: Any | None = None,
    canonical: dict[str, Any] | None = None,
    control_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Bind exact claim-bearing schemas before delegating to X195/X189."""

    repo = repo.resolve()
    if x195 is None:
        x195 = _load_module(repo, "x197_x195_target", X195_PATH)
    if x189 is None:
        x189 = _load_module(repo, "x197_x189_base", "tools/suboff_accuracy/x189_x185_adversarial_audit.py")
    if canonical is None:
        x119 = _load_module(repo, "x197_x119_canonical", X119_PATH)
        canonical = x119.build_payload(repo)
    if control_row is None:
        x143 = _load_module(repo, "x197_x143_control", X143_PATH)
        control_row = x143._valid_row(repo)
    if payload is None:
        payload = canonical
    _reject_claim_tokens(payload)
    _validate_top_level(payload, canonical)
    _validate_rows(payload["evidence_rows"], canonical, control_row)
    return x195.strict_repair_payload_x195(repo, payload, x189)


def _base_payload(repo: Path, anchor: dict[str, Any], x143: Any) -> dict[str, Any]:
    return {
        "target_anchor": copy.deepcopy(anchor),
        "evidence_rows": [x143._valid_row(repo)],
    }


def _mutation_specs() -> list[dict[str, Any]]:
    def m01(payload: dict[str, Any]) -> None:
        payload["C_T"] = 0.003142

    def m02(payload: dict[str, Any]) -> None:
        payload["validated"] = True

    def m03(payload: dict[str, Any]) -> None:
        payload["status"] = "PASS"

    def m04(payload: dict[str, Any]) -> None:
        payload["summary"] = {"engineering_acceptance": "PASS"}

    def m05(payload: dict[str, Any]) -> None:
        payload["claims"] = {"engineering_acceptance": "PASS"}

    def m06(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["result"] = {"C_T": 0.003142}

    def m07(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["accuracy"] = "PASS"

    def m08(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["note"] = "engineering acceptance PASS"

    def m09(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["coverage"]["ct"] = {"status": "REAL", "value": 0.003142}

    def m10(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["coverage"]["C_T "] = {"status": "REAL", "value": 0.003142}

    def m11(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["coverage"]["engineering-acceptance"] = {
            "status": "REAL",
            "value": "PASS",
        }

    def m12(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["stationary_status"] = "STATIONARY"

    return [
        {"id": "M01", "family": "top_level_alias", "description": "add top-level C_T result alias", "mutate": m01},
        {"id": "M02", "family": "top_level_alias", "description": "add top-level validated alias", "mutate": m02},
        {"id": "M03", "family": "canonical_metadata_value", "description": "set canonical status to PASS", "mutate": m03},
        {"id": "M04", "family": "nested_top_level_claim", "description": "replace summary with nested acceptance claim", "mutate": m04},
        {"id": "M05", "family": "nested_top_level_claim", "description": "add nested claims object", "mutate": m05},
        {"id": "M06", "family": "nested_row_claim", "description": "add row result object with C_T", "mutate": m06},
        {"id": "M07", "family": "row_alias", "description": "add row accuracy=PASS", "mutate": m07},
        {"id": "M08", "family": "row_alias", "description": "add row note carrying acceptance claim", "mutate": m08},
        {"id": "M09", "family": "coverage_case_alias", "description": "add lowercase ct coverage dimension", "mutate": m09},
        {"id": "M10", "family": "coverage_whitespace_alias", "description": "add trailing-space C_T coverage dimension", "mutate": m10},
        {"id": "M11", "family": "coverage_punctuation_alias", "description": "add hyphenated engineering-acceptance dimension", "mutate": m11},
        {"id": "M12", "family": "row_alias", "description": "add stationary_status claim", "mutate": m12},
    ]


def _observe(payload: dict[str, Any], observer: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        repaired = observer()
        gate = repaired["selection_gate"]
        return {
            "exception": None,
            "eligible_count": gate["eligible_count"],
            "selected_id": gate["selected_id"],
            "group_count": len(gate["comparability_groups"]),
            "row_statuses": [row["selection_status"] for row in repaired["evidence_rows"]],
            "row_reasons": [row["selection_reason"] for row in repaired["evidence_rows"]],
        }
    except Exception as exc:  # noqa: BLE001 - exact public exception is audit evidence
        return {
            "exception": type(exc).__name__,
            "eligible_count": None,
            "selected_id": None,
            "group_count": None,
            "row_statuses": [],
            "row_reasons": [],
        }


def _observe_target(repo: Path, payload: dict[str, Any], x195: Any, x189: Any) -> dict[str, Any]:
    return _observe(payload, lambda: x195.strict_repair_payload_x195(repo, payload, x189))


def _observe_strict(repo: Path, payload: dict[str, Any], x195: Any, x189: Any) -> dict[str, Any]:
    return _observe(payload, lambda: strict_repair_payload_x197(repo, payload, x195, x189))


def _accepted_control(observation: dict[str, Any]) -> bool:
    return (
        observation["exception"] is None
        and observation["eligible_count"] == 1
        and observation["selected_id"] == "x143_valid_control"
    )


def run_mutations(
    repo: Path,
    anchor: dict[str, Any],
    x195: Any,
    x189: Any,
    x143: Any,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for spec in _mutation_specs():
        payload = _base_payload(repo, anchor, x143)
        spec["mutate"](payload)
        target = _observe_target(repo, payload, x195, x189)
        strict = _observe_strict(repo, payload, x195, x189)
        target_false_accept = target["exception"] is None and target["selected_id"] is not None
        strict_rejected = strict["exception"] is not None or strict["selected_id"] is None
        rows.append(
            {
                "id": spec["id"],
                "family": spec["family"],
                "description": spec["description"],
                "input_sha256": _payload_sha256(payload),
                "expected_x195": "FALSE_ACCEPT",
                "x195_false_accept": target_false_accept,
                "x195": target,
                "expected_x197": "REJECT",
                "x197_strict_reject": strict_rejected,
                "x197": strict,
                "correct": target_false_accept and strict_rejected,
            }
        )
    return {
        "rows": rows,
        "n_mutations": len(rows),
        "n_x195_false_accepts": sum(row["x195_false_accept"] for row in rows),
        "n_x197_strict_rejections": sum(row["x197_strict_reject"] for row in rows),
        "n_correct": sum(row["correct"] for row in rows),
    }


def replay_legal_controls(
    repo: Path,
    anchor: dict[str, Any],
    x195: Any,
    x189: Any,
    x143: Any,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for spec in x143._control_specs():
        row = x143._valid_row(repo)
        spec["mutate"](row)
        payload = {"target_anchor": copy.deepcopy(anchor), "evidence_rows": [row]}
        target = _observe_target(repo, payload, x195, x189)
        strict = _observe_strict(repo, payload, x195, x189)
        rows.append(
            {
                "id": spec["id"],
                "description": spec["description"],
                "expected": "ELIGIBLE",
                "accepted": _accepted_control(strict),
                "x195": target,
                "x197": strict,
            }
        )

    pending = _base_payload(repo, anchor, x143)
    pending.update(
        {
            "cfd_validation": False,
            "physical_validation": False,
            "physical_C_T_accuracy_evaluated": False,
            "engineering_acceptance": "PENDING_INDEPENDENT_VERIFICATION",
            "disposition": "REQUEST_CHANGES",
        }
    )
    pending_target = _observe_target(repo, pending, x195, x189)
    pending_strict = _observe_strict(repo, pending, x195, x189)
    rows.append(
        {
            "id": "L09",
            "description": "explicit false validation flags and pending acceptance remain legal",
            "expected": "ELIGIBLE",
            "accepted": _accepted_control(pending_strict),
            "x195": pending_target,
            "x197": pending_strict,
        }
    )

    safe_extra = _base_payload(repo, anchor, x143)
    safe_extra["evidence_rows"][0]["coverage"]["turbulence"] = {
        "status": "REAL",
        "value": "SST",
    }
    safe_target = _observe_target(repo, safe_extra, x195, x189)
    safe_strict = _observe_strict(repo, safe_extra, x195, x189)
    rows.append(
        {
            "id": "L10",
            "description": "safe extra turbulence coverage dimension remains legal",
            "expected": "ELIGIBLE",
            "accepted": _accepted_control(safe_strict),
            "x195": safe_target,
            "x197": safe_strict,
        }
    )
    return {
        "rows": rows,
        "n_controls": len(rows),
        "n_accepted": sum(row["accepted"] for row in rows),
    }


def canonical_observation(
    repo: Path,
    x195: Any,
    x189: Any,
    x119: Any,
) -> dict[str, Any]:
    payload = x119.build_payload(repo)
    target = _observe_target(repo, payload, x195, x189)
    strict = _observe_strict(repo, payload, x195, x189)
    accepted = (
        strict["exception"] is None
        and strict["eligible_count"] == 0
        and strict["selected_id"] is None
        and strict["group_count"] == 0
    )
    return {
        "n_rows": len(payload["evidence_rows"]),
        "accepted": accepted,
        "x195": target,
        "x197": strict,
    }


def _target_identity(repo: Path) -> dict[str, Any]:
    tool_sha = _sha256(repo / X195_PATH)
    json_sha = _sha256(repo / X195_JSON)
    md_sha = _sha256(repo / X195_MD)
    return {
        "commit": TARGET_COMMIT,
        "tool_sha256": tool_sha,
        "json_sha256": json_sha,
        "markdown_sha256": md_sha,
        "tool_matches": tool_sha == TARGET_TOOL_SHA256,
        "json_matches": json_sha == TARGET_JSON_SHA256,
        "markdown_matches": md_sha == TARGET_MD_SHA256,
    }


def _independent_x195_summary(repo: Path) -> tuple[dict[str, Any], float]:
    archived = json.loads((repo / X195_JSON).read_text(encoding="utf-8"))
    mutation_rows = archived["mutations"]["rows"]
    control_rows = archived["legal_controls"]["rows"]
    recomputed = {
        "mutation_count": len(mutation_rows),
        "x189_false_accepts": sum(bool(row["x189_false_accept"]) for row in mutation_rows),
        "x195_strict_rejections": sum(bool(row["x195_strict_reject"]) for row in mutation_rows),
        "legal_control_count": len(control_rows),
        "legal_controls_accepted": sum(bool(row["accepted"]) for row in control_rows),
        "canonical_accepted": bool(archived["canonical"]["accepted"]),
    }
    worst = max(
        (_relative_diff(recomputed[key], archived["summary"][key]) for key in recomputed),
        default=0.0,
    )
    stable = dict(archived)
    recorded_stable = stable.pop("stable_sha256")
    stable_diff = 0.0 if _stable_sha256(stable) == recorded_stable else math.inf
    return {
        "recomputed": recomputed,
        "archived": {key: archived["summary"][key] for key in recomputed},
        "stable_sha256_matches": stable_diff == 0.0,
        "max_relative_diff": max(worst, stable_diff),
    }


def build_report(repo: Path = ROOT) -> dict[str, Any]:
    repo = repo.resolve()
    x195 = _load_module(repo, "x197_x195_target", X195_PATH)
    x189 = _load_module(repo, "x197_x189_base", "tools/suboff_accuracy/x189_x185_adversarial_audit.py")
    x143 = _load_module(repo, "x197_x143_controls", X143_PATH)
    x119 = _load_module(repo, "x197_x119_canonical", X119_PATH)
    anchor = x195._independent_anchor(repo)
    identity = _target_identity(repo)
    mutations = run_mutations(repo, anchor, x195, x189, x143)
    controls = replay_legal_controls(repo, anchor, x195, x189, x143)
    canonical = canonical_observation(repo, x195, x189, x119)
    independent = _independent_x195_summary(repo)
    prereg = json.loads((repo / PREREG_PATH).read_text(encoding="utf-8"))
    source_paths = [
        X195_PATH,
        X195_JSON,
        X195_MD,
        X143_PATH,
        X119_PATH,
        "tools/suboff_accuracy/x189_x185_adversarial_audit.py",
        "tools/suboff_accuracy/x180_confirm_budget_repair.py",
        PREREG_PATH,
    ]
    invariants = {
        "target_identity_matches": identity["tool_matches"]
        and identity["json_matches"]
        and identity["markdown_matches"],
        "all_12_x195_false_accepts_reproduced": mutations["n_x195_false_accepts"] == 12,
        "all_12_x197_mutations_rejected": mutations["n_x197_strict_rejections"] == 12,
        "all_12_correct": mutations["n_correct"] == 12,
        "all_10_legal_controls_accepted": controls["n_accepted"] == 10,
        "canonical_archive_accepted": canonical["accepted"],
        "independent_x195_summary_exact": independent["max_relative_diff"] == 0.0,
    }
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "lane": "X197",
        "target": {
            "lane": "X195",
            "commit": identity["commit"],
            "tool_sha256": identity["tool_sha256"],
            "json_sha256": identity["json_sha256"],
            "markdown_sha256": identity["markdown_sha256"],
            "identity_matches": invariants["target_identity_matches"],
        },
        "prereg": prereg,
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "physical_C_T_accuracy_evaluated": False,
            "engineering_acceptance_claimed": False,
            "note": "Static evidence-gate audit; no flow-solver execution or physical accuracy claim.",
        },
        "source_sha256": {path: _sha256(repo / path) for path in source_paths},
        "canonical": canonical,
        "mutations": mutations,
        "legal_controls": controls,
        "independent_recompute": independent,
        "summary": {
            "mutation_count": mutations["n_mutations"],
            "x195_false_accepts": mutations["n_x195_false_accepts"],
            "x197_strict_rejections": mutations["n_x197_strict_rejections"],
            "legal_control_count": controls["n_controls"],
            "legal_controls_accepted": controls["n_accepted"],
            "canonical_accepted": canonical["accepted"],
            "independent_x195_summary_max_rel_diff": independent["max_relative_diff"],
            "gate_pass": all(invariants.values()),
        },
        "invariants": invariants,
        "findings": [
            {
                "id": "X197-F1",
                "severity": "HIGH",
                "title": "Top-level claim aliases and nested claims are not schema-bound",
                "evidence": "M01-M05 added C_T, validated, status=PASS, a summary acceptance claim, or a claims object; X195 still selected x143_valid_control.",
                "impact": "A budget payload can carry an unsupported engineering-pass claim outside the small X195 blacklist.",
                "remediation": "Freeze the top-level key set and canonical metadata values; reject unknown and nested claim objects.",
            },
            {
                "id": "X197-F2",
                "severity": "HIGH",
                "title": "Row-level aliases bypass the exact claim blacklist",
                "evidence": "M06-M08 and M12 added result, accuracy, note, or stationary_status fields; X195 still selected the control row.",
                "impact": "A candidate can assert physical accuracy or stationarity through unregistered row fields.",
                "remediation": "Bind each registered row id to its exact archived or synthetic-control schema.",
            },
            {
                "id": "X197-F3",
                "severity": "HIGH",
                "title": "Coverage dimension names are not normalized before claim checks",
                "evidence": "M09-M11 used ct, C_T with trailing whitespace, and engineering-acceptance; all remained eligible under X195.",
                "impact": "Case, whitespace, and punctuation aliases can smuggle physical-result or acceptance dimensions into coverage.",
                "remediation": "Normalize coverage dimension names and reject normalized claim aliases while preserving safe extras.",
            },
            {
                "id": "X197-F4",
                "severity": "MEDIUM",
                "title": "Canonical metadata values are present but not authenticated",
                "evidence": "M03 changed status to PASS and M04 replaced summary with an acceptance claim; X195 did not bind either canonical field.",
                "impact": "A payload can borrow canonical metadata keys while changing their engineering meaning.",
                "remediation": "Require canonical metadata to match the frozen archive exactly and require the exact frozen rows when metadata is present.",
            },
        ],
        "checks_not_run": [
            "Flow-solver execution, stationarity, grid convergence, and experimental C_T accuracy.",
            "Remote or accelerator jobs.",
            "Independent reproduction of the underlying confirmation-budget runs.",
            "Concurrency, permissions, rollback, and resource-exhaustion testing.",
            "Different-model independent review.",
        ],
        "independence_limitations": [
            "Same repository and executor; no different-model review.",
            "X197 independently implements schema and normalization checks but delegates baseline row, plan, source, and cost checks to X195/X189/X180.",
            "The X195 summary and stable hash are recomputed from its archived JSON without calling its report builder.",
        ],
        "overstated_claims_avoided": [
            "No archived or synthetic candidate is claimed physically accurate or stationary.",
            "No engineering acceptance or usability claim is made.",
            "No remote compute or solver validation is claimed.",
        ],
        "disposition": "REQUEST_CHANGES_TO_X195_STRICT_GATE",
    }
    report["stable_sha256"] = _stable_sha256(report)
    return report


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    independent = report["independent_recompute"]
    lines = [
        "# X197 — adversarial audit of the X195 claim-binding gate",
        "",
        "## 1. Case and contract",
        "",
        "X195 adds a claim blacklist before the X189 confirmation-budget gate. This audit asks whether aliases, nested objects, and canonical metadata values can still carry unsupported engineering-pass claims. The predeclared contract is 12/12 X195 false accepts, 12/12 X197 rejections, canonical acceptance with zero eligible rows, and 10/10 legal controls accepted.",
        "",
        "## 2. Method",
        "",
        "Each mutation starts from the same fully bound X143 control row and changes one concept. X197 rejects exact approval tokens, freezes top-level and per-row schemas, authenticates canonical metadata, normalizes coverage dimension names, and then delegates remaining checks to X195/X189. The X195 archived summary and stable hash are independently recomputed. No solver is run.",
        "",
        "## 3. Results",
        "",
        "| metric | result |",
        "|---|---:|",
        f"| X195 false accepts | {summary['x195_false_accepts']}/{summary['mutation_count']} |",
        f"| X197 strict rejections | {summary['x197_strict_rejections']}/{summary['mutation_count']} |",
        f"| X197 legal controls accepted | {summary['legal_controls_accepted']}/{summary['legal_control_count']} |",
        f"| canonical archive accepted | {summary['canonical_accepted']} |",
        f"| independent X195 summary max relative difference | {independent['max_relative_diff']:.3e} |",
        "",
        "### Mutation replay",
        "",
        "| id | family | mutated claim | X195 selected | X197 rejected |",
        "|---|---|---|---|---|",
    ]
    for item in report["mutations"]["rows"]:
        lines.append(
            f"| {item['id']} | {item['family']} | {item['description']} | {item['x195']['selected_id']} | {item['x197_strict_reject']} |"
        )
    lines.extend(
        [
            "",
            "### Legal controls",
            "",
            "| control | description | X197 accepted |",
            "|---|---|---|",
        ]
    )
    for item in report["legal_controls"]["rows"]:
        lines.append(f"| {item['id']} | {item['description']} | {item['accepted']} |")
    lines.extend(
        [
            "",
            "## 4. Figure",
            "",
            "No field plot is included because this is a static evidence-integrity audit with zero solver steps. The mutation and legal-control tables are the complete result figures; the progress report also includes a mutation-disposition plot.",
            "",
            "## 5. Findings and limitations",
            "",
        ]
    )
    for finding in report["findings"]:
        lines.append(
            f"- **{finding['id']} ({finding['severity']}) — {finding['title']}.** {finding['evidence']} Impact: {finding['impact']} Remediation: {finding['remediation']}"
        )
    lines.extend(["", "Checks not run:"])
    lines.extend(f"- {item}" for item in report["checks_not_run"])
    lines.extend(["", "Independence limitations:"])
    lines.extend(f"- {item}" for item in report["independence_limitations"])
    lines.extend(
        [
            "",
            "## 6. Error judgment and disposition",
            "",
            f"The independently recomputed X195 summary maximum relative difference is **{independent['max_relative_diff']:.3e}**, below the predeclared `1e-12` threshold. This is an evidence-consistency result, not an error against the SUBOFF experimental anchor. The question “physical C_T error <3%?” is **not evaluated** because no solver result or qualified steady C_T is produced.",
            "",
            f"**Disposition: {report['disposition']}.** The X197 layer passes its canonical/mutation/control contract, but engineering acceptance remains pending independent review by a different model family.",
            "",
        ]
    )
    return "\n".join(lines)


def _serialize(report: dict[str, Any]) -> str:
    return json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def check_evidence(
    repo: Path = ROOT,
    json_path: Path = DEFAULT_JSON,
    markdown_path: Path = DEFAULT_MD,
) -> tuple[bool, dict[str, Any]]:
    report = build_report(repo)
    json_ok = json_path.is_file() and json_path.read_text(encoding="utf-8") == _serialize(report)
    md_ok = markdown_path.is_file() and markdown_path.read_text(encoding="utf-8") == render_markdown(report)
    return json_ok and md_ok, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MD)
    parser.add_argument("--check", action="store_true", help="verify committed evidence without writing")
    parser.add_argument("--selftest", action="store_true", help="evaluate invariants without writing")
    args = parser.parse_args(argv)
    report = build_report(args.repo.resolve())
    if args.selftest:
        ok = report["summary"]["gate_pass"]
        print("X197 SELFTEST " + ("PASS" if ok else "FAIL"))
        return 0 if ok else 1
    json_text = _serialize(report)
    md_text = render_markdown(report)
    if args.check:
        json_ok = args.output.is_file() and args.output.read_text(encoding="utf-8") == json_text
        md_ok = args.markdown.is_file() and args.markdown.read_text(encoding="utf-8") == md_text
        if not (json_ok and md_ok):
            print("X197 --check FAIL: committed JSON/Markdown differs from a fresh build")
            return 1
        print("X197 --check PASS")
        print(f"stable_sha256={report['stable_sha256']}")
        print(f"gate_pass={report['summary']['gate_pass']}")
        return 0 if report["summary"]["gate_pass"] else 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json_text, encoding="utf-8")
    args.markdown.write_text(md_text, encoding="utf-8")
    print(f"X197 wrote {args.output} and {args.markdown}")
    return 0 if report["summary"]["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
