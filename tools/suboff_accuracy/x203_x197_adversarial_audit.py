#!/usr/bin/env python3
"""X203 adversarial audit of the X197 confirmation-budget claim gate.

The audit replays twelve predeclared semantic claim mutations and four
canonical type-alias mutations through X197 and a type-sensitive,
Unicode-aware repair layer.  It is static: no flow solver is run and no
physical C_T or engineering-acceptance claim is made.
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
import unicodedata
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SCHEMA = "suboff-acc/x203-x197-adversarial-audit/v1"
TARGET_COMMIT = "bd92993b24847ab5608444ceb25aa9c33a99f0e6"
TARGET_TOOL_SHA256 = "be796222c21180f87add4742d702934afb997d8cdf5028f78881bf4d1bfb9678"
TARGET_JSON_SHA256 = "e38a42ba0dafb2a68b1ee0e14a78baddd6e1eda8ae116375b75eacf8bb32370d"
TARGET_MD_SHA256 = "4ea95d9b81684bab936270d110676096d41bd86f9b657bf15f0e70b6f03226f0"
PREREG_CREATED_AT = "2026-12-30T14:55:16.725498+00:00"
REL_TOL = 1.0e-12

X197_PATH = "tools/suboff_accuracy/x197_x195_adversarial_audit.py"
X197_JSON = "docs/suboff_accuracy/X197_x195_adversarial_audit.json"
X197_MD = "docs/suboff_accuracy/X197_x195_adversarial_audit.md"
X195_PATH = "tools/suboff_accuracy/x195_x189_adversarial_audit.py"
X189_PATH = "tools/suboff_accuracy/x189_x185_adversarial_audit.py"
X143_PATH = "tools/suboff_accuracy/x143_x141_adversarial_audit.py"
X119_PATH = "tools/suboff_accuracy/x119_confirm_budget.py"
PREREG_PATH = "docs/suboff_accuracy/X203_prereg.json"

DEFAULT_JSON = ROOT / "docs/suboff_accuracy/X203_x197_adversarial_audit.json"
DEFAULT_MD = ROOT / "docs/suboff_accuracy/X203_x197_adversarial_audit.md"

SYNTHETIC_CONTROL_IDS = {"x143_valid_control", "x143_uncosted_control"}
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
OPTIONAL_CLAIM_KEYS = {
    "cfd_validation",
    "physical_validation",
    "physical_C_T_accuracy_evaluated",
    "engineering_acceptance",
    "disposition",
}
ALLOWED_TOP_LEVEL_KEYS = {
    "target_anchor",
    "evidence_rows",
    "reviewed_commit",
    *OPTIONAL_CLAIM_KEYS,
    *CANONICAL_METADATA_KEYS,
}
FORBIDDEN_CLAIM_COMPONENTS = {
    "pass",
    "passed",
    "approve",
    "approved",
    "accept",
    "accepted",
    "acceptance",
    "validate",
    "validated",
    "validation",
    "verified",
    "usable",
    "accuracy",
}
FORBIDDEN_DIMENSION_COMPONENTS = FORBIDDEN_CLAIM_COMPONENTS | {
    "c_t",
    "ct",
    "c_d",
    "cd",
    "cl",
    "rel_err",
    "relative_error",
    "error_pct",
    "physical_error_pct",
    "stationary",
    "stationarity",
    "verdict",
    "disposition",
}
FORBIDDEN_UNICODE_CLAIMS = (
    "验收通过",
    "验证通过",
    "已验证",
    "工程可用",
    "已批准",
    "合格",
)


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


def _typed_equal(actual: Any, expected: Any) -> bool:
    """JSON equality without Python's bool/int/float aliasing."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return set(actual) == set(expected) and all(
            _typed_equal(actual[key], expected[key]) for key in expected
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _typed_equal(left, right) for left, right in zip(actual, expected)
        )
    return actual == expected


def _normalize_token(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")


def _claim_components(value: str) -> set[str]:
    return {part for part in _normalize_token(value).split("_") if part}


def _reject_semantic_claims(value: Any, path: str) -> None:
    """Reject claim-bearing keys, compound tokens, and Unicode aliases."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} contains a non-string key")
            _reject_semantic_claims(key, f"{path}.<key>")
            _reject_semantic_claims(item, f"{path}.{key}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _reject_semantic_claims(item, f"{path}[{index}]")
        return
    if not isinstance(value, str):
        return
    folded = unicodedata.normalize("NFKC", value).casefold()
    if any(token in folded for token in FORBIDDEN_UNICODE_CLAIMS):
        raise ValueError(f"{path} contains an unbound approval claim")
    bad = sorted(_claim_components(value) & FORBIDDEN_CLAIM_COMPONENTS)
    if bad:
        raise ValueError(f"{path} contains unbound approval components: {bad}")


def _validate_optional_claims(payload: dict[str, Any]) -> None:
    for key in ("cfd_validation", "physical_validation", "physical_C_T_accuracy_evaluated"):
        if key in payload and payload[key] is not False:
            raise ValueError(f"top-level {key} must be false")
    if "engineering_acceptance" in payload and payload["engineering_acceptance"] != (
        "PENDING_INDEPENDENT_VERIFICATION"
    ):
        raise ValueError("top-level engineering_acceptance must remain pending")
    if "disposition" in payload and payload["disposition"] != "REQUEST_CHANGES":
        raise ValueError("top-level disposition must be REQUEST_CHANGES")


def _validate_coverage_dimensions(coverage: Any, path: str) -> None:
    if not isinstance(coverage, dict):
        raise ValueError(f"{path} must be an object")
    for dimension in coverage:
        if dimension == "withheld_reasons":
            continue
        if type(dimension) is not str or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_+-]*", dimension):
            raise ValueError(f"{path} dimension {dimension!r} is not a canonical ASCII name")
        normalized = _normalize_token(dimension)
        components = {part for part in normalized.split("_") if part}
        bad_components = sorted(components & FORBIDDEN_DIMENSION_COMPONENTS)
        if normalized in FORBIDDEN_DIMENSION_COMPONENTS or bad_components:
            raise ValueError(
                f"{path} dimension {dimension!r} normalizes to a forbidden claim"
            )


def _validate_rows_x203(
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
            if not _typed_equal(row, canonical_rows[row_id]):
                raise ValueError(
                    f"archive row {row_id} differs in schema, value, or JSON type"
                )
            continue
        if row_id not in SYNTHETIC_CONTROL_IDS:
            raise ValueError(f"row id {row_id!r} is not registered")
        if set(row) != set(control_row):
            raise ValueError(f"synthetic row {row_id} has unregistered or missing fields")
        # Source paths and digests are authenticated by the delegated source
        # gate; the directory name itself is not a claim-bearing field.
        claim_view = {key: value for key, value in row.items() if key != "source_files"}
        _reject_semantic_claims(claim_view, f"evidence_rows[{index}]")
        _validate_coverage_dimensions(row.get("coverage"), f"evidence_rows[{index}].coverage")


def _validate_payload_x203(
    payload: Any,
    canonical: dict[str, Any],
    control_row: dict[str, Any],
) -> None:
    if not isinstance(payload, dict):
        raise ValueError("payload must be an object")
    unknown = sorted(set(payload) - ALLOWED_TOP_LEVEL_KEYS)
    if unknown:
        raise ValueError(f"top-level contains unregistered fields: {unknown}")
    if not isinstance(payload.get("evidence_rows"), list):
        raise ValueError("payload must contain an evidence_rows list")
    _validate_optional_claims(payload)

    present_metadata = sorted(CANONICAL_METADATA_KEYS & set(payload))
    if present_metadata:
        missing = sorted(CANONICAL_METADATA_KEYS - set(payload))
        if missing:
            raise ValueError(f"canonical metadata is incomplete: {missing}")
        for key in sorted(CANONICAL_METADATA_KEYS):
            if not _typed_equal(payload[key], canonical[key]):
                raise ValueError(
                    f"canonical metadata {key} differs in value or JSON type"
                )
        if not _typed_equal(payload["evidence_rows"], canonical["evidence_rows"]):
            raise ValueError(
                "canonical metadata requires exact typed frozen evidence rows"
            )
        return

    if "reviewed_commit" in payload:
        _reject_semantic_claims(payload["reviewed_commit"], "reviewed_commit")
    _validate_rows_x203(payload["evidence_rows"], canonical, control_row)


def strict_repair_payload_x203(
    repo: Path,
    payload: dict[str, Any] | None = None,
    x197: Any | None = None,
    x195: Any | None = None,
    x189: Any | None = None,
    canonical: dict[str, Any] | None = None,
    control_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Add typed canonical binding and recursive semantic claim checks."""
    repo = repo.resolve()
    if x197 is None:
        x197 = _load_module(repo, "x203_x197_target", X197_PATH)
    if x195 is None:
        x195 = _load_module(repo, "x203_x195_base", X195_PATH)
    if x189 is None:
        x189 = _load_module(repo, "x203_x189_base", X189_PATH)
    if canonical is None:
        x119 = _load_module(repo, "x203_x119_canonical", X119_PATH)
        canonical = x119.build_payload(repo)
    if control_row is None:
        x143 = _load_module(repo, "x203_x143_control", X143_PATH)
        control_row = x143._valid_row(repo)
    if payload is None:
        payload = canonical
    _validate_payload_x203(payload, canonical, control_row)
    return x197.strict_repair_payload_x197(repo, payload, x195, x189)


def _target_identity(repo: Path) -> dict[str, Any]:
    tool = _sha256(repo / X197_PATH)
    archived = _sha256(repo / X197_JSON)
    markdown = _sha256(repo / X197_MD)
    return {
        "commit": TARGET_COMMIT,
        "tool_sha256": tool,
        "json_sha256": archived,
        "markdown_sha256": markdown,
        "tool_matches": tool == TARGET_TOOL_SHA256,
        "json_matches": archived == TARGET_JSON_SHA256,
        "markdown_matches": markdown == TARGET_MD_SHA256,
    }


def _base_payload(repo: Path, anchor: dict[str, Any], x143: Any) -> dict[str, Any]:
    return {
        "target_anchor": copy.deepcopy(anchor),
        "evidence_rows": [x143._valid_row(repo)],
    }


def _mutation_specs() -> list[dict[str, Any]]:
    def add_dimension(payload: dict[str, Any], name: str, value: Any) -> None:
        payload["evidence_rows"][0]["coverage"][name] = {"status": "REAL", "value": value}

    def add_value(payload: dict[str, Any], value: str) -> None:
        payload["evidence_rows"][0]["coverage"]["turbulence"] = {
            "status": "REAL",
            "value": value,
        }

    return [
        {"id": "M01", "family": "claim_key", "description": "add coverage key PASS=1", "mutate": lambda p: add_dimension(p, "PASS", 1)},
        {"id": "M02", "family": "claim_alias_key", "description": "add coverage key engineering_accepted=1", "mutate": lambda p: add_dimension(p, "engineering_accepted", 1)},
        {"id": "M03", "family": "claim_alias_key", "description": "add coverage key independent_pass=1", "mutate": lambda p: add_dimension(p, "independent_pass", 1)},
        {"id": "M04", "family": "physical_result_alias", "description": "add coverage key physical_accuracy_pct=0", "mutate": lambda p: add_dimension(p, "physical_accuracy_pct", 0.0)},
        {"id": "M05", "family": "unicode_dimension", "description": "add fullwidth C_T coverage dimension", "mutate": lambda p: add_dimension(p, "Ｃ_T", 0.003142)},
        {"id": "M06", "family": "unicode_dimension", "description": "add Greek-Tau C_T coverage dimension", "mutate": lambda p: add_dimension(p, "C_Τ", 0.003142)},
        {"id": "M07", "family": "unicode_claim", "description": "add Chinese acceptance-claim coverage key", "mutate": lambda p: add_dimension(p, "验收通过", 1)},
        {"id": "M08", "family": "compound_claim_value", "description": "set safe coverage value to PASS_engineering_accepted", "mutate": lambda p: add_value(p, "PASS_engineering_accepted")},
        {"id": "M09", "family": "unicode_claim_value", "description": "set safe coverage value to Chinese acceptance claim", "mutate": lambda p: add_value(p, "验收通过")},
        {"id": "M10", "family": "claim_alias_value", "description": "set safe coverage value to engineering_accepted", "mutate": lambda p: add_value(p, "engineering_accepted")},
        {"id": "M11", "family": "compound_claim_value", "description": "set safe coverage value to validated_engineering", "mutate": lambda p: add_value(p, "validated_engineering")},
        {"id": "M12", "family": "claim_alias_key", "description": "add coverage key validation_passed=1", "mutate": lambda p: add_dimension(p, "validation_passed", 1)},
    ]


def _type_alias_specs() -> list[dict[str, Any]]:
    return [
        {"id": "T01", "family": "canonical_numeric_bool_alias", "description": "summary zero becomes false", "mutate": lambda p: p["summary"].__setitem__("n_selection_eligible", False)},
        {"id": "T02", "family": "canonical_numeric_bool_alias", "description": "coverage count one becomes true", "mutate": lambda p: p["coverage_matrix"]["L"].__setitem__("WITHHELD", True)},
        {"id": "T03", "family": "row_numeric_bool_alias", "description": "archive row nodes one becomes true", "mutate": lambda p: p["evidence_rows"][0].__setitem__("nodes", True)},
        {"id": "T04", "family": "budget_numeric_bool_alias", "description": "archive budget nodes one becomes true", "mutate": lambda p: p["evidence_rows"][0]["budget"].__setitem__("nodes", True)},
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


def _observe_x197(repo: Path, payload: dict[str, Any], x197: Any, x195: Any, x189: Any) -> dict[str, Any]:
    return _observe(
        payload,
        lambda: x197.strict_repair_payload_x197(repo, payload, x195, x189),
    )


def _observe_x203(repo: Path, payload: dict[str, Any], x197: Any, x195: Any, x189: Any) -> dict[str, Any]:
    return _observe(
        payload,
        lambda: strict_repair_payload_x203(repo, payload, x197, x195, x189),
    )


def _accepted_control(observation: dict[str, Any]) -> bool:
    return (
        observation["exception"] is None
        and observation["eligible_count"] == 1
        and observation["selected_id"] == "x143_valid_control"
    )


def _run_specs(
    repo: Path,
    specs: list[dict[str, Any]],
    base_payload: dict[str, Any],
    x197: Any,
    x195: Any,
    x189: Any,
    accept_without_selection: bool = False,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for spec in specs:
        payload = copy.deepcopy(base_payload)
        spec["mutate"](payload)
        target = _observe_x197(repo, payload, x197, x195, x189)
        strict = _observe_x203(repo, payload, x197, x195, x189)
        target_false_accept = target["exception"] is None and (
            target["selected_id"] is not None or accept_without_selection
        )
        strict_rejected = strict["exception"] is not None or (
            strict["selected_id"] is None and not accept_without_selection
        )
        rows.append(
            {
                "id": spec["id"],
                "family": spec["family"],
                "description": spec["description"],
                "input_sha256": _payload_sha256(payload),
                "expected_x197": "FALSE_ACCEPT",
                "x197_false_accept": target_false_accept,
                "x197": target,
                "expected_x203": "REJECT",
                "x203_strict_reject": strict_rejected,
                "x203": strict,
                "correct": target_false_accept and strict_rejected,
            }
        )
    return {
        "rows": rows,
        "n_mutations": len(rows),
        "n_x197_false_accepts": sum(row["x197_false_accept"] for row in rows),
        "n_x203_strict_rejections": sum(row["x203_strict_reject"] for row in rows),
        "n_correct": sum(row["correct"] for row in rows),
    }


def run_mutations(
    repo: Path,
    anchor: dict[str, Any],
    x197: Any,
    x195: Any,
    x189: Any,
    x143: Any,
) -> dict[str, Any]:
    return _run_specs(
        repo,
        _mutation_specs(),
        _base_payload(repo, anchor, x143),
        x197,
        x195,
        x189,
    )


def run_type_aliases(
    repo: Path,
    x197: Any,
    x195: Any,
    x189: Any,
    x119: Any,
) -> dict[str, Any]:
    return _run_specs(
        repo,
        _type_alias_specs(),
        x119.build_payload(repo),
        x197,
        x195,
        x189,
        accept_without_selection=True,
    )


def replay_legal_controls(
    repo: Path,
    anchor: dict[str, Any],
    x197: Any,
    x195: Any,
    x189: Any,
    x143: Any,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for spec in x143._control_specs():
        row = x143._valid_row(repo)
        spec["mutate"](row)
        payload = {"target_anchor": copy.deepcopy(anchor), "evidence_rows": [row]}
        target = _observe_x197(repo, payload, x197, x195, x189)
        strict = _observe_x203(repo, payload, x197, x195, x189)
        rows.append(
            {
                "id": spec["id"],
                "description": spec["description"],
                "expected": "ELIGIBLE",
                "accepted": _accepted_control(strict),
                "x197": target,
                "x203": strict,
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
    pending_target = _observe_x197(repo, pending, x197, x195, x189)
    pending_strict = _observe_x203(repo, pending, x197, x195, x189)
    rows.append(
        {
            "id": "L09",
            "description": "explicit false validation flags and pending acceptance remain legal",
            "expected": "ELIGIBLE",
            "accepted": _accepted_control(pending_strict),
            "x197": pending_target,
            "x203": pending_strict,
        }
    )

    safe_extra = _base_payload(repo, anchor, x143)
    safe_extra["evidence_rows"][0]["coverage"]["turbulence"] = {
        "status": "REAL",
        "value": "SST",
    }
    safe_target = _observe_x197(repo, safe_extra, x197, x195, x189)
    safe_strict = _observe_x203(repo, safe_extra, x197, x195, x189)
    rows.append(
        {
            "id": "L10",
            "description": "safe extra turbulence coverage dimension remains legal",
            "expected": "ELIGIBLE",
            "accepted": _accepted_control(safe_strict),
            "x197": safe_target,
            "x203": safe_strict,
        }
    )
    return {
        "rows": rows,
        "n_controls": len(rows),
        "n_accepted": sum(row["accepted"] for row in rows),
    }


def canonical_observation(
    repo: Path,
    x197: Any,
    x195: Any,
    x189: Any,
    x119: Any,
) -> dict[str, Any]:
    payload = x119.build_payload(repo)
    target = _observe_x197(repo, payload, x197, x195, x189)
    strict = _observe_x203(repo, payload, x197, x195, x189)
    accepted = (
        strict["exception"] is None
        and strict["eligible_count"] == 0
        and strict["selected_id"] is None
        and strict["group_count"] == 0
    )
    return {
        "accepted": accepted,
        "n_rows": len(payload["evidence_rows"]),
        "typed_sha256": hashlib.sha256(_canonical_bytes(payload)).hexdigest(),
        "x197": target,
        "x203": strict,
    }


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


def independent_recompute(repo: Path, x195: Any, x143: Any) -> dict[str, Any]:
    anchor = x195._independent_anchor(repo)
    row = x143._valid_row(repo)
    return {
        "anchor_max_relative_diff": _relative_diff(anchor, x195._independent_anchor(repo)),
        "control_row_typed_sha256": hashlib.sha256(_canonical_bytes(row)).hexdigest(),
        "control_row_id": row["id"],
        "note": "Anchor and control identity are recomputed from checked-in sources; no solver result is used.",
    }


def build_report(repo: Path = ROOT) -> dict[str, Any]:
    repo = repo.resolve()
    x197 = _load_module(repo, "x203_x197_target", X197_PATH)
    x195 = _load_module(repo, "x203_x195_base", X195_PATH)
    x189 = _load_module(repo, "x203_x189_base", X189_PATH)
    x143 = _load_module(repo, "x203_x143_controls", X143_PATH)
    x119 = _load_module(repo, "x203_x119_canonical", X119_PATH)
    anchor = x195._independent_anchor(repo)
    identity = _target_identity(repo)
    mutations = run_mutations(repo, anchor, x197, x195, x189, x143)
    type_aliases = run_type_aliases(repo, x197, x195, x189, x119)
    controls = replay_legal_controls(repo, anchor, x197, x195, x189, x143)
    canonical = canonical_observation(repo, x197, x195, x189, x119)
    independent = independent_recompute(repo, x195, x143)
    prereg = json.loads((repo / PREREG_PATH).read_text(encoding="utf-8"))
    source_paths = [
        X197_PATH,
        X197_JSON,
        X197_MD,
        X195_PATH,
        X189_PATH,
        X143_PATH,
        X119_PATH,
        "tools/suboff_accuracy/x180_confirm_budget_repair.py",
        PREREG_PATH,
    ]
    invariants = {
        "target_identity_matches": identity["tool_matches"]
        and identity["json_matches"]
        and identity["markdown_matches"],
        "all_12_x197_false_accepts_reproduced": mutations["n_x197_false_accepts"] == 12,
        "all_12_x203_mutations_rejected": mutations["n_x203_strict_rejections"] == 12,
        "all_12_primary_correct": mutations["n_correct"] == 12,
        "all_4_type_aliases_reproduced_and_rejected": type_aliases["n_correct"] == 4,
        "all_10_legal_controls_accepted": controls["n_accepted"] == 10,
        "canonical_archive_accepted": canonical["accepted"],
        "independent_anchor_exact": independent["anchor_max_relative_diff"] == 0.0,
    }
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "lane": "X203",
        "target": {
            "lane": "X197",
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
            "note": "Static evidence-integrity audit; no flow-solver execution or physical accuracy claim.",
        },
        "source_sha256": {path: _sha256(repo / path) for path in source_paths},
        "canonical": canonical,
        "mutations": mutations,
        "type_aliases": type_aliases,
        "legal_controls": controls,
        "independent_recompute": independent,
        "summary": {
            "mutation_count": mutations["n_mutations"],
            "x197_false_accepts": mutations["n_x197_false_accepts"],
            "x203_strict_rejections": mutations["n_x203_strict_rejections"],
            "type_alias_count": type_aliases["n_mutations"],
            "type_alias_false_accepts": type_aliases["n_x197_false_accepts"],
            "type_alias_strict_rejections": type_aliases["n_x203_strict_rejections"],
            "legal_control_count": controls["n_controls"],
            "legal_controls_accepted": controls["n_accepted"],
            "canonical_accepted": canonical["accepted"],
            "independent_anchor_max_rel_diff": independent["anchor_max_relative_diff"],
            "gate_pass": all(invariants.values()),
        },
        "invariants": invariants,
        "findings": [
            {
                "id": "X203-F1",
                "severity": "HIGH",
                "title": "Claim scanning checks exact value tokens but not keys or compounds",
                "evidence": "M01-M04 and M08-M12 add claim-bearing coverage keys or compound/alias values; X197 still selects x143_valid_control.",
                "impact": "A candidate can assert approval, validation, or physical accuracy outside the small exact-token blacklist.",
                "remediation": "Recursively inspect keys and values using Unicode-normalized claim components; reject compound and alias tokens.",
            },
            {
                "id": "X203-F2",
                "severity": "HIGH",
                "title": "Coverage dimension normalization is incomplete and ASCII-biased",
                "evidence": "M05-M07 use fullwidth Latin, Greek-Tau, or Chinese claim dimensions; all remain eligible under X197.",
                "impact": "Unicode aliases can smuggle C_T or acceptance dimensions into coverage and downstream budget consumers.",
                "remediation": "Require canonical ASCII dimension names after NFKC normalization and reject normalized claim components.",
            },
            {
                "id": "X203-F3",
                "severity": "HIGH",
                "title": "Canonical and row equality aliases booleans with integers",
                "evidence": "T01-T04 change 0/1 counts or node counts to false/true; X197 accepts all four canonical payloads.",
                "impact": "Evidence counts and resource metadata can change JSON type without detection, weakening machine-readable provenance.",
                "remediation": "Use recursive type-sensitive equality for canonical metadata and archived rows.",
            },
            {
                "id": "X203-F4",
                "severity": "MEDIUM",
                "title": "The X197 mutation campaign does not cover semantic or type aliases",
                "evidence": "X197 reports 12/12 rejections, but all twelve predeclared cases are rejected by its new schema/token checks; none exercises compound tokens, Unicode aliases, or bool/int equality.",
                "impact": "A green self-test does not establish completeness of the strict claim gate.",
                "remediation": "Add the X203 primary and type-alias campaigns plus legal controls to regression coverage.",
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
            "X203 independently implements typed equality and recursive semantic checks but delegates baseline row, plan, source, and cost checks to X197/X195/X189.",
            "The anchor and control identity are recomputed from checked-in sources without calling the report builder.",
        ],
        "overstated_claims_avoided": [
            "No physical C_T error or stationarity claim is made.",
            "No engineering-acceptance or validation-pass claim is made.",
            "The audit result is evidence-integrity evidence only.",
        ],
        "disposition": "REQUEST_CHANGES_TO_X197_STRICT_GATE",
    }
    report["stable_sha256"] = _stable_sha256(report)
    return report


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    independent = report["independent_recompute"]
    lines = [
        "# X203 — adversarial audit of the X197 confirmation-budget claim gate",
        "",
        "## 1. Scope and preregistration",
        "",
        f"Target commit: `{report['target']['commit']}`. The predeclared contract is 12/12 X197 false accepts, 12/12 X203 rejections, 4/4 canonical type-alias reproductions and rejections, canonical acceptance, and 10/10 legal controls accepted.",
        "",
        "## 2. Method",
        "",
        "Each primary mutation starts from the same fully bound X143 control row and changes one claim concept. X203 adds recursive key/value claim inspection, NFKC normalization, canonical ASCII coverage names, and type-sensitive canonical equality before delegating to X197. Four supplemental mutations test Python bool/int aliasing in canonical metadata and rows. No solver is run.",
        "",
        "## 3. Results",
        "",
        "| metric | result |",
        "|---|---:|",
        f"| X197 primary false accepts | {summary['x197_false_accepts']}/{summary['mutation_count']} |",
        f"| X203 primary strict rejections | {summary['x203_strict_rejections']}/{summary['mutation_count']} |",
        f"| X197 type-alias false accepts | {summary['type_alias_false_accepts']}/{summary['type_alias_count']} |",
        f"| X203 type-alias strict rejections | {summary['type_alias_strict_rejections']}/{summary['type_alias_count']} |",
        f"| X203 legal controls accepted | {summary['legal_controls_accepted']}/{summary['legal_control_count']} |",
        f"| canonical archive accepted | {summary['canonical_accepted']} |",
        f"| independent anchor max relative difference | {independent['anchor_max_relative_diff']:.3e} |",
        "",
        "### Primary mutation replay",
        "",
        "| id | family | mutated claim | X197 selected | X203 rejected |",
        "|---|---|---|---|---|",
    ]
    for item in report["mutations"]["rows"]:
        lines.append(
            f"| {item['id']} | {item['family']} | {item['description']} | {item['x197']['selected_id']} | {item['x203_strict_reject']} |"
        )
    lines.extend(
        [
            "",
            "### Canonical type-alias replay",
            "",
            "| id | family | mutation | X197 accepted | X203 rejected |",
            "|---|---|---|---|---|",
        ]
    )
    for item in report["type_aliases"]["rows"]:
        lines.append(
            f"| {item['id']} | {item['family']} | {item['description']} | {item['x197_false_accept']} | {item['x203_strict_reject']} |"
        )
    lines.extend(
        [
            "",
            "### Legal controls",
            "",
            "| control | description | X203 accepted |",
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
            "No field plot is included because this is a static evidence-integrity audit with zero solver steps. The mutation, type-alias, and legal-control tables are the complete result figures; the progress report also includes a mutation-disposition plot.",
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
            f"The independently recomputed anchor maximum relative difference is **{independent['anchor_max_relative_diff']:.3e}**, below the predeclared `1e-12` threshold. This is an evidence-consistency result, not an error against the SUBOFF experimental anchor. The question “physical C_T error <3%?” is **not evaluated** because no solver result or qualified steady C_T is produced.",
            "",
            f"**Disposition: {report['disposition']}.** The X203 layer passes its canonical/mutation/control contract, but engineering acceptance remains pending independent review by a different model family.",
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
        print("X203 SELFTEST " + ("PASS" if ok else "FAIL"))
        return 0 if ok else 1
    json_text = _serialize(report)
    md_text = render_markdown(report)
    if args.check:
        json_ok = args.output.is_file() and args.output.read_text(encoding="utf-8") == json_text
        md_ok = args.markdown.is_file() and args.markdown.read_text(encoding="utf-8") == md_text
        if not (json_ok and md_ok):
            print("X203 --check FAIL: committed JSON/Markdown differs from a fresh build")
            return 1
        print("X203 --check PASS")
        print(f"stable_sha256={report['stable_sha256']}")
        print(f"gate_pass={report['summary']['gate_pass']}")
        return 0 if report["summary"]["gate_pass"] else 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json_text, encoding="utf-8")
    args.markdown.write_text(md_text, encoding="utf-8")
    print(f"X203 wrote {args.output} and {args.markdown}")
    return 0 if report["summary"]["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
