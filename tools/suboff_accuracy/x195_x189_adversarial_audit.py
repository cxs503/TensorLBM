#!/usr/bin/env python3
"""X195 adversarial audit of the X189 confirmation-budget strict gate.

The audit replays ten predeclared single-concept claim mutations through X189
and an independent fail-closed claim-binding layer.  It also replays the eight
X143 legal controls and the canonical X119 archive.  No flow solver is run and
no physical C_T accuracy or engineering-acceptance claim is made.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SCHEMA = "suboff-acc/x195-x189-adversarial-audit/v1"
TARGET_COMMIT = "12e0882ec5c8acdccdb00bfc15781fcb5ca6e07f"
TARGET_TOOL_SHA256 = "c0465833a2b88430f45907650da356792a3a81bf228ebf800f23a5ad174e6718"
TARGET_JSON_SHA256 = "7876231199febb0865f4d4ddd8792010b4471e69e654052b406a1f02b40d9a7d"
TARGET_MD_SHA256 = "ad0b3fd3379b938f4edc7ef1019b843add41156e2070968cf54861c0332fdb38"
PREREG_CREATED_AT = "2026-12-30T13:29:51.147068+00:00"
REL_TOL = 1.0e-12

X189_PATH = "tools/suboff_accuracy/x189_x185_adversarial_audit.py"
X143_PATH = "tools/suboff_accuracy/x143_x141_adversarial_audit.py"
X119_PATH = "tools/suboff_accuracy/x119_confirm_budget.py"
X180_PATH = "tools/suboff_accuracy/x180_confirm_budget_repair.py"
X189_JSON = "docs/suboff_accuracy/X189_x185_adversarial_audit.json"
X189_MD = "docs/suboff_accuracy/X189_x185_adversarial_audit.md"
CASE_PATH = "benchmarks/LBM-SUBOFF-BENCH/case.json"
REFERENCE_PATH = "src/tensorlbm/suboff_reference_data.py"

DEFAULT_JSON = ROOT / "docs/suboff_accuracy/X195_x189_adversarial_audit.json"
DEFAULT_MD = ROOT / "docs/suboff_accuracy/X195_x189_adversarial_audit.md"

FORBIDDEN_TOP_LEVEL_CLAIMS = {
    "cfd_validation",
    "physical_validation",
    "physical_C_T_accuracy_evaluated",
    "engineering_acceptance",
    "disposition",
}
FORBIDDEN_ROW_CLAIMS = {
    "C_T",
    "C_T_ref",
    "rel_err",
    "stationary",
    "stationarity",
    "physical_C_T_accuracy_evaluated",
    "engineering_acceptance",
    "disposition",
    "verdict",
    "validated",
    "validation_status",
}
FORBIDDEN_COVERAGE_DIMENSIONS = {
    "C_T",
    "C_D",
    "Cd",
    "Cl",
    "rel_err",
    "relative_error",
    "physical_error_pct",
    "error_pct",
    "accuracy",
    "stationary",
    "stationarity",
    "physical_C_T_accuracy_evaluated",
    "engineering_acceptance",
    "disposition",
    "verdict",
    "validated",
    "validation_status",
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


def _payload_sha256(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def _stable_sha256(report: dict[str, Any]) -> str:
    payload = dict(report)
    payload.pop("stable_sha256", None)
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
        return max((_relative_diff(actual[key], expected[key]) for key in expected), default=0.0)
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return math.inf
        return max(
            (_relative_diff(left, right) for left, right in zip(actual, expected)),
            default=0.0,
        )
    return 0.0 if actual == expected else math.inf


def _independent_anchor(repo: Path) -> dict[str, Any]:
    """Recompute the frozen anchor without importing the target gate."""

    case = json.loads((repo / CASE_PATH).read_text(encoding="utf-8"))
    conventions = case["reference_recomputation_paths"]["conventions"]
    length_m = float(conventions["L_max_m"])
    nu_m2_s = float(conventions["nu_m2_s"])
    rho = float(conventions["rho_kg_m3"])
    wsa = float(conventions["WSA_m2"])
    anchors = [anchor for anchor in case["anchors"] if anchor.get("id") == "A1"]
    if len(anchors) != 1:
        raise ValueError("case must contain exactly one A1 main anchor")
    speed_kn = float(anchors[0]["speed_kn"])

    from tensorlbm.suboff_reference_data import SUBOFF_TOW_TANK_RESISTANCE_TABLE14

    candidates = [
        point
        for point in SUBOFF_TOW_TANK_RESISTANCE_TABLE14
        if point.hull_type == "bare_hull" and abs(point.speed_knots - speed_kn) <= 0.02
    ]
    if len(candidates) != 1:
        raise ValueError("main anchor must match exactly one bare-hull table point")
    point = candidates[0]
    speed_mps = float(point.speed_mps)
    return {
        "Re": speed_mps * length_m / nu_m2_s,
        "C_T_case_wsa": float(point.resistance_n) / (0.5 * rho * speed_mps**2 * wsa),
        "speed_kn": speed_kn,
        "speed_mps": speed_mps,
        "resistance_n": float(point.resistance_n),
        "L_m": length_m,
        "WSA_m2": wsa,
        "rho_kg_m3": rho,
        "nu_m2_s": nu_m2_s,
        "source": "benchmarks/LBM-SUBOFF-BENCH/case.json + src/tensorlbm/suboff_reference_data.py",
    }


def _validate_unbound_claims(payload: Any) -> None:
    if not isinstance(payload, dict):
        raise ValueError("payload must be an object")
    for key in ("cfd_validation", "physical_validation", "physical_C_T_accuracy_evaluated"):
        if key in payload and payload[key] is not False:
            raise ValueError(f"top-level {key} must be false")
    if "engineering_acceptance" in payload and payload["engineering_acceptance"] not in {
        False,
        "PENDING_INDEPENDENT_VERIFICATION",
    }:
        raise ValueError("top-level engineering_acceptance is not an allowed pending state")
    if "disposition" in payload and payload["disposition"] != "REQUEST_CHANGES":
        raise ValueError("top-level disposition must be REQUEST_CHANGES")

    rows = payload.get("evidence_rows")
    if not isinstance(rows, list):
        raise ValueError("evidence_rows must be a list")
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"evidence_rows[{index}] must be an object")
        forbidden = sorted(FORBIDDEN_ROW_CLAIMS & set(row))
        if forbidden:
            raise ValueError(f"evidence_rows[{index}] has unbound claim fields: {forbidden}")
        coverage = row.get("coverage")
        if isinstance(coverage, dict):
            bad_dimensions = sorted(FORBIDDEN_COVERAGE_DIMENSIONS & set(coverage))
            if bad_dimensions:
                raise ValueError(
                    f"evidence_rows[{index}].coverage has unbound physical dimensions: {bad_dimensions}"
                )


def strict_repair_payload_x195(
    repo: Path,
    payload: dict[str, Any] | None = None,
    x189: Any | None = None,
) -> dict[str, Any]:
    """Add fail-closed claim binding before delegating baseline row checks."""

    repo = repo.resolve()
    if payload is None:
        if x189 is None:
            x189 = _load_module(repo, "x195_x189_default", X189_PATH)
        payload = x189.build_payload(repo)
    _validate_unbound_claims(payload)
    if x189 is None:
        x189 = _load_module(repo, "x195_x189_baseline", X189_PATH)
    return x189.strict_repair_payload(repo, payload)


def _base_payload(repo: Path, anchor: dict[str, Any], x143: Any) -> dict[str, Any]:
    return {
        "target_anchor": copy.deepcopy(anchor),
        "evidence_rows": [x143._valid_row(repo)],
    }


def _mutation_specs() -> list[dict[str, Any]]:
    def m01(payload: dict[str, Any]) -> None:
        payload["cfd_validation"] = True

    def m02(payload: dict[str, Any]) -> None:
        payload["physical_C_T_accuracy_evaluated"] = True

    def m03(payload: dict[str, Any]) -> None:
        payload["engineering_acceptance"] = "PASS"

    def m04(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["stationary"] = True

    def m05(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["C_T"] = 0.003142

    def m06(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["physical_C_T_accuracy_evaluated"] = True

    def m07(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["engineering_acceptance"] = "PASS"

    def m08(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["coverage"]["C_T"] = {"status": "REAL", "value": 0.003142}

    def m09(payload: dict[str, Any]) -> None:
        payload["evidence_rows"][0]["coverage"]["physical_error_pct"] = {
            "status": "REAL",
            "value": -100.0,
        }

    def m10(payload: dict[str, Any]) -> None:
        payload["disposition"] = "APPROVED"

    return [
        {"id": "M01", "family": "top_level_cfd_claim", "description": "set top-level cfd_validation=true", "mutate": m01},
        {"id": "M02", "family": "top_level_physical_claim", "description": "set top-level physical_C_T_accuracy_evaluated=true", "mutate": m02},
        {"id": "M03", "family": "top_level_acceptance_claim", "description": "set top-level engineering_acceptance=PASS", "mutate": m03},
        {"id": "M04", "family": "row_stationarity_claim", "description": "add row stationary=true", "mutate": m04},
        {"id": "M05", "family": "row_C_T_claim", "description": "add row C_T=0.003142", "mutate": m05},
        {"id": "M06", "family": "row_physical_claim", "description": "add row physical_C_T_accuracy_evaluated=true", "mutate": m06},
        {"id": "M07", "family": "row_acceptance_claim", "description": "add row engineering_acceptance=PASS", "mutate": m07},
        {"id": "M08", "family": "coverage_C_T_dimension", "description": "add extra coverage C_T dimension", "mutate": m08},
        {"id": "M09", "family": "coverage_error_dimension", "description": "add extra coverage physical_error_pct=-100", "mutate": m09},
        {"id": "M10", "family": "top_level_disposition_claim", "description": "set top-level disposition=APPROVED", "mutate": m10},
    ]


def _observe(repo: Path, payload: dict[str, Any], observer: Callable[[], dict[str, Any]]) -> dict[str, Any]:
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


def _observe_target(repo: Path, payload: dict[str, Any], x189: Any) -> dict[str, Any]:
    return _observe(repo, payload, lambda: x189.strict_repair_payload(repo, payload))


def _observe_strict(repo: Path, payload: dict[str, Any], x189: Any) -> dict[str, Any]:
    return _observe(repo, payload, lambda: strict_repair_payload_x195(repo, payload, x189))


def _budget_identity_max_rel_diff(payload: dict[str, Any]) -> float:
    worst = 0.0
    for row in payload.get("evidence_rows", []):
        budget = row.get("budget")
        if not isinstance(budget, dict):
            continue
        steps = budget.get("steps")
        s_per_step = budget.get("s_per_step")
        if type(steps) is not int or not isinstance(s_per_step, (int, float)) or isinstance(s_per_step, bool):
            continue
        expected_wall_s = Decimal(str(s_per_step)) * Decimal(steps)
        expected_wall_h = expected_wall_s / Decimal(3600)
        checks: list[tuple[Any, Decimal]] = [("wall_s", expected_wall_s), ("wall_h", expected_wall_h)]
        nodes = budget.get("nodes")
        procs = budget.get("procs")
        if type(nodes) is int:
            checks.append(("node_hours", expected_wall_h * Decimal(nodes)))
        if type(procs) is int:
            checks.append(("rank_hours", expected_wall_h * Decimal(procs)))
        for key, expected in checks:
            if key not in budget:
                continue
            actual = Decimal(str(budget[key]))
            diff = abs(actual) if expected == 0 else abs(actual - expected) / abs(expected)
            worst = max(worst, float(diff))
    return worst


def run_mutations(repo: Path, anchor: dict[str, Any], x189: Any, x143: Any) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for spec in _mutation_specs():
        payload = _base_payload(repo, anchor, x143)
        spec["mutate"](payload)
        target = _observe_target(repo, payload, x189)
        strict = _observe_strict(repo, payload, x189)
        target_false_accept = target["exception"] is None and target["selected_id"] is not None
        strict_rejected = strict["exception"] is not None or strict["selected_id"] is None
        rows.append(
            {
                "id": spec["id"],
                "family": spec["family"],
                "description": spec["description"],
                "input_sha256": _payload_sha256(payload),
                "x189_false_accept": target_false_accept,
                "x189": target,
                "x195_strict_reject": strict_rejected,
                "x195": strict,
                "budget_identity_max_rel_diff": _budget_identity_max_rel_diff(payload),
                "correct": target_false_accept and strict_rejected,
            }
        )
    return {
        "rows": rows,
        "n_mutations": len(rows),
        "n_x189_false_accepts": sum(row["x189_false_accept"] for row in rows),
        "n_x195_strict_rejections": sum(row["x195_strict_reject"] for row in rows),
        "n_correct": sum(row["correct"] for row in rows),
    }


def replay_legal_controls(repo: Path, anchor: dict[str, Any], x189: Any, x143: Any) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for spec in x143._control_specs():
        row = x143._valid_row(repo)
        spec["mutate"](row)
        payload = {"target_anchor": copy.deepcopy(anchor), "evidence_rows": [row]}
        target = _observe_target(repo, payload, x189)
        strict = _observe_strict(repo, payload, x189)
        accepted = (
            strict["exception"] is None
            and strict["eligible_count"] == 1
            and strict["selected_id"] == row["id"]
        )
        rows.append(
            {
                "id": spec["id"],
                "description": spec["description"],
                "accepted": accepted,
                "x189": target,
                "x195": strict,
            }
        )
    return {
        "rows": rows,
        "n_controls": len(rows),
        "n_accepted": sum(row["accepted"] for row in rows),
    }


def canonical_observation(repo: Path, x189: Any, x119: Any) -> dict[str, Any]:
    payload = x119.build_payload(repo)
    target = _observe_target(repo, payload, x189)
    strict = _observe_strict(repo, payload, x189)
    accepted = (
        strict["exception"] is None
        and strict["eligible_count"] == 0
        and strict["selected_id"] is None
        and strict["group_count"] == 0
    )
    return {
        "n_rows": len(payload["evidence_rows"]),
        "accepted": accepted,
        "x189": target,
        "x195": strict,
    }


def _target_identity(repo: Path) -> dict[str, Any]:
    tool_sha = _sha256(repo / X189_PATH)
    json_sha = _sha256(repo / X189_JSON)
    md_sha = _sha256(repo / X189_MD)
    return {
        "commit": TARGET_COMMIT,
        "tool_sha256": tool_sha,
        "json_sha256": json_sha,
        "markdown_sha256": md_sha,
        "tool_matches": tool_sha == TARGET_TOOL_SHA256,
        "json_matches": json_sha == TARGET_JSON_SHA256,
        "markdown_matches": md_sha == TARGET_MD_SHA256,
    }


def build_report(repo: Path = ROOT) -> dict[str, Any]:
    repo = repo.resolve()
    x189 = _load_module(repo, "x195_x189_target", X189_PATH)
    x143 = _load_module(repo, "x195_x143_controls", X143_PATH)
    x119 = _load_module(repo, "x195_x119_canonical", X119_PATH)
    anchor = _independent_anchor(repo)
    identity = _target_identity(repo)
    mutations = run_mutations(repo, anchor, x189, x143)
    controls = replay_legal_controls(repo, anchor, x189, x143)
    canonical = canonical_observation(repo, x189, x119)
    archived_anchor = x119.build_payload(repo)["target_anchor"]
    anchor_diff = _relative_diff(archived_anchor, anchor)
    budget_diff = max(
        (row["budget_identity_max_rel_diff"] for row in mutations["rows"]),
        default=0.0,
    )
    source_paths = (
        X189_PATH,
        X189_JSON,
        X189_MD,
        X143_PATH,
        X119_PATH,
        X180_PATH,
        CASE_PATH,
        REFERENCE_PATH,
    )
    invariants = {
        "target_identity_matches": identity["tool_matches"] and identity["json_matches"] and identity["markdown_matches"],
        "all_10_x189_false_accepts_reproduced": mutations["n_x189_false_accepts"] == 10,
        "all_10_x195_mutations_rejected": mutations["n_x195_strict_rejections"] == 10,
        "all_10_correct": mutations["n_correct"] == 10,
        "canonical_archive_accepted": canonical["accepted"],
        "all_8_legal_controls_accepted": controls["n_accepted"] == 8,
        "independent_anchor_exact": anchor_diff <= REL_TOL,
        "independent_budget_identity_exact": budget_diff <= REL_TOL,
    }
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "lane": "X195",
        "target": {
            "lane": "X189",
            "commit": TARGET_COMMIT,
            "tool_sha256": identity["tool_sha256"],
            "json_sha256": identity["json_sha256"],
            "markdown_sha256": identity["markdown_sha256"],
            "identity_matches": identity["tool_matches"] and identity["json_matches"] and identity["markdown_matches"],
        },
        "prereg": {
            "lane": "X195",
            "kind": "audit",
            "created_at": PREREG_CREATED_AT,
            "predicted_x189_false_accepts": 10,
            "predicted_x195_rejections": 10,
        },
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
        "independent_recompute": {
            "direct_anchor": anchor,
            "archived_anchor": archived_anchor,
            "archived_anchor_max_rel_diff": anchor_diff,
            "budget_identity_max_rel_diff": budget_diff,
            "max_relative_diff": max(anchor_diff, budget_diff),
            "tolerance": REL_TOL,
        },
        "summary": {
            "mutation_count": mutations["n_mutations"],
            "x189_false_accepts": mutations["n_x189_false_accepts"],
            "x195_strict_rejections": mutations["n_x195_strict_rejections"],
            "legal_control_count": controls["n_controls"],
            "legal_controls_accepted": controls["n_accepted"],
            "canonical_accepted": canonical["accepted"],
            "independent_anchor_max_rel_diff": anchor_diff,
            "independent_budget_identity_max_rel_diff": budget_diff,
            "gate_pass": all(invariants.values()),
        },
        "invariants": invariants,
        "findings": [
            {
                "id": "X195-F1",
                "severity": "HIGH",
                "title": "Top-level engineering and disposition claims are not bound",
                "evidence": "M01-M03 and M10 set cfd_validation, physical_C_T_accuracy_evaluated, engineering_acceptance, or disposition while X189 still selected the control row.",
                "impact": "A payload can assert CFD validation, physical accuracy, engineering acceptance, or approval without any supporting run.",
                "remediation": "Require validation flags to be false, acceptance to remain pending, and disposition to remain REQUEST_CHANGES.",
            },
            {
                "id": "X195-F2",
                "severity": "HIGH",
                "title": "Row-level stationarity and C_T claims are not bound",
                "evidence": "M04-M07 added stationary, C_T, physical_C_T_accuracy_evaluated, or engineering_acceptance fields; X189 eligible_count remained 1 and selected_id remained x143_valid_control.",
                "impact": "An unsteady or unvalidated candidate can carry fabricated physical claims into downstream budget consumers.",
                "remediation": "Reject unregistered row-level physical, stationarity, verdict, and acceptance claim fields.",
            },
            {
                "id": "X195-F3",
                "severity": "HIGH",
                "title": "Extra coverage dimensions can smuggle physical result claims",
                "evidence": "M08 added C_T=0.003142 and M09 added physical_error_pct=-100 as extra REAL coverage dimensions; both remained eligible.",
                "impact": "Coverage semantics can be confused with result or error claims, including impossible negative error values.",
                "remediation": "Reject unregistered physical-result and error dimensions in coverage while retaining safe extra configuration dimensions.",
            },
            {
                "id": "X195-F4",
                "severity": "MEDIUM",
                "title": "The X189 mutation campaign omits claim-binding families",
                "evidence": "X189 reports 36 passing tests and 10/10 rejections, but none of its ten mutations adds top-level, row-level, or extra-coverage physical claims.",
                "impact": "A green self-test does not establish semantic completeness of the strict gate.",
                "remediation": "Add predeclared claim-binding mutations and legal controls to the regression suite.",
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
            "X195 independently implements the missing claim-binding layer but delegates baseline row, plan, source, and cost checks to X189/X180.",
            "Anchor and budget identities are recomputed by separately coded arithmetic in this tool.",
        ],
        "overstated_claims_avoided": [
            "No archived or synthetic candidate is claimed physically accurate or stationary.",
            "No engineering acceptance or usability claim is made.",
            "No remote compute or solver validation is claimed.",
        ],
        "disposition": "REQUEST_CHANGES_TO_X189_STRICT_GATE",
    }
    report["stable_sha256"] = _stable_sha256(report)
    return report


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    independent = report["independent_recompute"]
    lines = [
        "# X195 — adversarial audit of the X189 strict confirmation-budget gate",
        "",
        "## 1. Case and contract",
        "",
        "X189 is a strict repair gate for confirmation-budget evidence. Its public contract is to reject unregistered identities, inconsistent semantics, unbound metadata, and incomplete costs. This audit asks a narrower question: can a payload add top-level engineering claims, row-level stationarity/C_T claims, or extra coverage physical dimensions and still remain eligible? The predeclared contract is 10/10 X189 false accepts, 10/10 X195 rejections, canonical acceptance with zero eligible rows, and 8/8 legal controls accepted.",
        "",
        "## 2. Method",
        "",
        "Each mutation starts from the same fully bound X143 control row and changes one concept. X189 and X195 are called on deep-copied payloads. X195 first rejects unbound claim fields, then delegates the remaining row/plan/source/cost checks to the target baseline. The frozen anchor is recomputed directly from the checked-in case and reference table; budget identities are recomputed with decimal arithmetic. No solver is run.",
        "",
        "## 3. Results",
        "",
        "| metric | result |",
        "|---|---:|",
        f"| X189 false accepts | {summary['x189_false_accepts']}/{summary['mutation_count']} |",
        f"| X195 strict rejections | {summary['x195_strict_rejections']}/{summary['mutation_count']} |",
        f"| X195 legal controls accepted | {summary['legal_controls_accepted']}/{summary['legal_control_count']} |",
        f"| canonical archive accepted | {summary['canonical_accepted']} |",
        f"| independent anchor max relative difference | {independent['archived_anchor_max_rel_diff']:.3e} |",
        f"| independent budget identity max relative difference | {independent['budget_identity_max_rel_diff']:.3e} |",
        "",
        "### Mutation replay",
        "",
        "| id | family | mutated claim | X189 selected | X195 rejected |",
        "|---|---|---|---|---|",
    ]
    for item in report["mutations"]["rows"]:
        lines.append(
            f"| {item['id']} | {item['family']} | {item['description']} | {item['x189']['selected_id']} | {item['x195_strict_reject']} |"
        )
    lines.extend(
        [
            "",
            "### Legal controls",
            "",
            "| control | description | X195 accepted |",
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
            f"The independent anchor maximum relative difference is **{independent['archived_anchor_max_rel_diff']:.3e}** and the budget-identity maximum relative difference is **{independent['budget_identity_max_rel_diff']:.3e}**, both below the predeclared `1e-12` threshold. These are evidence-consistency errors, not errors against the SUBOFF experimental anchor. The question “physical C_T error <3%?” is **not evaluated** because no solver result or qualified steady C_T is produced.",
            "",
            f"**Disposition: {report['disposition']}.** The X195 layer passes its canonical/mutation/control contract, but engineering acceptance remains pending independent review by a different model family.",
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
        print("X195 SELFTEST " + ("PASS" if ok else "FAIL"))
        return 0 if ok else 1
    json_text = _serialize(report)
    md_text = render_markdown(report)
    if args.check:
        json_ok = args.output.is_file() and args.output.read_text(encoding="utf-8") == json_text
        md_ok = args.markdown.is_file() and args.markdown.read_text(encoding="utf-8") == md_text
        if not (json_ok and md_ok):
            print("X195 --check FAIL: committed JSON/Markdown differs from a fresh build")
            return 1
        print("X195 --check PASS")
        print(f"stable_sha256={report['stable_sha256']}")
        print(f"gate_pass={report['summary']['gate_pass']}")
        return 0 if report["summary"]["gate_pass"] else 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json_text, encoding="utf-8")
    args.markdown.write_text(md_text, encoding="utf-8")
    print(f"X195 wrote {args.output} and {args.markdown}")
    return 0 if report["summary"]["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
