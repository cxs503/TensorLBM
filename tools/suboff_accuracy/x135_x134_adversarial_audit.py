#!/usr/bin/env python3
"""X135 adversarial audit of the X134 strict confirmation-budget reference.

The audit reproduces X134's committed baseline, then challenges its independent
reference with predeclared budget-identity, categorical-semantics, and row-ID
mutations.  A stricter reference is implemented here without calling X134's
selection helper.  No flow solver is run and no physical C_T accuracy is claimed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_JSON = Path("docs/suboff_accuracy/X135_x134_adversarial_audit.json")
DEFAULT_MARKDOWN = Path("docs/suboff_accuracy/X135_x134_adversarial_audit.md")
TARGET_COMMIT = "a74e8e93c6a76ebb363e1abd534c5f89e997613c"
REL_TOL = Decimal("1e-12")
TARGET_RE = 11_647_265.09120281
REQUIRED_DIMENSIONS = (
    "L",
    "Ma",
    "lattice",
    "GEMM",
    "checkpoint",
    "Re",
    "collision",
    "wall_treatment",
)
CATEGORICAL_DIMENSIONS = (
    "lattice",
    "GEMM",
    "checkpoint",
    "collision",
    "wall_treatment",
)
SOURCE_PATHS = (
    "tools/suboff_accuracy/x134_x125_adversarial_audit.py",
    "tools/suboff_accuracy/x134_test_x125_adversarial_audit.py",
    "docs/suboff_accuracy/X134_x125_adversarial_audit.json",
    "docs/suboff_accuracy/X134_x125_adversarial_audit.md",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _load_json_strict(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_constant,
    )


def _load_target(repo: Path) -> Any:
    path = repo / "tools/suboff_accuracy/x134_x125_adversarial_audit.py"
    spec = importlib.util.spec_from_file_location("x135_target_x134", path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load X134 module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _is_real(value: Any) -> bool:
    if type(value) is int:
        return True
    return type(value) is float and math.isfinite(value)


def _is_positive_real(value: Any) -> bool:
    return _is_real(value) and value > 0


def _is_nonnegative_real(value: Any) -> bool:
    return _is_real(value) and value >= 0


def _decimal(value: int | float) -> Decimal:
    if not _is_real(value):
        raise ValueError("expected a real JSON number")
    return Decimal(str(value))


def _close_decimal(actual: int | float, expected: Decimal) -> bool:
    return abs(_decimal(actual) - expected) <= REL_TOL * abs(expected)


def _valid_row() -> dict[str, Any]:
    wall_s = 0.3 * 240_000
    wall_h = wall_s / 3600.0
    return {
        "id": "valid_control",
        "L": 240.0,
        "Re": TARGET_RE,
        "step_semantics": "lattice_step",
        "budget_grade": "A",
        "budget": {
            "wall_h": wall_h,
            "node_hours": wall_h,
            "rank_hours": wall_h * 16,
            "steps": 240_000,
            "s_per_step": 0.3,
            "wall_s": wall_s,
            "nodes": 1,
            "procs": 16,
        },
        "coverage": {
            "L": {"status": "REAL", "value": 240.0},
            "Ma": {"status": "REAL", "value": 0.1},
            "lattice": {"status": "REAL", "value": "D3Q19"},
            "GEMM": {"status": "REAL", "value": "torch"},
            "checkpoint": {"status": "REAL", "value": "none"},
            "Re": {"status": "REAL", "value": TARGET_RE},
            "collision": {"status": "REAL", "value": "MRT"},
            "wall_treatment": {"status": "REAL", "value": "halfway_bounceback"},
        },
        "source_hash_match": True,
        "completed_runs": 1,
        "rc": 0,
    }


def _validate_budget(budget: Any) -> None:
    if not isinstance(budget, dict) or not _is_positive_real(budget.get("wall_h")):
        raise ValueError("budget.wall_h must be a positive finite real number")

    time_keys = ("s_per_step", "steps", "wall_s")
    present = [key for key in time_keys if key in budget]
    if present:
        if len(present) != len(time_keys):
            raise ValueError("partial step-time budget")
        if not _is_positive_real(budget["s_per_step"]):
            raise ValueError("budget.s_per_step must be positive and finite")
        if type(budget["steps"]) is not int or budget["steps"] <= 0:
            raise ValueError("budget.steps must be a positive integer")
        if not _is_positive_real(budget["wall_s"]):
            raise ValueError("budget.wall_s must be positive and finite")
        expected_wall_s = _decimal(budget["s_per_step"]) * Decimal(budget["steps"])
        expected_wall_h = expected_wall_s / Decimal(3600)
        if not _close_decimal(budget["wall_s"], expected_wall_s):
            raise ValueError("budget.wall_s is inconsistent with s_per_step and steps")
        if not _close_decimal(budget["wall_h"], expected_wall_h):
            raise ValueError("budget.wall_h is inconsistent with wall_s")

    for count_key, cost_key in (("nodes", "node_hours"), ("procs", "rank_hours")):
        count = budget.get(count_key)
        cost = budget.get(cost_key)
        if count is None and cost is None:
            continue
        if count is None or cost is None:
            raise ValueError(f"budget.{count_key} and {cost_key} must be paired")
        if type(count) is not int or count <= 0:
            raise ValueError(f"budget.{count_key} must be a positive integer")
        if not _is_positive_real(cost):
            raise ValueError(f"budget.{cost_key} must be positive and finite")
        expected = _decimal(budget["wall_h"]) * Decimal(count)
        if not _close_decimal(cost, expected):
            raise ValueError(f"budget.{cost_key} is inconsistent with wall_h and {count_key}")


def strict_selection_status(row: dict[str, Any], target_re: int | float) -> str:
    """Strict reference for X135; malformed evidence is WITHHELD."""
    if not isinstance(row, dict):
        return "WITHHELD"
    if row.get("budget") is None:
        return "NOT_SUPPORTED"
    if row.get("step_semantics") != "lattice_step":
        return "NOT_SUPPORTED"
    try:
        if not _is_positive_real(target_re):
            return "WITHHELD"
        if type(row.get("budget_grade")) is not str or row["budget_grade"] not in {"A", "B"}:
            return "WITHHELD"
        if type(row.get("rc")) is not int or row["rc"] != 0:
            return "WITHHELD"
        if type(row.get("completed_runs")) is not int or row["completed_runs"] <= 0:
            return "WITHHELD"
        if row.get("source_hash_match") is not True:
            return "WITHHELD"
        row_id = row.get("id")
        if type(row_id) is not str or not row_id.strip():
            return "WITHHELD"

        _validate_budget(row["budget"])

        coverage = row.get("coverage")
        if not isinstance(coverage, dict):
            return "WITHHELD"
        if "withheld_reasons" in coverage:
            reasons = coverage["withheld_reasons"]
            if not isinstance(reasons, list) or reasons:
                return "WITHHELD"
        for dimension in REQUIRED_DIMENSIONS:
            item = coverage.get(dimension)
            if not isinstance(item, dict) or item.get("status") != "REAL" or item.get("value") is None:
                return "WITHHELD"

        row_L = row.get("L")
        cov_L = coverage["L"]["value"]
        if not (_is_positive_real(row_L) and _is_positive_real(cov_L)):
            return "WITHHELD"
        if not _close_decimal(row_L, _decimal(cov_L)):
            return "WITHHELD"
        row_Re = row.get("Re")
        cov_Re = coverage["Re"]["value"]
        if not (_is_positive_real(row_Re) and _is_positive_real(cov_Re)):
            return "WITHHELD"
        if not _close_decimal(row_Re, _decimal(cov_Re)):
            return "WITHHELD"
        if not _close_decimal(cov_Re, _decimal(target_re)):
            return "WITHHELD"
        if not _is_nonnegative_real(coverage["Ma"]["value"]):
            return "WITHHELD"
        for dimension in CATEGORICAL_DIMENSIONS:
            value = coverage[dimension]["value"]
            if type(value) is not str or not value.strip():
                return "WITHHELD"
        return "ELIGIBLE"
    except (TypeError, ValueError, OverflowError, InvalidOperation):
        return "WITHHELD"


def _probe(case_id: str, family: str, description: str, mutate: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    return {"id": case_id, "family": family, "description": description, "mutate": mutate}


def probe_specs() -> list[dict[str, Any]]:
    return [
        _probe("B01", "budget_identity", "wall_s differs from s_per_step times steps", lambda r: r["budget"].update(wall_s=1.0)),
        _probe("B02", "budget_identity", "wall_h differs from wall_s divided by 3600", lambda r: r["budget"].update(wall_h=1.0)),
        _probe("B03", "budget_identity", "node_hours differs from wall_h times nodes", lambda r: r["budget"].update(node_hours=1.0)),
        _probe("B04", "budget_identity", "rank_hours differs from wall_h times procs", lambda r: r["budget"].update(rank_hours=1.0)),
        _probe("B05", "budget_identity", "steps differs from the step-time identity", lambda r: r["budget"].update(steps=1)),
        _probe("B06", "budget_identity", "nodes differs from the node-hour identity", lambda r: r["budget"].update(nodes=2)),
        _probe("B07", "budget_identity", "procs differs from the rank-hour identity", lambda r: r["budget"].update(procs=2)),
        _probe("B08", "budget_pairing", "nodes is positive but node_hours is null", lambda r: r["budget"].update(nodes=2, node_hours=None)),
        _probe("B09", "budget_pairing", "procs is positive but rank_hours is null", lambda r: r["budget"].update(procs=2, rank_hours=None)),
        _probe("B10", "budget_pairing", "node_hours is present but nodes is absent", lambda r: r["budget"].pop("nodes")),
        _probe("B11", "budget_pairing", "rank_hours is present but procs is absent", lambda r: r["budget"].pop("procs")),
        _probe("C01", "categorical_semantics", "lattice REAL value is numeric", lambda r: r["coverage"]["lattice"].update(value=1.0)),
        _probe("C02", "categorical_semantics", "GEMM REAL value is numeric", lambda r: r["coverage"]["GEMM"].update(value=1.0)),
        _probe("C03", "categorical_semantics", "checkpoint REAL value is numeric", lambda r: r["coverage"]["checkpoint"].update(value=1.0)),
        _probe("C04", "categorical_semantics", "collision REAL value is numeric", lambda r: r["coverage"]["collision"].update(value=1.0)),
        _probe("C05", "categorical_semantics", "wall_treatment REAL value is numeric", lambda r: r["coverage"]["wall_treatment"].update(value=1.0)),
        _probe("C06", "categorical_semantics", "lattice REAL value is negative numeric", lambda r: r["coverage"]["lattice"].update(value=-1.0)),
        _probe("C07", "categorical_semantics", "GEMM REAL value is zero numeric", lambda r: r["coverage"]["GEMM"].update(value=0.0)),
        _probe("I01", "row_identity", "row id is missing", lambda r: r.pop("id")),
        _probe("I02", "row_identity", "row id is null", lambda r: r.update(id=None)),
        _probe("I03", "row_identity", "row id is empty", lambda r: r.update(id="")),
        _probe("I04", "row_identity", "row id is a list", lambda r: r.update(id=[])),
        _probe("I05", "row_identity", "row id is boolean", lambda r: r.update(id=True)),
    ]


def _target_observation(target: Any, row: dict[str, Any]) -> dict[str, Any]:
    exception: str | None = None
    try:
        result = str(target.reference_selection_status(row, TARGET_RE))
        accepted = result == "ELIGIBLE"
    except Exception as exc:  # noqa: BLE001 - exact public exception is audit evidence
        exception = type(exc).__name__
        result = f"EXCEPTION:{exception}"
        accepted = False
    return {"accepted": accepted, "exception": exception, "result": result}


def _reference_observation(row: dict[str, Any]) -> dict[str, Any]:
    result = strict_selection_status(row, TARGET_RE)
    return {"accepted": result == "ELIGIBLE", "result": result}


def run_probes(target: Any) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for spec in probe_specs():
        row = _valid_row()
        spec["mutate"](row)
        observed = _target_observation(target, row)
        reference = _reference_observation(row)
        rows.append(
            {
                "id": spec["id"],
                "family": spec["family"],
                "description": spec["description"],
                "target": observed,
                "reference": reference,
                "target_false_accept": observed["accepted"],
                "reference_rejected": not reference["accepted"],
            }
        )

    controls: list[dict[str, Any]] = []

    def add_control(case_id: str, description: str, mutate: Callable[[dict[str, Any]], None]) -> None:
        row = _valid_row()
        mutate(row)
        observed = _target_observation(target, row)
        reference = _reference_observation(row)
        controls.append(
            {
                "id": case_id,
                "description": description,
                "target_accepted": observed["accepted"],
                "reference_accepted": reference["accepted"],
            }
        )

    add_control("L01", "full consistent budget and string categories", lambda r: None)
    add_control("L02", "cost-only wall-hour budget", lambda r: r.update(budget={"wall_h": r["budget"]["wall_h"]}))
    add_control("L03", "consistent two-node thirty-two-rank budget", lambda r: r["budget"].update(nodes=2, procs=32, node_hours=2 * r["budget"]["wall_h"], rank_hours=32 * r["budget"]["wall_h"]))
    add_control("L04", "zero Mach", lambda r: r["coverage"]["Ma"].update(value=0.0))
    add_control("L05", "L=120 with matching coverage", lambda r: (r.update(L=120.0), r["coverage"]["L"].update(value=120.0)))
    add_control("L06", "budget grade B", lambda r: r.update(budget_grade="B"))
    add_control("L07", "null node pair and consistent rank pair", lambda r: r["budget"].update(nodes=None, node_hours=None))
    add_control("L08", "empty withheld_reasons and two completed runs", lambda r: (r["coverage"].update(withheld_reasons=[]), r.update(completed_runs=2)))

    return {
        "probes": rows,
        "controls": controls,
        "n_probes": len(rows),
        "n_target_false_accepts": sum(row["target_false_accept"] for row in rows),
        "n_target_untyped_exceptions": sum(row["target"]["exception"] is not None for row in rows),
        "n_reference_rejections": sum(row["reference_rejected"] for row in rows),
        "n_controls": len(controls),
        "n_target_control_accepts": sum(row["target_accepted"] for row in controls),
        "n_reference_control_accepts": sum(row["reference_accepted"] for row in controls),
    }


def reproduce_baseline(repo: Path, target: Any) -> dict[str, Any]:
    fresh = target.build_audit(repo)
    committed = _load_json_strict(repo / "docs/suboff_accuracy/X134_x125_adversarial_audit.json")
    return {
        "committed_artifact_reproduced": fresh == committed,
        "n_evidence_rows": fresh["baseline"]["n_rows"],
        "n_source_hash_matches": fresh["baseline"]["n_source_hash_matches"],
        "n_budget_rows": fresh["baseline"]["n_budget_rows"],
        "n_budget_matches": fresh["baseline"]["n_budget_matches"],
        "max_budget_rel_diff": fresh["baseline"]["max_budget_rel_diff"],
        "n_target_defects": fresh["probes"]["n_target_defects"],
        "n_target_probes": fresh["probes"]["n_probes"],
        "n_original_controls": fresh["probes"]["n_controls"],
        "n_original_control_accepts": fresh["probes"]["n_reference_control_accepts"],
        "original_numeric_coverage_control_present": any(
            row["id"] == "C04" and row["description"] == "valid numeric coverage row"
            for row in fresh["probes"]["controls"]
        ),
    }


def _findings(probes: dict[str, Any]) -> list[dict[str, Any]]:
    by_family = {
        family: [row for row in probes["probes"] if row["family"] == family]
        for family in ("budget_identity", "budget_pairing", "categorical_semantics", "row_identity")
    }
    budget = by_family["budget_identity"] + by_family["budget_pairing"]
    categorical = by_family["categorical_semantics"]
    identity = by_family["row_identity"]
    return [
        {
            "id": "F1",
            "severity": "HIGH",
            "blocking": True,
            "title": "Strict reference never recomputes budget identities or count/cost pairing",
            "evidence": f"{sum(row['target_false_accept'] for row in budget)}/{len(budget)} budget mutations were ELIGIBLE; X135 rejected {sum(row['reference_rejected'] for row in budget)}/{len(budget)}.",
            "remediation": "When step-time fields are present, require all three and recompute wall_s, wall_h, node_hours, and rank_hours; require nodes/node_hours and procs/rank_hours to be paired.",
        },
        {
            "id": "F2",
            "severity": "HIGH",
            "blocking": True,
            "title": "REAL categorical dimensions accept numeric placeholders and nonpositive numbers",
            "evidence": f"{sum(row['target_false_accept'] for row in categorical)}/{len(categorical)} categorical mutations were ELIGIBLE. X134's own C04 legal control is a numeric-coverage row, which is not semantically categorical.",
            "remediation": "Require non-empty strings for lattice, GEMM, checkpoint, collision, and wall_treatment; replace the numeric-coverage legal control with a string-category control.",
        },
        {
            "id": "F3",
            "severity": "HIGH",
            "blocking": True,
            "title": "Row identity is not validated before candidate selection",
            "evidence": f"{sum(row['target_false_accept'] for row in identity)}/{len(identity)} missing, null, empty, container, or boolean ids were ELIGIBLE.",
            "remediation": "Require a non-empty string id before a row can be eligible; catalog-level validation should also reject duplicate ids.",
        },
        {
            "id": "F4",
            "severity": "MEDIUM",
            "blocking": False,
            "title": "Existing X134 tests encode the invalid numeric-category control",
            "evidence": "X134 test_legal_controls_are_accepted requires C04 to pass, so the current green suite protects the categorical false-accept behavior.",
            "remediation": "Add invariant tests for budget identities, count/cost pairing, categorical string semantics, and row identity rather than only replaying X125 probes.",
        },
    ]


def build_audit(repo: Path = ROOT) -> dict[str, Any]:
    repo = repo.resolve()
    target = _load_target(repo)
    baseline = reproduce_baseline(repo, target)
    probes = run_probes(target)
    findings = _findings(probes)
    baseline_pass = (
        baseline["committed_artifact_reproduced"]
        and baseline["n_evidence_rows"] == 5
        and baseline["n_source_hash_matches"] == 5
        and baseline["n_budget_rows"] == 4
        and baseline["n_budget_matches"] == 4
        and baseline["n_target_defects"] == 35
        and baseline["n_target_probes"] == 35
        and baseline["n_original_controls"] == 7
        and baseline["n_original_control_accepts"] == 7
    )
    strict_reference_pass = (
        probes["n_reference_rejections"] == probes["n_probes"]
        and probes["n_reference_control_accepts"] == probes["n_controls"]
    )
    hypothesis_supported = baseline_pass and strict_reference_pass and probes["n_target_false_accepts"] == 23
    return {
        "schema": "suboff-x134-strict-reference-adversarial-audit/v1",
        "tool": "X135",
        "target": "X134",
        "reviewed_commit": TARGET_COMMIT,
        "target_last_commit": TARGET_COMMIT,
        "source_sha256": {path: _sha256(repo / path) for path in SOURCE_PATHS},
        "scope": [
            "Read-only reproduction of X134 committed evidence and its 35 X125 counterexamples",
            "Twenty-three predeclared single-concept mutations of budget identity, categorical semantics, and row identity",
            "Eight legal controls covering full and cost-only budgets, multi-rank accounting, zero Mach, L=120, grade B, and null optional pairs",
            "Independent Decimal budget-identity and string-category reference",
        ],
        "baseline": baseline,
        "probes": probes,
        "findings": findings,
        "baseline_pass": baseline_pass,
        "strict_reference_pass": strict_reference_pass,
        "target_gate_pass": probes["n_target_false_accepts"] == 0,
        "hypothesis_supported": hypothesis_supported,
        "independence_limitations": [
            "Same executor and working-tree context; no second model or human reviewer repeated this audit",
            "The stricter reference shares the frozen protocol thresholds and checked-in X134 evidence",
            "No solver run, remote job, accelerator job, or physical C_T accuracy evaluation",
        ],
        "checks_not_run": [
            "Remote solver execution",
            "Independent run-length wall-clock validation",
            "Main-anchor C_T accuracy or stationarity",
            "Full repository test suite",
            "Independent second-model review",
            "Catalog-level duplicate-id selection test",
            "Concurrency, permissions, rollback, and large-allocation exhaustion",
        ],
        "disposition": "REQUEST_CHANGES",
        "disposition_reason": "X134's strict reference still accepts inconsistent budgets, numeric categorical placeholders, and missing or malformed row ids; do not use it to promote future confirmation candidates until repaired.",
        "overstated_claims_avoided": [
            "No archived or new C_T is claimed accurate or stationary",
            "No engineering acceptance or independent verification is claimed",
            "The X134 baseline and current zero-eligible X119 snapshot are preserved",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    baseline = payload["baseline"]
    probes = payload["probes"]
    lines = [
        "# X135 — adversarial audit of the X134 strict confirmation-budget reference",
        "",
        f"**Disposition:** `{payload['disposition']}`. Target gate pass: **{payload['target_gate_pass']}**; X135 strict reference pass: **{payload['strict_reference_pass']}**.",
        "",
        "## 1. Case and contract",
        "",
        f"- Reviewed X134 commit: `{payload['reviewed_commit']}`.",
        "- Contract: a strict confirmation-candidate reference must reject inconsistent cost accounting, semantically invalid REAL categories, and rows without a usable identity before selection.",
        "- Frozen physical thresholds are unchanged; this audit does not alter the SUBOFF C_T acceptance standard.",
        "",
        "## 2. Method and independence",
        "",
        "- Rebuilt X134's committed audit and reproduced its five evidence rows, four budgets, 35 X125 counterexamples, and seven original controls.",
        "- Applied 23 predeclared single-concept mutations to one valid row and compared X134.reference_selection_status with an independent Decimal/type-strict reference.",
        "- Used eight positive controls, including cost-only and full budgets, to exclude a reject-all implementation.",
        "- No solver steps, remote jobs, accelerator jobs, or physical C_T accuracy evaluation.",
        "- Independence limitation: same executor and working-tree context; no second model or human reviewer repeated this audit.",
        "",
        "## 3. Baseline reproduction",
        "",
        "| metric | result |",
        "|---|---:|",
        f"| X134 committed artifact reproduced | {baseline['committed_artifact_reproduced']} |",
        f"| evidence source hashes | {baseline['n_source_hash_matches']}/{baseline['n_evidence_rows']} |",
        f"| budget rows reproduced | {baseline['n_budget_matches']}/{baseline['n_budget_rows']} |",
        f"| X134 target defects reproduced | {baseline['n_target_defects']}/{baseline['n_target_probes']} |",
        f"| X134 original controls accepted | {baseline['n_original_control_accepts']}/{baseline['n_original_controls']} |",
        f"| invalid numeric-coverage control present | {baseline['original_numeric_coverage_control_present']} |",
        "",
        "## 4. Counterexamples and controls",
        "",
        f"- X134 false accepts: **{probes['n_target_false_accepts']}/{probes['n_probes']}**.",
        f"- X134 untyped exceptions: **{probes['n_target_untyped_exceptions']}/{probes['n_probes']}**.",
        f"- X135 strict reference rejections: **{probes['n_reference_rejections']}/{probes['n_probes']}**.",
        f"- Legal controls accepted by X134: **{probes['n_target_control_accepts']}/{probes['n_controls']}**; by X135: **{probes['n_reference_control_accepts']}/{probes['n_controls']}**.",
        "",
        "| case | family | mutation | X134 | X135 reference |",
        "|---|---|---|---|---|",
    ]
    for row in probes["probes"]:
        lines.append(f"| {row['id']} | {row['family']} | {row['description']} | {row['target']['result']} | {row['reference']['result']} |")
    lines.extend(["", "| control | description | X134 accepted | X135 accepted |", "|---|---|---:|---:|"])
    for row in probes["controls"]:
        lines.append(f"| {row['id']} | {row['description']} | {row['target_accepted']} | {row['reference_accepted']} |")
    lines.extend(["", "## 5. Severity-ranked findings", ""])
    for finding in payload["findings"]:
        lines.extend(
            [
                f"### {finding['id']} — {finding['severity']} — {finding['title']}",
                "",
                f"- Blocking: {finding['blocking']}",
                f"- Evidence: {finding['evidence']}",
                f"- Remediation: {finding['remediation']}",
                "",
            ]
        )
    lines.extend(["## 6. Checks not run and overstated claims avoided", ""])
    lines.extend(f"- {item}" for item in payload["checks_not_run"])
    lines.append("")
    lines.extend(f"- {item}" for item in payload["overstated_claims_avoided"])
    lines.extend(
        [
            "",
            "## 7. Error judgment and disposition",
            "",
            f"The X134 baseline is reproduced, but its strict reference is insufficient: **{probes['n_target_false_accepts']}/{probes['n_probes']}** predeclared malformed cases were accepted, while X135 rejected **{probes['n_reference_rejections']}/{probes['n_probes']}** and accepted **{probes['n_reference_control_accepts']}/{probes['n_controls']}** legal controls.",
            "",
            "Physical C_T error against the experimental anchor is **not evaluated** because no solver run was performed; the answer to “within 3%?” is therefore **not evaluated**, not passed.",
            "",
            f"**{payload['disposition']}** — {payload['disposition_reason']}",
            "",
            "Status: **待独立复核**.",
            "",
        ]
    )
    return "\n".join(lines)


def _serialize(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def write_outputs(payload: dict[str, Any], json_path: Path = DEFAULT_JSON, markdown_path: Path = DEFAULT_MARKDOWN) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(_serialize(payload), encoding="utf-8")
    markdown_path.write_text(render_markdown(payload), encoding="utf-8")


def check_evidence(repo: Path = ROOT, json_path: Path = DEFAULT_JSON, markdown_path: Path = DEFAULT_MARKDOWN) -> tuple[bool, dict[str, Any]]:
    payload = build_audit(repo)
    json_ok = json_path.is_file() and json_path.read_text(encoding="utf-8") == _serialize(payload)
    markdown_ok = markdown_path.is_file() and markdown_path.read_text(encoding="utf-8") == render_markdown(payload)
    ok = json_ok and markdown_ok and payload["baseline_pass"] and payload["strict_reference_pass"] and payload["hypothesis_supported"]
    return ok, payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true", help="write fresh evidence")
    action.add_argument("--check", action="store_true", help="verify committed evidence exactly")
    args = parser.parse_args(argv)
    if args.check:
        ok, payload = check_evidence(args.repo.resolve(), args.output, args.markdown)
        print(json.dumps({"ok": ok, "baseline_pass": payload["baseline_pass"], "strict_reference_pass": payload["strict_reference_pass"], "target_gate_pass": payload["target_gate_pass"], "target_false_accepts": payload["probes"]["n_target_false_accepts"], "reference_rejections": payload["probes"]["n_reference_rejections"]}, sort_keys=True))
        return 0 if ok else 1
    payload = build_audit(args.repo.resolve())
    write_outputs(payload, args.output, args.markdown)
    print(json.dumps({"written": [str(args.output), str(args.markdown)], "target_false_accepts": payload["probes"]["n_target_false_accepts"], "reference_rejections": payload["probes"]["n_reference_rejections"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
