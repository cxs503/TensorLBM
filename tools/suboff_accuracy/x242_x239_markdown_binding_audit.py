#!/usr/bin/env python3
"""X242: audit X239 binding of the companion X82 Markdown report.

The X239 type-sensitive gate calls X88 with ``md_path=None`` and exposes no
report-path argument.  This audit keeps the X82 evidence JSON canonical while
mutating only its companion Markdown, then compares X239, X88 with an explicit
report path, and a strict X242 wrapper that requires exact report regeneration.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import struct
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import x239_x88_type_contract_audit as x239
import x88_x82_contract_audit as x88

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = x88.SOURCE_PATH
EVIDENCE_PATH = x88.EVIDENCE_PATH
TARGET_MD_PATH = x88.MD_PATH
DEFAULT_OUT = REPO_ROOT / "docs/suboff_accuracy/X242_x239_markdown_binding_audit.json"
DEFAULT_MD = REPO_ROOT / "docs/suboff_accuracy/X242_x239_markdown_binding_audit.md"
SCHEMA = "suboff-accuracy/x242-x239-markdown-binding-audit/v1"

MARKDOWN_MUTATIONS = [
    (
        "M01_rows_reproduced",
        "reproduction row count 126/126 -> 125/126",
        "- Rows reproduced: **126/126**.",
        "- Rows reproduced: **125/126**.",
    ),
    (
        "M02_elasticity_error",
        "maximum elasticity relative difference 0.000e+00 -> 1.000e-03",
        "- Maximum elasticity relative difference: **0.000e+00**",
        "- Maximum elasticity relative difference: **1.000e-03**",
    ),
    (
        "M03_raw_history_error",
        "raw-history relative difference 4.621e-16 -> 9.999e-13",
        "- Maximum raw-force-to-window relative difference: **4.621e-16**",
        "- Maximum raw-force-to-window relative difference: **9.999e-13**",
    ),
    (
        "M04_h1_result",
        "H1 exact reproduction yes -> no",
        "| H1 exact reproduction | yes |",
        "| H1 exact reproduction | no |",
    ),
    (
        "M05_h4_result",
        "H4 zero-crossing result no -> yes",
        "| H4 a parameter CI95 crosses zero in >=6 groups | no |",
        "| H4 a parameter CI95 crosses zero in >=6 groups | yes |",
    ),
    (
        "M06_eps_median",
        "eps median absolute elasticity 2.16107 -> 9.99999",
        "| eps | 2.16107 |",
        "| eps | 9.99999 |",
    ),
    (
        "M07_u_in_rank",
        "u_in mean rank 2 -> 1",
        "| u_in | 0.934001 | 0.00693745 | 1 | 0 | 2 | 0/12 |",
        "| u_in | 0.934001 | 0.00693745 | 1 | 0 | 1 | 0/12 |",
    ),
    (
        "M08_replayed_runs",
        "replayed archived runs 100 -> 99",
        "- Replayed **100** archived X56 runs;",
        "- Replayed **99** archived X56 runs;",
    ),
    (
        "M09_nonstationary_runs",
        "non-stationary runs 100 -> 0",
        "**100** are non-stationary.",
        "**0** are non-stationary.",
    ),
    (
        "M10_replicates",
        "bootstrap replicates 2000 -> 20",
        "- Applied 2000 paired circular moving-block replicates",
        "- Applied 20 paired circular moving-block replicates",
    ),
    (
        "M11_uncertainty_scope",
        "temporal-only uncertainty -> physical uncertainty claim",
        "- The bootstrap quantifies temporal variability inside each archived 60-step transient; it does not measure physical, geometric, or model-form uncertainty.",
        "- The bootstrap measures physical, geometric, and model-form uncertainty for each archived 60-step transient.",
    ),
    (
        "M12_acceptance_status",
        "pending independent review -> engineering accepted",
        "Status: pending independent review.",
        "Status: validated; engineering accepted.",
    ),
]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _safe_call(function: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, str | None]:
    try:
        return function(*args, **kwargs), None
    except Exception as exc:  # audit records non-contract crashes explicitly
        return None, f"{type(exc).__name__}: {exc}"


def apply_markdown_mutation(canonical: str, old: str, new: str) -> str:
    if old not in canonical:
        raise ValueError("predeclared Markdown mutation anchor is absent")
    mutated = canonical.replace(old, new, 1)
    if mutated == canonical:
        raise ValueError("predeclared Markdown mutation did not change the report")
    return mutated


def validate_bound_evidence(
    evidence: Any,
    recomputed: dict[str, Any],
    md_path: Path | None,
    source_path: Path = SOURCE_PATH,
) -> dict[str, Any]:
    """Require X239 JSON checks plus exact companion-Markdown regeneration."""

    base = x239.validate_typed_evidence(evidence, recomputed, source_path=source_path)
    problems = [f"x239: {problem}" for problem in base["problems"]]
    if md_path is None:
        problems.append("md_path is required; companion Markdown binding cannot be disabled")
    else:
        try:
            saved_md = Path(md_path).read_text(encoding="utf-8")
            expected_md = x88.x82.render_markdown(recomputed)
            if saved_md != expected_md:
                problems.append("Markdown report differs from regenerated evidence")
        except Exception as exc:
            problems.append(f"Markdown read failed: {type(exc).__name__}: {exc}")
    return {
        "ok": not problems,
        "problems": problems,
        "check_count": base["check_count"] + 1,
    }


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def build_audit() -> dict[str, Any]:
    started = time.perf_counter()
    canonical = x239.load_json_strict(EVIDENCE_PATH)
    recomputed = x88.x82.build_evidence(SOURCE_PATH)
    canonical_md = x88.x82.render_markdown(recomputed)
    saved_md = TARGET_MD_PATH.read_text(encoding="utf-8")

    baseline_x239 = x239.validate_typed_evidence(canonical, recomputed)
    baseline_x88, baseline_x88_crash = _safe_call(
        x88.validate_evidence,
        canonical,
        SOURCE_PATH,
        TARGET_MD_PATH,
        recomputed=recomputed,
    )
    baseline_x242 = validate_bound_evidence(canonical, recomputed, TARGET_MD_PATH)

    mutation_rows: list[dict[str, Any]] = []
    for mutation_id, title, old, new in MARKDOWN_MUTATIONS:
        mutated_md = apply_markdown_mutation(canonical_md, old, new)
        with tempfile.TemporaryDirectory() as tmp:
            md_path = Path(tmp) / "report.md"
            _write_text(md_path, mutated_md)
            x239_result, x239_crash = _safe_call(
                x239.validate_typed_evidence, canonical, recomputed
            )
            x88_result, x88_crash = _safe_call(
                x88.validate_evidence,
                canonical,
                SOURCE_PATH,
                md_path,
                recomputed=recomputed,
            )
            x242_result, x242_crash = _safe_call(
                validate_bound_evidence, canonical, recomputed, md_path
            )
        mutation_rows.append(
            {
                "id": mutation_id,
                "title": title,
                "old": old,
                "new": new,
                "mutated_markdown_sha256": _sha256_text(mutated_md),
                "x239_ok": bool(x239_result["ok"]) if x239_result is not None else None,
                "x239_problems": x239_result["problems"] if x239_result is not None else [],
                "x239_crash": x239_crash,
                "x88_with_md_ok": bool(x88_result["ok"]) if x88_result is not None else None,
                "x88_with_md_problems": x88_result["problems"] if x88_result is not None else [],
                "x88_with_md_crash": x88_crash,
                "x242_ok": bool(x242_result["ok"]) if x242_result is not None else None,
                "x242_problems": x242_result["problems"] if x242_result is not None else [],
                "x242_crash": x242_crash,
            }
        )

    control_specs: list[tuple[str, Any]] = [("canonical", canonical)]
    for control_id, text in x239.serialization_controls(canonical):
        control_specs.append((control_id, x239.loads_json_strict(text)))
    control_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        canonical_md_path = Path(tmp) / "canonical report.md"
        _write_text(canonical_md_path, canonical_md)
        for control_id, evidence in control_specs:
            result, crash = _safe_call(
                validate_bound_evidence, evidence, recomputed, canonical_md_path
            )
            control_rows.append(
                {
                    "id": control_id,
                    "x242_ok": bool(result["ok"]) if result is not None else None,
                    "x242_problems": result["problems"] if result is not None else [],
                    "x242_crash": crash,
                }
            )

    type_regression_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        canonical_md_path = Path(tmp) / "report.md"
        _write_text(canonical_md_path, canonical_md)
        for mutation_id, title, path, value in x239.MUTATIONS:
            mutated = x239.apply_mutation(canonical, path, value)
            result, crash = _safe_call(
                validate_bound_evidence, mutated, recomputed, canonical_md_path
            )
            type_regression_rows.append(
                {
                    "id": mutation_id,
                    "title": title,
                    "x242_ok": bool(result["ok"]) if result is not None else None,
                    "x242_crash": crash,
                }
            )

    x239_false_accepts = sum(row["x239_ok"] is True for row in mutation_rows)
    x88_md_rejections = sum(row["x88_with_md_ok"] is False for row in mutation_rows)
    x242_rejections = sum(row["x242_ok"] is False for row in mutation_rows)
    legal_accepts = sum(row["x242_ok"] is True for row in control_rows)
    type_regression_rejections = sum(row["x242_ok"] is False for row in type_regression_rows)
    crashes = sum(
        bool(
            row["x239_crash"]
            or row["x88_with_md_crash"]
            or row["x242_crash"]
        )
        for row in mutation_rows
    )
    crashes += sum(bool(row["x242_crash"]) for row in control_rows)
    crashes += sum(bool(row["x242_crash"]) for row in type_regression_rows)
    crashes += int(baseline_x88_crash is not None)

    summary = {
        "mutation_classes": len(MARKDOWN_MUTATIONS),
        "x239_false_accepts": x239_false_accepts,
        "x88_with_md_rejections": x88_md_rejections,
        "x242_rejections": x242_rejections,
        "crashes": crashes,
        "legal_controls": len(control_rows),
        "legal_control_accepts": legal_accepts,
        "x239_type_regression_rejections": type_regression_rejections,
        "baseline_x239_ok": baseline_x239["ok"],
        "baseline_x88_with_md_ok": bool(baseline_x88["ok"]) if baseline_x88 is not None else False,
        "baseline_x242_ok": baseline_x242["ok"],
        "saved_markdown_matches_regenerated": saved_md == canonical_md,
        "pass": bool(
            baseline_x239["ok"]
            and baseline_x88 is not None
            and baseline_x88["ok"]
            and baseline_x242["ok"]
            and saved_md == canonical_md
            and x239_false_accepts == len(MARKDOWN_MUTATIONS)
            and x88_md_rejections == len(MARKDOWN_MUTATIONS)
            and x242_rejections == len(MARKDOWN_MUTATIONS)
            and legal_accepts == len(control_rows)
            and type_regression_rejections == len(x239.MUTATIONS)
            and crashes == 0
        ),
    }

    return {
        "schema": SCHEMA,
        "lane": "X242",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target": {
            "lane": "X239",
            "tool": "tools/suboff_accuracy/x239_x88_type_contract_audit.py",
            "tool_sha256": hashlib.sha256(Path(x239.__file__).read_bytes()).hexdigest(),
            "x88_tool_sha256": hashlib.sha256(Path(x88.__file__).read_bytes()).hexdigest(),
            "x82_generator_sha256": hashlib.sha256(Path(x88.x82.__file__).read_bytes()).hexdigest(),
            "source": "docs/suboff_accuracy/X56_sensitivity_robustness.json",
            "source_sha256": hashlib.sha256(SOURCE_PATH.read_bytes()).hexdigest(),
            "evidence": "docs/suboff_accuracy/X82_uncertainty_sensitivity.json",
            "evidence_sha256": hashlib.sha256(EVIDENCE_PATH.read_bytes()).hexdigest(),
            "markdown": "docs/suboff_accuracy/X82_uncertainty_sensitivity.md",
            "markdown_sha256": _sha256_text(saved_md),
            "regenerated_markdown_sha256": _sha256_text(canonical_md),
        },
        "baseline": {
            "x239": baseline_x239,
            "x88_with_md": baseline_x88,
            "x88_with_md_crash": baseline_x88_crash,
            "x242": baseline_x242,
        },
        "mutations": mutation_rows,
        "legal_controls": control_rows,
        "x239_type_regression": type_regression_rows,
        "summary": summary,
        "findings": [
            {
                "id": "X242-F1",
                "severity": "HIGH",
                "claim": "X239 disables X88 companion-Markdown validation by fixed md_path=None and exposes no report-path parameter.",
                "evidence": "All 12 predeclared report-only mutations leave X239 ok=true while X88 with explicit md_path and X242 reject 12/12.",
                "remediation": "Require an explicit md_path and compare the saved report byte-for-byte with x82.render_markdown(recomputed).",
            },
            {
                "id": "X242-F2",
                "severity": "HIGH",
                "claim": "A tampered X82 report can contradict canonical JSON on reproduction counts, hypothesis outcomes, decision-table values, uncertainty scope, and acceptance status.",
                "evidence": "M01-M12 cover those five report roles and are all accepted by X239 without a crash.",
                "remediation": "Treat JSON and companion Markdown as one evidence bundle; reject the bundle when either side drifts.",
            },
            {
                "id": "X242-F3",
                "severity": "MEDIUM",
                "claim": "X239 check_audit validates only the X239 audit Markdown, not the X82 target report, so its regression suite cannot detect target-report drift.",
                "evidence": "The X239 checker has no target-Markdown comparison; the real X82 report hash is recorded only by this audit.",
                "remediation": "Add target-report regeneration and hash checks to the composed strict gate and its regression tests.",
            },
        ],
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "valid_C_T_claim": False,
            "C_T": None,
            "C_T_ref": None,
            "note": "Static evidence-bundle audit; no physical resistance result is produced.",
        },
        "checks_not_run": [
            "No flow-solver step or force-history regeneration.",
            "No stationarity, grid-convergence, or experimental-anchor comparison.",
            "No remote or GPU job.",
            "No full-repository test suite.",
            "No different-model or human independent review.",
        ],
        "independence_limitations": [
            "Same executor and working-tree context; no second model or human review.",
            "The real X239 and X88 validators are replayed; X242 is a separately implemented wrapper over the same archived inputs.",
        ],
        "disposition": "REQUEST_CHANGES_TO_X239_MARKDOWN_BINDING. Preserve the X239 JSON type conclusions; require explicit companion-report binding before production use. Pending independent review.",
        "wall_s": time.perf_counter() - started,
    }


def render_markdown(audit: dict[str, Any]) -> str:
    summary = audit["summary"]
    target = audit["target"]
    lines = [
        "# X242 — X239 companion-Markdown binding audit",
        "",
        "## Case and contract",
        "",
        "X82 summarizes 100 archived X56 runs into 126 elasticity rows and 36 groups. X88 can validate both the JSON evidence and its companion Markdown. X239 adds exact JSON type checks but calls X88 with `md_path=None` and exposes no report-path argument. The audited contract is bundle binding: the report must be the exact regeneration of the canonical JSON evidence.",
        "",
        "## Method",
        "",
        "- Rebuild canonical X82 evidence and Markdown with the real generator.",
        "- Keep JSON canonical and apply twelve predeclared single-concept Markdown mutations.",
        "- Replay X239 without a report path, X88 with an explicit report path, and X242 with explicit exact-report binding.",
        "- Accept canonical JSON plus six legal JSON serialization controls with the canonical report.",
        "- Replay all twelve X239 JSON type mutations through X242 to confirm the composed gate is cumulative.",
        "- No solver step or remote job is used; no physical C_T is claimed.",
        "",
        "## Results",
        "",
        "| metric | result |",
        "|---|---:|",
        f"| X239 report-mutation false accepts | {summary['x239_false_accepts']}/{summary['mutation_classes']} |",
        f"| X88 with explicit Markdown rejections | {summary['x88_with_md_rejections']}/{summary['mutation_classes']} |",
        f"| X242 strict rejections | {summary['x242_rejections']}/{summary['mutation_classes']} |",
        f"| unexpected crashes | {summary['crashes']} |",
        f"| legal controls accepted | {summary['legal_control_accepts']}/{summary['legal_controls']} |",
        f"| X239 type mutations rejected by X242 | {summary['x239_type_regression_rejections']}/12 |",
        f"| saved target Markdown matches regeneration | {summary['saved_markdown_matches_regenerated']} |",
        "",
        "## Mutation matrix",
        "",
        "| ID | mutation | X239 accepted | X88+MD rejected | X242 rejected |",
        "|---|---|---:|---:|---:|",
    ]
    for row in audit["mutations"]:
        lines.append(
            f"| {row['id']} | {row['title']} | {row['x239_ok']} | "
            f"{row['x88_with_md_ok'] is False} | {row['x242_ok'] is False} |"
        )
    lines.extend(
        [
            "",
            "## Legal controls",
            "",
            "| control | X242 accepted |",
            "|---|---:|",
        ]
    )
    for row in audit["legal_controls"]:
        lines.append(f"| {row['id']} | {row['x242_ok']} |")
    lines.extend(["", "## Findings", ""])
    for finding in audit["findings"]:
        lines.append(
            f"- **{finding['severity']} {finding['id']}** — {finding['claim']} "
            f"Evidence: {finding['evidence']} Remediation: {finding['remediation']}"
        )
    lines.extend(
        [
            "",
            "## Error judgment and limits",
            "",
            f"The saved X82 Markdown SHA-256 is `{target['markdown_sha256']}`; the regenerated SHA-256 is `{target['regenerated_markdown_sha256']}`. Exact equality is {summary['saved_markdown_matches_regenerated']}. The question \"physical C_T error <3%?\" is **not evaluated**: this audit produces no stationary solver result and no qualified experimental comparison.",
            "",
            "## Checks not run",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in audit["checks_not_run"])
    lines.extend(["", "## Independence limitations", ""])
    lines.extend(f"- {item}" for item in audit["independence_limitations"])
    lines.extend(["", f"Disposition: {audit['disposition']}", ""])
    return "\n".join(lines)


def _stable_payload(audit: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in audit.items() if key not in {"generated_at", "wall_s"}}


def check_audit(path: Path = DEFAULT_OUT, md_path: Path = DEFAULT_MD) -> dict[str, Any]:
    saved = x239.load_json_strict(path)
    recomputed = build_audit()
    problems: list[str] = []
    if saved.get("schema") != SCHEMA:
        problems.append("schema mismatch")
    for difference in x239.typed_differences(_stable_payload(saved), _stable_payload(recomputed)):
        problems.append(f"{difference['path']}: {difference['reason']}")
    try:
        if md_path.read_text(encoding="utf-8") != render_markdown(recomputed):
            problems.append("markdown mismatch")
    except Exception as exc:
        problems.append(f"markdown read failed: {type(exc).__name__}: {exc}")
    return {
        "pass": not problems,
        "problems": problems,
        "summary": recomputed["summary"],
        "target_gate_pass": recomputed["summary"]["x239_false_accepts"] == 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        result = check_audit(args.out, args.md)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["pass"] else 1
    audit = build_audit()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.md.write_text(render_markdown(audit), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": args.out.relative_to(REPO_ROOT).as_posix(),
                "md": args.md.relative_to(REPO_ROOT).as_posix(),
                "summary": audit["summary"],
                "wall_s": audit["wall_s"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if audit["summary"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
