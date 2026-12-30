#!/usr/bin/env python3
"""X202 — independent adversarial audit of the X195 H4 boundary harness.

The audit has two measured parts:
1. replay the X195 harness at a reduced micro scale and inspect its data flow;
2. run the already-reviewed X120 boundary operators through the production
   wall-model runner as a distinguishing experiment.

No result in this file is a stationary physical C_T or an engineering
acceptance claim.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tools" / "suboff_accuracy")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import x120_boundary_variants as x120  # noqa: E402
import x195_h4_sensitivity as x195  # noqa: E402

SCHEMA = "suboff-accuracy/x202-x195-h4-audit/v1"
VARIANTS = ("baseline", "equilibrium_inlet", "full_zero_gradient_outlet")
TARGET_COMMIT = "8bff68eac83683b174d4386232c6029381a9c400"
TARGET_TOOL = "tools/suboff_accuracy/x195_h4_sensitivity.py"
TARGET_RESULT = "docs/suboff_accuracy/X195_h4_sensitivity.json"
TARGET_TOOL_SHA256 = "0ef9cc33f2fa7625d6fed9dce84a483dade613c6963c8fb707c3c0e3720f6e3d"
TARGET_RESULT_SHA256 = "13a712f2c29c17307a5f4dfae9e10a13578ca4bb3f111216caf2dca306c62603"
PREREG = REPO_ROOT / "docs" / "suboff_accuracy" / "X202_prereg.json"
DEFAULT_OUT = REPO_ROOT / "docs" / "suboff_accuracy" / "X202_x195_h4_audit.json"
DEFAULT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X202_x195_h4_audit.md"
REDUCED_L = 20.0
REDUCED_STEPS = 40
REDUCED_WARMUP = 10
REAL_L = 20
REAL_STEPS = 80
REAL_WARMUP = 20
MIN_REAL_CT_DELTA = 1.0e-6


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_float(value: Any) -> bool:
    return type(value) is float


def _is_number(value: Any) -> bool:
    return type(value) in (int, float)


def _limit_affinity(max_cpus: int = 4) -> int:
    """Keep the micro replay within a small CPU budget."""
    try:
        current = sorted(os.sched_getaffinity(0))
        chosen = set(current[:max_cpus])
        os.sched_setaffinity(0, chosen)
        return len(chosen)
    except (AttributeError, OSError):
        return 0


def ast_variant_audit(path: Path = REPO_ROOT / TARGET_TOOL) -> dict[str, Any]:
    """Independently inspect where ``variant`` can influence the X195 harness."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run_variant"
    )
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(function):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    loads = [node for node in ast.walk(function) if isinstance(node, ast.Name) and node.id == "variant" and isinstance(node.ctx, ast.Load)]
    contexts: list[str] = []
    only_tag = True
    for node in loads:
        cursor: ast.AST | None = node
        in_tag = False
        while cursor is not None:
            if isinstance(cursor, ast.keyword) and cursor.arg == "tag":
                in_tag = True
                break
            cursor = parents.get(cursor)
        only_tag = only_tag and in_tag
        contexts.append("tag" if in_tag else "non_tag")
    config_calls = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "SuboffFastConfig"
    ]
    _require(len(config_calls) == 1, "X202 expected exactly one SuboffFastConfig construction")
    config_keywords = [keyword.arg for keyword in config_calls[0].keywords]
    run_calls = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "run_suboff_fast"
    ]
    _require(len(run_calls) == 1, "X202 expected exactly one production solver call")
    _require(len(run_calls[0].args) == 1 and not run_calls[0].keywords, "X202 expected run_suboff_fast(cfg)")
    return {
        "function": "run_variant",
        "variant_load_count": len(loads),
        "variant_load_contexts": contexts,
        "variant_only_in_tag": bool(only_tag),
        "config_keywords": config_keywords,
        "config_has_variant_or_boundary_keyword": any(
            key in {"variant", "boundary", "boundary_variant", "bc"} for key in config_keywords
        ),
        "solver_call": "run_suboff_fast(cfg)",
    }


def archived_x195_summary(path: Path = REPO_ROOT / TARGET_RESULT) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    runs = data.get("runs", {})
    _require(tuple(runs) == VARIANTS, "X202 archived X195 run order changed")
    ignored = {"tag", "wall_s", "ms_per_step", "ms_min", "mlups", "setup_s_max"}
    filtered = {
        name: {key: value for key, value in run.items() if key not in ignored}
        for name, run in runs.items()
    }
    fingerprints = {name: _canonical_sha256(value) for name, value in filtered.items()}
    ct_values = {name: run.get("C_T") for name, run in runs.items()}
    return {
        "source_sha256": _sha256_file(path),
        "C_T": ct_values,
        "diffs_pct": data.get("diffs_pct"),
        "config_fingerprints": fingerprints,
        "configs_equal_except_tag_and_timing": len(set(fingerprints.values())) == 1,
        "ignored_fields": sorted(ignored),
        "max_abs_C_T_delta": max(abs(value - ct_values["baseline"]) for value in ct_values.values()),
    }


def run_reduced_x195() -> dict[str, Any]:
    """Run the real X195 harness with only its scale constants reduced."""
    original = (x195.L, x195.STEPS, x195.WARMUP)
    x195.L, x195.STEPS, x195.WARMUP = REDUCED_L, REDUCED_STEPS, REDUCED_WARMUP
    runs: dict[str, Any] = {}
    started = time.perf_counter()
    try:
        for variant in VARIANTS:
            arm_started = time.perf_counter()
            result = x195.run_variant(variant)
            runs[variant] = {
                "result": result,
                "audit_wall_s": time.perf_counter() - arm_started,
            }
    finally:
        x195.L, x195.STEPS, x195.WARMUP = original
    ct_values = {name: record["result"].get("C_T") for name, record in runs.items()}
    for name, record in runs.items():
        result = record["result"]
        _require("error" not in result, f"X202 reduced X195 arm failed: {name}: {result.get('error')}")
        _require(isinstance(ct_values[name], (int, float)) and math.isfinite(ct_values[name]), f"X202 invalid C_T: {name}")
    return {
        "L": REDUCED_L,
        "steps": REDUCED_STEPS,
        "warmup": REDUCED_WARMUP,
        "runs": runs,
        "C_T": ct_values,
        "max_abs_C_T_delta": max(abs(value - ct_values["baseline"]) for value in ct_values.values()),
        "wall_s": time.perf_counter() - started,
        "note": "Real solver replay; diagnostic only. The X195 harness does not expose a per-step force history.",
    }


def run_real_x120() -> dict[str, Any]:
    """Run actual boundary variants through the production wall-model runner."""
    runs: dict[str, Any] = {}
    started = time.perf_counter()
    for variant in VARIANTS:
        runs[variant] = x120.run_arm(
            L=REAL_L,
            variant=variant,
            steps=REAL_STEPS,
            warmup=REAL_WARMUP,
            u_in=0.06,
            reynolds=1000.0,
            resolved_reynolds=1000.0,
        )
    baseline = runs["baseline"]["ct_series"]
    pairwise = []
    for variant in VARIANTS[1:]:
        series = runs[variant]["ct_series"]
        deltas = [abs(left - right) for left, right in zip(baseline, series)]
        pairwise.append(
            {
                "left": "baseline",
                "right": variant,
                "max_abs_ct_delta": max(deltas),
                "mean_ct_delta_pct": abs(runs[variant]["C_T"] - runs["baseline"]["C_T"])
                / abs(runs["baseline"]["C_T"])
                * 100.0,
            }
        )
    return {
        "L": REAL_L,
        "steps": REAL_STEPS,
        "warmup": REAL_WARMUP,
        "runs": runs,
        "pairwise": pairwise,
        "max_abs_ct_delta": max(row["max_abs_ct_delta"] for row in pairwise),
        "wall_s": time.perf_counter() - started,
        "note": "Real production boundary-operator replay; all arms are explicitly unstationary.",
    }


def build_payload() -> dict[str, Any]:
    static = ast_variant_audit()
    archived = archived_x195_summary()
    reduced = run_reduced_x195()
    real = run_real_x120()
    synthetic = x120.synthetic_probe()
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "lane": "X202",
        "kind": "audit",
        "target": {
            "lane": "X195",
            "commit": TARGET_COMMIT,
            "tool": TARGET_TOOL,
            "tool_sha256": _sha256_file(REPO_ROOT / TARGET_TOOL),
            "result": TARGET_RESULT,
            "result_sha256": _sha256_file(REPO_ROOT / TARGET_RESULT),
        },
        "prereg": {
            "path": "docs/suboff_accuracy/X202_prereg.json",
            "sha256": _sha256_file(PREREG),
        },
        "scope": {
            "reduced_x195": {"L": REDUCED_L, "steps": REDUCED_STEPS, "warmup": REDUCED_WARMUP},
            "real_x120": {"L": REAL_L, "steps": REAL_STEPS, "warmup": REAL_WARMUP},
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
            "solver_steps": 3 * REDUCED_STEPS + 3 * REAL_STEPS,
        },
        "static_audit": static,
        "archived_x195": archived,
        "reduced_x195": reduced,
        "real_x120": real,
        "synthetic_probe": synthetic,
        "adjudication": {
            "label": "FALSIFIED_X195_H4_CONFIRMATION",
            "x195_variant_only_in_tag": static["variant_only_in_tag"],
            "x195_reduced_max_abs_ct_delta": reduced["max_abs_C_T_delta"],
            "x120_real_max_abs_ct_delta": real["max_abs_ct_delta"],
            "h4_confirmed_by_x195": False,
            "reason": "X195 never switches the boundary operator; its zero difference is a harness artifact. X120 real variants change the production C_T series.",
        },
        "findings": [
            {
                "id": "X202-F1",
                "severity": "HIGH",
                "title": "X195 variant is inert",
                "evidence": "variant has one load and it is only the tag keyword; no config or solver argument carries it.",
            },
            {
                "id": "X202-F2",
                "severity": "HIGH",
                "title": "X195 zero difference is reproduced without boundary changes",
                "evidence": "Three real reduced X195 arms have identical C_T; archived full-scale arms are also identical except tag/timing.",
            },
            {
                "id": "X202-F3",
                "severity": "HIGH",
                "title": "Real boundary variants change production C_T",
                "evidence": "X120 production replay has nonzero baseline-to-variant C_T series deltas.",
            },
            {
                "id": "X202-F4",
                "severity": "INFO",
                "title": "No stationary physical C_T is claimed",
                "evidence": "All real X120 arms fail the protocol stationarity preconditions; reduced X195 has no per-step history.",
            },
        ],
        "limitations": [
            "Same executor and repository; different-model independent review remains required.",
            "Reduced X195 replay diagnoses harness behavior only and is not a grid-convergence or experimental-accuracy result.",
            "X120 uses the production wall-model runner, not the X195 fast CPU runner; the distinguishing fact is that real boundary operators are active.",
            "No remote or accelerator job was used.",
        ],
        "created_at": _utc_now(),
    }
    validate_payload(payload)
    return payload


def validate_payload(payload: dict[str, Any]) -> None:
    """Fail closed on identity, semantics, raw-series, and claim mutations."""
    _require(isinstance(payload, dict), "X202 payload must be an object")
    expected_keys = {
        "schema",
        "lane",
        "kind",
        "target",
        "prereg",
        "scope",
        "static_audit",
        "archived_x195",
        "reduced_x195",
        "real_x120",
        "synthetic_probe",
        "adjudication",
        "findings",
        "limitations",
        "created_at",
    }
    _require(set(payload) == expected_keys, "X202 top-level schema mismatch")
    _require(payload["schema"] == SCHEMA, "X202 schema mismatch")
    _require(payload["lane"] == "X202" and payload["kind"] == "audit", "X202 lane/kind mismatch")
    target = payload["target"]
    _require(set(target) == {"lane", "commit", "tool", "tool_sha256", "result", "result_sha256"}, "X202 target schema mismatch")
    _require(target["lane"] == "X195", "X202 target lane mismatch")
    _require(target["commit"] == TARGET_COMMIT, "X202 target commit mismatch")
    _require(target["tool"] == TARGET_TOOL and target["result"] == TARGET_RESULT, "X202 target path mismatch")
    _require(target["tool_sha256"] == TARGET_TOOL_SHA256, "X202 target tool hash mismatch")
    _require(target["result_sha256"] == TARGET_RESULT_SHA256, "X202 target result hash mismatch")
    _require(_sha256_file(REPO_ROOT / TARGET_TOOL) == target["tool_sha256"], "X202 current target tool hash mismatch")
    _require(_sha256_file(REPO_ROOT / TARGET_RESULT) == target["result_sha256"], "X202 current target result hash mismatch")
    _require(set(payload["prereg"]) == {"path", "sha256"}, "X202 prereg schema mismatch")
    _require(payload["prereg"]["path"] == "docs/suboff_accuracy/X202_prereg.json", "X202 prereg path mismatch")
    _require(payload["prereg"]["sha256"] == _sha256_file(PREREG), "X202 prereg hash mismatch")

    scope = payload["scope"]
    scope_required = {"reduced_x195", "real_x120", "remote_jobs", "gpu_jobs", "node_hours", "solver_steps"}
    _require(set(scope) in (scope_required, scope_required | {"affinity_cpus"}), "X202 scope schema mismatch")
    if "affinity_cpus" in scope:
        _require(_is_int(scope["affinity_cpus"]) and scope["affinity_cpus"] >= 0, "X202 affinity metadata mismatch")
    _require(scope["reduced_x195"] == {"L": REDUCED_L, "steps": REDUCED_STEPS, "warmup": REDUCED_WARMUP}, "X202 reduced scope mismatch")
    _require(scope["real_x120"] == {"L": REAL_L, "steps": REAL_STEPS, "warmup": REAL_WARMUP}, "X202 real scope mismatch")
    _require(_is_int(scope["remote_jobs"]) and scope["remote_jobs"] == 0, "X202 remote-job claim mismatch")
    _require(_is_int(scope["gpu_jobs"]) and scope["gpu_jobs"] == 0, "X202 GPU-job claim mismatch")
    _require(_is_float(scope["node_hours"]) and scope["node_hours"] == 0.0, "X202 node-hour claim mismatch")
    _require(_is_int(scope["solver_steps"]) and scope["solver_steps"] == 3 * REDUCED_STEPS + 3 * REAL_STEPS, "X202 solver-step count mismatch")

    static = payload["static_audit"]
    _require(set(static) == {"function", "variant_load_count", "variant_load_contexts", "variant_only_in_tag", "config_keywords", "config_has_variant_or_boundary_keyword", "solver_call"}, "X202 static schema mismatch")
    _require(_is_int(static["variant_load_count"]) and static["variant_load_count"] == 1, "X202 variant load count changed")
    _require(static["variant_load_contexts"] == ["tag"], "X202 variant escaped the tag")
    _require(static["variant_only_in_tag"] is True, "X202 static inert-variant proof failed")
    _require(static["config_has_variant_or_boundary_keyword"] is False, "X202 config carries a boundary selector")
    _require(static["solver_call"] == "run_suboff_fast(cfg)", "X202 solver call changed")
    _require(ast_variant_audit() == static, "X202 static audit does not reproduce from source")

    archived = payload["archived_x195"]
    _require(set(archived) == {"source_sha256", "C_T", "diffs_pct", "config_fingerprints", "configs_equal_except_tag_and_timing", "ignored_fields", "max_abs_C_T_delta"}, "X202 archived schema mismatch")
    _require(archived["source_sha256"] == TARGET_RESULT_SHA256, "X202 archived source hash mismatch")
    _require(archived["configs_equal_except_tag_and_timing"] is True, "X202 archived configs are not identical")
    _require(len(set(archived["config_fingerprints"].values())) == 1, "X202 archived config fingerprints differ")
    _require(_is_float(archived["max_abs_C_T_delta"]) and archived["max_abs_C_T_delta"] == 0.0, "X202 archived C_T difference is no longer zero")
    _require(set(archived["C_T"].values()) == {0.42334695536159705}, "X202 archived C_T identity changed")
    _require(archived_x195_summary() == archived, "X202 archived summary does not reproduce")

    reduced = payload["reduced_x195"]
    _require(set(reduced) == {"L", "steps", "warmup", "runs", "C_T", "max_abs_C_T_delta", "wall_s", "note"}, "X202 reduced schema mismatch")
    _require(reduced["L"] == REDUCED_L and reduced["steps"] == REDUCED_STEPS and reduced["warmup"] == REDUCED_WARMUP, "X202 reduced metadata mismatch")
    _require(tuple(reduced["runs"]) == VARIANTS, "X202 reduced run order mismatch")
    reduced_ct = reduced["C_T"]
    _require(tuple(reduced_ct) == VARIANTS, "X202 reduced C_T order mismatch")
    _require(all(_is_float(value) and math.isfinite(value) for value in reduced_ct.values()), "X202 reduced C_T is non-finite or has the wrong type")
    _require(len(set(reduced_ct.values())) == 1, "X202 reduced X195 arms are not bitwise identical")
    _require(_is_float(reduced["max_abs_C_T_delta"]) and reduced["max_abs_C_T_delta"] == 0.0, "X202 reduced zero-delta identity failed")
    for variant in VARIANTS:
        result = reduced["runs"][variant]["result"]
        _require("error" not in result, "X202 reduced arm contains an error")
        _require(result["C_T"] == reduced_ct[variant], "X202 reduced result/summary C_T mismatch")

    real = payload["real_x120"]
    _require(set(real) == {"L", "steps", "warmup", "runs", "pairwise", "max_abs_ct_delta", "wall_s", "note"}, "X202 real schema mismatch")
    _require(real["L"] == REAL_L and real["steps"] == REAL_STEPS and real["warmup"] == REAL_WARMUP, "X202 real metadata mismatch")
    _require(tuple(real["runs"]) == VARIANTS, "X202 real run order mismatch")
    for variant in VARIANTS:
        run = real["runs"][variant]
        series = run["ct_series"]
        _require(run["variant"] == variant, "X202 real variant identity mismatch")
        _require(len(series) == REAL_STEPS - REAL_WARMUP, "X202 real series length mismatch")
        _require(all(_is_float(value) and math.isfinite(value) for value in series), "X202 real series is non-finite or has the wrong type")
        _require(run["C_T"] == sum(series) / len(series), "X202 real C_T is not the raw-series mean")
        _require(run["stationarity"]["stationary"] is False, "X202 real arm is not marked unstationary")
        _require(run["stationarity"]["label"] == "未定常", "X202 real stationarity label mismatch")
        _require(run["geometry"]["all_geometry_gates_pass"] is True, "X202 real geometry gate failed")
        _require(run["C_T_ref"] is None and run["rel_err"] is None, "X202 real arm claims an experimental comparison")
    _require(_is_float(real["max_abs_ct_delta"]) and real["max_abs_ct_delta"] > MIN_REAL_CT_DELTA, "X202 real boundary variants did not change C_T")
    _require(len(real["pairwise"]) == 2, "X202 real pairwise count mismatch")
    for row in real["pairwise"]:
        _require(row["max_abs_ct_delta"] > MIN_REAL_CT_DELTA, "X202 a real boundary variant is inactive")

    synthetic = payload["synthetic_probe"]
    _require(synthetic["all_nonbaseline_active"] is True, "X202 synthetic nonbaseline operators are inactive")
    _require(synthetic["all_contracts_pass"] is True, "X202 synthetic operator contract failed")
    _require(x120.synthetic_probe() == synthetic, "X202 synthetic probe does not reproduce")

    adjudication = payload["adjudication"]
    _require(set(adjudication) == {"label", "x195_variant_only_in_tag", "x195_reduced_max_abs_ct_delta", "x120_real_max_abs_ct_delta", "h4_confirmed_by_x195", "reason"}, "X202 adjudication schema mismatch")
    _require(adjudication["label"] == "FALSIFIED_X195_H4_CONFIRMATION", "X202 adjudication label mismatch")
    _require(adjudication["x195_variant_only_in_tag"] is True, "X202 adjudication lost the inert-variant finding")
    _require(adjudication["x195_reduced_max_abs_ct_delta"] == 0.0, "X202 adjudication reduced delta mismatch")
    _require(adjudication["x120_real_max_abs_ct_delta"] == real["max_abs_ct_delta"], "X202 adjudication real delta mismatch")
    _require(adjudication["h4_confirmed_by_x195"] is False, "X202 must not confirm H4")
    _require(len(payload["findings"]) == 4, "X202 finding count mismatch")
    for finding in payload["findings"]:
        _require(set(finding) == {"id", "severity", "title", "evidence"}, "X202 finding schema mismatch")
        _require(finding["severity"] in {"HIGH", "INFO"}, "X202 finding severity mismatch")
    _require([row["id"] for row in payload["findings"]] == ["X202-F1", "X202-F2", "X202-F3", "X202-F4"], "X202 finding identity mismatch")
    _require(len(payload["limitations"]) == 4 and all(isinstance(item, str) for item in payload["limitations"]), "X202 limitation schema mismatch")
    _require(isinstance(payload["created_at"], str) and payload["created_at"].endswith("+00:00"), "X202 timestamp must be UTC ISO")


def render_markdown(payload: dict[str, Any]) -> str:
    static = payload["static_audit"]
    archived = payload["archived_x195"]
    reduced = payload["reduced_x195"]
    real = payload["real_x120"]
    adj = payload["adjudication"]
    lines = [
        "# X202 — adversarial audit of the X195 H4 boundary harness",
        "",
        "## Scope and reference qualification",
        "",
        f"- Target commit: `{payload['target']['commit']}`.",
        f"- Target tool SHA-256: `{payload['target']['tool_sha256']}`.",
        f"- Target result SHA-256: `{payload['target']['result_sha256']}`.",
        "- This is a harness/evidence audit, not a stationary physical C_T or engineering acceptance result.",
        "- The experimental SUBOFF anchor is not used because every micro arm is unstationary and the reduced X195 replay has no per-step force history.",
        "",
        "## Method",
        "",
        "1. Parse `run_variant` and enumerate every load of `variant`.",
        "2. Replay the real X195 harness at L=20, 40 steps, 10 warm-up steps for all three named variants.",
        "3. Replay baseline plus two real X120 boundary operators at L=20, 80 steps, 20 warm-up steps through the production wall-model runner.",
        "4. Bind target/prereg hashes and reject semantic evidence mutations with a fail-closed gate.",
        "",
        "## Results",
        "",
        "| Evidence | Value |",
        "|---|---:|",
        f"| X195 `variant` load count | {static['variant_load_count']} |",
        f"| X195 `variant` only in `tag` | {static['variant_only_in_tag']} |",
        f"| X195 archived max abs C_T delta | {archived['max_abs_C_T_delta']:.17g} |",
        f"| X195 reduced max abs C_T delta | {reduced['max_abs_C_T_delta']:.17g} |",
        f"| X120 real max abs C_T delta | {real['max_abs_ct_delta']:.17g} |",
        f"| H4 confirmed by X195 | {adj['h4_confirmed_by_x195']} |",
        "",
        "### Real X120 boundary replay",
        "",
        "| Variant | C_T mean | Stationary | Max abs delta vs baseline |",
        "|---|---:|---|---:|",
    ]
    delta_by_variant = {row["right"]: row["max_abs_ct_delta"] for row in real["pairwise"]}
    for variant in VARIANTS:
        run = real["runs"][variant]
        delta = 0.0 if variant == "baseline" else delta_by_variant[variant]
        lines.append(f"| {variant} | {run['C_T']:.17g} | {run['stationarity']['label']} | {delta:.17g} |")
    lines.extend(
        [
            "",
            "## Findings",
            "",
        ]
    )
    for finding in payload["findings"]:
        lines.append(f"- **{finding['severity']} {finding['id']} — {finding['title']}**: {finding['evidence']}")
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {item}" for item in payload["limitations"])
    lines.extend(
        [
            "",
            "## Disposition",
            "",
            "**REQUEST_CHANGES_TO_X195**. Do not use its zero-difference result as H4 evidence or as an SP1 error-budget input. The real boundary-operator replay falsifies the claimed confirmation; independent review remains required.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="Run the micro replay and write evidence")
    mode.add_argument("--check", action="store_true", help="Validate checked-in evidence without solver steps")
    parser.add_argument("--out", type=str, default="", help="Output JSON path")
    parser.add_argument("--markdown", type=str, default="", help="Output Markdown path")
    args = parser.parse_args(argv)
    if args.run:
        affinity = _limit_affinity(4)
        payload = build_payload()
        payload["scope"]["affinity_cpus"] = affinity
        # Affinity is execution metadata; validate the scientific payload before adding it.
        validate_payload({key: value for key, value in payload.items() if key != "scope"} | {"scope": {k: v for k, v in payload["scope"].items() if k != "affinity_cpus"}})
        out = Path(args.out) if args.out else DEFAULT_OUT
        markdown = Path(args.markdown) if args.markdown else DEFAULT_MD
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        markdown.write_text(render_markdown(payload), encoding="utf-8")
        print(f"X202 run PASS: real_max_abs_ct_delta={payload['real_x120']['max_abs_ct_delta']:.17g}")
        return 0
    payload = json.loads((Path(args.out) if args.out else DEFAULT_OUT).read_text(encoding="utf-8"))
    validate_payload(payload)
    print("X202 --check PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
