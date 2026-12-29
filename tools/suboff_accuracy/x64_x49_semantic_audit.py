#!/usr/bin/env python3
"""Adversarial semantic-contract audit for the X49 benchmark updater.

The audit never runs a solver.  It applies predeclared mutations to isolated
copies of the X49 inputs, measures the real X49 builder/CLI behaviour, and
applies an independent fail-closed validator to the same copies.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tools.suboff_accuracy import x49_bench_update as x49  # noqa: E402

CASE_REL = Path("benchmarks/LBM-SUBOFF-BENCH/case.json")
SOLVER_DIR_REL = Path("benchmarks/LBM-SUBOFF-BENCH/solver_runs")
REFS_REL = Path("benchmarks/pending/suboff_highre_resistance/refs_lock.json")
PUBLISHED_RESULTS_REL = Path("benchmarks/LBM-SUBOFF-BENCH/results.json")
PUBLISHED_VERDICT_REL = Path("benchmarks/LBM-SUBOFF-BENCH/verdict.json")
X46_EVIDENCE_REL = Path("docs/suboff_accuracy/X46_bench_stationarity.json")
X49_TOOL_REL = Path("tools/suboff_accuracy/x49_bench_update.py")

SOURCE_FILE_RELS = (
    CASE_REL,
    REFS_REL,
    PUBLISHED_RESULTS_REL,
    PUBLISHED_VERDICT_REL,
    X46_EVIDENCE_REL,
)
JSON_SOURCE_RELS = (
    CASE_REL,
    REFS_REL,
    PUBLISHED_RESULTS_REL,
    PUBLISHED_VERDICT_REL,
    X46_EVIDENCE_REL,
)
EXPECTED_PRIMARY = ("S0-A1", "S0-A3", "S0-A5")
EXPECTED_DIAGNOSTIC = ("S0-A1-G0",)
EXPECTED_RUNS = EXPECTED_PRIMARY + EXPECTED_DIAGNOSTIC
EXPECTED_ANCHORS = ("A1", "A3", "A5")
EXPECTED_GRIDS = ("G0", "G1")
EXPECTED_THRESHOLDS = {
    "M1_pass_pct": 5.0,
    "M1_hard_gate_pct": 15.0,
    "M1_strict_band_pct": 3.0,
}
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

MUTATION_SPECS = (
    ("M01_duplicate_primary_id", "high", "Replace the second primary spec with a copy of the first."),
    ("M02_cross_role_duplicate_id", "high", "Replace the diagnostic spec with a copy of the first primary spec."),
    ("M03_missing_primary_anchor", "critical", "Remove the second primary anchor from the declared run set."),
    ("M04_extra_published_row", "high", "Append an undeclared row to the published results."),
    ("M05_duplicate_published_row", "high", "Append an exact duplicate published run row."),
    ("M06_extra_x46_control_row", "high", "Add an undeclared X46 control row."),
    ("M07_extra_solver_artifact", "high", "Add an undeclared solver artifact beside the frozen runs."),
    ("M08_string_false_g1", "critical", "Replace the G1 boolean pass value with the string 'false'."),
    ("M09_string_false_g2", "critical", "Replace the G2 boolean pass value with the string 'false'."),
    ("M10_infinite_m1_threshold", "critical", "Set the M1 pass threshold to positive infinity."),
    ("M11_weakened_m1_threshold", "critical", "Raise the M1 pass threshold from 5% to 100000%."),
    ("M12_duplicate_case_json_key", "high", "Insert a duplicate case_id key in the raw case JSON."),
    ("M13_duplicate_anchor_id", "high", "Append a duplicate anchor identifier to the case."),
    ("M14_extra_anchor_id", "medium", "Append an undeclared anchor identifier to the case."),
    ("M15_extra_grid_id", "medium", "Add an undeclared grid identifier to the case."),
    ("M16_infinite_strict_threshold", "critical", "Set the strict M1 threshold to positive infinity."),
)
MUTATION_IDS = tuple(item[0] for item in MUTATION_SPECS)

PREDICTIONS = {
    "baseline_runs": 4,
    "baseline_primary_runs": 3,
    "baseline_ct_max_rel_diff": 0.0,
    "x49_silent_accepts": 16,
    "x49_missing_primary_cli_rc": 0,
    "x49_missing_primary_all_checks_pass": False,
    "x64_rejects": 16,
    "x64_baseline_accept": True,
    "crashes": 0,
}

AUDIT_JSON = "X64_x49_semantic_audit.json"
AUDIT_MARKDOWN = "X64_x49_semantic_audit.md"


class DuplicateKeyError(ValueError):
    """Raised when a JSON object contains the same key more than once."""


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _payload_sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _dump_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateKeyError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def load_json_strict(path: Path) -> Any:
    """Load JSON while rejecting duplicate object keys."""
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys)


def _safe_relative(path: Path) -> bool:
    return bool(path.parts) and not path.is_absolute() and ".." not in path.parts


def _git_head(repo: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    value = completed.stdout.strip()
    return value if completed.returncode == 0 and value else None


def _source_hashes(repo: Path) -> dict[str, str]:
    paths = [repo / rel for rel in SOURCE_FILE_RELS]
    paths.extend(sorted((repo / SOLVER_DIR_REL).glob("*.json")))
    paths.append(repo / X49_TOOL_REL)
    return {path.relative_to(repo).as_posix(): _sha256(path) for path in paths}


def _finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _all_numbers_finite(value: Any) -> bool:
    if isinstance(value, dict):
        return all(_all_numbers_finite(item) for item in value.values())
    if isinstance(value, list):
        return all(_all_numbers_finite(item) for item in value)
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return True


def _collect_specs(case: dict[str, Any], errors: list[str]) -> list[tuple[str, dict[str, Any]]]:
    runs = case.get("runs")
    if not isinstance(runs, dict):
        errors.append("case.runs must be an object")
        return []
    collected: list[tuple[str, dict[str, Any]]] = []
    for role in ("primary", "diagnostics"):
        specs = runs.get(role)
        if not isinstance(specs, list):
            errors.append(f"case.runs.{role} must be a list")
            continue
        for index, spec in enumerate(specs):
            if not isinstance(spec, dict):
                errors.append(f"case.runs.{role}[{index}] must be an object")
                continue
            collected.append((role, spec))
    return collected


def _validate_case(case: Any, errors: list[str]) -> dict[str, dict[str, Any]]:
    if not isinstance(case, dict):
        errors.append("case must be an object")
        return {}
    if case.get("case_id") != "LBM-SUBOFF-BENCH":
        errors.append("case.case_id does not match the frozen benchmark")
    specs = _collect_specs(case, errors)
    spec_map: dict[str, dict[str, Any]] = {}
    ids: list[str] = []
    for role, spec in specs:
        run_id = spec.get("id")
        if not isinstance(run_id, str) or not SAFE_ID.fullmatch(run_id):
            errors.append(f"case {role} run id is unsafe: {run_id!r}")
            continue
        ids.append(run_id)
        spec_map[run_id] = {"role": role, **spec}
    if len(ids) != len(set(ids)):
        errors.append("case run ids are not unique across primary and diagnostics")
    primary_ids = [spec.get("id") for role, spec in specs if role == "primary"]
    diagnostic_ids = [spec.get("id") for role, spec in specs if role == "diagnostics"]
    if primary_ids != list(EXPECTED_PRIMARY):
        errors.append("case primary run set/order does not match the frozen benchmark")
    if diagnostic_ids != list(EXPECTED_DIAGNOSTIC):
        errors.append("case diagnostic run set/order does not match the frozen benchmark")

    anchors = case.get("anchors")
    if not isinstance(anchors, list):
        errors.append("case.anchors must be a list")
    else:
        anchor_ids = [item.get("id") for item in anchors if isinstance(item, dict)]
        if len(anchor_ids) != len(anchors):
            errors.append("case.anchors contains a non-object row")
        if len(anchor_ids) != len(set(anchor_ids)):
            errors.append("case anchor ids are not unique")
        if set(anchor_ids) != set(EXPECTED_ANCHORS):
            errors.append("case anchor set does not match the frozen benchmark")

    grids = case.get("grids")
    if not isinstance(grids, dict):
        errors.append("case.grids must be an object")
    elif set(grids) != set(EXPECTED_GRIDS):
        errors.append("case grid set does not match the frozen benchmark")

    thresholds = case.get("predeclared_thresholds")
    if not isinstance(thresholds, dict):
        errors.append("case.predeclared_thresholds must be an object")
    else:
        if not _all_numbers_finite(thresholds):
            errors.append("case.predeclared_thresholds contains a non-finite number")
        for key, expected in EXPECTED_THRESHOLDS.items():
            value = thresholds.get(key)
            if not _finite_number(value):
                errors.append(f"case.predeclared_thresholds.{key} must be a finite number")
            elif float(value) != expected:
                errors.append(
                    f"case.predeclared_thresholds.{key} mismatch: got={value!r}, expected={expected!r}"
                )
    return spec_map


def _validate_published_results(results: Any, errors: list[str]) -> None:
    if not isinstance(results, dict):
        errors.append("published results must be an object")
        return
    rows = results.get("solver_runs")
    if not isinstance(rows, list):
        errors.append("published results.solver_runs must be a list")
        return
    ids: list[str] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            errors.append(f"published solver_runs[{index}] must be an object")
            continue
        run_id = row.get("run_id")
        if not isinstance(run_id, str) or not SAFE_ID.fullmatch(run_id):
            errors.append(f"published solver_runs[{index}].run_id is unsafe: {run_id!r}")
            continue
        ids.append(run_id)
    if len(ids) != len(set(ids)):
        errors.append("published solver run ids are not unique")
    if set(ids) != set(EXPECTED_RUNS) or len(ids) != len(EXPECTED_RUNS):
        errors.append("published solver run set does not match the frozen benchmark")
    if results.get("n_solver_runs") != len(rows):
        errors.append("published n_solver_runs does not match solver_runs length")
    for key, expected in (("primary_runs", EXPECTED_PRIMARY), ("diagnostic_runs", EXPECTED_DIAGNOSTIC)):
        group = results.get(key)
        if not isinstance(group, list):
            errors.append(f"published results.{key} must be a list")
            continue
        group_ids = [row.get("run_id") for row in group if isinstance(row, dict)]
        if group_ids != list(expected):
            errors.append(f"published results.{key} does not match the frozen benchmark")


def _validate_published_verdict(verdict: Any, errors: list[str]) -> None:
    if not isinstance(verdict, dict):
        errors.append("published verdict must be an object")
        return
    criteria = verdict.get("criteria")
    if not isinstance(criteria, dict):
        errors.append("published verdict.criteria must be an object")
        return
    for gate in ("G1_geometry", "G2_reference_spread"):
        row = criteria.get(gate)
        if not isinstance(row, dict):
            errors.append(f"published verdict.criteria.{gate} must be an object")
            continue
        if type(row.get("pass")) is not bool:
            errors.append(f"published verdict.criteria.{gate}.pass must be a JSON boolean")


def _validate_x46_rows(x46: Any, errors: list[str]) -> None:
    if not isinstance(x46, dict) or not isinstance(x46.get("runs"), dict):
        errors.append("X46 evidence.runs must be an object")
        return
    rows = x46["runs"]
    if set(rows) != set(EXPECTED_RUNS):
        errors.append("X46 control run set does not match the frozen benchmark")


def _validate_solver_artifacts(
    repo: Path, spec_map: dict[str, dict[str, Any]], errors: list[str]
) -> None:
    solver_dir = repo / SOLVER_DIR_REL
    actual_ids = {path.stem for path in solver_dir.glob("*.json")}
    if actual_ids != set(EXPECTED_RUNS):
        errors.append("solver artifact set does not match the frozen benchmark")
    for run_id in EXPECTED_RUNS:
        path = solver_dir / f"{run_id}.json"
        if not path.is_file():
            continue
        try:
            blob = load_json_strict(path)
        except Exception as exc:
            errors.append(f"{run_id}: strict artifact parse failed ({type(exc).__name__})")
            continue
        if not isinstance(blob, dict):
            errors.append(f"{run_id}: artifact must be an object")
            continue
        meta = blob.get("benchmark_meta")
        cfg = blob.get("configuration")
        if not isinstance(meta, dict) or not isinstance(cfg, dict):
            errors.append(f"{run_id}: benchmark_meta and configuration must be objects")
            continue
        if meta.get("run_id") != run_id:
            errors.append(f"{run_id}: artifact run_id mismatch")
        spec = spec_map.get(run_id)
        if spec is None:
            continue
        if meta.get("anchor") != spec.get("anchor"):
            errors.append(f"{run_id}: artifact anchor mismatch")
        if meta.get("grid") != spec.get("grid"):
            errors.append(f"{run_id}: artifact grid mismatch")
        steps = meta.get("steps")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
            errors.append(f"{run_id}: artifact steps must be a positive integer")
        else:
            series = blob.get("ct_time_series")
            if not isinstance(series, list) or len(series) != steps:
                errors.append(f"{run_id}: artifact series length does not match steps")
            else:
                for expected_step, row in enumerate(series, start=1):
                    if not isinstance(row, dict) or row.get("step") != expected_step:
                        errors.append(f"{run_id}: artifact series is not dense and one-based")
                        break
        lattice_speed = cfg.get("lattice_speed")
        if not _finite_number(lattice_speed) or float(lattice_speed) <= 0.0:
            errors.append(f"{run_id}: lattice_speed must be finite and positive")


def validate_semantics(repo: Path = ROOT) -> dict[str, Any]:
    """Return fail-closed semantic errors without invoking X49."""
    errors: list[str] = []
    parsed: dict[str, Any] = {}
    for rel in JSON_SOURCE_RELS:
        path = repo / rel
        if not path.is_file():
            errors.append(f"missing source file: {rel.as_posix()}")
            continue
        try:
            parsed[rel] = load_json_strict(path)
        except Exception as exc:
            errors.append(f"{rel.as_posix()}: strict JSON parse failed ({type(exc).__name__}: {exc})")
            try:
                parsed[rel] = _load_json(path)
            except Exception as fallback_exc:
                errors.append(
                    f"{rel.as_posix()}: standard JSON parse failed ({type(fallback_exc).__name__})"
                )
    spec_map = _validate_case(parsed.get(CASE_REL), errors)
    _validate_published_results(parsed.get(PUBLISHED_RESULTS_REL), errors)
    _validate_published_verdict(parsed.get(PUBLISHED_VERDICT_REL), errors)
    _validate_x46_rows(parsed.get(X46_EVIDENCE_REL), errors)
    _validate_solver_artifacts(repo, spec_map, errors)
    return {
        "ok": not errors,
        "errors": errors,
        "n_checks": 8,
        "expected_runs": list(EXPECTED_RUNS),
    }


def check(repo: Path = ROOT, *, x49_module: Any = x49) -> dict[str, Any]:
    """Apply the independent semantic gate and then require X49 to pass."""
    semantic = validate_semantics(repo)
    if not semantic["ok"]:
        return {**semantic, "stage": "semantic", "x49_built": False}
    try:
        results, verdict, audit = x49_module.build_payloads(repo=repo)
    except Exception as exc:
        return {
            **semantic,
            "ok": False,
            "stage": "x49",
            "x49_built": False,
            "errors": semantic["errors"] + [f"X49 build failed ({type(exc).__name__}: {exc})"],
        }
    errors = list(semantic["errors"])
    if not audit.get("reproduction_all_pass"):
        errors.append("X49 reproduction_all_pass is false")
    if not audit.get("all_checks_pass"):
        errors.append("X49 all_checks_pass is false")
    result_ids = [row.get("run_id") for row in results.get("solver_runs", [])]
    if result_ids != list(EXPECTED_RUNS):
        errors.append("X49 result run identity/order does not match the frozen benchmark")
    if len(result_ids) != len(set(result_ids)):
        errors.append("X49 result run ids are not unique")
    return {
        **semantic,
        "ok": not errors,
        "stage": "x49",
        "x49_built": True,
        "errors": errors,
        "x49": {
            "overall": verdict.get("overall"),
            "overall_without_S1": verdict.get("overall_without_S1"),
            "reproduction_all_pass": audit.get("reproduction_all_pass"),
            "all_checks_pass": audit.get("all_checks_pass"),
            "n_runs": audit.get("metrics", {}).get("n_runs"),
            "n_primary": audit.get("metrics", {}).get("n_primary"),
            "n_stationary": audit.get("metrics", {}).get("n_stationary"),
            "max_C_T_relative_difference": audit.get("metrics", {}).get(
                "max_C_T_relative_difference"
            ),
            "max_stationarity_relative_difference": audit.get("metrics", {}).get(
                "max_stationarity_relative_difference"
            ),
        },
    }


def _copy_sources(repo: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for rel in SOURCE_FILE_RELS:
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / rel, target)
    shutil.copytree(repo / SOLVER_DIR_REL, destination / SOLVER_DIR_REL)


def _rewrite_json(path: Path, mutate: Any) -> None:
    payload = _load_json(path)
    mutate(payload)
    path.write_text(_dump_json(payload), encoding="utf-8")


def apply_mutation(repo: Path, mutation_id: str) -> None:
    """Apply one predeclared mutation to an isolated source copy."""
    if mutation_id == "M01_duplicate_primary_id":
        _rewrite_json(
            repo / CASE_REL,
            lambda blob: blob["runs"]["primary"].__setitem__(
                1, copy.deepcopy(blob["runs"]["primary"][0])
            ),
        )
    elif mutation_id == "M02_cross_role_duplicate_id":
        _rewrite_json(
            repo / CASE_REL,
            lambda blob: blob["runs"]["diagnostics"].__setitem__(
                0, copy.deepcopy(blob["runs"]["primary"][0])
            ),
        )
    elif mutation_id == "M03_missing_primary_anchor":
        _rewrite_json(repo / CASE_REL, lambda blob: blob["runs"]["primary"].pop(1))
    elif mutation_id == "M04_extra_published_row":
        def mutate_extra_published(blob: dict[str, Any]) -> None:
            row = copy.deepcopy(blob["solver_runs"][0])
            row["run_id"] = "S0-EXTRA"
            blob["solver_runs"].append(row)
        _rewrite_json(repo / PUBLISHED_RESULTS_REL, mutate_extra_published)
    elif mutation_id == "M05_duplicate_published_row":
        _rewrite_json(
            repo / PUBLISHED_RESULTS_REL,
            lambda blob: blob["solver_runs"].append(copy.deepcopy(blob["solver_runs"][0])),
        )
    elif mutation_id == "M06_extra_x46_control_row":
        def mutate_extra_x46(blob: dict[str, Any]) -> None:
            first = next(iter(blob["runs"].values()))
            blob["runs"]["S0-EXTRA"] = copy.deepcopy(first)
        _rewrite_json(repo / X46_EVIDENCE_REL, mutate_extra_x46)
    elif mutation_id == "M07_extra_solver_artifact":
        shutil.copy2(
            repo / SOLVER_DIR_REL / "S0-A1.json",
            repo / SOLVER_DIR_REL / "S0-EXTRA.json",
        )
    elif mutation_id == "M08_string_false_g1":
        _rewrite_json(
            repo / PUBLISHED_VERDICT_REL,
            lambda blob: blob["criteria"]["G1_geometry"].__setitem__("pass", "false"),
        )
    elif mutation_id == "M09_string_false_g2":
        _rewrite_json(
            repo / PUBLISHED_VERDICT_REL,
            lambda blob: blob["criteria"]["G2_reference_spread"].__setitem__("pass", "false"),
        )
    elif mutation_id == "M10_infinite_m1_threshold":
        _rewrite_json(
            repo / CASE_REL,
            lambda blob: blob["predeclared_thresholds"].__setitem__("M1_pass_pct", math.inf),
        )
    elif mutation_id == "M11_weakened_m1_threshold":
        _rewrite_json(
            repo / CASE_REL,
            lambda blob: blob["predeclared_thresholds"].__setitem__("M1_pass_pct", 100000.0),
        )
    elif mutation_id == "M12_duplicate_case_json_key":
        path = repo / CASE_REL
        text = path.read_text(encoding="utf-8")
        needle = '"case_id": "LBM-SUBOFF-BENCH"'
        if needle not in text:
            raise ValueError("duplicate-key mutation needle not found")
        path.write_text(
            text.replace(needle, needle + ',\n  "case_id": "LBM-SUBOFF-BENCH"', 1),
            encoding="utf-8",
        )
    elif mutation_id == "M13_duplicate_anchor_id":
        _rewrite_json(
            repo / CASE_REL,
            lambda blob: blob["anchors"].append(copy.deepcopy(blob["anchors"][0])),
        )
    elif mutation_id == "M14_extra_anchor_id":
        def mutate_extra_anchor(blob: dict[str, Any]) -> None:
            row = copy.deepcopy(blob["anchors"][0])
            row["id"] = "A-EXTRA"
            blob["anchors"].append(row)
        _rewrite_json(repo / CASE_REL, mutate_extra_anchor)
    elif mutation_id == "M15_extra_grid_id":
        _rewrite_json(
            repo / CASE_REL,
            lambda blob: blob["grids"].__setitem__("G-EXTRA", copy.deepcopy(blob["grids"]["G1"])),
        )
    elif mutation_id == "M16_infinite_strict_threshold":
        _rewrite_json(
            repo / CASE_REL,
            lambda blob: blob["predeclared_thresholds"].__setitem__(
                "M1_strict_band_pct", math.inf
            ),
        )
    else:
        raise ValueError(f"unknown mutation: {mutation_id}")


def probe_x49(repo: Path, *, x49_module: Any = x49) -> dict[str, Any]:
    """Measure X49 build acceptance, audit flags, and real main() return code."""
    result: dict[str, Any] = {
        "build_accepted": False,
        "silent_accept": False,
        "all_checks_pass": None,
        "reproduction_all_pass": None,
        "cli_rc": None,
        "overall": None,
        "error": None,
    }
    try:
        payloads = x49_module.build_payloads(repo=repo)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    result["build_accepted"] = True
    audit = payloads[2]
    verdict = payloads[1]
    result["all_checks_pass"] = audit.get("all_checks_pass")
    result["reproduction_all_pass"] = audit.get("reproduction_all_pass")
    result["overall"] = verdict.get("overall")
    stdout = io.StringIO()
    stderr = io.StringIO()
    try:
        with (
            mock.patch.object(x49_module, "build_payloads", return_value=payloads),
            mock.patch.object(x49_module, "write_payloads"),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            rc = x49_module.main([])
        result["cli_rc"] = rc
        result["silent_accept"] = rc == 0
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def probe_x64(repo: Path) -> dict[str, Any]:
    """Measure the independent semantic validator without invoking X49."""
    try:
        result = validate_semantics(repo)
    except Exception as exc:
        return {"rejected": True, "crash": True, "errors": [f"{type(exc).__name__}: {exc}"]}
    return {
        "rejected": not result["ok"],
        "crash": False,
        "errors": result["errors"],
        "n_checks": result["n_checks"],
    }


def _semantic_view(audit: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in audit.items()
        if key not in {"generated_utc", "source_commit", "semantic_sha256"}
    }


def _seal(audit: dict[str, Any]) -> None:
    audit["semantic_sha256"] = _payload_sha256(_semantic_view(audit))


def build_audit(repo: Path = ROOT) -> dict[str, Any]:
    """Build the complete mutation audit and evidence verdict."""
    baseline_x64 = check(repo)
    baseline_x49 = probe_x49(repo)
    records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="x64_") as temporary:
        temporary_root = Path(temporary)
        for mutation_id, severity, description in MUTATION_SPECS:
            mutation_repo = temporary_root / mutation_id
            _copy_sources(repo, mutation_repo)
            apply_mutation(mutation_repo, mutation_id)
            x49_result = probe_x49(mutation_repo)
            x64_result = probe_x64(mutation_repo)
            records.append(
                {
                    "id": mutation_id,
                    "severity": severity,
                    "description": description,
                    "x49": x49_result,
                    "x64": x64_result,
                }
            )
    n_x49_accepts = sum(bool(row["x49"]["silent_accept"]) for row in records)
    n_x64_rejects = sum(bool(row["x64"]["rejected"]) for row in records)
    n_crashes = sum(bool(row["x64"]["crash"]) for row in records)
    missing_primary = next(row for row in records if row["id"] == "M03_missing_primary_anchor")
    predictions_match = (
        baseline_x64["ok"] is PREDICTIONS["x64_baseline_accept"]
        and baseline_x49["silent_accept"] is True
        and n_x49_accepts == PREDICTIONS["x49_silent_accepts"]
        and n_x64_rejects == PREDICTIONS["x64_rejects"]
        and n_crashes == PREDICTIONS["crashes"]
        and missing_primary["x49"]["cli_rc"] == PREDICTIONS["x49_missing_primary_cli_rc"]
        and missing_primary["x49"]["all_checks_pass"]
        is PREDICTIONS["x49_missing_primary_all_checks_pass"]
    )
    audit: dict[str, Any] = {
        "schema": "suboff-accuracy/x64/x49-semantic-audit/v1",
        "generated_utc": _utc(),
        "source_commit": _git_head(repo),
        "scope": "X49 input identity, set completeness, JSON/types/thresholds, and CLI fail-closed behaviour",
        "source_hashes": _source_hashes(repo),
        "preregistration": {
            "prediction_sha256": _payload_sha256(PREDICTIONS),
            "predictions": PREDICTIONS,
            "mutation_ids": list(MUTATION_IDS),
        },
        "baseline": {"x64": baseline_x64, "x49": baseline_x49},
        "mutations": records,
        "summary": {
            "n_mutations": len(records),
            "n_x49_silent_accepts": n_x49_accepts,
            "n_x64_rejects": n_x64_rejects,
            "n_x64_crashes": n_crashes,
            "n_critical": sum(row["severity"] == "critical" for row in records),
            "predictions_match": predictions_match,
        },
        "verdict": "PASS" if baseline_x64["ok"] and predictions_match else "FAIL",
        "findings": [
            {
                "severity": "critical",
                "claim": "X49 accepts duplicate or missing run identities and can emit a three-row primary set with only two unique anchors.",
                "evidence": "M01/M02/M03",
            },
            {
                "severity": "critical",
                "claim": "X49 coerces string 'false' gate values to True and accepts infinite or weakened M1 thresholds.",
                "evidence": "M08/M09/M10/M11/M16",
            },
            {
                "severity": "high",
                "claim": "X49 ignores extra published/control/artifact rows and accepts duplicate JSON keys.",
                "evidence": "M04/M05/M06/M07/M12",
            },
            {
                "severity": "critical",
                "claim": "X49 main() returns 0 when reproduction_all_pass is true even if all_checks_pass is false.",
                "evidence": "M03: all_checks_pass=false, cli_rc=0",
            },
        ],
        "review": {
            "reviewed_x49_tool_sha256": _source_hashes(repo)[X49_TOOL_REL.as_posix()],
            "independence_limitations": [
                "Same-agent implementation and execution; no second model or external reviewer.",
                "The auditor and X49 share the same repository inputs and Python runtime.",
            ],
            "scope_and_checks": [
                "Read the X49 contract, implementation, tests, frozen case, published results/verdict, X46 control, and four raw artifacts.",
                "Reconstructed the X49 build and main() return-code path independently.",
                "Ran the untouched baseline and all 16 predeclared mutations through the real X49 builder/CLI and the independent X64 validator.",
                "Checked duplicate identities, missing/extra sets, duplicate JSON keys, boolean coercion, finite/frozen thresholds, and fail-closed CLI behaviour.",
            ],
            "checks_not_run": [
                "No solver step, field solution, physical-accuracy validation, or remote compute.",
                "No full G1/G2 recomputation and no independent external reproduction.",
                "No disk-full, permission-denied, concurrent-writer, or resource-exhaustion fault injection.",
            ],
            "overstated_claims": "X64 PASS means the scoped auditor detected all predeclared mutations; it does not mean X49 is fixed, production-integrated, or physically validated.",
            "disposition": "Request changes to X49 before production use; X64 scoped evidence is pending independent review.",
            "remediation": [
                "Reject duplicate/unsafe run IDs and require exact declared/published/control/artifact set equality.",
                "Parse JSON with duplicate-key rejection and require JSON booleans plus finite frozen thresholds.",
                "Return nonzero whenever all_checks_pass is false, not only when reproduction_all_pass is false.",
                "Add the X64 mutation catalogue to the X49 regression suite before integrating the updater.",
            ],
        },
        "limitations": [
            "Same-agent implementation and execution; independent review remains pending.",
            "No solver step, field solution, remote compute, or physical-accuracy claim.",
            "X49 is not modified; X64 is a scoped fail-closed auditor for the frozen four-run benchmark.",
            "Hash equality detects changes relative to the recorded source hashes but cannot detect a coordinated rewrite of both data and auditor.",
            "The semantic validator intentionally freezes the current run, anchor, grid, and core threshold contract; future benchmark extensions require a reviewed update.",
        ],
    }
    _seal(audit)
    return audit


def render_markdown(audit: dict[str, Any]) -> str:
    baseline = audit["baseline"]
    x49_baseline = baseline["x49"]
    lines = [
        "# X64 — X49 semantic-contract mutation audit",
        "",
        "## Scope",
        "",
        "This audit challenges the X49 benchmark updater without running a solver. It mutates",
        "isolated copies of the frozen inputs, invokes the real X49 builder and `main()` control",
        "flow, and applies an independent fail-closed semantic validator.",
        "",
        "## Baseline",
        "",
        f"- X64 baseline accepted: **{baseline['x64']['ok']}**",
        f"- X49 runs / primary: **{baseline['x64'].get('x49', {}).get('n_runs')} / {baseline['x64'].get('x49', {}).get('n_primary')}**",
        f"- X49 overall: **{x49_baseline['overall']}**",
        f"- X49 CLI rc: **{x49_baseline['cli_rc']}**",
        "",
        "## Mutation results",
        "",
        "| mutation | severity | X49 silent accept | X49 all checks | X49 CLI rc | X64 reject | first X64 reason |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in audit["mutations"]:
        reason = row["x64"]["errors"][0] if row["x64"]["errors"] else "none"
        reason = reason.replace("|", "\\|")
        lines.append(
            f"| {row['id']} | {row['severity']} | {row['x49']['silent_accept']} | "
            f"{row['x49']['all_checks_pass']} | {row['x49']['cli_rc']} | "
            f"{row['x64']['rejected']} | {reason} |"
        )
    summary = audit["summary"]
    lines.extend(
        [
            "",
            "## Verdict",
            "",
            f"- X49 silent accepts: **{summary['n_x49_silent_accepts']}/{summary['n_mutations']}**",
            f"- X64 rejections: **{summary['n_x64_rejects']}/{summary['n_mutations']}**",
            f"- X64 crashes: **{summary['n_x64_crashes']}**",
            f"- Predictions match: **{summary['predictions_match']}**",
            f"- Audit verdict: **{audit['verdict']}**",
            "",
            "The missing-primary mutation is the sharpest CLI counterexample: X49 builds a",
            "reproducible payload, records `all_checks_pass=false`, and still returns rc=0.",
            "",
            "## Adversarial review",
            "",
            f"Reviewed X49 tool SHA-256: `{audit['review']['reviewed_x49_tool_sha256']}`",
            "",
            "### Independence limitations",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in audit["review"]["independence_limitations"])
    lines.extend(["", "### Scope and checks performed", ""])
    lines.extend(f"- {item}" for item in audit["review"]["scope_and_checks"])
    lines.extend(["", "### Checks not run", ""])
    lines.extend(f"- {item}" for item in audit["review"]["checks_not_run"])
    lines.extend(
        [
            "",
            "### Overstated-claim check",
            "",
            audit["review"]["overstated_claims"],
            "",
            "### Disposition and remediation",
            "",
            audit["review"]["disposition"],
            "",
        ]
    )
    lines.extend(f"- {item}" for item in audit["review"]["remediation"])
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            "```bash",
            "python tools/suboff_accuracy/x64_x49_semantic_audit.py",
            "python tools/suboff_accuracy/x64_x49_semantic_audit.py --check",
            "PYTHONPATH=$PWD/src:$PWD pytest -q tools/suboff_accuracy/x64_test_x49_semantic_audit.py",
            "```",
            "",
            "## Limitations",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in audit["limitations"])
    lines.extend(["", f"Semantic SHA-256: `{audit['semantic_sha256']}`", ""])
    return "\n".join(lines)


def write_evidence(out_dir: Path, audit: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / AUDIT_JSON).write_text(_dump_json(audit), encoding="utf-8")
    (out_dir / AUDIT_MARKDOWN).write_text(render_markdown(audit), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "docs/suboff_accuracy")
    parser.add_argument("--check", action="store_true", help="verify saved evidence without writing")
    args = parser.parse_args(argv)
    audit = build_audit(args.repo_root)
    if args.check:
        json_path = args.out_dir / AUDIT_JSON
        markdown_path = args.out_dir / AUDIT_MARKDOWN
        if not json_path.is_file() or not markdown_path.is_file():
            print("missing X64 evidence", file=sys.stderr)
            return 1
        saved = _load_json(json_path)
        if _semantic_view(saved) != _semantic_view(audit):
            print("X64 evidence semantic mismatch", file=sys.stderr)
            return 1
        if saved.get("semantic_sha256") != audit.get("semantic_sha256"):
            print("X64 evidence hash mismatch", file=sys.stderr)
            return 1
        if markdown_path.read_text(encoding="utf-8") != render_markdown(audit):
            print("X64 markdown mismatch", file=sys.stderr)
            return 1
    else:
        write_evidence(args.out_dir, audit)
    print(
        json.dumps(
            {
                "mode": "check" if args.check else "build",
                "verdict": audit["verdict"],
                "n_mutations": audit["summary"]["n_mutations"],
                "n_x49_silent_accepts": audit["summary"]["n_x49_silent_accepts"],
                "n_x64_rejects": audit["summary"]["n_x64_rejects"],
                "n_x64_crashes": audit["summary"]["n_x64_crashes"],
                "predictions_match": audit["summary"]["predictions_match"],
                "semantic_sha256": audit["semantic_sha256"],
            },
            ensure_ascii=False,
        )
    )
    return 0 if audit["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
