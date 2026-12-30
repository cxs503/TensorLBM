"""Residual adversarial audit for the production D3Q19 wheel-smoke gate.

The subject tool validates a saved report and replays its stable semantic
fields.  This audit asks whether that gate fails closed on reproducible
failures, ambiguous JSON, inconsistent timing accounts, and solver-source
drift.  It also provides a cumulative strict bundle gate for downstream use.

The audit is repository-local and uses only the real smoke suite.  It does not
replace independent engineering acceptance.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
SUBJECT_PATH = ROOT / "tools" / "theme-siteadapt-1230-1249-77_d3q19_wheel_smoke.py"
BASE_PATH = ROOT / "tools" / "theme_siteadapt_1229_1625_80_wheel_smoke.py"
STRICT_PATH = ROOT / "tools" / "theme_siteadapt_1229_1809_61_wheel_smoke_audit.py"
AUDIT_PATH = Path(__file__).resolve()
PACKAGE_ROOT = ROOT / "src" / "tensorlbm"

AUDIT_SCHEMA = "tensorlbm-d3q19-wheel-smoke-residual-audit/1"
BUNDLE_SCHEMA = "tensorlbm-d3q19-wheel-smoke-strict-bundle/1"
MANIFEST_SCHEMA = "tensorlbm-runtime-source-manifest/1"
TIMING_TOLERANCE_S = 1.0
HASH_RE = __import__("re").compile(r"^[0-9a-f]{64}$")


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


SUBJECT = _load_module("theme_siteadapt_1230_1750_30_subject", SUBJECT_PATH)
BASE = SUBJECT.BASE
STRICT = SUBJECT.STRICT


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def strict_json_loads(text: str) -> Any:
    """Parse JSON without duplicate-key or non-finite-constant ambiguity."""

    return json.loads(
        text,
        object_pairs_hook=_reject_duplicate_pairs,
        parse_constant=_reject_constant,
    )


def _runtime_source_paths() -> list[str]:
    paths = {
        path.relative_to(ROOT).as_posix()
        for path in (
            SUBJECT_PATH,
            BASE_PATH,
            STRICT_PATH,
            AUDIT_PATH,
        )
    }
    paths.update(path.relative_to(ROOT).as_posix() for path in PACKAGE_ROOT.rglob("*.py"))
    return sorted(paths)


def compute_source_manifest() -> dict[str, Any]:
    """Hash every Python runtime source plus the smoke/audit tools."""

    return {
        "schema": MANIFEST_SCHEMA,
        "files": {relative: _sha256_file(ROOT / relative) for relative in _runtime_source_paths()},
    }


def validate_source_manifest(manifest: Any) -> None:
    _require(isinstance(manifest, dict), "source_manifest must be an object")
    _require(set(manifest) == {"schema", "files"}, "source_manifest fields")
    _require(manifest["schema"] == MANIFEST_SCHEMA, "source_manifest schema")
    files = manifest["files"]
    _require(isinstance(files, dict), "source_manifest.files must be an object")
    expected = compute_source_manifest()["files"]
    _require(set(files) == set(expected), "source_manifest file set")
    for relative, digest in files.items():
        _require(isinstance(relative, str), "source_manifest path type")
        _require(isinstance(digest, str) and HASH_RE.fullmatch(digest), f"source hash: {relative}")
        _require(digest == expected[relative], f"source hash drift: {relative}")


def _parse_timestamp(value: Any, field: str) -> dt.datetime:
    _require(isinstance(value, str) and bool(value.strip()), f"{field} must be a string")
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be ISO-8601") from exc
    _require(parsed.tzinfo is not None, f"{field} must include a timezone")
    return parsed


def _elapsed(start: dt.datetime, finish: dt.datetime) -> float:
    return (finish - start).total_seconds()


def _validate_duration_account(
    start: dt.datetime,
    finish: dt.datetime,
    duration: Any,
    label: str,
) -> float:
    _require(type(duration) in (int, float) and math.isfinite(duration), f"{label} duration type")
    _require(duration >= 0.0, f"{label} duration must be non-negative")
    elapsed = _elapsed(start, finish)
    _require(elapsed >= 0.0, f"{label} interval is reversed")
    _require(
        duration <= elapsed + TIMING_TOLERANCE_S,
        f"{label} duration exceeds timestamp interval",
    )
    return elapsed


def validate_timing(report: dict[str, Any]) -> None:
    """Validate nested timing accounts, not only non-negative durations."""

    top_start = _parse_timestamp(report["started_at"], "started_at")
    top_finish = _parse_timestamp(report["finished_at"], "finished_at")
    top_elapsed = _validate_duration_account(
        top_start, top_finish, report["duration_s"], "top-level"
    )

    base = report["base"]
    base_start = _parse_timestamp(base["started_at"], "base.started_at")
    base_finish = _parse_timestamp(base["finished_at"], "base.finished_at")
    base_elapsed = _validate_duration_account(
        base_start, base_finish, base["duration_s"], "base"
    )
    _require(base_start >= top_start, "base interval starts before top-level interval")
    _require(base_finish <= top_finish, "base interval ends after top-level interval")
    _require(
        base["duration_s"] + 1e-12 >= sum(row["duration_s"] for row in base["checks"]),
        "base duration must cover check durations",
    )
    for row in base["checks"]:
        _require(row["duration_s"] <= base_elapsed + TIMING_TOLERANCE_S, "check duration exceeds base interval")

    step = report["d3q19_step"]
    _require(step["duration_s"] <= top_elapsed + TIMING_TOLERANCE_S, "D3Q19 duration exceeds top-level interval")
    _require(
        report["duration_s"] + 1e-12 >= base["duration_s"] + step["duration_s"],
        "top-level duration must cover base and D3Q19 durations",
    )


def validate_bundle_strict(bundle: Any, *, require_pass: bool = True) -> None:
    """Validate the cumulative strict evidence bundle."""

    _require(isinstance(bundle, dict), "bundle must be an object")
    _require(
        set(bundle) == {"schema_version", "report", "source_manifest"},
        "bundle fields",
    )
    _require(bundle["schema_version"] == BUNDLE_SCHEMA, "bundle schema")
    report = bundle["report"]
    _require(isinstance(report, dict), "bundle.report must be an object")
    SUBJECT.validate_report(report)
    validate_timing(report)
    validate_source_manifest(bundle["source_manifest"])
    if require_pass:
        _require(report["summary"]["overall"] == "PASS", "smoke suite did not pass")
        _require(report["summary"]["failed"] == 0, "smoke suite has failures")
        _require(report["summary"]["skipped"] == 0, "smoke suite has skips")
        _require(
            report["summary"]["passed"] == report["summary"]["total"] == 5,
            "smoke suite must pass all five checks",
        )


def make_bundle(report: dict[str, Any] | None = None) -> dict[str, Any]:
    if report is None:
        report = SUBJECT.run_suite(threads=1)
    return {
        "schema_version": BUNDLE_SCHEMA,
        "report": report,
        "source_manifest": compute_source_manifest(),
    }


def check_bundle_evidence(
    path: Path,
    *,
    threads: int = 1,
    require_pass: bool = True,
) -> dict[str, Any]:
    """Strictly parse, validate, and replay a saved evidence bundle."""

    raw = path.read_bytes()
    bundle = strict_json_loads(raw.decode("utf-8"))
    validate_bundle_strict(bundle, require_pass=require_pass)
    fresh_report = SUBJECT.run_suite(threads=threads)
    fresh_bundle = make_bundle(fresh_report)
    validate_bundle_strict(fresh_bundle, require_pass=require_pass)
    mismatches = SUBJECT._diff(
        SUBJECT._stable_report(fresh_report),
        SUBJECT._stable_report(bundle["report"]),
    )
    return {
        "ok": not mismatches,
        "evidence": path.name,
        "evidence_sha256": hashlib.sha256(raw).hexdigest(),
        "mismatches": mismatches,
        "checked_checks": fresh_report["summary"]["total"],
        "saved_overall": bundle["report"]["summary"]["overall"],
        "fresh_overall": fresh_report["summary"]["overall"],
        "require_pass": require_pass,
    }


def _flip_hash(value: str) -> str:
    return ("0" if value[0] != "0" else "1") + value[1:]


def _coherent_failure(report: dict[str, Any]) -> None:
    base = report["base"]
    base["environment"] = {key: None for key in base["environment"]}
    base["checks"] = [
        {
            "name": "import",
            "status": "FAIL",
            "duration_s": 0.0,
            "error": {"type": "RuntimeError", "message": "candidate import failed"},
        },
        *[
            {
                "name": name,
                "status": "SKIP",
                "duration_s": 0.0,
                "reason": "import check failed",
            }
            for name in BASE.CHECK_NAMES[1:]
        ],
    ]
    base["duration_s"] = 0.0
    base["summary"] = BASE.summarize(base["checks"])
    report["d3q19_step"] = SUBJECT._skipped_step()
    report["duration_s"] = 0.0
    report["summary"] = SUBJECT._expected_summary(base, report["d3q19_step"])


def _set_consistent_timing(
    report: dict[str, Any],
    *,
    start: str = "2000-01-01T00:00:00Z",
    top_elapsed: float = 2.0,
    base_elapsed: float = 1.0,
    step_duration: float = 0.5,
    check_duration: float = 0.2,
) -> None:
    top_start = _parse_timestamp(start, "start")
    top_finish = top_start + dt.timedelta(seconds=top_elapsed)
    base_finish = top_start + dt.timedelta(seconds=base_elapsed)
    report["started_at"] = top_start.isoformat().replace("+00:00", "Z")
    report["finished_at"] = top_finish.isoformat().replace("+00:00", "Z")
    report["duration_s"] = float(top_elapsed)
    base = report["base"]
    base["started_at"] = report["started_at"]
    base["finished_at"] = base_finish.isoformat().replace("+00:00", "Z")
    base["duration_s"] = float(base_elapsed)
    for row in base["checks"]:
        row["duration_s"] = float(check_duration)
    report["d3q19_step"]["duration_s"] = float(step_duration)


def _duplicate_report_key(
    report_text: str,
    key: str,
    first_value: Any,
    *,
    last: bool = False,
) -> str:
    token = json.dumps(key) + ":"
    position = report_text.rfind(token) if last else report_text.find(token)
    if position < 0:
        raise ValueError(f"cannot locate JSON key {key}")
    return (
        report_text[:position]
        + token
        + json.dumps(first_value)
        + ","
        + report_text[position:]
    )


def _bundle_text(bundle: dict[str, Any], report_text: str | None = None) -> str:
    if report_text is None:
        return json.dumps(bundle, sort_keys=True, allow_nan=False)
    pieces = [
        '{"schema_version":'
        + json.dumps(bundle["schema_version"])
        + ',"report":'
        + report_text
    ]
    if "source_manifest" in bundle:
        pieces.append(',"source_manifest":' + json.dumps(bundle["source_manifest"], sort_keys=True))
    pieces.append("}")
    return "".join(pieces)


@dataclass(frozen=True)
class Mutation:
    identifier: str
    description: str
    apply: Callable[[dict[str, Any]], str | None]
    old_mode: str


def _mutation_duplicate(key: str, first_value: Any, *, last: bool = False) -> Callable[[dict[str, Any]], str]:
    def apply(bundle: dict[str, Any]) -> str:
        text = json.dumps(bundle["report"], sort_keys=True)
        return _duplicate_report_key(text, key, first_value, last=last)

    return apply


def _mutation_top_duration(bundle: dict[str, Any]) -> None:
    _set_consistent_timing(bundle["report"], top_elapsed=1.0, base_elapsed=0.5, step_duration=0.1, check_duration=0.1)
    bundle["report"]["duration_s"] = 123.0


def _mutation_base_duration(bundle: dict[str, Any]) -> None:
    _set_consistent_timing(bundle["report"], top_elapsed=200.0, base_elapsed=1.0, step_duration=0.1, check_duration=0.1)
    bundle["report"]["duration_s"] = 200.0
    bundle["report"]["base"]["duration_s"] = 122.0


def _mutation_base_before_top(bundle: dict[str, Any]) -> None:
    report = bundle["report"]
    _set_consistent_timing(report, start="2000-01-01T00:00:01Z", top_elapsed=1.0, base_elapsed=1.0, step_duration=0.0, check_duration=0.2)
    report["base"]["started_at"] = "2000-01-01T00:00:00Z"
    report["base"]["finished_at"] = "2000-01-01T00:00:01Z"


def _mutation_base_after_top(bundle: dict[str, Any]) -> None:
    report = bundle["report"]
    _set_consistent_timing(report, start="2000-01-01T00:00:00Z", top_elapsed=1.0, base_elapsed=1.0, step_duration=0.0, check_duration=0.2)
    report["base"]["started_at"] = "2000-01-01T00:00:01Z"
    report["base"]["finished_at"] = "2000-01-01T00:00:02Z"


def _mutation_missing_manifest(bundle: dict[str, Any]) -> None:
    bundle.pop("source_manifest")


def _mutation_manifest_hash_drift(bundle: dict[str, Any]) -> None:
    files = bundle["source_manifest"]["files"]
    key = "src/tensorlbm/solver3d.py"
    files[key] = _flip_hash(files[key])


def _mutation_manifest_path_drift(bundle: dict[str, Any]) -> None:
    files = bundle["source_manifest"]["files"]
    digest = files.pop("src/tensorlbm/solver3d.py")
    files["src/tensorlbm/not_a_runtime_source.py"] = digest


def _mutation_manifest_schema_drift(bundle: dict[str, Any]) -> None:
    bundle["source_manifest"]["schema"] = "wrong-schema"


def _mutation_fail_replay(bundle: dict[str, Any]) -> None:
    _coherent_failure(bundle["report"])


MUTATIONS = (
    Mutation(
        "reproducible_fail_accepted",
        "A coherent reproducible FAIL is reported as ok by the old replay gate",
        _mutation_fail_replay,
        "fail_replay",
    ),
    Mutation(
        "duplicate_summary_key",
        "A shadowed duplicate top-level summary key is accepted",
        _mutation_duplicate("summary", {"overall": "FAIL"}, last=True),
        "validate",
    ),
    Mutation(
        "duplicate_source_key",
        "A shadowed duplicate source key is accepted",
        _mutation_duplicate("source", {"tool_sha256": "0" * 64}),
        "validate",
    ),
    Mutation(
        "duplicate_base_key",
        "A shadowed duplicate base key is accepted",
        _mutation_duplicate("base", {}),
        "validate",
    ),
    Mutation(
        "duplicate_step_key",
        "A shadowed duplicate D3Q19 step key is accepted",
        _mutation_duplicate("d3q19_step", {}),
        "validate",
    ),
    Mutation(
        "duplicate_metrics_key",
        "A shadowed duplicate output hash is accepted",
        _mutation_duplicate("output_sha256", "0" * 64),
        "validate",
    ),
    Mutation(
        "duplicate_environment_key",
        "A shadowed duplicate environment key is accepted",
        _mutation_duplicate("environment", {}),
        "validate",
    ),
    Mutation(
        "duplicate_nonfinite_shadow",
        "A shadowed NaN constant is accepted by the default JSON parser",
        _mutation_duplicate("reference_max_abs_error", float("nan")),
        "validate",
    ),
    Mutation(
        "top_duration_exceeds_interval",
        "Top-level duration exceeds its timestamp interval",
        _mutation_top_duration,
        "replay",
    ),
    Mutation(
        "base_duration_exceeds_interval",
        "Base duration exceeds its timestamp interval",
        _mutation_base_duration,
        "validate",
    ),
    Mutation(
        "base_interval_before_top",
        "Base interval starts before the top-level interval",
        _mutation_base_before_top,
        "validate",
    ),
    Mutation(
        "base_interval_after_top",
        "Base interval ends after the top-level interval",
        _mutation_base_after_top,
        "validate",
    ),
    Mutation(
        "missing_runtime_manifest",
        "The old report has no binding to solver runtime source",
        _mutation_missing_manifest,
        "validate",
    ),
    Mutation(
        "runtime_hash_drift",
        "A runtime source hash is changed without detection by the old gate",
        _mutation_manifest_hash_drift,
        "validate",
    ),
    Mutation(
        "runtime_path_drift",
        "A runtime source path is replaced without detection by the old gate",
        _mutation_manifest_path_drift,
        "validate",
    ),
    Mutation(
        "manifest_schema_drift",
        "The runtime manifest schema is changed without detection by the old gate",
        _mutation_manifest_schema_drift,
        "validate",
    ),
)


def _old_accepts(mode: str, report_text: str) -> tuple[bool, str | None]:
    try:
        if mode == "validate":
            SUBJECT.validate_report(json.loads(report_text))
            return True, None
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "report.json"
            path.write_text(report_text, encoding="utf-8")
            if mode == "replay":
                return bool(SUBJECT.check_evidence(path, threads=1)["ok"]), None
            if mode == "fail_replay":
                failure = json.loads(report_text)
                original = SUBJECT.run_suite
                SUBJECT.run_suite = lambda threads=1: copy.deepcopy(failure)
                try:
                    return bool(SUBJECT.check_evidence(path, threads=1)["ok"]), None
                finally:
                    SUBJECT.run_suite = original
        raise ValueError(f"unknown old mode: {mode}")
    except Exception as exc:  # the audit records the subject's actual behavior
        return False, f"{type(exc).__name__}: {exc}"


def _strict_accepts(bundle_text: str) -> tuple[bool, str | None]:
    try:
        validate_bundle_strict(strict_json_loads(bundle_text), require_pass=True)
        return True, None
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _run_mutation(baseline: dict[str, Any], mutation: Mutation) -> dict[str, Any]:
    changed = copy.deepcopy(baseline)
    custom_report_text = mutation.apply(changed)
    report_text = (
        json.dumps(changed["report"], sort_keys=True, allow_nan=False)
        if custom_report_text is None
        else custom_report_text
    )
    bundle_text = _bundle_text(changed, report_text)
    old_accepted, old_error = _old_accepts(mutation.old_mode, report_text)
    strict_accepted, strict_error = _strict_accepts(bundle_text)
    return {
        "id": mutation.identifier,
        "description": mutation.description,
        "old_mode": mutation.old_mode,
        "old_accepted": old_accepted,
        "old_error": old_error,
        "strict_accepted": strict_accepted,
        "strict_error": strict_error,
    }


def _control_canonical(bundle: dict[str, Any]) -> str:
    return json.dumps(bundle)


def _control_pretty(bundle: dict[str, Any]) -> str:
    return json.dumps(bundle, indent=2, sort_keys=True)


def _control_shifted_timing(bundle: dict[str, Any]) -> str:
    changed = copy.deepcopy(bundle)
    _set_consistent_timing(changed["report"], start="2030-01-01T00:00:00Z")
    return json.dumps(changed, sort_keys=True)


def _control_timezone_offset(bundle: dict[str, Any]) -> str:
    changed = copy.deepcopy(bundle)
    report = changed["report"]
    for owner, prefix in ((report, ""), (report["base"], "base.")):
        for key in ("started_at", "finished_at"):
            parsed = _parse_timestamp(owner[key], prefix + key)
            owner[key] = parsed.astimezone(dt.timezone(dt.timedelta(hours=8))).isoformat()
    return json.dumps(changed, sort_keys=True)


def _control_integer_durations(bundle: dict[str, Any]) -> str:
    changed = copy.deepcopy(bundle)
    _set_consistent_timing(
        changed["report"],
        top_elapsed=3.0,
        base_elapsed=2.0,
        step_duration=1.0,
        check_duration=0.4,
    )
    return json.dumps(changed, sort_keys=True)


CONTROLS = (
    ("canonical", _control_canonical),
    ("pretty_whitespace", _control_pretty),
    ("shifted_consistent_timing", _control_shifted_timing),
    ("timezone_offset", _control_timezone_offset),
    ("integer_durations", _control_integer_durations),
    ("sorted_keys", _control_canonical),
)


def _run_controls(baseline: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for identifier, builder in CONTROLS:
        text = builder(copy.deepcopy(baseline))
        accepted, error = _strict_accepts(text)
        rows.append({"id": identifier, "strict_accepted": accepted, "strict_error": error})
    return rows


def recompute_baseline_metrics(report: dict[str, Any]) -> dict[str, Any]:
    """Recompute the D3Q19 reference metrics from the deterministic input."""

    import numpy as np

    initial = SUBJECT._initial_populations()
    got, rolled = SUBJECT._production_step(initial, SUBJECT.TAU)
    reference = SUBJECT._reference_step(initial, SUBJECT.TAU)
    metrics = report["d3q19_step"]["metrics"]
    mass_before = float(initial.sum())
    mass_after = float(got.sum())
    base_functions = {
        "import": BASE.check_import,
        "linalg": BASE.check_linalg,
        "gemm": BASE.check_gemm,
        "single_step": BASE.check_single_step,
    }
    saved_base = {row["name"]: row.get("metrics") for row in report["base"]["checks"]}
    base_metrics_match = all(saved_base[name] == function() for name, function in base_functions.items())
    return {
        "base_check_count": len(base_functions),
        "base_metrics_match": base_metrics_match,
        "input_sha256_match": SUBJECT._sha256_array(initial) == metrics["input_sha256"],
        "output_sha256_match": SUBJECT._sha256_array(got) == metrics["output_sha256"],
        "mass_relative_drift": abs(mass_after - mass_before) / abs(mass_before),
        "reference_max_abs_error": float(np.max(np.abs(got - reference))),
        "stream_roll_max_abs_error": float(np.max(np.abs(got - rolled))),
        "summary_matches": report["summary"] == SUBJECT._expected_summary(report["base"], report["d3q19_step"]),
    }


def _subject_environment(source_root: Path) -> dict[str, str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(source_root) + os.pathsep + str(ROOT / "src")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[name] = "1"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return environment


def run_source_drift_witness() -> dict[str, Any]:
    """Show that a comment-only solver source drift passes the old replay."""

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        copied_package = root / "tensorlbm"
        shutil.copytree(
            PACKAGE_ROOT,
            copied_package,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        solver = copied_package / "solver3d.py"
        before = _sha256_file(solver)
        solver.write_text(solver.read_text(encoding="utf-8") + "\n# provenance drift witness\n", encoding="utf-8")
        after = _sha256_file(solver)
        output = root / "drift.json"
        environment = _subject_environment(root)
        run = subprocess.run(
            [sys.executable, str(SUBJECT_PATH), "--threads", "1", "--output", str(output)],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            timeout=60,
            check=False,
        )
        check = subprocess.run(
            [sys.executable, str(SUBJECT_PATH), "--threads", "1", "--check", str(output)],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            timeout=60,
            check=False,
        )
        drifted = json.loads(output.read_text()) if output.exists() else None
        source_equal = None if drifted is None else drifted["source"] == SUBJECT._source_identity()
        return {
            "solver_hash_before": before,
            "solver_hash_after": after,
            "solver_hash_changed": before != after,
            "run_returncode": run.returncode,
            "check_returncode": check.returncode,
            "old_check_ok": check.returncode == 0,
            "source_identity_equal_to_canonical": source_equal,
        }


def run_import_failure_crash_witness() -> dict[str, Any]:
    """Show whether a real candidate import failure yields a structured report."""

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "torch.py").write_text('raise ImportError("forced candidate import failure")\n', encoding="utf-8")
        output = root / "failure.json"
        environment = _subject_environment(root)
        completed = subprocess.run(
            [sys.executable, str(SUBJECT_PATH), "--threads", "1", "--output", str(output)],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            timeout=60,
            check=False,
        )
        stderr = completed.stderr.decode("utf-8", errors="replace")
        return {
            "returncode": completed.returncode,
            "structured_report_written": output.exists(),
            "environment_error_reproduced": "environment must be empty after import failure" in stderr,
        }


def run_audit() -> dict[str, Any]:
    baseline_report = SUBJECT.run_suite(threads=1)
    baseline = make_bundle(baseline_report)
    validate_bundle_strict(baseline, require_pass=True)
    mutation_rows = [_run_mutation(baseline, mutation) for mutation in MUTATIONS]
    control_rows = _run_controls(baseline)
    recomputed = recompute_baseline_metrics(baseline_report)
    old_accepted = sum(row["old_accepted"] for row in mutation_rows)
    strict_rejected = sum(not row["strict_accepted"] for row in mutation_rows)
    controls_accepted = sum(row["strict_accepted"] for row in control_rows)
    return {
        "schema_version": AUDIT_SCHEMA,
        "subject": {
            "tool": SUBJECT_PATH.relative_to(ROOT).as_posix(),
            "tool_sha256": _sha256_file(SUBJECT_PATH),
            "suite": SUBJECT.SUITE_NAME,
        },
        "baseline": baseline,
        "recomputed": recomputed,
        "mutations": mutation_rows,
        "controls": control_rows,
        "additional_findings": {
            "source_drift": run_source_drift_witness(),
            "import_failure": run_import_failure_crash_witness(),
        },
        "summary": {
            "baseline_overall": baseline_report["summary"]["overall"],
            "baseline_passed": baseline_report["summary"]["passed"],
            "mutation_count": len(mutation_rows),
            "old_accepted_count": old_accepted,
            "strict_rejected_count": strict_rejected,
            "control_count": len(control_rows),
            "controls_accepted_count": controls_accepted,
            "all_expected": (
                baseline_report["summary"]["overall"] == "PASS"
                and baseline_report["summary"]["passed"] == 5
                and old_accepted >= 12
                and strict_rejected == len(mutation_rows)
                and controls_accepted == len(control_rows)
                and all(recomputed[key] for key in ("base_metrics_match", "input_sha256_match", "output_sha256_match", "summary_matches"))
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="run the real residual mutation audit")
    parser.add_argument("--check", type=Path, help="validate and replay a strict evidence bundle")
    parser.add_argument("--output", type=Path, help="write audit or check JSON to this path")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.audit == (args.check is not None):
        parser.error("choose exactly one of --audit or --check")
    if args.audit:
        result = run_audit()
        payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(payload, encoding="utf-8")
        print(json.dumps(result["summary"], sort_keys=True))
        return 0 if result["summary"]["all_expected"] else 1
    result = check_bundle_evidence(args.check, threads=args.threads, require_pass=True)
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
