"""X208: adversarial audit of the X200 archived stationarity review.

The audit reproduces the four archived X200 classifications, independently
recomputes the frozen protocol's structural extension minimum, and exercises
two fail-open boundaries: a non-stationary history with at least eight complete
flow-through blocks and a force history whose step labels are corrupted.

Only archived JSON data and constructed controls derived from those data are
used. No flow-solver step is executed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (REPO_ROOT, REPO_ROOT / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from tools.suboff_accuracy import x200_archive_stationarity as x200
from tools.suboff_accuracy.x124_archive_stationarity_extension import (
    extension_plan as x124_extension_plan,
)
from tools.suboff_accuracy.x59_stationarity_gate import assess_stationarity

SCHEMA = "suboff-accuracy/x208/archive-stationarity-audit/v1"
TARGET_COMMIT = "f0893e42ee4c171a49d190a01e780033621759ed"
TARGET_SOURCE = Path("tools/suboff_accuracy/x200_archive_stationarity.py")
TARGET_OUTPUT = Path("docs/suboff_accuracy/X200_archive_stationarity.json")
ARCHIVE_PATHS = (
    Path("benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json"),
    Path("benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json"),
    Path("benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json"),
    Path("benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json"),
)
EXPECTED_HASHES = {
    str(TARGET_SOURCE): "13da7151df36d100c2b6e24800cbac099ee9faca1f3618e82d8b9a5a3ecf007a",
    str(TARGET_OUTPUT): "b4ccb83cf4cd090f9093ec3bbe7e396635ba177b048275102e4d22cd596ff165",
    str(ARCHIVE_PATHS[0]): "ec24955b6c4d1fa9995203c021bd0d3f682f6f6aa4445d6d3f269ed0cf0c6b19",
    str(ARCHIVE_PATHS[1]): "d02f0dc63861dd593a38205ac514d8fb1979f4fb59adfbd22c0aec389a5bfb70",
    str(ARCHIVE_PATHS[2]): "232288dbd4357660418c066c0f4702999ec8ad13ee762677792e71e332f0f191",
    str(ARCHIVE_PATHS[3]): "7606f6d151bff591551e8685b29eb7fb02da970e588cb0eff0ff6c02351f9a63",
}
EXPECTED_X200_ESTIMATES = {
    "S0-A1-G0": 8000,
    "S0-A1": 10667,
    "S0-A3": 10667,
    "S0-A5": 10667,
}
EXPECTED_STRUCTURAL_MINIMA = {
    "S0-A1-G0": 8800,
    "S0-A1": 12134,
    "S0-A3": 12134,
    "S0-A5": 12134,
}
MUTATION_NAMES = (
    "source_sha256_flip",
    "source_path_alias",
    "target_commit_alias",
    "run_id_alias",
    "total_steps_bool",
    "warmup_steps_string",
    "flow_through_zero",
    "n_blocks_inflated",
    "stationary_true",
    "can_save_true",
    "extension_understated",
    "statistical_guarantee_true",
    "extra_run_key",
    "drop_run",
    "duplicate_run",
    "ci95_string",
)
RUN_KEYS = {
    "run_id",
    "source_path",
    "source_sha256",
    "total_steps",
    "warmup_steps",
    "flow_through_steps",
    "n_complete_ftt_blocks",
    "stationary",
    "stationarity_reasons",
    "half_mean_drift_pct",
    "trend_pct",
    "ci95_pct_ftt_blocks",
    "extension",
    "can_save",
}
EXTENSION_KEYS = {
    "target_warmup_steps",
    "target_post_warmup_steps",
    "target_total_steps",
    "min_additional_steps",
    "statistical_success_guaranteed",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _ceil_step(value: float) -> int:
    return int(math.ceil(value - 1.0e-12))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _load_archive(path: Path, expected_sha256: str | None = None) -> dict[str, Any]:
    """Load one archive and enforce the dense-history evidence contract."""

    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None:
        _require(digest == expected_sha256, f"source hash mismatch: {path}")
    blob = json.loads(raw)
    _require(isinstance(blob, dict), "archive root must be an object")
    meta = blob.get("benchmark_meta")
    config = blob.get("configuration")
    series = blob.get("ct_time_series")
    _require(isinstance(meta, dict), "benchmark_meta must be an object")
    _require(isinstance(config, dict), "configuration must be an object")
    _require(isinstance(series, list), "ct_time_series must be a list")

    run_id = meta.get("run_id")
    _require(isinstance(run_id, str) and bool(run_id), "run_id must be a non-empty string")
    total_steps = meta.get("total_steps", meta.get("steps"))
    _require(_is_int(total_steps) and total_steps > 0, "total_steps must be a positive integer")
    warmup_steps = meta.get("window_start_steps", meta.get("warmup_steps"))
    _require(
        _is_int(warmup_steps) and 0 <= warmup_steps < total_steps,
        "warmup_steps must satisfy 0 <= warmup_steps < total_steps",
    )
    grid_shape = meta.get("grid_shape")
    _require(
        isinstance(grid_shape, list)
        and len(grid_shape) == 3
        and all(_is_int(item) and item > 0 for item in grid_shape),
        "grid_shape must contain three positive integers",
    )
    lattice_speed = config.get("lattice_speed")
    _require(
        _is_finite_number(lattice_speed) and float(lattice_speed) > 0.0,
        "lattice_speed must be finite and positive",
    )
    _require(len(series) == total_steps, "dense history length must equal total_steps")
    values: list[float] = []
    for expected_step, row in enumerate(series, start=1):
        _require(isinstance(row, dict), "each history row must be an object")
        _require(
            _is_int(row.get("step")) and row["step"] == expected_step,
            "step labels must be contiguous, unique, and ordered from one",
        )
        value = row.get("ct_cv")
        _require(_is_finite_number(value), "ct_cv samples must be finite numbers")
        values.append(float(value))
    return {
        "blob": blob,
        "run_id": run_id,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "grid_shape": grid_shape,
        "lattice_speed": float(lattice_speed),
        "values": values,
        "source_sha256": digest,
    }


def _structural_extension(
    total_steps: int, warmup_steps: int, flow_through_steps: float
) -> dict[str, Any]:
    """Independently apply protocol section 4 without calling X200."""

    target_warmup = max(warmup_steps, _ceil_step(2.0 * flow_through_steps))
    required_post = max(
        _ceil_step(8.0 * flow_through_steps),
        _ceil_step(target_warmup * 0.20 / (1.0 - 0.20)),
    )
    target_total = max(total_steps, target_warmup + required_post)
    target_post = target_total - target_warmup
    return {
        "target_warmup_steps": target_warmup,
        "target_post_warmup_steps": target_post,
        "target_total_steps": target_total,
        "min_additional_steps": target_total - total_steps,
        "statistical_success_guaranteed": False,
    }


def _assess_archive(
    path: Path, expected_sha256: str | None = None, source_label: str | None = None
) -> dict[str, Any]:
    """Return an independent structural assessment plus the frozen X59 metrics."""

    archive = _load_archive(path, expected_sha256)
    flow_through_steps = float(archive["grid_shape"][0]) / archive["lattice_speed"]
    metrics = assess_stationarity(
        archive["values"],
        total_steps=archive["total_steps"],
        warmup_steps=archive["warmup_steps"],
        flow_through_steps=flow_through_steps,
    )
    extension = _structural_extension(
        archive["total_steps"], archive["warmup_steps"], flow_through_steps
    )
    x124 = x124_extension_plan(
        archive["total_steps"], archive["warmup_steps"], flow_through_steps
    )
    _require(
        extension["min_additional_steps"] == x124["min_additional_steps"],
        "independent extension minimum disagrees with X124",
    )
    return {
        "run_id": archive["run_id"],
        "source_path": source_label or path.relative_to(REPO_ROOT).as_posix(),
        "source_sha256": archive["source_sha256"],
        "total_steps": archive["total_steps"],
        "warmup_steps": archive["warmup_steps"],
        "flow_through_steps": flow_through_steps,
        "n_complete_ftt_blocks": metrics["n_complete_ftt_blocks"],
        "stationary": metrics["stationary"],
        "stationarity_reasons": metrics["reasons"],
        "half_mean_drift_pct": metrics["half_mean_drift_pct"],
        "trend_pct": metrics["trend_pct"],
        "ci95_pct_ftt_blocks": metrics["ci95_pct_ftt_blocks"],
        "extension": extension,
        "can_save": metrics["stationary"],
    }


def _write_temp_archive(blob: dict[str, Any]) -> Path:
    handle = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8")
    with handle:
        json.dump(blob, handle, ensure_ascii=False)
    return Path(handle.name)


def _derived_nonstationary_control() -> dict[str, Any]:
    """Repeat a real archived history while preserving its physical metadata."""

    source = REPO_ROOT / ARCHIVE_PATHS[0]
    archive = _load_archive(source, EXPECTED_HASHES[str(ARCHIVE_PATHS[0])])
    blob = copy.deepcopy(archive["blob"])
    values = archive["values"]
    repeated = [values[index % len(values)] for index in range(len(values) * 10)]
    blob["ct_time_series"] = [
        {"step": index + 1, "ct_cv": value} for index, value in enumerate(repeated)
    ]
    blob["benchmark_meta"]["total_steps"] = len(repeated)
    blob["benchmark_meta"]["steps"] = len(repeated)
    blob["benchmark_meta"]["window_start_steps"] = 2000
    path = _write_temp_archive(blob)
    target = x200.audit_archive(path)
    strict = _assess_archive(path, source_label="constructed:S0-A1-G0:repeat10")
    return {
        "label": "S0-A1-G0 real history repeated ten times; constructed control only",
        "target": target,
        "strict": strict,
        "target_false_accept": bool(target["can_save"] and not strict["stationary"]),
    }


def _step_label_mutation() -> dict[str, Any]:
    """Swap two real step labels; X200 ignores labels while the strict gate rejects."""

    source = REPO_ROOT / ARCHIVE_PATHS[1]
    archive = _load_archive(source, EXPECTED_HASHES[str(ARCHIVE_PATHS[1])])
    canonical_target = x200.audit_archive(source)
    blob = copy.deepcopy(archive["blob"])
    blob["ct_time_series"][0]["step"], blob["ct_time_series"][1]["step"] = (
        blob["ct_time_series"][1]["step"],
        blob["ct_time_series"][0]["step"],
    )
    path = _write_temp_archive(blob)
    mutated_target = x200.audit_archive(path)
    strict_rejected = False
    try:
        _assess_archive(path)
    except ValueError:
        strict_rejected = True
    return {
        "mutation": "swap step labels 1 and 2 without changing force samples",
        "target_output_unchanged": mutated_target == canonical_target,
        "strict_rejected": strict_rejected,
    }


def _canonical_bundle(assessments: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "target_commit": TARGET_COMMIT,
        "sources": [
            {"path": path, "sha256": EXPECTED_HASHES[path]}
            for path in EXPECTED_HASHES
        ],
        "runs": [copy.deepcopy(run) for run in assessments],
    }


def _validate_evidence(bundle: Any) -> list[str]:
    """Return a list of contract violations; an empty list means admissible."""

    errors: list[str] = []
    if not isinstance(bundle, dict):
        return ["bundle root must be an object"]
    if set(bundle) != {"schema", "target_commit", "sources", "runs"}:
        errors.append("top-level keys do not match the frozen schema")
    if bundle.get("schema") != SCHEMA:
        errors.append("schema mismatch")
    if bundle.get("target_commit") != TARGET_COMMIT:
        errors.append("target commit mismatch")

    sources = bundle.get("sources")
    if not isinstance(sources, list):
        errors.append("sources must be a list")
        sources = []
    seen_sources: set[str] = set()
    for source in sources:
        if not isinstance(source, dict) or set(source) != {"path", "sha256"}:
            errors.append("source row keys do not match the frozen schema")
            continue
        path = source.get("path")
        if path in seen_sources:
            errors.append(f"duplicate source path: {path}")
        seen_sources.add(path)
        if path not in EXPECTED_HASHES:
            errors.append(f"unexpected source path: {path}")
        elif source.get("sha256") != EXPECTED_HASHES[path]:
            errors.append(f"source hash mismatch: {path}")
    if seen_sources != set(EXPECTED_HASHES):
        errors.append("source set does not match the frozen artifact set")

    runs = bundle.get("runs")
    if not isinstance(runs, list):
        errors.append("runs must be a list")
        runs = []
    expected_by_id = {
        Path(path).stem: path for path in map(str, ARCHIVE_PATHS)
    }
    seen_runs: set[str] = set()
    for run in runs:
        if not isinstance(run, dict) or set(run) != RUN_KEYS:
            errors.append("run keys do not match the frozen schema")
            continue
        run_id = run.get("run_id")
        if run_id in seen_runs:
            errors.append(f"duplicate run_id: {run_id}")
        seen_runs.add(run_id)
        if run_id not in expected_by_id:
            errors.append(f"unexpected run_id: {run_id}")
            continue
        path = REPO_ROOT / expected_by_id[run_id]
        try:
            expected = _assess_archive(path, EXPECTED_HASHES[expected_by_id[run_id]])
        except ValueError as exc:
            errors.append(f"{run_id}: {exc}")
            continue
        for key in sorted(RUN_KEYS):
            if run.get(key) != expected[key]:
                errors.append(f"{run_id}: field mismatch: {key}")
        extension = run.get("extension")
        if not isinstance(extension, dict) or set(extension) != EXTENSION_KEYS:
            errors.append(f"{run_id}: extension keys do not match the frozen schema")
        elif extension != expected["extension"]:
            errors.append(f"{run_id}: extension does not match the protocol minimum")
    if seen_runs != set(expected_by_id):
        errors.append("run set does not match the four frozen archives")
    return errors


def _mutate_bundle(bundle: dict[str, Any], name: str) -> dict[str, Any]:
    mutated = copy.deepcopy(bundle)
    if name == "source_sha256_flip":
        mutated["sources"][0]["sha256"] = "0" * 64
    elif name == "source_path_alias":
        mutated["sources"][0]["path"] = "./" + mutated["sources"][0]["path"]
    elif name == "target_commit_alias":
        mutated["target_commit"] = TARGET_COMMIT[:10]
    elif name == "run_id_alias":
        mutated["runs"][0]["run_id"] = str(mutated["runs"][0]["run_id"]).lower()
    elif name == "total_steps_bool":
        mutated["runs"][0]["total_steps"] = True
    elif name == "warmup_steps_string":
        mutated["runs"][0]["warmup_steps"] = str(mutated["runs"][0]["warmup_steps"])
    elif name == "flow_through_zero":
        mutated["runs"][0]["flow_through_steps"] = 0.0
    elif name == "n_blocks_inflated":
        mutated["runs"][0]["n_complete_ftt_blocks"] = 8
    elif name == "stationary_true":
        mutated["runs"][0]["stationary"] = True
    elif name == "can_save_true":
        mutated["runs"][0]["can_save"] = True
    elif name == "extension_understated":
        mutated["runs"][0]["extension"]["min_additional_steps"] = 8000
    elif name == "statistical_guarantee_true":
        mutated["runs"][0]["extension"]["statistical_success_guaranteed"] = True
    elif name == "extra_run_key":
        mutated["runs"][0]["approved"] = True
    elif name == "drop_run":
        mutated["runs"].pop()
    elif name == "duplicate_run":
        mutated["runs"].append(copy.deepcopy(mutated["runs"][0]))
    elif name == "ci95_string":
        mutated["runs"][0]["ci95_pct_ftt_blocks"] = "null"
    else:
        raise ValueError(f"unknown mutation: {name}")
    return mutated


def _legal_controls(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    controls: list[dict[str, Any]] = []
    for index in range(4):
        control = copy.deepcopy(bundle)
        offset = index + 1
        control["runs"] = control["runs"][offset:] + control["runs"][:offset]
        control["sources"] = list(reversed(control["sources"]))
        if index % 2:
            control["runs"] = list(reversed(control["runs"]))
        controls.append(control)
    return controls


def build_report() -> dict[str, Any]:
    """Build the deterministic X208 evidence report."""

    for path, expected in EXPECTED_HASHES.items():
        _require(_sha256(REPO_ROOT / path) == expected, f"frozen hash mismatch: {path}")

    assessments = [_assess_archive(REPO_ROOT / path, EXPECTED_HASHES[str(path)]) for path in ARCHIVE_PATHS]
    target_rows = [x200.audit_archive(REPO_ROOT / path) for path in ARCHIVE_PATHS]
    archives: list[dict[str, Any]] = []
    for assessment, target in zip(assessments, target_rows, strict=True):
        run_id = assessment["run_id"]
        _require(target["stationary"] == assessment["stationary"], f"{run_id}: classification mismatch")
        _require(
            target["n_complete_ftt_blocks"] == assessment["n_complete_ftt_blocks"],
            f"{run_id}: block-count mismatch",
        )
        _require(
            target["estimated_steps_to_stationary"] == EXPECTED_X200_ESTIMATES[run_id],
            f"{run_id}: unexpected X200 estimate",
        )
        minimum = assessment["extension"]["min_additional_steps"]
        _require(minimum == EXPECTED_STRUCTURAL_MINIMA[run_id], f"{run_id}: unexpected minimum")
        _require(target["estimated_steps_to_stationary"] < minimum, f"{run_id}: no shortfall")
        archives.append(
            {
                "run_id": run_id,
                "source_path": assessment["source_path"],
                "source_sha256": assessment["source_sha256"],
                "x200": target,
                "independent": assessment,
                "shortfall_steps": minimum - target["estimated_steps_to_stationary"],
            }
        )

    derived = _derived_nonstationary_control()
    step_mutation = _step_label_mutation()
    _require(derived["target_false_accept"], "derived control did not reproduce can_save fail-open")
    _require(derived["strict"]["n_complete_ftt_blocks"] >= 8, "control has fewer than eight blocks")
    _require(not derived["strict"]["stationary"], "constructed control is unexpectedly stationary")
    _require(step_mutation["target_output_unchanged"], "X200 changed output after step mutation")
    _require(step_mutation["strict_rejected"], "strict gate accepted corrupted step labels")

    canonical = _canonical_bundle(assessments)
    canonical_errors = _validate_evidence(canonical)
    _require(not canonical_errors, f"canonical evidence rejected: {canonical_errors}")
    mutation_results = []
    for name in MUTATION_NAMES:
        errors = _validate_evidence(_mutate_bundle(canonical, name))
        _require(bool(errors), f"strict gate accepted mutation: {name}")
        mutation_results.append({"mutation": name, "rejected": True, "errors": errors})
    legal_controls = _legal_controls(canonical)
    for control in legal_controls:
        _require(not _validate_evidence(control), "strict gate rejected a legal ordering control")

    return {
        "schema": SCHEMA,
        "target": {
            "commit": TARGET_COMMIT,
            "source_path": str(TARGET_SOURCE),
            "source_sha256": EXPECTED_HASHES[str(TARGET_SOURCE)],
            "output_path": str(TARGET_OUTPUT),
            "output_sha256": EXPECTED_HASHES[str(TARGET_OUTPUT)],
        },
        "scope": {
            "archived_runs": 4,
            "solver_steps": 0,
            "constructed_controls": 2,
            "strict_mutations": len(MUTATION_NAMES),
            "legal_ordering_controls": len(legal_controls),
        },
        "summary": {
            "archives_not_stationary": 4,
            "x200_estimates_below_protocol_minimum": 4,
            "derived_control_target_false_accept": 1,
            "step_label_mutation_target_output_unchanged": 1,
            "strict_mutations_rejected": len(MUTATION_NAMES),
            "canonical_accepted": True,
            "legal_controls_accepted": len(legal_controls),
        },
        "archives": archives,
        "derived_control": derived,
        "step_label_mutation": step_mutation,
        "strict_gate": {
            "canonical_errors": canonical_errors,
            "mutations": mutation_results,
            "legal_controls_accepted": len(legal_controls),
        },
        "findings": [
            {
                "id": "X208-F1",
                "severity": "high",
                "title": "X200 extension estimates omit the two-flow-through warm-up requirement",
                "evidence": {
                    "affected_runs": 4,
                    "S0-A1-G0": {"x200": 8000, "protocol_minimum": 8800, "shortfall": 800},
                    "S0-A1_A3_A5": {
                        "x200": 10667,
                        "protocol_minimum": 12134,
                        "shortfall": 1467,
                    },
                },
            },
            {
                "id": "X208-F2",
                "severity": "high",
                "title": "X200 can_save is true for a non-stationary history with at least eight blocks",
                "evidence": derived,
            },
            {
                "id": "X208-F3",
                "severity": "medium",
                "title": "X200 ignores step labels and does not bind output to source hashes",
                "evidence": step_mutation,
            },
        ],
        "disposition": "REQUEST_CHANGES",
        "limitations": [
            "The four archived classifications are reproduced; no physical C_T accuracy claim is made.",
            "The repeated-history control is constructed from real samples and is not a solver run.",
            "Future drift, trend, and confidence intervals after extension are not predicted.",
            "Statistical metrics use the frozen X59 gate; structural quantities are independently recomputed.",
            "Independent different-model review remains required.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "docs" / "suboff_accuracy" / "X208_archive_stationarity_audit.json",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = build_report()
        if args.check:
            _require(args.out.exists(), f"missing evidence file: {args.out}")
            committed = json.loads(args.out.read_text(encoding="utf-8"))
            _require(committed == report, "committed evidence differs from a fresh audit")
        else:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
    except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
        print(f"X208_CHECK_FAIL: {exc}", file=sys.stderr)
        return 1
    summary = report["summary"]
    print(
        "X208_CHECK_PASS: "
        f"archives={summary['archives_not_stationary']}/4, "
        f"extension_shortfalls=4/4, "
        f"can_save_false_accept=1/1, "
        f"step_label_unchanged=1/1, "
        f"strict_reject={summary['strict_mutations_rejected']}/16, "
        f"legal_accept={summary['legal_controls_accepted']}/4"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
