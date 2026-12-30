#!/usr/bin/env python3
"""Independent adversarial audit of the X139 strict SUBOFF evidence gate.

The audit replays the committed X139 baseline, then applies predeclared
alias, series, semantic, anchor, manifest, and path mutations to isolated
synthetic repositories. It runs no flow solver and makes no physical C_T
accuracy claim.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = Path(__file__).resolve().parent
TARGET_TOOL = TOOLS_DIR / "x139_x136_adversarial_audit.py"
TARGET_JSON = REPO_ROOT / "docs/suboff_accuracy/X139_x136_adversarial_audit.json"
TARGET_MD = REPO_ROOT / "docs/suboff_accuracy/X139_x136_adversarial_audit.md"
X132_JSON = REPO_ROOT / "docs/suboff_accuracy/X132_x21_adversarial_audit.json"
X21_JSON = REPO_ROOT / "docs/suboff_accuracy/X21_implied_re_audit.json"
DEFAULT_OUT = REPO_ROOT / "docs/suboff_accuracy/X142_x139_adversarial_audit.json"
DEFAULT_MD = REPO_ROOT / "docs/suboff_accuracy/X142_x139_adversarial_audit.md"
SCHEMA = "suboff-accuracy-x142-x139-adversarial-audit/v1"
MANIFEST_REL = "benchmarks/LBM-SUBOFF-BENCH/source_manifest.json"
MANIFEST_SCHEMA = "suboff-source-manifest/v1"
SERIES_KEY_SUBSTRINGS = ("series", "history")
STEP_INTEGER_KEYS = frozenset({"step", "iteration", "iter"})
STEP_REAL_KEYS = frozenset({"time", "t"})
STEP_KEYS = STEP_INTEGER_KEYS | STEP_REAL_KEYS

SPEC = importlib.util.spec_from_file_location("x139_target_for_x142", TARGET_TOOL)
assert SPEC is not None and SPEC.loader is not None
x139 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x139)
x136 = x139.x136
x21 = x139.x21

ALIAS_MUTATIONS = (
    "alias_warmup_exceeds_steps",
    "alias_steps_duplicate",
    "alias_warmup_equal_steps",
    "steps_warmup_uint53_overflow",
)
SERIES_MUTATIONS = (
    "series_empty",
    "series_single_string_step",
    "series_single_missing_ct",
    "series_one_dict_plus_scalar",
    "series_two_dicts_missing_steps",
    "series_two_scalars",
    "series_step_fractional",
    "series_second_step_alias_invalid",
    "series_duplicate_step_alias",
    "series_single_bool_step",
)
STATISTICS_MUTATIONS = (
    "y_plus_mean_below_min",
    "y_plus_max_below_min",
    "y_plus_max_below_mean",
    "warmup_equals_steps",
)
RANGE_MUTATIONS = (
    "lattice_speed_above_quarter",
    "zero_steps_zero_warmup",
    "smagorinsky_cs_above_one",
)
ANCHOR_MUTATIONS = (
    "case_string_length",
    "case_string_speed",
    "case_string_viscosity",
    "sp0_string_reference",
    "sp0_bool_reference",
)
BUNDLE_MUTATIONS = (
    "bundle_generated_utc_non_utc_offset",
    "root_symlink",
)
MANIFEST_MUTATIONS = (
    "manifest_missing_listed_evidence",
    "manifest_unlisted_evidence",
    "manifest_missing",
)
MUTATION_NAMES = (
    ALIAS_MUTATIONS
    + SERIES_MUTATIONS
    + STATISTICS_MUTATIONS
    + RANGE_MUTATIONS
    + ANCHOR_MUTATIONS
    + BUNDLE_MUTATIONS
    + MANIFEST_MUTATIONS
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> Any:
    return x136.load_json_strict(path)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _real(value: Any, where: str, label: str, errors: list[str]) -> float | None:
    if isinstance(value, bool) or type(value) not in (int, float):
        errors.append(f"{where}: {label} must be a real JSON number")
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        errors.append(f"{where}: {label} cannot be represented: {type(exc).__name__}")
        return None
    if not math.isfinite(converted):
        errors.append(f"{where}: {label} must be finite")
        return None
    return converted


def _positive(value: Any, where: str, label: str, errors: list[str]) -> float | None:
    converted = _real(value, where, label, errors)
    if converted is not None and converted <= 0.0:
        errors.append(f"{where}: {label} must be positive")
    return converted


def _nonnegative(value: Any, where: str, label: str, errors: list[str]) -> float | None:
    converted = _real(value, where, label, errors)
    if converted is not None and converted < 0.0:
        errors.append(f"{where}: {label} must be nonnegative")
    return converted


def _check_regular_file(path: Path, root: Path, errors: list[str], label: str) -> bool:
    if root.is_symlink():
        errors.append(f"{label}: evidence root must not be a symbolic link")
        return False
    try:
        relative = path.relative_to(root)
    except ValueError:
        errors.append(f"{label}: path escapes the evidence root")
        return False
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            errors.append(f"{label}: symbolic links are not evidence files")
            return False
    if not path.is_file():
        errors.append(f"{label}: required regular file is missing")
        return False
    return True


def _concept_entries(node: dict[str, Any], concept: str) -> list[tuple[Any, str]]:
    return [
        (value, str(key))
        for key, value in node.items()
        if x136.NUMERIC_ALIASES.get(str(key).lower()) == concept
    ]


def _validate_alias_uniqueness(node: dict[str, Any], pointer: str, errors: list[str]) -> None:
    seen: dict[str, list[str]] = {}
    for key in node:
        concept = x136.NUMERIC_ALIASES.get(str(key).lower())
        if concept is not None:
            seen.setdefault(concept, []).append(str(key))
    for concept, keys in seen.items():
        if len(keys) > 1:
            errors.append(
                f"{pointer}: duplicate aliases for numeric concept {concept}: {', '.join(keys)}"
            )


def _validate_steps(node: dict[str, Any], pointer: str, errors: list[str]) -> None:
    steps_entries = _concept_entries(node, "steps")
    warmup_entries = _concept_entries(node, "warmup_steps")
    if not steps_entries and not warmup_entries:
        return
    if len(steps_entries) != 1 or len(warmup_entries) != 1:
        errors.append(f"{pointer}: steps and warmup_steps must each appear exactly once")
        return
    steps_value, steps_key = steps_entries[0]
    warmup_value, warmup_key = warmup_entries[0]
    if type(steps_value) is not int or steps_value <= 0:
        errors.append(f"{pointer}/{steps_key}: steps must be a positive JSON integer")
        return
    if type(warmup_value) is not int or warmup_value < 0:
        errors.append(f"{pointer}/{warmup_key}: warmup_steps must be a nonnegative JSON integer")
        return
    if warmup_value >= steps_value:
        errors.append(f"{pointer}/{warmup_key}: warmup_steps must be less than steps")
    if 5 * (steps_value - warmup_value) < steps_value:
        errors.append(f"{pointer}: sampling window must be at least 20 percent of steps")


def _validate_series_list(values: list[Any], pointer: str, errors: list[str]) -> None:
    if not values:
        errors.append(f"{pointer}: series must not be empty")
        return
    step_values: list[int | float] = []
    for index, item in enumerate(values):
        where = f"{pointer}[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{where}: series sample must be an object")
            continue
        ct_entries = [
            (key, value)
            for key, value in item.items()
            if x136._is_total_ct_key(str(key))
        ]
        if len(ct_entries) != 1:
            errors.append(f"{where}: series sample must contain exactly one total C_T field")
        else:
            key, value = ct_entries[0]
            _positive(value, f"{where}/{key}", "C_T", errors)
        step_entries = [
            (key, value)
            for key, value in item.items()
            if str(key).lower() in STEP_KEYS
        ]
        if len(step_entries) != 1:
            errors.append(f"{where}: series sample must contain exactly one step/time field")
            continue
        key, value = step_entries[0]
        lowered = str(key).lower()
        if lowered in STEP_INTEGER_KEYS:
            if type(value) is not int or value <= 0:
                errors.append(f"{where}/{key}: series step must be a positive JSON integer")
            else:
                step_values.append(value)
        else:
            number = _positive(value, f"{where}/{key}", "series time", errors)
            if number is not None:
                step_values.append(number)
    if len(step_values) == len(values) and any(
        right <= left for left, right in zip(step_values, step_values[1:])
    ):
        errors.append(f"{pointer}: series step/time values must be strictly increasing")


def _validate_y_plus_statistics(node: dict[str, Any], pointer: str, errors: list[str]) -> None:
    values: dict[str, float] = {}
    for concept in ("y_plus_min", "y_plus_mean", "y_plus_max"):
        entries = _concept_entries(node, concept)
        if not entries:
            continue
        value, key = entries[0]
        number = _positive(value, f"{pointer}/{key}", concept, errors)
        if number is not None:
            values[concept] = number
    if all(concept in values for concept in ("y_plus_min", "y_plus_mean", "y_plus_max")):
        if not values["y_plus_min"] <= values["y_plus_mean"] <= values["y_plus_max"]:
            errors.append(f"{pointer}: y_plus statistics must satisfy min <= mean <= max")


def _validate_ranges(node: dict[str, Any], pointer: str, errors: list[str]) -> None:
    for value, key in _concept_entries(node, "lattice_speed"):
        number = _positive(value, f"{pointer}/{key}", "lattice_speed", errors)
        if number is not None and number >= 0.25:
            errors.append(f"{pointer}/{key}: lattice_speed must be below 0.25")
    for value, key in _concept_entries(node, "smagorinsky_cs"):
        number = _nonnegative(value, f"{pointer}/{key}", "smagorinsky_cs", errors)
        if number is not None and number > 1.0:
            errors.append(f"{pointer}/{key}: smagorinsky_cs must not exceed 1")


def _validate_document(node: Any, pointer: str, errors: list[str]) -> None:
    if isinstance(node, dict):
        _validate_alias_uniqueness(node, pointer, errors)
        _validate_steps(node, pointer, errors)
        _validate_y_plus_statistics(node, pointer, errors)
        _validate_ranges(node, pointer, errors)
        for key, value in node.items():
            child = f"{pointer}/{key}"
            lowered = str(key).lower()
            if isinstance(value, list) and any(token in lowered for token in SERIES_KEY_SUBSTRINGS):
                _validate_series_list(value, child, errors)
            _validate_document(value, child, errors)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            _validate_document(value, f"{pointer}[{index}]", errors)


def _validate_anchor_files(root: Path, errors: list[str]) -> None:
    case_path = root / "benchmarks/LBM-SUBOFF-BENCH/case.json"
    if _check_regular_file(case_path, root, errors, "benchmarks/LBM-SUBOFF-BENCH/case.json"):
        try:
            case = _load_json(case_path)
            conventions = case["reference_recomputation_paths"]["conventions"]
            for key in ("kn_to_ms", "L_max_m", "nu_m2_s"):
                _positive(conventions[key], f"case/conventions/{key}", key, errors)
            anchors = case["anchors"]
            if not isinstance(anchors, list) or not anchors:
                errors.append("case/anchors: anchors must be a nonempty list")
            else:
                _positive(anchors[0]["speed_kn"], "case/anchors[0]/speed_kn", "speed_kn", errors)
        except (OSError, TypeError, ValueError, KeyError, IndexError) as exc:
            errors.append(f"case anchor semantics: {type(exc).__name__}: {exc}")
    analysis_path = root / "docs/suboff_accuracy/SP0_analysis.json"
    if _check_regular_file(
        analysis_path, root, errors, "docs/suboff_accuracy/SP0_analysis.json"
    ):
        try:
            analysis = _load_json(analysis_path)
            reference = analysis["normalization"]["frozen_gate_reference"]
            _positive(reference, "SP0/normalization/frozen_gate_reference", "C_T reference", errors)
        except (OSError, TypeError, ValueError, KeyError) as exc:
            errors.append(f"SP0 anchor semantics: {type(exc).__name__}: {exc}")


def _relative_source_files(root: Path) -> list[str]:
    return sorted(
        {
            path.relative_to(root).as_posix()
            for path in x136._source_files(root)
            if path.is_file() or path.is_symlink()
        }
    )


def _validate_source_manifest(root: Path, errors: list[str]) -> None:
    manifest_path = root / MANIFEST_REL
    if not _check_regular_file(manifest_path, root, errors, MANIFEST_REL):
        return
    try:
        manifest = _load_json(manifest_path)
    except (OSError, TypeError, ValueError) as exc:
        errors.append(f"{MANIFEST_REL}: {type(exc).__name__}: {exc}")
        return
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        errors.append(f"{MANIFEST_REL}: unsupported manifest schema")
        return
    files = manifest.get("files")
    if not isinstance(files, list) or not files or not all(isinstance(item, str) for item in files):
        errors.append(f"{MANIFEST_REL}: files must be a nonempty list of relative paths")
        return
    if len(files) != len(set(files)):
        errors.append(f"{MANIFEST_REL}: files contains duplicate paths")
    expected: set[str] = set()
    for relative in files:
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            errors.append(f"{MANIFEST_REL}: invalid relative path {relative}")
            continue
        expected.add(Path(relative).as_posix())
        _check_regular_file(root / path, root, errors, relative)
    actual = set(_relative_source_files(root))
    for relative in sorted(expected - actual):
        errors.append(f"{MANIFEST_REL}: listed source is missing: {relative}")
    for relative in sorted(actual - expected):
        errors.append(f"{MANIFEST_REL}: source is not listed in manifest: {relative}")


def strict_validate_repo(root: Path) -> list[str]:
    errors: list[str] = []
    if root.is_symlink():
        errors.append("evidence root must not be a symbolic link")
    try:
        errors.extend(x139.strict_validate_repo(root))
    except Exception as exc:  # target behavior is recorded, not hidden
        errors.append(f"X139 repository gate raised {type(exc).__name__}: {exc}")
    _validate_anchor_files(root, errors)
    for path in x136._source_files(root):
        if not _check_regular_file(path, root, errors, path.relative_to(root).as_posix()):
            continue
        try:
            document = _load_json(path)
        except (OSError, TypeError, ValueError):
            continue
        _validate_document(document, "", errors)
    _validate_source_manifest(root, errors)
    return errors


def strict_validate_bundle(root: Path, json_path: Path, markdown_path: Path) -> list[str]:
    errors = strict_validate_repo(root)
    try:
        errors.extend(x139.strict_validate_bundle(root, json_path, markdown_path))
    except Exception as exc:  # target behavior is recorded, not hidden
        errors.append(f"X139 bundle gate raised {type(exc).__name__}: {exc}")
    try:
        saved = _load_json(json_path)
        if not isinstance(saved, dict):
            errors.append("saved evidence: top-level value must be an object")
        else:
            value = saved.get("generated_utc")
            if not isinstance(value, str):
                errors.append("saved evidence.generated_utc: must be a UTC ISO string")
            else:
                try:
                    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
                except ValueError:
                    errors.append("saved evidence.generated_utc: invalid ISO timestamp")
                else:
                    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
                        errors.append("saved evidence.generated_utc: timezone must be UTC")
    except (OSError, TypeError, ValueError) as exc:
        errors.append(f"saved evidence timestamp: {type(exc).__name__}: {exc}")
    return errors


def _results_path(root: Path) -> Path:
    return root / "benchmarks/LBM-SUBOFF-BENCH/results.json"


def _load_results(root: Path) -> dict[str, Any]:
    return _load_json(_results_path(root))


def _save_results(root: Path, document: dict[str, Any]) -> None:
    _write_json(_results_path(root), document)


def _write_manifest(root: Path, files: Sequence[str]) -> None:
    _write_json(root / MANIFEST_REL, {"schema": MANIFEST_SCHEMA, "files": list(files)})


def make_strict_clean_repo(root: Path) -> Path:
    root = x136.make_clean_repo(root)
    document = _load_results(root)
    document["configuration"]["warmup_steps"] = 1000
    _save_results(root, document)
    extra = root / "docs/evidence/suboff-extra.json"
    extra.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(_results_path(root), extra)
    _write_manifest(
        root,
        [
            "benchmarks/LBM-SUBOFF-BENCH/results.json",
            "docs/evidence/suboff-extra.json",
        ],
    )
    return root


def _mutate_source(root: Path, name: str) -> None:
    if name in MANIFEST_MUTATIONS:
        if name == "manifest_missing_listed_evidence":
            (root / "docs/evidence/suboff-extra.json").unlink()
        elif name == "manifest_unlisted_evidence":
            shutil.copyfile(
                _results_path(root), root / "docs/evidence/suboff-unlisted.json"
            )
        elif name == "manifest_missing":
            (root / MANIFEST_REL).unlink()
        return

    document = _load_results(root)
    configuration = document["configuration"]
    result = document["result"]
    series = document["ct_time_series"]
    if name == "alias_warmup_exceeds_steps":
        configuration["warmup_steps"] = 1000
        configuration["warmup"] = 4001
    elif name == "alias_steps_duplicate":
        configuration["n_steps"] = 4000
    elif name == "alias_warmup_equal_steps":
        configuration["warmup_steps"] = 1000
        configuration["warmup"] = 4000
    elif name == "steps_warmup_uint53_overflow":
        configuration["steps"] = 9007199254740992
        configuration["warmup_steps"] = 9007199254740993
    elif name == "series_empty":
        document["ct_time_series"] = []
    elif name == "series_single_string_step":
        document["ct_time_series"] = [{"step": "1", "ct_cv": 0.08}]
    elif name == "series_single_missing_ct":
        document["ct_time_series"] = [{"step": 1}]
    elif name == "series_one_dict_plus_scalar":
        document["ct_time_series"] = [{"step": 1, "ct_cv": 0.08}, "bad"]
    elif name == "series_two_dicts_missing_steps":
        document["ct_time_series"] = [{"ct_cv": 0.08}, {"ct_cv": 0.081}]
    elif name == "series_two_scalars":
        document["ct_time_series"] = ["bad", "worse"]
    elif name == "series_step_fractional":
        series[0]["step"] = 1.5
    elif name == "series_second_step_alias_invalid":
        series[1]["iteration"] = "bad"
    elif name == "series_duplicate_step_alias":
        series[0]["iteration"] = 2
        series[1]["iteration"] = 2
    elif name == "series_single_bool_step":
        document["ct_time_series"] = [{"step": True, "ct_cv": 0.08}]
    elif name == "y_plus_mean_below_min":
        result["y_plus_min"] = 100.0
        result["y_plus_mean"] = 50.0
        result["y_plus_max"] = 4000.0
    elif name == "y_plus_max_below_min":
        result["y_plus_min"] = 100.0
        result["y_plus_mean"] = 90.0
        result["y_plus_max"] = 80.0
    elif name == "y_plus_max_below_mean":
        result["y_plus_min"] = 40.0
        result["y_plus_mean"] = 3000.0
        result["y_plus_max"] = 2000.0
    elif name == "warmup_equals_steps":
        configuration["warmup_steps"] = configuration["steps"]
    elif name == "lattice_speed_above_quarter":
        configuration["lattice_speed"] = 0.3
    elif name == "zero_steps_zero_warmup":
        configuration["steps"] = 0
        configuration["warmup_steps"] = 0
    elif name == "smagorinsky_cs_above_one":
        configuration["smagorinsky_cs"] = 1.5
    elif name == "case_string_length":
        path = root / "benchmarks/LBM-SUBOFF-BENCH/case.json"
        case = _load_json(path)
        conventions = case["reference_recomputation_paths"]["conventions"]
        conventions["L_max_m"] = str(conventions["L_max_m"])
        _write_json(path, case)
    elif name == "case_string_speed":
        path = root / "benchmarks/LBM-SUBOFF-BENCH/case.json"
        case = _load_json(path)
        anchor = case["anchors"][0]
        anchor["speed_kn"] = str(anchor["speed_kn"])
        _write_json(path, case)
    elif name == "case_string_viscosity":
        path = root / "benchmarks/LBM-SUBOFF-BENCH/case.json"
        case = _load_json(path)
        conventions = case["reference_recomputation_paths"]["conventions"]
        conventions["nu_m2_s"] = str(conventions["nu_m2_s"])
        _write_json(path, case)
    elif name == "sp0_string_reference":
        path = root / "docs/suboff_accuracy/SP0_analysis.json"
        analysis = _load_json(path)
        normalization = analysis["normalization"]
        normalization["frozen_gate_reference"] = str(normalization["frozen_gate_reference"])
        _write_json(path, analysis)
    elif name == "sp0_bool_reference":
        path = root / "docs/suboff_accuracy/SP0_analysis.json"
        analysis = _load_json(path)
        analysis["normalization"]["frozen_gate_reference"] = True
        _write_json(path, analysis)
    else:
        raise ValueError(f"unknown source mutation: {name}")
    if name not in ANCHOR_MUTATIONS:
        _save_results(root, document)


def _mutate_bundle(root: Path, name: str) -> tuple[Path, Path]:
    json_path, markdown_path, _ = x136._make_bundle(root)
    if name != "bundle_generated_utc_non_utc_offset":
        raise ValueError(f"unknown bundle mutation: {name}")
    saved = _load_json(json_path)
    parsed = datetime.fromisoformat(str(saved["generated_utc"]).replace("Z", "+00:00"))
    saved["generated_utc"] = parsed.astimezone(timezone(timedelta(hours=8))).isoformat()
    _write_json(json_path, saved)
    return json_path, markdown_path


def _run_errors(call: Callable[[], list[str]]) -> tuple[list[str], str | None]:
    try:
        return list(call()), None
    except Exception as exc:  # target behavior is recorded, not hidden
        return [], f"{type(exc).__name__}: {exc}"


def _mutation_class(name: str) -> str:
    if name in ALIAS_MUTATIONS:
        return "alias_and_exact_integer"
    if name in SERIES_MUTATIONS:
        return "series_contract"
    if name in STATISTICS_MUTATIONS:
        return "internal_statistics"
    if name in RANGE_MUTATIONS:
        return "physical_range"
    if name in ANCHOR_MUTATIONS:
        return "anchor_type_semantics"
    if name in BUNDLE_MUTATIONS:
        return "bundle_path_and_timezone"
    return "source_manifest"


def evaluate_mutations() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in MUTATION_NAMES:
        with tempfile.TemporaryDirectory(prefix="x142_mutation_") as temporary:
            temporary_path = Path(temporary)
            if name == "root_symlink":
                real_root = make_strict_clean_repo(temporary_path / "real_repo")
                root = temporary_path / "repo"
                root.symlink_to(real_root, target_is_directory=True)
            else:
                root = make_strict_clean_repo(temporary_path / "repo")
            if name in BUNDLE_MUTATIONS and name != "root_symlink":
                json_path, markdown_path = _mutate_bundle(root, name)
                x139_errors, x139_exception = _run_errors(
                    lambda: x139.strict_validate_bundle(root, json_path, markdown_path)
                )
                x142_errors, x142_exception = _run_errors(
                    lambda: strict_validate_bundle(root, json_path, markdown_path)
                )
            else:
                if name != "root_symlink":
                    _mutate_source(root, name)
                x139_errors, x139_exception = _run_errors(
                    lambda: x139.strict_validate_repo(root)
                )
                x142_errors, x142_exception = _run_errors(
                    lambda: strict_validate_repo(root)
                )
            rows.append(
                {
                    "name": name,
                    "class": _mutation_class(name),
                    "x139_accepted": not bool(x139_errors) and x139_exception is None,
                    "x139_error_count": len(x139_errors),
                    "x139_errors": x139_errors[:5],
                    "x139_exception": x139_exception,
                    "x142_rejected": bool(x142_errors) or x142_exception is not None,
                    "x142_error_count": len(x142_errors),
                    "x142_errors": x142_errors[:5],
                    "x142_exception": x142_exception,
                }
            )
    return rows


def _clean_controls() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="x142_clean_") as temporary:
        root = make_strict_clean_repo(Path(temporary) / "repo")
        clean_x139_repo = x139.strict_validate_repo(root)
        clean_x142_repo = strict_validate_repo(root)
        json_path, markdown_path, _ = x136._make_bundle(root)
        clean_x139_bundle = x139.strict_validate_bundle(root, json_path, markdown_path)
        clean_x142_bundle = strict_validate_bundle(root, json_path, markdown_path)
        clean_rows = len(x21.build_report(root)["rows"])
    with tempfile.TemporaryDirectory(prefix="x142_valid_run_") as temporary:
        root = make_strict_clean_repo(Path(temporary) / "repo")
        run_path = root / "benchmarks/LBM-SUBOFF-BENCH/solver_runs/valid.json"
        run_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_results_path(root), run_path)
        _write_manifest(
            root,
            [
                "benchmarks/LBM-SUBOFF-BENCH/results.json",
                "benchmarks/LBM-SUBOFF-BENCH/solver_runs/valid.json",
                "docs/evidence/suboff-extra.json",
            ],
        )
        valid_x139_repo = x139.strict_validate_repo(root)
        valid_x142_repo = strict_validate_repo(root)
    return {
        "clean_rows": clean_rows,
        "clean_x139_repo_errors": clean_x139_repo,
        "clean_x142_repo_errors": clean_x142_repo,
        "clean_x139_bundle_errors": clean_x139_bundle,
        "clean_x142_bundle_errors": clean_x142_bundle,
        "valid_solver_run_x139_errors": valid_x139_repo,
        "valid_solver_run_x142_errors": valid_x142_repo,
        "pass": not any(
            (
                clean_x139_repo,
                clean_x142_repo,
                clean_x139_bundle,
                clean_x142_bundle,
                valid_x139_repo,
                valid_x142_repo,
            )
        ),
    }


def _compare_values(actual: Any, expected: Any, pointer: str, max_error: list[float]) -> list[str]:
    if isinstance(actual, dict) and isinstance(expected, dict):
        errors: list[str] = []
        if set(actual) != set(expected):
            return [f"{pointer}: key mismatch"]
        for key in sorted(expected):
            errors.extend(_compare_values(actual[key], expected[key], f"{pointer}/{key}", max_error))
        return errors
    if isinstance(actual, list) and isinstance(expected, list):
        errors = []
        if len(actual) != len(expected):
            return [f"{pointer}: length mismatch"]
        for index, (left, right) in enumerate(zip(actual, expected)):
            errors.extend(_compare_values(left, right, f"{pointer}[{index}]", max_error))
        return errors
    if (
        type(actual) in (int, float)
        and type(expected) in (int, float)
        and not isinstance(actual, bool)
        and not isinstance(expected, bool)
    ):
        if math.isfinite(float(actual)) and math.isfinite(float(expected)) and actual == expected:
            return []
        if math.isfinite(float(actual)) and math.isfinite(float(expected)):
            relative = abs(float(actual) - float(expected)) / max(abs(float(expected)), 1.0e-300)
            max_error[0] = max(max_error[0], relative)
            if relative <= 1.0e-12:
                return []
        return [f"{pointer}: {actual!r} != {expected!r}"]
    if type(actual) is not type(expected) or actual != expected:
        return [f"{pointer}: {actual!r} != {expected!r}"]
    return []


def reproduce_target() -> dict[str, Any]:
    committed_x139 = _load_json(TARGET_JSON)
    fresh_x139 = x139.build_audit()
    tree_errors = x136._tree_errors(fresh_x139, committed_x139)

    x132_artifact = _load_json(X132_JSON)
    expected_hashes = x132_artifact["baseline"]["source_hashes"]
    current_hashes = {
        relative: _sha256(REPO_ROOT / relative)
        for relative in expected_hashes
        if (REPO_ROOT / relative).is_file()
    }
    hash_matches = sum(current_hashes.get(key) == value for key, value in expected_hashes.items())

    committed_x21 = _load_json(X21_JSON)
    fresh_x21 = x21.build_report(REPO_ROOT)
    max_error = [0.0]
    row_errors: list[str] = []
    row_matches = 0
    for index, (actual, expected) in enumerate(zip(fresh_x21["rows"], committed_x21["rows"])):
        errors = _compare_values(actual, expected, f"rows[{index}]", max_error)
        if not errors:
            row_matches += 1
        row_errors.extend(errors[:3])
    if len(fresh_x21["rows"]) != len(committed_x21["rows"]):
        row_errors.append("row count mismatch")

    committed_mutations = {row["name"]: row for row in committed_x139["mutations"]}
    fresh_mutations = {row["name"]: row for row in fresh_x139["mutations"]}
    mutation_matches = 0
    for name, expected in committed_mutations.items():
        actual = fresh_mutations.get(name)
        if actual is not None and all(
            actual.get(key) == expected.get(key)
            for key in (
                "x136_accepted",
                "x136_error_count",
                "x139_rejected",
                "x139_error_count",
            )
        ):
            mutation_matches += 1
    controls = x139._clean_controls()
    return {
        "n_target_source_hashes": len(expected_hashes),
        "n_target_hash_matches": hash_matches,
        "n_target_rows": len(committed_x21["rows"]),
        "n_target_row_matches": row_matches,
        "max_target_row_relative_error": max_error[0],
        "n_target_artifact_tree_errors": len(tree_errors),
        "target_artifact_errors": tree_errors[:5],
        "n_target_old_mutations": len(committed_mutations),
        "n_target_old_mutation_matches": mutation_matches,
        "target_clean_control_pass": controls["pass"],
        "row_errors": row_errors[:5],
    }


def _target_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", str(TARGET_TOOL.relative_to(REPO_ROOT))],
            cwd=REPO_ROOT,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_audit() -> dict[str, Any]:
    baseline = reproduce_target()
    mutations = evaluate_mutations()
    controls = _clean_controls()
    n_x139_accepts = sum(row["x139_accepted"] for row in mutations)
    n_x142_rejections = sum(row["x142_rejected"] for row in mutations)
    baseline_pass = (
        baseline["n_target_hash_matches"] == baseline["n_target_source_hashes"] == 89
        and baseline["n_target_row_matches"] == baseline["n_target_rows"] == 94
        and baseline["n_target_artifact_tree_errors"] == 0
        and baseline["n_target_old_mutation_matches"]
        == baseline["n_target_old_mutations"]
        == 31
        and baseline["target_clean_control_pass"]
    )
    findings = [
        {
            "id": "X142-F1",
            "severity": "high",
            "blocking": True,
            "finding": "X139 cross-field checks inspect only the first alias and convert step counts to binary64, so duplicate aliases and a warmup/steps pair above 2^53 evade exact integer validation.",
            "evidence": list(ALIAS_MUTATIONS),
            "remediation": "Reject duplicate numeric-concept aliases and compare step counts as exact JSON integers before any float conversion.",
        },
        {
            "id": "X142-F2",
            "severity": "high",
            "blocking": True,
            "finding": "X139 recognizes a series only when at least two dictionaries and one step key are present, and it validates only the first step/time alias; empty, singleton, scalar, missing-step, fractional-step, and ambiguous series are accepted.",
            "evidence": list(SERIES_MUTATIONS),
            "remediation": "Validate every series-named list as a nonempty sequence of objects with exactly one positive total C_T and exactly one strictly increasing step/time field; require integer step/iteration fields.",
        },
        {
            "id": "X142-F3",
            "severity": "high",
            "blocking": True,
            "finding": "X139 checks y+ values only against declared bounds and only rejects warmup>steps, allowing min/mean/max contradictions and a zero-length sampling window.",
            "evidence": list(STATISTICS_MUTATIONS),
            "remediation": "Enforce min<=mean<=max and require 0<=warmup<steps with at least 20 percent of steps remaining for sampling.",
        },
        {
            "id": "X142-F4",
            "severity": "high",
            "blocking": True,
            "finding": "Required anchor files are only JSON-parsed; string and boolean values for length, speed, viscosity, and the frozen C_T reference are coerced by report generation and accepted.",
            "evidence": list(ANCHOR_MUTATIONS),
            "remediation": "Validate anchor conventions and the frozen reference as finite positive JSON numbers, explicitly rejecting booleans and strings.",
        },
        {
            "id": "X142-F5",
            "severity": "high",
            "blocking": True,
            "finding": "X139 has no source-completeness manifest for docs/evidence files, so deletion of listed evidence, addition of unlisted evidence, and removal of the manifest itself are all accepted.",
            "evidence": list(MANIFEST_MUTATIONS),
            "remediation": "Require a strict manifest and compare its unique relative regular-file set exactly against the scanned source set.",
        },
        {
            "id": "X142-F6",
            "severity": "medium",
            "blocking": True,
            "finding": "Bundle validation accepts non-UTC timezone offsets and an evidence root that is itself a symbolic link.",
            "evidence": list(BUNDLE_MUTATIONS),
            "remediation": "Require generated_utc to have zero UTC offset and reject a symlink evidence root before checking child paths.",
        },
        {
            "id": "X142-F7",
            "severity": "medium",
            "blocking": True,
            "finding": "Physical range checks are incomplete: lattice speed above the low-Mach necessary bound, zero-step runs, and Smagorinsky coefficients above one are accepted.",
            "evidence": list(RANGE_MUTATIONS),
            "remediation": "Require positive steps, lattice_speed<0.25, and 0<=smagorinsky_cs<=1 in addition to the existing positivity checks.",
        },
    ]
    return {
        "schema": SCHEMA,
        "target": {
            "name": "X139 strict evidence gate for the X136/X21 archived Reynolds-number report",
            "commit": _target_commit(),
            "tool": "tools/suboff_accuracy/x139_x136_adversarial_audit.py",
            "evidence": "docs/suboff_accuracy/X139_x136_adversarial_audit.json",
            "tool_sha256": _sha256(TARGET_TOOL),
            "evidence_json_sha256": _sha256(TARGET_JSON),
            "evidence_markdown_sha256": _sha256(TARGET_MD),
        },
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "node_hours": 0.0,
            "physical_accuracy_claim": False,
            "independence_limitation": "One executor implemented and ran the audit; no second model or external reviewer has repeated it. Baseline hashes and row arithmetic are recomputed in X142, while target mutation behavior is re-executed through the archived X139 entry points.",
            "reference_contract_note": "The X142 strict reference intentionally adds a source manifest and paired warmup contract; it is an audit reference, not a drop-in production validator.",
        },
        "summary": {
            "n_baseline_source_hashes": baseline["n_target_source_hashes"],
            "n_baseline_hash_matches": baseline["n_target_hash_matches"],
            "n_baseline_rows": baseline["n_target_rows"],
            "n_baseline_row_matches": baseline["n_target_row_matches"],
            "max_baseline_relative_error": baseline["max_target_row_relative_error"],
            "n_target_artifact_tree_errors": baseline["n_target_artifact_tree_errors"],
            "n_target_old_mutations": baseline["n_target_old_mutations"],
            "n_target_old_mutation_matches": baseline["n_target_old_mutation_matches"],
            "n_mutations": len(mutations),
            "n_x139_false_accepts": n_x139_accepts,
            "n_x142_strict_rejections": n_x142_rejections,
            "clean_control_pass": controls["pass"],
            "baseline_pass": baseline_pass,
            "target_gate_pass": n_x139_accepts == 0,
            "strict_reference_pass": controls["pass"] and n_x142_rejections == len(MUTATION_NAMES),
        },
        "baseline": baseline,
        "clean_control": controls,
        "mutations": mutations,
        "findings": findings,
        "checks_not_run": [
            "flow-solver run or physical C_T accuracy assessment",
            "remote execution",
            "concurrency, permissions, rollback, and large-allocation exhaustion testing",
            "independent second-model reproduction",
            "production integration of the stronger X142 reference contract",
        ],
        "disposition": "request_changes_to_X139_before_use_as_a_strict_evidence_gate",
    }


def render_markdown(audit: dict[str, Any]) -> str:
    summary = audit["summary"]
    lines = [
        "# X142 — independent adversarial audit of the X139 strict evidence gate",
        "",
        "## Scope and independence",
        "",
        f"Reviewed X139 commit `{audit['target']['commit'][:12]}`. The executor independently "
        "recomputed source hashes and row arithmetic, re-executed the 31 archived X139 "
        "mutations, and applied 31 new predeclared mutations. No solver step or remote job "
        "was used. A second model or external reviewer has not repeated this audit.",
        "",
        "## Baseline reproduction",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| source hashes matched | {summary['n_baseline_hash_matches']}/{summary['n_baseline_source_hashes']} |",
        f"| rows independently compared | {summary['n_baseline_row_matches']}/{summary['n_baseline_rows']} |",
        f"| maximum row relative error | {summary['max_baseline_relative_error']:.3e} |",
        f"| committed X139 artifact tree errors | {summary['n_target_artifact_tree_errors']} |",
        f"| old X139 mutations reproduced | {summary['n_target_old_mutation_matches']}/{summary['n_target_old_mutations']} |",
        f"| clean and valid-run controls accepted | {summary['clean_control_pass']} |",
        "",
        "## New predeclared evidence mutations",
        "",
        "| mutation | class | X139 accepted | X142 rejected |",
        "|---|---|---:|---:|",
    ]
    for row in audit["mutations"]:
        lines.append(
            f"| {row['name']} | {row['class']} | {row['x139_accepted']} | {row['x142_rejected']} |"
        )
    lines.extend(
        [
            "",
            f"X139 falsely accepted **{summary['n_x139_false_accepts']}/{summary['n_mutations']}** "
            f"new malformed-evidence mutations; the X142 strict reference rejected "
            f"**{summary['n_x142_strict_rejections']}/{summary['n_mutations']}**.",
            "",
            "## Severity-ranked findings",
            "",
        ]
    )
    for finding in audit["findings"]:
        lines.append(
            f"- **{finding['id']} ({finding['severity']}, blocking={finding['blocking']})**: "
            f"{finding['finding']} Remediation: {finding['remediation']}"
        )
    lines.extend(
        [
            "",
            "## Checks not run and limits",
            "",
            "- No flow field, stationarity assessment, or physical C_T accuracy claim was produced.",
            "- Concurrency, permissions, rollback, and large-allocation exhaustion were not tested.",
            "- The clean control is synthetic and tests only the evidence contract; it is not physical evidence.",
            "- The X142 strict reference adds a manifest and paired warmup contract; it is not a drop-in production validator.",
            "- Same-executor limitation: independent review remains pending.",
            "",
            "## Disposition",
            "",
            f"**{audit['disposition']}**. Target gate pass: **{summary['target_gate_pass']}**; "
            f"strict reference pass: **{summary['strict_reference_pass']}**.",
            "",
        ]
    )
    return "\n".join(lines)


def build_outputs(
    json_path: Path = DEFAULT_OUT,
    markdown_path: Path = DEFAULT_MD,
) -> dict[str, Any]:
    audit = build_audit()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(json_path, audit)
    markdown_path.write_text(render_markdown(audit), encoding="utf-8")
    return audit


def check_outputs(json_path: Path = DEFAULT_OUT, markdown_path: Path = DEFAULT_MD) -> int:
    try:
        fresh = build_audit()
        saved = _load_json(json_path)
        markdown = markdown_path.read_text(encoding="utf-8")
    except (OSError, TypeError, ValueError) as exc:
        print(f"X142 check failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    errors = x136._tree_errors(saved, fresh)
    if markdown != render_markdown(fresh):
        errors.append("Markdown does not match rendered evidence")
    payload = {
        "ok": not errors,
        "errors": errors[:5],
        "gate_pass": fresh["summary"]["target_gate_pass"],
        "strict_reference_pass": fresh["summary"]["strict_reference_pass"],
        "summary": fresh["summary"],
    }
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    if errors:
        return 2
    return 0 if fresh["summary"]["target_gate_pass"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MD)
    args = parser.parse_args(argv)
    if args.check:
        return check_outputs(args.output, args.markdown)
    audit = build_outputs(json_path=args.output, markdown_path=args.markdown)
    if args.selftest:
        print(
            json.dumps(
                {"ok": audit["summary"]["strict_reference_pass"], "summary": audit["summary"]},
                sort_keys=True,
            )
        )
        return 0 if audit["summary"]["strict_reference_pass"] else 2
    print(json.dumps(audit["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
