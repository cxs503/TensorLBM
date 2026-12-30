#!/usr/bin/env python3
"""Residual strict gate for installed-wheel runtime inventory evidence.

The reviewed gate compares runtime file contents in both directions.  This
cumulative gate adds checks for hard links, hidden non-bytecode payloads under
``__pycache__``, permission drift, special wheel member types, control
characters in paths, and ambiguous report semantics.  It does not replace the
reviewed numerical smoke or provenance gate.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import stat
import sys
import unicodedata
from pathlib import Path, PurePosixPath
from typing import Any, Sequence
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
LEGACY_GATE_PATH = ROOT / "tools" / "theme-siteadapt-1230-0507-57_wheel_inventory_gate.py"
SCHEMA_VERSION = "1.0"
SUITE_NAME = "tensorlbm-residual-wheel-runtime-inventory-gate"
FINDING_FIELDS = (
    "hardlinked_runtime_paths",
    "hidden_pycache_paths",
    "installed_special_permission_paths",
    "executable_permission_drift_paths",
    "wheel_special_member_paths",
    "wheel_special_permission_paths",
    "control_character_paths",
)
FINDING_ERRORS = {
    "hardlinked_runtime_paths": "hardlinked runtime files",
    "hidden_pycache_paths": "hidden non-bytecode pycache payloads",
    "installed_special_permission_paths": "installed special permission bits",
    "executable_permission_drift_paths": "executable permission drift",
    "wheel_special_member_paths": "special wheel member types",
    "wheel_special_permission_paths": "wheel special permission bits",
    "control_character_paths": "control character paths",
}
LEGACY_PATH_LIST_FIELDS = (
    "missing_runtime_paths",
    "mismatched_runtime_paths",
    "expected_symlink_paths",
    "extra_runtime_paths",
    "installed_symlink_files",
    "installed_special_files",
)
LEGACY_DISJOINT_FIELDS = LEGACY_PATH_LIST_FIELDS
HEX64 = frozenset("0123456789abcdef")
GENERATED_PYCACHE_NAME = re.compile(r"^.+\.(?:cpython|pypy|graalpy)-?\d+(?:\.opt-\d+)?\.pyc$")


def _load_legacy() -> Any:
    spec = importlib.util.spec_from_file_location("residual_inventory_legacy_gate", LEGACY_GATE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the reviewed inventory gate")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


LEGACY = _load_legacy()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in HEX64 for char in value)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _exact_keys(value: Any, expected: set[str], label: str) -> None:
    _require(isinstance(value, dict), f"{label} must be an object")
    _require(set(value) == expected, f"{label} fields")


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON constant: {token}")


def strict_json_loads(text: str) -> Any:
    return json.loads(
        text,
        object_pairs_hook=_object_without_duplicates,
        parse_constant=_reject_json_constant,
    )


def _has_control_character(value: str) -> bool:
    return any(unicodedata.category(character) == "Cc" for character in value)


def _is_generated_pycache_name(value: str) -> bool:
    return GENERATED_PYCACHE_NAME.fullmatch(value) is not None


def _safe_canonical_path(value: Any) -> bool:
    if not isinstance(value, str) or not value or "\\" in value or value.startswith("/"):
        return False
    if _has_control_character(value):
        return False
    path = PurePosixPath(value)
    return bool(path.parts) and path.as_posix() == value and all(
        part not in {"", ".", ".."} for part in path.parts
    )


def _sorted_unique_strings(value: Any, label: str, *, safe: bool = True) -> list[str]:
    _require(isinstance(value, list), f"{label} must be a list")
    _require(all(isinstance(item, str) and item for item in value), f"{label} rows")
    _require(value == sorted(value), f"{label} order")
    _require(len(value) == len(set(value)), f"{label} duplicate rows")
    if safe:
        _require(all(_safe_canonical_path(item) for item in value), f"{label} paths")
    return value


def _expected_residual_errors(inventory: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if inventory["legacy_overall"] == "FAIL":
        errors.append("legacy inventory failed")
    for field in FINDING_FIELDS:
        if inventory[field]:
            errors.append(FINDING_ERRORS[field])
    return errors


def _wheel_runtime_modes(wheel_path: Path) -> dict[str, int]:
    modes: dict[str, int] = {}
    with ZipFile(wheel_path) as wheel:
        for info in wheel.infolist():
            name = info.filename
            if LEGACY._is_runtime_name(name):
                modes[name] = info.external_attr >> 16
    return modes


def _hidden_pycache_paths(root: Path) -> list[str]:
    hidden: set[str] = set()
    for prefix in ("tensorlbm", "lbm"):
        base = root / prefix
        if not base.is_dir() or base.is_symlink():
            continue
        for directory, dirnames, filenames in os.walk(base, followlinks=False):
            directory_path = Path(directory)
            relative_directory = directory_path.relative_to(root)
            parts = relative_directory.parts
            cache_positions = [index for index, part in enumerate(parts) if part == "__pycache__"]
            if cache_positions:
                cache_index = cache_positions[-1]
                if cache_index == len(parts) - 1:
                    for dirname in dirnames:
                        hidden.add((relative_directory / dirname).as_posix())
                    for filename in filenames:
                        if not _is_generated_pycache_name(filename) or _has_control_character(filename):
                            hidden.add((relative_directory / filename).as_posix())
                else:
                    for dirname in dirnames:
                        hidden.add((relative_directory / dirname).as_posix())
                    for filename in filenames:
                        hidden.add((relative_directory / filename).as_posix())
            else:
                for filename in filenames:
                    if filename == "__pycache__":
                        hidden.add((relative_directory / filename).as_posix())
    return sorted(hidden)


def inspect_inventory_strict(wheel_path: Path, root: Path) -> dict[str, Any]:
    """Extend the reviewed inventory with residual artifact-integrity checks."""

    wheel_path = wheel_path.expanduser().resolve()
    root = root.expanduser().resolve()
    legacy = LEGACY.inspect_inventory(wheel_path, root)
    installed_names, installed_issues = LEGACY._installed_inventory(root)
    wheel_modes = _wheel_runtime_modes(wheel_path)

    hardlinked: set[str] = set()
    installed_special_permissions: set[str] = set()
    executable_drift: set[str] = set()
    for name in installed_names:
        path = root / name
        try:
            metadata = path.lstat()
        except OSError:
            continue
        if not stat.S_ISREG(metadata.st_mode):
            continue
        if metadata.st_nlink != 1:
            hardlinked.add(name)
        special_bits = stat.S_ISUID | stat.S_ISGID | stat.S_ISVTX
        if stat.S_IMODE(metadata.st_mode) & special_bits:
            installed_special_permissions.add(name)
        wheel_mode = wheel_modes.get(name)
        if wheel_mode is not None:
            wheel_executable = wheel_mode & 0o111
            installed_executable = stat.S_IMODE(metadata.st_mode) & 0o111
            if wheel_executable != installed_executable:
                executable_drift.add(name)

    wheel_special_members: set[str] = set()
    wheel_special_permissions: set[str] = set()
    control_paths: set[str] = set()
    special_bits = stat.S_ISUID | stat.S_ISGID | stat.S_ISVTX
    with ZipFile(wheel_path) as wheel:
        for info in wheel.infolist():
            name = info.filename
            if not LEGACY._is_runtime_name(name):
                continue
            mode = info.external_attr >> 16
            file_type = stat.S_IFMT(mode)
            if file_type not in {0, stat.S_IFREG}:
                wheel_special_members.add(name)
            if mode & special_bits:
                wheel_special_permissions.add(name)
            if _has_control_character(name):
                control_paths.add(name)
    for name in installed_names:
        if _has_control_character(name):
            control_paths.add(name)
    for name in installed_issues["installed_symlink_files"]:
        if _has_control_character(name):
            control_paths.add(name)

    inventory: dict[str, Any] = {
        "legacy_overall": legacy["overall"],
        "legacy_errors": list(legacy["errors"]),
        "hardlinked_runtime_paths": sorted(hardlinked),
        "hidden_pycache_paths": _hidden_pycache_paths(root),
        "installed_special_permission_paths": sorted(installed_special_permissions),
        "executable_permission_drift_paths": sorted(executable_drift),
        "wheel_special_member_paths": sorted(wheel_special_members),
        "wheel_special_permission_paths": sorted(wheel_special_permissions),
        "control_character_paths": sorted(control_paths),
    }
    inventory["errors"] = _expected_residual_errors(inventory)
    inventory["overall"] = "PASS" if not inventory["errors"] else "FAIL"
    return inventory


def _validate_legacy_path_semantics(report: dict[str, Any]) -> None:
    inventory = report["inventory"]
    for field in LEGACY_PATH_LIST_FIELDS:
        _sorted_unique_strings(inventory[field], f"inventory.{field}")
    for field in (
        "unsafe_wheel_members",
        "duplicate_wheel_members",
        "wheel_symlink_members",
    ):
        _sorted_unique_strings(inventory[field], f"inventory.{field}", safe=False)
    flattened: list[str] = []
    for field in LEGACY_DISJOINT_FIELDS:
        flattened.extend(inventory[field])
    _require(len(flattened) == len(set(flattened)), "inventory path lists overlap")

    expected_errors: list[str] = []
    for field in (
        "unsafe_wheel_members",
        "duplicate_wheel_members",
        "wheel_symlink_members",
        "installed_symlink_files",
        "installed_special_files",
        "missing_runtime_paths",
        "mismatched_runtime_paths",
        "expected_symlink_paths",
        "extra_runtime_paths",
    ):
        if inventory[field]:
            expected_errors.append(field.replace("_", " "))
    _require(inventory["errors"] == expected_errors, "inventory errors are not derived from findings")

    summary = report["summary"]
    _require(all(type(summary[key]) is int for key in ("total", "passed", "failed")), "summary count types")
    _require(summary == LEGACY._summarize(report["checks"]), "summary")
    for row in report["checks"]:
        _require(len(row["errors"]) == len(set(row["errors"])), "check errors contain duplicates")


def validate_legacy_report_strict(report: dict[str, Any]) -> None:
    """Validate the reviewed report plus residual semantic invariants."""

    LEGACY.validate_report(report)
    _validate_legacy_path_semantics(report)


def _validate_residual_inventory(inventory: dict[str, Any]) -> None:
    expected_keys = {"legacy_overall", "legacy_errors", "errors", "overall", *FINDING_FIELDS}
    _exact_keys(inventory, expected_keys, "residual inventory")
    _require(inventory["legacy_overall"] in {"PASS", "FAIL"}, "legacy_overall")
    _require(inventory["overall"] in {"PASS", "FAIL"}, "residual overall")
    _sorted_unique_strings(inventory["legacy_errors"], "legacy_errors", safe=False)
    for field in FINDING_FIELDS:
        _sorted_unique_strings(
            inventory[field],
            f"residual inventory.{field}",
            safe=field != "control_character_paths",
        )
    _require(inventory["errors"] == _expected_residual_errors(inventory), "residual errors drift")
    _require(
        inventory["overall"] == ("PASS" if not inventory["errors"] else "FAIL"),
        "residual status drift",
    )


def _summarize(checks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    passed = sum(row["status"] == "PASS" for row in checks)
    failed = sum(row["status"] == "FAIL" for row in checks)
    return {
        "total": len(checks),
        "passed": passed,
        "failed": failed,
        "overall": "PASS" if checks and passed == len(checks) else "FAIL",
    }


def build_report(legacy_report: dict[str, Any], residual_inventory: dict[str, Any], threads: int) -> dict[str, Any]:
    validate_legacy_report_strict(legacy_report)
    _validate_residual_inventory(residual_inventory)
    _require(
        residual_inventory["legacy_overall"] == legacy_report["inventory"]["overall"],
        "legacy inventory status drift",
    )
    _require(
        residual_inventory["legacy_errors"] == legacy_report["inventory"]["errors"],
        "legacy inventory errors drift",
    )
    legacy_status = legacy_report["summary"]["overall"]
    checks = [
        {
            "name": "legacy_gate",
            "status": legacy_status,
            "errors": [] if legacy_status == "PASS" else ["legacy gate did not pass"],
        },
        {
            "name": "residual_inventory",
            "status": residual_inventory["overall"],
            "errors": list(residual_inventory["errors"]),
        },
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "suite": SUITE_NAME,
        "execution": {
            "threads": threads,
            "wheel_sha256": legacy_report["execution"]["wheel_sha256"],
            "legacy_gate_sha256": _sha256_file(LEGACY_GATE_PATH),
            "residual_gate_sha256": _sha256_file(Path(__file__).resolve()),
        },
        "legacy": legacy_report,
        "residual_inventory": residual_inventory,
        "checks": checks,
        "summary": _summarize(checks),
    }


def validate_report_strict(report: dict[str, Any]) -> None:
    _exact_keys(
        report,
        {"schema_version", "suite", "execution", "legacy", "residual_inventory", "checks", "summary"},
        "report",
    )
    _require(report["schema_version"] == SCHEMA_VERSION, "schema version")
    _require(report["suite"] == SUITE_NAME, "suite")
    execution = report["execution"]
    _exact_keys(
        execution,
        {"threads", "wheel_sha256", "legacy_gate_sha256", "residual_gate_sha256"},
        "execution",
    )
    _require(type(execution["threads"]) is int and execution["threads"] >= 1, "threads")
    for key in ("wheel_sha256", "legacy_gate_sha256", "residual_gate_sha256"):
        _require(_is_sha256(execution[key]), f"execution.{key}")

    legacy = report["legacy"]
    validate_legacy_report_strict(legacy)
    _require(execution["wheel_sha256"] == legacy["execution"]["wheel_sha256"], "wheel hash drift")
    _require(
        execution["legacy_gate_sha256"] == legacy["execution"]["strict_gate_sha256"],
        "legacy gate hash drift",
    )
    residual = report["residual_inventory"]
    _validate_residual_inventory(residual)
    _require(residual["legacy_overall"] == legacy["inventory"]["overall"], "legacy status drift")
    _require(residual["legacy_errors"] == legacy["inventory"]["errors"], "legacy errors drift")

    checks = report["checks"]
    _require(isinstance(checks, list) and len(checks) == 2, "checks")
    for expected_name, row in zip(("legacy_gate", "residual_inventory"), checks, strict=True):
        _exact_keys(row, {"name", "status", "errors"}, f"check {expected_name}")
        _require(row["name"] == expected_name, f"check {expected_name} name")
        _require(row["status"] in {"PASS", "FAIL"}, f"check {expected_name} status")
        _require(isinstance(row["errors"], list), f"check {expected_name} errors")
        _require(
            all(isinstance(item, str) and item for item in row["errors"]),
            f"check {expected_name} error rows",
        )
        _require(len(row["errors"]) == len(set(row["errors"])), f"check {expected_name} duplicate errors")
        _require(row["status"] == ("PASS" if not row["errors"] else "FAIL"), f"check {expected_name} status drift")
    _require(checks[0]["status"] == legacy["summary"]["overall"], "legacy check status drift")
    _require(checks[1]["status"] == residual["overall"], "residual check status drift")
    _require(checks[1]["errors"] == residual["errors"], "residual check errors drift")
    summary = report["summary"]
    _require(all(type(summary[key]) is int for key in ("total", "passed", "failed")), "summary count types")
    _require(summary == _summarize(checks), "summary")


def run_gate_strict(wheel_path: Path, root: Path, threads: int = 1) -> dict[str, Any]:
    if threads < 1:
        raise ValueError("threads must be positive")
    legacy = LEGACY.run_gate(wheel_path, root, threads=threads)
    residual = inspect_inventory_strict(wheel_path, root)
    report = build_report(legacy, residual, threads)
    validate_report_strict(report)
    return report


def check_report_strict(report: dict[str, Any], wheel_path: Path, root: Path) -> dict[str, Any]:
    validate_report_strict(report)
    LEGACY.check_report(report["legacy"], wheel_path, root)
    residual = inspect_inventory_strict(wheel_path, root)
    if residual != report["residual_inventory"]:
        raise ValueError("residual inventory differs from the current wheel and installed root")
    if report["execution"]["legacy_gate_sha256"] != _sha256_file(LEGACY_GATE_PATH):
        raise ValueError("legacy gate hash differs from the current implementation")
    if report["execution"]["residual_gate_sha256"] != _sha256_file(Path(__file__).resolve()):
        raise ValueError("residual gate hash differs from the current implementation")
    return {"ok": True, "overall": report["summary"]["overall"]}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--expected-tensorlbm-root", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)

    if args.check is not None:
        if args.wheel is None or args.expected_tensorlbm_root is None:
            parser.error("--check requires --wheel and --expected-tensorlbm-root")
        try:
            report = strict_json_loads(args.check.read_text(encoding="utf-8"))
            result = check_report_strict(report, args.wheel, args.expected_tensorlbm_root)
        except (OSError, ValueError, BadZipFile) as exc:
            sys.stderr.write(f"residual inventory check failed: {exc}\n")
            return 1
        sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")
        return 0

    if args.wheel is None or args.expected_tensorlbm_root is None:
        parser.error("--wheel and --expected-tensorlbm-root are required")
    if args.threads < 1:
        parser.error("--threads must be positive")
    try:
        report = run_gate_strict(args.wheel, args.expected_tensorlbm_root, threads=args.threads)
    except (OSError, RuntimeError, ValueError, BadZipFile) as exc:
        sys.stderr.write(f"residual inventory gate failed: {exc}\n")
        return 2
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(args.output.name + ".tmp")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(args.output)
    sys.stdout.write(payload)
    return 0 if report["summary"]["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
