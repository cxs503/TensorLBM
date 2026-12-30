#!/usr/bin/env python3
"""Strict installed-wheel runtime inventory gate.

The companion provenance gate proves that every runtime file listed in a
candidate wheel is present and byte-identical after installation.  This gate
adds the missing reverse direction: the installed runtime tree must not contain
additional modules, package data, legacy bytecode, symlinks, or special files.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import stat
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import Any, Sequence
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
BASE_GATE_PATH = ROOT / "tools" / "theme-siteadapt-1230-0334-25_wheel_isolation_gate.py"
SMOKE_PATH = ROOT / "tools" / "theme_siteadapt_1229_1625_80_wheel_smoke.py"
SCHEMA_VERSION = "1.0"
SUITE_NAME = "tensorlbm-strict-wheel-runtime-inventory-gate"
RUNTIME_PREFIXES = ("tensorlbm/", "lbm/")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
CHECK_NAMES = ("base_gate", "artifact_binding", "runtime_inventory")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _load_base_gate() -> Any:
    spec = importlib.util.spec_from_file_location("strict_inventory_base_gate", BASE_GATE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the companion provenance gate")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _safe_wheel_name(name: str) -> bool:
    if not name or "\\" in name or name.startswith("/"):
        return False
    path = PurePosixPath(name)
    return all(part not in {"", ".", ".."} for part in path.parts)


def _is_runtime_name(name: str) -> bool:
    return name.startswith(RUNTIME_PREFIXES) and not name.endswith("/")


def _wheel_inventory(wheel_path: Path) -> tuple[list[str], dict[str, list[str]]]:
    names: list[str] = []
    unsafe: list[str] = []
    duplicates: list[str] = []
    symlinks: list[str] = []
    seen: set[str] = set()
    with ZipFile(wheel_path) as wheel:
        for info in wheel.infolist():
            name = info.filename
            if not _safe_wheel_name(name):
                unsafe.append(name)
                continue
            if not _is_runtime_name(name):
                continue
            if name in seen:
                duplicates.append(name)
                continue
            seen.add(name)
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                symlinks.append(name)
            names.append(name)
    return sorted(names), {
        "unsafe_wheel_members": sorted(unsafe),
        "duplicate_wheel_members": sorted(duplicates),
        "wheel_symlink_members": sorted(symlinks),
    }


def _installed_inventory(root: Path) -> tuple[list[str], dict[str, list[str]]]:
    files: list[str] = []
    symlinks: list[str] = []
    special: list[str] = []
    for prefix in ("tensorlbm", "lbm"):
        base = root / prefix
        if not base.exists() and not base.is_symlink():
            continue
        if base.is_symlink():
            symlinks.append(prefix)
            continue
        if not base.is_dir():
            special.append(prefix)
            continue
        for directory, dirnames, filenames in os.walk(base, followlinks=False):
            directory_path = Path(directory)
            for dirname in list(dirnames):
                path = directory_path / dirname
                relative = path.relative_to(root).as_posix()
                if path.is_symlink():
                    symlinks.append(relative)
                    dirnames.remove(dirname)
                elif "__pycache__" in path.parts:
                    dirnames.remove(dirname)
            for filename in filenames:
                path = directory_path / filename
                if "__pycache__" in path.parts:
                    continue
                relative = path.relative_to(root).as_posix()
                if path.is_symlink():
                    symlinks.append(relative)
                elif path.is_file():
                    files.append(relative)
                else:
                    special.append(relative)
    return sorted(files), {
        "installed_symlink_files": sorted(symlinks),
        "installed_special_files": sorted(special),
    }


def inspect_inventory(wheel_path: Path, root: Path) -> dict[str, Any]:
    """Compare both directions between a wheel and an installed runtime tree."""

    wheel_path = wheel_path.expanduser().resolve()
    root = root.expanduser().resolve()
    wheel_names, wheel_issues = _wheel_inventory(wheel_path)
    installed_names, installed_issues = _installed_inventory(root)
    expected = set(wheel_names)
    installed = set(installed_names)
    with ZipFile(wheel_path) as wheel:
        wheel_hashes = {
            name: hashlib.sha256(wheel.read(name)).hexdigest() for name in wheel_names
        }

    matched: list[str] = []
    missing: list[str] = []
    mismatched: list[str] = []
    expected_symlinks: list[str] = []
    symlink_set = set(installed_issues["installed_symlink_files"])
    for name in wheel_names:
        path = root / name
        if name in symlink_set or path.is_symlink():
            expected_symlinks.append(name)
        elif not path.is_file():
            missing.append(name)
        elif _sha256_file(path) != wheel_hashes[name]:
            mismatched.append(name)
        else:
            matched.append(name)

    extra = sorted(installed - expected)
    inventory = {
        "wheel_sha256": _sha256_file(wheel_path),
        "expected_runtime_files": len(wheel_names),
        "installed_runtime_files": len(installed_names),
        "matched_runtime_files": len(matched),
        "missing_runtime_files": len(missing),
        "mismatched_runtime_files": len(mismatched),
        "expected_symlink_files": len(expected_symlinks),
        "extra_runtime_files": len(extra),
        "missing_runtime_paths": missing,
        "mismatched_runtime_paths": mismatched,
        "expected_symlink_paths": sorted(expected_symlinks),
        "extra_runtime_paths": extra,
        **wheel_issues,
        **installed_issues,
    }
    errors: list[str] = []
    for key in (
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
        if inventory[key]:
            errors.append(key.replace("_", " "))
    if inventory["expected_runtime_files"] != (
        inventory["matched_runtime_files"]
        + inventory["missing_runtime_files"]
        + inventory["mismatched_runtime_files"]
        + inventory["expected_symlink_files"]
    ):
        errors.append("expected runtime accounting")
    if inventory["installed_runtime_files"] != (
        inventory["matched_runtime_files"]
        + inventory["mismatched_runtime_files"]
        + inventory["extra_runtime_files"]
    ):
        errors.append("installed runtime accounting")
    inventory["errors"] = errors
    inventory["overall"] = "PASS" if not errors else "FAIL"
    return inventory


def _run_base_gate(wheel_path: Path, root: Path, threads: int) -> dict[str, Any]:
    environment = os.environ.copy()
    for name in THREAD_VARIABLES:
        environment[name] = str(threads)
    command = [
        sys.executable,
        str(BASE_GATE_PATH),
        "--wheel",
        str(wheel_path),
        "--expected-tensorlbm-root",
        str(root),
        "--threads",
        str(threads),
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=150,
        check=False,
    )
    if completed.returncode not in {0, 1}:
        raise RuntimeError("companion provenance gate failed to produce a report")
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("companion provenance gate returned malformed JSON") from exc


def _binding_errors(
    base_report: dict[str, Any],
    wheel_path: Path,
    root: Path,
    strict_gate_path: Path,
) -> list[str]:
    errors: list[str] = []
    execution = base_report.get("execution", {})
    if execution.get("wheel_sha256") != _sha256_file(wheel_path):
        errors.append("companion wheel hash differs from the candidate wheel")
    if execution.get("gate_sha256") != _sha256_file(BASE_GATE_PATH):
        errors.append("companion gate hash differs from the current implementation")
    if execution.get("subject_sha256") != _sha256_file(SMOKE_PATH):
        errors.append("numerical smoke hash differs from the current implementation")
    package = base_report.get("packages", {}).get("tensorlbm", {})
    origin = root / "tensorlbm" / "__init__.py"
    if not origin.is_file() or package.get("origin_sha256") != _sha256_file(origin):
        errors.append("companion package origin hash differs from the installed root")
    if not _is_sha256(_sha256_file(strict_gate_path)):
        errors.append("strict gate hash is malformed")
    return errors


def _summarize(checks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    passed = sum(row["status"] == "PASS" for row in checks)
    failed = sum(row["status"] == "FAIL" for row in checks)
    return {
        "total": len(checks),
        "passed": passed,
        "failed": failed,
        "overall": "PASS" if checks and passed == len(checks) else "FAIL",
    }


def run_gate(wheel_path: Path, root: Path, threads: int = 1) -> dict[str, Any]:
    if threads < 1:
        raise ValueError("threads must be positive")
    wheel_path = wheel_path.expanduser().resolve()
    root = root.expanduser().resolve()
    base_report = _run_base_gate(wheel_path, root, threads)
    base = _load_base_gate()
    base.validate_report(base_report)
    inventory = inspect_inventory(wheel_path, root)
    binding_errors = _binding_errors(
        base_report, wheel_path, root, Path(__file__).resolve()
    )
    base_errors = [] if base_report["summary"]["overall"] == "PASS" else [
        "companion provenance gate did not pass"
    ]
    checks = [
        {
            "name": "base_gate",
            "status": "PASS" if not base_errors else "FAIL",
            "errors": base_errors,
        },
        {
            "name": "artifact_binding",
            "status": "PASS" if not binding_errors else "FAIL",
            "errors": binding_errors,
        },
        {
            "name": "runtime_inventory",
            "status": inventory["overall"],
            "errors": inventory["errors"],
        },
    ]
    report = {
        "schema_version": SCHEMA_VERSION,
        "suite": SUITE_NAME,
        "execution": {
            "threads": threads,
            "wheel_sha256": inventory["wheel_sha256"],
            "base_gate_sha256": _sha256_file(BASE_GATE_PATH),
            "strict_gate_sha256": _sha256_file(Path(__file__).resolve()),
            "smoke_sha256": _sha256_file(SMOKE_PATH),
        },
        "base": base_report,
        "inventory": inventory,
        "checks": checks,
        "summary": _summarize(checks),
    }
    validate_report(report)
    return report


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _exact_keys(value: dict[str, Any], expected: set[str], label: str) -> None:
    _require(isinstance(value, dict), f"{label} must be an object")
    _require(set(value) == expected, f"{label} fields")


def _ensure_finite(value: Any, label: str) -> None:
    if isinstance(value, float):
        _require(math.isfinite(value), f"{label} must be finite")
    elif isinstance(value, dict):
        for key, item in value.items():
            _ensure_finite(item, f"{label}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _ensure_finite(item, f"{label}[{index}]")


def validate_report(report: dict[str, Any]) -> None:
    _require(isinstance(report, dict), "report must be an object")
    _exact_keys(
        report,
        {"schema_version", "suite", "execution", "base", "inventory", "checks", "summary"},
        "report",
    )
    _require(report["schema_version"] == SCHEMA_VERSION, "schema version")
    _require(report["suite"] == SUITE_NAME, "suite")
    _ensure_finite(report, "report")

    execution = report["execution"]
    _exact_keys(
        execution,
        {"threads", "wheel_sha256", "base_gate_sha256", "strict_gate_sha256", "smoke_sha256"},
        "execution",
    )
    _require(type(execution["threads"]) is int and execution["threads"] >= 1, "threads")
    for key in ("wheel_sha256", "base_gate_sha256", "strict_gate_sha256", "smoke_sha256"):
        _require(_is_sha256(execution[key]), f"execution.{key}")

    base = _load_base_gate()
    base.validate_report(report["base"])
    _require(
        report["base"]["execution"]["wheel_sha256"] == execution["wheel_sha256"],
        "base wheel hash drift",
    )
    _require(
        report["base"]["execution"]["gate_sha256"] == execution["base_gate_sha256"],
        "base gate hash drift",
    )
    _require(
        report["base"]["execution"]["subject_sha256"] == execution["smoke_sha256"],
        "smoke hash drift",
    )

    inventory = report["inventory"]
    count_keys = {
        "expected_runtime_files",
        "installed_runtime_files",
        "matched_runtime_files",
        "missing_runtime_files",
        "mismatched_runtime_files",
        "expected_symlink_files",
        "extra_runtime_files",
    }
    list_keys = {
        "missing_runtime_paths",
        "mismatched_runtime_paths",
        "expected_symlink_paths",
        "extra_runtime_paths",
        "unsafe_wheel_members",
        "duplicate_wheel_members",
        "wheel_symlink_members",
        "installed_symlink_files",
        "installed_special_files",
    }
    _exact_keys(
        inventory,
        count_keys | list_keys | {"wheel_sha256", "errors", "overall"},
        "inventory",
    )
    _require(inventory["wheel_sha256"] == execution["wheel_sha256"], "inventory wheel hash")
    for key in count_keys:
        _require(type(inventory[key]) is int and inventory[key] >= 0, f"inventory.{key}")
    for key in list_keys:
        _require(isinstance(inventory[key], list), f"inventory.{key}")
        _require(
            all(isinstance(item, str) and item for item in inventory[key]),
            f"inventory.{key} rows",
        )
        _require(inventory[key] == sorted(inventory[key]), f"inventory.{key} order")
    _require(
        inventory["missing_runtime_files"] == len(inventory["missing_runtime_paths"]),
        "missing runtime accounting",
    )
    _require(
        inventory["mismatched_runtime_files"] == len(inventory["mismatched_runtime_paths"]),
        "mismatched runtime accounting",
    )
    _require(
        inventory["expected_symlink_files"] == len(inventory["expected_symlink_paths"]),
        "symlink runtime accounting",
    )
    _require(
        inventory["extra_runtime_files"] == len(inventory["extra_runtime_paths"]),
        "extra runtime accounting",
    )
    _require(
        inventory["expected_runtime_files"]
        == inventory["matched_runtime_files"]
        + inventory["missing_runtime_files"]
        + inventory["mismatched_runtime_files"]
        + inventory["expected_symlink_files"],
        "expected runtime accounting",
    )
    _require(
        inventory["installed_runtime_files"]
        == inventory["matched_runtime_files"]
        + inventory["mismatched_runtime_files"]
        + inventory["extra_runtime_files"],
        "installed runtime accounting",
    )
    _require(isinstance(inventory["errors"], list), "inventory.errors")
    _require(
        all(isinstance(item, str) and item for item in inventory["errors"]),
        "inventory.errors rows",
    )
    _require(inventory["overall"] in {"PASS", "FAIL"}, "inventory.overall")
    _require(
        inventory["overall"] == ("PASS" if not inventory["errors"] else "FAIL"),
        "inventory status drift",
    )

    checks = report["checks"]
    _require(isinstance(checks, list) and len(checks) == len(CHECK_NAMES), "checks")
    for expected_name, row in zip(CHECK_NAMES, checks, strict=True):
        _exact_keys(row, {"name", "status", "errors"}, f"check {expected_name}")
        _require(row["name"] == expected_name, f"check {expected_name} name")
        _require(row["status"] in {"PASS", "FAIL"}, f"check {expected_name} status")
        _require(isinstance(row["errors"], list), f"check {expected_name} errors")
        _require(
            all(isinstance(item, str) and item for item in row["errors"]),
            f"check {expected_name} error rows",
        )
        _require(
            row["status"] == ("PASS" if not row["errors"] else "FAIL"),
            f"check {expected_name} status drift",
        )
    _require(checks[0]["status"] == report["base"]["summary"]["overall"], "base status drift")
    _require(checks[2]["status"] == inventory["overall"], "inventory status drift")
    _require(checks[2]["errors"] == inventory["errors"], "inventory errors drift")
    _require(report["summary"] == _summarize(checks), "summary")


def check_report(
    report: dict[str, Any],
    wheel_path: Path,
    root: Path,
) -> dict[str, Any]:
    """Rebind an existing report to the current wheel and installed tree."""

    validate_report(report)
    wheel_path = wheel_path.expanduser().resolve()
    root = root.expanduser().resolve()
    inventory = inspect_inventory(wheel_path, root)
    if inventory != report["inventory"]:
        raise ValueError("inventory differs from the current wheel and installed root")
    binding_errors = _binding_errors(
        report["base"], wheel_path, root, Path(__file__).resolve()
    )
    if binding_errors:
        raise ValueError("; ".join(binding_errors))
    if report["execution"]["strict_gate_sha256"] != _sha256_file(Path(__file__).resolve()):
        raise ValueError("strict gate hash differs from the current implementation")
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
            report = json.loads(args.check.read_text(encoding="utf-8"))
            result = check_report(report, args.wheel, args.expected_tensorlbm_root)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            sys.stderr.write(f"strict inventory check failed: {exc}\n")
            return 1
        sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")
        return 0

    if args.wheel is None or args.expected_tensorlbm_root is None:
        parser.error("--wheel and --expected-tensorlbm-root are required")
    if args.threads < 1:
        parser.error("--threads must be positive")
    try:
        report = run_gate(args.wheel, args.expected_tensorlbm_root, args.threads)
    except (OSError, RuntimeError, ValueError, BadZipFile) as exc:
        sys.stderr.write(f"strict inventory gate failed: {exc}\n")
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
