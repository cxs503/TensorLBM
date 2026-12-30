#!/usr/bin/env python3
"""Fail-closed installed-wheel provenance gate for the T13 smoke suite.

The gate executes the existing numerical smoke suite and provenance probes in
one child process.  It then proves that the imported packages come from the
expected installation roots and that the installed TensorLBM runtime files are
byte-identical to the candidate wheel.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as importlib_metadata
import importlib.util
import json
import math
import os
import platform
import site
import subprocess
import sys
import sysconfig
import time
from email.parser import Parser
from pathlib import Path
from typing import Any, Sequence
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "src"
SUBJECT_PATH = ROOT / "tools" / "theme_siteadapt_1229_1625_80_wheel_smoke.py"
SCHEMA_VERSION = "1.0"
SUITE_NAME = "tensorlbm-installed-wheel-isolation-gate"
PACKAGE_NAMES = ("tensorlbm", "torch", "numpy")
CHECK_NAMES = ("environment", "tensorlbm", "torch", "numpy", "wheel_match", "smoke")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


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


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _path_class(path: Path, source_root: Path) -> str:
    if _within(path, source_root) or _within(source_root, path):
        return "source_checkout"
    if "site-packages" in path.parts or "dist-packages" in path.parts:
        return "site_packages"
    return "custom_target"


def _load_subject() -> Any:
    spec = importlib.util.spec_from_file_location("t13_wheel_smoke_subject", SUBJECT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load wheel smoke subject")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _versions_match(name: str, module_version: str, distribution_version: str) -> bool:
    if module_version == distribution_version:
        return True
    if name == "torch":
        return module_version.split("+", 1)[0] == distribution_version.split("+", 1)[0]
    return False


def _select_distribution(name: str, module: Any, origin: Path) -> Any:
    candidates = list(importlib_metadata.distributions(name=name))
    module_version = str(getattr(module, "__version__", ""))
    origin_candidates = []
    for distribution in candidates:
        root = Path(distribution.locate_file("")).expanduser().resolve()
        if _within(origin, root):
            origin_candidates.append(distribution)
    for distribution in origin_candidates:
        if _versions_match(name, module_version, str(distribution.version)):
            return distribution
    if origin_candidates:
        return origin_candidates[0]
    if candidates:
        return candidates[0]
    raise LookupError(f"no distribution metadata for {name}")


def _bootstrap_site_packages() -> None:
    """Add standard installation roots without executing global .pth hooks."""

    candidates = [sysconfig.get_path("purelib"), sysconfig.get_path("platlib")]
    candidates.extend(site.getsitepackages())
    candidates.append(site.getusersitepackages())
    for prefix in {sys.prefix, sys.base_prefix, "/usr/local"}:
        variables = {"base": prefix, "platbase": prefix}
        candidates.append(sysconfig.get_path("purelib", vars=variables))
        candidates.append(sysconfig.get_path("platlib", vars=variables))
    for value in candidates:
        if not value:
            continue
        path = Path(value).expanduser().resolve()
        if path.is_dir() and str(path) not in sys.path:
            sys.path.append(str(path))


def _empty_package_metrics(name: str) -> dict[str, Any]:
    return {
        "version": None,
        "distribution_version": None,
        "origin_class": "other",
        "origin_sha256": None,
        "expected_root_class": "other",
        "distribution_root_class": "other",
        "distribution_file_count": 0,
        "file_list_required": name in {"tensorlbm", "torch"},
        "module_listed_by_distribution": None,
        "direct_url_present": False,
        "direct_url_hash": None,
        "editable_install": False,
        "origin_within_expected_root": False,
        "distribution_root_within_expected_root": False,
        "version_matches": False,
    }


def _probe_package(
    name: str,
    override: Path | None,
    source_root: Path,
) -> tuple[dict[str, Any], Path | None]:
    metrics = _empty_package_metrics(name)
    expected_root = override.expanduser().resolve() if override is not None else None
    try:
        module = __import__(name)
        origin = Path(module.__file__).expanduser().resolve()
        metrics["version"] = str(getattr(module, "__version__", "unknown"))
        metrics["origin_sha256"] = _sha256_file(origin)
        if expected_root is not None:
            metrics["expected_root_class"] = _path_class(expected_root, source_root)
            metrics["origin_class"] = (
                "expected_distribution"
                if _within(origin, expected_root)
                else _path_class(origin, source_root)
            )
            metrics["origin_within_expected_root"] = _within(origin, expected_root)
        else:
            metrics["origin_class"] = _path_class(origin, source_root)
    except Exception:
        return metrics, expected_root

    try:
        distribution = _select_distribution(name, module, origin)
        distribution_root = Path(distribution.locate_file("")).expanduser().resolve()
        if expected_root is None:
            expected_root = distribution_root
            metrics["expected_root_class"] = _path_class(expected_root, source_root)
            metrics["origin_class"] = (
                "expected_distribution"
                if _within(origin, expected_root)
                else _path_class(origin, source_root)
            )
            metrics["origin_within_expected_root"] = _within(origin, expected_root)
        files = list(distribution.files or [])
        listed: bool | None
        if files:
            installed_files = {
                Path(distribution.locate_file(item)).expanduser().resolve()
                for item in files
            }
            listed = origin in installed_files
        else:
            listed = None

        direct_url_present = False
        direct_url_hash = None
        editable_install = False
        raw_direct_url = distribution.read_text("direct_url.json")
        if raw_direct_url:
            direct_url_present = True
            direct_url = json.loads(raw_direct_url)
            url = str(direct_url.get("url", ""))
            direct_url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()
            editable_install = bool(
                direct_url.get("dir_info", {}).get("editable", False)
            )

        metrics.update(
            {
                "version": str(getattr(module, "__version__", distribution.version)),
                "distribution_version": str(distribution.version),
                "distribution_root_class": _path_class(distribution_root, source_root),
                "distribution_file_count": len(files),
                "module_listed_by_distribution": listed,
                "direct_url_present": direct_url_present,
                "direct_url_hash": direct_url_hash,
                "editable_install": editable_install,
                "distribution_root_within_expected_root": _within(
                    distribution_root, expected_root
                ),
                "version_matches": _versions_match(
                    name, metrics["version"], str(distribution.version)
                ),
            }
        )
    except Exception:
        return metrics, expected_root
    return metrics, expected_root

def _package_errors(
    name: str,
    metrics: dict[str, Any],
    smoke_environment: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    if metrics["expected_root_class"] not in {"site_packages", "custom_target"}:
        errors.append("expected root is not an installation root")
    if metrics["origin_class"] != "expected_distribution":
        errors.append("module origin is outside the expected installation root")
    if metrics["distribution_root_class"] == "source_checkout":
        errors.append("distribution metadata comes from the source checkout")
    if not metrics["origin_within_expected_root"]:
        errors.append("module origin failed containment")
    if not metrics["distribution_root_within_expected_root"]:
        errors.append("distribution root failed containment")
    if not metrics["version_matches"]:
        errors.append("module and distribution versions differ")
    if metrics["file_list_required"]:
        if metrics["distribution_file_count"] == 0:
            errors.append("required distribution file list is empty")
        if metrics["module_listed_by_distribution"] is not True:
            errors.append("module is not listed by the distribution")
    if metrics["editable_install"]:
        errors.append("editable installs are not candidate wheels")
    if not _is_sha256(metrics["origin_sha256"]):
        errors.append("module origin hash is missing or malformed")
    if metrics["direct_url_present"] and not _is_sha256(metrics["direct_url_hash"]):
        errors.append("direct URL hash is missing or malformed")

    smoke_key = {
        "tensorlbm": "tensorlbm_version",
        "torch": "torch_version",
        "numpy": "numpy_version",
    }[name]
    smoke_version = smoke_environment.get(smoke_key)
    if smoke_version is not None and smoke_version != metrics["version"]:
        errors.append("provenance version differs from the same-process smoke version")
    return errors


def _entry_shadows(
    entry: Path,
    name: str,
    expected_root: Path | None,
) -> bool:
    if expected_root is None or not (entry / name).is_dir():
        return False
    return not _within(entry, expected_root)


def _probe_environment(
    expected_roots: dict[str, Path],
    threads: int,
) -> dict[str, Any]:
    pythonpath_entries = [
        Path(item).expanduser().resolve()
        for item in os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if item
    ]
    sys_path_entries = [
        Path(item or Path.cwd()).expanduser().resolve() for item in sys.path
    ]
    cwd = Path.cwd().resolve()

    def shadow_count(entries: Sequence[Path]) -> int:
        count = 0
        for index, entry in enumerate(entries):
            shadows = False
            for name in PACKAGE_NAMES:
                expected = expected_roots.get(name)
                if expected is None or not (entry / name).is_dir():
                    continue
                if _within(entry, expected):
                    continue
                expected_indices = [
                    position
                    for position, candidate in enumerate(entries)
                    if _within(candidate, expected) or _within(expected, candidate)
                ]
                if not expected_indices or index < min(expected_indices):
                    shadows = True
                    break
            count += int(shadows)
        return count

    pythonpath_shadow_count = shadow_count(pythonpath_entries)
    sys_path_shadow_count = shadow_count(sys_path_entries)
    cwd_shadow = any(
        _entry_shadows(cwd, name, expected_roots.get(name)) for name in PACKAGE_NAMES
    )
    thread_environment = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "pythonpath_entry_count": len(pythonpath_entries),
        "pythonpath_shadow_count": pythonpath_shadow_count,
        "sys_path_shadow_count": sys_path_shadow_count,
        "cwd_shadow": cwd_shadow,
        "thread_environment": thread_environment,
        "expected_thread_count": threads,
    }


def _environment_errors(metrics: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if metrics["pythonpath_shadow_count"] != 0:
        errors.append("PYTHONPATH contains a shadowing package directory")
    if metrics["sys_path_shadow_count"] != 0:
        errors.append("sys.path contains a shadowing package directory")
    if metrics["cwd_shadow"]:
        errors.append("working directory contains a shadowing package directory")
    expected_threads = str(metrics["expected_thread_count"])
    if any(value != expected_threads for value in metrics["thread_environment"].values()):
        errors.append("thread environment does not match the requested thread count")
    return errors


def _audit_wheel(
    wheel_path: Path,
    expected_root: Path | None,
    expected_version: str | None,
) -> tuple[dict[str, Any], list[str]]:
    metrics: dict[str, Any] = {
        "sha256": None,
        "file_count": 0,
        "runtime_file_count": 0,
        "matched_runtime_files": 0,
        "missing_runtime_files": 0,
        "mismatched_runtime_files": 0,
        "metadata_name": None,
        "metadata_version": None,
    }
    errors: list[str] = []
    try:
        metrics["sha256"] = _sha256_file(wheel_path)
        with ZipFile(wheel_path) as wheel:
            names = wheel.namelist()
            metrics["file_count"] = len(names)
            runtime_names = [
                name
                for name in names
                if (name.startswith("tensorlbm/") or name.startswith("lbm/"))
                and not name.endswith("/")
            ]
            metrics["runtime_file_count"] = len(runtime_names)
            if expected_root is None:
                errors.append("TensorLBM installation root is unavailable")
            else:
                for name in runtime_names:
                    installed = expected_root / name
                    if not installed.is_file():
                        metrics["missing_runtime_files"] += 1
                    elif _sha256_file(installed) != hashlib.sha256(
                        wheel.read(name)
                    ).hexdigest():
                        metrics["mismatched_runtime_files"] += 1
                    else:
                        metrics["matched_runtime_files"] += 1

            metadata_names = [
                name for name in names if name.endswith(".dist-info/METADATA")
            ]
            if len(metadata_names) != 1:
                errors.append("wheel must contain exactly one METADATA file")
            else:
                metadata = Parser().parsestr(
                    wheel.read(metadata_names[0]).decode("utf-8")
                )
                metrics["metadata_name"] = metadata.get("Name")
                metrics["metadata_version"] = metadata.get("Version")
                if str(metrics["metadata_name"]).lower() != "tensorlbm":
                    errors.append("wheel metadata names a different distribution")
                if (
                    expected_version is not None
                    and metrics["metadata_version"] != expected_version
                ):
                    errors.append("wheel metadata version differs from the imported version")
    except (BadZipFile, OSError, UnicodeError, json.JSONDecodeError):
        errors.append("candidate wheel is unreadable or malformed")

    if metrics["runtime_file_count"] == 0:
        errors.append("candidate wheel contains no TensorLBM runtime files")
    if metrics["missing_runtime_files"] != 0:
        errors.append("installed runtime files are missing from the candidate wheel")
    if metrics["mismatched_runtime_files"] != 0:
        errors.append("installed runtime files differ from the candidate wheel")
    if not _is_sha256(metrics["sha256"]):
        errors.append("candidate wheel hash is missing or malformed")
    return metrics, errors


def _smoke_errors(subject: Any, smoke: dict[str, Any]) -> list[str]:
    try:
        subject.validate_report(smoke)
    except Exception as exc:
        return [f"smoke report is invalid: {exc}"]
    if smoke["summary"]["overall"] != "PASS":
        return ["numerical smoke suite did not pass"]
    return []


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


def _summarize(checks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    passed = sum(row["status"] == "PASS" for row in checks)
    failed = sum(row["status"] == "FAIL" for row in checks)
    return {
        "total": len(checks),
        "passed": passed,
        "failed": failed,
        "overall": "PASS" if checks and passed == len(checks) else "FAIL",
    }


def run_gate(
    wheel_path: Path,
    threads: int = 1,
    expected_overrides: dict[str, Path] | None = None,
    source_root: Path = SOURCE_ROOT,
) -> dict[str, Any]:
    if threads < 1:
        raise ValueError("threads must be positive")
    wheel_path = wheel_path.expanduser().resolve()
    source_root = source_root.expanduser().resolve()
    overrides = expected_overrides or {}
    subject = _load_subject()
    subject.SMOKE_THREADS = threads
    started_at = time.time()
    started = time.perf_counter()
    smoke = subject.run_suite()

    packages: dict[str, dict[str, Any]] = {}
    expected_roots: dict[str, Path] = {}
    for name in PACKAGE_NAMES:
        metrics, expected_root = _probe_package(
            name, overrides.get(name), source_root
        )
        packages[name] = metrics
        if expected_root is not None:
            expected_roots[name] = expected_root

    environment = _probe_environment(expected_roots, threads)
    wheel_match, wheel_errors = _audit_wheel(
        wheel_path,
        expected_roots.get("tensorlbm"),
        packages["tensorlbm"]["version"],
    )
    errors_by_check = {
        "environment": _environment_errors(environment),
        **{
            name: _package_errors(name, packages[name], smoke["environment"])
            for name in PACKAGE_NAMES
        },
        "wheel_match": wheel_errors,
        "smoke": _smoke_errors(subject, smoke),
    }
    checks = [
        {
            "name": name,
            "status": "PASS" if not errors_by_check[name] else "FAIL",
            "errors": errors_by_check[name],
        }
        for name in CHECK_NAMES
    ]
    report = {
        "schema_version": SCHEMA_VERSION,
        "suite": SUITE_NAME,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started_at)),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "duration_s": time.perf_counter() - started,
        "execution": {
            "mode": "single_process_child",
            "threads": threads,
            "subject_sha256": _sha256_file(SUBJECT_PATH),
            "gate_sha256": _sha256_file(Path(__file__).resolve()),
            "wheel_sha256": wheel_match["sha256"],
            "wheel_file_count": wheel_match["file_count"],
        },
        "environment": environment,
        "packages": packages,
        "wheel_match": wheel_match,
        "smoke": smoke,
        "checks": checks,
        "summary": _summarize(checks),
    }
    validate_report(report)
    return report


def validate_report(report: dict[str, Any]) -> None:
    _require(isinstance(report, dict), "report must be an object")
    _exact_keys(
        report,
        {
            "schema_version",
            "suite",
            "started_at",
            "finished_at",
            "duration_s",
            "execution",
            "environment",
            "packages",
            "wheel_match",
            "smoke",
            "checks",
            "summary",
        },
        "report",
    )
    _ensure_finite(report, "report")
    _require(report["schema_version"] == SCHEMA_VERSION, "schema_version")
    _require(report["suite"] == SUITE_NAME, "suite")
    for key in ("started_at", "finished_at"):
        _require(isinstance(report[key], str) and report[key], key)
    _require(
        isinstance(report["duration_s"], (int, float)) and report["duration_s"] >= 0.0,
        "duration_s",
    )

    execution = report["execution"]
    _exact_keys(
        execution,
        {
            "mode",
            "threads",
            "subject_sha256",
            "gate_sha256",
            "wheel_sha256",
            "wheel_file_count",
        },
        "execution",
    )
    _require(execution["mode"] == "single_process_child", "execution.mode")
    _require(
        type(execution["threads"]) is int and execution["threads"] >= 1,
        "execution.threads",
    )
    for key in ("subject_sha256", "gate_sha256", "wheel_sha256"):
        _require(_is_sha256(execution[key]), f"execution.{key}")
    _require(
        type(execution["wheel_file_count"]) is int
        and execution["wheel_file_count"] >= 1,
        "execution.wheel_file_count",
    )

    environment = report["environment"]
    _exact_keys(
        environment,
        {
            "python_version",
            "python_implementation",
            "pythonpath_entry_count",
            "pythonpath_shadow_count",
            "sys_path_shadow_count",
            "cwd_shadow",
            "thread_environment",
            "expected_thread_count",
        },
        "environment",
    )
    _require(isinstance(environment["python_version"], str), "python_version")
    _require(
        isinstance(environment["python_implementation"], str),
        "python_implementation",
    )
    for key in (
        "pythonpath_entry_count",
        "pythonpath_shadow_count",
        "sys_path_shadow_count",
        "expected_thread_count",
    ):
        _require(type(environment[key]) is int and environment[key] >= 0, key)
    _require(type(environment["cwd_shadow"]) is bool, "cwd_shadow")
    _exact_keys(
        environment["thread_environment"],
        set(THREAD_VARIABLES),
        "thread_environment",
    )
    _require(
        environment["expected_thread_count"] == execution["threads"],
        "thread count drift",
    )

    _exact_keys(report["packages"], set(PACKAGE_NAMES), "packages")
    package_keys = {
        "version",
        "distribution_version",
        "origin_class",
        "origin_sha256",
        "expected_root_class",
        "distribution_root_class",
        "distribution_file_count",
        "file_list_required",
        "module_listed_by_distribution",
        "direct_url_present",
        "direct_url_hash",
        "editable_install",
        "origin_within_expected_root",
        "distribution_root_within_expected_root",
        "version_matches",
    }
    for name in PACKAGE_NAMES:
        metrics = report["packages"][name]
        _exact_keys(metrics, package_keys, f"packages.{name}")
        _require(
            metrics["version"] is None or isinstance(metrics["version"], str),
            f"packages.{name}.version",
        )
        _require(
            metrics["distribution_version"] is None
            or isinstance(metrics["distribution_version"], str),
            f"packages.{name}.distribution_version",
        )
        _require(
            metrics["origin_class"]
            in {"expected_distribution", "source_checkout", "other_site_packages", "custom_target", "other"},
            f"packages.{name}.origin_class",
        )
        _require(
            metrics["expected_root_class"]
            in {"site_packages", "custom_target", "source_checkout", "other"},
            f"packages.{name}.expected_root_class",
        )
        _require(
            metrics["distribution_root_class"]
            in {"site_packages", "custom_target", "source_checkout", "other"},
            f"packages.{name}.distribution_root_class",
        )
        _require(
            type(metrics["distribution_file_count"]) is int
            and metrics["distribution_file_count"] >= 0,
            f"packages.{name}.distribution_file_count",
        )
        _require(
            type(metrics["file_list_required"]) is bool,
            f"packages.{name}.file_list_required",
        )
        _require(
            metrics["module_listed_by_distribution"] is None
            or type(metrics["module_listed_by_distribution"]) is bool,
            f"packages.{name}.module_listed_by_distribution",
        )
        for key in (
            "direct_url_present",
            "editable_install",
            "origin_within_expected_root",
            "distribution_root_within_expected_root",
            "version_matches",
        ):
            _require(type(metrics[key]) is bool, f"packages.{name}.{key}")
        _require(
            metrics["origin_sha256"] is None or _is_sha256(metrics["origin_sha256"]),
            f"packages.{name}.origin_sha256",
        )
        _require(
            metrics["direct_url_hash"] is None
            or _is_sha256(metrics["direct_url_hash"]),
            f"packages.{name}.direct_url_hash",
        )

    wheel_match = report["wheel_match"]
    _exact_keys(
        wheel_match,
        {
            "sha256",
            "file_count",
            "runtime_file_count",
            "matched_runtime_files",
            "missing_runtime_files",
            "mismatched_runtime_files",
            "metadata_name",
            "metadata_version",
        },
        "wheel_match",
    )
    _require(_is_sha256(wheel_match["sha256"]), "wheel_match.sha256")
    for key in (
        "file_count",
        "runtime_file_count",
        "matched_runtime_files",
        "missing_runtime_files",
        "mismatched_runtime_files",
    ):
        _require(type(wheel_match[key]) is int and wheel_match[key] >= 0, key)
    _require(
        wheel_match["matched_runtime_files"]
        + wheel_match["missing_runtime_files"]
        + wheel_match["mismatched_runtime_files"]
        == wheel_match["runtime_file_count"],
        "wheel runtime accounting",
    )
    _require(
        wheel_match["file_count"] == execution["wheel_file_count"],
        "wheel file count drift",
    )
    _require(
        wheel_match["sha256"] == execution["wheel_sha256"],
        "wheel hash drift",
    )
    for key in ("metadata_name", "metadata_version"):
        _require(
            wheel_match[key] is None or isinstance(wheel_match[key], str),
            f"wheel_match.{key}",
        )

    subject = _load_subject()
    smoke = report["smoke"]
    try:
        subject.validate_report(smoke)
    except Exception as exc:
        raise ValueError(f"smoke report is invalid: {exc}") from exc
    smoke_errors = _smoke_errors(subject, smoke)
    expected_errors = {
        "environment": _environment_errors(environment),
        **{
            name: _package_errors(name, report["packages"][name], smoke["environment"])
            for name in PACKAGE_NAMES
        },
        "wheel_match": [],
        "smoke": smoke_errors,
    }
    if wheel_match["runtime_file_count"] == 0:
        expected_errors["wheel_match"].append(
            "candidate wheel contains no TensorLBM runtime files"
        )
    if wheel_match["missing_runtime_files"] != 0:
        expected_errors["wheel_match"].append(
            "installed runtime files are missing from the candidate wheel"
        )
    if wheel_match["mismatched_runtime_files"] != 0:
        expected_errors["wheel_match"].append(
            "installed runtime files differ from the candidate wheel"
        )
    if str(wheel_match["metadata_name"]).lower() != "tensorlbm":
        expected_errors["wheel_match"].append(
            "wheel metadata names a different distribution"
        )
    if (
        report["packages"]["tensorlbm"]["version"] is not None
        and wheel_match["metadata_version"]
        != report["packages"]["tensorlbm"]["version"]
    ):
        expected_errors["wheel_match"].append(
            "wheel metadata version differs from the imported version"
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
            row["errors"] == expected_errors[expected_name],
            f"check {expected_name} errors drifted",
        )
        _require(
            row["status"] == ("PASS" if not row["errors"] else "FAIL"),
            f"check {expected_name} status drifted",
        )
    _require(report["summary"] == _summarize(checks), "summary")


def _child_command(args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        "-S",
        str(Path(__file__).resolve()),
        "--child",
        "--wheel",
        str(args.wheel),
        "--threads",
        str(args.threads),
    ]
    for name in PACKAGE_NAMES:
        value = getattr(args, f"expected_{name}_root")
        if value is not None:
            command.extend([f"--expected-{name}-root", str(value)])
    return command


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, help="candidate TensorLBM wheel")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", type=Path, help="validate an existing report")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    for name in PACKAGE_NAMES:
        parser.add_argument(f"--expected-{name}-root", type=Path)
    args = parser.parse_args(argv)

    if args.check is not None:
        report = json.loads(args.check.read_text(encoding="utf-8"))
        validate_report(report)
        payload = json.dumps(
            {"ok": True, "overall": report["summary"]["overall"]},
            sort_keys=True,
        )
        sys.stdout.write(payload + "\n")
        return 0

    if args.wheel is None:
        parser.error("--wheel is required")
    if args.threads < 1:
        parser.error("--threads must be positive")
    args.wheel = args.wheel.expanduser().resolve()
    for name in PACKAGE_NAMES:
        value = getattr(args, f"expected_{name}_root")
        if value is not None:
            setattr(args, f"expected_{name}_root", value.expanduser().resolve())

    if args.child:
        _bootstrap_site_packages()
        report = run_gate(
            args.wheel,
            threads=args.threads,
            expected_overrides={
                name: getattr(args, f"expected_{name}_root")
                for name in PACKAGE_NAMES
                if getattr(args, f"expected_{name}_root") is not None
            },
        )
        returncode = 0 if report["summary"]["overall"] == "PASS" else 1
    else:
        environment = os.environ.copy()
        for name in THREAD_VARIABLES:
            environment[name] = str(args.threads)
        completed = subprocess.run(
            _child_command(args),
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if completed.returncode not in {0, 1}:
            sys.stderr.write("wheel isolation child failed\n")
            return 2
        try:
            report = json.loads(completed.stdout)
            validate_report(report)
        except (json.JSONDecodeError, ValueError):
            sys.stderr.write("wheel isolation child returned an invalid report\n")
            return 2
        returncode = completed.returncode

    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(args.output.name + ".tmp")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(args.output)
    sys.stdout.write(payload)
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
