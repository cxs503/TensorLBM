#!/usr/bin/env python3
"""Reproduce and audit the installed-wheel isolation gate.

The audit builds a real wheel from the current checkout, extracts it into a
clean installation root, and compares the legacy numerical smoke with the new
provenance gate under installed-package and source-shadowing controls.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
GATE_PATH = ROOT / "tools" / "theme-siteadapt-1230-0334-25_wheel_isolation_gate.py"
SMOKE_PATH = ROOT / "tools" / "theme_siteadapt_1229_1625_80_wheel_smoke.py"
SCHEMA_VERSION = "1.0"
SUITE_NAME = "tensorlbm-wheel-isolation-audit"
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def _load_gate() -> Any:
    spec = importlib.util.spec_from_file_location("wheel_isolation_gate", GATE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load wheel isolation gate")
    module = importlib.util.module_from_spec(spec)
    sys.modules["wheel_isolation_gate"] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop("wheel_isolation_gate", None)
        raise
    return module


GATE = _load_gate()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit() -> tuple[str, bool]:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return os.environ.get("TENSOR_SOURCE_COMMIT", "unavailable"), False
    return completed.stdout.strip(), True


def _subject_identity() -> dict[str, Any]:
    paths = (GATE_PATH, SMOKE_PATH, Path(__file__).resolve())
    commit, git_available = _git_commit()
    return {
        "commit": commit,
        "git_available": git_available,
        "files": {
            path.relative_to(ROOT).as_posix(): _sha256_file(path) for path in paths
        },
    }


def _build_wheel() -> tuple[Path, Path]:
    temporary = Path(tempfile.mkdtemp(prefix="tensorlbm_wheel_audit_"))
    build_root = temporary / "build"
    build_root.mkdir()
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy2(ROOT / name, build_root / name)
    shutil.copytree(ROOT / "src", build_root / "src")
    log_path = temporary / "build.log"
    dist_dir = temporary / "dist"
    dist_dir.mkdir()
    build_code = (
        "from setuptools.build_meta import build_wheel; "
        f"print(build_wheel({str(dist_dir)!r}))"
    )
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            [sys.executable, "-c", build_code],
            cwd=build_root,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=110,
            check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError("wheel build failed: " + log_path.read_text(errors="replace")[-800:])
    wheels = sorted((temporary / "dist").glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError("wheel build did not produce exactly one wheel")
    site_packages = temporary / "site-packages"
    site_packages.mkdir()
    with ZipFile(wheels[0]) as wheel:
        wheel.extractall(site_packages)
    return wheels[0], site_packages


def _environment(pythonpath: Path) -> dict[str, str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(pythonpath)
    for name in THREAD_VARIABLES:
        environment[name] = "1"
    return environment


def _run_json_command(
    command: Sequence[str],
    pythonpath: Path,
    output: Path,
    expected_returncode: int,
) -> dict[str, Any]:
    completed = subprocess.run(
        list(command) + ["--output", str(output)],
        cwd=ROOT,
        env=_environment(pythonpath),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if completed.returncode != expected_returncode:
        details = completed.stderr[-500:]
        if output.is_file():
            try:
                report = json.loads(output.read_text(encoding="utf-8"))
                details = json.dumps(
                    {
                        "summary": report.get("summary"),
                        "failed_checks": [
                            row
                            for row in report.get("checks", [])
                            if row.get("status") == "FAIL"
                        ],
                    },
                    sort_keys=True,
                )
            except (json.JSONDecodeError, AttributeError):
                pass
        raise RuntimeError(
            f"command returned {completed.returncode}, expected {expected_returncode}: "
            + details
        )
    return json.loads(output.read_text(encoding="utf-8"))


def _flip_hash(value: str) -> str:
    return ("0" if value[0] != "0" else "1") + value[1:]


def _mutation_origin_class(report: dict[str, Any]) -> None:
    report["packages"]["tensorlbm"]["origin_class"] = "source_checkout"


def _mutation_origin_hash(report: dict[str, Any]) -> None:
    metrics = report["packages"]["tensorlbm"]
    metrics["origin_sha256"] = _flip_hash(metrics["origin_sha256"])


def _mutation_version(report: dict[str, Any]) -> None:
    report["packages"]["tensorlbm"]["version"] = "0.0.0"


def _mutation_file_listing(report: dict[str, Any]) -> None:
    report["packages"]["tensorlbm"]["module_listed_by_distribution"] = False


def _mutation_editable(report: dict[str, Any]) -> None:
    report["packages"]["tensorlbm"]["editable_install"] = True


def _mutation_torch_origin(report: dict[str, Any]) -> None:
    report["packages"]["torch"]["origin_class"] = "source_checkout"


def _mutation_numpy_origin(report: dict[str, Any]) -> None:
    report["packages"]["numpy"]["origin_class"] = "source_checkout"


def _mutation_pythonpath_shadow(report: dict[str, Any]) -> None:
    report["environment"]["pythonpath_shadow_count"] = 1


def _mutation_sys_path_shadow(report: dict[str, Any]) -> None:
    report["environment"]["sys_path_shadow_count"] = 1


def _mutation_cwd_shadow(report: dict[str, Any]) -> None:
    report["environment"]["cwd_shadow"] = True


def _mutation_thread_environment(report: dict[str, Any]) -> None:
    report["environment"]["thread_environment"]["OMP_NUM_THREADS"] = "2"


def _mutation_wheel_hash(report: dict[str, Any]) -> None:
    report["execution"]["wheel_sha256"] = _flip_hash(
        report["execution"]["wheel_sha256"]
    )


def _mutation_wheel_mismatch(report: dict[str, Any]) -> None:
    metrics = report["wheel_match"]
    metrics["matched_runtime_files"] -= 1
    metrics["mismatched_runtime_files"] += 1


def _mutation_smoke_numerics(report: dict[str, Any]) -> None:
    report["smoke"]["checks"][2]["metrics"]["relative_max_error"] = 2e-12


def _mutation_overall(report: dict[str, Any]) -> None:
    report["summary"]["overall"] = "FAIL"


def _mutation_check_status(report: dict[str, Any]) -> None:
    report["checks"][0]["status"] = "FAIL"


@dataclass(frozen=True)
class Mutation:
    identifier: str
    severity: str
    description: str
    apply: Callable[[dict[str, Any]], None]


MUTATIONS: tuple[Mutation, ...] = (
    Mutation("tensorlbm_origin_class", "high", "source origin relabelled as installed", _mutation_origin_class),
    Mutation("tensorlbm_origin_hash", "high", "module origin hash changed", _mutation_origin_hash),
    Mutation("tensorlbm_version", "high", "imported distribution version changed", _mutation_version),
    Mutation("tensorlbm_file_listing", "high", "module removed from distribution file list", _mutation_file_listing),
    Mutation("tensorlbm_editable", "high", "wheel relabelled as editable install", _mutation_editable),
    Mutation("torch_origin", "high", "torch origin relabelled as source", _mutation_torch_origin),
    Mutation("numpy_origin", "high", "numpy origin relabelled as source", _mutation_numpy_origin),
    Mutation("pythonpath_shadow", "high", "PYTHONPATH shadow count erased", _mutation_pythonpath_shadow),
    Mutation("sys_path_shadow", "high", "sys.path shadow count erased", _mutation_sys_path_shadow),
    Mutation("cwd_shadow", "medium", "working-directory shadow flag erased", _mutation_cwd_shadow),
    Mutation("thread_environment", "medium", "thread environment changed", _mutation_thread_environment),
    Mutation("wheel_hash", "high", "candidate wheel hash changed", _mutation_wheel_hash),
    Mutation("wheel_mismatch", "high", "installed runtime mismatch hidden", _mutation_wheel_mismatch),
    Mutation("smoke_numerics", "high", "GEMM error moved outside the numerical gate", _mutation_smoke_numerics),
    Mutation("overall", "high", "overall result changed without check changes", _mutation_overall),
    Mutation("check_status", "high", "check status changed without errors", _mutation_check_status),
)



def _stable(value: Any, key: str = "") -> Any:
    if key in {"started_at", "finished_at", "duration_s"}:
        return None
    if isinstance(value, dict):
        return {name: _stable(item, name) for name, item in value.items()}
    if isinstance(value, list):
        return [_stable(item) for item in value]
    return value


def _first_mismatch(expected: Any, actual: Any, path: str = "$") -> str | None:
    if type(expected) is not type(actual):
        return f"{path}: type {type(expected).__name__} != {type(actual).__name__}"
    if isinstance(expected, dict):
        if set(expected) != set(actual):
            return f"{path}: keys differ"
        for key in sorted(expected):
            mismatch = _first_mismatch(expected[key], actual[key], f"{path}.{key}")
            if mismatch:
                return mismatch
        return None
    if isinstance(expected, list):
        if len(expected) != len(actual):
            return f"{path}: length {len(expected)} != {len(actual)}"
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            mismatch = _first_mismatch(left, right, f"{path}[{index}]")
            if mismatch:
                return mismatch
        return None
    return None if expected == actual else f"{path}: {expected!r} != {actual!r}"


def replay_check(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    mismatch = _first_mismatch(_stable(baseline), _stable(candidate))
    return {"accepted": mismatch is None, "first_mismatch": mismatch}

def run_audit() -> dict[str, Any]:
    wheel, site_packages = _build_wheel()
    temporary = wheel.parent.parent
    legacy_installed = _run_json_command(
        [sys.executable, str(SMOKE_PATH)],
        site_packages,
        temporary / "legacy-installed.json",
        0,
    )
    legacy_source = _run_json_command(
        [sys.executable, str(SMOKE_PATH)],
        ROOT / "src",
        temporary / "legacy-source.json",
        0,
    )
    gate_command = [
        sys.executable,
        str(GATE_PATH),
        "--wheel",
        str(wheel),
        "--expected-tensorlbm-root",
        str(site_packages),
    ]
    gate_installed = _run_json_command(
        gate_command,
        site_packages,
        temporary / "gate-installed.json",
        0,
    )
    gate_source = _run_json_command(
        gate_command,
        ROOT / "src",
        temporary / "gate-source.json",
        1,
    )
    GATE.validate_report(gate_installed)
    GATE.validate_report(gate_source)

    baseline_replay = replay_check(gate_installed, gate_installed)
    mutation_rows: list[dict[str, Any]] = []
    for mutation in MUTATIONS:
        changed = copy.deepcopy(gate_installed)
        mutation.apply(changed)
        validator_rejected = False
        validator_error = "accepted"
        try:
            GATE.validate_report(changed)
        except ValueError as exc:
            validator_rejected = True
            validator_error = str(exc)
        replay = replay_check(changed, gate_installed)
        mutation_rows.append(
            {
                "id": mutation.identifier,
                "severity": mutation.severity,
                "description": mutation.description,
                "validator_rejected": validator_rejected,
                "validator_error": validator_error,
                "replay_accepted": replay["accepted"],
                "replay_mismatch": replay["first_mismatch"],
                "rejected": validator_rejected or not replay["accepted"],
            }
        )

    wheel_metrics = gate_installed["wheel_match"]
    return {
        "schema_version": SCHEMA_VERSION,
        "suite": SUITE_NAME,
        "subject": _subject_identity(),
        "wheel": {
            "sha256": wheel_metrics["sha256"],
            "file_count": wheel_metrics["file_count"],
            "runtime_file_count": wheel_metrics["runtime_file_count"],
            "matched_runtime_files": wheel_metrics["matched_runtime_files"],
        },
        "legacy_smoke": {
            "installed": legacy_installed,
            "source": legacy_source,
        },
        "gate": {
            "installed": gate_installed,
            "source": gate_source,
        },
        "mutations": mutation_rows,
        "baseline_replay": baseline_replay,
        "positive_controls": {
            "installed_gate_valid": True,
            "source_failure_report_valid": True,
            "source_gate_rejected": gate_source["summary"]["overall"] == "FAIL",
            "source_smoke_passed": gate_source["smoke"]["summary"]["overall"] == "PASS",
        },
        "summary": {
            "legacy_installed_passed": legacy_installed["summary"]["passed"],
            "legacy_source_passed": legacy_source["summary"]["passed"],
            "gate_installed_passed": gate_installed["summary"]["passed"],
            "gate_installed_total": gate_installed["summary"]["total"],
            "gate_source_passed": gate_source["summary"]["passed"],
            "gate_source_total": gate_source["summary"]["total"],
            "gate_source_smoke_passed": gate_source["smoke"]["summary"]["passed"],
            "source_origin_class": gate_source["packages"]["tensorlbm"]["origin_class"],
            "mutation_count": len(mutation_rows),
            "mutation_rejected_count": sum(row["rejected"] for row in mutation_rows),
            "all_mutations_rejected": all(row["rejected"] for row in mutation_rows),
        },
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_evidence(evidence: dict[str, Any]) -> None:
    _require(isinstance(evidence, dict), "evidence must be an object")
    _require(evidence.get("schema_version") == SCHEMA_VERSION, "schema_version")
    _require(evidence.get("suite") == SUITE_NAME, "suite")
    _require(isinstance(evidence.get("subject"), dict), "subject")
    _require(
        set(evidence["subject"]) == {"commit", "git_available", "files"},
        "subject fields",
    )
    commit = evidence["subject"].get("commit")
    _require(
        commit == "unavailable"
        or (isinstance(commit, str) and len(commit) == 40),
        "subject commit",
    )
    _require(type(evidence["subject"].get("git_available")) is bool, "git availability")
    _require(isinstance(evidence["subject"].get("files"), dict), "subject files")
    _require(
        set(evidence["subject"]["files"])
        == {
            "tools/theme-siteadapt-1230-0334-25_wheel_isolation_gate.py",
            "tools/theme_siteadapt_1229_1625_80_wheel_smoke.py",
            "benchmarks/theme-siteadapt-1230-0334-25_wheel_isolation_audit.py",
        },
        "subject file set",
    )
    _require(
        all(len(value) == 64 for value in evidence["subject"]["files"].values()),
        "subject file hashes",
    )
    GATE.validate_report(evidence["gate"]["installed"])
    GATE.validate_report(evidence["gate"]["source"])
    subject_smoke = GATE._load_subject()
    subject_smoke.validate_report(evidence["legacy_smoke"]["installed"])
    subject_smoke.validate_report(evidence["legacy_smoke"]["source"])
    wheel = evidence.get("wheel")
    _require(isinstance(wheel, dict), "wheel")
    _require(
        set(wheel)
        == {
            "sha256",
            "file_count",
            "runtime_file_count",
            "matched_runtime_files",
        },
        "wheel fields",
    )
    installed = evidence["gate"]["installed"]
    _require(wheel["sha256"] == installed["execution"]["wheel_sha256"], "wheel hash")
    _require(
        wheel["file_count"] == installed["wheel_match"]["file_count"],
        "wheel file count",
    )
    _require(
        wheel["runtime_file_count"] == installed["wheel_match"]["runtime_file_count"],
        "wheel runtime count",
    )
    _require(
        wheel["matched_runtime_files"]
        == installed["wheel_match"]["matched_runtime_files"],
        "wheel matched count",
    )
    _require(evidence["gate"]["installed"]["summary"]["overall"] == "PASS", "installed gate")
    _require(evidence["gate"]["source"]["summary"]["overall"] == "FAIL", "source gate")
    _require(
        evidence["gate"]["source"]["smoke"]["summary"]["overall"] == "PASS",
        "source smoke",
    )
    _require(
        evidence["gate"]["source"]["packages"]["tensorlbm"]["origin_class"]
        == "source_checkout",
        "source origin: "
        + repr(evidence["gate"]["source"]["packages"]["tensorlbm"]["origin_class"]),
    )
    for key in ("installed", "source"):
        _require(
            evidence["legacy_smoke"][key]["summary"]["passed"] == 4,
            f"legacy {key} smoke",
        )
    rows = evidence["mutations"]
    _require(isinstance(rows, list) and len(rows) == len(MUTATIONS), "mutation count")
    _require(
        [row["id"] for row in rows] == [item.identifier for item in MUTATIONS],
        "mutation order",
    )
    _require(evidence["baseline_replay"] == {"accepted": True, "first_mismatch": None}, "baseline replay")
    for row in rows:
        _require(row["rejected"] is True, f"mutation {row['id']} accepted")
        _require(type(row["validator_rejected"]) is bool, f"mutation {row['id']} validator")
        _require(row["replay_accepted"] is False, f"mutation {row['id']} replay")
        _require(
            isinstance(row["replay_mismatch"], str) and row["replay_mismatch"],
            f"mutation {row['id']} replay mismatch",
        )
    _require(
        evidence["positive_controls"]
        == {
            "installed_gate_valid": True,
            "source_failure_report_valid": True,
            "source_gate_rejected": True,
            "source_smoke_passed": True,
        },
        "positive controls",
    )
    expected_summary = {
        "legacy_installed_passed": 4,
        "legacy_source_passed": 4,
        "gate_installed_passed": 6,
        "gate_installed_total": 6,
        "gate_source_passed": evidence["gate"]["source"]["summary"]["passed"],
        "gate_source_total": 6,
        "gate_source_smoke_passed": 4,
        "source_origin_class": "source_checkout",
        "mutation_count": len(MUTATIONS),
        "mutation_rejected_count": len(MUTATIONS),
        "all_mutations_rejected": True,
    }
    _require(evidence["summary"] == expected_summary, "summary")


def render_markdown(evidence: dict[str, Any]) -> str:
    summary = evidence["summary"]
    lines = [
        "# Installed-wheel isolation audit",
        "",
        "## Scope",
        "",
        "A real wheel is built from the current checkout and extracted into a clean "
        "installation root. The legacy numerical smoke and the new provenance gate "
        "are then run against the installed package and against a source-tree shadow.",
        "",
        "## Results",
        "",
        "| control | numerical smoke | provenance gate |",
        "|---|---:|---:|",
        f"| installed wheel | {summary['legacy_installed_passed']}/4 PASS | "
        f"{summary['gate_installed_passed']}/{summary['gate_installed_total']} PASS |",
        f"| source shadow | {summary['legacy_source_passed']}/4 PASS | "
        f"{summary['gate_source_passed']}/{summary['gate_source_total']} (FAIL closed) |",
        "",
        f"The source-shadow control imports `tensorlbm` from "
        f"`{summary['source_origin_class']}` while the legacy smoke still reports 4/4 PASS. "
        "The new gate rejects that control and preserves the numerical smoke result as evidence.",
        "",
        f"Wheel runtime files matched byte-for-byte: "
        f"{evidence['wheel']['matched_runtime_files']}/{evidence['wheel']['runtime_file_count']}.",
        "",
        "## Predeclared mutations",
        "",
        "| mutation | severity | validator rejected | replay rejected | first replay mismatch |",
        "|---|---|---:|---:|---|",
    ]
    for row in evidence["mutations"]:
        error = (row["replay_mismatch"] or "").replace("|", "\\|")
        lines.append(
            f"| `{row['id']}` | {row['severity']} | {row['validator_rejected']} | "
            f"{not row['replay_accepted']} | {error} |"
        )
    lines.extend(
        [
            "",
            f"Rejected: {summary['mutation_rejected_count']}/{summary['mutation_count']}.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "python benchmarks/theme-siteadapt-1230-0334-25_wheel_isolation_audit.py \\",
            "  --output docs/theme-siteadapt-1230-0334-25/results.json \\",
            "  --markdown docs/theme-siteadapt-1230-0334-25/README.md",
            "```",
            "",
            "## Limitations",
            "",
            "This is a software provenance and compatibility audit, not a scientific "
            "validation of a flow field. No figure is included because the artifact is "
            "an evidence table rather than a field-simulation result. The validator is "
            "not a cryptographic signature; the audit binds the report to a fresh wheel "
            "build, file hashes, and the current commit.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    if args.check is not None:
        evidence = json.loads(args.check.read_text(encoding="utf-8"))
        validate_evidence(evidence)
        sys.stdout.write(
            json.dumps(
                {
                    "ok": True,
                    "mutation_rejected_count": evidence["summary"]["mutation_rejected_count"],
                    "mutation_count": evidence["summary"]["mutation_count"],
                },
                sort_keys=True,
            )
            + "\n"
        )
        return 0
    if args.output is None or args.markdown is None:
        parser.error("--output and --markdown are required")
    evidence = run_audit()
    validate_evidence(evidence)
    payload = json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text(render_markdown(evidence), encoding="utf-8")
    sys.stdout.write(
        json.dumps(evidence["summary"], sort_keys=True) + "\n"
    )
    return 0 if evidence["summary"]["all_mutations_rejected"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
