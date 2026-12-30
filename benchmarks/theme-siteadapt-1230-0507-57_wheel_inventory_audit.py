#!/usr/bin/env python3
"""Reproduce and harden installed-wheel runtime inventory omissions.

The audit builds a real wheel, extracts it into clean roots, and runs both the
companion provenance gate and the strict reverse-inventory gate against one
positive control, one source-shadow control, and ten predeclared mutations.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
BASE_GATE_PATH = ROOT / "tools" / "theme-siteadapt-1230-0334-25_wheel_isolation_gate.py"
STRICT_GATE_PATH = ROOT / "tools" / "theme-siteadapt-1230-0507-57_wheel_inventory_gate.py"
SMOKE_PATH = ROOT / "tools" / "theme_siteadapt_1229_1625_80_wheel_smoke.py"
SCHEMA_VERSION = "1.0"
SUITE_NAME = "tensorlbm-wheel-runtime-inventory-audit"
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
DECLARED_FALSE_ACCEPTS = (
    "extra_python_module",
    "extra_package_data",
    "extra_legacy_pyc",
    "expected_file_symlink",
)


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


STRICT = _load_module("wheel_inventory_audit_strict_gate", STRICT_GATE_PATH)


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
    commit, git_available = _git_commit()
    paths = (BASE_GATE_PATH, STRICT_GATE_PATH, SMOKE_PATH, Path(__file__).resolve())
    return {
        "commit": commit,
        "git_available": git_available,
        "files": {
            path.relative_to(ROOT).as_posix(): _sha256_file(path) for path in paths
        },
    }


def _build_wheel() -> tuple[Path, Path]:
    temporary = Path(tempfile.mkdtemp(prefix="tensorlbm_inventory_audit_"))
    build_root = temporary / "build"
    build_root.mkdir()
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy2(ROOT / name, build_root / name)
    shutil.copytree(ROOT / "src", build_root / "src")
    dist_dir = temporary / "dist"
    dist_dir.mkdir()
    log_path = temporary / "build.log"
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
    wheels = sorted(dist_dir.glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError("wheel build did not produce exactly one wheel")
    site_packages = temporary / "site-packages"
    site_packages.mkdir()
    with ZipFile(wheels[0]) as wheel:
        wheel.extractall(site_packages)
    return wheels[0], site_packages


def _copy_root(source: Path, destination: Path) -> Path:
    shutil.copytree(source, destination)
    return destination


def _environment(pythonpath: Path) -> dict[str, str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(pythonpath)
    for name in THREAD_VARIABLES:
        environment[name] = "1"
    return environment


def _run_gate(
    gate_path: Path,
    wheel_path: Path,
    root: Path,
    pythonpath: Path,
) -> dict[str, Any]:
    command = [
        sys.executable,
        str(gate_path),
        "--wheel",
        str(wheel_path),
        "--expected-tensorlbm-root",
        str(root),
        "--threads",
        "1",
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=_environment(pythonpath),
        capture_output=True,
        text=True,
        timeout=170,
        check=False,
    )
    result: dict[str, Any] = {
        "returncode": completed.returncode,
        "stderr": completed.stderr.strip()[-500:],
        "report": None,
    }
    if completed.stdout:
        try:
            result["report"] = json.loads(completed.stdout)
        except json.JSONDecodeError:
            result["stderr"] = "malformed JSON report"
    return result


def _summary(result: dict[str, Any]) -> dict[str, Any]:
    report = result["report"]
    if report is None:
        return {"returncode": result["returncode"], "overall": "NO_REPORT"}
    return {
        "returncode": result["returncode"],
        "overall": report["summary"]["overall"],
        "summary": report["summary"],
        "checks": [
            {"name": row["name"], "status": row["status"], "errors": row["errors"]}
            for row in report["checks"]
        ],
    }


def _extra_python(root: Path, wheel: Path) -> None:
    (root / "tensorlbm" / "_inventory_extra.py").write_text("VALUE = 137\n", encoding="utf-8")


def _extra_data(root: Path, wheel: Path) -> None:
    (root / "tensorlbm" / "_inventory_extra.json").write_text(
        '{"probe": 137}\n', encoding="utf-8"
    )


def _extra_pyc(root: Path, wheel: Path) -> None:
    (root / "tensorlbm" / "_inventory_extra.pyc").write_bytes(b"\x00\x01extra-bytecode")


def _expected_symlink(root: Path, wheel: Path) -> None:
    target = root / "tensorlbm" / "ice_properties.json"
    external = root.parent / "ice_properties.copy"
    shutil.copy2(target, external)
    target.unlink()
    target.symlink_to(external)


def _missing_file(root: Path, wheel: Path) -> None:
    (root / "tensorlbm" / "ice_properties.json").unlink()


def _modified_file(root: Path, wheel: Path) -> None:
    path = root / "tensorlbm" / "ice_properties.json"
    path.write_bytes(path.read_bytes() + b"\n")


def _rewrite_wheel(wheel: Path, transform: Callable[[list[tuple[str, bytes, int]]], None]) -> Path:
    entries: list[tuple[str, bytes, int]] = []
    with ZipFile(wheel) as source:
        for info in source.infolist():
            entries.append((info.filename, source.read(info.filename), info.external_attr))
    transform(entries)
    changed = wheel.with_name(wheel.stem + "-mutated.whl")
    with ZipFile(changed, "w", compression=ZIP_DEFLATED) as target:
        for name, data, external_attr in entries:
            info = ZipInfo(name)
            info.external_attr = external_attr
            info.compress_type = ZIP_DEFLATED
            target.writestr(info, data)
    return changed


def _path_traversal(root: Path, wheel: Path) -> Path:
    def transform(entries: list[tuple[str, bytes, int]]) -> None:
        entries.append(("tensorlbm/../../inventory_escape.py", b"ESCAPE = True\n", 0))

    return _rewrite_wheel(wheel, transform)


def _duplicate_member(root: Path, wheel: Path) -> Path:
    def transform(entries: list[tuple[str, bytes, int]]) -> None:
        for name, data, external_attr in list(entries):
            if name == "tensorlbm/ice_properties.json":
                entries.append((name, data, external_attr))
                break

    return _rewrite_wheel(wheel, transform)


def _wheel_symlink(root: Path, wheel: Path) -> Path:
    def transform(entries: list[tuple[str, bytes, int]]) -> None:
        mode = stat.S_IFLNK | 0o777
        entries.append(("tensorlbm/_inventory_link.py", b"ice_properties.json", mode << 16))

    return _rewrite_wheel(wheel, transform)


def _extra_symlink_directory(root: Path, wheel: Path) -> None:
    external = root.parent / "inventory_external"
    external.mkdir()
    (external / "payload.py").write_text("VALUE = 137\n", encoding="utf-8")
    (root / "tensorlbm" / "_inventory_extra_link").symlink_to(external, target_is_directory=True)


@dataclass(frozen=True)
class Mutation:
    identifier: str
    severity: str
    description: str
    apply: Callable[[Path, Path], Path | None]
    original_accept: bool


MUTATIONS = (
    Mutation(
        "extra_python_module",
        "high",
        "add an unlisted Python module to the installed package",
        _extra_python,
        True,
    ),
    Mutation(
        "extra_package_data",
        "high",
        "add unlisted package data to the installed package",
        _extra_data,
        True,
    ),
    Mutation(
        "extra_legacy_pyc",
        "high",
        "add unlisted legacy bytecode outside __pycache__",
        _extra_pyc,
        True,
    ),
    Mutation(
        "expected_file_symlink",
        "high",
        "replace an expected runtime file with a same-content symlink",
        _expected_symlink,
        True,
    ),
    Mutation(
        "missing_runtime_file",
        "high",
        "remove a runtime file listed by the wheel",
        _missing_file,
        False,
    ),
    Mutation(
        "modified_runtime_file",
        "high",
        "change a runtime file listed by the wheel",
        _modified_file,
        False,
    ),
    Mutation(
        "wheel_path_traversal",
        "critical",
        "add a wheel member containing a parent-directory traversal",
        _path_traversal,
        False,
    ),
    Mutation(
        "duplicate_wheel_member",
        "high",
        "duplicate a runtime member in the wheel central directory",
        _duplicate_member,
        True,
    ),
    Mutation(
        "wheel_symlink_member",
        "high",
        "add a symlink member to the wheel runtime tree",
        _wheel_symlink,
        False,
    ),
    Mutation(
        "extra_symlink_directory",
        "high",
        "add an unlisted symlink directory to the installed package",
        _extra_symlink_directory,
        True,
    ),
)


def _mutation_arm(
    mutation: Mutation,
    clean_root: Path,
    clean_wheel: Path,
    workspace: Path,
) -> dict[str, Any]:
    root = _copy_root(clean_root, workspace / mutation.identifier)
    arm_wheel = workspace / f"{mutation.identifier}.whl"
    shutil.copy2(clean_wheel, arm_wheel)
    changed_wheel = mutation.apply(root, arm_wheel) or arm_wheel
    original = _run_gate(BASE_GATE_PATH, changed_wheel, root, root)
    strict = _run_gate(STRICT_GATE_PATH, changed_wheel, root, root)
    if strict["report"] is not None:
        STRICT.validate_report(strict["report"])
    original_summary = _summary(original)
    strict_summary = _summary(strict)
    return {
        "id": mutation.identifier,
        "severity": mutation.severity,
        "description": mutation.description,
        "wheel_sha256": _sha256_file(changed_wheel),
        "original": original_summary,
        "strict": strict_summary,
        "strict_report": strict["report"],
        "original_false_accept": original_summary["overall"] == "PASS",
        "strict_rejected": strict_summary["overall"] == "FAIL",
        "matches_predeclaration": original_summary["overall"]
        == ("PASS" if mutation.original_accept else "FAIL"),
    }


def run_audit(workers: int = 2) -> dict[str, Any]:
    clean_wheel, clean_root = _build_wheel()
    workspace = clean_root.parent / "arms"
    workspace.mkdir()
    clean_original = _run_gate(BASE_GATE_PATH, clean_wheel, clean_root, clean_root)
    clean_strict = _run_gate(STRICT_GATE_PATH, clean_wheel, clean_root, clean_root)
    source_original = _run_gate(BASE_GATE_PATH, clean_wheel, clean_root, ROOT / "src")
    source_strict = _run_gate(STRICT_GATE_PATH, clean_wheel, clean_root, ROOT / "src")
    for result in (clean_original, clean_strict, source_original, source_strict):
        if result["report"] is not None:
            if result is clean_strict or result is source_strict:
                STRICT.validate_report(result["report"])
    if workers < 1:
        raise ValueError("workers must be positive")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        mutations = list(
            executor.map(
                lambda mutation: _mutation_arm(
                    mutation, clean_root, clean_wheel, workspace
                ),
                MUTATIONS,
            )
        )
    false_accepts = [
        row["id"] for row in mutations if row["id"] in DECLARED_FALSE_ACCEPTS
        and row["original_false_accept"]
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "suite": SUITE_NAME,
        "subject": _subject_identity(),
        "controls": {
            "clean": {
                "wheel_sha256": _sha256_file(clean_wheel),
                "original": _summary(clean_original),
                "strict": _summary(clean_strict),
                "strict_report": clean_strict["report"],
            },
            "source_shadow": {
                "original": _summary(source_original),
                "strict": _summary(source_strict),
                "strict_report": source_strict["report"],
            },
        },
        "mutations": mutations,
        "summary": {
            "mutation_count": len(mutations),
            "strict_rejected_count": sum(row["strict_rejected"] for row in mutations),
            "predeclaration_match_count": sum(
                row["matches_predeclaration"] for row in mutations
            ),
            "declared_false_accept_count": len(DECLARED_FALSE_ACCEPTS),
            "declared_false_accept_reproduced_count": len(false_accepts),
            "declared_false_accepts_reproduced": false_accepts,
            "clean_original_overall": _summary(clean_original)["overall"],
            "clean_strict_overall": _summary(clean_strict)["overall"],
            "source_original_overall": _summary(source_original)["overall"],
            "source_strict_overall": _summary(source_strict)["overall"],
        },
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_evidence(evidence: dict[str, Any]) -> None:
    _require(isinstance(evidence, dict), "evidence must be an object")
    _exact_keys(evidence, {"schema_version", "suite", "subject", "controls", "mutations", "summary"}, "evidence")
    _require(evidence["schema_version"] == SCHEMA_VERSION, "schema version")
    _require(evidence["suite"] == SUITE_NAME, "suite")
    subject = evidence["subject"]
    _exact_keys(subject, {"commit", "git_available", "files"}, "subject")
    _require(type(subject["git_available"]) is bool, "subject.git_available")
    _require(
        subject["commit"] == "unavailable" or len(subject["commit"]) == 40,
        "subject.commit",
    )
    _require(
        set(subject["files"])
        == {
            "tools/theme-siteadapt-1230-0334-25_wheel_isolation_gate.py",
            "tools/theme-siteadapt-1230-0507-57_wheel_inventory_gate.py",
            "tools/theme_siteadapt_1229_1625_80_wheel_smoke.py",
            "benchmarks/theme-siteadapt-1230-0507-57_wheel_inventory_audit.py",
        },
        "subject.files",
    )
    _require(all(len(value) == 64 for value in subject["files"].values()), "subject hashes")

    controls = evidence["controls"]
    _exact_keys(controls, {"clean", "source_shadow"}, "controls")
    _require(controls["clean"]["original"]["overall"] == "PASS", "clean original")
    _require(controls["clean"]["strict"]["overall"] == "PASS", "clean strict")
    _require(controls["source_shadow"]["original"]["overall"] == "FAIL", "source original")
    _require(controls["source_shadow"]["strict"]["overall"] == "FAIL", "source strict")
    STRICT.validate_report(controls["clean"]["strict_report"])
    STRICT.validate_report(controls["source_shadow"]["strict_report"])
    strict_hash = subject["files"][
        "tools/theme-siteadapt-1230-0507-57_wheel_inventory_gate.py"
    ]
    base_hash = subject["files"][
        "tools/theme-siteadapt-1230-0334-25_wheel_isolation_gate.py"
    ]
    smoke_hash = subject["files"][
        "tools/theme_siteadapt_1229_1625_80_wheel_smoke.py"
    ]
    _require(
        controls["clean"]["wheel_sha256"]
        == controls["clean"]["strict_report"]["execution"]["wheel_sha256"],
        "clean wheel hash",
    )
    for report in (
        controls["clean"]["strict_report"],
        controls["source_shadow"]["strict_report"],
    ):
        _require(report["execution"]["strict_gate_sha256"] == strict_hash, "strict gate identity")
        _require(report["execution"]["base_gate_sha256"] == base_hash, "base gate identity")
        _require(report["execution"]["smoke_sha256"] == smoke_hash, "smoke identity")

    rows = evidence["mutations"]
    _require(isinstance(rows, list) and len(rows) == len(MUTATIONS), "mutation count")
    _require([row["id"] for row in rows] == [item.identifier for item in MUTATIONS], "mutation order")
    for row, mutation in zip(rows, MUTATIONS, strict=True):
        _exact_keys(
            row,
            {
                "id", "severity", "description", "wheel_sha256", "original", "strict",
                "strict_report", "original_false_accept", "strict_rejected",
                "matches_predeclaration",
            },
            f"mutation {row['id']}",
        )
        _require(row["severity"] == mutation.severity, f"mutation {row['id']} severity")
        _require(row["description"] == mutation.description, f"mutation {row['id']} description")
        _require(len(row["wheel_sha256"]) == 64, f"mutation {row['id']} wheel hash")
        _require(row["strict_rejected"] is True, f"mutation {row['id']} accepted")
        _require(row["matches_predeclaration"] is True, f"mutation {row['id']} predeclaration")
        _require(type(row["original_false_accept"]) is bool, f"mutation {row['id']} original")
        STRICT.validate_report(row["strict_report"])
        _require(
            row["wheel_sha256"] == row["strict_report"]["execution"]["wheel_sha256"],
            f"mutation {row['id']} wheel hash",
        )
        _require(
            row["strict_report"]["execution"]["strict_gate_sha256"] == strict_hash,
            f"mutation {row['id']} strict gate identity",
        )
        _require(
            row["strict_report"]["execution"]["base_gate_sha256"] == base_hash,
            f"mutation {row['id']} base gate identity",
        )
        _require(
            row["strict_report"]["execution"]["smoke_sha256"] == smoke_hash,
            f"mutation {row['id']} smoke identity",
        )

    expected_summary = {
        "mutation_count": len(MUTATIONS),
        "strict_rejected_count": len(MUTATIONS),
        "predeclaration_match_count": len(MUTATIONS),
        "declared_false_accept_count": len(DECLARED_FALSE_ACCEPTS),
        "declared_false_accept_reproduced_count": len(DECLARED_FALSE_ACCEPTS),
        "declared_false_accepts_reproduced": list(DECLARED_FALSE_ACCEPTS),
        "clean_original_overall": "PASS",
        "clean_strict_overall": "PASS",
        "source_original_overall": "FAIL",
        "source_strict_overall": "FAIL",
    }
    _require(evidence["summary"] == expected_summary, "summary")


def _exact_keys(value: dict[str, Any], expected: set[str], label: str) -> None:
    _require(isinstance(value, dict), f"{label} must be an object")
    _require(set(value) == expected, f"{label} fields")


def render_markdown(evidence: dict[str, Any]) -> str:
    summary = evidence["summary"]
    lines = [
        "# Installed-wheel runtime inventory audit",
        "",
        "## Scope",
        "",
        "A real wheel is built from the current checkout and extracted into clean "
        "installation roots. The companion provenance gate is compared with a strict "
        "reverse-inventory gate under clean, source-shadow, and ten predeclared "
        "artifact mutations.",
        "",
        "## Controls",
        "",
        "| control | companion gate | strict gate |",
        "|---|---:|---:|",
        f"| clean wheel | {summary['clean_original_overall']} | {summary['clean_strict_overall']} |",
        f"| source shadow | {summary['source_original_overall']} | {summary['source_strict_overall']} |",
        "",
        "## Predeclared mutations",
        "",
        "| mutation | severity | companion result | strict result | predeclaration matched |",
        "|---|---|---:|---:|---:|",
    ]
    for row in evidence["mutations"]:
        lines.append(
            f"| `{row['id']}` | {row['severity']} | {row['original']['overall']} | "
            f"{row['strict']['overall']} | {row['matches_predeclaration']} |"
        )
    lines.extend(
        [
            "",
            f"Declared companion false accepts reproduced: "
            f"{summary['declared_false_accept_reproduced_count']}/"
            f"{summary['declared_false_accept_count']}.",
            "",
            f"Strict rejections: {summary['strict_rejected_count']}/{summary['mutation_count']}.",
            "",
            "## Interpretation",
            "",
            "The companion gate compares only files listed by the wheel. It therefore "
            "accepts extra Python modules, package data, legacy bytecode, and same-content "
            "symlinks when all listed files still match. The strict gate adds the reverse "
            "comparison and rejects those cases while preserving the clean-wheel control.",
            "",
            "This is a software provenance audit, not a scientific flow-field validation. "
            "No figure is included because the artifact is an evidence table rather than "
            "a field-simulation result. Engineering acceptance remains pending independent "
            "verification.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "python benchmarks/theme-siteadapt-1230-0507-57_wheel_inventory_audit.py \\",
            "  --output docs/theme-siteadapt-1230-0507-57/results.json \\",
            "  --markdown docs/theme-siteadapt-1230-0507-57/README.md",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    if args.check is not None:
        evidence = json.loads(args.check.read_text(encoding="utf-8"))
        validate_evidence(evidence)
        sys.stdout.write(
            json.dumps(
                {
                    "ok": True,
                    "mutation_count": evidence["summary"]["mutation_count"],
                    "strict_rejected_count": evidence["summary"]["strict_rejected_count"],
                },
                sort_keys=True,
            )
            + "\n"
        )
        return 0
    if args.output is None or args.markdown is None:
        parser.error("--output and --markdown are required")
    evidence = run_audit(workers=args.workers)
    validate_evidence(evidence)
    payload = json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text(render_markdown(evidence), encoding="utf-8")
    sys.stdout.write(json.dumps(evidence["summary"], sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
