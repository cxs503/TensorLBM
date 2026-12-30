"""Residual audit of the X244 non-regular-file open boundary.

X244 opens the final path before checking its file type.  A FIFO therefore
blocks in ``os.open`` before the ``fstat`` rejection can run.  The X250
reference pre-stats the final component through a directory descriptor and
opens only regular single-link files with ``O_NONBLOCK``.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
TOOL_NAME = "x250_x244_nonregular_audit.py"
X244_TOOL = "tools/suboff_accuracy/x244_x240_toctou_audit.py"
X154_TOOL = "tools/suboff_accuracy/x154_x127_adversarial_audit.py"
X240_TOOL = "tools/suboff_accuracy/x240_x154_filesystem_boundary_audit.py"
AUDIT_JSON = "docs/suboff_accuracy/X250_x244_nonregular_audit.json"
AUDIT_MARKDOWN = "docs/suboff_accuracy/X250_x244_nonregular_audit.md"
SCHEMA = "suboff-accuracy-x250-x244-nonregular-audit/v1"
TIMEOUT_S = 2.0


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load module: {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


X244 = _load_module("_x250_x244_under_test", Path(__file__).with_name("x244_x240_toctou_audit.py"))
X62_MANIFEST = X244.X62_MANIFEST
X07_REPORT = X244.X07_REPORT
X07_MARKDOWN = X244.X07_MARKDOWN
X127_TOOL = X244.X127_TOOL
PINNED_TOOL_SHA256 = X244.PINNED_TOOL_SHA256


def _utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _dump_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _identity(info: os.stat_result) -> list[int]:
    return X244._identity(info)


def _same_identity(left: os.stat_result, right: os.stat_result) -> bool:
    return _identity(left) == _identity(right)


def read_regular_single_link(repo_root: Path, relative: Any) -> dict[str, Any]:
    """Read one regular single-link file without blocking on a FIFO.

    The final component is inspected with ``stat(..., follow_symlinks=False)``
    before any open.  The subsequent no-follow, nonblocking open is verified
    again with ``fstat`` so a replacement between stat and open is rejected.
    """

    if not X244._safe_relative(relative):
        raise ValueError(f"unsafe relative path: {relative!r}")
    root = Path(repo_root).resolve()
    parts = Path(relative).parts
    directory_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in parts[:-1]:
            next_fd = os.open(
                part,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=directory_fd,
            )
            os.close(directory_fd)
            directory_fd = next_fd

        try:
            before_open = os.stat(parts[-1], dir_fd=directory_fd, follow_symlinks=False)
        except OSError as exc:
            raise ValueError(f"path cannot be inspected without following links: {relative}") from exc
        if not stat.S_ISREG(before_open.st_mode):
            raise ValueError(f"path is not a regular file before open: {relative}")
        if before_open.st_nlink != 1:
            raise ValueError(
                f"hard-linked file is not allowed before open: {relative}: nlink={before_open.st_nlink}"
            )

        flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
        file_fd = os.open(parts[-1], flags, dir_fd=directory_fd)
    finally:
        os.close(directory_fd)

    try:
        before = os.fstat(file_fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"path is not a regular file: {relative}")
        if before.st_nlink != 1:
            raise ValueError(f"hard-linked file is not allowed: {relative}: nlink={before.st_nlink}")
        if not _same_identity(before_open, before):
            raise ValueError(f"file changed between stat and open: {relative}")
        with os.fdopen(file_fd, "rb", closefd=False) as handle:
            data = handle.read()
        after = os.fstat(file_fd)
        if not _same_identity(before, after):
            raise ValueError(f"file changed while being read: {relative}")
    finally:
        os.close(file_fd)

    return {
        "data": data,
        "sha256": _sha256_bytes(data),
        "bytes": len(data),
        "identity": _identity(after),
    }


def _snapshot_required(repo_root: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any], list[str], int]:
    errors: list[str] = []
    n_checks = 0
    snapshots: dict[str, dict[str, Any]] = {}
    try:
        manifest_snapshot = read_regular_single_link(repo_root, X62_MANIFEST)
        snapshots[X62_MANIFEST] = manifest_snapshot
        manifest = X244._load_json_strict_bytes(manifest_snapshot["data"])
    except Exception as exc:
        return {}, {}, [f"strict manifest snapshot: {type(exc).__name__}: {exc}"], 1
    n_checks += 1
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
        return {}, manifest, ["manifest.files must be a list"], n_checks

    required = {X62_MANIFEST, X07_REPORT, X07_MARKDOWN, *PINNED_TOOL_SHA256}
    seen_manifest_paths: set[str] = set()
    for entry in manifest["files"]:
        relative = entry.get("path") if isinstance(entry, dict) else None
        if not X244._safe_relative(relative):
            errors.append(f"unsafe manifest path: {relative!r}")
            continue
        if relative in seen_manifest_paths:
            errors.append(f"duplicate manifest path: {relative}")
        seen_manifest_paths.add(relative)
        required.add(relative)
    if errors:
        return {}, manifest, errors, n_checks

    for relative in sorted(required - {X62_MANIFEST}):
        try:
            snapshots[relative] = read_regular_single_link(repo_root, relative)
        except Exception as exc:
            errors.append(f"snapshot {relative}: {type(exc).__name__}: {exc}")
        n_checks += 1
    if errors:
        return snapshots, manifest, errors, n_checks

    for entry in manifest["files"]:
        relative = entry["path"]
        snapshot = snapshots[relative]
        if snapshot["sha256"] != entry.get("sha256"):
            errors.append(f"manifest hash mismatch: {relative}")
        if snapshot["bytes"] != entry.get("bytes"):
            errors.append(f"manifest byte-count mismatch: {relative}")
        n_checks += 1

    for relative, expected in PINNED_TOOL_SHA256.items():
        if snapshots[relative]["sha256"] != expected:
            errors.append(f"executable tool pinned SHA-256 mismatch: {relative}")
        n_checks += 1
    return snapshots, manifest, errors, n_checks


def _call_gate(function: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[dict[str, Any], bool]:
    return X244._call_gate(function, *args, **kwargs)


def validate_strict(
    repo_root: Path,
    *,
    expected_generated_utc: str,
    x154_module: Any,
    x240_module: Any,
) -> dict[str, Any]:
    """Fail closed on non-regular files and persistent snapshot drift."""

    repo_root = Path(repo_root)
    before, _, errors, n_checks = _snapshot_required(repo_root)
    if errors:
        return {"ok": False, "errors": errors, "n_independent_checks": n_checks}

    core, crashed = _call_gate(
        x240_module.validate_strict,
        repo_root,
        expected_generated_utc=expected_generated_utc,
        x154_module=x154_module,
    )
    n_checks += int(core["n_independent_checks"])
    if crashed:
        errors.append("X240 gate raised an exception")
    if not core["ok"]:
        errors.extend(core["errors"])
        return {"ok": False, "errors": errors, "n_independent_checks": n_checks}

    for relative in sorted(before):
        try:
            after = read_regular_single_link(repo_root, relative)
            if after["sha256"] != before[relative]["sha256"]:
                errors.append(f"post-check snapshot hash changed: {relative}")
            if after["identity"] != before[relative]["identity"]:
                errors.append(f"post-check snapshot identity changed: {relative}")
        except Exception as exc:
            errors.append(f"post-check snapshot {relative}: {type(exc).__name__}: {exc}")
        n_checks += 1
    return {"ok": not errors, "errors": errors, "n_independent_checks": n_checks}


INVALID_CASES = [
    {"id": "fifo_manifest", "kind": "fifo", "path": X62_MANIFEST},
    {"id": "fifo_report", "kind": "fifo", "path": X07_REPORT},
    {"id": "fifo_markdown", "kind": "fifo", "path": X07_MARKDOWN},
    {"id": "directory_manifest", "kind": "directory", "path": X62_MANIFEST},
    {"id": "symlink_report", "kind": "symlink", "path": X07_REPORT},
    {"id": "hardlink_markdown", "kind": "hardlink", "path": X07_MARKDOWN},
]

HONEST_CASES = [
    {"id": "own_git_baseline", "mutation": "baseline"},
    {"id": "no_git_null_source_commit", "mutation": "no_git_null"},
    {"id": "nested_no_git_null_source_commit", "mutation": "nested_null"},
    {"id": "canonical_utc_z_timestamp", "mutation": "canonical_z"},
]


def _apply_nonregular_mutation(archive: Path, case: dict[str, str]) -> dict[str, Any]:
    path = archive / case["path"]
    kind = case["kind"]
    if kind == "fifo":
        path.unlink()
        os.mkfifo(path)
    elif kind == "directory":
        path.unlink()
        path.mkdir()
    elif kind == "symlink":
        external = archive.parent / ("external_" + path.name)
        shutil.copy2(path, external)
        path.unlink()
        path.symlink_to(external)
    elif kind == "hardlink":
        external = archive.parent / ("external_" + path.name)
        shutil.copy2(path, external)
        path.unlink()
        os.link(external, path)
    else:
        raise ValueError(f"unknown non-regular mutation: {kind}")

    info = path.lstat()
    return {
        "path": case["path"],
        "kind": kind,
        "is_symlink": stat.S_ISLNK(info.st_mode),
        "is_fifo": stat.S_ISFIFO(info.st_mode),
        "is_directory": stat.S_ISDIR(info.st_mode),
        "is_regular": stat.S_ISREG(info.st_mode),
        "nlink": int(info.st_nlink),
    }


def _sanitize(result: dict[str, Any], *roots: Path) -> dict[str, Any]:
    safe = copy.deepcopy(result)
    for root in roots:
        safe["errors"] = [item.replace(str(root), "<audit-root>") for item in safe.get("errors", [])]
    return safe


def _probe_command(
    source_repo: Path,
    gate: str,
    repo_root: Path,
    expected_generated_utc: str,
) -> list[str]:
    return [
        sys.executable,
        str(Path(__file__).resolve()),
        "probe",
        "--source-repo",
        str(source_repo),
        "--gate",
        gate,
        "--repo",
        str(repo_root),
        "--expected-utc",
        expected_generated_utc,
    ]


def _run_probe(
    source_repo: Path,
    gate: str,
    repo_root: Path,
    expected_generated_utc: str,
) -> dict[str, Any]:
    started = time.monotonic()
    command = _probe_command(source_repo, gate, repo_root, expected_generated_utc)
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_S,
        )
        elapsed = time.monotonic() - started
        try:
            payload = json.loads(completed.stdout)
        except json.JSONDecodeError:
            payload = {
                "ok": False,
                "errors": [f"probe returned non-JSON stdout: {completed.stderr[-500:]}"],
                "n_independent_checks": 0,
            }
        return {
            "status": "returned",
            "rc": completed.returncode,
            "wall_s": elapsed,
            "result": _sanitize(payload, source_repo, repo_root),
        }
    except subprocess.TimeoutExpired:
        return {
            "status": "timeout",
            "rc": None,
            "wall_s": time.monotonic() - started,
            "result": {"ok": False, "errors": ["probe exceeded timeout"], "n_independent_checks": 0},
        }


def _prepare_archive(fixture: Path, x154: Any, x127: Any, manifest: dict[str, Any], *, nested: bool = False):
    return x154._archive(fixture, x127, manifest, nested=nested)


def _evaluate_invalid(
    source_repo: Path,
    fixture: Path,
    x154: Any,
    x127: Any,
    base_manifest: dict[str, Any],
    case: dict[str, str],
) -> dict[str, Any]:
    with _prepare_archive(fixture, x154, x127, base_manifest) as archive:
        shutil.copy2(fixture / X127_TOOL, archive / X127_TOOL)
        manifest, report, _ = x127._prepare_archive(fixture, archive, base_manifest)
        expected = report["generated_utc"]
        metadata = _apply_nonregular_mutation(archive, case)
        x244 = _run_probe(source_repo, "x244", archive, expected)
        x250 = _run_probe(source_repo, "x250", archive, expected)
    return {
        **case,
        "expected_valid": False,
        "metadata": metadata,
        "x244": x244,
        "x250": x250,
        "x244_timeout": x244["status"] == "timeout",
        "x244_rejected": x244["status"] == "returned" and not x244["result"]["ok"],
        "x250_rejected": x250["status"] == "returned" and not x250["result"]["ok"],
        "x250_within_timeout": x250["status"] == "returned" and x250["wall_s"] < TIMEOUT_S,
    }


def _evaluate_honest(
    source_repo: Path,
    fixture: Path,
    x154: Any,
    x127: Any,
    base_manifest: dict[str, Any],
    base_report: dict[str, Any],
    case: dict[str, str],
) -> dict[str, Any]:
    mutation = case["mutation"]
    if mutation == "baseline":
        expected = base_report["generated_utc"]
        x244 = _run_probe(source_repo, "x244", fixture, expected)
        x250 = _run_probe(source_repo, "x250", fixture, expected)
    else:
        nested = mutation == "nested_null"
        with _prepare_archive(fixture, x154, x127, base_manifest, nested=nested) as archive:
            shutil.copy2(fixture / X127_TOOL, archive / X127_TOOL)
            manifest, report, x62 = x127._prepare_archive(fixture, archive, base_manifest)
            expected = report["generated_utc"]
            if mutation == "canonical_z":
                expected = base_report["generated_utc"].replace("+00:00", "Z")
                report["generated_utc"] = expected
                x154._refresh_report(archive, x127, x62, manifest, report)
            x244 = _run_probe(source_repo, "x244", archive, expected)
            x250 = _run_probe(source_repo, "x250", archive, expected)
    return {
        **case,
        "expected_valid": True,
        "x244": x244,
        "x250": x250,
        "x244_accepted": x244["status"] == "returned" and x244["result"]["ok"],
        "x250_accepted": x250["status"] == "returned" and x250["result"]["ok"],
    }


def run_audit(source_repo: Path = ROOT) -> dict[str, Any]:
    started = time.monotonic()
    source_repo = Path(source_repo).resolve()
    x154 = _load_module("_x250_x154_under_test", source_repo / X154_TOOL)
    x240 = _load_module("_x250_x240_under_test", source_repo / X240_TOOL)
    reviewed_hashes = {
        relative: _sha256(source_repo / relative)
        for relative in (X244_TOOL, X154_TOOL, X240_TOOL, X127_TOOL)
    }

    with tempfile.TemporaryDirectory(prefix="x250_fixture_") as temporary:
        fixture = Path(temporary) / "repo"
        fixture.mkdir()
        fixture_meta = x154._materialize_fixture(source_repo, X244.PINNED_X127_COMMIT, fixture)
        x127 = _load_module("_x250_x127_reviewed", fixture / X127_TOOL)
        base_manifest = x154._load_json(fixture / X62_MANIFEST)
        base_report = x154._load_json_strict(fixture / X07_REPORT)

        invalid_results = [
            _evaluate_invalid(source_repo, fixture, x154, x127, base_manifest, case)
            for case in INVALID_CASES
        ]
        honest_results = [
            _evaluate_honest(source_repo, fixture, x154, x127, base_manifest, base_report, case)
            for case in HONEST_CASES
        ]

    n_x244_fifo_timeout = sum(item["x244_timeout"] for item in invalid_results if item["kind"] == "fifo")
    n_x244_other_reject = sum(item["x244_rejected"] for item in invalid_results if item["kind"] != "fifo")
    n_x250_invalid_reject = sum(item["x250_rejected"] for item in invalid_results)
    n_x250_within_timeout = sum(item["x250_within_timeout"] for item in invalid_results)
    n_x244_honest_accept = sum(item["x244_accepted"] for item in honest_results)
    n_x250_honest_accept = sum(item["x250_accepted"] for item in honest_results)
    n_crashes = sum(
        (item["x244"]["status"] == "returned" and item["x244"]["rc"] != 0)
        or (item["x250"]["status"] == "returned" and item["x250"]["rc"] != 0)
        for item in invalid_results + honest_results
    )
    thresholds_passed = (
        len(invalid_results) == 6
        and len(honest_results) == 4
        and n_x244_fifo_timeout == 3
        and n_x244_other_reject == 3
        and n_x250_invalid_reject == 6
        and n_x250_within_timeout == 6
        and n_x244_honest_accept == 4
        and n_x250_honest_accept == 4
        and n_crashes == 0
    )
    return {
        "schema": SCHEMA,
        "generated_utc": _utc(),
        "reviewed_artifacts": reviewed_hashes,
        "fixture": fixture_meta,
        "scope": {
            "n_invalid_cases": len(invalid_results),
            "n_honest_controls": len(honest_results),
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_validation": False,
            "ct_normalization": "not_applicable_no_force_or_resistance_result",
            "threat_model": "Non-regular filesystem objects at required evidence paths; independent subprocess timeout of 2 seconds.",
        },
        "thresholds": {
            "required_invalid_cases": 6,
            "required_honest_controls": 4,
            "required_x244_fifo_timeout": 3,
            "required_x244_other_reject": 3,
            "required_x250_invalid_reject": 6,
            "required_x250_within_timeout": 6,
            "required_x244_honest_accept": 4,
            "required_x250_honest_accept": 4,
            "required_crashes": 0,
            "timeout_s": TIMEOUT_S,
        },
        "results": invalid_results,
        "honest_results": honest_results,
        "summary": {
            "n_invalid_cases": len(invalid_results),
            "n_honest_controls": len(honest_results),
            "n_x244_fifo_timeout": n_x244_fifo_timeout,
            "n_x244_other_reject": n_x244_other_reject,
            "n_x250_invalid_reject": n_x250_invalid_reject,
            "n_x250_within_timeout": n_x250_within_timeout,
            "n_x244_honest_accept": n_x244_honest_accept,
            "n_x250_honest_accept": n_x250_honest_accept,
            "n_crashes": n_crashes,
            "thresholds_passed": thresholds_passed,
            "target_gate_pass": n_x244_fifo_timeout == 0 and n_crashes == 0,
        },
        "resource": {
            "wall_s": time.monotonic() - started,
            "remote_node_hours": 0.0,
            "gpu_jobs": 0,
            "solver_steps": 0,
        },
        "limitations": [
            "The audit and strict reference share one executor and working-tree context; independent review remains pending.",
            "The 2-second timeout demonstrates blocking under the test harness; it is not a proof of infinite blocking for every operating system.",
            "Transient mutate-and-restore races, permissions, retries, rollback, and the full repository suite were not tested.",
            "No solver field, resistance coefficient, stationarity metric, or physical comparison curve is produced by this static filesystem audit.",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X250 — non-regular-file open boundary audit of X244",
        "",
        "## 1 Case and contract",
        "",
        "X244 is a filesystem boundary gate for SUBOFF evidence archives. Its reader promises one regular, single-link file, but opens the final path before `fstat`. The reviewed failure mode is a FIFO at a required evidence path, which can block the validator before it can reject the object.",
        "",
        "## 2 Method",
        "",
        "Six predeclared invalid cases replace the manifest, report, or Markdown with a FIFO, directory, symbolic link, or hard link. Each gate runs in an independent subprocess with a 2-second timeout. Four honest controls cover own-Git, no-Git, nested no-Git, and canonical UTC `Z` archives. X250 pre-stats the final component through a directory descriptor, rejects non-regular or multi-link objects, then opens with `O_NOFOLLOW|O_NONBLOCK` and rechecks `fstat` identity before and after reading.",
        "",
        "## 3 Results",
        "",
        f"- X244 FIFO timeouts: **{summary['n_x244_fifo_timeout']}/3**.",
        f"- X244 other non-regular rejections: **{summary['n_x244_other_reject']}/3**.",
        f"- X250 invalid rejections: **{summary['n_x250_invalid_reject']}/6**; within timeout: **{summary['n_x250_within_timeout']}/6**.",
        f"- Honest accepts — X244: **{summary['n_x244_honest_accept']}/4**; X250: **{summary['n_x250_honest_accept']}/4**.",
        f"- Crashes: **{summary['n_crashes']}**; audit thresholds passed: **{summary['thresholds_passed']}**; target gate pass: **{summary['target_gate_pass']}**.",
        "",
        "| case | kind | X244 status | X244 ok | X250 status | X250 ok | X250 wall_s |",
        "|---|---|---|---:|---|---:|---:|",
    ]
    for item in payload["results"]:
        lines.append(
            f"| {item['id']} | {item['kind']} | {item['x244']['status']} | {item['x244']['result']['ok']} "
            f"| {item['x250']['status']} | {item['x250']['result']['ok']} | {item['x250']['wall_s']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## 4 Severity-ranked findings",
            "",
            "- **F1 high — FIFO blocks before file-type rejection.** X244 calls `os.open` without `O_NONBLOCK` and checks `fstat` only afterward. All three required-path FIFO cases exceeded the 2-second timeout.",
            "- **F2 medium — the reader contract is not enforced at open time.** Directory, symlink, and hard-link controls were rejected, but only after or instead of an open; the implementation does not establish the promised regular-file boundary before the potentially blocking operation.",
            "- **F3 informational — X250 closes the tested boundary.** Pre-stat plus no-follow nonblocking open rejected all six invalid objects quickly and accepted all four honest controls.",
            "",
            "## 5 Error criterion",
            "",
            "No C_T experimental baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are exact timeout/rejection counts, four honest accepts, zero crashes, and all X250 invalid cases returning within 2 seconds.",
            "",
            "## 6 Checks performed and not run",
            "",
            "- Performed: pinned-artifact fixture construction; three FIFO cases; directory, symlink, and hard-link controls; independent subprocess timeouts; four honest controls; pre-stat/no-follow/nonblocking reader checks.",
            "- Not run: full repository suite, second executor/model, solver steps, remote jobs, GPU, C_T, stationarity, grid convergence, permissions, transient mutate-and-restore races, retries, and rollback.",
            "",
            "## 7 Independence and overstated claims",
            "",
            "- The audit and reference implementation share one executor and working-tree context; independent review remains pending.",
            "- A timeout under this harness demonstrates the blocking path; it is not a formal proof of infinite blocking on every platform.",
            "- X250 addresses the tested non-regular-file boundary. It does not claim to detect an adversary that restores every byte and inode before the post-check.",
            "- This is a static evidence-gate audit; no physical field cloud or solver comparison curve exists.",
            "",
            "## 8 Reproduction and disposition",
            "",
            "```bash",
            "python3 tools/suboff_accuracy/x250_x244_nonregular_audit.py audit",
            "python3 tools/suboff_accuracy/x250_x244_nonregular_audit.py check",
            "PYTHONPATH=$PWD pytest -q tools/suboff_accuracy/x250_test_x244_nonregular_audit.py",
            "```",
            "",
            "X244 as a fail-closed filesystem boundary for non-regular files: **request changes**. X250 strict reference and evidence: **pending independent review**.",
        ]
    )
    return "\n".join(lines)


def _run_probe_child(args: argparse.Namespace) -> int:
    source_repo = Path(args.source_repo).resolve()
    repo_root = Path(args.repo).resolve()
    x154 = _load_module("_x250_probe_x154", source_repo / X154_TOOL)
    x240 = _load_module("_x250_probe_x240", source_repo / X240_TOOL)
    if args.gate == "x244":
        result = X244.validate_strict(
            repo_root,
            expected_generated_utc=args.expected_utc,
            x154_module=x154,
            x240_module=x240,
        )
    elif args.gate == "x250":
        result = validate_strict(
            repo_root,
            expected_generated_utc=args.expected_utc,
            x154_module=x154,
            x240_module=x240,
        )
    else:
        raise ValueError(f"unknown gate: {args.gate}")
    print(_dump_json(result), end="")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "check"):
        subparser = subparsers.add_parser(name)
        subparser.add_argument("--source-repo", type=Path, default=ROOT)
        if name == "audit":
            subparser.add_argument("--output", type=Path)
            subparser.add_argument("--markdown", type=Path)
    probe = subparsers.add_parser("probe")
    probe.add_argument("--source-repo", type=Path, required=True)
    probe.add_argument("--gate", choices=("x244", "x250"), required=True)
    probe.add_argument("--repo", type=Path, required=True)
    probe.add_argument("--expected-utc", required=True)
    args = parser.parse_args(argv)

    if args.command == "probe":
        return _run_probe_child(args)

    payload = run_audit(args.source_repo)
    if args.command == "check":
        print(_dump_json(payload["summary"]), end="")
        return 1 if not payload["summary"]["thresholds_passed"] else 0

    output = args.output or args.source_repo / AUDIT_JSON
    markdown = args.markdown or args.source_repo / AUDIT_MARKDOWN
    output.parent.mkdir(parents=True, exist_ok=True)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_dump_json(payload), encoding="utf-8")
    markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(
        "X250 audit: "
        f"X244 FIFO timeout={payload['summary']['n_x244_fifo_timeout']}/3, "
        f"X250 invalid-reject={payload['summary']['n_x250_invalid_reject']}/6, "
        f"honest-accept={payload['summary']['n_x250_honest_accept']}/4, "
        f"pass={payload['summary']['thresholds_passed']}"
    )
    return 0 if payload["summary"]["thresholds_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
