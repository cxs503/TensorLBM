"""Single-link, no-follow snapshot gate for T14 retest evidence.

The residual T14 gate validates JSON semantics, but its file entry point hashes
one read and parses a second read of the path.  This wrapper binds the SHA-256
and the parsed document to the same open file description, rejects symbolic
links in every path component, and requires a regular file with one link.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import stat
from pathlib import Path
from typing import Any

SCHEMA = "siteadapt-t14-snapshot-gate/1"
TASK_KEY = "theme-siteadapt-1230-1929-02"
ROOT = Path(__file__).resolve().parents[1]
RESIDUAL_TOOL = ROOT / "tools" / "theme-siteadapt-1230-1806-44_t14_residual_gate.py"


def _load_residual() -> Any:
    spec = importlib.util.spec_from_file_location("t14_snapshot_residual_gate", RESIDUAL_TOOL)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load T14 residual gate")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RESIDUAL = _load_residual()


class SnapshotError(ValueError):
    """A source path violated the snapshot boundary contract."""

    def __init__(self, code: str, message: str, snapshot: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.snapshot = snapshot or {}


def _finding(code: str, path: str, message: str) -> dict[str, str]:
    return {"severity": "ERROR", "code": code, "path": path, "message": message}


def _identity(info: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
        info.st_nlink,
    )


def _snapshot_record(info: os.stat_result, digest: str | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "device": info.st_dev,
        "inode": info.st_ino,
        "mode": stat.S_IMODE(info.st_mode),
        "n_link": info.st_nlink,
        "size": info.st_size,
        "mtime_ns": info.st_mtime_ns,
        "ctime_ns": info.st_ctime_ns,
    }
    if digest is not None:
        record["sha256"] = digest
    return record


def _open_snapshot(path: str | Path) -> tuple[int, int, str, os.stat_result]:
    """Open a regular single-link file without following any path symlink."""
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:
        raise SnapshotError("unsupported_snapshot_open", "O_NOFOLLOW is required for snapshot validation")
    directory = getattr(os, "O_DIRECTORY", None)
    if directory is None:
        raise SnapshotError("unsupported_snapshot_open", "O_DIRECTORY is required for snapshot validation")

    absolute = Path(os.path.abspath(os.fspath(path)))
    parts = absolute.parts
    if not parts:
        raise SnapshotError("invalid_source_path", "source path is empty")

    dir_fd: int | None = None
    file_fd: int | None = None
    try:
        dir_fd = os.open(parts[0], os.O_RDONLY | directory | nofollow)
        for component in parts[1:-1]:
            info = os.stat(component, dir_fd=dir_fd, follow_symlinks=False)
            if stat.S_ISLNK(info.st_mode):
                raise SnapshotError("source_symlink", f"symbolic link in source path: {component}")
            if not stat.S_ISDIR(info.st_mode):
                raise SnapshotError("source_not_directory", f"source path component is not a directory: {component}")
            next_fd = os.open(component, os.O_RDONLY | directory | nofollow, dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = next_fd

        name = parts[-1]
        before = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        if stat.S_ISLNK(before.st_mode):
            raise SnapshotError("source_symlink", "source path must not be a symbolic link")
        if not stat.S_ISREG(before.st_mode):
            raise SnapshotError(
                "source_not_regular",
                "source path must refer to a regular file",
                _snapshot_record(before),
            )
        if before.st_nlink != 1:
            raise SnapshotError(
                "source_hardlinked",
                "source file must have exactly one hard link",
                _snapshot_record(before),
            )
        file_fd = os.open(name, os.O_RDONLY | nofollow, dir_fd=dir_fd)
        opened = os.fstat(file_fd)
        if _identity(opened) != _identity(before):
            raise SnapshotError("source_changed_before_read", "source file changed while it was being opened")
        if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1:
            raise SnapshotError(
                "source_not_single_link_regular",
                "opened source must remain a regular file with one hard link",
                _snapshot_record(opened),
            )
        return file_fd, dir_fd, name, opened
    except SnapshotError:
        if file_fd is not None:
            os.close(file_fd)
        if dir_fd is not None:
            os.close(dir_fd)
        raise
    except OSError as exc:
        if file_fd is not None:
            os.close(file_fd)
        if dir_fd is not None:
            os.close(dir_fd)
        raise SnapshotError("snapshot_open_failed", f"cannot open source snapshot: {type(exc).__name__}: {exc}") from exc


def _read_once(file_fd: int) -> bytes:
    chunks: list[bytes] = []
    while True:
        chunk = os.read(file_fd, 1024 * 1024)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)


def _failure(source: str, error: SnapshotError, digest: str | None = None) -> dict[str, Any]:
    return {
        "source": source,
        "schema": SCHEMA,
        "passed": False,
        "findings": [_finding(error.code, "$", str(error))],
        "source_sha256": digest,
        "source_snapshot": error.snapshot or None,
        "snapshot_policy": "single-link-no-follow-single-read",
    }


def validate_metrics(data: Any, source: str = "<memory>") -> dict[str, Any]:
    """Delegate in-memory semantic validation to the residual T14 gate."""
    result = RESIDUAL.validate_metrics(data, source)
    return {**result, "schema": SCHEMA, "snapshot_policy": "single-link-no-follow-single-read"}


def validate_file(path: str | Path, expected_sha256: str | None = None) -> dict[str, Any]:
    """Validate one metrics file from a single no-follow snapshot."""
    source = Path(path).as_posix()
    file_fd: int | None = None
    dir_fd: int | None = None
    try:
        file_fd, dir_fd, _name, before = _open_snapshot(path)
        raw = _read_once(file_fd)
        after = os.fstat(file_fd)
        if _identity(after) != _identity(before):
            raise SnapshotError(
                "source_changed_during_read",
                "source file metadata changed while its bytes were being read",
                _snapshot_record(after),
            )

        check_fd: int | None = None
        check_dir: int | None = None
        try:
            check_fd, check_dir, _check_name, current = _open_snapshot(path)
            if _identity(current) != _identity(before):
                raise SnapshotError(
                    "source_changed_during_read",
                    "source path no longer resolves to the snapshot that was read",
                    _snapshot_record(current),
                )
        except SnapshotError as exc:
            if exc.code == "source_changed_during_read":
                raise
            raise SnapshotError(
                "source_changed_during_read",
                "source path changed while its snapshot was being validated",
                exc.snapshot,
            ) from exc
        finally:
            if check_fd is not None:
                os.close(check_fd)
            if check_dir is not None:
                os.close(check_dir)
    except SnapshotError as exc:
        return _failure(source, exc)
    finally:
        if file_fd is not None:
            os.close(file_fd)
        if dir_fd is not None:
            os.close(dir_fd)

    digest = hashlib.sha256(raw).hexdigest()
    snapshot = _snapshot_record(before, digest)
    try:
        text = raw.decode("utf-8")
    except UnicodeError as exc:
        result = RESIDUAL.BASE._invalid_json_result(source, exc)
        result.update(
            {
                "schema": SCHEMA,
                "source_sha256": digest,
                "source_snapshot": snapshot,
                "snapshot_policy": "single-link-no-follow-single-read",
            }
        )
        return result

    try:
        data = json.loads(
            text,
            object_pairs_hook=RESIDUAL.BASE._reject_duplicate_keys,
            parse_constant=RESIDUAL.BASE._reject_json_constant,
        )
    except (ValueError, TypeError) as exc:
        result = RESIDUAL.BASE._invalid_json_result(source, exc)
        result.update(
            {
                "schema": SCHEMA,
                "source_sha256": digest,
                "source_snapshot": snapshot,
                "snapshot_policy": "single-link-no-follow-single-read",
            }
        )
        return result

    result = validate_metrics(data, source)
    result["source_sha256"] = digest
    result["source_snapshot"] = snapshot
    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or expected_sha256.lower() != digest:
            result["findings"].append(
                _finding("source_hash_mismatch", "$", f"expected={expected_sha256!r}, actual={digest}")
            )
            result["passed"] = False
    result["passed"] = not any(f.get("severity") == "ERROR" for f in result["findings"])
    return result


def _write_json(path: str | Path, data: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)


def _write_md(path: str | Path, report: dict[str, Any]) -> None:
    lines = [
        "# T14 snapshot strict evidence check",
        "",
        f"- Passed: `{report['passed']}`",
        f"- Source SHA-256: `{report.get('source_sha256') or ''}`",
        f"- Error findings: {sum(1 for f in report['findings'] if f['severity'] == 'ERROR')}",
        "",
        "| severity | code | path | message |",
        "|---|---|---|---|",
    ]
    for finding in report["findings"]:
        message = finding["message"].replace("|", "\\|")
        lines.append(f"| {finding['severity']} | {finding['code']} | `{finding['path']}` | {message} |")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check")
    check.add_argument("--metrics", required=True)
    check.add_argument("--expected-sha256")
    check.add_argument("--out", required=True)
    check.add_argument("--md", required=True)
    args = parser.parse_args(argv)
    report = validate_file(args.metrics, args.expected_sha256)
    _write_json(args.out, report)
    _write_md(args.md, report)
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "n_errors": sum(1 for f in report["findings"] if f["severity"] == "ERROR"),
            },
            sort_keys=True,
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
