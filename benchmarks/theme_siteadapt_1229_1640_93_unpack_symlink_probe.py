#!/usr/bin/env python3
"""Reproduce destination-symlink escapes before and after the unpack fix."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import tempfile
import types
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_TOOL = Path("tools/theme-siteadapt-1229-1538-54_artifact_pack.py")
_BASELINE_COMMIT = "ac2a54a681ea"


def _load_current():
    spec = importlib.util.spec_from_file_location("artifact_pack_current", _REPO / _TOOL)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def _load_baseline() -> types.ModuleType:
    source = subprocess.run(
        ["git", "show", f"{_BASELINE_COMMIT}:{_TOOL.as_posix()}"],
        cwd=_REPO,
        check=True,
        capture_output=True,
    ).stdout.decode("utf-8")
    module = types.ModuleType("artifact_pack_baseline")
    exec(compile(source, str(_TOOL), "exec"), module.__dict__)
    return module


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _probe(module, case: str) -> dict:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        work = root / "work"
        outside = root / "outside"
        dest = root / "dest"
        dest.mkdir()
        if case == "final_file_symlink":
            _write(work / "file.txt", b"new")
            _write(outside, b"old")
            os.symlink(outside, dest / "file.txt")
            sentinel = outside
        elif case == "parent_directory_symlink":
            _write(work / "sub" / "file.txt", b"new")
            _write(outside / "file.txt", b"old")
            os.symlink(outside, dest / "sub", target_is_directory=True)
            sentinel = outside / "file.txt"
        else:
            raise ValueError(case)

        archive = root / "out.tar.gz"
        module.pack(str(work), str(archive))
        raised = None
        try:
            module.unpack(str(archive), str(dest))
        except Exception as exc:  # noqa: BLE001 - probe records the typed failure
            raised = type(exc).__name__
        content = sentinel.read_bytes()
        return {
            "case": case,
            "raised": raised,
            "outside_unchanged": content == b"old",
            "escaped": content == b"new",
        }


def _normal_roundtrip(module) -> dict:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        work = root / "work"
        _write(work / "a" / "b" / "file.bin", bytes(range(256)))
        _write(work / "empty.txt", b"")
        archive = root / "out.tar.gz"
        dest = root / "dest"
        packed = module.pack(str(work), str(archive))
        unpacked = module.unpack(str(archive), str(dest))
        return {
            "files": unpacked["files"],
            "bytes": unpacked["bytes"],
            "content_equal": (dest / "a" / "b" / "file.bin").read_bytes()
            == bytes(range(256))
            and (dest / "empty.txt").read_bytes() == b"",
            "packed_files": packed["files"],
            "packed_bytes": packed["bytes"],
        }


def build_result() -> dict:
    baseline = _load_baseline()
    current = _load_current()
    cases = ("final_file_symlink", "parent_directory_symlink")
    before = {case: _probe(baseline, case) for case in cases}
    after = {case: _probe(current, case) for case in cases}
    roundtrip = _normal_roundtrip(current)
    result = {
        "baseline_commit": _BASELINE_COMMIT,
        "current_commit": subprocess.run(
            ["git", "log", "-1", "--format=%H", "--", _TOOL.as_posix()],
            cwd=_REPO,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip(),
        "before": before,
        "after": after,
        "normal_roundtrip": roundtrip,
        "acceptance": {
            "baseline_escapes": sum(item["escaped"] for item in before.values()),
            "fixed_escapes": sum(item["escaped"] for item in after.values()),
            "fixed_path_traversal_errors": sum(
                item["raised"] == "PathTraversalError" for item in after.values()
            ),
            "normal_roundtrip_equal": roundtrip["content_equal"]
            and roundtrip["files"] == roundtrip["packed_files"]
            and roundtrip["bytes"] == roundtrip["packed_bytes"],
        },
    }
    result["passed"] = (
        result["acceptance"]["baseline_escapes"] == 2
        and result["acceptance"]["fixed_escapes"] == 0
        and result["acceptance"]["fixed_path_traversal_errors"] == 2
        and result["acceptance"]["normal_roundtrip_equal"]
    )
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = build_result()
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
