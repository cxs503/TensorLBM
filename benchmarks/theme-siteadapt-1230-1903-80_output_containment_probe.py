"""Reproduce and check artifact-pack output-containment contracts."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import tarfile
import types
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_TOOL = _REPO / "tools" / "theme-siteadapt-1229-1538-54_artifact_pack.py"
_DANGEROUS = [
    "archive_inside",
    "manifest_inside",
    "archive_equals_source",
    "manifest_equals_source",
    "archive_symlink_parent",
    "manifest_symlink_parent",
    "output_alias_collision",
]
_CONTROLS = [
    ("tar_default", ".tar", False, False),
    ("gz_default", ".tar.gz", False, False),
    ("tar_custom", ".tar", True, False),
    ("gz_custom", ".tar.gz", True, False),
    ("tar_nested", ".tar", False, True),
    ("gz_nested_custom", ".tar.gz", True, True),
]


def _load_current():
    spec = importlib.util.spec_from_file_location("artifact_pack_probe_current", _TOOL)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def _load_baseline(ref: str):
    source = subprocess.check_output(
        ["git", "show", f"{ref}:tools/theme-siteadapt-1229-1538-54_artifact_pack.py"],
        cwd=_REPO,
    )
    module = types.ModuleType("artifact_pack_probe_baseline")
    module.__file__ = str(_TOOL)
    exec(compile(source, str(_TOOL), "exec"), module.__dict__)
    return module, hashlib.sha256(source).hexdigest()


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _snapshot(root: Path) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for name in sorted(dirnames + filenames):
            path = Path(dirpath) / name
            rel = path.relative_to(root).as_posix()
            if path.is_symlink():
                result[rel] = {"type": "symlink", "target": os.readlink(path)}
            elif path.is_dir():
                result[rel] = {"type": "dir"}
            elif path.is_file():
                result[rel] = {
                    "type": "file",
                    "size": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            else:
                result[rel] = {"type": "special"}
    return result


def _tree(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _dangerous_paths(root: Path, case: str) -> tuple[Path, Path, Path | None]:
    work = root / "work"
    _write(work / "data.txt", b"original-result")
    _write(work / "sub" / "existing.bin", b"keep")
    archive = root / "out.tar"
    manifest: Path | None = None

    if case == "archive_inside":
        archive = work / "out.tar"
    elif case == "manifest_inside":
        manifest = work / "manifest.json"
    elif case == "archive_equals_source":
        archive = work / "data.txt"
    elif case == "manifest_equals_source":
        manifest = work / "data.txt"
    elif case == "archive_symlink_parent":
        os.symlink(work / "sub", root / "alias", target_is_directory=True)
        archive = root / "alias" / "out.tar"
    elif case == "manifest_symlink_parent":
        os.symlink(work / "sub", root / "alias", target_is_directory=True)
        manifest = root / "alias" / "manifest.json"
    elif case == "output_alias_collision":
        output_dir = root / "outputs"
        output_dir.mkdir()
        os.symlink(output_dir, root / "alias", target_is_directory=True)
        archive = output_dir / "bundle.tar"
        manifest = root / "alias" / "bundle.tar"
    else:  # pragma: no cover - test guard
        raise AssertionError(case)
    return work, archive, manifest


def _archive_is_valid(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with tarfile.open(path, mode="r:*"):
            return True
    except (OSError, tarfile.TarError):
        return False


def _run_dangerous(module, root: Path, case: str) -> dict:
    work, archive, manifest = _dangerous_paths(root, case)
    before = _snapshot(work)
    error = None
    try:
        module.pack(
            str(work),
            str(archive),
            manifest_path=None if manifest is None else str(manifest),
        )
    except Exception as exc:  # probe records the typed failure, never hides it
        error = type(exc).__name__
    after = _snapshot(work)
    return {
        "case": case,
        "accepted": error is None,
        "error_type": error,
        "source_changed": before != after,
        "source_overwritten": before.get("data.txt") != after.get("data.txt"),
        "source_file_count_before": sum(v["type"] == "file" for v in before.values()),
        "source_file_count_after": sum(v["type"] == "file" for v in after.values()),
        "archive_exists": archive.is_file(),
        "archive_valid": _archive_is_valid(archive),
    }


def _run_control(module, root: Path, name, suffix, custom_manifest, nested) -> dict:
    work = root / "work"
    _write(work / "data.txt", b"alpha")
    _write(work / "sub" / "beta.bin", bytes(range(32)))
    before = _snapshot(work)

    output_dir = root / ("outputs/nested" if nested else "outputs")
    output_dir.mkdir(parents=True)
    archive = output_dir / f"{name}{suffix}"
    manifest = None
    if custom_manifest:
        manifest_dir = root / "manifests"
        manifest_dir.mkdir()
        manifest = manifest_dir / f"{name}.json"

    packed = module.pack(
        str(work),
        str(archive),
        manifest_path=None if manifest is None else str(manifest),
    )
    dest = root / "dest"
    unpacked = module.unpack(str(archive), str(dest))
    return {
        "case": name,
        "files": packed["files"],
        "bytes": packed["bytes"],
        "manifest_sha256": packed["manifest_sha256"],
        "roundtrip": _tree(dest) == _tree(work),
        "source_unchanged": _snapshot(work) == before,
        "unpacked_files": unpacked["files"],
    }


def _summarize(cases: list[dict]) -> dict:
    return {
        "count": len(cases),
        "accepted": sum(case["accepted"] for case in cases),
        "rejected": sum(not case["accepted"] for case in cases),
        "source_changed": sum(case["source_changed"] for case in cases),
        "source_overwritten": sum(case["source_overwritten"] for case in cases),
        "output_path_errors": sum(case["error_type"] == "OutputPathError" for case in cases),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    import tempfile

    result = {
        "schema": 1,
        "tool": "tools/theme-siteadapt-1229-1538-54_artifact_pack.py",
        "tool_sha256": hashlib.sha256(_TOOL.read_bytes()).hexdigest(),
        "baseline_ref": args.baseline_ref,
        "dangerous": {},
        "controls": [],
    }
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        current = _load_current()
        fixed_cases = [
            _run_dangerous(current, root / "fixed" / case, case) for case in _DANGEROUS
        ]
        result["dangerous"]["fixed"] = fixed_cases
        result["controls"] = [
            _run_control(current, root / "controls" / control[0], *control)
            for control in _CONTROLS
        ]

        if args.baseline_ref:
            baseline, baseline_sha = _load_baseline(args.baseline_ref)
            commit = subprocess.check_output(
                ["git", "rev-parse", args.baseline_ref], cwd=_REPO, text=True
            ).strip()
            baseline_cases = [
                _run_dangerous(baseline, root / "baseline" / case, case)
                for case in _DANGEROUS
            ]
            result["baseline_ref"] = commit
            result["baseline_tool_sha256"] = baseline_sha
            result["dangerous"]["baseline"] = baseline_cases

    result["summary"] = {
        "baseline": _summarize(result["dangerous"].get("baseline", [])),
        "fixed": _summarize(fixed_cases),
        "controls": {
            "count": len(result["controls"]),
            "roundtrip": sum(case["roundtrip"] for case in result["controls"]),
            "source_unchanged": sum(case["source_unchanged"] for case in result["controls"]),
        },
    }
    text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    print(text, end="")

    if not args.check:
        return 0
    fixed = result["summary"]["fixed"]
    controls = result["summary"]["controls"]
    ok = (
        fixed["count"] == 7
        and fixed["rejected"] == 7
        and fixed["source_changed"] == 0
        and fixed["output_path_errors"] == 7
        and controls == {"count": 6, "roundtrip": 6, "source_unchanged": 6}
    )
    if args.baseline_ref:
        baseline = result["summary"]["baseline"]
        alias = next(
            case
            for case in result["dangerous"]["baseline"]
            if case["case"] == "output_alias_collision"
        )
        ok = ok and baseline["accepted"] == 7 and baseline["source_overwritten"] == 2
        ok = ok and baseline["source_changed"] == 6 and not alias["archive_valid"]
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
