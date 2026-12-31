#!/usr/bin/env python3
"""X308 blast radius of the AMR bare-hull reference guard.

The source guard proposed in ``docs/suboff_accuracy/X308_amr_guard.patch``
makes ``SuboffAMRWallModelConfig.validate()`` reject a bare-hull
configuration that inherits the appended-hull (AFF-8) reference.  Existing
bare-hull micro-tests inherit that default, so the guard alone breaks them;
this tool measures that radius and checks the companion call-site patch.

Sub-commands::

    build --tree DIR                    # patched source + patched tests + pyproject
    run --tree DIR --mode patched|current --files F [F ...] --out JSON

``mode=patched`` runs the tests against the patched tree; ``mode=current``
runs the same files against the repository as it stands (control).

Zero solver steps beyond what the existing tests themselves execute; zero
remote jobs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import x308_verify_remediation as verify  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]

CALLSITE_PATCH = "docs/suboff_accuracy/X308_amr_guard_callsites.patch"

DEFAULT_FILES = (
    "tests/test_suboff_amr_observer_bracket.py",
    "tests/test_suboff_amr_wallmodel_runner_f5.py",
)


def build(tree: Path, patches: tuple[str, ...] = (verify.AMR_PATCH, CALLSITE_PATCH)) -> dict[str, Any]:
    tree.mkdir(parents=True, exist_ok=True)
    shutil.copytree(REPO_ROOT / "src" / "tensorlbm", tree / "src" / "tensorlbm")
    shutil.copytree(REPO_ROOT / "tests", tree / "tests")
    shutil.copy2(REPO_ROOT / "pyproject.toml", tree / "pyproject.toml")
    applied = {}
    for rel in patches:
        proc = subprocess.run(
            ["patch", "-p1", "--batch", "--forward", "-i", str(REPO_ROOT / rel)],
            cwd=str(tree),
            capture_output=True,
            text=True,
            timeout=600,
        )
        applied[rel] = {"rc": proc.returncode, "stdout_tail": proc.stdout[-400:]}
    return {"tree": str(tree), "patches": applied}


def run(tree: Path, mode: str, files: list[str], out: Path | None) -> dict[str, Any]:
    cwd = tree if mode == "patched" else REPO_ROOT
    pythonpath = str(tree / "src") if mode == "patched" else str(REPO_ROOT / "src")
    results: dict[str, Any] = {"mode": mode, "cwd": str(cwd), "pythonpath": pythonpath, "files": {}}
    for rel in files:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "--no-header",
                "--tb=line",
                "-p",
                "no:cacheprovider",
                "-o",
                f"pythonpath={pythonpath}",
                rel,
            ],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=3000,
            env={**os.environ, "OMP_NUM_THREADS": "8"},
        )
        tail = proc.stdout.strip().splitlines()
        summary = [line for line in tail if " passed" in line or " failed" in line or " error" in line]
        def _clean(line: str) -> str:
            return line.replace(str(tree) + "/", "").replace(str(REPO_ROOT) + "/", "")

        results["files"][rel] = {
            "rc": proc.returncode,
            "summary": summary[-1] if summary else "",
            "failures": [_clean(line) for line in tail if line.startswith("FAILED") or line.startswith("ERROR")],
            "value_errors": [_clean(line) for line in tail if "ValueError" in line][:4],
        }
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v["summary"] for k, v in results["files"].items()}, ensure_ascii=False))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    build_parser = sub.add_parser("build")
    build_parser.add_argument("--tree", required=True)
    build_parser.add_argument(
        "--patches",
        nargs="*",
        default=[verify.AMR_PATCH, CALLSITE_PATCH],
        help="patch files to apply (default: source guard + call sites)",
    )

    run_parser = sub.add_parser("run")
    run_parser.add_argument("--tree", required=True)
    run_parser.add_argument("--mode", choices=("patched", "current"), required=True)
    run_parser.add_argument("--files", nargs="*", default=list(DEFAULT_FILES))
    run_parser.add_argument("--out", default=None)

    args = parser.parse_args(argv)
    if args.command == "build":
        info = build(Path(args.tree), tuple(args.patches))
        print(json.dumps(info, ensure_ascii=False))
        return 0 if all(v["rc"] == 0 for v in info["patches"].values()) else 1
    results = run(Path(args.tree), args.mode, list(args.files), Path(args.out) if args.out else None)
    return 0 if all(v["rc"] == 0 for v in results["files"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())