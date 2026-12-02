#!/usr/bin/env python3
"""Verify real built wheel includes byte-identical tracked runtime package assets."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
RUNTIME_SUFFIXES = {".c", ".json", ".npz", ".means", ".reystress"}


def required_assets() -> list[str]:
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "src/tensorlbm"], cwd=ROOT
    ).decode().split("\0")
    return sorted(
        str(Path(path).relative_to("src").as_posix())
        for path in tracked
        if path and Path(path).suffix in RUNTIME_SUFFIXES
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    required = required_assets()
    if not required:
        raise RuntimeError("No tracked runtime package data found")
    errors = []
    with ZipFile(args.wheel) as wheel:
        names = set(wheel.namelist())
        for path in required:
            if path not in names:
                errors.append(f"missing wheel asset: {path}")
            elif wheel.read(path) != (SOURCE / path).read_bytes():
                errors.append(f"wheel asset differs from source: {path}")
    if errors:
        print("\n".join(errors))
        return 1
    print(f"Wheel runtime package data OK: {len(required)} tracked assets byte-identical")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
