#!/usr/bin/env python3
"""Audit tracked files for artifact hygiene (T15).

Scans the Git index for:
(a) files >5 MB (pusher discard threshold)
(b) files matching GB-level artifact patterns (snapshots, checkpoints,
    arrays, visualizations)

Outputs audit.json with counts, file list, and grandfather roster.

Run from the repository root (where ``git ls-files`` resolves correctly).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

THRESHOLD_KB = 5 * 1024  # 5 MB in KB

# Patterns that indicate GB-level artifacts (snapshots, checkpoints, arrays, etc.)
ARTIFACT_PATTERNS = [
    "checkpoint/",
    "field_snapshots/",
    "snapshots/",
    "restart/",
    "restarts/",
    "state_dumps/",
    "state_snapshots/",
    "*.field.pt",
    "*.pt",
    "*.pkl",
    "*.pickle",
    "*.parquet",
    "*.vtk",
    "*.vtu",
    "*.pvd",
    "*.mp4",
    "*.avi",
    "*.h5",
    "*.hdf5",
    "*.bin",
    "*.dat",
    "*.tar",
    "*.tgz",
    "*.zip",
    "*.gz",
    "*.zst",
    "*.7z",
    "*.npy",
    "*.npz",
    "*.ckpt",
    "*.onnx",
    "*.safetensors",
]

# Grandfathered files that are legitimately tracked (documented exceptions)
GRANDFATHERED = {
    "models/suboff_v0.3.pt",
    "docs/assets/static-cut-cell-bgk/shear-64.json.gz",
}


def run_git_ls_files() -> list[str]:
    """Return list of tracked file paths (relative to cwd)."""
    result = subprocess.run(
        ["git", "ls-files"],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip().splitlines()


def get_file_size_kb(filepath: str) -> int | None:
    """Return file size in KB, or None if file doesn't exist."""
    try:
        size_bytes = Path(filepath).stat().st_size
        return size_bytes // 1024
    except OSError:
        return None


def _matches_artifact_pattern(filepath: str) -> bool:
    """Check if a filepath matches any GB-level artifact pattern."""
    for pattern in ARTIFACT_PATTERNS:
        if pattern.startswith("*"):
            # Extension pattern: e.g. "*.pt"
            ext = pattern.lstrip("*")
            if filepath.endswith(ext):
                return True
        else:
            # Directory pattern: e.g. "snapshots/"
            dir_prefix = pattern.rstrip("/")
            if filepath.startswith(dir_prefix + "/") or filepath == dir_prefix:
                return True
    return False


def audit_tracked_files() -> dict:
    """Audit all tracked files for artifact hygiene issues."""
    tracked = run_git_ls_files()
    oversized: list[dict] = []
    artifact_hits: list[str] = []

    for filepath in tracked:
        size_kb = get_file_size_kb(filepath)
        if size_kb is None:
            continue

        # Check oversized
        if size_kb > THRESHOLD_KB:
            oversized.append({
                "path": filepath,
                "size_kb": size_kb,
                "size_mb": round(size_kb / 1024, 2),
                "grandfathered": filepath in GRANDFATHERED,
            })

        # Check artifact pattern matches
        if _matches_artifact_pattern(filepath):
            artifact_hits.append(filepath)

    # Deduplicate artifact hits
    artifact_hits = sorted(set(artifact_hits))

    report = {
        "tracked_files": len(tracked),
        "oversized_count": len(oversized),
        "oversized_files": oversized,
        "grandfathered_count": sum(1 for f in oversized if f["grandfathered"]),
        "artifact_pattern_hits": len(artifact_hits),
        "artifact_files": artifact_hits,
    }
    return report


def main(output_path: str | None = None) -> int:
    report = audit_tracked_files()

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"audit written to {out}", file=sys.stderr)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=None,
        help="Path to write audit.json (default: stdout only)",
    )
    args = parser.parse_args()
    raise SystemExit(main(args.output))
